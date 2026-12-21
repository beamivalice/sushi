//! Unit and GPU parity tests for `src/exl3/expert_exl3_kernels.zig` and its Metal source leaves.
const std = @import("std");
const mlx = @import("mlx_host").mlx;
const host_side = @import("host_side.zig");
const side_cache = @import("side_cache.zig");
const device = @import("sushi_device");
const exl3 = @import("expert_exl3.zig");
const codebook_tables = @import("codebook_tables.zig");
const kernel_src = @import("kernel_source.zig");
const sorted_windows = @import("sorted_windows.zig");
const kernels = @import("expert_exl3_kernels.zig");
const project_rows = @import("project_rows.zig");
const src_f16 = @import("kernels_source_f16.zig");
const src_fused = @import("kernels_source_fused.zig");
const expectError = @import("test_expect.zig").expectError;

test "exl3 packedRate reads n from the last dim and refuses outside K1..K8" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 32), (try kernels.packedRate(32)).n);
    try t.expectEqual(@as(u32, 40), (try kernels.packedRate(40)).n);
    try t.expectEqual(@as(u32, 44), (try kernels.packedRate(44)).n);
    try t.expectEqual(@as(u32, 48), (try kernels.packedRate(48)).n);
    try t.expectEqual(@as(u32, 64), (try kernels.packedRate(64)).n);
    try expectError(error.BadExl3Shape, kernels.packedRate(14));
    try expectError(error.BadExl3Shape, kernels.packedRate(41));
    try expectError(error.BadExl3Shape, kernels.packedRate(130));
}

fn indexedParityStats(rate: exl3.Rate, in_dim: usize, out_dim: usize, e: usize, topk: usize, seed: u64, dec: exl3.Decode, mutate: kernels.Exl3Mutation) !kernels.Exl3GemmParityStats {
    return indexedParityStatsOn(false, rate, in_dim, out_dim, e, topk, seed, dec, mutate);
}

fn indexedParityStatsOn(use_cooler: bool, rate: exl3.Rate, in_dim: usize, out_dim: usize, e: usize, topk: usize, seed: u64, dec: exl3.Decode, mutate: kernels.Exl3Mutation) !kernels.Exl3GemmParityStats {
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    const t = std.testing;
    const ms = mlx.gpuStream();
    if (!mlx.streamIsGpu(ms)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const packed_n = rate.halfwords();
    const in_tiles = in_dim / 16;
    const out_tiles = out_dim / 16;
    const tile_n = in_tiles * out_tiles * packed_n;
    const stacked = try alloc.alloc(u16, e * tile_n);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (stacked) |*v| v.* = @truncate(rnd.int(u32));
    const xh = try alloc.alloc(u16, topk * in_dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const slots_h = try alloc.alloc(u32, topk);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % e);
    const got_copy = blk: {
        const prev_eng = mlx.engine.enabled;
        defer mlx.engine.enabled = prev_eng;
        mlx.engine.enabled = use_cooler;
        const s = if (use_cooler) mlx.engine.stream() else ms;
        const scope = if (use_cooler) mlx.engine.enter(s) else null;
        defer if (scope) |sc| sc.end();
        defer if (use_cooler) side_cache.dropAll(1);

        const x_arr = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(topk), @intCast(in_dim) }, 2, .float16));
        defer _ = mlx.mlx_array_free(x_arr);
        const tr_arr = try host_side.made(mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(e), @intCast(in_tiles), @intCast(out_tiles), @intCast(packed_n) }, 4, .uint16));
        defer _ = mlx.mlx_array_free(tr_arr);
        const slots = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(topk)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(slots);
        const got = try kernels.indexedGemvCoopF16(s, x_arr, tr_arr, slots);
        defer _ = mlx.mlx_array_free(got);
        var contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
        try mlx.check(mlx.mlx_array_eval(contig));
        const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
        break :blk try alloc.dupe(f16, src[0 .. topk * out_dim]);
    };
    if (mutate == .codeword) stacked[tile_n / 2] ^= 0x40;
    return measureInnerGemmParity(alloc, ms, got_copy, xh, slots_h, stacked, in_dim, out_dim, rate, kernels.mutatedDecode(dec, mutate));
}

fn indexedParity(rate: exl3.Rate, in_dim: usize, out_dim: usize, e: usize, topk: usize, seed: u64, dec: exl3.Decode) !void {
    try kernels.reportGemmParity(try indexedParityStats(rate, in_dim, out_dim, e, topk, seed, dec, .none));
}

fn indexedParityCooler(rate: exl3.Rate, in_dim: usize, out_dim: usize, e: usize, topk: usize, seed: u64, dec: exl3.Decode) !void {
    try kernels.reportGemmParity(try indexedParityStatsOn(true, rate, in_dim, out_dim, e, topk, seed, dec, .none));
}

test "exl3 K3.5 cooperative indexed GEMV matches host tile decode, its lanes that need a third word among them" {
    try indexedParity(.{ .n = 56 }, 256, 256, 4, 6, 5601, PAIR1_W16);
    try indexedParity(.{ .n = 56 }, 256, 256, 4, 6, 5602, .{ .codebook = .mcg, .window = .w12 });
}

test "exl3 K3 cooperative indexed GEMV matches host MUL1 tile decode" {
    try indexedParity(exl3.Rate.fromK(3), 128, 128, 4, 10, 17, .mul1);
}

test "exl3 K2 cooperative indexed GEMV matches host MUL1 tile decode" {
    try indexedParity(exl3.Rate.fromK(2), 128, 128, 4, 10, 19, .mul1);
}

test "exl3 K3 cooperative indexed GEMV matches host MUL1 on production shape" {
    try indexedParity(exl3.Rate.fromK(3), 2560, 640, 4, 10, 23, .mul1);
}

test "exl3 K2 cooperative indexed GEMV matches host MUL1 on production shape" {
    try indexedParity(exl3.Rate.fromK(2), 2560, 640, 4, 10, 29, .mul1);
}

test "exl3 verify group union unique vs assignment count" {
    const t = std.testing;
    var eids: [20]u32 = undefined;
    var i: usize = 0;
    while (i < 10) : (i += 1) eids[i] = @intCast(i);
    i = 0;
    while (i < 10) : (i += 1) eids[10 + i] = @intCast(100 + i);
    try t.expectEqual(@as(u32, 20), kernels.unionUnique(&eids));
    i = 0;
    while (i < 10) : (i += 1) eids[10 + i] = @intCast(i);
    try t.expectEqual(@as(u32, 10), kernels.unionUnique(&eids));
    i = 0;
    while (i < 10) : (i += 1) eids[10 + i] = @intCast(7 + i);
    try t.expectEqual(@as(u32, 17), kernels.unionUnique(&eids));
    var counts: [512]u32 = @splat(0);
    const u = kernels.unionMultiplicity(&eids, &counts);
    try t.expectEqual(@as(u32, 17), u);
    try t.expectEqual(@as(u32, 1), counts[0]);
    try t.expectEqual(@as(u32, 2), counts[7]);
    try t.expectEqual(@as(u32, 2), counts[9]);
    try t.expectEqual(@as(u32, 1), counts[16]);
}

test "exl3 buildRuns groups sorted expert ids" {
    const t = std.testing;
    const ids = [_]u32{ 3, 3, 3, 7, 7, 1 };
    const runs = try kernels.buildRuns(t.allocator, &ids);
    defer t.allocator.free(runs.start);
    defer t.allocator.free(runs.len);
    defer t.allocator.free(runs.eid);
    try t.expectEqual(@as(u32, 3), runs.n);
    try t.expectEqual(@as(u32, 0), runs.start[0]);
    try t.expectEqual(@as(u32, 3), runs.len[0]);
    try t.expectEqual(@as(u32, 3), runs.eid[0]);
    try t.expectEqual(@as(u32, 3), runs.start[1]);
    try t.expectEqual(@as(u32, 2), runs.len[1]);
    try t.expectEqual(@as(u32, 7), runs.eid[1]);
    try t.expectEqual(@as(u32, 5), runs.start[2]);
    try t.expectEqual(@as(u32, 1), runs.len[2]);
    try t.expectEqual(@as(u32, 1), runs.eid[2]);
}

test "exl3 row count is the leading dims, not the activation width" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1), kernels.rowsOfShape(&[_]c_int{2560}));
    try t.expectEqual(@as(usize, 2), kernels.rowsOfShape(&[_]c_int{ 2, 2560 }));
    try t.expectEqual(@as(usize, 6), kernels.rowsOfShape(&[_]c_int{ 2, 3, 2560 }));
    try t.expect(!kernels.usesPrefillArm(kernels.rowsOfShape(&[_]c_int{ 16, 1, 2560 })));
    try t.expect(kernels.usesPrefillArm(kernels.rowsOfShape(&[_]c_int{ 17, 1, 2560 })));
    try t.expect(!kernels.usesPrefillArm(kernels.rowsOfShape(&[_]c_int{ 4, 2560 })));
}

test "exl3 prefill arm is used only above 16 rows" {
    const t = std.testing;
    try t.expect(!kernels.usesPrefillArm(1));
    try t.expect(!kernels.usesPrefillArm(2));
    try t.expect(!kernels.usesPrefillArm(16));
    try t.expect(kernels.usesPrefillArm(17));
    try t.expect(kernels.usesPrefillArm(512));
}

test "exl3 K4 cooperative indexed GEMV matches host MUL1 tile decode" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t_off: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t_end: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t_off..t_end]);
    const E: usize = 4;
    const dim: usize = 128;
    const topk: usize = 10;
    const tile_n = 8 * 8 * 64;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    var prng = std.Random.DefaultPrng.init(17);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, topk * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const slots_h = try alloc.alloc(u32, topk);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % E);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(topk), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const slots = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(topk)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const got = try kernels.indexedGemvCoopF16(s, x_arr, tr_arr, slots);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try expectInnerGemmParity(alloc, s, src[0 .. topk * dim], xh, slots_h, stacked, dim, dim, exl3.Rate.fromK(4), .mul1);
}

/// Two renderings of the same chain agree to `bar` in relative RMS. The chains
/// differ in where they round to f16, so the bar is an envelope, never bytes.
fn expectRelRms(got: []const f16, want: []const f16, bar: f64) !void {
    var ss: f64 = 0;
    var ref: f64 = 0;
    for (got, want) |g, w| {
        const a: f64 = @floatCast(g);
        const b: f64 = @floatCast(w);
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.TestExpectedEqual;
        ss += (a - b) * (a - b);
        ref += b * b;
    }
    const rel = @sqrt(ss / @max(ref, 1e-20));
    if (rel < bar) return;
    std.debug.print("exl3 rel_rms {d:.6} over bar {d:.6}\n", .{ rel, bar });
    return error.TestExpectedEqual;
}

/// Every expert's trellis decoded into a dense `[E, in_dim, out_dim]` f16
/// bank — the one decode both the truth and the composite read.
fn dequantStacked(
    alloc: std.mem.Allocator,
    stacked: []const u16,
    in_dim: usize,
    out_dim: usize,
    rate: exl3.Rate,
    dec: exl3.Decode,
) ![]u16 {
    const in_tiles = in_dim / 16;
    const out_tiles = out_dim / 16;
    const packed_n = rate.halfwords();
    const tile_n = in_tiles * out_tiles * packed_n;
    const w = try alloc.alloc(u16, (stacked.len / tile_n) * in_dim * out_dim);
    const n_experts = stacked.len / tile_n;
    const total_rows = n_experts * in_tiles;
    if (total_rows >= 16 and in_dim * out_dim >= 65536) {
        const Ctx = struct {
            stacked: []const u16,
            in_dim: usize,
            out_dim: usize,
            in_tiles: usize,
            out_tiles: usize,
            packed_n: usize,
            tile_n: usize,
            rate: exl3.Rate,
            dec: exl3.Decode,
            w: []u16,
            fn run(ctx: *const @This(), tr_start: usize, tr_end: usize) void {
                var tile_w: [exl3.TILE_VALUES]u16 = undefined;
                for (tr_start..tr_end) |tr_idx| {
                    const e = tr_idx / ctx.in_tiles;
                    const tk = tr_idx % ctx.in_tiles;
                    const trellis = ctx.stacked[e * ctx.tile_n ..][0..ctx.tile_n];
                    for (0..ctx.out_tiles) |tn| {
                        exl3.decodeTile(trellis[(tk * ctx.out_tiles + tn) * ctx.packed_n ..][0..ctx.packed_n], ctx.rate, ctx.dec, &tile_w);
                        for (0..16) |r| {
                            const row = ctx.w[e * ctx.in_dim * ctx.out_dim + (tk * 16 + r) * ctx.out_dim ..];
                            for (0..16) |c| row[tn * 16 + c] = tile_w[r * 16 + c];
                        }
                    }
                }
            }
        };
        const ctx = Ctx{
            .stacked = stacked,
            .in_dim = in_dim,
            .out_dim = out_dim,
            .in_tiles = in_tiles,
            .out_tiles = out_tiles,
            .packed_n = packed_n,
            .tile_n = tile_n,
            .rate = rate,
            .dec = dec,
            .w = w,
        };
        const n_active: usize = @min(@as(usize, 8), total_rows);
        var threads: [8]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..n_active - 1) |i| {
            const start = (total_rows * i) / n_active;
            const end = (total_rows * (i + 1)) / n_active;
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{ &ctx, start, end }) catch {
                Ctx.run(&ctx, start, end);
                continue;
            };
            spawned += 1;
        }
        const blk_start = (total_rows * (n_active - 1)) / n_active;
        Ctx.run(&ctx, blk_start, total_rows);
        for (threads[0..spawned]) |th| th.join();
        return w;
    }
    var tile_w: [exl3.TILE_VALUES]u16 = undefined;
    for (0..n_experts) |e| {
        const trellis = stacked[e * tile_n ..][0..tile_n];
        for (0..in_tiles) |tk| {
            for (0..out_tiles) |tn| {
                exl3.decodeTile(trellis[(tk * out_tiles + tn) * packed_n ..][0..packed_n], rate, dec, &tile_w);
                for (0..16) |r| {
                    const row = w[e * in_dim * out_dim + (tk * 16 + r) * out_dim ..];
                    for (0..16) |c| row[tn * 16 + c] = tile_w[r * 16 + c];
                }
            }
        }
    }
    return w;
}

/// Score one arm's output and mlx's own f16 matmul over the same decoded
/// weights, both against the exact dot product of those weights. Never
/// kernel-vs-kernel: the composite supplies a SCALE for the aggregate, never
/// a per-element answer.
fn measureInnerGemmParity(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    got: []const f16,
    xh: []const u16,
    eids: []const u32,
    stacked: []const u16,
    in_dim: usize,
    out_dim: usize,
    rate: exl3.Rate,
    dec: exl3.Decode,
) !kernels.Exl3GemmParityStats {
    const w = try dequantStacked(alloc, stacked, in_dim, out_dim, rate, dec);
    return measureInnerGemmParityOn(alloc, s, got, xh, eids, w, in_dim, out_dim);
}

/// The same verdict against a weight bank the caller already holds — a
/// reference decode, where the bar must not be our own decoder's output.
fn measureInnerGemmParityOn(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    got: []const f16,
    xh: []const u16,
    eids: []const u32,
    w: []const u16,
    in_dim: usize,
    out_dim: usize,
) !kernels.Exl3GemmParityStats {
    var out_stats: [1]kernels.Exl3GemmParityStats = undefined;
    try measureInnerGemmParityMulti(alloc, s, &.{got}, xh, eids, w, in_dim, out_dim, &out_stats);
    return out_stats[0];
}

/// Evaluates one or more GEMM outputs against the same host f64 truth and MLX composite reference,
/// pre-converting `w` to f64 once and using SIMD + worker threads on large shapes.
fn measureInnerGemmParityMulti(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    gots: []const []const f16,
    xh: []const u16,
    eids: []const u32,
    w: []const u16,
    in_dim: usize,
    out_dim: usize,
    out_stats: []kernels.Exl3GemmParityStats,
) !void {
    const rows = eids.len;
    const w_arr = try host_side.made(mlx.mlx_array_new_data(w.ptr, &[_]c_int{ @intCast(w.len / (in_dim * out_dim)), @intCast(in_dim), @intCast(out_dim) }, 3, .float16));
    defer _ = mlx.mlx_array_free(w_arr);
    const eid_arr = try host_side.made(mlx.mlx_array_new_data(eids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(eid_arr);
    const x_arr = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), 1, @intCast(in_dim) }, 3, .float16));
    defer _ = mlx.mlx_array_free(x_arr);
    var w_sel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_sel);
    try mlx.check(mlx.mlx_take_axis(&w_sel, w_arr, eid_arr, 0, s));
    var comp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(comp);
    try mlx.check(mlx.mlx_matmul(&comp, x_arr, w_sel, s));
    var comp_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(comp_c);
    try mlx.check(mlx.mlx_contiguous(&comp_c, comp, false, s));
    try mlx.check(mlx.mlx_array_eval(comp_c));
    const comp_h = (mlx.mlx_array_data_float16(comp_c) orelse return error.F16Unreadable)[0 .. rows * out_dim];

    const w_f64 = try alloc.alloc(f64, w.len);
    for (w, w_f64) |bits, *dst| dst.* = exl3.f16BitsToF32(bits);
    const x_f64 = try alloc.alloc(f64, xh.len);
    for (xh, x_f64) |bits, *dst| dst.* = exl3.f16BitsToF32(bits);

    const max_arms = 4;
    std.debug.assert(gots.len <= max_arms and out_stats.len == gots.len);
    const RowAcc = struct {
        finite: bool = true,
        kern_max: f64 = 0,
        comp_max: f64 = 0,
        se_k: f64 = 0,
        se_c: f64 = 0,
    };
    const row_accs = try alloc.alloc([max_arms]RowAcc, rows);
    for (row_accs) |*ra| ra.* = @splat(.{});

    const Ctx = struct {
        gots: []const []const f16,
        comp_h: []const f16,
        x_f64: []const f64,
        w_f64: []const f64,
        eids: []const u32,
        in_dim: usize,
        out_dim: usize,
        rows: usize,
        row_accs: [][max_arms]RowAcc,
        next: std.atomic.Value(usize) = .init(0),

        fn work(self: *@This()) void {
            var truth_buf: [4096]f64 = undefined;
            var amag_buf: [4096]f64 = undefined;
            const use_stack = self.out_dim <= truth_buf.len;
            const truth = if (use_stack) truth_buf[0..self.out_dim] else std.heap.page_allocator.alloc(f64, self.out_dim) catch return;
            defer if (!use_stack) std.heap.page_allocator.free(truth);
            const amag = if (use_stack) amag_buf[0..self.out_dim] else std.heap.page_allocator.alloc(f64, self.out_dim) catch return;
            defer if (!use_stack) std.heap.page_allocator.free(amag);
            const od = self.out_dim;
            const id = self.in_dim;
            while (true) {
                const r = self.next.fetchAdd(1, .monotonic);
                if (r >= self.rows) return;
                @memset(truth, 0);
                @memset(amag, 0);
                const wb = self.w_f64[@as(usize, self.eids[r]) * id * od ..];
                const xr = self.x_f64[r * id ..][0..id];
                for (0..id) |k| {
                    const xv: @Vector(4, f64) = @splat(xr[k]);
                    const wrow = wb[k * od ..][0..od];
                    var o: usize = 0;
                    while (o + 4 <= od) : (o += 4) {
                        const wv: @Vector(4, f64) = wrow[o..][0..4].*;
                        const p = xv * wv;
                        const t_cur: @Vector(4, f64) = truth[o..][0..4].*;
                        const a_cur: @Vector(4, f64) = amag[o..][0..4].*;
                        truth[o..][0..4].* = t_cur + p;
                        amag[o..][0..4].* = a_cur + @abs(p);
                    }
                    while (o < od) : (o += 1) {
                        const p = xr[k] * wrow[o];
                        truth[o] += p;
                        amag[o] += @abs(p);
                    }
                }
                for (self.gots, 0..) |got, ai| {
                    var acc: RowAcc = .{};
                    for (0..od) |o| {
                        const g: f64 = @floatCast(got[r * od + o]);
                        const c: f64 = @floatCast(self.comp_h[r * od + o]);
                        if (!std.math.isFinite(g) or !std.math.isFinite(c) or !std.math.isFinite(truth[o])) {
                            acc.finite = false;
                            break;
                        }
                        const denom = if (amag[o] > 0) amag[o] else 1.0;
                        const ek = @abs(g - truth[o]) / denom;
                        const ec = @abs(c - truth[o]) / denom;
                        acc.kern_max = @max(acc.kern_max, ek);
                        acc.comp_max = @max(acc.comp_max, ec);
                        acc.se_k += ek * ek;
                        acc.se_c += ec * ec;
                    }
                    self.row_accs[r][ai] = acc;
                }
            }
        }
    };

    var ctx: Ctx = .{
        .gots = gots,
        .comp_h = comp_h,
        .x_f64 = x_f64,
        .w_f64 = w_f64,
        .eids = eids,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .rows = rows,
        .row_accs = row_accs,
    };
    const work_ops = rows * in_dim * out_dim;
    if (work_ops >= 2_000_000) {
        const n_workers: usize = @min(@min(std.Thread.getCpuCount() catch 4, 8), rows);
        var workers: [8]std.Thread = undefined;
        var started: usize = 0;
        for (workers[0..n_workers]) |*wr| {
            wr.* = std.Thread.spawn(.{}, Ctx.work, .{&ctx}) catch break;
            started += 1;
        }
        if (started == 0) ctx.work();
        for (workers[0..started]) |wr| wr.join();
    } else {
        ctx.work();
    }

    const n_f: f64 = @floatFromInt(rows * out_dim);
    const ceil = kernels.Exl3GemmParity.elemCeiling(in_dim);
    for (0..gots.len) |ai| {
        var st = kernels.Exl3GemmParityStats{ .n = rows * out_dim, .ceiling = ceil };
        var se_k: f64 = 0;
        var se_c: f64 = 0;
        for (0..rows) |r| {
            const ra = row_accs[r][ai];
            if (!ra.finite) {
                st.finite = false;
                break;
            }
            st.kern_max = @max(st.kern_max, ra.kern_max);
            st.comp_max = @max(st.comp_max, ra.comp_max);
            se_k += ra.se_k;
            se_c += ra.se_c;
        }
        st.rms_kern = @sqrt(se_k / n_f);
        st.rms_comp = @sqrt(se_c / n_f);
        out_stats[ai] = st;
    }
}

fn expectInnerGemmParity(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    got: []const f16,
    xh: []const u16,
    eids: []const u32,
    stacked: []const u16,
    in_dim: usize,
    out_dim: usize,
    rate: exl3.Rate,
    dec: exl3.Decode,
) !void {
    try kernels.reportGemmParity(try measureInnerGemmParity(alloc, s, got, xh, eids, stacked, in_dim, out_dim, rate, dec));
}

test "exl3GemmParityVerdict: cancellation noise passes, a wrong weight or a systematic drift does not" {
    const ceiling = kernels.Exl3GemmParity.elemCeiling(128);
    // The arm's own rounding: a worst element inside the f16 store's share of
    // the bar, an RMS that matches the composite's.
    try std.testing.expect(kernels.exl3GemmParityVerdict(true, 2.19e-4, 2.65e-5, 2.65e-5, ceiling) == null);
    // One decoded weight wrong moves a single element far past the ceiling
    // while the RMS barely stirs: the element bar is the one that sees it.
    try std.testing.expectEqual(
        kernels.Exl3GemmParityFail.gross_element,
        kernels.exl3GemmParityVerdict(true, 8.0e-3, 2.7e-5, 2.65e-5, ceiling).?,
    );
    // Noisier everywhere without one gross element: the RMS ratio sees it.
    try std.testing.expectEqual(
        kernels.Exl3GemmParityFail.systematic,
        kernels.exl3GemmParityVerdict(true, 4.0e-4, 1.0e-4, 2.65e-5, ceiling).?,
    );
    try std.testing.expectEqual(
        kernels.Exl3GemmParityFail.nonfinite,
        kernels.exl3GemmParityVerdict(false, 0, 0, 0, ceiling).?,
    );
    // An arm better than the composite is never a failure.
    try std.testing.expect(kernels.exl3GemmParityVerdict(true, 1.0e-5, 1.0e-6, 2.65e-5, ceiling) == null);
    // The ceiling follows the accumulation depth.
    try std.testing.expect(kernels.Exl3GemmParity.elemCeiling(2560) > ceiling);
}

test "exl3 K4 cooperative indexed GEMV matches host MUL1 on production shape" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const E: usize = 4;
    const topk: usize = 10;
    const in_dim: usize = 2560;
    const out_dim: usize = 640;
    const in_tiles = in_dim / 16;
    const out_tiles = out_dim / 16;
    const tile_n = in_tiles * out_tiles * 64;
    const stacked = try alloc.alloc(u16, E * tile_n);
    var prng = std.Random.DefaultPrng.init(23);
    const rnd = prng.random();
    for (stacked) |*v| v.* = @truncate(rnd.int(u32));
    const xh = try alloc.alloc(u16, topk * in_dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const slots_h = try alloc.alloc(u32, topk);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % E);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(topk), @intCast(in_dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), @intCast(in_tiles), @intCast(out_tiles), 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const slots = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(topk)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const got = try kernels.indexedGemvCoopF16(s, x_arr, tr_arr, slots);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try expectInnerGemmParity(alloc, s, src[0 .. topk * out_dim], xh, slots_h, stacked, in_dim, out_dim, exl3.Rate.fromK(4), .mul1);
}

test "exl3 fused decode chain rows match N solo calls" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const suh_meta = parsed.value.object.get("suh").?.object;
    const svh_meta = parsed.value.object.get("svh").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const s0: usize = @intCast(suh_meta.get("data_offsets").?.array.items[0].integer);
    const s1: usize = @intCast(suh_meta.get("data_offsets").?.array.items[1].integer);
    const v0: usize = @intCast(svh_meta.get("data_offsets").?.array.items[0].integer);
    const v1: usize = @intCast(svh_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const suh_bits = std.mem.bytesAsSlice(u16, data[s0..s1]);
    const svh_bits = std.mem.bytesAsSlice(u16, data[v0..v1]);
    const E: usize = 4;
    const dim: usize = 128;
    const topk: usize = 4;
    const rows: usize = 8;
    const tile_n = 8 * 8 * 64;
    const stacked_t = try alloc.alloc(u16, E * tile_n);
    const stacked_suh = try alloc.alloc(u16, E * dim);
    const stacked_svh = try alloc.alloc(u16, E * dim);
    for (0..E) |e| {
        @memcpy(stacked_t[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(stacked_suh[e * dim ..][0..dim], suh_bits);
        @memcpy(stacked_svh[e * dim ..][0..dim], svh_bits);
    }
    var prng = std.Random.DefaultPrng.init(43);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, rows * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const slots_h = try alloc.alloc(u32, rows * topk);
    const scores_h = try alloc.alloc(f32, rows * topk);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % E);
    for (scores_h) |*v| v.* = rnd.float(f32);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr = mlx.mlx_array_new_data(stacked_t.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const suh = mlx.mlx_array_new_data(stacked_suh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const svh = mlx.mlx_array_new_data(stacked_svh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    const slots = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(rows * topk)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const scores = mlx.mlx_array_new_data(scores_h.ptr, &[_]c_int{@intCast(rows * topk)}, 1, .float32);
    defer _ = mlx.mlx_array_free(scores);
    kernels.pair_splits_force = 1;
    defer {
        kernels.pair_splits_force = null;
    }
    const fused = try kernels.moeSwigluFused(s, x_arr, tr, suh, svh, tr, suh, svh, tr, suh, svh, slots, scores, .float16);
    defer _ = mlx.mlx_array_free(fused);
    var c_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_f);
    try mlx.check(mlx.mlx_contiguous(&c_f, fused, false, s));
    try mlx.check(mlx.mlx_array_eval(c_f));
    const sf = mlx.mlx_array_data_float16(c_f) orelse return error.F16Unreadable;
    var r: usize = 0;
    while (r < rows) : (r += 1) {
        const x1 = mlx.mlx_array_new_data(xh[r * dim ..][0..dim].ptr, &[_]c_int{@intCast(dim)}, 1, .float16);
        defer _ = mlx.mlx_array_free(x1);
        const sl = mlx.mlx_array_new_data(slots_h[r * topk ..][0..topk].ptr, &[_]c_int{@intCast(topk)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(sl);
        const sc = mlx.mlx_array_new_data(scores_h[r * topk ..][0..topk].ptr, &[_]c_int{@intCast(topk)}, 1, .float32);
        defer _ = mlx.mlx_array_free(sc);
        const solo = try kernels.moeSwigluIndexed(s, x1, tr, suh, svh, tr, suh, svh, tr, suh, svh, sl, sc);
        defer _ = mlx.mlx_array_free(solo);
        var c_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_s);
        try mlx.check(mlx.mlx_contiguous(&c_s, solo, false, s));
        try mlx.check(mlx.mlx_array_eval(c_s));
        const ss = mlx.mlx_array_data_float16(c_s) orelse return error.F16Unreadable;
        try expectRelRms(sf[r * dim ..][0..dim], ss[0..dim], 0.01);
    }
}

test "exl3 pair split clamps to one where it would cut a Hadamard block" {
    const t = std.testing;
    kernels.setPairSplitsForTest(4);
    defer kernels.setPairSplitsForTest(null);
    try t.expectEqual(@as(u32, 4), kernels.pairSplitCountFor(2048));
    try t.expectEqual(@as(u32, 1), kernels.pairSplitCountFor(1280));
    try t.expectEqual(@as(u32, 1), kernels.pairSplitCountFor(128));
}

test "exl3 pair GEMV inner planes are f32" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const suh_meta = parsed.value.object.get("suh").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const s0: usize = @intCast(suh_meta.get("data_offsets").?.array.items[0].integer);
    const s1: usize = @intCast(suh_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const suh_bits = std.mem.bytesAsSlice(u16, data[s0..s1]);
    const E: usize = 4;
    const dim: usize = 128;
    const topk: usize = 4;
    const tile_n = 8 * 8 * 64;
    const stacked_t = try alloc.alloc(u16, E * tile_n);
    const stacked_suh = try alloc.alloc(u16, E * dim);
    for (0..E) |e| {
        @memcpy(stacked_t[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(stacked_suh[e * dim ..][0..dim], suh_bits);
    }
    var prng = std.Random.DefaultPrng.init(47);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const slots_h = try alloc.alloc(u32, topk);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % E);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{@intCast(dim)}, 1, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr = mlx.mlx_array_new_data(stacked_t.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const suh = mlx.mlx_array_new_data(stacked_suh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const slots = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(topk)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    kernels.pair_splits_force = 1;
    defer {
        kernels.pair_splits_force = null;
    }
    const inners = try kernels.pairGemv(s, x_arr, suh, suh, tr, tr, slots, @intCast(dim), @intCast(dim), @intCast(topk), @intCast(topk), 0);
    defer _ = mlx.mlx_array_free(inners[0]);
    defer _ = mlx.mlx_array_free(inners[1]);
    try mlx.check(mlx.mlx_array_eval(inners[0]));
    try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(inners[0]));
    try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(inners[1]));
}

test "exl3 fused rows at split-2 match N fused solo" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const suh_meta = parsed.value.object.get("suh").?.object;
    const svh_meta = parsed.value.object.get("svh").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const s0: usize = @intCast(suh_meta.get("data_offsets").?.array.items[0].integer);
    const s1: usize = @intCast(suh_meta.get("data_offsets").?.array.items[1].integer);
    const v0: usize = @intCast(svh_meta.get("data_offsets").?.array.items[0].integer);
    const v1: usize = @intCast(svh_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const suh_bits = std.mem.bytesAsSlice(u16, data[s0..s1]);
    const svh_bits = std.mem.bytesAsSlice(u16, data[v0..v1]);
    const E: usize = 4;
    const dim: usize = 128;
    const topk: usize = 4;
    const rows: usize = 8;
    const tile_n = 8 * 8 * 64;
    const stacked_t = try alloc.alloc(u16, E * tile_n);
    const stacked_suh = try alloc.alloc(u16, E * dim);
    const stacked_svh = try alloc.alloc(u16, E * dim);
    for (0..E) |e| {
        @memcpy(stacked_t[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(stacked_suh[e * dim ..][0..dim], suh_bits);
        @memcpy(stacked_svh[e * dim ..][0..dim], svh_bits);
    }
    var prng = std.Random.DefaultPrng.init(43);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, rows * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const slots_h = try alloc.alloc(u32, rows * topk);
    const scores_h = try alloc.alloc(f32, rows * topk);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % E);
    for (scores_h) |*v| v.* = rnd.float(f32);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr = mlx.mlx_array_new_data(stacked_t.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const suh = mlx.mlx_array_new_data(stacked_suh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const svh = mlx.mlx_array_new_data(stacked_svh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    const slots = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(rows * topk)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const scores = mlx.mlx_array_new_data(scores_h.ptr, &[_]c_int{@intCast(rows * topk)}, 1, .float32);
    defer _ = mlx.mlx_array_free(scores);
    kernels.pair_splits_force = 2;
    defer {
        kernels.pair_splits_force = null;
    }
    const fused = try kernels.moeSwigluFused(s, x_arr, tr, suh, svh, tr, suh, svh, tr, suh, svh, slots, scores, .float16);
    defer _ = mlx.mlx_array_free(fused);
    var c_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_f);
    try mlx.check(mlx.mlx_contiguous(&c_f, fused, false, s));
    try mlx.check(mlx.mlx_array_eval(c_f));
    const sf = mlx.mlx_array_data_float16(c_f) orelse return error.F16Unreadable;
    var r: usize = 0;
    while (r < rows) : (r += 1) {
        const x1 = mlx.mlx_array_new_data(xh[r * dim ..][0..dim].ptr, &[_]c_int{@intCast(dim)}, 1, .float16);
        defer _ = mlx.mlx_array_free(x1);
        const sl = mlx.mlx_array_new_data(slots_h[r * topk ..][0..topk].ptr, &[_]c_int{@intCast(topk)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(sl);
        const sc = mlx.mlx_array_new_data(scores_h[r * topk ..][0..topk].ptr, &[_]c_int{@intCast(topk)}, 1, .float32);
        defer _ = mlx.mlx_array_free(sc);
        const solo = try kernels.moeSwigluFused(s, x1, tr, suh, svh, tr, suh, svh, tr, suh, svh, sl, sc, .float16);
        defer _ = mlx.mlx_array_free(solo);
        var c_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_s);
        try mlx.check(mlx.mlx_contiguous(&c_s, solo, false, s));
        try mlx.check(mlx.mlx_array_eval(c_s));
        const ss = mlx.mlx_array_data_float16(c_s) orelse return error.F16Unreadable;
        for (0..dim) |i| {
            const a: u16 = @bitCast(sf[r * dim + i]);
            const b: u16 = @bitCast(ss[i]);
            try t.expectEqual(b, a);
        }
    }
}

test "exl3 MTP MoE rows stay on the fused decode arm" {
    const t = std.testing;
    try t.expect(!kernels.usesPrefillArm(1));
    try t.expect(!kernels.usesPrefillArm(4));
    try t.expect(!kernels.usesPrefillArm(16));
    try t.expect(kernels.usesPrefillArm(17));
}

fn sortedGemmSmallShape(dec: exl3.Decode) !void {
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const E: usize = 4;
    const dim: usize = 128;
    const n: usize = 8;
    const tile_n = 8 * 8 * 64;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    var prng = std.Random.DefaultPrng.init(47);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, n * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const eids = [_]u32{ 0, 0, 0, 0, 2, 2, 1, 1 };
    const x_arr = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = try host_side.made(mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = try host_side.made(mlx.mlx_array_new_data(&eids, &[_]c_int{@intCast(n)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(eid_a);
    const got = try kernels.innerGemmSorted(s, x_arr, tr_arr, eid_a);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try expectInnerGemmParity(alloc, s, src[0 .. n * dim], xh, &eids, stacked, dim, dim, exl3.Rate.fromK(4), dec);
}

test "exl3 sorted GEMM matches host MUL1 on small shape" {
    try sortedGemmSmallShape(.mul1);
}

test "exl3 sorted GEMM matches host MCG on small shape" {
    try sortedGemmSmallShape(.mcg);
}

test "exl3 a NAX GEMM source the Metal toolchain rejects is declined at the probe, not at prefill" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    mlx.installErrorHandler();
    try t.expect(!mlx.errorPending());
    try t.expect(kernels.buildNaxGemmKernel("this is not metal;", "", "sushi_exl3_probe_bad", mlx.gpuStream()) == null);
    try t.expect(!mlx.errorPending());
    // Exercise the regression: an earlier failed dispatch may already have
    // latched NAX off, but that must not turn this capability check into a pass.
    if (!kernels.gemmNaxAvailable()) return; // the real NAX kernel needs M5-class hardware
    const previous_failure = kernels.gemm_nax_failed;
    defer kernels.gemm_nax_failed = previous_failure;
    kernels.gemm_nax_failed = true;
    try t.expect(kernels.gemmNaxAvailable());
    try t.expect(!kernels.gemmNaxOn());
    const real = kernels.buildNaxGemmKernel(src_f16.GEMM_NAX_SOURCE, kernel_src.naxHeader(.mul1, .w16), "sushi_exl3_k4_gemm_nax", mlx.gpuStream()) orelse return error.TestUnexpectedResult;
    _ = mlx.mlx_fast_metal_kernel_free(real);
    try t.expect(!mlx.errorPending());
}

test "exl3 K3 sorted GEMM matches host MUL1 on small shape" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k3;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const E: usize = 4;
    const dim: usize = 128;
    const n: usize = 8;
    const tile_n = 8 * 8 * 48;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    var prng = std.Random.DefaultPrng.init(47);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, n * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const eids = [_]u32{ 0, 0, 0, 0, 2, 2, 1, 1 };
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 48 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = mlx.mlx_array_new_data(&eids, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_a);
    const got = try kernels.innerGemmSorted(s, x_arr, tr_arr, eid_a);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try expectInnerGemmParity(alloc, s, src[0 .. n * dim], xh, &eids, stacked, dim, dim, exl3.Rate.fromK(3), .mul1);
}

test "exl3 K4 sorted GEMM matches host MUL1 when a run half-fills the second block" {
    // 20-row runs put 16 rows in the first destination and 4 in the second, so
    // the second block's activation reads are the predicated ones.
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const E: usize = 4;
    const dim: usize = 128;
    const n: usize = 40;
    const tile_n = 8 * 8 * 64;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    var prng = std.Random.DefaultPrng.init(61);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, n * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    var eids: [40]u32 = undefined;
    var i: usize = 0;
    while (i < 20) : (i += 1) eids[i] = 0;
    while (i < n) : (i += 1) eids[i] = 2;
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = mlx.mlx_array_new_data(&eids, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_a);
    const got = try kernels.innerGemmSortedWin(s, x_arr, tr_arr, eid_a, 32);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try expectInnerGemmParity(alloc, s, src[0 .. n * dim], xh, &eids, stacked, dim, dim, exl3.Rate.fromK(4), .mul1);
}

test "exl3 K3 sorted GEMM matches host MUL1 on 20-40 row runs" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const fixture = exl3.fixtures.k3;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const E: usize = 4;
    const dim: usize = 128;
    const n: usize = 52;
    const tile_n = 8 * 8 * 48;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    var prng = std.Random.DefaultPrng.init(53);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, n * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    var eids: [52]u32 = undefined;
    var i: usize = 0;
    while (i < 20) : (i += 1) eids[i] = 0;
    while (i < n) : (i += 1) eids[i] = 1;
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 48 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = mlx.mlx_array_new_data(&eids, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_a);
    const got = try kernels.innerGemmSortedWin(s, x_arr, tr_arr, eid_a, 32);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try expectInnerGemmParity(alloc, s, src[0 .. n * dim], xh, &eids, stacked, dim, dim, exl3.Rate.fromK(3), .mul1);
}

test "exl3 sorted GEMM matches host MUL1 with the NAX arm forced off" {
    // On NAX hardware every other sorted-GEMM test takes the NAX arm (out_dim 128), so this bars the non-NAX body there.
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    try t.expect(!kernels.gemmNaxOn());
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const E: usize = 4;
    const dim: usize = 128;
    const tile_n = 8 * 8 * 64;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    const runs = [_]u32{ 7, 32, 5, 18, 40, 10 };
    var n: usize = 0;
    for (runs) |r| n += r;
    const eids = try alloc.alloc(u32, n);
    {
        var off: usize = 0;
        for (runs, 0..) |r, ei| {
            var j: usize = 0;
            while (j < r) : (j += 1) eids[off + j] = @intCast(ei % E);
            off += r;
        }
    }
    var prng = std.Random.DefaultPrng.init(0x5124);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, n * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = mlx.mlx_array_new_data(eids.ptr, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_a);
    for ([_]bool{ true, false }) |aligned| {
        const got = try kernels.innerGemmSortedWinAlign(s, x_arr, tr_arr, eid_a, 32, aligned);
        defer _ = mlx.mlx_array_free(got);
        var contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
        try mlx.check(mlx.mlx_array_eval(contig));
        const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
        errdefer std.debug.print("[exl3-simd-arm] aligned={}\n", .{aligned});
        try expectInnerGemmParity(alloc, s, src[0 .. n * dim], xh, eids, stacked, dim, dim, exl3.Rate.fromK(4), .mul1);
    }
}

test "exl3 aligned GEMM reuses config across nwin" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const E: usize = 4;
    const dim: usize = 128;
    const n: usize = 40;
    const tile_n = 8 * 8 * 64;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    var prng = std.Random.DefaultPrng.init(113);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, n * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    var long_runs: [40]u32 = undefined;
    for (&long_runs) |*v| v.* = 1;
    var short_runs: [40]u32 = undefined;
    for (&short_runs, 0..) |*v, i| v.* = @intCast(i % 4);
    try t.expect(kernels.windowStats(long_runs[0..], 32, true).nwin < kernels.windowStats(short_runs[0..], 32, true).nwin);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_long = mlx.mlx_array_new_data(&long_runs, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_long);
    const eid_short = mlx.mlx_array_new_data(&short_runs, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_short);
    const a_long = try kernels.innerGemmSortedWinAlign(s, x_arr, tr_arr, eid_long, 32, true);
    defer _ = mlx.mlx_array_free(a_long);
    try mlx.check(mlx.mlx_array_eval(a_long));
    const stride_short = try kernels.innerGemmSortedWinAlign(s, x_arr, tr_arr, eid_short, 32, false);
    defer _ = mlx.mlx_array_free(stride_short);
    const aligned_short = try kernels.innerGemmSortedWinAlign(s, x_arr, tr_arr, eid_short, 32, true);
    defer _ = mlx.mlx_array_free(aligned_short);
    var cs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cs);
    var ca = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ca);
    try mlx.check(mlx.mlx_contiguous(&cs, stride_short, false, s));
    try mlx.check(mlx.mlx_contiguous(&ca, aligned_short, false, s));
    try mlx.check(mlx.mlx_array_eval(cs));
    try mlx.check(mlx.mlx_array_eval(ca));
    const as = mlx.mlx_array_data_float16(cs) orelse return error.F16Unreadable;
    const aa = mlx.mlx_array_data_float16(ca) orelse return error.F16Unreadable;
    for (0..n * dim) |j| {
        const bs: u16 = @bitCast(as[j]);
        const ba: u16 = @bitCast(aa[j]);
        try t.expectEqual(bs, ba);
    }
}

test "exl3 fused decode chain matches the indexed chain across the top-k range" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const tm = parsed.value.object.get("trellis").?.object;
    const sm = parsed.value.object.get("suh").?.object;
    const vm = parsed.value.object.get("svh").?.object;
    const t0: usize = @intCast(tm.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(tm.get("data_offsets").?.array.items[1].integer);
    const s0: usize = @intCast(sm.get("data_offsets").?.array.items[0].integer);
    const s1: usize = @intCast(sm.get("data_offsets").?.array.items[1].integer);
    const v0: usize = @intCast(vm.get("data_offsets").?.array.items[0].integer);
    const v1: usize = @intCast(vm.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const suh_bits = std.mem.bytesAsSlice(u16, data[s0..s1]);
    const svh_bits = std.mem.bytesAsSlice(u16, data[v0..v1]);
    const E: usize = 7;
    const dim: usize = 128;
    const tile_n = 8 * 8 * 64;
    const st = try alloc.alloc(u16, E * tile_n);
    const su = try alloc.alloc(u16, E * dim);
    const sv = try alloc.alloc(u16, E * dim);
    for (0..E) |e| {
        @memcpy(st[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(su[e * dim ..][0..dim], suh_bits);
        @memcpy(sv[e * dim ..][0..dim], svh_bits);
    }
    const tr = mlx.mlx_array_new_data(st.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const suh = mlx.mlx_array_new_data(su.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const svh = mlx.mlx_array_new_data(sv.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    var prng = std.Random.DefaultPrng.init(131);
    const rnd = prng.random();
    // The reduce bank is per (row, k) slot: a top-k past its width silently read
    // another slot's partial. Bar is 10x the f16 floor these shapes agree at.
    for ([_]usize{ 17, 32 }) |topk| {
        const xh = try alloc.alloc(u16, dim);
        for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
        const sl = try alloc.alloc(u32, topk);
        const sc = try alloc.alloc(f32, topk);
        for (sl) |*v| v.* = rnd.uintLessThan(u32, @intCast(E));
        for (sc) |*v| v.* = rnd.float(f32);
        const xa = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{@intCast(dim)}, 1, .float16);
        defer _ = mlx.mlx_array_free(xa);
        const sa = mlx.mlx_array_new_data(sl.ptr, &[_]c_int{@intCast(topk)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(sa);
        const ca = mlx.mlx_array_new_data(sc.ptr, &[_]c_int{@intCast(topk)}, 1, .float32);
        defer _ = mlx.mlx_array_free(ca);
        const fused = try kernels.moeSwigluFused(s, xa, tr, suh, svh, tr, suh, svh, tr, suh, svh, sa, ca, .float16);
        defer _ = mlx.mlx_array_free(fused);
        const ref = try kernels.moeSwigluIndexed(s, xa, tr, suh, svh, tr, suh, svh, tr, suh, svh, sa, ca);
        defer _ = mlx.mlx_array_free(ref);
        var cf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cf);
        var cr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cr);
        try mlx.check(mlx.mlx_contiguous(&cf, fused, false, s));
        try mlx.check(mlx.mlx_contiguous(&cr, ref, false, s));
        try mlx.check(mlx.mlx_array_eval(cf));
        try mlx.check(mlx.mlx_array_eval(cr));
        const af = mlx.mlx_array_data_float16(cf) orelse return error.F16Unreadable;
        const ar = mlx.mlx_array_data_float16(cr) orelse return error.F16Unreadable;
        var ss: f64 = 0;
        var refsq: f64 = 0;
        for (0..dim) |j| {
            const a = exl3.f16BitsToF32(@bitCast(af[j]));
            const b = exl3.f16BitsToF32(@bitCast(ar[j]));
            ss += @as(f64, a - b) * @as(f64, a - b);
            refsq += @as(f64, b) * @as(f64, b);
        }
        const rel = @sqrt(ss / @max(refsq, 1e-20));
        if (!(rel < 0.01)) {
            std.debug.print("exl3 topk={d} rel_rms={d:.6}\n", .{ topk, rel });
            return error.TestExpectedEqual;
        }
    }
}

fn fusedChainMatchesHost(fixture: []const u8, rate: exl3.Rate, dec: exl3.Decode) !void {
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const tm = parsed.value.object.get("trellis").?.object;
    const sm = parsed.value.object.get("suh").?.object;
    const vm = parsed.value.object.get("svh").?.object;
    const t0: usize = @intCast(tm.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(tm.get("data_offsets").?.array.items[1].integer);
    const s0: usize = @intCast(sm.get("data_offsets").?.array.items[0].integer);
    const s1: usize = @intCast(sm.get("data_offsets").?.array.items[1].integer);
    const v0: usize = @intCast(vm.get("data_offsets").?.array.items[0].integer);
    const v1: usize = @intCast(vm.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const suh_bits = std.mem.bytesAsSlice(u16, data[s0..s1]);
    const svh_bits = std.mem.bytesAsSlice(u16, data[v0..v1]);
    const E: usize = 4;
    const dim: usize = 128;
    const topk: usize = 4;
    const tile_n = 8 * 8 * rate.halfwords();
    const st = try alloc.alloc(u16, E * tile_n);
    const su = try alloc.alloc(u16, E * dim);
    const sv = try alloc.alloc(u16, E * dim);
    for (0..E) |e| {
        @memcpy(st[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(su[e * dim ..][0..dim], suh_bits);
        @memcpy(sv[e * dim ..][0..dim], svh_bits);
    }
    var prng = std.Random.DefaultPrng.init(211);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, dim);
    const xf = try alloc.alloc(f32, dim);
    for (xh, xf) |*b, *v| {
        b.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
        v.* = exl3.f16BitsToF32(b.*);
    }
    const sl = try alloc.alloc(u32, topk);
    const sc = try alloc.alloc(f32, topk);
    for (sl, 0..) |*v, i| v.* = @intCast(i % E);
    for (sc) |*v| v.* = rnd.float(f32);
    const xa = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{@intCast(dim)}, 1, .float16));
    defer _ = mlx.mlx_array_free(xa);
    const tr = try host_side.made(mlx.mlx_array_new_data(st.ptr, &[_]c_int{ @intCast(E), 8, 8, @intCast(rate.halfwords()) }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr);
    const suh = try host_side.made(mlx.mlx_array_new_data(su.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(suh);
    const svh = try host_side.made(mlx.mlx_array_new_data(sv.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(svh);
    const sa = try host_side.made(mlx.mlx_array_new_data(sl.ptr, &[_]c_int{@intCast(topk)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(sa);
    const ca = try host_side.made(mlx.mlx_array_new_data(sc.ptr, &[_]c_int{@intCast(topk)}, 1, .float32));
    defer _ = mlx.mlx_array_free(ca);
    const fused = try kernels.moeSwigluFused(s, xa, tr, suh, svh, tr, suh, svh, tr, suh, svh, sa, ca, .float16);
    defer _ = mlx.mlx_array_free(fused);
    var cf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cf);
    try mlx.check(mlx.mlx_contiguous(&cf, fused, false, s));
    try mlx.check(mlx.mlx_array_eval(cf));
    const af = mlx.mlx_array_data_float16(cf) orelse return error.F16Unreadable;
    const want = try kernels.moeSwigluHost(alloc, xf, st, su, sv, st, su, sv, st, su, sv, sl, sc, dim, dim, rate.halfwords(), 8, 8, dec);
    var ss: f64 = 0;
    var ref: f64 = 0;
    for (0..dim) |i| {
        const a: f64 = @floatCast(af[i]);
        const b: f64 = want[i];
        ss += (a - b) * (a - b);
        ref += b * b;
    }
    const rel = @sqrt(ss / @max(ref, 1e-20));
    if (!(rel < 0.005)) {
        std.debug.print("exl3 host oracle rel_rms={d:.6}\n", .{rel});
        return error.TestExpectedEqual;
    }
}

test "exl3 fused decode chain matches the host SwiGLU reference" {
    try fusedChainMatchesHost(exl3.fixtures.k4, exl3.Rate.fromK(4), .mul1);
}

test "exl3 fused decode chain matches the host SwiGLU reference under MCG" {
    try fusedChainMatchesHost(exl3.fixtures.k4, exl3.Rate.fromK(4), .mcg);
}

test "exl3 fused decode chain matches the host SwiGLU reference at K2.5 MCG" {
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg, .{ .n = 40 }, .mcg);
}

test "exl3 fused decode chain matches the host SwiGLU reference at a narrowed codeword window" {
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg, .{ .n = 40 }, .{ .codebook = .mcg, .window = .w12 });
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg_w12, .{ .n = 40 }, .{ .codebook = .mcg, .window = .w12 });
    try fusedChainMatchesHost(exl3.fixtures.k4, exl3.Rate.fromK(4), .{ .codebook = .mul1, .window = .w14 });
}

test "exl3 fused decode chain matches the host SwiGLU reference below window 12" {
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg, .{ .n = 40 }, .{ .codebook = .mcg, .window = .w10 });
}

test "exl3 cooperative indexed GEMV matches host MCG tile decode at K4 K3 K2" {
    for (0..kernels.PARITY_SEEDS) |i| {
        try indexedParity(exl3.Rate.fromK(4), 128, 128, 4, 10, 23 + i, .mcg);
        try indexedParity(exl3.Rate.fromK(3), 128, 128, 4, 10, 1201 + i, .mcg);
        try indexedParity(exl3.Rate.fromK(2), 128, 128, 4, 10, 1301 + i, .mcg);
    }
}

test "exl3 cooperative indexed GEMV matches the host tile decode at a fractional rate" {
    for (0..kernels.PARITY_SEEDS) |i| {
        try indexedParity(.{ .n = 40 }, 128, 128, 4, 10, 1401 + i, .mcg);
        try indexedParity(.{ .n = 44 }, 128, 128, 4, 10, 1501 + i, .mcg);
    }
    try indexedParity(.{ .n = 40 }, 2560, 640, 4, 10, 43, .mul1);
    try indexedParity(.{ .n = 44 }, 2560, 640, 4, 10, 47, .mul1);
}

/// The w12 fixture through the Metal indexed GEMV, scored against sashimi's
/// own reference decode (the fixture's `inner`) rather than against our host
/// decoder — the one bar that certifies the narrowed-window convention on the
/// GPU end to end.
fn indexedGemvMatchesFixtureInner(fixture: []const u8, rate: exl3.Rate, dec: exl3.Decode) !void {
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, fixture[8 .. 8 + header_len], .{});
    defer parsed.deinit();
    const data = fixture[8 + header_len ..];
    const span = struct {
        fn of(root: std.json.Value, name: []const u8, blob: []const u8) []align(1) const u16 {
            const off = root.object.get(name).?.object.get("data_offsets").?.array.items;
            const a: usize = @intCast(off[0].integer);
            const b: usize = @intCast(off[1].integer);
            return std.mem.bytesAsSlice(u16, blob[a..b]);
        }
    };
    const trellis_bits = span.of(parsed.value, "trellis", data);
    const inner_bits = span.of(parsed.value, "inner", data);

    const E: usize = 3;
    const dim: usize = 128;
    const rows: usize = 6;
    const tile_n = 8 * 8 * rate.halfwords();
    const stacked = try alloc.alloc(u16, E * tile_n);
    const w = try alloc.alloc(u16, E * dim * dim);
    for (0..E) |e| {
        @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(w[e * dim * dim ..][0 .. dim * dim], inner_bits);
    }
    var prng = std.Random.DefaultPrng.init(307);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, rows * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const eids = try alloc.alloc(u32, rows);
    for (eids, 0..) |*v, i| v.* = @intCast(i % E);

    const x_arr = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = try host_side.made(mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, @intCast(rate.halfwords()) }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr_arr);
    const slots = try host_side.made(mlx.mlx_array_new_data(eids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots);
    const got = try kernels.indexedGemvCoopF16(s, x_arr, tr_arr, slots);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try kernels.reportGemmParity(try measureInnerGemmParityOn(alloc, s, src[0 .. rows * dim], xh, eids, w, dim, dim));
}

test "exl3 indexed GEMV decodes the w12 fixture to sashimi's own inner weights" {
    try indexedGemvMatchesFixtureInner(exl3.fixtures.k2p5_mcg_w12, .{ .n = 40 }, .{ .codebook = .mcg, .window = .w12 });
}

test "exl3 cooperative indexed GEMV matches the host tile decode at a narrowed codeword window" {
    for (0..kernels.PARITY_SEEDS) |i| {
        try indexedParity(.{ .n = 40 }, 128, 128, 4, 10, 1601 + i, .{ .codebook = .mcg, .window = .w12 });
        // K4 takes the packed fast branch, which decodes through the same helper.
        try indexedParity(exl3.Rate.fromK(4), 128, 128, 4, 10, 1701 + i, .{ .codebook = .mul1, .window = .w12 });
        try indexedParity(.{ .n = 40 }, 128, 128, 4, 10, 1801 + i, .{ .codebook = .mcg, .window = .w14 });
    }
}

test "exl3 cooperative indexed GEMV matches the host tile decode below window 12" {
    for (0..kernels.PARITY_SEEDS) |i| {
        try indexedParity(.{ .n = 40 }, 128, 128, 4, 10, 1901 + i, .{ .codebook = .mcg, .window = .w10 });
    }
}

/// One sorted-GEMM arm (NAX where the shape and silicon allow, else the SIMD
/// body) against the host tile decode, at whatever rate the trellis names.
fn sortedGemmParityStats(rate: exl3.Rate, dec: exl3.Decode, win: c_int, seed: u64, mutate: kernels.Exl3Mutation) !kernels.Exl3GemmParityStats {
    return sortedGemmParityShape(rate, dec, win, seed, mutate, .{});
}

/// Unequal widths catch a swapped stride a square shape hides; `aligned = false` packs
/// several runs into one window.
const ParityShape = struct { in_dim: usize = 128, out_dim: usize = 128, aligned: bool = true };

fn sortedGemmParityShape(rate: exl3.Rate, dec: exl3.Decode, win: c_int, seed: u64, mutate: kernels.Exl3Mutation, shape: ParityShape) !kernels.Exl3GemmParityStats {
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const E: usize = 4;
    const in_dim = shape.in_dim;
    const out_dim = shape.out_dim;
    const packed_n = rate.halfwords();
    const tile_n = (in_dim / 16) * (out_dim / 16) * packed_n;
    const stacked = try alloc.alloc(u16, E * tile_n);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (stacked) |*v| v.* = @truncate(rnd.int(u32));
    const runs = [_]u32{ 7, 32, 5, 18, 40, 10 };
    var rows: usize = 0;
    for (runs) |r| rows += r;
    const eids = try alloc.alloc(u32, rows);
    {
        var off: usize = 0;
        for (runs, 0..) |r, ei| {
            var j: usize = 0;
            while (j < r) : (j += 1) eids[off + j] = @intCast(ei % E);
            off += r;
        }
    }
    const xh = try alloc.alloc(u16, rows * in_dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const x_arr = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = try host_side.made(mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(packed_n) }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = try host_side.made(mlx.mlx_array_new_data(eids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(eid_a);
    const got = try kernels.innerGemmSortedWinAlign(s, x_arr, tr_arr, eid_a, win, shape.aligned);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    if (mutate == .codeword) stacked[tile_n / 2] ^= 0x40;
    return measureInnerGemmParity(alloc, s, src[0 .. rows * out_dim], xh, eids, stacked, in_dim, out_dim, rate, kernels.mutatedDecode(dec, mutate));
}

const GemmArmSpec = struct {
    simd_only: bool = false,
    simdmat: ?bool = null,
    check_funnel: enum { none, nax_or_simdmat, nax_and_simdmat } = .none,
    expect_funnel: bool = true,
};

/// Runs multiple sorted-GEMM arms over the SAME fixture, batch-evaluating all GPU outputs together
/// and computing the host f64 truth + MLX composite reference ONCE.
fn sortedGemmParityArms(rate: exl3.Rate, dec: exl3.Decode, win: c_int, seed: u64, shape: ParityShape, arms: []const GemmArmSpec) !void {
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    defer kernels.gemm_simdmat_force = null;
    const t = std.testing;
    const ms = mlx.gpuStream();
    if (!mlx.streamIsGpu(ms)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const E: usize = 4;
    const in_dim = shape.in_dim;
    const out_dim = shape.out_dim;
    const packed_n = rate.halfwords();
    const tile_n = (in_dim / 16) * (out_dim / 16) * packed_n;
    const stacked = try alloc.alloc(u16, E * tile_n);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (stacked) |*v| v.* = @truncate(rnd.int(u32));
    const runs = [_]u32{ 7, 32, 5, 18, 40, 10 };
    var rows: usize = 0;
    for (runs) |r| rows += r;
    const eids = try alloc.alloc(u32, rows);
    {
        var off: usize = 0;
        for (runs, 0..) |r, ei| {
            var j: usize = 0;
            while (j < r) : (j += 1) eids[off + j] = @intCast(ei % E);
            off += r;
        }
    }
    const xh = try alloc.alloc(u16, rows * in_dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);

    var got_slices: [4][]const f16 = undefined;
    var made: usize = 0;
    {
        const prev_eng = mlx.engine.enabled;
        defer mlx.engine.enabled = prev_eng;
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        defer side_cache.dropAll(1);

        const x_arr = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .float16));
        defer _ = mlx.mlx_array_free(x_arr);
        const tr_arr = try host_side.made(mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(packed_n) }, 4, .uint16));
        defer _ = mlx.mlx_array_free(tr_arr);
        const eid_a = try host_side.made(mlx.mlx_array_new_data(eids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(eid_a);

        var contigs: [4]mlx.mlx_array = undefined;
        defer for (contigs[0..made]) |c| {
            _ = mlx.mlx_array_free(c);
        };
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        for (arms) |arm| {
            var env: kernels.SimdOnly = .{};
            if (arm.simd_only) env.force();
            defer if (arm.simd_only) env.restore();
            kernels.gemm_simdmat_force = arm.simdmat;
            if (arm.check_funnel != .none) kernels.funnel_engaged = @splat(false);
            const got = try kernels.innerGemmSortedWinAlign(s, x_arr, tr_arr, eid_a, win, shape.aligned);
            defer _ = mlx.mlx_array_free(got);
            switch (arm.check_funnel) {
                .none => {},
                .nax_or_simdmat => {
                    const fa: kernels.FunnelArm = if (kernels.gemmNaxOn()) .nax else .simdmat;
                    try t.expectEqual(arm.expect_funnel, kernels.funnel_engaged[@backingInt(fa)]);
                },
                .nax_and_simdmat => {
                    const expect_nax = !arm.simd_only and kernels.gemmNaxAvailable();
                    try t.expectEqual(expect_nax, kernels.funnel_engaged[@backingInt(kernels.FunnelArm.nax)]);
                    try t.expectEqual(!expect_nax and (arm.simdmat orelse true), kernels.funnel_engaged[@backingInt(kernels.FunnelArm.simdmat)]);
                },
            }
            contigs[made] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&contigs[made], got, false, s));
            try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, contigs[made]));
            made += 1;
        }
        try mlx.check(mlx.mlx_eval(eval_vec));
        for (0..made) |i| {
            const ptr = mlx.mlx_array_data_float16(contigs[i]) orelse return error.F16Unreadable;
            got_slices[i] = try alloc.dupe(f16, ptr[0 .. rows * out_dim]);
        }
    }
    const w = try dequantStacked(alloc, stacked, in_dim, out_dim, rate, dec);
    var stats: [4]kernels.Exl3GemmParityStats = undefined;
    try measureInnerGemmParityMulti(alloc, ms, got_slices[0..made], xh, eids, w, in_dim, out_dim, stats[0..made]);
    for (stats[0..made]) |st| try kernels.reportGemmParity(st);
}

fn sortedGemmParity(rate: exl3.Rate, dec: exl3.Decode, win: c_int, seed: u64) !void {
    try sortedGemmParityArms(rate, dec, win, seed, .{}, &.{.{}});
}

test "exl3 sorted GEMM matches the host tile decode at a fractional rate" {
    for (0..kernels.PARITY_SEEDS) |i| {
        try sortedGemmParity(.{ .n = 40 }, .mcg, 32, 101 + i);
        try sortedGemmParity(.{ .n = 44 }, .mul1, 32, 201 + i);
        try sortedGemmParity(.{ .n = 42 }, .{ .codebook = .mcg, .window = .w15 }, 32, 251 + i);
        try sortedGemmParity(.{ .n = 42 }, .{ .codebook = .mcg, .window = .w12 }, 16, 271 + i);
        try sortedGemmParity(exl3.Rate.fromK(4), .mul1, 16, 301 + i);
    }
}

test "exl3 sorted GEMM matches the host tile decode at a fractional rate with the NAX arm off" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    try t.expect(!kernels.gemmNaxOn());
    for (0..kernels.PARITY_SEEDS) |i| {
        try sortedGemmParity(.{ .n = 40 }, .mcg, 32, 401 + i);
        try sortedGemmParity(.{ .n = 44 }, .mul1, 16, 501 + i);
    }
}

test "exl3 sorted GEMM matches the host tile decode at a narrowed codeword window" {
    for (0..kernels.PARITY_SEEDS) |i| {
        try sortedGemmParity(.{ .n = 40 }, .{ .codebook = .mcg, .window = .w12 }, 32, 601 + i);
        try sortedGemmParity(exl3.Rate.fromK(4), .{ .codebook = .mul1, .window = .w12 }, 16, 701 + i);
        try sortedGemmParity(.{ .n = 40 }, .{ .codebook = .mcg, .window = .w14 }, 16, 801 + i);
    }
}

test "exl3 the GEMM parity bar convicts a wrong window and a wrong codeword" {
    // The bar has to fail on a wrong arm, not only pass on a right one: run
    // the real kernel and give the reference a decode the arm did not use.
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    for ([_]kernels.Exl3Mutation{ .window, .codeword }) |m| {
        for ([_]exl3.Decode{ .mcg, .{ .codebook = .mul1, .window = .w12 } }) |dec| {
            const st = try sortedGemmParityStats(.{ .n = 40 }, dec, 16, 901, m);
            try std.testing.expect(kernels.exl3GemmParityVerdict(st.finite, st.kern_max, st.rms_kern, st.rms_comp, st.ceiling) != null);
        }
        // Again at the production reduction width, where the ceiling is widest.
        const wide = try indexedParityStats(exl3.Rate.fromK(4), 2560, 640, 4, 10, 907, .mul1, m);
        try std.testing.expect(kernels.exl3GemmParityVerdict(wide.finite, wide.kern_max, wide.rms_kern, wide.rms_comp, wide.ceiling) != null);
    }
}

test "exl3 sorted GEMM matches the host tile decode at a narrowed window with the NAX arm off" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    try t.expect(!kernels.gemmNaxOn());
    for (0..kernels.PARITY_SEEDS) |i| {
        try sortedGemmParity(.{ .n = 40 }, .{ .codebook = .mcg, .window = .w12 }, 32, 1001 + i);
        try sortedGemmParity(exl3.Rate.fromK(4), .{ .codebook = .mul1, .window = .w14 }, 16, 1101 + i);
    }
}

test "exl3 sorted GEMM: the simdgroup-matrix body and the scalar body both match the host tile decode" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const w15: exl3.Decode = .{ .codebook = .mcg, .window = .w15 };
    const w12: exl3.Decode = .{ .codebook = .mcg, .window = .w12 };
    const smat_only = [_]GemmArmSpec{.{ .simd_only = true, .simdmat = true }};
    const scalar_only = [_]GemmArmSpec{.{ .simd_only = true, .simdmat = false }};
    kernels.gemm_simdmat_engaged = false;
    kernels.funnel_engaged = @splat(false);
    try sortedGemmParityArms(.{ .n = 36 }, w12, 32, 2001, .{}, &smat_only);
    try sortedGemmParityArms(.{ .n = 40 }, w12, 16, 1401, .{}, &smat_only);
    try sortedGemmParityArms(.{ .n = 42 }, w15, 32, 2301, .{}, &smat_only);
    try sortedGemmParityArms(.{ .n = 44 }, .mul1, 32, 1601, .{}, &smat_only);
    try sortedGemmParityArms(.{ .n = 48 }, w15, 32, 1701, .{ .aligned = false }, &smat_only);
    try sortedGemmParityArms(.{ .n = 48 }, w15, 32, 1801, .{ .in_dim = 2560, .out_dim = 640 }, &smat_only);
    try sortedGemmParityArms(exl3.Rate.fromK(4), w15, 32, 1901, .{ .in_dim = 640, .out_dim = 2560, .aligned = false }, &smat_only);
    try t.expect(kernels.gemm_simdmat_engaged);
    try t.expect(kernels.funnel_engaged[@backingInt(kernels.FunnelArm.simdmat)]);

    kernels.gemm_simdmat_engaged = false;
    kernels.funnel_engaged = @splat(false);
    try sortedGemmParityArms(.{ .n = 40 }, w12, 16, 1401, .{}, &scalar_only);
    try sortedGemmParityArms(.{ .n = 42 }, w15, 32, 2301, .{}, &scalar_only);
    try sortedGemmParityArms(.{ .n = 48 }, w15, 32, 1801, .{ .in_dim = 2560, .out_dim = 640 }, &scalar_only);
    try sortedGemmParityArms(exl3.Rate.fromK(4), w15, 32, 1901, .{ .in_dim = 640, .out_dim = 2560, .aligned = false }, &scalar_only);
    try t.expect(!kernels.gemm_simdmat_engaged);
    try t.expect(!kernels.funnel_engaged[@backingInt(kernels.FunnelArm.simdmat)]);

    try sortedGemmParityArms(.{ .n = 36 }, w12, 32, 2101, .{ .in_dim = 4096, .out_dim = 2048 }, &smat_only);
    try sortedGemmParityArms(.{ .n = 36 }, w12, 16, 2201, .{ .in_dim = 2048, .out_dim = 4096, .aligned = false }, &smat_only);
}

// Tile-major moves only a GEMM's first tile and its k stride: a fractional rate and K4's NAX fragment, on a run
// that crosses a window. The pack order's GEMM is held to the host decode.
test "exl3 sorted GEMM: tile-major tiles write the pack order's bytes in the NAX, simdgroup-matrix and scalar bodies" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    defer kernels.gemm_simdmat_force = null;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7131);
    const rnd = prng.random();
    const experts: usize = 5;
    for ([_]exl3.Decode{exl3.Decode.tabled(.spec1, .w15)}) |dec| {
        kernels.setDecodeParams(dec);
        for ([_]u32{ 40, 64 }) |n| {
            for ([_][2]usize{.{ 384, 640 }}) |shape| {
                const it = shape[0] / 16;
                const ot = shape[1] / 16;
                const per = it * ot * n;
                const pack = try alloc.alloc(u16, experts * per);
                for (pack) |*v| v.* = @truncate(rnd.int(u32));
                const major = try alloc.alloc(u16, pack.len);
                for (0..experts) |e| @import("layout.zig").tileMajor(u16, major[e * per ..][0..per], pack[e * per ..][0..per], it, ot, n);
                const dims = [_]c_int{ @intCast(experts), @intCast(it), @intCast(ot), @intCast(n) };
                const tr_pack = try host_side.made(mlx.mlx_array_new_data(pack.ptr, &dims, 4, .uint16));
                defer _ = mlx.mlx_array_free(tr_pack);
                const tr_major = try host_side.made(mlx.mlx_array_new_data(major.ptr, &dims, 4, .uint16));
                defer _ = mlx.mlx_array_free(tr_major);
                for ([_]usize{40}) |rows| {
                    const ids = try alloc.alloc(u32, rows);
                    for (ids) |*v| v.* = rnd.uintLessThan(u32, @intCast(experts));
                    std.mem.sort(u32, ids, {}, std.sort.asc(u32));
                    const eids = try host_side.made(mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32));
                    defer _ = mlx.mlx_array_free(eids);
                    const xh = try alloc.alloc(u16, rows * shape[0]);
                    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) - 0.5);
                    const x = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(shape[0]) }, 2, .float16));
                    defer _ = mlx.mlx_array_free(x);
                    const tab = try kernels.gemmWindowTable(s, eids, @intCast(rows), 32, true);
                    defer _ = mlx.mlx_array_free(tab.starts);
                    defer _ = mlx.mlx_array_free(tab.nlives);
                    var wants: [3]mlx.mlx_array = undefined;
                    var gots: [3]mlx.mlx_array = undefined;
                    var n_bodies: usize = 0;
                    defer for (0..n_bodies) |bi| {
                        _ = mlx.mlx_array_free(wants[bi]);
                        _ = mlx.mlx_array_free(gots[bi]);
                    };
                    const eval_vec = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(eval_vec);
                    for (0..3) |body| {
                        var env: kernels.SimdOnly = .{};
                        if (body > 0) env.force();
                        defer if (body > 0) env.restore();
                        kernels.gemm_simdmat_force = body == 1;
                        if (body == 0 and !kernels.gemmNaxOn()) continue;
                        const want = try kernels.innerGemmSortedTableOrdered(s, x, tr_pack, eids, 32, true, tab, .pack);
                        defer _ = mlx.mlx_array_free(want);
                        const got = try kernels.innerGemmSortedTableOrdered(s, x, tr_major, eids, 32, true, tab, .tile_major);
                        defer _ = mlx.mlx_array_free(got);
                        wants[n_bodies] = mlx.mlx_array_new();
                        gots[n_bodies] = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_contiguous(&wants[n_bodies], want, false, s));
                        try mlx.check(mlx.mlx_contiguous(&gots[n_bodies], got, false, s));
                        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, wants[n_bodies]));
                        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, gots[n_bodies]));
                        n_bodies += 1;
                    }
                    try mlx.check(mlx.mlx_eval(eval_vec));
                    for (0..n_bodies) |bi| {
                        const len = mlx.mlx_array_size(wants[bi]) * mlx.mlx_array_itemsize(wants[bi]);
                        const pw: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(wants[bi]) orelse return error.Unreadable);
                        const pg: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(gots[bi]) orelse return error.Unreadable);
                        try t.expectEqualSlices(u8, pw[0..len], pg[0..len]);
                    }
                }
            }
        }
    }
}

fn moeDecodeArm(s: mlx.mlx_stream, f: *const kernels.MoeFixture) !mlx.mlx_array {
    const a = f.arrays;
    return kernels.moeSwigluFused(s, a[8], a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], .float16);
}

/// The prefill arm against the host tile decode of the SAME routing: the only
/// oracle here that shares no kernel with what it scores.
fn moePrefillMatchesHost(c: kernels.MoeCase) !void {
    kernels.setDecodeParams(c.dec);
    defer kernels.setDecodeParams(.mul1);
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try kernels.moeFixture(alloc, c);
    defer f.deinit();
    const pre = try kernels.moePrefillArm(s, &f, c.topk);
    defer _ = mlx.mlx_array_free(pre);
    var cp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cp);
    const got = try kernels.evalF16(s, pre, &cp);
    const want = try alloc.alloc(f16, c.rows * c.hidden);
    if (c.rows >= 8) {
        const n_active: usize = @min(c.rows, 8);
        const Ctx = struct {
            fx: []const f32,
            gate_t: []const u16,
            suh_h: []const u16,
            svh_i: []const u16,
            up_t: []const u16,
            down_t: []const u16,
            suh_i: []const u16,
            svh_h: []const u16,
            slots: []const u32,
            scores: []const f32,
            want: []f16,
            topk: usize,
            hidden: usize,
            inter: usize,
            halfwords: usize,
            hidden_blocks: usize,
            inter_blocks: usize,
            dec: exl3.Decode,
            fn run(ctx: *const @This(), start: usize, end: usize, err_out: *?anyerror) void {
                var w_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
                defer w_arena.deinit();
                var r = start;
                while (r < end) : (r += 1) {
                    _ = w_arena.reset(.{ .retain_with_limit = 2 * 1024 * 1024 });
                    const y = kernels.moeSwigluHost(
                        w_arena.allocator(),
                        ctx.fx[r * ctx.hidden ..][0..ctx.hidden],
                        ctx.gate_t,
                        ctx.suh_h,
                        ctx.svh_i,
                        ctx.up_t,
                        ctx.suh_h,
                        ctx.svh_i,
                        ctx.down_t,
                        ctx.suh_i,
                        ctx.svh_h,
                        ctx.slots[r * ctx.topk ..][0..ctx.topk],
                        ctx.scores[r * ctx.topk ..][0..ctx.topk],
                        ctx.hidden,
                        ctx.inter,
                        ctx.halfwords,
                        ctx.hidden_blocks,
                        ctx.inter_blocks,
                        ctx.dec,
                    ) catch |e| {
                        err_out.* = e;
                        return;
                    };
                    for (y, 0..) |v, i| ctx.want[r * ctx.hidden + i] = @floatCast(v);
                }
            }
        };
        const ctx = Ctx{
            .fx = f.xf,
            .gate_t = f.gate_t,
            .suh_h = f.suh_h,
            .svh_i = f.svh_i,
            .up_t = f.up_t,
            .down_t = f.down_t,
            .suh_i = f.suh_i,
            .svh_h = f.svh_h,
            .slots = f.slots,
            .scores = f.scores,
            .want = want,
            .topk = c.topk,
            .hidden = c.hidden,
            .inter = c.inter,
            .halfwords = c.rate.halfwords(),
            .hidden_blocks = c.hidden / 16,
            .inter_blocks = c.inter / 16,
            .dec = c.dec,
        };
        var errs: [8]?anyerror = @splat(null);
        var threads: [8]std.Thread = undefined;
        var spawned: usize = 0;
        var i: usize = 0;
        while (i < n_active) : (i += 1) {
            const start = (c.rows * i) / n_active;
            const end = (c.rows * (i + 1)) / n_active;
            if (end == c.rows) break;
            const th = std.Thread.spawn(.{}, Ctx.run, .{ &ctx, start, end, &errs[i] }) catch {
                Ctx.run(&ctx, start, end, &errs[i]);
                continue;
            };
            threads[spawned] = th;
            spawned += 1;
        }
        const final_start = (c.rows * (n_active - 1)) / n_active;
        Ctx.run(&ctx, final_start, c.rows, &errs[n_active - 1]);
        for (threads[0..spawned]) |th| th.join();
        for (errs[0..n_active]) |maybe_err| {
            if (maybe_err) |e| return e;
        }
    } else {
        for (0..c.rows) |r| {
            const y = try kernels.moeSwigluHost(
                alloc,
                f.xf[r * c.hidden ..][0..c.hidden],
                f.gate_t,
                f.suh_h,
                f.svh_i,
                f.up_t,
                f.suh_h,
                f.svh_i,
                f.down_t,
                f.suh_i,
                f.svh_h,
                f.slots[r * c.topk ..][0..c.topk],
                f.scores[r * c.topk ..][0..c.topk],
                c.hidden,
                c.inter,
                c.rate.halfwords(),
                c.hidden / 16,
                c.inter / 16,
                c.dec,
            );
            for (y, 0..) |v, i| want[r * c.hidden + i] = @floatCast(v);
        }
    }
    try expectRelRms(got[0 .. c.rows * c.hidden], want, 0.02);
}

/// The SwiGLU every EXL3 arm approximates, carried end to end in f32: the
/// stored weights are f16 but nothing between them is. `moeSwigluHost` mirrors
/// the kernels' own f16 stores, so it cannot say whether one of them saturated.
const Exl3F32Peaks = struct { g: f64 = 0, u: f64 = 0, mid: f64 = 0, down_inner: f64 = 0 };

const DecodedExperts = struct {
    gate: []?[]f32,
    up: []?[]f32,
    down: []?[]f32,

    fn init(alloc: std.mem.Allocator, e: usize) !DecodedExperts {
        const gate = try alloc.alloc(?[]f32, e);
        const up = try alloc.alloc(?[]f32, e);
        const down = try alloc.alloc(?[]f32, e);
        @memset(gate, null);
        @memset(up, null);
        @memset(down, null);
        return .{ .gate = gate, .up = up, .down = down };
    }

    fn decodeInto(w: []f32, tr: []const u16, in_f: usize, out_f: usize, rate: exl3.Rate, dec: exl3.Decode) void {
        var tile: [exl3.TILE_VALUES]u16 = undefined;
        const ot = out_f / 16;
        const nh = rate.halfwords();
        for (0..in_f / 16) |tk| for (0..ot) |tn| {
            exl3.decodeTile(tr[(tk * ot + tn) * nh ..][0..nh], rate, dec, &tile);
            for (0..16) |r| for (0..16) |cc| {
                w[(tk * 16 + r) * out_f + tn * 16 + cc] = exl3.f16BitsToF32(tile[r * 16 + cc]);
            };
        };
    }

    fn decode(alloc: std.mem.Allocator, slot: *?[]f32, tr: []const u16, in_f: usize, out_f: usize, rate: exl3.Rate, dec: exl3.Decode) ![]const f32 {
        if (slot.*) |w| return w;
        const w = try alloc.alloc(f32, in_f * out_f);
        decodeInto(w, tr, in_f, out_f, rate, dec);
        slot.* = w;
        return w;
    }

    fn predecodeActive(self: *DecodedExperts, alloc: std.mem.Allocator, f: *const kernels.MoeFixture, c: kernels.MoeCase, slots: []const u32) !void {
        const nh = c.rate.halfwords();
        const gu_tile = (c.hidden / 16) * (c.inter / 16) * nh;
        const Job = struct { dst: []f32, tr: []const u16, in_f: usize, out_f: usize };
        var jobs = std.ArrayList(Job).empty;
        defer jobs.deinit(alloc);
        for (slots) |e| {
            if (self.gate[e] == null) {
                const w = try alloc.alloc(f32, c.hidden * c.inter);
                self.gate[e] = w;
                try jobs.append(alloc, .{ .dst = w, .tr = f.gate_t[e * gu_tile ..][0..gu_tile], .in_f = c.hidden, .out_f = c.inter });
            }
            if (self.up[e] == null) {
                const w = try alloc.alloc(f32, c.hidden * c.inter);
                self.up[e] = w;
                try jobs.append(alloc, .{ .dst = w, .tr = f.up_t[e * gu_tile ..][0..gu_tile], .in_f = c.hidden, .out_f = c.inter });
            }
            if (self.down[e] == null) {
                const w = try alloc.alloc(f32, c.inter * c.hidden);
                self.down[e] = w;
                try jobs.append(alloc, .{ .dst = w, .tr = f.down_t[e * gu_tile ..][0..gu_tile], .in_f = c.inter, .out_f = c.hidden });
            }
        }
        if (jobs.items.len == 0) return;
        const Ctx = struct {
            jobs: []const Job,
            start: usize,
            end: usize,
            rate: exl3.Rate,
            dec: exl3.Decode,

            fn run(ctx: *const @This()) void {
                for (ctx.jobs[ctx.start..ctx.end]) |j| {
                    decodeInto(j.dst, j.tr, j.in_f, j.out_f, ctx.rate, ctx.dec);
                }
            }
        };
        const n_active: usize = @min(jobs.items.len, 8);
        var ctxs: [8]Ctx = undefined;
        var threads: [8]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..n_active) |i| {
            const lo = (jobs.items.len * i) / n_active;
            const hi = (jobs.items.len * (i + 1)) / n_active;
            ctxs[i] = .{ .jobs = jobs.items, .start = lo, .end = hi, .rate = c.rate, .dec = c.dec };
            if (i + 1 < n_active) {
                threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
                    ctxs[i].run();
                    continue;
                };
                spawned += 1;
            }
        }
        ctxs[n_active - 1].run();
        for (threads[0..spawned]) |th| th.join();
    }
};

fn exl3SwigluF32WithScratch(
    x: []const f32,
    f: *const kernels.MoeFixture,
    c: kernels.MoeCase,
    slots: []const u32,
    scores: []const f32,
    peaks: *Exl3F32Peaks,
    out: []f32,
    decoded: *const DecodedExperts,
    t_h: []f32,
    t_i: []f32,
    gy: []f32,
    uy: []f32,
    dy: []f32,
) !void {
    @memset(out, 0);
    const proj = struct {
        fn run(src: []const f32, w: []const f32, suh: []const u16, svh: []const u16, in_f: usize, out_f: usize, scratch: []f32, dst: []f32) void {
            for (src, suh, scratch) |v, sb, *d| d.* = v * exl3.f16BitsToF32(sb);
            var b: usize = 0;
            while (b < in_f) : (b += exl3.HAD_DIM) {
                var vec: [exl3.HAD_DIM]f32 = scratch[b..][0..exl3.HAD_DIM].*;
                exl3.hadamard128(&vec);
                @memcpy(scratch[b..][0..exl3.HAD_DIM], &vec);
            }
            @memset(dst, 0);
            for (0..in_f) |k| {
                const xv8: @Vector(8, f32) = @splat(scratch[k]);
                const wrow = w[k * out_f ..][0..out_f];
                var col: usize = 0;
                while (col + 8 <= out_f) : (col += 8) {
                    const wv: @Vector(8, f32) = wrow[col..][0..8].*;
                    var d: @Vector(8, f32) = dst[col..][0..8].*;
                    d += xv8 * wv;
                    dst[col..][0..8].* = d;
                }
                while (col + 4 <= out_f) : (col += 4) {
                    const xv4: @Vector(4, f32) = @splat(scratch[k]);
                    const wv: @Vector(4, f32) = wrow[col..][0..4].*;
                    var d: @Vector(4, f32) = dst[col..][0..4].*;
                    d += xv4 * wv;
                    dst[col..][0..4].* = d;
                }
                while (col < out_f) : (col += 1) dst[col] += scratch[k] * wrow[col];
            }
            var ob: usize = 0;
            while (ob < out_f) : (ob += exl3.HAD_DIM) {
                var vec: [exl3.HAD_DIM]f32 = dst[ob..][0..exl3.HAD_DIM].*;
                exl3.hadamard128(&vec);
                @memcpy(dst[ob..][0..exl3.HAD_DIM], &vec);
            }
            for (dst, svh) |*v, sb| v.* *= exl3.f16BitsToF32(sb);
        }
    }.run;
    for (slots, scores) |e, w| {
        const gw = decoded.gate[e] orelse return error.MissingDecodedExpert;
        const uw = decoded.up[e] orelse return error.MissingDecodedExpert;
        const dw = decoded.down[e] orelse return error.MissingDecodedExpert;
        proj(x, gw, f.suh_h[e * c.hidden ..][0..c.hidden], f.svh_i[e * c.inter ..][0..c.inter], c.hidden, c.inter, t_h, gy);
        proj(x, uw, f.suh_h[e * c.hidden ..][0..c.hidden], f.svh_i[e * c.inter ..][0..c.inter], c.hidden, c.inter, t_h, uy);
        for (gy, uy) |*g, u| {
            peaks.g = @max(peaks.g, @abs(@as(f64, g.*)));
            peaks.u = @max(peaks.u, @abs(@as(f64, u)));
            g.* = (g.* / (1.0 + @exp(-g.*))) * u;
            peaks.mid = @max(peaks.mid, @abs(@as(f64, g.*)));
        }
        proj(gy, dw, f.suh_i[e * c.inter ..][0..c.inter], f.svh_h[e * c.hidden ..][0..c.hidden], c.inter, c.hidden, t_i, dy);
        for (dy) |v| peaks.down_inner = @max(peaks.down_inner, @abs(@as(f64, v)));
        for (out, dy) |*o, v| o.* += w * v;
    }
}

fn exl3SwigluF32(
    alloc: std.mem.Allocator,
    x: []const f32,
    f: *const kernels.MoeFixture,
    c: kernels.MoeCase,
    slots: []const u32,
    scores: []const f32,
    peaks: *Exl3F32Peaks,
    out: []f32,
    decoded: *DecodedExperts,
) !void {
    const n = c.rate.halfwords();
    const gu_tile = (c.hidden / 16) * (c.inter / 16) * n;
    for (slots) |e| {
        const go = e * gu_tile;
        _ = try DecodedExperts.decode(alloc, &decoded.gate[e], f.gate_t[go..][0..gu_tile], c.hidden, c.inter, c.rate, c.dec);
        _ = try DecodedExperts.decode(alloc, &decoded.up[e], f.up_t[go..][0..gu_tile], c.hidden, c.inter, c.rate, c.dec);
        _ = try DecodedExperts.decode(alloc, &decoded.down[e], f.down_t[e * gu_tile ..][0..gu_tile], c.inter, c.hidden, c.rate, c.dec);
    }
    const t_h = try alloc.alloc(f32, c.hidden);
    const t_i = try alloc.alloc(f32, c.inter);
    const gy = try alloc.alloc(f32, c.inter);
    const uy = try alloc.alloc(f32, c.inter);
    const dy = try alloc.alloc(f32, c.hidden);
    try exl3SwigluF32WithScratch(x, f, c, slots, scores, peaks, out, decoded, t_h, t_i, gy, uy, dy);
}

/// Both arms against the f32 SwiGLU, at whatever magnitude the case carries.
fn moeArmMatchesF32(c: kernels.MoeCase) !void {
    kernels.setDecodeParams(c.dec);
    defer kernels.setDecodeParams(.mul1);
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try kernels.moeFixture(alloc, c);
    defer f.deinit();
    const y = if (kernels.usesPrefillArm(c.rows))
        try kernels.moePrefillArm(s, &f, c.topk)
    else
        try moeDecodeArm(s, &f);
    defer _ = mlx.mlx_array_free(y);
    var cy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cy);
    const got = try kernels.evalF16(s, y, &cy);
    const want = try alloc.alloc(f32, c.hidden);
    var decoded = try DecodedExperts.init(alloc, c.e);
    var peaks: Exl3F32Peaks = .{};
    var ss: f64 = 0;
    var ref: f64 = 0;
    for (0..c.rows) |r| {
        try exl3SwigluF32(alloc, f.xf[r * c.hidden ..][0..c.hidden], &f, c, f.slots[r * c.topk ..][0..c.topk], f.scores[r * c.topk ..][0..c.topk], &peaks, want, &decoded);
        for (want, 0..) |w, i| {
            const a: f64 = @floatCast(got[r * c.hidden + i]);
            if (!std.math.isFinite(a)) {
                std.debug.print("exl3 arm went non-finite at row {d}: |silu(g)*u| peaks at {d:.0}\n", .{ r, peaks.mid });
                return error.TestExpectedEqual;
            }
            ss += (a - w) * (a - w);
            ref += @as(f64, w) * @as(f64, w);
        }
    }
    const rel = @sqrt(ss / @max(ref, 1e-20));
    if (rel < 0.01) return;
    std.debug.print("exl3 vs f32 SwiGLU rel_rms {d:.6}; peaks g={d:.0} u={d:.0} mid={d:.0}\n", .{ rel, peaks.g, peaks.u, peaks.mid });
    return error.TestExpectedEqual;
}

test "exl3 token preparation preserves a subnormal scale on a hot BF16 channel" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var xh: [128]u16 = @splat(0);
    xh[0] = @truncate(@as(u32, @bitCast(@as(f32, 400))) >> 16);
    var scales: [128]u16 = @splat(0x3c00);
    scales[0] = 0x0067;
    const x = mlx.mlx_array_new_data(&xh, &.{ 1, 128 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    const suh = mlx.mlx_array_new_data(&scales, &.{ 1, 128 }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const zero: u32 = 0;
    const slots = mlx.mlx_array_new_data(&zero, &.{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const prep = try kernels.pairPrepareFromTokens(s, x, suh, suh, slots, slots, 128, 1, 1);
    defer _ = mlx.mlx_array_free(prep[0]);
    defer _ = mlx.mlx_array_free(prep[1]);
    const want = 400.0 * exl3.f16BitsToF32(0x0067) / @sqrt(@as(f32, 128));
    for ([_]mlx.mlx_array{ prep[0], prep[1] }) |a| {
        try mlx.check(mlx.mlx_array_eval(a));
        const got = mlx.mlx_array_data_float16(a) orelse return error.F16Unreadable;
        for (0..128) |i| try t.expectApproxEqAbs(want, @as(f32, @floatCast(got[i])), want * 0.001);
    }
}

test "mimo_v2 EXL3 arms stay finite where the SwiGLU product passes the f16 ceiling" {
    for ([_]usize{ 4, 33 }) |rows| {
        try moeArmMatchesF32(.{
            .e = 8,
            .hidden = 512,
            .inter = 256,
            .topk = 4,
            .rows = rows,
            .rate = .{ .n = 40 },
            .dec = .{ .codebook = .mcg, .window = .w12 },
            .seed = 9001 + rows,
            .banks = kernels.SERVED_W12_BANKS,
            .x_scale = 512,
        });
    }
}

test "mimo_v2 EXL3 prefill rows match the host SwiGLU oracle past one GEMM window" {
    for ([_]usize{ 33, 40, 64, 128 }) |rows| {
        try moePrefillMatchesHost(.{
            .e = 64,
            .hidden = 256,
            .inter = 128,
            .topk = 8,
            .rows = rows,
            .rate = .{ .n = 40 },
            .dec = .{ .codebook = .mcg, .window = .w12 },
            .seed = 1301 + rows,
        });
    }
}

// Every MoE layer of a chunk is built before the chunk's ONE evaluation, and
// each layer's routing gives its GEMM a different window count over the one
// cached kernel config, while a tail-bumped pack gives them different RATES:
// the built dispatches must not read each other's.
test "mimo_v2 EXL3 prefill layers built lazily keep their own window count and rate" {
    const c0 = kernels.MoeCase{
        .e = 32,
        .hidden = 256,
        .inter = 128,
        .topk = 8,
        .rows = 55,
        .rate = .{ .n = 40 },
        .dec = .{ .codebook = .mcg, .window = .w12 },
        .seed = 0,
    };
    kernels.setDecodeParams(c0.dec);
    defer kernels.setDecodeParams(.mul1);
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const L = 4;
    var fs: [L]kernels.MoeFixture = undefined;
    var lazy: [L]mlx.mlx_array = undefined;
    for (0..L) |i| {
        var c = c0;
        c.seed = 7000 + i;
        // The tail layers a bumped pack packs wider, built into the same graph.
        if (i + 2 >= L) c.rate = .{ .n = 64 };
        fs[i] = try kernels.moeFixture(alloc, c);
        lazy[i] = try kernels.moePrefillArm(s, &fs[i], c0.topk);
    }
    defer for (0..L) |i| {
        _ = mlx.mlx_array_free(lazy[i]);
        fs[i].deinit();
    };
    const vec = mlx.mlx_vector_array_new_data(&lazy, L);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    var cps: [L]mlx.mlx_array = @splat(.{});
    var cds: [L]mlx.mlx_array = @splat(.{});
    defer for (0..L) |i| {
        if (cps[i].ctx != null) _ = mlx.mlx_array_free(cps[i]);
        if (cds[i].ctx != null) _ = mlx.mlx_array_free(cds[i]);
    };
    const cmp_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(cmp_vec);
    for (0..L) |i| {
        const dec = try moeDecodeArm(s, &fs[i]);
        defer _ = mlx.mlx_array_free(dec);
        cps[i] = mlx.mlx_array_new();
        cds[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&cps[i], lazy[i], false, s));
        try mlx.check(mlx.mlx_contiguous(&cds[i], dec, false, s));
        try mlx.check(mlx.mlx_vector_array_append_value(cmp_vec, cps[i]));
        try mlx.check(mlx.mlx_vector_array_append_value(cmp_vec, cds[i]));
    }
    try mlx.check(mlx.mlx_eval(cmp_vec));
    for (0..L) |i| {
        const ap = mlx.mlx_array_data_float16(cps[i]) orelse return error.F16Unreadable;
        const ad = mlx.mlx_array_data_float16(cds[i]) orelse return error.F16Unreadable;
        try expectRelRms(ap[0 .. c0.rows * c0.hidden], ad[0 .. c0.rows * c0.hidden], 0.02);
    }
}

test "exl3 a window wider than the kernel row capacity refuses" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const n: c_int = 40;
    const dim: c_int = 128;
    const E: c_int = 2;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const xh = try alloc.alloc(u16, @intCast(n * dim));
    @memset(xh, 0);
    const tr = try alloc.alloc(u16, @intCast(E * 8 * 8 * 64));
    @memset(tr, 0);
    var eids: [40]u32 = @splat(0);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ n, dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(tr.ptr, &[_]c_int{ E, 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = mlx.mlx_array_new_data(&eids, &[_]c_int{n}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_a);
    // 32 rows is what both kernel bodies accumulate; past it their own
    // `n > WIN` guard still admits the window and the extra rows go unwritten.
    try expectError(error.BadExl3Shape, kernels.innerGemmSortedWin(s, x_arr, tr_arr, eid_a, 33));
    try expectError(error.BadExl3Shape, kernels.innerGemmSortedWin(s, x_arr, tr_arr, eid_a, 64));
    const ok = try kernels.innerGemmSortedWin(s, x_arr, tr_arr, eid_a, 32);
    defer _ = mlx.mlx_array_free(ok);
    try t.expectEqual(@as(c_int, n), mlx.getShape(ok)[0]);
}

test "exl3 the GEMM window selector answers the window it was asked for" {
    const t = std.testing;
    try t.expectEqual(@as(?c_int, 4), kernels.resolveGemmWindowRows("4"));
    try t.expectEqual(@as(?c_int, 8), kernels.resolveGemmWindowRows("8"));
    try t.expectEqual(@as(?c_int, 16), kernels.resolveGemmWindowRows("16"));
    try t.expectEqual(@as(?c_int, 32), kernels.resolveGemmWindowRows("32"));
    try t.expectEqual(@as(?c_int, null), kernels.resolveGemmWindowRows(null));
    try t.expectEqual(@as(?c_int, null), kernels.resolveGemmWindowRows(""));
    try t.expectEqual(@as(?c_int, null), kernels.resolveGemmWindowRows("0"));
    try t.expectEqual(@as(?c_int, null), kernels.resolveGemmWindowRows("64"));
    try t.expectEqual(@as(?c_int, null), kernels.resolveGemmWindowRows("16x"));
}

test "exl3 prepareIndexed refuses a row count that is not the slot count" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const dim: c_int = 128;
    const topk: c_int = 4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const xh = try alloc.alloc(u16, @intCast(dim));
    @memset(xh, 0);
    const suh = try alloc.alloc(u16, @intCast(2 * dim));
    @memset(suh, 0);
    var slots: [4]u32 = @splat(0);
    // One row spelled [1, dim] is the natural shape for a single activation and
    // the kernel reads `topk` rows of it.
    const x1 = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ 1, dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(x1);
    const suh_a = mlx.mlx_array_new_data(suh.ptr, &[_]c_int{ 2, dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh_a);
    const sl = mlx.mlx_array_new_data(&slots, &[_]c_int{topk}, 1, .uint32);
    defer _ = mlx.mlx_array_free(sl);
    try expectError(error.BadExl3Shape, kernels.prepareIndexed(s, x1, suh_a, sl));
    const x0 = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{dim}, 1, .float16);
    defer _ = mlx.mlx_array_free(x0);
    const ok = try kernels.prepareIndexed(s, x0, suh_a, sl);
    defer _ = mlx.mlx_array_free(ok);
    try t.expectEqual(topk, mlx.getShape(ok)[0]);
}

test "exl3 prefill output carries the activation dtype" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const E: c_int = 2;
    const dim: c_int = 128;
    const rows: c_int = 20;
    const topk: c_int = 1;
    const tr = try alloc.alloc(u16, @intCast(E * 8 * 8 * 64));
    var prng = std.Random.DefaultPrng.init(21);
    const rnd = prng.random();
    for (tr) |*v| v.* = @truncate(rnd.int(u32));
    const suh = try alloc.alloc(u16, @intCast(E * dim));
    for (suh) |*v| v.* = exl3.f32ToF16Bits(1.0);
    const svh = try alloc.alloc(u16, @intCast(E * dim));
    for (svh) |*v| v.* = exl3.f32ToF16Bits(1.0);
    // A bf16 activation is what the qwen4 trunk hands the routed experts; an
    // f16 result both double-rounds and saturates at 65504.
    const xb = try alloc.alloc(u16, @intCast(rows * dim));
    for (xb) |*v| v.* = @truncate(@as(u32, @bitCast(@as(f32, 0.5))) >> 16);
    const slots_h = try alloc.alloc(u32, @intCast(rows * topk));
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % @as(usize, @intCast(E)));
    const scores_h = try alloc.alloc(f32, @intCast(rows * topk));
    for (scores_h) |*v| v.* = 1e8;
    const x_arr = mlx.mlx_array_new_data(xb.ptr, &[_]c_int{ rows, dim }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_a = mlx.mlx_array_new_data(tr.ptr, &[_]c_int{ E, 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_a);
    const suh_a = mlx.mlx_array_new_data(suh.ptr, &[_]c_int{ E, dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh_a);
    const svh_a = mlx.mlx_array_new_data(svh.ptr, &[_]c_int{ E, dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh_a);
    const sl = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{rows * topk}, 1, .uint32);
    defer _ = mlx.mlx_array_free(sl);
    const sc = mlx.mlx_array_new_data(scores_h.ptr, &[_]c_int{rows * topk}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc);
    const out = try kernels.moePrefill(s, x_arr, tr_a, suh_a, svh_a, tr_a, suh_a, svh_a, tr_a, suh_a, svh_a, sl, sc, topk, null);
    defer _ = mlx.mlx_array_free(out);
    try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(out));
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, out, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    var f32c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32c);
    try mlx.check(mlx.mlx_astype(&f32c, c, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f32c));
    const p = mlx.mlx_array_data_float32(f32c) orelse return error.F16Unreadable;
    var finite: usize = 0;
    for (0..@intCast(rows * dim)) |j| {
        if (std.math.isFinite(p[j])) finite += 1;
    }
    try t.expectEqual(@as(usize, @intCast(rows * dim)), finite);
}

test "exl3 the decode reduce folds the scores in f32" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const E: c_int = 2;
    const out_dim: c_int = 128;
    const rows: c_int = 2;
    const topk: c_int = 2;
    const nslots: usize = @intCast(rows * topk);
    const od: usize = @intCast(out_dim);
    var prng = std.Random.DefaultPrng.init(37);
    const rnd = prng.random();
    const inner_h = try alloc.alloc(u16, nslots * od);
    for (inner_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 10);
    // svh puts the per-slot partials past the f16 range while the score fold
    // brings the answer back: an f16 bank saturates here, an f32 one does not.
    const svh_h = try alloc.alloc(u16, @intCast(E * out_dim));
    for (svh_h) |*v| v.* = exl3.f32ToF16Bits(60000.0);
    const slots_h = try alloc.alloc(u32, nslots);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % @as(usize, @intCast(E)));
    const sc_h = try alloc.alloc(f32, nslots);
    for (sc_h) |*v| v.* = 1e-4;
    const inner = mlx.mlx_array_new_data(inner_h.ptr, &[_]c_int{ @intCast(nslots), out_dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(inner);
    const svh = mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ E, out_dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    const slots = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(nslots)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const scores = mlx.mlx_array_new_data(sc_h.ptr, &[_]c_int{@intCast(nslots)}, 1, .float32);
    defer _ = mlx.mlx_array_free(scores);
    const got = try kernels.downFinishReduce(s, inner, svh, slots, scores, out_dim, rows, topk, .float32);
    defer _ = mlx.mlx_array_free(got);
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, got, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const gp = mlx.mlx_array_data_float32(c) orelse return error.F16Unreadable;
    const nrows: usize = @intCast(rows);
    const host = try alloc.alloc(f32, nrows * od);
    @memset(host, 0);
    var vec: [128]f32 = undefined;
    const ntopk: usize = @intCast(topk);
    for (0..nrows) |r| {
        for (0..ntopk) |k| {
            const slot = r * ntopk + k;
            for (0..od) |j| vec[j] = exl3.f16BitsToF32(inner_h[slot * od + j]);
            exl3.hadamard128(&vec);
            const eid: usize = slots_h[slot];
            for (0..od) |j| host[r * od + j] += vec[j] * exl3.f16BitsToF32(svh_h[eid * od + j]) * sc_h[slot];
        }
    }
    var worst: f32 = 0;
    for (host, 0..) |h, j| {
        try t.expect(std.math.isFinite(gp[j]));
        const rel = @abs(gp[j] - h) / @max(@abs(h), 1e-6);
        if (rel > worst) worst = rel;
    }
    if (!(worst < 1e-4)) {
        std.debug.print("exl3 reduce worst rel {d:.8}\n", .{worst});
        return error.TestExpectedEqual;
    }
}

test "exl3 a diagnostic env switch set to nothing is off" {
    const t = std.testing;
    try t.expect(!kernels.diagEnvValueOn(null));
    try t.expect(!kernels.diagEnvValueOn("0"));
    try t.expect(!kernels.diagEnvValueOn(""));
    try t.expect(kernels.diagEnvValueOn("1"));
}

test "exl3 the host SwiGLU oracle decodes at the K its packed dim names" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const dim: usize = 128;
    const tiles: usize = dim / 16;
    const E: usize = 2;
    const k: u32 = 3;
    const packed_n = exl3.packedHalfwords(k);
    const stride = tiles * tiles * packed_n;
    // Sized for K4 so a K4 misread stays inside the buffer and shows as a value.
    const room = tiles * tiles * exl3.packedHalfwords(4);
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    const banks = try alloc.alloc(u16, 3 * E * room);
    for (banks) |*v| v.* = @truncate(rnd.int(u32));
    const gate_t = banks[0 .. E * room];
    const up_t = banks[E * room .. 2 * E * room];
    const down_t = banks[2 * E * room ..];
    const scales = try alloc.alloc(u16, 6 * E * dim);
    for (scales) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 0.5 + 0.75);
    const gate_suh = scales[0 .. E * dim];
    const gate_svh = scales[E * dim .. 2 * E * dim];
    const up_suh = scales[2 * E * dim .. 3 * E * dim];
    const up_svh = scales[3 * E * dim .. 4 * E * dim];
    const down_suh = scales[4 * E * dim .. 5 * E * dim];
    const down_svh = scales[5 * E * dim ..];
    const x = try alloc.alloc(f32, dim);
    for (x) |*v| v.* = rnd.float(f32) * 2 - 1;
    const slots = [_]u32{ 1, 0 };
    const weights = [_]f32{ 0.625, 0.375 };
    const got = try kernels.moeSwigluHost(
        alloc,
        x,
        gate_t,
        gate_suh,
        gate_svh,
        up_t,
        up_suh,
        up_svh,
        down_t,
        down_suh,
        down_svh,
        &slots,
        &weights,
        dim,
        dim,
        packed_n,
        tiles,
        tiles,
        .mul1,
    );
    const want = try alloc.alloc(f32, dim);
    @memset(want, 0);
    const scratch_a = try alloc.alloc(f32, dim);
    const scratch_b = try alloc.alloc(f32, dim);
    const gate_y = try alloc.alloc(f32, dim);
    const up_y = try alloc.alloc(f32, dim);
    const h = try alloc.alloc(f32, dim);
    const down_y = try alloc.alloc(f32, dim);
    for (slots, weights) |e, w| {
        const off = e * stride;
        exl3.project(x, gate_t[off..][0..stride], gate_suh[e * dim ..][0..dim], gate_svh[e * dim ..][0..dim], dim, dim, exl3.Rate.fromK(k), .mul1, scratch_a, scratch_b, gate_y);
        exl3.project(x, up_t[off..][0..stride], up_suh[e * dim ..][0..dim], up_svh[e * dim ..][0..dim], dim, dim, exl3.Rate.fromK(k), .mul1, scratch_a, scratch_b, up_y);
        for (0..dim) |i| {
            const g = gate_y[i];
            h[i] = (g / (1.0 + @exp(-g))) * up_y[i];
        }
        exl3.project(h, down_t[off..][0..stride], down_suh[e * dim ..][0..dim], down_svh[e * dim ..][0..dim], dim, dim, exl3.Rate.fromK(k), .mul1, scratch_a, scratch_b, down_y);
        for (0..dim) |i| want[i] += w * down_y[i];
    }
    try t.expectEqualSlices(f32, want, got);
}

test "exl3 a novel row count does not compile another sorted GEMM" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const dim: usize = 256;
    const E: usize = 2;
    const tiles = dim / 16;
    const packed_n = exl3.packedHalfwords(4);
    const tile_n = tiles * tiles * packed_n;
    const stacked = try alloc.alloc(u16, E * tile_n);
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    for (stacked) |*v| v.* = @truncate(rnd.int(u32));
    const tr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), @intCast(tiles), @intCast(tiles), @intCast(packed_n) }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    // Row counts the prefill really sees vary per chunk; only the first shape
    // may pay a kernel compile.
    const counts = [_]usize{ 32, 64, 96 };
    _ = mlx.kernel_keys.trackForTest();
    for (counts, 0..) |n, ci| {
        const xh = try alloc.alloc(u16, n * dim);
        for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 0.5);
        const eids = try alloc.alloc(u32, n);
        for (eids, 0..) |*v, i| v.* = @intCast((i / 16) % E);
        const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16);
        defer _ = mlx.mlx_array_free(x_arr);
        const eid_a = mlx.mlx_array_new_data(eids.ptr, &[_]c_int{@intCast(n)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(eid_a);
        const built = mlx.kernel_keys.count();
        const y = try kernels.innerGemmSorted(s, x_arr, tr, eid_a);
        try mlx.check(mlx.mlx_array_eval(y));
        _ = mlx.mlx_array_free(y);
        if (ci > 0) try t.expectEqual(built, mlx.kernel_keys.count());
    }
}

fn n40PrefillBf16Truth(seed: u64, win: c_int, window_meta: ?bool) !void {
    return n40Bf16Truth(seed, win, 65, false, window_meta);
}

fn n40Bf16Truth(seed: u64, win: c_int, rows: usize, decode: bool, window_meta: ?bool) !void {
    const c = kernels.MoeCase{ .e = 8, .hidden = 256, .inter = 128, .topk = 8, .rows = rows, .rate = .{ .n = 40 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = seed, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3, .window_meta = window_meta };
    return bf16TruthCase(c, win, decode);
}

fn bf16TruthCase(c: kernels.MoeCase, win: c_int, decode: bool) !void {
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    return bf16TruthCaseAnyArm(c, win, decode);
}

fn bf16TruthCaseAnyArm(c: kernels.MoeCase, win: c_int, decode: bool) !void {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const hidden = c.hidden;
    const rows = c.rows;
    const seed = c.seed;
    kernels.setDecodeParams(c.dec);
    defer kernels.setDecodeParams(.mul1);
    const saved_win = kernels.gemm_win_cached;
    kernels.gemm_win_cached = win;
    defer kernels.gemm_win_cached = saved_win;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try kernels.moeFixture(alloc, c);
    defer f.deinit();
    const xb = try alloc.alloc(u16, f.xf.len);
    for (f.xf, xb) |*v, *b| {
        b.* = @truncate(@as(u32, @bitCast(v.*)) >> 16);
        v.* = @bitCast(@as(u32, b.*) << 16);
    }
    _ = mlx.mlx_array_free(f.arrays[8]);
    f.arrays[8] = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ @intCast(rows), @intCast(hidden) }, 2, .bfloat16));
    kernels.resetFusedDispatchCount();
    const ar = f.arrays;
    const y = if (decode)
        try kernels.moeSwigluFused(s, ar[8], ar[0], ar[3], ar[4], ar[1], ar[3], ar[4], ar[2], ar[5], ar[6], ar[7], ar[9], .bfloat16)
    else
        try kernels.moePrefillArm(s, &f, c.topk);
    defer _ = mlx.mlx_array_free(y);
    // Two or more rows prepare the pair input once per slot in its own dispatch; one row prepares in the pair.
    if (decode and (kernels.prepared_mid_force orelse false)) try std.testing.expectEqual(@as(u32, if (rows >= 2) 5 else 4), kernels.fusedDispatchCount());
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y));
    var yf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(yf);
    try mlx.check(mlx.mlx_astype(&yf, y, .float32, s));
    var peaks: Exl3F32Peaks = .{};
    var err_new: f64 = 0;
    var err_comp: f64 = 0;
    var ulps_sq: f64 = 0;
    var decoded = try DecodedExperts.init(alloc, c.e);
    const truth = try alloc.alloc(f32, c.hidden);
    const cfs = try alloc.alloc(mlx.mlx_array, c.rows);
    var made_cfs: usize = 0;
    defer for (cfs[0..made_cfs]) |cf| {
        _ = mlx.mlx_array_free(cf);
    };
    const pending = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pending);
    try mlx.check(mlx.mlx_vector_array_append_value(pending, yf));
    for (0..c.rows) |r| {
        const slots = f.slots[r * c.topk ..][0..c.topk];
        const scores = f.scores[r * c.topk ..][0..c.topk];
        const xr = try host_side.made(mlx.mlx_array_new_data(xb[r * c.hidden ..].ptr, &.{@intCast(hidden)}, 1, .bfloat16));
        defer _ = mlx.mlx_array_free(xr);
        const sr = try host_side.made(mlx.mlx_array_new_data(slots.ptr, &.{@intCast(c.topk)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(sr);
        const cr = try host_side.made(mlx.mlx_array_new_data(scores.ptr, &.{@intCast(c.topk)}, 1, .float32));
        defer _ = mlx.mlx_array_free(cr);
        const a = f.arrays;
        const composite = try kernels.moeSwigluIndexed(s, xr, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], sr, cr);
        defer _ = mlx.mlx_array_free(composite);
        var cb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cb);
        try mlx.check(mlx.mlx_astype(&cb, composite, .bfloat16, s));
        cfs[r] = mlx.mlx_array_new();
        made_cfs += 1;
        try mlx.check(mlx.mlx_astype(&cfs[r], cb, .float32, s));
        try mlx.check(mlx.mlx_vector_array_append_value(pending, cfs[r]));
    }
    try mlx.check(mlx.mlx_eval(pending));
    const got = mlx.mlx_array_data_float32(yf) orelse return error.F32Unreadable;
    for (0..c.rows) |r| {
        const slots = f.slots[r * c.topk ..][0..c.topk];
        const scores = f.scores[r * c.topk ..][0..c.topk];
        try exl3SwigluF32(alloc, f.xf[r * c.hidden ..][0..c.hidden], &f, c, slots, scores, &peaks, truth, &decoded);
        const comp = mlx.mlx_array_data_float32(cfs[r]) orelse return error.F32Unreadable;
        for (truth, 0..) |v, j| {
            const g: f64 = got[r * c.hidden + j];
            const b: f64 = comp[j];
            try std.testing.expect(std.math.isFinite(g) and std.math.isFinite(b) and std.math.isFinite(v));
            err_new += (g - v) * (g - v);
            err_comp += (b - v) * (b - v);
            const u = bf16Ulp(v);
            ulps_sq += u * u;
        }
    }
    if (@sqrt(err_new) > @sqrt(err_comp) + BF16_NO_WORSE_ULPS * @sqrt(ulps_sq)) {
        std.debug.print("n40 bf16 truth seed={d} win={d}: squared error {d:.9} > composite {d:.9} (rms bar {d} ulps of {d:.9})\n", .{ seed, win, err_new, err_comp, BF16_NO_WORSE_ULPS, @sqrt(ulps_sq) });
        return error.PrefillWorseThanComposite;
    }
}

/// The bf16 spacing at `v`, the unit a bf16 result's rounding is measured in.
fn bf16Ulp(v: f64) f64 {
    if (v == 0) return 0;
    return std.math.ldexp(@as(f64, 1), std.math.frexp(v).exponent - 8);
}

/// How far the kernel's rms error may sit above the composite's, in bf16 ulps: both round their stores to bf16,
/// and a flipped rounding moves either by a fraction of an ulp.
const BF16_NO_WORSE_ULPS = 0.1;

test "exl3 n40 NAX BF16 prefill no worse than composite against f32 truth" {
    for ([_]c_int{32}) |win| {
        for (0..3) |seed| try n40PrefillBf16Truth(318 + seed, win, null);
    }
}

test "exl3 BF16 prefill on the simdgroup-matrix body no worse than composite against f32 truth" {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    var env: kernels.SimdOnly = .{};
    env.force();
    defer env.restore();
    kernels.gemm_simdmat_engaged = false;
    // Both window tables: the host-built one, and the GPU-built metadata with its sorted finish.
    for ([_]struct { rate: exl3.Rate, dec: exl3.Decode, window_meta: ?bool }{
        .{ .rate = .{ .n = 36 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .window_meta = null },
        .{ .rate = .{ .n = 40 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .window_meta = null },
        .{ .rate = .{ .n = 40 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .window_meta = true },
        .{ .rate = .{ .n = 48 }, .dec = .{ .codebook = .mcg, .window = .w15 }, .window_meta = true },
    }) |arm| {
        try bf16TruthCaseAnyArm(.{ .e = 8, .hidden = 256, .inter = 128, .topk = 8, .rows = 65, .rate = arm.rate, .dec = arm.dec, .seed = 318, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3, .window_meta = arm.window_meta }, 32, false);
    }
    try std.testing.expect(kernels.gemm_simdmat_engaged);
}

test "exl3 sorted BF16 finish uses one dispatch and preserves f32 truth error" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(871);
    var xh: [16 * 128]u16 = undefined;
    var vh: [8 * 128]u16 = undefined;
    var sc: [16]f32 = undefined;
    var slots: [16]u32 = undefined;
    var inverse: [16]u32 = undefined;
    for (&xh) |*v| v.* = exl3.f32ToF16Bits(prng.random().float(f32) * 2 - 1);
    for (&vh) |*v| v.* = exl3.f32ToF16Bits(prng.random().float(f32));
    for (&sc, &slots, &inverse, 0..) |*v, *e, *iv, i| {
        v.* = prng.random().float(f32);
        e.* = @intCast(i % 8);
        iv.* = @intCast((5 * i + 3) % 16);
    }
    const x = mlx.mlx_array_new_data(&xh, &.{ 16, 128 }, 2, .float16);
    defer _ = mlx.mlx_array_free(x);
    const va = mlx.mlx_array_new_data(&vh, &.{ 8, 128 }, 2, .float16);
    defer _ = mlx.mlx_array_free(va);
    const sa = mlx.mlx_array_new_data(&sc, &.{16}, 1, .float32);
    defer _ = mlx.mlx_array_free(sa);
    const ea = mlx.mlx_array_new_data(&slots, &.{16}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ea);
    const inv = mlx.mlx_array_new_data(&inverse, &.{16}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inv);
    kernels.resetFusedDispatchCount();
    const y = try sorted_windows.finishSortedInverse(s, x, inv, va, ea, sa, 128, 2, 8, .bfloat16);
    defer _ = mlx.mlx_array_free(y);
    try std.testing.expectEqual(@as(u32, 1), kernels.fusedDispatchCount());
    var order_h: [16]u32 = undefined;
    for (inverse, 0..) |v, i| order_h[v] = @intCast(i);
    const order_a = mlx.mlx_array_new_data(&order_h, &.{16}, 1, .uint32);
    defer _ = mlx.mlx_array_free(order_a);
    const unsorted = try kernels.scatterSorted(s, x, order_a, 128, 16);
    defer _ = mlx.mlx_array_free(unsorted);
    const composite = try kernels.downFinishReduce(s, unsorted, va, ea, sa, 128, 2, 8, .bfloat16);
    defer _ = mlx.mlx_array_free(composite);
    var yf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(yf);
    var cf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cf);
    try mlx.check(mlx.mlx_astype(&yf, y, .float32, s));
    try mlx.check(mlx.mlx_astype(&cf, composite, .float32, s));
    try mlx.check(mlx.mlx_array_eval(yf));
    try mlx.check(mlx.mlx_array_eval(cf));
    const yp = mlx.mlx_array_data_float32(yf) orelse return error.Unreadable;
    const cp = mlx.mlx_array_data_float32(cf) orelse return error.Unreadable;
    var en: f64 = 0;
    var ec: f64 = 0;
    for (0..2) |r| {
        var truth: [128]f32 = @splat(0);
        for (0..8) |k| {
            const slot = r * 8 + k;
            var h: [128]f32 = undefined;
            for (&h, 0..) |*v, j| v.* = exl3.f16BitsToF32(xh[inverse[slot] * 128 + j]);
            exl3.hadamard128(&h);
            for (&truth, h, 0..) |*v, a, j| v.* += a * exl3.f16BitsToF32(vh[slots[slot] * 128 + j]) * sc[slot];
        }
        for (truth, 0..) |v, j| {
            const g: f64 = yp[r * 128 + j];
            const c: f64 = cp[r * 128 + j];
            try std.testing.expect(std.math.isFinite(g) and std.math.isFinite(c));
            en += (g - v) * (g - v);
            ec += (c - v) * (c - v);
        }
    }
    try std.testing.expect(en <= ec);
}

test "exl3 prefill metadata and sorted finish preserve BF16 f32-truth bar" {
    for (0..3) |seed| try n40PrefillBf16Truth(318 + seed, 32, true);
}

test "exl3 n40 decode BF16 rows no worse than composite against f32 truth" {
    for (SEED_ROWS) |rows| try n40Bf16Truth(318, 32, rows, true, null);
}

test "exl3 n40 prepared mid adds one dispatch and preserves BF16 f32 truth" {
    kernels.prepared_mid_force = true;
    defer kernels.prepared_mid_force = null;
    for (SEED_ROWS) |rows| try n40Bf16Truth(318, 32, rows, true, null);
}

test "exl3 prepared mid keys on MiMo and multi-row Flash-Next geometry, never on the rate" {
    try std.testing.expect(kernels.preparedMidOn(4096, 2048, 256, 8, 1, .bfloat16));
    try std.testing.expect(kernels.preparedMidOn(4096, 2048, 256, 8, 8, .bfloat16));
    try std.testing.expect(!kernels.preparedMidOn(4096, 2048, 256, 8, 9, .bfloat16));
    try std.testing.expect(!kernels.preparedMidOn(4096, 2048, 256, 8, 1, .float16));
    try std.testing.expect(!kernels.preparedMidOn(2560, 640, 512, 10, 1, .bfloat16));
    try std.testing.expect(kernels.preparedMidOn(2560, 640, 512, 10, 2, .bfloat16));
    try std.testing.expect(kernels.preparedMidOn(2560, 640, 512, 10, 9, .bfloat16));
    try std.testing.expect(!kernels.preparedMidOn(2560, 640, 512, 10, 10, .bfloat16));
    try std.testing.expect(!kernels.preparedMidOn(2560, 640, 512, 10, 4, .float16));
}

test "exl3 uniform decode short-circuits x dtype query when prepared-mid is off" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try kernels.moeFixture(alloc, .{ .e = 4, .hidden = 256, .inter = 128, .topk = 2, .rows = 1, .rate = .{ .n = 64 }, .dec = .mul1, .seed = 99 });
    defer f.deinit();
    const xb = try alloc.alloc(u16, f.xf.len);
    for (f.xf, xb) |v, *b| b.* = @truncate(@as(u32, @bitCast(v)) >> 16);
    const x_bf16 = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ 1, 256 }, 2, .bfloat16));
    defer _ = mlx.mlx_array_free(x_bf16);
    const a = f.arrays;
    for ([_]struct { x: mlx.mlx_array, dt: mlx.mlx_dtype }{
        .{ .x = a[8], .dt = .float16 },
        .{ .x = x_bf16, .dt = .bfloat16 },
    }) |case| {
        var queries: u64 = 0;
        for (0..2) |_| {
            const before = mlx.query_count;
            const out = try kernels.moeSwigluFused(s, case.x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], case.dt);
            queries = mlx.query_count - before;
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
        }
        // 6 shape queries in moeSwigluFusedWithShared (no eager mlx_array_dtype(x)) + 5 in pairGemv + 3 in downGemvFusedMid = 14.
        try std.testing.expectEqual(@as(u64, 14), queries);
    }
}

test "exl3 the n48 funnel engages for every codebook" {
    for (std.enums.values(exl3.Codebook)) |cb| {
        kernels.funnel_engaged = @splat(false);
        try bf16TruthCaseMultiRows(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = 4, .rate = .{ .n = 48 }, .dec = exl3.Decode.tabled(cb, .w12), .seed = 318, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, &.{
            .{ .rows = 4, .decode = true },
        });
        try std.testing.expect(kernels.funnel_engaged[@backingInt(kernels.FunnelArm.pair)]);
    }
}

test "exl3 the n42 funnel engages on the decode and NAX arms and keeps the f32-truth bar" {
    const w15: exl3.Decode = .{ .codebook = .mcg, .window = .w15 };
    for ([_]struct { rows: usize, decode: bool, arms: []const kernels.FunnelArm }{
        .{ .rows = 4, .decode = true, .arms = &.{ .pair, .fused_mid_down } },
        .{ .rows = 33, .decode = false, .arms = &.{.nax} },
    }) |k| {
        kernels.funnel_engaged = @splat(false);
        try bf16TruthCase(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = k.rows, .rate = .{ .n = 42 }, .dec = w15, .seed = 318, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, k.decode);
        for (k.arms) |arm| try std.testing.expect(kernels.funnel_engaged[@backingInt(arm)]);
    }
}

test "exl3 decode GEMV layout: the lane funnel carries two tiles, every other reader one" {
    const t = std.testing;
    defer kernels.setDecodeParams(.mul1);
    kernels.setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    try t.expectEqual(kernels.GemvLayout{ .funnel = true, .tiles = 2 }, kernels.gemvLayout(128));
    try t.expectEqual(kernels.GemvLayout{ .funnel = true, .tiles = 2 }, kernels.gemvLayout(40));
    try t.expectEqual(kernels.GemvLayout{ .funnel = true, .tiles = 1 }, kernels.gemvLayout(45));
    kernels.setDecodeParams(.{ .codebook = .mul1, .window = .w16 });
    try t.expectEqual(kernels.GemvLayout{ .funnel = true, .tiles = 2 }, kernels.gemvLayout(128));
    kernels.funnel_off_for_test = true;
    defer kernels.funnel_off_for_test = false;
    try t.expectEqual(kernels.GemvLayout{ .funnel = false, .tiles = 1 }, kernels.gemvLayout(128));
}

fn gemvOutBytes(a: mlx.mlx_array) ![]const u8 {
    try mlx.check(mlx.mlx_array_eval(a));
    const n = mlx.mlx_array_size(a);
    return switch (mlx.mlx_array_dtype(a)) {
        .float32 => std.mem.sliceAsBytes((mlx.mlx_array_data_float32(a) orelse return error.F32Unreadable)[0..n]),
        .float16 => std.mem.sliceAsBytes((mlx.mlx_array_data_float16(a) orelse return error.F16Unreadable)[0..n]),
        else => error.UnexpectedDtype,
    };
}

const Bf16RowRun = struct {
    rows: usize,
    decode: bool,
    prepared: ?bool = null,
    window_meta: ?bool = null,
    simd_only: bool = false,
    simdmat: ?bool = null,
};

/// Evaluates multiple row counts / decode-vs-prefill configurations on ONE shared `moeFixture`
/// so host expert decode, f32 truth, and composite per-row GPU references are computed ONCE.
fn bf16TruthCaseMultiRows(base_c: kernels.MoeCase, win: c_int, require_nax: bool, runs: []const Bf16RowRun) !void {
    if (require_nax and !kernels.gemmNaxOn()) return error.SkipZigTest;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    var max_rows: usize = 0;
    for (runs) |run| max_rows = @max(max_rows, run.rows);
    var c = base_c;
    c.rows = max_rows;
    const hidden = c.hidden;
    kernels.setDecodeParams(c.dec);
    defer kernels.setDecodeParams(.mul1);
    const saved_win = kernels.gemm_win_cached;
    kernels.gemm_win_cached = win;
    defer kernels.gemm_win_cached = saved_win;
    const saved_prep = kernels.prepared_mid_force;
    defer kernels.prepared_mid_force = saved_prep;
    const saved_smat = kernels.gemm_simdmat_force;
    defer kernels.gemm_simdmat_force = saved_smat;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try kernels.moeFixture(alloc, c);
    defer f.deinit();
    const xb = try alloc.alloc(u16, f.xf.len);
    for (f.xf, xb) |*v, *b| {
        b.* = @truncate(@as(u32, @bitCast(v.*)) >> 16);
        v.* = @bitCast(@as(u32, b.*) << 16);
    }
    _ = mlx.mlx_array_free(f.arrays[8]);
    f.arrays[8] = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ @intCast(max_rows), @intCast(hidden) }, 2, .bfloat16));

    const yfs = try alloc.alloc(mlx.mlx_array, runs.len);
    var made_yfs: usize = 0;
    defer for (yfs[0..made_yfs]) |yf| {
        _ = mlx.mlx_array_free(yf);
    };
    const cfs = try alloc.alloc(mlx.mlx_array, max_rows);
    var made_cfs: usize = 0;
    defer for (cfs[0..made_cfs]) |cf| {
        _ = mlx.mlx_array_free(cf);
    };
    const pending = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pending);

    const ar = f.arrays;
    for (runs, 0..) |run, ri| {
        var env: kernels.SimdOnly = .{};
        if (run.simd_only) env.force();
        defer if (run.simd_only) env.restore();
        if (run.simdmat != null) kernels.gemm_simdmat_force = run.simdmat else kernels.gemm_simdmat_force = saved_smat;
        kernels.prepared_mid_force = run.prepared;
        const rows = run.rows;
        const xr_full = if (rows == max_rows) ar[8] else try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ @intCast(rows), @intCast(hidden) }, 2, .bfloat16));
        defer if (rows != max_rows) {
            _ = mlx.mlx_array_free(xr_full);
        };
        const sl_full = if (rows == max_rows) ar[7] else try host_side.made(mlx.mlx_array_new_data(f.slots.ptr, &.{@intCast(rows * c.topk)}, 1, .uint32));
        defer if (rows != max_rows) {
            _ = mlx.mlx_array_free(sl_full);
        };
        const sc_full = if (rows == max_rows) ar[9] else try host_side.made(mlx.mlx_array_new_data(f.scores.ptr, &.{@intCast(rows * c.topk)}, 1, .float32));
        defer if (rows != max_rows) {
            _ = mlx.mlx_array_free(sc_full);
        };
        kernels.resetFusedDispatchCount();
        const y = if (run.decode)
            try kernels.moeSwigluFused(s, xr_full, ar[0], ar[3], ar[4], ar[1], ar[3], ar[4], ar[2], ar[5], ar[6], sl_full, sc_full, .bfloat16)
        else blk: {
            var sub_f = f;
            sub_f.arrays[8] = xr_full;
            sub_f.arrays[7] = sl_full;
            sub_f.arrays[9] = sc_full;
            sub_f.slots = f.slots[0 .. rows * c.topk];
            sub_f.scores = f.scores[0 .. rows * c.topk];
            sub_f.window_meta = run.window_meta;
            break :blk try kernels.moePrefillArm(s, &sub_f, c.topk);
        };
        defer _ = mlx.mlx_array_free(y);
        if (run.decode and (run.prepared orelse false)) try std.testing.expectEqual(@as(u32, if (rows >= 2) 5 else 4), kernels.fusedDispatchCount());
        try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y));
        yfs[ri] = mlx.mlx_array_new();
        made_yfs += 1;
        try mlx.check(mlx.mlx_astype(&yfs[ri], y, .float32, s));
        try mlx.check(mlx.mlx_vector_array_append_value(pending, yfs[ri]));
    }
    for (0..max_rows) |r| {
        const slots = f.slots[r * c.topk ..][0..c.topk];
        const scores = f.scores[r * c.topk ..][0..c.topk];
        const xr = try host_side.made(mlx.mlx_array_new_data(xb[r * hidden ..].ptr, &.{@intCast(hidden)}, 1, .bfloat16));
        defer _ = mlx.mlx_array_free(xr);
        const sr = try host_side.made(mlx.mlx_array_new_data(slots.ptr, &.{@intCast(c.topk)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(sr);
        const cr = try host_side.made(mlx.mlx_array_new_data(scores.ptr, &.{@intCast(c.topk)}, 1, .float32));
        defer _ = mlx.mlx_array_free(cr);
        const composite = try kernels.moeSwigluIndexed(s, xr, ar[0], ar[3], ar[4], ar[1], ar[3], ar[4], ar[2], ar[5], ar[6], sr, cr);
        defer _ = mlx.mlx_array_free(composite);
        var cb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cb);
        try mlx.check(mlx.mlx_astype(&cb, composite, .bfloat16, s));
        cfs[r] = mlx.mlx_array_new();
        made_cfs += 1;
        try mlx.check(mlx.mlx_astype(&cfs[r], cb, .float32, s));
        try mlx.check(mlx.mlx_vector_array_append_value(pending, cfs[r]));
    }
    try mlx.check(mlx.mlx_eval(pending));

    // Compute per-row host truth + composite squared error ONCE for all max_rows.
    const comp_ptrs = try alloc.alloc([*]const f32, max_rows);
    for (0..max_rows) |r| {
        comp_ptrs[r] = mlx.mlx_array_data_float32(cfs[r]) orelse return error.F32Unreadable;
    }
    var peaks: Exl3F32Peaks = .{};
    var decoded = try DecodedExperts.init(alloc, c.e);
    const truths = try alloc.alloc(f32, max_rows * hidden);
    const row_comp_err = try alloc.alloc(f64, max_rows);
    const row_ulps_sq = try alloc.alloc(f64, max_rows);
    try decoded.predecodeActive(alloc, &f, c, f.slots[0 .. max_rows * c.topk]);
    if (max_rows >= 2) {
        const Ctx = struct {
            idx: usize,
            start: usize,
            end: usize,
            hidden: usize,
            f: *const kernels.MoeFixture,
            c: kernels.MoeCase,
            truths: []f32,
            comp_ptrs: []const [*]const f32,
            row_comp_err: []f64,
            row_ulps_sq: []f64,
            decoded: *const DecodedExperts,
            errs: *[8]?anyerror,
            peaks_out: *[8]Exl3F32Peaks,

            fn run(ctx: *@This()) void {
                const scratch = std.heap.page_allocator;
                const t_h = scratch.alloc(f32, ctx.hidden) catch {
                    ctx.errs[ctx.idx] = error.OutOfMemory;
                    return;
                };
                defer scratch.free(t_h);
                const t_i = scratch.alloc(f32, ctx.c.inter) catch {
                    ctx.errs[ctx.idx] = error.OutOfMemory;
                    return;
                };
                defer scratch.free(t_i);
                const gy = scratch.alloc(f32, ctx.c.inter) catch {
                    ctx.errs[ctx.idx] = error.OutOfMemory;
                    return;
                };
                defer scratch.free(gy);
                const uy = scratch.alloc(f32, ctx.c.inter) catch {
                    ctx.errs[ctx.idx] = error.OutOfMemory;
                    return;
                };
                defer scratch.free(uy);
                const dy = scratch.alloc(f32, ctx.hidden) catch {
                    ctx.errs[ctx.idx] = error.OutOfMemory;
                    return;
                };
                defer scratch.free(dy);
                var local_peaks: Exl3F32Peaks = .{};
                for (ctx.start..ctx.end) |r| {
                    const slots = ctx.f.slots[r * ctx.c.topk ..][0..ctx.c.topk];
                    const scores = ctx.f.scores[r * ctx.c.topk ..][0..ctx.c.topk];
                    const tr = ctx.truths[r * ctx.hidden ..][0..ctx.hidden];
                    exl3SwigluF32WithScratch(ctx.f.xf[r * ctx.hidden ..][0..ctx.hidden], ctx.f, ctx.c, slots, scores, &local_peaks, tr, ctx.decoded, t_h, t_i, gy, uy, dy) catch |err| {
                        ctx.errs[ctx.idx] = err;
                        return;
                    };
                    const comp = ctx.comp_ptrs[r];
                    var ec: f64 = 0;
                    var uq: f64 = 0;
                    for (tr, 0..) |v, j| {
                        const b: f64 = comp[j];
                        if (!(std.math.isFinite(b) and std.math.isFinite(v))) {
                            ctx.errs[ctx.idx] = error.NonFinite;
                            return;
                        }
                        ec += (b - v) * (b - v);
                        const u = bf16Ulp(v);
                        uq += u * u;
                    }
                    ctx.row_comp_err[r] = ec;
                    ctx.row_ulps_sq[r] = uq;
                }
                ctx.peaks_out[ctx.idx] = local_peaks;
            }
        };
        const n_active: usize = @min(max_rows, 8);
        var ctxs: [8]Ctx = undefined;
        var errs: [8]?anyerror = @splat(null);
        var peaks_out: [8]Exl3F32Peaks = undefined;
        for (0..n_active) |i| {
            const start = (max_rows * i) / n_active;
            const end = (max_rows * (i + 1)) / n_active;
            ctxs[i] = .{
                .idx = i,
                .start = start,
                .end = end,
                .hidden = hidden,
                .f = &f,
                .c = c,
                .truths = truths,
                .comp_ptrs = comp_ptrs,
                .row_comp_err = row_comp_err,
                .row_ulps_sq = row_ulps_sq,
                .decoded = &decoded,
                .errs = &errs,
                .peaks_out = &peaks_out,
            };
        }
        var threads: [8]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..n_active - 1) |i| {
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
                Ctx.run(&ctxs[i]);
                continue;
            };
            spawned += 1;
        }
        Ctx.run(&ctxs[n_active - 1]);
        for (threads[0..spawned]) |th| th.join();
        for (0..n_active) |i| {
            if (errs[i]) |e| return e;
        }
        for (0..n_active) |i| {
            peaks = .{
                .g = @max(peaks.g, peaks_out[i].g),
                .u = @max(peaks.u, peaks_out[i].u),
                .mid = @max(peaks.mid, peaks_out[i].mid),
                .down_inner = @max(peaks.down_inner, peaks_out[i].down_inner),
            };
        }
    } else {
        for (0..max_rows) |r| {
            const slots = f.slots[r * c.topk ..][0..c.topk];
            const scores = f.scores[r * c.topk ..][0..c.topk];
            const tr = truths[r * hidden ..][0..hidden];
            try exl3SwigluF32(alloc, f.xf[r * hidden ..][0..hidden], &f, c, slots, scores, &peaks, tr, &decoded);
            const comp = comp_ptrs[r];
            var ec: f64 = 0;
            var uq: f64 = 0;
            for (tr, 0..) |v, j| {
                const b: f64 = comp[j];
                try std.testing.expect(std.math.isFinite(b) and std.math.isFinite(v));
                ec += (b - v) * (b - v);
                const u = bf16Ulp(v);
                uq += u * u;
            }
            row_comp_err[r] = ec;
            row_ulps_sq[r] = uq;
        }
    }

    for (runs, 0..) |run, ri| {
        const got = mlx.mlx_array_data_float32(yfs[ri]) orelse return error.F32Unreadable;
        var err_new: f64 = 0;
        var err_comp: f64 = 0;
        var ulps_sq: f64 = 0;
        for (0..run.rows) |r| {
            const tr = truths[r * hidden ..][0..hidden];
            for (tr, 0..) |v, j| {
                const g: f64 = got[r * hidden + j];
                try std.testing.expect(std.math.isFinite(g));
                err_new += (g - v) * (g - v);
            }
            err_comp += row_comp_err[r];
            ulps_sq += row_ulps_sq[r];
        }
        if (@sqrt(err_new) > @sqrt(err_comp) + BF16_NO_WORSE_ULPS * @sqrt(ulps_sq)) {
            std.debug.print("bf16 truth seed={d} win={d} rows={d}: squared error {d:.9} > composite {d:.9}\n", .{ c.seed, win, run.rows, err_new, err_comp });
            return error.PrefillWorseThanComposite;
        }
    }
}

const BatchReaderArm = enum { lane, nax, simdmat };
const BatchReaderSpec = struct { n: u32, reader: BatchReaderArm };

fn allThreeBatchReaders(comptime ns: []const u32) [ns.len * 3]BatchReaderSpec {
    var out: [ns.len * 3]BatchReaderSpec = undefined;
    for (ns, 0..) |n, i| {
        out[i * 3] = .{ .n = n, .reader = .lane };
        out[i * 3 + 1] = .{ .n = n, .reader = .nax };
        out[i * 3 + 2] = .{ .n = n, .reader = .simdmat };
    }
    return out;
}

/// Verifies multiple `(n, reader)` weight-reader cases sharing `(cb, win, raw)` in ONE Metal kernel compile and ONE GPU eval.
fn weightReaderBatch(
    comptime tag: [:0]const u8,
    comptime specs: []const BatchReaderSpec,
    comptime cb: exl3.Codebook,
    comptime win: exl3.Window,
    comptime raw: bool,
) !void {
    const t = std.testing;
    const dec: exl3.Decode = .{ .codebook = cb, .window = win, .table = if (cb.tabledHashMask()) exl3.Decode.tabled(cb, .w15).table else null };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;

    const source = comptime blk: {
        @setEvalBranchQuota(2_000_000);
        var buf: [:0]const u8 =
            \\const uint lane = thread_position_in_grid.x % 32u;
            \\const uint tile = thread_position_in_grid.x / 32u;
            \\const uint cid = thread_position_in_grid.y;
            \\device uint *dst = result + cid * (128u * 256u) + tile * 256u + lane * 8u;
            \\switch (cid) {
            \\
        ;
        for (specs, 0..) |sp, ci| {
            buf = buf ++ std.fmt.comptimePrint("  case {d}u: {{\n    constexpr uint N = {d}u;\n", .{ ci, sp.n });
            buf = buf ++ switch (sp.reader) {
                .simdmat =>
                \\    half2 p[4];
                \\    smat_group<N, true>((const device uint *)trellis + tile * (N / 2u), lane, p);
                \\    for (uint j = 0u; j < 4u; j++) {
                \\      dst[2u * j] = as_type<ushort>(p[j].x);
                \\      dst[2u * j + 1u] = as_type<ushort>(p[j].y);
                \\    }
                \\
                ,
                .lane =>
                \\    const device uint *words = (const device uint *)trellis + tile * (N / 2u);
                \\    const auto bits = exl3_lane<N>(words, lane);
                \\    for (uint j = 0u; j < 8u; j += 2u) {
                \\      const uint2 cw = uint2(exl3_lane_word(bits, exl3_lane_sh(N, j)), exl3_lane_word(bits, exl3_lane_sh(N, j + 1u))) & uint2(EXL3_WIN_MASK_N(N));
                \\      const half2 h = exl3_pairh(cw);
                \\      dst[j] = as_type<ushort>(h.x);
                \\      dst[j + 1u] = as_type<ushort>(h.y);
                \\    }
                \\
                ,
                .nax =>
                \\    const nfrag f = nax_wfrag_k<N, true>((const device uint *)trellis + tile * (N / 2u), lane);
                \\    for (uint j = 0u; j < 8u; j++) dst[j] = as_type<ushort>(f[j]);
                \\
                ,
            } ++ "    break;\n  }\n";
        }
        break :blk buf ++ "}\n";
    };
    const identity =
        \\static inline half2 exl3_raw_pair(uint2 cw) { return as_type<half2>(ushort2(cw)); }
        \\#undef exl3_pairh
        \\#undef exl3_mma_pairh
        \\#define exl3_pairh exl3_raw_pair
        \\#define exl3_mma_pairh exl3_raw_pair
        \\
    ;
    const header = comptime src_f16.GEMM_NAX_INCLUDES ++
        kernel_src.codebookHelpers(cb, win) ++
        (if (raw) identity else "") ++
        src_f16.GEMM_SIMDMAT_FRAGS ++
        src_f16.GEMM_NAX_FRAGS;

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var slot: ?mlx.mlx_fast_metal_kernel = null;
    const base_name = comptime "exl3_ktest_batch_" ++ tag ++ kernel_src.cbSuffix(cb) ++ kernel_src.winSuffix(win) ++ (if (raw) "_raw" else "_weights");
    const k = try kernels.getNamedKernel(&slot, (try kernel_src.tableKernelName(alloc, dec, base_name)).ptr, &.{"trellis"}, &.{"result"}, source, try kernel_src.withTableRows(alloc, dec, header));
    defer _ = mlx.mlx_fast_metal_kernel_free(k);

    const max_n = comptime blk: {
        var m: u32 = 0;
        for (specs) |sp| m = @max(m, sp.n);
        break :blk m;
    };
    const trellis_data = try alloc.alloc(u16, 128 * max_n);
    var prng = std.Random.DefaultPrng.init(430);
    for (trellis_data) |*v| v.* = prng.random().int(u16);
    const tr = try host_side.made(mlx.mlx_array_new_data(trellis_data.ptr, &.{ 128, @intCast(max_n) }, 2, .uint16));
    defer _ = mlx.mlx_array_free(tr);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ @intCast(specs.len), 128, 256 }, 3, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128 * 32, @intCast(specs.len), 1));
    const inputs = mlx.mlx_vector_array_new_data(&.{tr}, 1);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs, k, inputs, cfg, s));
    var result = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_vector_array_get(&result, outputs, 0));
    try mlx.check(mlx.mlx_array_eval(result));
    const got = mlx.mlx_array_data_uint32(result) orelse return error.U16Unreadable;

    for (specs, 0..) |sp, ci| {
        const base_off = ci * 128 * 256;
        for (0..128) |tile| {
            var codes: [256]u16 = undefined;
            exl3.unpackTile(trellis_data[tile * sp.n ..][0..sp.n], .{ .n = sp.n }, &codes);
            for (0..32) |lane| {
                const tau = 64 * (lane >> 4) + ((lane & 7) << 3) + ((lane >> 3) & 1);
                for ([_]usize{ 0, 1, 8, 9, 4, 5, 12, 13 }, 0..) |offset, j| {
                    const weight = if (sp.reader == .nax) 2 * tau + offset else lane * 8 + j;
                    const code = codes[weight];
                    const want = if (raw) code else if (cb == .pair1)
                        exl3.decodePair(codes[weight | 1] & win.scalarMask(), exl3.pair1Pair(.{ .n = sp.n }).?)[weight & 1]
                    else if (dec.hashMask(.{ .n = sp.n })) |hm|
                        exl3.decodeHashMask(code & win.scalarMask(), hm)
                    else
                        exl3.decodeCodeword(code & win.scalarMask(), cb);
                    try t.expectEqual(want, got[base_off + tile * 256 + lane * 8 + j]);
                }
            }
        }
    }
}

// Every rate the format admits reads its codewords exactly on every reader. The sorted GEMM takes the fast arms at
// K1, a three-word read, K4 (its own packed prefill branch) and the widest read; a rate that falls back to the
// generic reader fails here.
test "exl3 every admitted rate reads exactly on every reader, and the sorted GEMM takes the fast arms" {
    const w12: exl3.Decode = .{ .codebook = .mcg, .window = .w12 };
    const specs = comptime allThreeBatchReaders(&.{ 16, 22, 24, 32, 40, 42, 48, 64, 96, 128 });
    try weightReaderBatch("admitted_mcg", &specs, .mcg, .w16, true);
    for ([_]u32{ 16, 42, 64, 128 }) |n| {
        const arms = [_]GemmArmSpec{
            .{ .simd_only = false, .check_funnel = .nax_or_simdmat, .expect_funnel = n != 64 },
            .{ .simd_only = true, .check_funnel = .nax_or_simdmat, .expect_funnel = n != 64 },
        };
        try sortedGemmParityArms(.{ .n = n }, w12, 32, 718 + n, .{}, &arms);
    }
}

/// GLM's clamped decode chain at one (rate, window): both lane kernels engage under every codebook
/// GLM's fast paths serve, and the bytes are the staged chain's.
fn laneChainBytesMatch(n: u32, dec: exl3.Decode, rows: usize, seed: u64) !void {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var f = try kernels.moeFixture(arena.allocator(), .{ .hidden = 256, .inter = 256, .e = 8, .rows = rows, .topk = 8, .rate = .{ .n = n }, .dec = dec, .seed = seed, .banks = .{ 0.125, 0.25, 0.125, 0.25 }, .x_scale = 8 });
    defer f.deinit();
    const a = f.arrays;
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, a[8], .bfloat16, s));
    const old = try clampedSortedReference(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], 8, 10, .bfloat16);
    defer _ = mlx.mlx_array_free(old);
    const lanes = kernels.lane_decode_dispatches;
    const got = try kernels.moeSwigluClampedWithShared(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], 8, 10, .bfloat16, null);
    defer _ = mlx.mlx_array_free(got);
    try std.testing.expectEqual(lanes + @as(usize, if (dec.codebook.servesLaneFastPaths()) 2 else 0), kernels.lane_decode_dispatches);
    var cs: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (cs) |c| {
        _ = mlx.mlx_array_free(c);
    };
    try mlx.check(mlx.mlx_contiguous(&cs[0], old, false, s));
    try mlx.check(mlx.mlx_contiguous(&cs[1], got, false, s));
    const vec = mlx.mlx_vector_array_new_data(&cs, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    const p0 = mlx.mlx_array_data_bfloat16(cs[0]) orelse return error.Bf16Unreadable;
    const p1 = mlx.mlx_array_data_bfloat16(cs[1]) orelse return error.Bf16Unreadable;
    try std.testing.expectEqualSlices(u16, p0[0..mlx.mlx_array_size(cs[0])], p1[0..mlx.mlx_array_size(cs[1])]);
}

// A window is one mask in the decode helper every arm inlines, so each low rate's decoded weights are held to the host
// on every reader at the window table's ends: the narrowest mask and none. The sorted GEMM takes the fast arms there.
test "exl3 every K1.5 to K2 rate decodes exactly on every reader at the window ends, and the sorted GEMM takes the fast arms" {
    const specs = comptime allThreeBatchReaders(&.{ 24, 26, 32 });
    inline for (.{ exl3.Window.w8, exl3.Window.w16 }) |win| {
        try weightReaderBatch("k1p5_k2_mcg", &specs, .mcg, win, false);
        const dec: exl3.Decode = .{ .codebook = .mcg, .window = win };
        inline for (.{ 24, 26, 32 }) |n| {
            const seed: u64 = 100 * @as(u64, n) + win.bits();
            const arms = [_]GemmArmSpec{
                .{ .simd_only = false, .check_funnel = .nax_or_simdmat, .expect_funnel = true },
                .{ .simd_only = true, .check_funnel = .nax_or_simdmat, .expect_funnel = true },
            };
            try sortedGemmParityArms(.{ .n = n }, dec, 32, seed, .{}, &arms);
        }
    }
}

const ALPHA_W15: exl3.Decode = .{ .codebook = .alpha, .window = .w15 };

test "exl3 alpha prefill GEMM holds the host-decode parity bar on the NAX, simdgroup-matrix and scalar bodies" {
    const arms = [_]GemmArmSpec{
        .{ .simd_only = false, .simdmat = null },
        .{ .simd_only = true, .simdmat = true },
        .{ .simd_only = true, .simdmat = false },
    };
    for ([_]exl3.Rate{ .{ .n = 32 }, .{ .n = 42 }, .{ .n = 48 }, exl3.Rate.fromK(4) }) |rate| {
        for (0..kernels.PARITY_SEEDS) |i| try sortedGemmParityArms(rate, ALPHA_W15, 32, 3001 + 10 * rate.n + i, .{}, &arms);
        if (rate.n == 42) for (0..kernels.PARITY_SEEDS) |i| {
            try sortedGemmParityArms(rate, ALPHA_W15, 32, 3501 + i, .{ .in_dim = 2560, .out_dim = 640 }, &arms);
        };
    }
}

test "exl3 alpha decode chain matches the host SwiGLU reference and the host tile decode" {
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg, .{ .n = 40 }, ALPHA_W15);
    try fusedChainMatchesHost(exl3.fixtures.k4, exl3.Rate.fromK(4), ALPHA_W15);
    for (0..kernels.PARITY_SEEDS) |i| {
        for ([_]u32{ 32, 42, 48, 64 }) |n| try indexedParityCooler(.{ .n = n }, 128, 128, 4, 10, 4001 + 10 * n + i, ALPHA_W15);
    }
    try indexedParityCooler(.{ .n = 32 }, 2560, 640, 4, 10, 4901, ALPHA_W15);
    try indexedParityCooler(.{ .n = 42 }, 640, 2560, 4, 10, 4903, ALPHA_W15);
}

test "exl3 alpha decode and prefill rows hold the f32-truth bar at Flash-Next's top-k" {
    const runs = [_]Bf16RowRun{
        .{ .rows = 1, .decode = true },
        .{ .rows = 4, .decode = true },
        .{ .rows = 9, .decode = true },
        .{ .rows = 33, .decode = false },
    };
    for ([_]u32{ 32, 42, 48, 64 }) |n| {
        try bf16TruthCaseMultiRows(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = 33, .rate = .{ .n = n }, .dec = ALPHA_W15, .seed = 5000 + 10 * n, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, &runs);
    }
    try bf16TruthCaseMultiRows(.{ .e = 32, .hidden = 2560, .inter = 640, .topk = 10, .rows = 4, .rate = .{ .n = 32 }, .dec = ALPHA_W15, .seed = 5901, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, &.{
        .{ .rows = 1, .decode = true },
        .{ .rows = 4, .decode = true },
    });
}

const PAIR1_W16: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };

const PAIR1_NS = [_]u32{ 24, 28, 32, 36, 40, 42, 48, 56, 64 };

// K1.5, a fractional rate and K4's own branch; the readers hold every rate.
test "exl3 PAIR1 prefill GEMM holds the host-decode parity bar on the NAX, simdgroup-matrix and scalar bodies" {
    const arms = [_]GemmArmSpec{
        .{ .simd_only = false, .simdmat = null },
        .{ .simd_only = true, .simdmat = true },
        .{ .simd_only = true, .simdmat = false },
    };
    for ([_]exl3.Rate{ .{ .n = 24 }, .{ .n = 42 }, exl3.Rate.fromK(4) }) |rate| {
        try sortedGemmParityArms(rate, PAIR1_W16, 32, 3001 + 10 * rate.n, .{}, &arms);
    }
}

test "exl3 PAIR1 branch-free aligned uint2+uint NAX loads match host decode across every 4-multiple rate" {
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const nax_arm = [_]GemmArmSpec{.{ .simd_only = false, .simdmat = null }};
    for ([_]u32{ 28, 36, 40, 44, 48, 52, 56, 60 }) |n| {
        try sortedGemmParityArms(.{ .n = n }, PAIR1_W16, 32, 3700 + n, .{}, &nax_arm);
    }
}

test "exl3 PAIR1 decode chain matches the host SwiGLU reference and the host tile decode" {
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg, .{ .n = 40 }, PAIR1_W16);
    try fusedChainMatchesHost(exl3.fixtures.k4, exl3.Rate.fromK(4), PAIR1_W16);
    for (0..kernels.PARITY_SEEDS) |i| {
        for (PAIR1_NS) |n| try indexedParityCooler(.{ .n = n }, 128, 128, 4, 10, 4001 + 10 * n + i, PAIR1_W16);
    }
    try indexedParityCooler(.{ .n = 32 }, 2560, 640, 4, 10, 4901, PAIR1_W16);
    try indexedParityCooler(.{ .n = 42 }, 640, 2560, 4, 10, 4903, PAIR1_W16);
}

// K1.5, PAIR1's first three-word lane read and K4; one decode row, a verify block and a prefill.
test "exl3 PAIR1 decode and prefill rows hold the f32-truth bar at Flash-Next's top-k" {
    try bf16TruthCaseMultiRows(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = 33, .rate = .{ .n = 24 }, .dec = PAIR1_W16, .seed = 5240, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, &.{
        .{ .rows = 1, .decode = true },
        .{ .rows = 33, .decode = false },
    });
    try bf16TruthCaseMultiRows(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = 4, .rate = .{ .n = 46 }, .dec = PAIR1_W16, .seed = 5460, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, &.{
        .{ .rows = 1, .decode = true },
        .{ .rows = 4, .decode = true },
    });
    try bf16TruthCaseMultiRows(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = 33, .rate = .{ .n = 64 }, .dec = PAIR1_W16, .seed = 5640, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, &.{
        .{ .rows = 4, .decode = true },
        .{ .rows = 33, .decode = false },
    });
    try bf16TruthCaseMultiRows(.{ .e = 32, .hidden = 2560, .inter = 640, .topk = 10, .rows = 4, .rate = .{ .n = 32 }, .dec = PAIR1_W16, .seed = 5901, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, &.{
        .{ .rows = 1, .decode = true },
        .{ .rows = 4, .decode = true },
    });
}

test "exl3 GLM serves PAIR1 on its lane fast paths with the staged chain's bytes" {
    for ([_]u32{ 24, 36, 40 }) |n| for ([_]usize{ 1, 3, 4 }) |rows| try laneChainBytesMatch(n, PAIR1_W16, rows, 6200 + rows);
}

test "exl3 PAIR1 lane chains at n48 and n56 keep the staged chain's bytes, the third-word lanes of n56 among them" {
    for ([_]u32{ 48, 56 }) |n| for ([_]usize{ 1, 3 }) |rows| try laneChainBytesMatch(n, PAIR1_W16, rows, 6300 + n + rows);
}

test "exl3 GLM serves spec1 and std1 on its lane fast paths with the staged chain's bytes" {
    for ([_]exl3.Decode{ kernels.SPEC1_W15, kernels.STD1_W15 }) |dec| for ([_]usize{ 1, 3, 4 }) |rows| try laneChainBytesMatch(36, dec, rows, 6200 + rows);
}

fn perRate(win: exl3.Window) exl3.Decode {
    return .{ .codebook = .spec1, .window = win, .table = kernels.SPEC1_PER_RATE.table };
}

test "exl3 SPEC1 per-rate table: the prefill GEMM holds the host-decode parity bar on every body" {
    const arms = [_]GemmArmSpec{
        .{ .simd_only = false, .simdmat = null },
        .{ .simd_only = true, .simdmat = true },
        .{ .simd_only = true, .simdmat = false },
    };
    for ([_]exl3.Rate{ .{ .n = 24 }, .{ .n = 42 }, .{ .n = 64 } }) |rate| {
        try sortedGemmParityArms(rate, kernels.SPEC1_PER_RATE, 32, 3001 + 10 * rate.n, .{}, &arms);
    }
}

test "exl3 SPEC1 per-rate table: the decode chain matches the host SwiGLU reference and the host tile decode" {
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg, .{ .n = 40 }, kernels.SPEC1_PER_RATE);
    try fusedChainMatchesHost(exl3.fixtures.k4, exl3.Rate.fromK(4), kernels.SPEC1_PER_RATE);
    for (0..kernels.PARITY_SEEDS) |i| {
        for (kernels.PER_RATE_NS) |n| try indexedParityCooler(.{ .n = n }, 128, 128, 4, 10, 4001 + 10 * n + i, kernels.SPEC1_PER_RATE);
    }
    try indexedParityCooler(.{ .n = 32 }, 2560, 640, 4, 10, 4901, kernels.SPEC1_PER_RATE);
    try indexedParityCooler(.{ .n = 42 }, 640, 2560, 4, 10, 4903, kernels.SPEC1_PER_RATE);
}

test "exl3 SPEC1 per-rate table: decode and prefill rows hold the f32-truth bar at Flash-Next's top-k" {
    try bf16TruthCaseMultiRows(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = 33, .rate = .{ .n = 24 }, .dec = kernels.SPEC1_PER_RATE, .seed = 5240, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, &.{
        .{ .rows = 1, .decode = true },
        .{ .rows = 33, .decode = false },
    });
    try bf16TruthCaseMultiRows(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = 4, .rate = .{ .n = 42 }, .dec = kernels.SPEC1_PER_RATE, .seed = 5420, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, &.{
        .{ .rows = 1, .decode = true },
        .{ .rows = 4, .decode = true },
    });
    try bf16TruthCaseMultiRows(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = 33, .rate = .{ .n = 64 }, .dec = kernels.SPEC1_PER_RATE, .seed = 5640, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, &.{
        .{ .rows = 4, .decode = true },
        .{ .rows = 33, .decode = false },
    });
}

// Each kernel of the chain decodes its own rate's row: two rates, on the one-row and the lane kernels.
test "exl3 SPEC1 per-rate table: GLM's lane fast paths keep the staged chain's bytes" {
    for ([_]u32{ 24, 64 }) |n| for ([_]usize{ 1, 4 }) |rows| try laneChainBytesMatch(n, perRate(.w12), rows, 6200 + rows);
}

test "exl3 SPEC1 below K1.5 and above K4: the prefill GEMM, the decode chain and the f32-truth bar hold" {
    const dec = kernels.SPEC1_PER_RATE;
    const all_arms = [_]GemmArmSpec{
        .{ .simd_only = false, .simdmat = null },
        .{ .simd_only = true, .simdmat = true },
        .{ .simd_only = true, .simdmat = false },
    };
    const all_runs = [_]Bf16RowRun{
        .{ .rows = 1, .decode = true },
        .{ .rows = 4, .decode = true },
        .{ .rows = 33, .decode = false },
    };
    for (kernels.SPEC1_WIDE_NS, 0..) |n, ni| {
        const rate: exl3.Rate = .{ .n = n };
        const arm_set: []const GemmArmSpec = if (ni == 0) &all_arms else all_arms[ni % 3 .. ni % 3 + 1];
        try sortedGemmParityArms(rate, dec, 32, 3001 + 10 * n, .{}, arm_set);
        const runs_set: []const Bf16RowRun = if (n == 16 or n == 128) &all_runs else all_runs[ni % 3 .. ni % 3 + 1];
        try bf16TruthCaseMultiRows(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = 33, .rate = rate, .dec = dec, .seed = 5000 + 10 * n, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, runs_set);
        try indexedParityCooler(rate, 128, 128, 4, 10, 4001 + 10 * n, dec);
    }
}

fn bf16Bytes(s: mlx.mlx_stream, a: mlx.mlx_array, out: *mlx.mlx_array) ![]const u8 {
    try mlx.check(mlx.mlx_contiguous(out, a, false, s));
    try mlx.check(mlx.mlx_array_eval(out.*));
    const p = mlx.mlx_array_data_bfloat16(out.*) orelse return error.Bf16Unreadable;
    return std.mem.sliceAsBytes(p[0..mlx.mlx_array_size(out.*)]);
}

/// A MiMo verify block against each row's own one-row decode tick, on a bank so small that
/// the rows share most experts: every row's bytes must be its tick's (greedy MTP == serial).
fn verifyRowsMatchDecodeTicks(c: kernels.MoeCase) !void {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    kernels.setDecodeParams(c.dec);
    defer kernels.setDecodeParams(.mul1);
    kernels.prepared_mid_force = true;
    defer kernels.prepared_mid_force = null;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try kernels.moeFixture(alloc, c);
    defer f.deinit();
    const xb = try alloc.alloc(u16, f.xf.len);
    for (f.xf, xb) |v, *b| b.* = @truncate(@as(u32, @bitCast(v)) >> 16);
    _ = mlx.mlx_array_free(f.arrays[8]);
    f.arrays[8] = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ @intCast(c.rows), @intCast(c.hidden) }, 2, .bfloat16));
    const ar = f.arrays;
    kernels.grouped_engaged = false;
    const block = try kernels.moeSwigluFused(s, ar[8], ar[0], ar[3], ar[4], ar[1], ar[3], ar[4], ar[2], ar[5], ar[6], ar[7], ar[9], .bfloat16);
    defer _ = mlx.mlx_array_free(block);
    try std.testing.expect(kernels.grouped_engaged);
    var block_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(block_c);
    try mlx.check(mlx.mlx_contiguous(&block_c, block, false, s));
    const tick_cs = try alloc.alloc(mlx.mlx_array, c.rows);
    var made_ticks: usize = 0;
    defer for (tick_cs[0..made_ticks]) |tc| {
        _ = mlx.mlx_array_free(tc);
    };
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_vector_array_append_value(ev, block_c));
    for (0..c.rows) |ri| {
        const x_r = try host_side.made(mlx.mlx_array_new_data(xb[ri * c.hidden ..].ptr, &.{ 1, @intCast(c.hidden) }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(x_r);
        const slots_r = try host_side.made(mlx.mlx_array_new_data(f.slots[ri * c.topk ..].ptr, &.{@intCast(c.topk)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(slots_r);
        const scores_r = try host_side.made(mlx.mlx_array_new_data(f.scores[ri * c.topk ..].ptr, &.{@intCast(c.topk)}, 1, .float32));
        defer _ = mlx.mlx_array_free(scores_r);
        const tick = try kernels.moeSwigluFused(s, x_r, ar[0], ar[3], ar[4], ar[1], ar[3], ar[4], ar[2], ar[5], ar[6], slots_r, scores_r, .bfloat16);
        defer _ = mlx.mlx_array_free(tick);
        tick_cs[ri] = mlx.mlx_array_new();
        made_ticks += 1;
        try mlx.check(mlx.mlx_contiguous(&tick_cs[ri], tick, false, s));
        try mlx.check(mlx.mlx_vector_array_append_value(ev, tick_cs[ri]));
    }
    try mlx.check(mlx.mlx_eval(ev));
    const bp = mlx.mlx_array_data_bfloat16(block_c) orelse return error.Bf16Unreadable;
    const want = std.mem.sliceAsBytes(bp[0..mlx.mlx_array_size(block_c)]);
    const row_bytes = c.hidden * 2;
    for (0..c.rows) |ri| {
        const tp = mlx.mlx_array_data_bfloat16(tick_cs[ri]) orelse return error.Bf16Unreadable;
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(tp[0..mlx.mlx_array_size(tick_cs[ri])]), want[ri * row_bytes ..][0..row_bytes]);
    }
}

test "exl3 MiMo verify rows sharing experts are bit-identical to their one-row decode ticks" {
    for ([_]usize{ 2, 3, 4 }) |rows| {
        try verifyRowsMatchDecodeTicks(.{ .e = 16, .hidden = 1024, .inter = 512, .topk = 8, .rows = rows, .rate = .{ .n = 40 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = 318, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 });
    }
}

const GroupRoute = enum { one_expert, half, none, skewed };

fn shuffled(rnd: std.Random, row: []u32) void {
    rnd.shuffle(u32, row);
}

/// Planted overlap: `one_expert` puts every row on the same experts, `half` shares half of each row's
/// experts across all rows, `none` gives every row its own. Each row's order is shuffled so the sharing
/// slots do not line up by position.
fn plantedRouting(alloc: std.mem.Allocator, route: GroupRoute, rows: usize, topk: usize, e: usize, rnd: std.Random) ![]u32 {
    if (route == .skewed) return kernels.moeRouting(alloc, rows, topk, e, rnd);
    const out = try alloc.alloc(u32, rows * topk);
    const shared = if (route == .one_expert) topk else if (route == .half) topk / 2 else 0;
    for (0..rows) |r| {
        const row = out[r * topk ..][0..topk];
        for (row[0..shared], 0..) |*v, i| v.* = @intCast(i);
        for (row[shared..], 0..) |*v, i| v.* = @intCast(shared + r * (topk - shared) + i);
        shuffled(rnd, row);
    }
    return out;
}

fn plantedExperts(route: GroupRoute, rows: usize, topk: usize) usize {
    return switch (route) {
        .one_expert => topk,
        .half => topk / 2 + rows * (topk - topk / 2),
        .none => rows * topk,
        .skewed => @max(topk + 6, 24),
    };
}

/// A multi-row block on the grouped arm of capacity `bucket` against each row's own one-row decode tick:
/// every row's bytes must be its tick's.
fn groupedRowsMatchTicks(c: kernels.MoeCase, route: GroupRoute, bucket: c_int, selfprep: bool) !void {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    kernels.setDecodeParams(c.dec);
    defer kernels.setDecodeParams(.mul1);
    defer {
        kernels.prepared_mid_force = null;
        kernels.group_force = null;
        kernels.pair_selfprep_for_test = false;
    }
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var e_case = c;
    e_case.e = plantedExperts(route, c.rows, c.topk);
    var f = try kernels.moeFixture(alloc, e_case);
    defer f.deinit();
    var prng = std.Random.DefaultPrng.init(c.seed ^ 0x9e3779b9);
    const slots = try plantedRouting(alloc, route, c.rows, c.topk, e_case.e, prng.random());
    _ = mlx.mlx_array_free(f.arrays[7]);
    f.arrays[7] = try host_side.made(mlx.mlx_array_new_data(slots.ptr, &.{@intCast(slots.len)}, 1, .uint32));
    const xb = try alloc.alloc(u16, f.xf.len);
    for (f.xf, xb) |v, *b| b.* = @truncate(@as(u32, @bitCast(v)) >> 16);
    _ = mlx.mlx_array_free(f.arrays[8]);
    f.arrays[8] = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ @intCast(c.rows), @intCast(c.hidden) }, 2, .bfloat16));
    const ar = f.arrays;
    kernels.prepared_mid_force = true;
    kernels.group_force = bucket;
    kernels.pair_selfprep_for_test = selfprep;
    kernels.grouped_widest = 0;
    const block = try kernels.moeSwigluFused(s, ar[8], ar[0], ar[3], ar[4], ar[1], ar[3], ar[4], ar[2], ar[5], ar[6], ar[7], ar[9], .bfloat16);
    defer _ = mlx.mlx_array_free(block);
    try std.testing.expectEqual(bucket, kernels.grouped_widest);
    var block_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(block_c);
    try mlx.check(mlx.mlx_contiguous(&block_c, block, false, s));
    kernels.prepared_mid_force = false;
    kernels.group_force = null;
    kernels.pair_selfprep_for_test = false;
    const tick_cs = try alloc.alloc(mlx.mlx_array, c.rows);
    var made_ticks: usize = 0;
    defer for (tick_cs[0..made_ticks]) |tc| {
        _ = mlx.mlx_array_free(tc);
    };
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_vector_array_append_value(ev, block_c));
    for (0..c.rows) |ri| {
        const x_r = try host_side.made(mlx.mlx_array_new_data(xb[ri * c.hidden ..].ptr, &.{ 1, @intCast(c.hidden) }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(x_r);
        const slots_r = try host_side.made(mlx.mlx_array_new_data(slots[ri * c.topk ..].ptr, &.{@intCast(c.topk)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(slots_r);
        const scores_r = try host_side.made(mlx.mlx_array_new_data(f.scores[ri * c.topk ..].ptr, &.{@intCast(c.topk)}, 1, .float32));
        defer _ = mlx.mlx_array_free(scores_r);
        const tick = try kernels.moeSwigluFused(s, x_r, ar[0], ar[3], ar[4], ar[1], ar[3], ar[4], ar[2], ar[5], ar[6], slots_r, scores_r, .bfloat16);
        defer _ = mlx.mlx_array_free(tick);
        tick_cs[ri] = mlx.mlx_array_new();
        made_ticks += 1;
        try mlx.check(mlx.mlx_contiguous(&tick_cs[ri], tick, false, s));
        try mlx.check(mlx.mlx_vector_array_append_value(ev, tick_cs[ri]));
    }
    try mlx.check(mlx.mlx_eval(ev));
    const bp = mlx.mlx_array_data_bfloat16(block_c) orelse return error.Bf16Unreadable;
    const want = std.mem.sliceAsBytes(bp[0..mlx.mlx_array_size(block_c)]);
    const row_bytes = c.hidden * 2;
    for (0..c.rows) |ri| {
        const tp = mlx.mlx_array_data_bfloat16(tick_cs[ri]) orelse return error.Bf16Unreadable;
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(tp[0..mlx.mlx_array_size(tick_cs[ri])]), want[ri * row_bytes ..][0..row_bytes]);
    }
}

const GROUP_ROUTES = [_]GroupRoute{ .one_expert, .half, .none, .skewed };

/// The served grouping (`DECODE_GROUP_MEMBERS`) on verify blocks of `rows_set` under each of `routes`.
fn groupedCodecSweep(dec: exl3.Decode, n: u32, seed: u64, rows_set: []const usize, routes: []const GroupRoute) !void {
    for (rows_set) |rows| for (routes) |route| {
        const c: kernels.MoeCase = .{ .e = 0, .hidden = 1024, .inter = 512, .topk = 10, .rows = rows, .rate = .{ .n = n }, .dec = dec, .seed = seed + rows, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 };
        try groupedRowsMatchTicks(c, route, kernels.DECODE_GROUP_MEMBERS, false);
    };
}

// Every planted overlap at the narrowest block and the widest the prepared arm serves (its slots span three ballot
// words); the grouping is codec-free, so another codebook runs one block.
test "exl3 grouped decode rows are bit-identical to their one-row ticks at the served grouping, planted overlap, MCG and MUL1" {
    try groupedCodecSweep(.{ .codebook = .mcg, .window = .w12 }, 40, 11000, &.{ 2, 8 }, &GROUP_ROUTES);
    try groupedCodecSweep(.mul1, 64, 11200, &.{8}, &.{.half});
}

test "exl3 grouped decode rows are bit-identical to their one-row ticks under PAIR1 and SPEC1" {
    try groupedCodecSweep(PAIR1_W16, 36, 11300, &.{8}, &.{.half});
    try groupedCodecSweep(PAIR1_W16, 46, 11350, &.{8}, &.{.half});
    try groupedCodecSweep(kernels.SPEC1_W15, 42, 11400, &.{8}, &.{.half});
}

test "exl3 the served grouping stays the MiMo pair: prepared multi-row blocks only" {
    try std.testing.expectEqual(@as(c_int, 2), kernels.decodeGroupFor(true, 4096, 2048, 4, 32));
    try std.testing.expectEqual(@as(c_int, 2), kernels.decodeGroupFor(true, 4096, 2048, 8, 64));
    try std.testing.expectEqual(@as(c_int, 0), kernels.decodeGroupFor(true, 4096, 2048, 1, 8));
    try std.testing.expectEqual(@as(c_int, 0), kernels.decodeGroupFor(false, 4096, 2048, 4, 40));
    try std.testing.expectEqual(@as(c_int, 0), kernels.decodeGroupFor(true, 2560, 640, 4, 40));
    kernels.grouped_off_for_test = true;
    defer kernels.grouped_off_for_test = false;
    try std.testing.expectEqual(@as(c_int, 0), kernels.decodeGroupFor(true, 4096, 2048, 4, 32));
}

var group_select_kernel: ?mlx.mlx_fast_metal_kernel = null;

const GROUP_SELECT_TEST_SOURCE: [:0]const u8 =
    \\const uint first = uint(threadgroup_position_in_grid.y);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\if (lid == 0u) out[first * (uint(GROUP) + 1u)] = 0xffffffffu;
++ src_fused.GROUP_SELECT_SOURCE ++
    \\if (lid == 0u) {
    \\  out[first * (uint(GROUP) + 1u)] = m;
    \\  for (uint j = 0u; j < uint(GROUP); j++) out[first * (uint(GROUP) + 1u) + 1u + j] = members[j];
    \\}
;

test "exl3 expert grouping leads each run of GROUP same-expert slots, at any slot count" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(910);
    const rnd = prng.random();
    const kernel = try kernels.getNamedKernel(&group_select_kernel, "sushi_exl3_group_select_test", &.{"slots"}, &.{"out"}, GROUP_SELECT_TEST_SOURCE, "");
    const Case = struct { nslots: usize, group: c_int, slots: [160]u32, out: mlx.mlx_array };
    var cases: [6 * 4 * kernels.GROUP_BUCKETS.len]Case = undefined;
    var n_cases: usize = 0;
    defer for (cases[0..n_cases]) |c| {
        _ = mlx.mlx_array_free(c.out);
    };
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    for ([_]usize{ 8, 40, 64, 65, 100, 160 }) |nslots| for ([_]u32{ 1, 2, 3, 16 }) |experts| for (kernels.GROUP_BUCKETS) |group| {
        var slots: [160]u32 = undefined;
        for (slots[0..nslots]) |*v| v.* = rnd.uintLessThan(u32, experts);
        const input = mlx.mlx_array_new_data(&slots, &.{@intCast(nslots)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(input);
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const width: usize = @intCast(group + 1);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{@intCast(nslots * width)}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128, @intCast(nslots), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GROUP", group));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSLOTS", @intCast(nslots)));
        const out = try kernels.applyUnary(s, kernel, &.{input}, cfg);
        cases[n_cases] = .{ .nslots = nslots, .group = group, .slots = slots, .out = out };
        n_cases += 1;
        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, out));
    };
    try mlx.check(mlx.mlx_eval(eval_vec));
    for (cases[0..n_cases]) |c| {
        const width: usize = @intCast(c.group + 1);
        const got = mlx.mlx_array_data_uint32(c.out) orelse return error.U32Unreadable;
        for (0..c.nslots) |first| {
            var rank: usize = 0;
            for (c.slots[0..first]) |v| rank += @intFromBool(v == c.slots[first]);
            const row = got[first * width ..][0..width];
            if (rank % @as(usize, @intCast(c.group)) != 0) {
                try std.testing.expectEqual(@as(u32, 0xffffffff), row[0]);
                continue;
            }
            var members: [16]u32 = undefined;
            var m: usize = 0;
            for (first..c.nslots) |i| {
                if (c.slots[i] != c.slots[first] or m == @as(usize, @intCast(c.group))) continue;
                members[m] = @intCast(i);
                m += 1;
            }
            try std.testing.expectEqual(@as(u32, @intCast(m)), row[0]);
            try std.testing.expectEqualSlices(u32, members[0..m], row[1..][0..m]);
        }
    }
}

/// Decode row counts the f32-truth bars sweep: one row, the narrowest group, a part-filled one and the widest.
const SEED_ROWS = [_]usize{ 1, 2, 5, 8 };

test "exl3 MCG n48 BF16 decode and NAX preserve f32 truth" {
    const runs = [_]Bf16RowRun{
        .{ .rows = 1, .decode = true, .prepared = false },
        .{ .rows = 2, .decode = true, .prepared = false },
        .{ .rows = 5, .decode = true, .prepared = false },
        .{ .rows = 8, .decode = true, .prepared = false },
        .{ .rows = 1, .decode = true, .prepared = true },
        .{ .rows = 2, .decode = true, .prepared = true },
        .{ .rows = 5, .decode = true, .prepared = true },
        .{ .rows = 8, .decode = true, .prepared = true },
        .{ .rows = 33, .decode = false },
    };
    try bf16TruthCaseMultiRows(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = 33, .rate = .{ .n = 48 }, .dec = exl3.Decode.tabled(.mcg, .w12), .seed = 318, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, &runs);
}

test "exl3 MCG K2.5 BF16 decode and NAX preserve f32 truth" {
    const runs = [_]Bf16RowRun{
        .{ .rows = 1, .decode = true, .prepared = false },
        .{ .rows = 2, .decode = true, .prepared = false },
        .{ .rows = 5, .decode = true, .prepared = false },
        .{ .rows = 8, .decode = true, .prepared = false },
        .{ .rows = 1, .decode = true, .prepared = true },
        .{ .rows = 2, .decode = true, .prepared = true },
        .{ .rows = 5, .decode = true, .prepared = true },
        .{ .rows = 8, .decode = true, .prepared = true },
        .{ .rows = 33, .decode = false },
    };
    try bf16TruthCaseMultiRows(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 8, .rows = 33, .rate = .{ .n = 40 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = 318, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, true, &runs);
}

test "exl3 Sushi CPU dispatch selects fast layouts for every rate" {
    for (8..65) |half| {
        const n: u32 = @intCast(half * 2);
        try std.testing.expectEqual(n != 64, kernels.funnelReads(n));
        try std.testing.expectEqual(n, (try kernels.packedRate(@intCast(n))).n);
    }
}

test "exl3 Sushi GPU decode and prefill match scalar truth at K1 K1.5 K3 K5 K8" {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    defer kernels.prepared_mid_force = null;
    defer kernels.gemm_simdmat_force = null;
    // Each rate's bits under MCG; MUL1's decode once, at K3. Decouple prepared/window_meta across rates and arms.
    const cases = [_]struct { n: u32, cb: exl3.Codebook }{
        .{ .n = 16, .cb = .mcg },
        .{ .n = 24, .cb = .mcg },
        .{ .n = 48, .cb = .mul1 },
        .{ .n = 48, .cb = .mcg },
        .{ .n = 80, .cb = .mcg },
        .{ .n = 128, .cb = .mcg },
    };
    const three_arms = [_]GemmArmSpec{
        .{ .simd_only = false, .simdmat = true, .check_funnel = .nax_and_simdmat },
        .{ .simd_only = true, .simdmat = true, .check_funnel = .nax_and_simdmat },
        .{ .simd_only = true, .simdmat = false, .check_funnel = .nax_and_simdmat },
    };
    for (cases, 0..) |cs, ci| {
        const dec: exl3.Decode = .{ .codebook = cs.cb, .window = .w12 };
        try indexedParityCooler(.{ .n = cs.n }, 256, 128, 8, 4, 913, dec);
        try sortedGemmParityArms(.{ .n = cs.n }, dec, 32, 913, .{}, &three_arms);
        var run_buf: [10]Bf16RowRun = undefined;
        var n_runs: usize = 0;
        if (cs.n == 48 and cs.cb == .mcg) {
            run_buf[n_runs] = .{ .rows = 1, .decode = true, .prepared = false };
            n_runs += 1;
            run_buf[n_runs] = .{ .rows = 4, .decode = true, .prepared = false };
            n_runs += 1;
            run_buf[n_runs] = .{ .rows = 1, .decode = true, .prepared = true };
            n_runs += 1;
            run_buf[n_runs] = .{ .rows = 4, .decode = true, .prepared = true };
            n_runs += 1;
        } else {
            run_buf[n_runs] = .{ .rows = if (ci % 4 < 2) @as(usize, 1) else 4, .decode = true, .prepared = ci % 2 == 1 };
            n_runs += 1;
        }
        for (0..3) |arm| {
            const simd_only = arm != 0;
            const smat: bool = arm != 2;
            if ((ci == 3 and arm == 0) or (ci == 1 and arm == 1) or (ci == 4 and arm == 2)) {
                run_buf[n_runs] = .{ .rows = 33, .decode = false, .window_meta = false, .simd_only = simd_only, .simdmat = smat };
                n_runs += 1;
                run_buf[n_runs] = .{ .rows = 33, .decode = false, .window_meta = true, .simd_only = simd_only, .simdmat = smat };
                n_runs += 1;
            } else if (arm == ci % 3) {
                run_buf[n_runs] = .{ .rows = 33, .decode = false, .window_meta = ci % 2 == 0, .simd_only = simd_only, .simdmat = smat };
                n_runs += 1;
            }
        }
        try bf16TruthCaseMultiRows(.{ .e = 8, .hidden = 256, .inter = 128, .topk = 4, .rows = 33, .rate = .{ .n = cs.n }, .dec = dec, .seed = 913, .banks = kernels.SERVED_W12_BANKS, .x_scale = 3 }, 32, false, run_buf[0..n_runs]);
    }
}

test "MiMo EXL3 streaming CPU slab capacities preserve resident kernel arms" {
    const t = std.testing;
    for (1..257) |slots| {
        try t.expect(sorted_windows.gpuWindowPrefillOn(4096, 2048, @intCast(slots), 8));
        for (1..9) |rows| try t.expect(kernels.preparedMidOn(4096, 2048, @intCast(slots), 8, @intCast(rows), .bfloat16));
    }
    try t.expect(!sorted_windows.gpuWindowPrefillOn(4096, 2048, 0, 8));
    try t.expect(!sorted_windows.gpuWindowPrefillOn(4096, 2048, 257, 8));
    try t.expect(!kernels.preparedMidOn(4096, 2048, 0, 8, 1, .bfloat16));
    try t.expect(!kernels.preparedMidOn(4096, 2048, 257, 8, 1, .bfloat16));
    try t.expect(!kernels.preparedMidOn(4096, 2048, 16, 8, 9, .bfloat16));
    try t.expect(!kernels.preparedMidOn(4096, 2048, 16, 8, 1, .float16));
    try t.expect(sorted_windows.gpuWindowPrefillOn(2560, 640, 16, 10));
    try t.expect(!kernels.preparedMidOn(2560, 640, 16, 10, 1, .bfloat16));
    for (2..10) |rows| try t.expect(kernels.preparedMidOn(2560, 640, 16, 10, @intCast(rows), .bfloat16));
    try t.expect(!kernels.preparedMidOn(2560, 640, 16, 10, 10, .bfloat16));
}

test "exl3 shared reduction preserves the routed output rounding before addition" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(1701);
    const rnd = prng.random();
    var ih: [10 * 256]u16 = undefined;
    var vh: [4 * 256]u16 = undefined;
    var sh: [256]f32 = undefined;
    for (&ih) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 3);
    for (&vh) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 2);
    for (&sh) |*v| v.* = (rnd.float(f32) * 2 - 1) * 4;
    const inner = mlx.mlx_array_new_data(&ih, &.{ 10, 256 }, 2, .float16);
    defer _ = mlx.mlx_array_free(inner);
    const svh = mlx.mlx_array_new_data(&vh, &.{ 4, 256 }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    const slots = mlx.mlx_array_new_data(&[_]u32{ 0, 1, 2, 3, 0, 2, 1, 3, 0, 2 }, &.{10}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const scores = mlx.mlx_array_new_data(&[_]f32{ 0.03, 0.08, 0.15, 0.2, 0.02, 0.01, 0.09, 0.17, 0.11, 0.14 }, &.{10}, 1, .float32);
    defer _ = mlx.mlx_array_free(scores);
    const shared_f32 = mlx.mlx_array_new_data(&sh, &.{256}, 1, .float32);
    defer _ = mlx.mlx_array_free(shared_f32);
    inline for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dtype| {
        var shared = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(shared);
        try mlx.check(mlx.mlx_astype(&shared, shared_f32, dtype, s));
        const routed = try kernels.downFinishReduce(s, inner, svh, slots, scores, 256, 1, 10, dtype);
        defer _ = mlx.mlx_array_free(routed);
        var expected = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(expected);
        try mlx.check(mlx.mlx_add(&expected, routed, shared, s));
        const got = try kernels.downFinishReduceShared(s, inner, svh, slots, scores, 256, 1, 10, dtype, shared);
        defer _ = mlx.mlx_array_free(got);
        var ef = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ef);
        var gf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gf);
        try mlx.check(mlx.mlx_astype(&ef, expected, .float32, s));
        try mlx.check(mlx.mlx_astype(&gf, got, .float32, s));
        try mlx.check(mlx.mlx_array_eval(ef));
        try mlx.check(mlx.mlx_array_eval(gf));
        const ep = mlx.mlx_array_data_float32(ef).?;
        const gp = mlx.mlx_array_data_float32(gf).?;
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ep[0..256]), std.mem.sliceAsBytes(gp[0..256]));
    }
}

test "exl3 gated shared reduction equals MLX sigmoid, multiply and add for every bf16 gate logit" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(1702);
    const rnd = prng.random();
    var ih: [10 * 256]u16 = undefined;
    var vh: [4 * 256]u16 = undefined;
    var dh: [256]u16 = undefined;
    for (&ih) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 3);
    for (&vh) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 2);
    for (&dh) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) * 2 - 1) * 4)) >> 16);
    const inner = mlx.mlx_array_new_data(&ih, &.{ 10, 256 }, 2, .float16);
    defer _ = mlx.mlx_array_free(inner);
    const svh = mlx.mlx_array_new_data(&vh, &.{ 4, 256 }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    const slots = mlx.mlx_array_new_data(&[_]u32{ 0, 1, 2, 3, 0, 2, 1, 3, 0, 2 }, &.{10}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const scores = mlx.mlx_array_new_data(&[_]f32{ 0.03, 0.08, 0.15, 0.2, 0.02, 0.01, 0.09, 0.17, 0.11, 0.14 }, &.{10}, 1, .float32);
    defer _ = mlx.mlx_array_free(scores);
    const down = mlx.mlx_array_new_data(&dh, &.{256}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(down);
    const routed = try kernels.downFinishReduce(s, inner, svh, slots, scores, 256, 1, 10, .bfloat16);
    defer _ = mlx.mlx_array_free(routed);

    const chunk = 4096;
    var logit_bits: u32 = 0;
    while (logit_bits < 0x10000) {
        var got: [chunk]mlx.mlx_array = undefined;
        var want: [chunk]mlx.mlx_array = undefined;
        var live: usize = 0;
        defer for (0..live) |i| {
            _ = mlx.mlx_array_free(got[i]);
            _ = mlx.mlx_array_free(want[i]);
        };
        while (live < chunk and logit_bits < 0x10000) {
            const bits: u16 = @intCast(logit_bits);
            const in_edge = (bits & 0x7fff) <= 0x0004 or (bits & 0x7f80) >= 0x7f00;
            logit_bits += if (in_edge) @as(u32, 1) else 16;
            if ((bits & 0x7f80) == 0x7f80 and (bits & 0x7f) != 0) continue;
            const gate = mlx.mlx_array_new_data(&bits, &.{1}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(gate);
            got[live] = try kernels.downFinishReduceGatedShared(s, inner, svh, slots, scores, 256, 1, 10, down, gate);
            var sig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sig);
            var gated = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gated);
            want[live] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_sigmoid(&sig, gate, s));
            try mlx.check(mlx.mlx_multiply(&gated, sig, down, s));
            try mlx.check(mlx.mlx_add(&want[live], routed, gated, s));
            live += 1;
        }
        const pending = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(pending);
        for (0..live) |i| {
            try mlx.check(mlx.mlx_vector_array_append_value(pending, got[i]));
            try mlx.check(mlx.mlx_vector_array_append_value(pending, want[i]));
        }
        try mlx.check(mlx.mlx_eval(pending));
        for (0..live) |i| try t.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(want[i]).?[0..256], mlx.mlx_array_data_bfloat16(got[i]).?[0..256]);
    }
}

// Staged oracle keeps the original projection and reduction ordering.
fn clampedSortedReference(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate_t: mlx.mlx_array,
    gate_suh: mlx.mlx_array,
    gate_svh: mlx.mlx_array,
    up_t: mlx.mlx_array,
    up_suh: mlx.mlx_array,
    up_svh: mlx.mlx_array,
    down_t: mlx.mlx_array,
    down_suh: mlx.mlx_array,
    down_svh: mlx.mlx_array,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
    topk: c_int,
    limit: c_int,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    const rows = sh[0];
    const hidden = sh[1];
    const nslots = rows * topk;
    const repeated = try kernels.repeatRows(s, x, rows, topk);
    defer _ = mlx.mlx_array_free(repeated);
    var order = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(order);
    try mlx.check(mlx.mlx_argsort_axis(&order, slots, 0, s));
    var sorted_slots = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sorted_slots);
    try mlx.check(mlx.mlx_take_axis(&sorted_slots, slots, order, 0, s));
    var sorted_x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sorted_x);
    try mlx.check(mlx.mlx_take_axis(&sorted_x, repeated, order, 0, s));
    const prep_g = try kernels.prepareIndexed(s, sorted_x, gate_suh, sorted_slots);
    defer _ = mlx.mlx_array_free(prep_g);
    const prep_u = try kernels.prepareIndexed(s, sorted_x, up_suh, sorted_slots);
    defer _ = mlx.mlx_array_free(prep_u);
    const decode = rows <= kernels.DECODE_ROWS_MAX;
    const gate = if (decode) try kernels.indexedGemvCoopF16(s, prep_g, gate_t, sorted_slots) else try kernels.innerGemmSorted(s, prep_g, gate_t, sorted_slots);
    defer _ = mlx.mlx_array_free(gate);
    const up = if (decode) try kernels.indexedGemvCoopF16(s, prep_u, up_t, sorted_slots) else try kernels.innerGemmSorted(s, prep_u, up_t, sorted_slots);
    defer _ = mlx.mlx_array_free(up);
    const prepared = try kernels.midSwigluPrepWithLimit(s, gate, up, gate_svh, up_svh, down_suh, sorted_slots, mlx.getShape(gate)[1], nslots, limit);
    defer _ = mlx.mlx_array_free(prepared);
    const down = if (decode) try kernels.indexedGemvCoopF16(s, prepared, down_t, sorted_slots) else try kernels.innerGemmSorted(s, prepared, down_t, sorted_slots);
    defer _ = mlx.mlx_array_free(down);
    var inverse = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inverse);
    try mlx.check(mlx.mlx_argsort_axis(&inverse, order, 0, s));
    var original_order = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(original_order);
    try mlx.check(mlx.mlx_take_axis(&original_order, down, inverse, 0, s));
    return kernels.downFinishReduce(s, original_order, down_svh, slots, scores, hidden, rows, topk, out_dtype);
}

// K1, the served K2.25, a three-word read, K4 and the widest read; one row, the widest lane block and the first prefill.
test "exl3 clamped routing takes the lane kernels and preserves staged bytes at each reader class's rate" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    const dim = 256;
    const experts = 8;
    const topk = 8;
    kernels.setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer kernels.setDecodeParams(.{ .codebook = .mul1, .window = .w16 });
    var random = std.Random.DefaultPrng.init(89031);
    const rnd = random.random();
    const Case = struct { rows: usize, dt: mlx.mlx_dtype };
    const all_cases = [_]Case{
        .{ .rows = 1, .dt = .bfloat16 },
        .{ .rows = 16, .dt = .bfloat16 },
        .{ .rows = 17, .dt = .bfloat16 },
        .{ .rows = 1, .dt = .float32 },
    };
    for ([_]c_int{ 16, 36, 42, 56, 64, 128 }, 0..) |n, ni| {
        const bits = try a.alloc(u16, experts * 16 * 16 * @as(usize, @intCast(n)));
        defer a.free(bits);
        rnd.bytes(std.mem.sliceAsBytes(bits));
        var scales: [experts * dim]u16 = undefined;
        for (&scales) |*v| v.* = exl3.f32ToF16Bits(0.125 + rnd.float(f32) * 0.125);
        const tr = try host_side.made(mlx.mlx_array_new_data(bits.ptr, &[_]c_int{ experts, 16, 16, n }, 4, .uint16));
        defer _ = mlx.mlx_array_free(tr);
        const sc = try host_side.made(mlx.mlx_array_new_data(&scales, &[_]c_int{ experts, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(sc);
        const sub = [_]Case{
            .{ .rows = if (ni % 2 == 0) @as(usize, 1) else 16, .dt = .bfloat16 },
            .{ .rows = if (ni % 3 == 0) @as(usize, 17) else 16, .dt = if (ni == 4) .float32 else .bfloat16 },
        };
        const cases: []const Case = if (n == 36) &all_cases else &sub;
        for (cases) |cs| {
            const rows = cs.rows;
            const dtype = cs.dt;
            const x = try a.alloc(f32, rows * dim);
            defer a.free(x);
            for (x) |*v| v.* = (rnd.float(f32) - 0.5) * 32;
            const ids = try a.alloc(u32, rows * topk);
            defer a.free(ids);
            const weights = try a.alloc(f32, rows * topk);
            defer a.free(weights);
            for (ids, weights, 0..) |*id, *w, i| {
                id.* = @intCast((experts - 1 - i % experts + i / topk) % experts);
                w.* = 0.0625 * @as(f32, @floatFromInt(1 + i % 5));
            }
            const xf = try host_side.made(mlx.mlx_array_new_data(x.ptr, &[_]c_int{ @intCast(rows), dim }, 2, .float32));
            defer _ = mlx.mlx_array_free(xf);
            const sl = try host_side.made(mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(ids.len)}, 1, .uint32));
            defer _ = mlx.mlx_array_free(sl);
            const ws = try host_side.made(mlx.mlx_array_new_data(weights.ptr, &[_]c_int{@intCast(weights.len)}, 1, .float32));
            defer _ = mlx.mlx_array_free(ws);
            var xa = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xa);
            try mlx.check(mlx.mlx_astype(&xa, xf, dtype, s));
            const old = try clampedSortedReference(s, xa, tr, sc, sc, tr, sc, sc, tr, sc, sc, sl, ws, topk, 10, dtype);
            defer _ = mlx.mlx_array_free(old);
            const lanes = kernels.lane_decode_dispatches;
            const got = try kernels.moeSwigluClampedWithShared(s, xa, tr, sc, sc, tr, sc, sc, tr, sc, sc, sl, ws, topk, 10, dtype, null);
            defer _ = mlx.mlx_array_free(got);
            const lane_rows = dtype == .bfloat16 and rows <= kernels.DECODE_ROWS_MAX;
            try std.testing.expectEqual(lanes + @as(usize, if (lane_rows) 2 else 0), kernels.lane_decode_dispatches);
            var old32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(old32);
            var got32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got32);
            try mlx.check(mlx.mlx_astype(&old32, old, .float32, s));
            try mlx.check(mlx.mlx_astype(&got32, got, .float32, s));
            const vec = mlx.mlx_vector_array_new_data(&.{ old32, got32 }, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_eval(vec));
            const n_el = mlx.mlx_array_size(old32);
            const po = mlx.mlx_array_data_float32(old32) orelse return error.F32Unreadable;
            const pg = mlx.mlx_array_data_float32(got32) orelse return error.F32Unreadable;
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(po[0..n_el]), std.mem.sliceAsBytes(pg[0..n_el]));
        }
    }
}

test "exl3 clamped routing preserves GLM production width bytes" {
    try mlx.requireGpu();
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    const dec = exl3.Decode{ .codebook = .mcg, .window = .w12 };
    kernels.setDecodeParams(dec);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // Build the 57 MB 4096x2048 fixture ONCE for max_rows=17 and slice rows 1, 16, 17, evaluating all 6 outputs in one sync.
    var f = try kernels.moeFixture(alloc, .{
        .hidden = 4096,
        .inter = 2048,
        .e = 8,
        .rows = 17,
        .topk = 8,
        .rate = .{ .n = 36 },
        .dec = dec,
        .seed = 621,
        .banks = .{ 0.125, 0.25, 0.125, 0.25 },
        .x_scale = 8,
    });
    defer f.deinit();
    const a = f.arrays;
    const xb = try alloc.alloc(u16, f.xf.len);
    for (f.xf, xb) |v, *b| b.* = @truncate(@as(u32, @bitCast(v)) >> 16);

    const row_list = [_]usize{ 1, 16, 17 };
    var olds: [row_list.len]mlx.mlx_array = undefined;
    var gots: [row_list.len]mlx.mlx_array = undefined;
    var made: usize = 0;
    defer for (0..made) |i| {
        _ = mlx.mlx_array_free(olds[i]);
        _ = mlx.mlx_array_free(gots[i]);
    };
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    for (row_list, 0..) |rows, ri| {
        const x = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &[_]c_int{ @intCast(rows), 4096 }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(x);
        const sl = try host_side.made(mlx.mlx_array_new_data(f.slots.ptr, &[_]c_int{@intCast(rows * 8)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(sl);
        const sc = try host_side.made(mlx.mlx_array_new_data(f.scores.ptr, &[_]c_int{@intCast(rows * 8)}, 1, .float32));
        defer _ = mlx.mlx_array_free(sc);
        const old = try clampedSortedReference(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], sl, sc, 8, 10, .bfloat16);
        defer _ = mlx.mlx_array_free(old);
        const lanes = kernels.lane_decode_dispatches;
        const got = try kernels.moeSwigluClampedWithShared(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], sl, sc, 8, 10, .bfloat16, null);
        defer _ = mlx.mlx_array_free(got);
        // Decode widths take the lane gate/up and lane down kernels at every window.
        try std.testing.expectEqual(lanes + @as(usize, if (rows <= kernels.DECODE_ROWS_MAX) 2 else 0), kernels.lane_decode_dispatches);
        olds[ri] = mlx.mlx_array_new();
        gots[ri] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&olds[ri], old, .float32, s));
        try mlx.check(mlx.mlx_astype(&gots[ri], got, .float32, s));
        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, olds[ri]));
        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, gots[ri]));
        made += 1;
    }
    try mlx.check(mlx.mlx_eval(eval_vec));
    for (0..made) |i| {
        const n = mlx.mlx_array_size(olds[i]);
        const p0 = (mlx.mlx_array_data_float32(olds[i]) orelse return error.F32Unreadable)[0..n];
        const p1 = (mlx.mlx_array_data_float32(gots[i]) orelse return error.F32Unreadable)[0..n];
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1));
    }
}

test "exl3 unsorted paired prepare preserves distinct scale planes at GLM widths" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const experts = 288;
    const topk = 8;
    var random = std.Random.DefaultPrng.init(235124);
    const rnd = random.random();
    for ([_]usize{ 128, 4096 }) |dim| {
        const gate = try a.alloc(u16, experts * dim);
        defer a.free(gate);
        const up = try a.alloc(u16, experts * dim);
        defer a.free(up);
        for (gate, up) |*g, *u| {
            g.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 2);
            u.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 3);
        }
        const ga = mlx.mlx_array_new_data(gate.ptr, &[_]c_int{ experts, @intCast(dim) }, 2, .float16);
        defer _ = mlx.mlx_array_free(ga);
        const ua = mlx.mlx_array_new_data(up.ptr, &[_]c_int{ experts, @intCast(dim) }, 2, .float16);
        defer _ = mlx.mlx_array_free(ua);
        for ([_]usize{ 1, 8, 16 }) |rows| {
            const input = try a.alloc(f32, rows * dim);
            defer a.free(input);
            for (input) |*x| x.* = (rnd.float(f32) - 0.5) * 32;
            const ids = try a.alloc(u32, rows * topk);
            defer a.free(ids);
            for (ids, 0..) |*id, i| id.* = if (i % topk == 0) 287 else @intCast((i * 37) % experts);
            const xf = mlx.mlx_array_new_data(input.ptr, &[_]c_int{ @intCast(rows), @intCast(dim) }, 2, .float32);
            defer _ = mlx.mlx_array_free(xf);
            const sl = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(ids.len)}, 1, .uint32);
            defer _ = mlx.mlx_array_free(sl);
            inline for (.{ mlx.mlx_dtype.float32, mlx.mlx_dtype.bfloat16 }) |dtype| {
                var x = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x);
                try mlx.check(mlx.mlx_astype(&x, xf, dtype, s));
                const repeated = try kernels.repeatRows(s, x, @intCast(rows), topk);
                defer _ = mlx.mlx_array_free(repeated);
                const oldg = try kernels.prepareIndexed(s, repeated, ga, sl);
                defer _ = mlx.mlx_array_free(oldg);
                const oldu = try kernels.prepareIndexed(s, repeated, ua, sl);
                defer _ = mlx.mlx_array_free(oldu);
                const new = try kernels.pairPrepareFromTokens(s, x, ga, ua, sl, null, @intCast(dim), @intCast(ids.len), topk);
                defer _ = mlx.mlx_array_free(new[0]);
                defer _ = mlx.mlx_array_free(new[1]);
                try std.testing.expectEqualSlices(u8, try gemvOutBytes(oldg), try gemvOutBytes(new[0]));
                try std.testing.expectEqualSlices(u8, try gemvOutBytes(oldu), try gemvOutBytes(new[1]));
            }
        }
    }
}

test "exl3 GLM GPU windows match host metadata with zero padded windows" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const experts = 288;
    for ([_]usize{ 1, 31, 32, 33, 296, 1024 }) |n| for (0..3) |pattern| {
        const ids = try a.alloc(u32, n);
        defer a.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(switch (pattern) {
            0 => (i % 5) * 47,
            1 => i % experts,
            else => if (i % 101 == 0) @as(usize, experts - 1) else 7,
        });
        const raw = mlx.mlx_array_new_data(ids.ptr, &.{@intCast(n)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(raw);
        var order = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(order);
        var sorted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sorted);
        try mlx.check(mlx.mlx_argsort_axis(&order, raw, 0, s));
        try mlx.check(mlx.mlx_take_axis(&sorted, raw, order, 0, s));
        for ([_]c_int{ 16, 32 }) |win| {
            const host = try kernels.buildWindowTableHost(s, sorted, @intCast(n), win);
            defer _ = mlx.mlx_array_free(host.starts);
            defer _ = mlx.mlx_array_free(host.nlives);
            const metadata = try kernels.clampedWindowTable(s, sorted, order, @intCast(n), win, experts, true);
            defer _ = mlx.mlx_array_free(metadata.inverse);
            const gpu = metadata.table;
            defer _ = mlx.mlx_array_free(gpu.starts);
            defer _ = mlx.mlx_array_free(gpu.nlives);
            try std.testing.expectEqual(@as(c_int, @intCast(@min(n, (n + @as(usize, @intCast(win)) - 1) / @as(usize, @intCast(win)) + experts))), gpu.nwin);
            try mlx.check(mlx.mlx_array_eval(gpu.starts));
            try mlx.check(mlx.mlx_array_eval(gpu.nlives));
            const starts = mlx.mlx_array_data_uint32(gpu.starts).?[0..@intCast(gpu.nwin)];
            const lives = mlx.mlx_array_data_uint32(gpu.nlives).?[0..@intCast(gpu.nwin)];
            const used: usize = @intCast(host.nwin);
            try std.testing.expectEqualSlices(u32, mlx.mlx_array_data_uint32(host.starts).?[0..used], starts[0..used]);
            try std.testing.expectEqualSlices(u32, mlx.mlx_array_data_uint32(host.nlives).?[0..used], lives[0..used]);
            for (starts[used..], lives[used..]) |begin, live| {
                try std.testing.expectEqual(@as(u32, 0), begin);
                try std.testing.expectEqual(@as(u32, 0), live);
            }
        }
    };
}

fn clampedGpuWindowBytes(hidden: usize, inter: usize, n: u32) !void {
    return clampedWindowBytes(hidden, inter, n, true);
}

fn clampedWindowBytes(hidden: usize, inter: usize, n: u32, aligned: bool) !void {
    const prior = kernels.gemm_align_cached;
    kernels.gemm_align_cached = aligned;
    defer kernels.gemm_align_cached = prior;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const experts = 288;
    const rows = 37;
    const topk = 8;
    var f = try kernels.moeFixture(a, .{
        .hidden = hidden,
        .inter = inter,
        .e = experts,
        .rows = rows,
        .topk = topk,
        .rate = .{ .n = n },
        .dec = .{ .codebook = .mcg, .window = .w12 },
        .seed = 8320 + n,
        .banks = .{ 0.125, 0.25, 0.125, 0.25 },
        .x_scale = 8,
    });
    defer f.deinit();
    const v = f.arrays;
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, v[8], .bfloat16, s));
    var refs: [3]mlx.mlx_array = @splat(.{});
    var gots: [3]mlx.mlx_array = @splat(.{});
    defer for (0..3) |i| {
        if (refs[i].ctx != null) _ = mlx.mlx_array_free(refs[i]);
        if (gots[i].ctx != null) _ = mlx.mlx_array_free(gots[i]);
    };
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    for (0..3) |pattern| {
        var ids: [rows * topk]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast(switch (pattern) {
            0 => (i % topk) * 35,
            1 => (i * 17) % experts,
            else => if ((i / topk) % 11 == 0) 280 + i % topk else i % topk,
        });
        const slots = try host_side.made(mlx.mlx_array_new_data(&ids, &.{rows * topk}, 1, .uint32));
        defer _ = mlx.mlx_array_free(slots);
        const reference = try clampedSortedReference(s, x, v[0], v[3], v[4], v[1], v[3], v[4], v[2], v[5], v[6], slots, v[9], topk, 10, .bfloat16);
        defer _ = mlx.mlx_array_free(reference);
        kernels.resetFusedDispatchCount();
        const actual = try kernels.moeSwigluClampedWithShared(s, x, v[0], v[3], v[4], v[1], v[3], v[4], v[2], v[5], v[6], slots, v[9], topk, 10, .bfloat16, null);
        defer _ = mlx.mlx_array_free(actual);
        try std.testing.expectEqual(@as(u32, 4), kernels.fusedDispatchCount());
        refs[pattern] = mlx.mlx_array_new();
        gots[pattern] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&refs[pattern], reference, .float32, s));
        try mlx.check(mlx.mlx_astype(&gots[pattern], actual, .float32, s));
        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, refs[pattern]));
        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, gots[pattern]));
    }
    try mlx.check(mlx.mlx_eval(eval_vec));
    for (0..3) |pattern| {
        const n_el = mlx.mlx_array_size(refs[pattern]);
        const pr = mlx.mlx_array_data_float32(refs[pattern]) orelse return error.F32Unreadable;
        const pg = mlx.mlx_array_data_float32(gots[pattern]) orelse return error.F32Unreadable;
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(pr[0..n_el]), std.mem.sliceAsBytes(pg[0..n_el]));
    }
}

// K1, the served K2.25, a three-word read, K4 and the widest read: the reader tests hold every rate.
test "exl3 GLM GPU windows preserve 288 expert bytes at each reader class's rate" {
    try mlx.requireGpu();
    kernels.setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer kernels.setDecodeParams(.mul1);
    for ([_]u32{ 16, 36, 42, 64, 128 }) |n| try clampedGpuWindowBytes(128, 128, n);
}

test "exl3 paired cooperative projections preserve separate F16 bytes" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const stream = mlx.gpuStream();
    kernels.setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer kernels.setDecodeParams(.{ .codebook = .mul1, .window = .w16 });
    var random = std.Random.DefaultPrng.init(563891);
    const rnd = random.random();
    // K1, the served K2.25, a three-word read, K4 and the widest read: the reader tests hold every rate.
    for ([_]c_int{ 16, 36, 42, 64, 128 }) |rate| {
        const bits = try a.alloc(u16, 3 * 8 * 16 * @as(usize, @intCast(rate)));
        defer a.free(bits);
        var banks: [2]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (banks[0..made]) |v| {
            _ = mlx.mlx_array_free(v);
        };
        for (&banks) |*bank| {
            for (bits) |*v| v.* = rnd.int(u16);
            bank.* = mlx.mlx_array_new_data(bits.ptr, &[_]c_int{ 3, 8, 16, rate }, 4, .uint16);
            made += 1;
        }
        var g: [8 * 128]u16 = undefined;
        var u: [8 * 128]u16 = undefined;
        var ids: [8]u32 = undefined;
        for (&g, &u) |*gv, *uv| {
            gv.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 8);
            uv.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 8);
        }
        for (&ids, 0..) |*id, i| id.* = @intCast((i * 7) % 3);
        const xg = mlx.mlx_array_new_data(&g, &[_]c_int{ 8, 128 }, 2, .float16);
        defer _ = mlx.mlx_array_free(xg);
        const xu = mlx.mlx_array_new_data(&u, &[_]c_int{ 8, 128 }, 2, .float16);
        defer _ = mlx.mlx_array_free(xu);
        const slots = mlx.mlx_array_new_data(&ids, &[_]c_int{8}, 1, .uint32);
        defer _ = mlx.mlx_array_free(slots);
        const expected = [_]mlx.mlx_array{ try kernels.indexedGemvCoopF16(stream, xg, banks[0], slots), try kernels.indexedGemvCoopF16(stream, xu, banks[1], slots) };
        defer for (expected) |v| {
            _ = mlx.mlx_array_free(v);
        };
        kernels.resetFusedDispatchCount();
        const got = (try kernels.indexedPairCoopF16(stream, xg, xu, banks[0], banks[1], slots)) orelse return error.TestExpectedPairedProjection;
        try std.testing.expectEqual(@as(u32, 1), kernels.fusedDispatchCount());
        defer for (got) |v| {
            _ = mlx.mlx_array_free(v);
        };
        for (got, expected) |value, reference| try std.testing.expectEqualSlices(u8, try gemvOutBytes(reference), try gemvOutBytes(value));
    }
}

test "exl3 paired cooperative projections preserve GLM width and mixed rate fallback" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    kernels.setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer kernels.setDecodeParams(.mul1);
    for ([_]usize{ 1, 16 }) |rows| {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var f = try kernels.moeFixture(a, .{ .hidden = 4096, .inter = 2048, .e = 8, .rows = rows, .topk = 8, .rate = .{ .n = 36 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = 29632 + rows, .banks = .{ 0.125, 0.25, 0.125, 0.25 }, .x_scale = 8 });
        defer f.deinit();
        const v = f.arrays;
        var random = std.Random.DefaultPrng.init(9762 + rows);
        var planes: [2]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (planes[0..made]) |value| {
            _ = mlx.mlx_array_free(value);
        };
        for (&planes) |*plane| {
            const data = try a.alloc(u16, rows * 8 * 4096);
            for (data) |*value| value.* = exl3.f32ToF16Bits((random.random().float(f32) - 0.5) * 8);
            plane.* = mlx.mlx_array_new_data(data.ptr, &.{ @intCast(rows * 8), 4096 }, 2, .float16);
            made += 1;
        }
        const pair = (try kernels.indexedPairCoopF16(s, planes[0], planes[1], v[0], v[1], v[7])) orelse return error.TestExpectedPairedProjection;
        defer for (pair) |value| {
            _ = mlx.mlx_array_free(value);
        };
        for (pair, planes, [_]mlx.mlx_array{ v[0], v[1] }) |actual, plane, bank| {
            const expected = try kernels.indexedGemvCoopF16(s, plane, bank, v[7]);
            defer _ = mlx.mlx_array_free(expected);
            try std.testing.expectEqualSlices(u8, try gemvOutBytes(expected), try gemvOutBytes(actual));
        }
        const mixed_up = mlx.mlx_array_new_data(f.up_t.ptr, &.{ 8, 256, 128, 32 }, 4, .uint16);
        defer _ = mlx.mlx_array_free(mixed_up);
        try std.testing.expect((try kernels.indexedPairCoopF16(s, planes[0], planes[1], v[0], mixed_up, v[7])) == null);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, v[8], .bfloat16, s));
        const expected = try clampedSortedReference(s, x, v[0], v[3], v[4], mixed_up, v[3], v[4], v[2], v[5], v[6], v[7], v[9], 8, 10, .bfloat16);
        defer _ = mlx.mlx_array_free(expected);
        const actual = try kernels.moeSwigluClampedWithShared(s, x, v[0], v[3], v[4], mixed_up, v[3], v[4], v[2], v[5], v[6], v[7], v[9], 8, 10, .bfloat16, null);
        defer _ = mlx.mlx_array_free(actual);
        var ef = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ef);
        var af = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(af);
        try mlx.check(mlx.mlx_astype(&ef, expected, .float32, s));
        try mlx.check(mlx.mlx_astype(&af, actual, .float32, s));
        try std.testing.expectEqualSlices(u8, try gemvOutBytes(ef), try gemvOutBytes(af));
    }
}

test "exl3 GLM sorted finish retains stride fallback bytes" {
    try mlx.requireGpu();
    kernels.setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer kernels.setDecodeParams(.mul1);
    try clampedWindowBytes(128, 128, 36, false);
}

// Lane-ordered half4 gate/up pair; each row keeps the indexed pair's arithmetic.
fn lanePairChain(s: mlx.mlx_stream, v: [10]mlx.mlx_array, x: mlx.mlx_array, hidden: c_int, rows: c_int, arm: usize) ![2]mlx.mlx_array {
    const prepared = if (arm >= 1) try kernels.lanePairPrepare(s, x, v[3], v[4], v[7], null, hidden, rows * 8, 8) else try kernels.pairPrepareFromTokens(s, x, v[3], v[4], v[7], null, hidden, rows * 8, 8);
    defer _ = mlx.mlx_array_free(prepared[0]);
    defer _ = mlx.mlx_array_free(prepared[1]);
    return (if (arm >= 1) try kernels.lanePairCoopWith(s, prepared[0], prepared[1], v[0], v[1], v[7], arm == 2) else try kernels.indexedPairCoopF16(s, prepared[0], prepared[1], v[0], v[1], v[7])) orelse error.TestExpectedLanePair;
}

fn lanePairCase(hidden: usize, inter: usize, rows: usize, rate: u32) !void {
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var f = try kernels.moeFixture(arena.allocator(), .{ .hidden = hidden, .inter = inter, .e = 8, .rows = rows, .topk = 8, .rate = .{ .n = rate }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = 78314 + rows, .banks = .{ 0.125, 0.25, 0.125, 0.25 }, .x_scale = 8 });
    defer f.deinit();
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, f.arrays[8], .bfloat16, s));
    var up_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up_scale);
    try mlx.check(mlx.mlx_negative(&up_scale, f.arrays[3], s));
    var banks = f.arrays;
    banks[4] = up_scale;
    const expected = try lanePairChain(s, banks, x, @intCast(hidden), @intCast(rows), 0);
    defer for (expected) |v| {
        _ = mlx.mlx_array_free(v);
    };
    const actual = try lanePairChain(s, banks, x, @intCast(hidden), @intCast(rows), 1);
    defer for (actual) |v| {
        _ = mlx.mlx_array_free(v);
    };
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    for (expected) |v| try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, v));
    for (actual) |v| try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, v));
    var one: ?[2]mlx.mlx_array = null;
    defer if (one) |o| for (o) |v| {
        _ = mlx.mlx_array_free(v);
    };
    if (rows == 1) {
        const engaged = kernels.one_row_coop_dispatches;
        one = try lanePairChain(s, banks, x, @intCast(hidden), 1, 2);
        try std.testing.expectEqual(engaged + 1, kernels.one_row_coop_dispatches);
        for (one.?) |v| try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, v));
    }
    try mlx.check(mlx.mlx_eval(eval_vec));
    for (expected, actual) |want, got| try std.testing.expectEqualSlices(u8, try gemvOutBytes(want), try gemvOutBytes(got));
    if (one) |o| for (expected, o) |want, got| try std.testing.expectEqualSlices(u8, try gemvOutBytes(want), try gemvOutBytes(got));
}

test "exl3 GLM lane half4 pair exact bytes" {
    try mlx.requireGpu();
    kernels.setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer kernels.setDecodeParams(.mul1);
    // A two-word, a three-word and K4's read on the lane kernel; the one-row kernel also at two wide reads; the served
    // width at one row and at the widest lane block.
    for ([_]u32{ 32, 42, 64 }) |n| try lanePairCase(256, 128, 3, n);
    for ([_]u32{ 36, 42, 112, 128 }) |n| try lanePairCase(256, 128, 1, n);
    for ([_]usize{ 1, 16 }) |rows| try lanePairCase(4096, 2048, rows, 36);
}

fn downLaneCase(hidden: usize, inter: usize, rows: usize, rate: u32) !void {
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try kernels.moeFixture(a, .{ .hidden = hidden, .inter = inter, .e = 8, .rows = rows, .topk = 8, .rate = .{ .n = rate }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = 99211 + rate + rows, .banks = .{ 0.125, 0.25, 0.125, 0.25 }, .x_scale = 8 });
    defer f.deinit();
    var prng = std.Random.DefaultPrng.init(7821 + rate);
    var planes: [2]mlx.mlx_array = undefined;
    var made: usize = 0;
    defer for (planes[0..made]) |v| {
        _ = mlx.mlx_array_free(v);
    };
    for (&planes) |*p| {
        const data = try a.alloc(u16, rows * 8 * inter);
        for (data) |*v| v.* = exl3.f32ToF16Bits((prng.random().float(f32) - 0.5) * 128);
        p.* = try host_side.made(mlx.mlx_array_new_data(data.ptr, &.{ @intCast(rows * 8), @intCast(inter) }, 2, .float16));
        made += 1;
    }
    const scale = try a.alloc(u16, 8 * inter);
    for (scale) |*v| v.* = exl3.f32ToF16Bits((prng.random().float(f32) - 0.5) * 0.5);
    const up_scale = try host_side.made(mlx.mlx_array_new_data(scale.ptr, &.{ 8, @intCast(inter) }, 2, .float16));
    defer _ = mlx.mlx_array_free(up_scale);
    const v = f.arrays;
    const args = DownLaneArgs{ .s = s, .g = planes[0], .u = planes[1], .v = v, .up_scale = up_scale, .inter = @intCast(inter), .slots = @intCast(rows * 8) };
    const expected = try downLaneArm(args, 0);
    defer _ = mlx.mlx_array_free(expected);
    var actuals: [2]mlx.mlx_array = @splat(.{});
    var n_act: usize = 0;
    defer for (actuals[0..n_act]) |act| {
        _ = mlx.mlx_array_free(act);
    };
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, expected));
    for (2..if (rows == 1) 4 else 3) |arm| {
        const engaged = kernels.one_row_coop_dispatches;
        actuals[n_act] = try downLaneArm(args, arm);
        try std.testing.expectEqual(engaged + @intFromBool(arm == 3), kernels.one_row_coop_dispatches);
        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, actuals[n_act]));
        n_act += 1;
    }
    try mlx.check(mlx.mlx_eval(eval_vec));
    const want_b = try gemvOutBytes(expected);
    for (actuals[0..n_act]) |act| try std.testing.expectEqualSlices(u8, want_b, try gemvOutBytes(act));
}

const DownLaneArgs = struct { s: mlx.mlx_stream, g: mlx.mlx_array, u: mlx.mlx_array, v: [10]mlx.mlx_array, up_scale: mlx.mlx_array, inter: c_int, slots: c_int };

/// Arm 0 is the staged middle and cooperative down, 2 the lane middle and down, 3 the lane middle and one-row down.
fn downLaneArm(a: DownLaneArgs, arm: usize) !mlx.mlx_array {
    const mid = if (arm >= 2) try kernels.downLanePrepare(a.s, a.g, a.u, a.v[4], a.up_scale, a.v[5], a.v[7], a.inter, a.slots, 10) else try kernels.midSwigluPrepWithLimit(a.s, a.g, a.u, a.v[4], a.up_scale, a.v[5], a.v[7], a.inter, a.slots, 10);
    defer _ = mlx.mlx_array_free(mid);
    return if (arm >= 2) try kernels.downLaneCoopWith(a.s, mid, a.v[2], a.v[7], arm == 3) else try kernels.indexedGemvCoopF16(a.s, mid, a.v[2], a.v[7]);
}

// The rates and widths of the lane half4 pair test.
test "exl3 GLM down lane and one-row kernels keep the staged chain's bytes" {
    try mlx.requireGpu();
    kernels.setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer kernels.setDecodeParams(.mul1);
    for ([_]u32{ 32, 42, 64 }) |n| try downLaneCase(256, 128, 3, n);
    for ([_]u32{ 36, 42, 112, 128 }) |n| try downLaneCase(256, 128, 1, n);
    for ([_]usize{ 1, 16 }) |rows| try downLaneCase(4096, 2048, rows, 36);
}

test "exl3 clamped decode adds the shared expert in the finish reduce to the byte" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer kernels.setDecodeParams(.mul1);
    const dec = exl3.Decode{ .codebook = .mcg, .window = .w14 };
    kernels.setDecodeParams(dec);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var f = try kernels.moeFixture(arena.allocator(), .{
        .hidden = 4096,
        .inter = 2048,
        .e = 8,
        .rows = 1,
        .topk = 8,
        .rate = .{ .n = 36 },
        .dec = dec,
        .seed = 622,
        .banks = .{ 0.125, 0.25, 0.125, 0.25 },
        .x_scale = 8,
    });
    defer f.deinit();
    const a = f.arrays;
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, a[8], .bfloat16, s));
    // A shared row of the same scale as the routed one, so neither addend vanishes in the rounding.
    var shared = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(shared);
    try mlx.check(mlx.mlx_multiply(&shared, x, x, s));
    const plain_start = kernels.fused_dispatches;
    const routed = try kernels.moeSwigluClampedWithShared(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], 8, 10, .bfloat16, null);
    defer _ = mlx.mlx_array_free(routed);
    const plain = kernels.fused_dispatches - plain_start;
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_add(&want, routed, shared, s));
    const before = kernels.fused_dispatches;
    const got = try kernels.moeSwigluClampedWithShared(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], 8, 10, .bfloat16, shared);
    defer _ = mlx.mlx_array_free(got);
    // The routed chain's own dispatches, whichever arm earlier state selects: the shared add rides the last.
    try std.testing.expectEqual(before + plain, kernels.fused_dispatches);
    var want32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want32);
    var got32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got32);
    try mlx.check(mlx.mlx_astype(&want32, want, .float32, s));
    try mlx.check(mlx.mlx_astype(&got32, got, .float32, s));
    try std.testing.expectEqualSlices(u8, try gemvOutBytes(want32), try gemvOutBytes(got32));
}

fn oneRowChain(s: mlx.mlx_stream, f: *const kernels.MoeFixture, x: mlx.mlx_array, limit: c_int, off: bool) !mlx.mlx_array {
    kernels.one_row_coop_off = off;
    const a = f.arrays;
    const y = try kernels.moeSwigluClampedWithShared(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], 8, limit, .bfloat16, null);
    defer _ = mlx.mlx_array_free(y);
    var y32 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y32);
    try mlx.check(mlx.mlx_astype(&y32, y, .float32, s));
    try mlx.check(mlx.mlx_array_eval(y32));
    return y32;
}

fn f32Bytes(a: mlx.mlx_array) ![]const u8 {
    return std.mem.sliceAsBytes((mlx.mlx_array_data_float32(a) orelse return error.F32Unreadable)[0..mlx.mlx_array_size(a)]);
}

test "exl3 STQ shared expert at DeepSeek's shape: a one-row chain gives row 0 of a wider chain the same bytes" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer kernels.setDecodeParams(.mul1);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    kernels.setDecodeParams(dec);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var f = try kernels.moeFixture(arena.allocator(), .{ .hidden = 5120, .inter = 2304, .e = 1, .rows = 6, .topk = 1, .rate = .{ .n = 64 }, .dec = dec, .seed = 5120, .banks = .{ 0.01, 1, 0.01, 1 }, .x_scale = 4 });
    defer f.deinit();
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, f.arrays[8], .bfloat16, s));
    const a = f.arrays;
    var one: ?mlx.mlx_array = null;
    defer if (one) |o| {
        _ = mlx.mlx_array_free(o);
    };
    for ([_]c_int{ 1, 2, 3, 6 }) |rows| {
        var part = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(part);
        try mlx.check(mlx.mlx_slice(&part, x, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ rows, 5120 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var slots = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slots);
        try mlx.check(mlx.mlx_slice(&slots, a[7], &[_]c_int{0}, 1, &[_]c_int{rows}, 1, &[_]c_int{1}, 1, s));
        var scores = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores);
        try mlx.check(mlx.mlx_slice(&scores, a[9], &[_]c_int{0}, 1, &[_]c_int{rows}, 1, &[_]c_int{1}, 1, s));
        const before = kernels.one_row_coop_dispatches;
        const y = try kernels.moeSwigluClampedWithShared(s, part, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], slots, scores, 1, 10, .bfloat16, null);
        defer _ = mlx.mlx_array_free(y);
        var y32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y32);
        try mlx.check(mlx.mlx_astype(&y32, y, .float32, s));
        try mlx.check(mlx.mlx_array_eval(y32));
        try std.testing.expectEqual(before + @as(usize, if (rows == 1) 2 else 0), kernels.one_row_coop_dispatches);
        if (rows == 1) {
            one = y32;
            y32 = mlx.mlx_array_new();
            continue;
        }
        try std.testing.expectEqualSlices(u8, (try f32Bytes(one.?))[0 .. 5120 * 4], (try f32Bytes(y32))[0 .. 5120 * 4]);
    }
}

test "exl3 GLM one-row decode chain equals the lane chain to the byte and engages on one row only" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer kernels.setDecodeParams(.mul1);
    defer kernels.one_row_coop_off = false;
    const dec = exl3.Decode{ .codebook = .mcg, .window = .w14 };
    kernels.setDecodeParams(dec);
    for ([_]u32{36}) |n| {
        for ([_]usize{ 1, 2 }) |rows| {
            var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer arena.deinit();
            var f = try kernels.moeFixture(arena.allocator(), .{ .hidden = 4096, .inter = 2048, .e = 8, .rows = rows, .topk = 8, .rate = .{ .n = n }, .dec = dec, .seed = 5100 + n, .banks = .{ 0.9, 0.9, 0.9, 0.9 }, .x_scale = 8 });
            defer f.deinit();
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, f.arrays[8], .bfloat16, s));
            const lane = try oneRowChain(s, &f, x, 10, true);
            defer _ = mlx.mlx_array_free(lane);
            const before = kernels.one_row_coop_dispatches;
            const one = try oneRowChain(s, &f, x, 10, false);
            defer _ = mlx.mlx_array_free(one);
            // Gate/up and down: two dispatches on one row, none on two.
            try std.testing.expectEqual(before + @as(usize, if (rows == 1) 2 else 0), kernels.one_row_coop_dispatches);
            try std.testing.expectEqualSlices(u8, try f32Bytes(lane), try f32Bytes(one));
            if (rows == 1) {
                // The clamp is live at these magnitudes, so the chain's bytes cover it.
                const open = try oneRowChain(s, &f, x, 100, false);
                defer _ = mlx.mlx_array_free(open);
                try std.testing.expect(!std.mem.eql(u8, try f32Bytes(open), try f32Bytes(one)));
            }
        }
    }
}

test "exl3 multi-row token_pair_prepare and mid_swiglu match single-row references across tail counts and sentinel transitions" {
    try mlx.requireGpu();
    const t = std.testing;
    const alloc = t.allocator;
    const ms = mlx.gpuStream();
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    var prng = std.Random.DefaultPrng.init(0x3a00_cafe);
    const rnd = prng.random();
    const experts: usize = 12;
    const dim: c_int = 384; // odd multiple of 128
    const topk: c_int = 4;

    // Single-row reference kernels compiled directly from TOKEN_PAIR_PREPARE_SOURCE and MID_SOURCE (MLX stream only).
    var ref_prep_s: ?mlx.mlx_fast_metal_kernel = null;
    var ref_prep_u: ?mlx.mlx_fast_metal_kernel = null;
    var ref_mid: ?mlx.mlx_fast_metal_kernel = null;
    const ins_p = [_][*:0]const u8{ "x", "suhg", "suhu", "slots", "order" };
    const outs_p = [_][*:0]const u8{ "yg", "yu" };
    const k_ref_ps = try kernels.getNamedKernel(&ref_prep_s, "test_ref_token_pair_prepare_1row", &ins_p, &outs_p, src_f16.TOKEN_PAIR_PREPARE_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(k_ref_ps);
    const k_ref_pu = try kernels.getNamedKernel(&ref_prep_u, "test_ref_token_pair_unsorted_1row", ins_p[0..4], &outs_p, src_f16.metalReplaceFound(src_f16.TOKEN_PAIR_PREPARE_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;"), "");
    defer _ = mlx.mlx_fast_metal_kernel_free(k_ref_pu);
    const ins_m = [_][*:0]const u8{ "ig", "iu", "svhg", "svhu", "suhd", "slots" };
    const outs_m = [_][*:0]const u8{"yd"};
    const k_ref_m = try kernels.getNamedKernel(&ref_mid, "test_ref_mid_swiglu_1row", &ins_m, &outs_m, src_f16.MID_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(k_ref_m);

    const suhg_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
    defer alloc.free(suhg_h);
    const suhu_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
    defer alloc.free(suhu_h);
    const svhg_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
    defer alloc.free(svhg_h);
    const svhu_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
    defer alloc.free(svhu_h);
    const suhd_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
    defer alloc.free(suhd_h);
    for ([_][]u16{ suhg_h, suhu_h, svhg_h, svhu_h, suhd_h }) |buf| {
        for (buf) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 1.5);
    }

    const suhg_m = try host_side.made(mlx.mlx_array_new_data(suhg_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
    defer _ = mlx.mlx_array_free(suhg_m);
    const suhu_m = try host_side.made(mlx.mlx_array_new_data(suhu_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
    defer _ = mlx.mlx_array_free(suhu_m);
    const svhg_m = try host_side.made(mlx.mlx_array_new_data(svhg_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
    defer _ = mlx.mlx_array_free(svhg_m);
    const svhu_m = try host_side.made(mlx.mlx_array_new_data(svhu_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
    defer _ = mlx.mlx_array_free(svhu_m);
    const suhd_m = try host_side.made(mlx.mlx_array_new_data(suhd_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
    defer _ = mlx.mlx_array_free(suhd_m);

    // Crafted pattern where within each SG (stride 4) slots hit: sentinel-at-0, valid->sentinel->same-valid,
    // valid->sentinel->different-valid, and back-to-back runs.
    const pattern = [_]u32{ 0xffffffff, 3, 5, 12, 3, 0xffffffff, 5, 2, 12, 3, 0xffffffff, 2, 3, 7, 9, 2, 7, 7, 9, 0xffffffff, 7, 1, 0, 11 };

    for ([_]usize{ 1, 31, 32, 33, 63, 65 }) |nslots| {
        const rows: usize = (nslots + @as(usize, @intCast(topk)) - 1) / @as(usize, @intCast(topk));
        const slots_h = try alloc.alloc(u32, nslots);
        defer alloc.free(slots_h);
        const order_h = try alloc.alloc(i32, nslots);
        defer alloc.free(order_h);
        for (0..nslots) |i| {
            slots_h[i] = if (nslots == 1) 4 else pattern[i % pattern.len];
            order_h[i] = @intCast((i * 7 + 3) % nslots);
        }

        const xf_h = try alloc.alloc(f32, rows * @as(usize, @intCast(dim)));
        defer alloc.free(xf_h);
        for (xf_h) |*v| v.* = (rnd.float(f32) * 2 - 1) * 3.0;
        const ig_h = try alloc.alloc(u16, nslots * @as(usize, @intCast(dim)));
        defer alloc.free(ig_h);
        const iu_h = try alloc.alloc(u16, nslots * @as(usize, @intCast(dim)));
        defer alloc.free(iu_h);
        for (ig_h, iu_h) |*g, *u| {
            g.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 20.0);
            u.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 20.0);
        }

        const xf_m = try host_side.made(mlx.mlx_array_new_data(xf_h.ptr, &.{ @intCast(rows), dim }, 2, .float32));
        defer _ = mlx.mlx_array_free(xf_m);
        const slots_m = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(slots_m);
        const order_m = try host_side.made(mlx.mlx_array_new_data(order_h.ptr, &.{@intCast(nslots)}, 1, .int32));
        defer _ = mlx.mlx_array_free(order_m);
        const ig_m = try host_side.made(mlx.mlx_array_new_data(ig_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(ig_m);
        const iu_m = try host_side.made(mlx.mlx_array_new_data(iu_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(iu_m);

        const d_us: usize = @intCast(dim);
        const total_elems = nslots * d_us;
        const dtypes = [_]mlx.mlx_dtype{ .float16, .bfloat16, .float32 };
        const limits = [_]c_int{ 0, 10 };
        var ref_g_bufs: [3][2]?[]u16 = @splat(@splat(null));
        var ref_u_bufs: [3][2]?[]u16 = @splat(@splat(null));
        var ref_m_bufs: [2]?[]u16 = @splat(null);
        defer for (ref_g_bufs) |row_b| for (row_b) |b| if (b) |s| alloc.free(s);
        defer for (ref_u_bufs) |row_b| for (row_b) |b| if (b) |s| alloc.free(s);
        defer for (ref_m_bufs) |b| if (b) |s| alloc.free(s);

        // 1. Batched MLX pass: all 1-row refs + MLX multi-row outputs evaluated in ONE sync.
        {
            mlx.engine.enabled = false;
            var rg_arrs: [3][2]mlx.mlx_array = @splat(@splat(.{}));
            var ru_arrs: [3][2]mlx.mlx_array = @splat(@splat(.{}));
            var gg_arrs: [3][2]mlx.mlx_array = @splat(@splat(.{}));
            var gu_arrs: [3][2]mlx.mlx_array = @splat(@splat(.{}));
            var rm_arrs: [2]mlx.mlx_array = @splat(.{});
            var gm_arrs: [2]mlx.mlx_array = @splat(.{});
            defer for (0..3) |di| for (0..2) |si| {
                if (rg_arrs[di][si].ctx != null) _ = mlx.mlx_array_free(rg_arrs[di][si]);
                if (ru_arrs[di][si].ctx != null) _ = mlx.mlx_array_free(ru_arrs[di][si]);
                if (gg_arrs[di][si].ctx != null) _ = mlx.mlx_array_free(gg_arrs[di][si]);
                if (gu_arrs[di][si].ctx != null) _ = mlx.mlx_array_free(gu_arrs[di][si]);
            };
            defer for (0..2) |li| {
                if (rm_arrs[li].ctx != null) _ = mlx.mlx_array_free(rm_arrs[li]);
                if (gm_arrs[li].ctx != null) _ = mlx.mlx_array_free(gm_arrs[li]);
            };
            const m_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(m_vec);

            for (dtypes, 0..) |xdt, di| {
                if (xdt != .bfloat16 and nslots != 33) continue;
                var x_m = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x_m);
                try mlx.check(mlx.mlx_astype(&x_m, xf_m, xdt, ms));
                for ([_]bool{ true, false }, 0..) |is_sorted, si| {
                    const rc = mlx.mlx_fast_metal_kernel_config_new();
                    defer _ = mlx.mlx_fast_metal_kernel_config_free(rc);
                    const sh = [_]c_int{ @intCast(nslots), dim };
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(rc, &sh, 2, .float16));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(rc, &sh, 2, .float16));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(rc, 32 * @divExact(dim, 128), @intCast(nslots), 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(rc, 32, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(rc, "IDIM", dim));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(rc, "TOPK", topk));
                    const rov = if (is_sorted)
                        try kernels.applyOuts(ms, k_ref_ps, &.{ x_m, suhg_m, suhu_m, slots_m, order_m }, rc, 2)
                    else
                        try kernels.applyOuts(ms, k_ref_pu, &.{ x_m, suhg_m, suhu_m, slots_m }, rc, 2);
                    defer _ = mlx.mlx_vector_array_free(rov);
                    rg_arrs[di][si] = mlx.mlx_array_new();
                    ru_arrs[di][si] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_vector_array_get(&rg_arrs[di][si], rov, 0));
                    try mlx.check(mlx.mlx_vector_array_get(&ru_arrs[di][si], rov, 1));
                    const got = try kernels.pairPrepareFromTokens(ms, x_m, suhg_m, suhu_m, slots_m, if (is_sorted) order_m else null, dim, @intCast(nslots), topk);
                    gg_arrs[di][si] = got[0];
                    gu_arrs[di][si] = got[1];
                    try mlx.check(mlx.mlx_vector_array_append_value(m_vec, rg_arrs[di][si]));
                    try mlx.check(mlx.mlx_vector_array_append_value(m_vec, ru_arrs[di][si]));
                    try mlx.check(mlx.mlx_vector_array_append_value(m_vec, gg_arrs[di][si]));
                    try mlx.check(mlx.mlx_vector_array_append_value(m_vec, gu_arrs[di][si]));
                }
            }
            for (limits, 0..) |limit, li| {
                const rc = mlx.mlx_fast_metal_kernel_config_new();
                defer _ = mlx.mlx_fast_metal_kernel_config_free(rc);
                const sh = [_]c_int{ @intCast(nslots), dim };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(rc, &sh, 2, .float16));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(rc, 32 * @divExact(dim, 128), @intCast(nslots), 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(rc, 32, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(rc, "ODIM", dim));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(rc, "CLAMP_LIMIT", limit));
                const rov = try kernels.applyOuts(ms, k_ref_m, &.{ ig_m, iu_m, svhg_m, svhu_m, suhd_m, slots_m }, rc, 1);
                defer _ = mlx.mlx_vector_array_free(rov);
                rm_arrs[li] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(&rm_arrs[li], rov, 0));
                gm_arrs[li] = try kernels.midSwigluPrepWithLimit(ms, ig_m, iu_m, svhg_m, svhu_m, suhd_m, slots_m, dim, @intCast(nslots), limit);
                try mlx.check(mlx.mlx_vector_array_append_value(m_vec, rm_arrs[li]));
                try mlx.check(mlx.mlx_vector_array_append_value(m_vec, gm_arrs[li]));
            }
            try mlx.check(mlx.mlx_eval(m_vec));
            for (dtypes, 0..) |xdt, di| {
                if (xdt != .bfloat16 and nslots != 33) continue;
                for (0..2) |si| {
                    const rg_u16 = (mlx.mlx_array_data_uint16(rg_arrs[di][si]) orelse return error.Unreadable)[0..total_elems];
                    const ru_u16 = (mlx.mlx_array_data_uint16(ru_arrs[di][si]) orelse return error.Unreadable)[0..total_elems];
                    const gg_u16 = (mlx.mlx_array_data_uint16(gg_arrs[di][si]) orelse return error.Unreadable)[0..total_elems];
                    const gu_u16 = (mlx.mlx_array_data_uint16(gu_arrs[di][si]) orelse return error.Unreadable)[0..total_elems];
                    for (0..nslots) |slot| {
                        if (slots_h[slot] >= experts) continue;
                        try t.expectEqualSlices(u16, rg_u16[slot * d_us ..][0..d_us], gg_u16[slot * d_us ..][0..d_us]);
                        try t.expectEqualSlices(u16, ru_u16[slot * d_us ..][0..d_us], gu_u16[slot * d_us ..][0..d_us]);
                    }
                    ref_g_bufs[di][si] = try alloc.dupe(u16, rg_u16);
                    ref_u_bufs[di][si] = try alloc.dupe(u16, ru_u16);
                }
            }
            for (0..2) |li| {
                const rm_u16 = (mlx.mlx_array_data_uint16(rm_arrs[li]) orelse return error.Unreadable)[0..total_elems];
                const gm_u16 = (mlx.mlx_array_data_uint16(gm_arrs[li]) orelse return error.Unreadable)[0..total_elems];
                for (0..nslots) |slot| {
                    if (slots_h[slot] >= experts) continue;
                    try t.expectEqualSlices(u16, rm_u16[slot * d_us ..][0..d_us], gm_u16[slot * d_us ..][0..d_us]);
                }
                ref_m_bufs[li] = try alloc.dupe(u16, rm_u16);
            }
        }

        // 2. Batched Cooler pass: all multi-row outputs evaluated in ONE sync.
        {
            mlx.engine.enabled = true;
            const s = mlx.engine.stream();
            const scope = host_side.enter(s);
            defer scope.end();
            const xf_s = try host_side.made(mlx.mlx_array_new_data(xf_h.ptr, &.{ @intCast(rows), dim }, 2, .float32));
            defer _ = mlx.mlx_array_free(xf_s);
            const suhg_s = try host_side.made(mlx.mlx_array_new_data(suhg_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
            defer _ = mlx.mlx_array_free(suhg_s);
            const suhu_s = try host_side.made(mlx.mlx_array_new_data(suhu_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
            defer _ = mlx.mlx_array_free(suhu_s);
            const svhg_s = try host_side.made(mlx.mlx_array_new_data(svhg_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
            defer _ = mlx.mlx_array_free(svhg_s);
            const svhu_s = try host_side.made(mlx.mlx_array_new_data(svhu_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
            defer _ = mlx.mlx_array_free(svhu_s);
            const suhd_s = try host_side.made(mlx.mlx_array_new_data(suhd_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
            defer _ = mlx.mlx_array_free(suhd_s);
            const slots_s = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
            defer _ = mlx.mlx_array_free(slots_s);
            const order_s = try host_side.made(mlx.mlx_array_new_data(order_h.ptr, &.{@intCast(nslots)}, 1, .int32));
            defer _ = mlx.mlx_array_free(order_s);
            const ig_s = try host_side.made(mlx.mlx_array_new_data(ig_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
            defer _ = mlx.mlx_array_free(ig_s);
            const iu_s = try host_side.made(mlx.mlx_array_new_data(iu_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
            defer _ = mlx.mlx_array_free(iu_s);

            var gg_arrs: [3][2]mlx.mlx_array = @splat(@splat(.{}));
            var gu_arrs: [3][2]mlx.mlx_array = @splat(@splat(.{}));
            var gm_arrs: [2]mlx.mlx_array = @splat(.{});
            defer for (0..3) |di| for (0..2) |si| {
                if (gg_arrs[di][si].ctx != null) _ = mlx.mlx_array_free(gg_arrs[di][si]);
                if (gu_arrs[di][si].ctx != null) _ = mlx.mlx_array_free(gu_arrs[di][si]);
            };
            defer for (0..2) |li| {
                if (gm_arrs[li].ctx != null) _ = mlx.mlx_array_free(gm_arrs[li]);
            };
            const c_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(c_vec);

            for (dtypes, 0..) |xdt, di| {
                if (xdt != .bfloat16 and nslots != 33) continue;
                var x_s = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x_s);
                try mlx.check(mlx.mlx_astype(&x_s, xf_s, xdt, s));
                for ([_]bool{ true, false }, 0..) |is_sorted, si| {
                    const got = try kernels.pairPrepareFromTokens(s, x_s, suhg_s, suhu_s, slots_s, if (is_sorted) order_s else null, dim, @intCast(nslots), topk);
                    gg_arrs[di][si] = got[0];
                    gu_arrs[di][si] = got[1];
                    try mlx.check(mlx.mlx_vector_array_append_value(c_vec, gg_arrs[di][si]));
                    try mlx.check(mlx.mlx_vector_array_append_value(c_vec, gu_arrs[di][si]));
                }
            }
            for (limits, 0..) |limit, li| {
                gm_arrs[li] = try kernels.midSwigluPrepWithLimit(s, ig_s, iu_s, svhg_s, svhu_s, suhd_s, slots_s, dim, @intCast(nslots), limit);
                try mlx.check(mlx.mlx_vector_array_append_value(c_vec, gm_arrs[li]));
            }
            try mlx.check(mlx.mlx_eval(c_vec));
            for (dtypes, 0..) |xdt, di| {
                if (xdt != .bfloat16 and nslots != 33) continue;
                for (0..2) |si| {
                    const rg_u16 = ref_g_bufs[di][si].?;
                    const ru_u16 = ref_u_bufs[di][si].?;
                    const gg_u16 = (mlx.mlx_array_data_uint16(gg_arrs[di][si]) orelse return error.Unreadable)[0..total_elems];
                    const gu_u16 = (mlx.mlx_array_data_uint16(gu_arrs[di][si]) orelse return error.Unreadable)[0..total_elems];
                    for (0..nslots) |slot| {
                        if (slots_h[slot] >= experts) continue;
                        try t.expectEqualSlices(u16, rg_u16[slot * d_us ..][0..d_us], gg_u16[slot * d_us ..][0..d_us]);
                        try t.expectEqualSlices(u16, ru_u16[slot * d_us ..][0..d_us], gu_u16[slot * d_us ..][0..d_us]);
                    }
                }
            }
            for (0..2) |li| {
                const rm_u16 = ref_m_bufs[li].?;
                const gm_u16 = (mlx.mlx_array_data_uint16(gm_arrs[li]) orelse return error.Unreadable)[0..total_elems];
                for (0..nslots) |slot| {
                    if (slots_h[slot] >= experts) continue;
                    try t.expectEqualSlices(u16, rm_u16[slot * d_us ..][0..d_us], gm_u16[slot * d_us ..][0..d_us]);
                }
            }
        }
        mlx.engine.enabled = false;
    }
}

fn rawOutBytes(a: mlx.mlx_array) ![]const u8 {
    const p: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(a) orelse return error.Unreadable);
    return p[0 .. mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a)];
}

fn reduceOutBytes(a: mlx.mlx_array) ![]const u8 {
    try mlx.check(mlx.mlx_array_eval(a));
    return rawOutBytes(a);
}

test "exl3 4-SG reduce matches 1-SG reference across topk 1..10, odd dim, sentinels, and f16/bf16/f32 outputs" {
    try mlx.requireGpu();
    const t = std.testing;
    const alloc = t.allocator;
    const ms = mlx.gpuStream();
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    // Single runtime-TOPK/mode 1-SG Metal reference covering all 4 reduce variants in 3 JIT compiles (one per dtype)
    // instead of 4 x 7 x 3 = 84 template specializations, preserving exact GPU FMA/exp/bf16/f16 rounding.
    const ref_all_src: [:0]const u8 =
        \\threadgroup float vals[10u * 128u];
        \\const uint topk_rt = meta[0];
        \\const uint mode = meta[1];
        \\uint block = uint(threadgroup_position_in_grid.x);
        \\uint row = uint(threadgroup_position_in_grid.y);
        \\uint sg = uint(simdgroup_index_in_threadgroup);
        \\ushort lane = thread_index_in_simdgroup;
        \\const uint base = block * 128u;
        \\const uint slot = row * topk_rt + sg;
        \\const uint eid = uint(slots[slot]);
        \\const size_t xb = (size_t)(mode == 3u ? inverse[slot] : slot) * (size_t)(ODIM) + base;
        \\if (mode != 3u || eid < uint(svh_shape[0])) {
        \\  const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
        \\  const float scv = 0.08838834764831845f;
        \\  float4 v = float4(float(inner[xb + lane]), float(inner[xb + lane + 32u]), float(inner[xb + lane + 64u]), float(inner[xb + lane + 96u]));
        \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\    const float p0 = simd_shuffle_xor(v.x, bit);
        \\    const float p1 = simd_shuffle_xor(v.y, bit);
        \\    const float p2 = simd_shuffle_xor(v.z, bit);
        \\    const float p3 = simd_shuffle_xor(v.w, bit);
        \\    const bool lower = (lane & bit) == 0u;
        \\    v.x = lower ? v.x + p0 : p0 - v.x;
        \\    v.y = lower ? v.y + p1 : p1 - v.y;
        \\    v.z = lower ? v.z + p2 : p2 - v.z;
        \\    v.w = lower ? v.w + p3 : p3 - v.w;
        \\  }
        \\  const float s0 = v.x + v.y;
        \\  const float s1 = v.x - v.y;
        \\  const float s2 = v.z + v.w;
        \\  const float s3 = v.z - v.w;
        \\  vals[sg * 128u + lane] = (s0 + s2) * scv * float(svh[sb + lane]);
        \\  vals[sg * 128u + lane + 32u] = (s1 + s3) * scv * float(svh[sb + lane + 32u]);
        \\  vals[sg * 128u + lane + 64u] = (s0 - s2) * scv * float(svh[sb + lane + 64u]);
        \\  vals[sg * 128u + lane + 96u] = (s1 - s3) * scv * float(svh[sb + lane + 96u]);
        \\} else {
        \\  vals[sg * 128u + lane] = 0.0f;
        \\  vals[sg * 128u + lane + 32u] = 0.0f;
        \\  vals[sg * 128u + lane + 64u] = 0.0f;
        \\  vals[sg * 128u + lane + 96u] = 0.0f;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (sg == 0u) {
        \\  float a0 = 0.0f;
        \\  float a1 = 0.0f;
        \\  float a2 = 0.0f;
        \\  float a3 = 0.0f;
        \\  for (uint k = 0u; k < topk_rt; k++) {
        \\    const float w = float(sc[row * topk_rt + k]);
        \\    if (w != 0.0f) {
        \\      a0 += vals[k * 128u + lane] * w;
        \\      a1 += vals[k * 128u + lane + 32u] * w;
        \\      a2 += vals[k * 128u + lane + 64u] * w;
        \\      a3 += vals[k * 128u + lane + 96u] * w;
        \\    }
        \\  }
        \\  const size_t yb = (size_t)row * (size_t)(ODIM) + base;
        \\  if (mode == 1u) {
        \\    y[yb + lane] = T(float(T(a0)) + float(shared[yb + lane]));
        \\    y[yb + lane + 32u] = T(float(T(a1)) + float(shared[yb + lane + 32u]));
        \\    y[yb + lane + 64u] = T(float(T(a2)) + float(shared[yb + lane + 64u]));
        \\    y[yb + lane + 96u] = T(float(T(a3)) + float(shared[yb + lane + 96u]));
        \\  } else if (mode == 2u) {
        \\    const T lg = gate[row];
        \\    const T ex = T(metal::precise::exp(float(metal::abs(lg))));
        \\    const T rc = T(1.0f / float(T(1.0f + float(ex))));
        \\    const float sig = float(lg < T(0.0f) ? rc : T(1.0f - float(rc)));
        \\    y[yb + lane] = T(float(T(a0)) + float(T(sig * float(shared[yb + lane]))));
        \\    y[yb + lane + 32u] = T(float(T(a1)) + float(T(sig * float(shared[yb + lane + 32u]))));
        \\    y[yb + lane + 64u] = T(float(T(a2)) + float(T(sig * float(shared[yb + lane + 64u]))));
        \\    y[yb + lane + 96u] = T(float(T(a3)) + float(T(sig * float(shared[yb + lane + 96u]))));
        \\  } else {
        \\    y[yb + lane] = T(a0);
        \\    y[yb + lane + 32u] = T(a1);
        \\    y[yb + lane + 64u] = T(a2);
        \\    y[yb + lane + 96u] = T(a3);
        \\  }
        \\}
    ;
    var k_ref_s: ?mlx.mlx_fast_metal_kernel = null;
    const k_ref = try kernels.getNamedKernel(&k_ref_s, "test_ref_reduce_1sg_all", &.{ "inner", "inverse", "svh", "slots", "sc", "shared", "gate", "meta" }, &.{"y"}, ref_all_src, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(k_ref);

    var prng = std.Random.DefaultPrng.init(0x4560_beef);
    const rnd = prng.random();
    const experts: usize = 16;
    const dim: c_int = 384; // odd multiple of 128

    const svh_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
    defer alloc.free(svh_h);
    for (svh_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 0.75);

    mlx.engine.enabled = false;
    const svh_m = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
    defer _ = mlx.mlx_array_free(svh_m);

    for ([_]c_int{ 1, 2, 3, 4, 6, 8, 10 }) |topk| {
        const tk_u: u32 = @intCast(topk);
        mlx.engine.enabled = false;
        const meta_p_arr = try host_side.made(mlx.mlx_array_new_data(&[_]u32{ tk_u, 0 }, &.{2}, 1, .uint32));
        defer _ = mlx.mlx_array_free(meta_p_arr);
        const meta_s_arr = try host_side.made(mlx.mlx_array_new_data(&[_]u32{ tk_u, 1 }, &.{2}, 1, .uint32));
        defer _ = mlx.mlx_array_free(meta_s_arr);
        const meta_g_arr = try host_side.made(mlx.mlx_array_new_data(&[_]u32{ tk_u, 2 }, &.{2}, 1, .uint32));
        defer _ = mlx.mlx_array_free(meta_g_arr);
        const meta_i_arr = try host_side.made(mlx.mlx_array_new_data(&[_]u32{ tk_u, 3 }, &.{2}, 1, .uint32));
        defer _ = mlx.mlx_array_free(meta_i_arr);

        for ([_]c_int{ 1, 3 }) |rows| {
            const nslots: usize = @intCast(rows * topk);
            const inner_h = try alloc.alloc(u16, nslots * @as(usize, @intCast(dim)));
            defer alloc.free(inner_h);
            for (inner_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 2.0);
            const slots_h = try alloc.alloc(u32, nslots);
            defer alloc.free(slots_h);
            const inv_slots_h = try alloc.alloc(u32, nslots);
            defer alloc.free(inv_slots_h);
            const inv_h = try alloc.alloc(u32, nslots);
            defer alloc.free(inv_h);
            for (0..nslots) |i| {
                slots_h[i] = rnd.intRangeLessThan(u32, 0, experts);
                inv_slots_h[i] = if (i % 5 == 0) 0xffffffff else slots_h[i];
                inv_h[i] = @intCast((nslots - 1) - i);
            }
            const sc_h = try alloc.alloc(f32, nslots);
            defer alloc.free(sc_h);
            for (sc_h) |*v| v.* = 0.05 + rnd.float(f32) * 0.5;
            const sh_h = try alloc.alloc(f32, @intCast(rows * dim));
            defer alloc.free(sh_h);
            for (sh_h) |*v| v.* = (rnd.float(f32) * 2 - 1) * 1.5;
            const gate_h = try alloc.alloc(f32, @intCast(rows));
            defer alloc.free(gate_h);
            for (gate_h, 0..) |*v, i| v.* = if ((i & 1) == 0) -0.8 else 0.9;

            // 1. Run 1-SG reference + MLX JIT (when selected) across all 3 dtypes in ONE MLX eval.
            const dtypes = [_]mlx.mlx_dtype{ .float16, .bfloat16, .float32 };
            var ref_bytes: [3][4][]u8 = undefined;
            var n_ref_bytes: usize = 0;
            defer for (0..n_ref_bytes) |k| alloc.free(ref_bytes[k / 4][k % 4]);
            {
                mlx.engine.enabled = false;
                const inner_m = try host_side.made(mlx.mlx_array_new_data(inner_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
                defer _ = mlx.mlx_array_free(inner_m);
                const slots_m = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                defer _ = mlx.mlx_array_free(slots_m);
                const islots_m = try host_side.made(mlx.mlx_array_new_data(inv_slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                defer _ = mlx.mlx_array_free(islots_m);
                const inv_m = try host_side.made(mlx.mlx_array_new_data(inv_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                defer _ = mlx.mlx_array_free(inv_m);
                const sc_m = try host_side.made(mlx.mlx_array_new_data(sc_h.ptr, &.{@intCast(nslots)}, 1, .float32));
                defer _ = mlx.mlx_array_free(sc_m);
                const shf_m = try host_side.made(mlx.mlx_array_new_data(sh_h.ptr, &.{ rows, dim }, 2, .float32));
                defer _ = mlx.mlx_array_free(shf_m);
                const gf_m = try host_side.made(mlx.mlx_array_new_data(gate_h.ptr, &.{rows}, 1, .float32));
                defer _ = mlx.mlx_array_free(gf_m);

                var refs: [3][4]mlx.mlx_array = @splat(@splat(.{}));
                defer for (refs) |row_r| for (row_r) |a| {
                    if (a.ctx != null) _ = mlx.mlx_array_free(a);
                };
                var m_gots: [3][4]mlx.mlx_array = @splat(@splat(.{}));
                defer for (m_gots) |row_g| for (row_g) |a| {
                    if (a.ctx != null) _ = mlx.mlx_array_free(a);
                };
                const m_vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(m_vec);

                for (dtypes, 0..) |dt, di| {
                    var sh_m = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sh_m);
                    try mlx.check(mlx.mlx_astype(&sh_m, shf_m, dt, ms));
                    var g_m = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(g_m);
                    try mlx.check(mlx.mlx_astype(&g_m, gf_m, dt, ms));

                    const cfg = mlx.mlx_fast_metal_kernel_config_new();
                    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                    const out_sh = if (rows == 1) [_]c_int{ dim, 0 } else [_]c_int{ rows, dim };
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_sh, if (rows == 1) 1 else 2, dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * topk * @divExact(dim, 128), rows, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * topk, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ODIM", dim));

                    const metas = [_]mlx.mlx_array{ meta_p_arr, meta_s_arr, meta_g_arr, meta_i_arr };
                    const sl_for = [_]mlx.mlx_array{ slots_m, slots_m, slots_m, islots_m };
                    for (0..4) |mi| {
                        const ov = try kernels.applyOuts(ms, k_ref, &.{ inner_m, inv_m, svh_m, sl_for[mi], sc_m, sh_m, g_m, metas[mi] }, cfg, 1);
                        defer _ = mlx.mlx_vector_array_free(ov);
                        refs[di][mi] = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_vector_array_get(&refs[di][mi], ov, 0));
                        try mlx.check(mlx.mlx_vector_array_append_value(m_vec, refs[di][mi]));
                    }

                    // Cooler (sushi.metallib) runs the full 7 topk x 2 rows x 3 dtype x 4 kernel grid.
                    // MLX JIT cross-checks both 1-SG (topk=2) and 4-SG (topk=4) across all 3 dtypes, both row counts,
                    // max topk=10 (bf16), odd dim, sentinels, and all 4 kernels.
                    const run_mlx = topk == 2 or topk == 4 or (topk == 10 and dt == .bfloat16);
                    if (run_mlx) {
                        m_gots[di][0] = try kernels.downFinishReduce(ms, inner_m, svh_m, slots_m, sc_m, dim, rows, topk, dt);
                        m_gots[di][1] = try kernels.downFinishReduceShared(ms, inner_m, svh_m, slots_m, sc_m, dim, rows, topk, dt, sh_m);
                        m_gots[di][2] = try kernels.downFinishReduceWithShared(ms, inner_m, svh_m, slots_m, sc_m, dim, rows, topk, dt, sh_m, g_m, false);
                        m_gots[di][3] = try sorted_windows.finishSortedInverse(ms, inner_m, inv_m, svh_m, islots_m, sc_m, dim, rows, topk, dt);
                        for (m_gots[di]) |a| try mlx.check(mlx.mlx_vector_array_append_value(m_vec, a));
                    }
                }
                try mlx.check(mlx.mlx_eval(m_vec));
                for (0..3) |di| {
                    for (0..4) |mi| {
                        const rb = try rawOutBytes(refs[di][mi]);
                        if (m_gots[di][mi].ctx != null) {
                            try t.expectEqualSlices(u8, rb, try rawOutBytes(m_gots[di][mi]));
                        }
                        ref_bytes[di][mi] = try alloc.dupe(u8, rb);
                        n_ref_bytes += 1;
                    }
                }
            }

            // 2. Upload Cooler inputs ONCE per (topk, rows) and evaluate all 3 dtypes x 4 kernels in ONE Cooler eval.
            {
                mlx.engine.enabled = true;
                const es = mlx.engine.stream();
                const eng_scope = host_side.enter(es);
                defer eng_scope.end();
                defer side_cache.dropAll(1);

                const inner_s = try host_side.made(mlx.mlx_array_new_data(inner_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
                defer _ = mlx.mlx_array_free(inner_s);
                const svh_s = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
                defer _ = mlx.mlx_array_free(svh_s);
                const slots_s = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                defer _ = mlx.mlx_array_free(slots_s);
                const islots_s = try host_side.made(mlx.mlx_array_new_data(inv_slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                defer _ = mlx.mlx_array_free(islots_s);
                const inv_s = try host_side.made(mlx.mlx_array_new_data(inv_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                defer _ = mlx.mlx_array_free(inv_s);
                const sc_s = try host_side.made(mlx.mlx_array_new_data(sc_h.ptr, &.{@intCast(nslots)}, 1, .float32));
                defer _ = mlx.mlx_array_free(sc_s);
                const shf_s = try host_side.made(mlx.mlx_array_new_data(sh_h.ptr, &.{ rows, dim }, 2, .float32));
                defer _ = mlx.mlx_array_free(shf_s);
                const gf_s = try host_side.made(mlx.mlx_array_new_data(gate_h.ptr, &.{rows}, 1, .float32));
                defer _ = mlx.mlx_array_free(gf_s);

                var e_gots: [3][4]mlx.mlx_array = @splat(@splat(.{}));
                defer for (e_gots) |row_g| for (row_g) |a| {
                    if (a.ctx != null) _ = mlx.mlx_array_free(a);
                };
                const e_vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(e_vec);

                for (dtypes, 0..) |dt, di| {
                    var sh_s = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sh_s);
                    try mlx.check(mlx.mlx_astype(&sh_s, shf_s, dt, es));
                    var g_s = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(g_s);
                    try mlx.check(mlx.mlx_astype(&g_s, gf_s, dt, es));

                    e_gots[di][0] = try kernels.downFinishReduce(es, inner_s, svh_s, slots_s, sc_s, dim, rows, topk, dt);
                    e_gots[di][1] = try kernels.downFinishReduceShared(es, inner_s, svh_s, slots_s, sc_s, dim, rows, topk, dt, sh_s);
                    e_gots[di][2] = try kernels.downFinishReduceWithShared(es, inner_s, svh_s, slots_s, sc_s, dim, rows, topk, dt, sh_s, g_s, false);
                    e_gots[di][3] = try sorted_windows.finishSortedInverse(es, inner_s, inv_s, svh_s, islots_s, sc_s, dim, rows, topk, dt);
                    for (e_gots[di]) |a| try mlx.check(mlx.mlx_vector_array_append_value(e_vec, a));
                }
                try mlx.check(mlx.mlx_eval(e_vec));
                for (0..3) |di| {
                    for (0..4) |mi| try t.expectEqualSlices(u8, ref_bytes[di][mi], try rawOutBytes(e_gots[di][mi]));
                }
            }
        }
    }
}

test "exl3 pairSplitCountFor preserves shipped geometries and enforces pair_prepared cap divisibility" {
    const t = std.testing;
    defer kernels.setPairSplitsForTest(null);

    // Default (2 splits): all shipped geometries stay at 2, oversized dims bump to smallest valid divisor of in_dim/128.
    kernels.setPairSplitsForTest(null);
    try t.expectEqual(@as(u32, 2), kernels.pairSplitCountFor(2048));
    try t.expectEqual(@as(u32, 2), kernels.pairSplitCountFor(5120));
    try t.expectEqual(@as(u32, 2), kernels.pairSplitCountFor(7168));
    try t.expectEqual(@as(u32, 2), kernels.pairSplitCountFor(7680));
    try t.expectEqual(@as(u32, 4), kernels.pairSplitCountFor(8192));
    try t.expectEqual(@as(u32, 8), kernels.pairSplitCountFor(16384));
    try t.expectEqual(@as(u32, 31), kernels.pairSplitCountFor(3968)); // 3968/128 = 31 (prime > 30)
    try t.expectEqual(@as(u32, 1), kernels.pairSplitCountFor(0));
    try t.expectEqual(@as(u32, 1), kernels.pairSplitCountFor(-128));
    try t.expectEqual(@as(u32, 1), kernels.pairSplitCountFor(192));

    // Even when forced to 1 split, any in_dim > PAIR_PREPARED_CAP/2 must still bump to satisfy the SRAM cap.
    kernels.setPairSplitsForTest(1);
    try t.expectEqual(@as(u32, 1), kernels.pairSplitCountFor(3840));
    try t.expectEqual(@as(u32, 2), kernels.pairSplitCountFor(4096));
    try t.expectEqual(@as(u32, 4), kernels.pairSplitCountFor(8192));

    // Sweep invariant: every valid 128-multiple in_dim produces an exact 128-aligned split within PAIR_PREPARED_CAP.
    kernels.setPairSplitsForTest(null);
    var d: c_int = 128;
    while (d <= 20480) : (d += 128) {
        const s = kernels.pairSplitCountFor(d);
        try t.expect(s >= 1);
        const du: u32 = @intCast(d);
        try t.expectEqual(@as(u32, 0), du % (s * 128));
        try t.expect(2 * (du / s) <= kernels.PAIR_PREPARED_CAP);
    }
}

test "exl3 downFinishReduce guards zero-weight infinite slots against NaN poisoning" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    const dim: c_int = 256;
    const rows: c_int = 1;
    const topk: c_int = 2;
    const n_el: usize = @intCast(dim);

    var svh_h: [2 * n_el]u16 = @splat(exl3.f32ToF16Bits(1.0));
    var inner_fin: [2 * n_el]u16 = @splat(exl3.f32ToF16Bits(0.5));
    var inner_inf = inner_fin;
    // Slot 1 has +/-Inf while its routing score is exactly 0.0.
    for (0..n_el) |i| {
        inner_inf[n_el + i] = if ((i & 1) == 0) 0x7c00 else 0xfc00;
    }
    const slots_h = [_]u32{ 0, 1 };
    const sc_h = [_]f32{ 0.75, 0.0 };
    var sh_h: [n_el]f32 = @splat(0.25);

    for ([_]bool{ false, true }) |on_engine| {
        mlx.engine.enabled = on_engine;
        const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();
        const scope = host_side.enter(s);
        defer scope.end();

        const svh = try host_side.made(mlx.mlx_array_new_data(&svh_h, &.{ 2, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(svh);
        const ifin = try host_side.made(mlx.mlx_array_new_data(&inner_fin, &.{ 2, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(ifin);
        const iinf = try host_side.made(mlx.mlx_array_new_data(&inner_inf, &.{ 2, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(iinf);
        const slots = try host_side.made(mlx.mlx_array_new_data(&slots_h, &.{2}, 1, .uint32));
        defer _ = mlx.mlx_array_free(slots);
        const sc = try host_side.made(mlx.mlx_array_new_data(&sc_h, &.{2}, 1, .float32));
        defer _ = mlx.mlx_array_free(sc);
        const sh = try host_side.made(mlx.mlx_array_new_data(&sh_h, &.{ rows, dim }, 2, .float32));
        defer _ = mlx.mlx_array_free(sh);

        const want = try kernels.downFinishReduce(s, ifin, svh, slots, sc, dim, rows, topk, .float32);
        defer _ = mlx.mlx_array_free(want);
        const got = try kernels.downFinishReduce(s, iinf, svh, slots, sc, dim, rows, topk, .float32);
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(want));
        try mlx.check(mlx.mlx_array_eval(got));
        const wp = (mlx.mlx_array_data_float32(want) orelse return error.Unreadable)[0..n_el];
        const gp = (mlx.mlx_array_data_float32(got) orelse return error.Unreadable)[0..n_el];
        for (gp) |v| try t.expect(std.math.isFinite(v));
        try t.expectEqualSlices(f32, wp, gp);

        const want_s = try kernels.downFinishReduceShared(s, ifin, svh, slots, sc, dim, rows, topk, .float32, sh);
        defer _ = mlx.mlx_array_free(want_s);
        const got_s = try kernels.downFinishReduceShared(s, iinf, svh, slots, sc, dim, rows, topk, .float32, sh);
        defer _ = mlx.mlx_array_free(got_s);
        try mlx.check(mlx.mlx_array_eval(want_s));
        try mlx.check(mlx.mlx_array_eval(got_s));
        const wsp = (mlx.mlx_array_data_float32(want_s) orelse return error.Unreadable)[0..n_el];
        const gsp = (mlx.mlx_array_data_float32(got_s) orelse return error.Unreadable)[0..n_el];
        for (gsp) |v| try t.expect(std.math.isFinite(v));
        try t.expectEqualSlices(f32, wsp, gsp);
    }
}

test "exl3 int8 nax parity matches f16 nax across codebooks, rates, shapes, and tile orders" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const t = std.testing;
    const ms = mlx.gpuStream();
    const was_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = was_eng;
    const was_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(was_dec);
    const was_simdmat = kernels.gemm_simdmat_force;
    defer kernels.gemm_simdmat_force = was_simdmat;
    kernels.gemm_simdmat_force = false;

    const spec1_w15_idx: u8 = blk: {
        for (codebook_tables.tables, 0..) |tb, i| {
            if (std.mem.eql(u8, tb.name, "spec1-w15")) break :blk @intCast(i);
        }
        return error.SkipZigTest;
    };

    const Case = struct { dec: exl3.Decode, rates: []const u32 };
    const cases = [_]Case{
        .{ .dec = .{ .codebook = .pair1, .window = .w16 }, .rates = &.{ 24, 32, 40, 48, 56, 64 } },
        .{ .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1_w15_idx }, .rates = &.{ 24, 32, 40, 48, 64, 80, 96, 128 } },
        .{ .dec = exl3.Decode.tabled(.std1, .w16), .rates = &.{ 32, 64 } },
        .{ .dec = .{ .codebook = .alpha, .window = .w16 }, .rates = &.{32} },
        .{ .dec = .{ .codebook = .mcg, .window = .w16 }, .rates = &.{ 32, 48, 64 } },
        .{ .dec = .{ .codebook = .mul1, .window = .w16 }, .rates = &.{ 32, 48 } },
    };

    const checkParity = struct {
        fn run(wp: []const f32, gp: []const f32, cb: exl3.Codebook, n: u32, rows: usize, order: kernels.TileOrder) !void {
            var sum_sq_err: f64 = 0;
            var sum_sq_ref: f64 = 0;
            for (wp, gp) |wv, gv| {
                try t.expect(std.math.isFinite(gv));
                const d = @as(f64, gv) - @as(f64, wv);
                sum_sq_err += d * d;
                sum_sq_ref += @as(f64, wv) * @as(f64, wv);
            }
            const rel_rmse = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
            if (!(rel_rmse < 0.015)) {
                std.debug.print("FAIL cb={s} n={d} rows={d} order={s} rel_rmse={d:.6} ref0={d:.4} got0={d:.4}\n", .{ @tagName(cb), n, rows, @tagName(order), rel_rmse, wp[0], gp[0] });
            }
            try t.expect(rel_rmse < 0.015);
        }
    }.run;

    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x18a7_57a9);
    const rnd = prng.random();

    const experts: usize = 4;

    const RowInputs = struct { ids: []u32, xh: []u16, want: []f32 };

    // Pre-generate per-shape data ONCE (independent of codebook).
    const ShapeData = struct {
        shape: [2]usize,
        it: usize,
        ot: usize,
        pack: []u16,
        suh_h: []u16,
        row_inputs: []RowInputs,
    };
    const all_row_counts = [_]usize{ 1, 7, 16, 17, 25, 32, 45, 96 };
    const shapes = [_][2]usize{ .{ 256, 256 }, .{ 384, 512 } };
    var shape_data: [2]ShapeData = undefined;
    for (shapes, &shape_data) |shape, *sd| {
        const it = shape[0] / 16;
        const ot = shape[1] / 16;
        const per = it * ot * 128;
        const pack = try alloc.alloc(u16, experts * per);
        for (pack) |*v| v.* = @truncate(rnd.int(u32));
        const suh_h = try alloc.alloc(u16, experts * shape[0]);
        for (suh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
        const row_inputs = try alloc.alloc(RowInputs, all_row_counts.len);
        for (all_row_counts, row_inputs) |rows, *ri| {
            const ids = try alloc.alloc(u32, rows);
            for (ids) |*v| v.* = rnd.uintLessThan(u32, @intCast(experts));
            std.mem.sort(u32, ids, {}, std.sort.asc(u32));
            const xh = try alloc.alloc(u16, rows * shape[0]);
            for (xh) |*v| {
                const f = (rnd.float(f32) + rnd.float(f32) + rnd.float(f32) - 1.5) * 0.5;
                v.* = exl3.f32ToF16Bits(f);
            }
            ri.* = .{ .ids = ids, .xh = xh, .want = &.{} };
        }
        sd.* = .{ .shape = shape, .it = it, .ot = ot, .pack = pack, .suh_h = suh_h, .row_inputs = row_inputs };
    }

    for (cases) |c| {
        kernels.setDecodeParams(c.dec);
        for (c.rates) |n| {
            const shape = if (n == 48 or n == 96 or n == 128) [2]usize{ 384, 512 } else [2]usize{ 256, 256 };
            const sd = &shape_data[if (shape[0] == 384) 1 else 0];
            const it = sd.it;
            const ot = sd.ot;
            const per = it * ot * n;
            const pack = sd.pack[0 .. experts * per];
            const major = try alloc.alloc(u16, pack.len);
            for (0..experts) |e| @import("layout.zig").tileMajor(u16, major[e * per ..][0..per], pack[e * per ..][0..per], it, ot, n);

            const dims = [_]c_int{ @intCast(experts), @intCast(it), @intCast(ot), @intCast(n) };
            const suh_h = sd.suh_h;

            // Cooler (precompiled sushi.metallib) covers the full 6 codebooks x 22 rates x 2 tile orders x all row counts.
            // MLX JIT orthogonally covers all 3 decode header classes (pair1, tabled scalar spec1, algebraic scalar mcg),
            // both tile orders, both shapes (256x256 & 384x512), WIN=32/64, aligned & unaligned (rows=45), and all 8 rows.
            const mlx_order: ?kernels.TileOrder = switch (c.dec.codebook) {
                .pair1 => if (n == 40) .pack else null,
                .spec1 => if (n == 96) .tile_major else null,
                .mcg => if (n == 48) .pack else null,
                else => null,
            };

            // Cover single-row tail (<16), exact 16 boundary, >16 (multi-SG), and multi-window (>64).
            const row_counts: []const usize = if (n == 40 or n == 96) &.{ 1, 7, 16, 17, 25, 32, 45, 96 } else &.{ 16, 25 };

            // Reuse pre-generated per-row-count inputs so Cooler and MLX compare against identical activations/ids.
            const row_inputs = blk: {
                if (row_counts.len == all_row_counts.len) break :blk sd.row_inputs;
                var sel: [2]RowInputs = undefined;
                for (row_counts, &sel) |rows, *ri| {
                    var found: ?RowInputs = null;
                    for (all_row_counts, sd.row_inputs) |ar, ari| {
                        if (ar == rows) {
                            found = ari;
                            break;
                        }
                    }
                    ri.* = found orelse unreachable;
                }
                break :blk try alloc.dupe(RowInputs, &sel);
            };

            // 1. Cooler full matrix (non-nested scope): compute f16 NAX reference ONCE (tr_major is identical
            //    weights to tr_pack), then check both .pack and .tile_major INT8 NAX against it.
            {
                const prev_eng_rate = mlx.engine.enabled;
                defer mlx.engine.enabled = prev_eng_rate;
                mlx.engine.enabled = true;
                const es = mlx.engine.stream();
                const es_scope = mlx.engine.enter(es);
                defer es_scope.end();
                defer side_cache.dropAll(1);

                const tr_pack_e = try host_side.made(mlx.mlx_array_new_data(pack.ptr, &dims, 4, .uint16));
                defer _ = mlx.mlx_array_free(tr_pack_e);
                const tr_major_e = try host_side.made(mlx.mlx_array_new_data(major.ptr, &dims, 4, .uint16));
                defer _ = mlx.mlx_array_free(tr_major_e);
                const suh_e = try host_side.made(mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ @intCast(experts), @intCast(shape[0]) }, 2, .float16));
                defer _ = mlx.mlx_array_free(suh_e);

                for (row_counts, row_inputs) |rows, *ri| {
                    const i8_win: c_int = if (rows > 32) kernels.GEMM_I8_WINDOW_MAX_ROWS else 32;
                    const i8_aligned = (rows != 45);
                    const count = rows * shape[1];

                    const eids_e = try host_side.made(mlx.mlx_array_new_data(ri.ids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32));
                    defer _ = mlx.mlx_array_free(eids_e);
                    const x_raw_e = try host_side.made(mlx.mlx_array_new_data(ri.xh.ptr, &[_]c_int{ @intCast(rows), @intCast(shape[0]) }, 2, .float16));
                    defer _ = mlx.mlx_array_free(x_raw_e);

                    const prep_f16_e = try kernels.prepareIndexed(es, x_raw_e, suh_e, eids_e);
                    defer _ = mlx.mlx_array_free(prep_f16_e);
                    var prep_i8_e = try kernels.prepareIndexedI8(es, x_raw_e, suh_e, eids_e);
                    defer prep_i8_e.deinit();

                    const tab_f16_e = try kernels.gemmWindowTable(es, eids_e, @intCast(rows), 32, true);
                    defer _ = mlx.mlx_array_free(tab_f16_e.starts);
                    defer _ = mlx.mlx_array_free(tab_f16_e.nlives);
                    const tab_i8_e = try kernels.gemmWindowTable(es, eids_e, @intCast(rows), i8_win, i8_aligned);
                    defer _ = mlx.mlx_array_free(tab_i8_e.starts);
                    defer _ = mlx.mlx_array_free(tab_i8_e.nlives);

                    const want_e = try kernels.innerGemmSortedTableOrdered(es, prep_f16_e, tr_pack_e, eids_e, 32, true, tab_f16_e, .pack);
                    defer _ = mlx.mlx_array_free(want_e);
                    var wf_e = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(wf_e);
                    try mlx.check(mlx.mlx_astype(&wf_e, want_e, .float32, es));

                    var gfs_e: [2]mlx.mlx_array = @splat(.{});
                    defer for (gfs_e) |gf| {
                        if (gf.ctx != null) _ = mlx.mlx_array_free(gf);
                    };
                    const orders_e = [_]kernels.TileOrder{ .pack, .tile_major };
                    for (orders_e, 0..) |order, oi| {
                        const tr = if (order == .pack) tr_pack_e else tr_major_e;
                        const got = kernels.innerGemmSortedTableOrderedI8(es, prep_i8_e, tr, eids_e, i8_win, i8_aligned, tab_i8_e, order) catch |err| {
                            std.debug.print("ERR cooler cb={s} n={d} rows={d} order={s}: {s}\n", .{ @tagName(c.dec.codebook), n, rows, @tagName(order), @errorName(err) });
                            return err;
                        };
                        defer _ = mlx.mlx_array_free(got);
                        gfs_e[oi] = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_astype(&gfs_e[oi], got, .float32, es));
                    }
                    const e_vec = mlx.mlx_vector_array_new_data(&.{ wf_e, gfs_e[0], gfs_e[1] }, 3);
                    defer _ = mlx.mlx_vector_array_free(e_vec);
                    try mlx.check(mlx.mlx_eval(e_vec));
                    const wp = (mlx.mlx_array_data_float32(wf_e) orelse return error.Unreadable)[0..count];
                    if (mlx_order != null and (n == 40 or n == 96 or rows == 16)) {
                        ri.want = try alloc.dupe(f32, wp);
                    }
                    for (orders_e, 0..) |order, oi| {
                        const gp = (mlx.mlx_array_data_float32(gfs_e[oi]) orelse return error.Unreadable)[0..count];
                        try checkParity(wp, gp, c.dec.codebook, n, rows, order);
                    }
                }
            }

            // 2. MLX JIT check (strictly outside Cooler scope) on covering (codebook, rate, order) slice.
            if (mlx_order) |order| {
                const prev_eng_mlx = mlx.engine.enabled;
                defer mlx.engine.enabled = prev_eng_mlx;
                mlx.engine.enabled = false;

                const tr_ptr = if (order == .pack) pack.ptr else major.ptr;
                const tr_m = mlx.mlx_array_new_data(tr_ptr, &dims, 4, .uint16);
                defer _ = mlx.mlx_array_free(tr_m);
                const suh_m = mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ @intCast(experts), @intCast(shape[0]) }, 2, .float16);
                defer _ = mlx.mlx_array_free(suh_m);

                for (row_counts, row_inputs) |rows, ri| {
                    if (!(n == 40 or n == 96 or rows == 16)) continue;
                    const i8_win: c_int = if (rows > 32) kernels.GEMM_I8_WINDOW_MAX_ROWS else 32;
                    const i8_aligned = (rows != 45);
                    const count = rows * shape[1];

                    const eids_m = mlx.mlx_array_new_data(ri.ids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32);
                    defer _ = mlx.mlx_array_free(eids_m);
                    const x_raw_m = mlx.mlx_array_new_data(ri.xh.ptr, &[_]c_int{ @intCast(rows), @intCast(shape[0]) }, 2, .float16);
                    defer _ = mlx.mlx_array_free(x_raw_m);

                    var prep_i8_m = try kernels.prepareIndexedI8(ms, x_raw_m, suh_m, eids_m);
                    defer prep_i8_m.deinit();
                    const tab_i8_m = try kernels.gemmWindowTable(ms, eids_m, @intCast(rows), i8_win, i8_aligned);
                    defer _ = mlx.mlx_array_free(tab_i8_m.starts);
                    defer _ = mlx.mlx_array_free(tab_i8_m.nlives);

                    const got_m = kernels.innerGemmSortedTableOrderedI8(ms, prep_i8_m, tr_m, eids_m, i8_win, i8_aligned, tab_i8_m, order) catch |err| {
                        std.debug.print("ERR mlx cb={s} n={d} rows={d} order={s}: {s}\n", .{ @tagName(c.dec.codebook), n, rows, @tagName(order), @errorName(err) });
                        return err;
                    };
                    defer _ = mlx.mlx_array_free(got_m);
                    var gf_m = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(gf_m);
                    try mlx.check(mlx.mlx_astype(&gf_m, got_m, .float32, ms));
                    try mlx.check(mlx.mlx_array_eval(gf_m));
                    const gp_m = (mlx.mlx_array_data_float32(gf_m) orelse return error.Unreadable)[0..count];
                    try checkParity(ri.want, gp_m, c.dec.codebook, n, rows, order);

                    // Also cross-check MLX f16 NAX directly on spec1 n=96.
                    if (c.dec.codebook == .spec1 and n == 96 and rows == 16) {
                        const prep_f16_m = try kernels.prepareIndexed(ms, x_raw_m, suh_m, eids_m);
                        defer _ = mlx.mlx_array_free(prep_f16_m);
                        const tab_f16_m = try kernels.gemmWindowTable(ms, eids_m, @intCast(rows), 32, true);
                        defer _ = mlx.mlx_array_free(tab_f16_m.starts);
                        defer _ = mlx.mlx_array_free(tab_f16_m.nlives);
                        const want_m = try kernels.innerGemmSortedTableOrdered(ms, prep_f16_m, tr_m, eids_m, 32, true, tab_f16_m, order);
                        defer _ = mlx.mlx_array_free(want_m);
                        var wf_m = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(wf_m);
                        try mlx.check(mlx.mlx_astype(&wf_m, want_m, .float32, ms));
                        try mlx.check(mlx.mlx_array_eval(wf_m));
                        const wp_m = (mlx.mlx_array_data_float32(wf_m) orelse return error.Unreadable)[0..count];
                        try checkParity(wp_m, gp_m, c.dec.codebook, n, rows, order);
                    }
                }
            }
        }
    }
}

test "exl3 i8 quantize & nax: bf16 tiny normal, subnormal, huge finite, and NaN/Inf groups" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const s = mlx.gpuStream();
    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    kernels.setDecodeParams(kernels.SPEC1_W15);
    try kernels.SPEC1_W15.requireTable();
    if (!kernels.int8NaxServes(kernels.SPEC1_W15, .{ .n = 64 }, 128)) return error.SkipZigTest;

    // 5 test rows x 128 cols in bfloat16:
    // 0: tiny normal (0x0081 ~ 1.185e-38)
    // 1: subnormal (0x0001 ~ 9.18e-41)
    // 2: huge finite (0x7D00 ~ 1.38e37, stays finite in prepareIndexedI8)
    // 3: NaN (0x7FC0)
    // 4: +Inf (0x7F80)
    const rows: usize = 5;
    const in_dim: usize = 128;
    const out_dim: usize = 128;
    const x_bf = try alloc.alloc(u16, rows * in_dim);
    defer alloc.free(x_bf);
    @memset(x_bf, 0);
    const row_vals = [rows]u16{ 0x0081, 0x0001, 0x7D00, 0x7FC0, 0x7F80 };
    for (0..rows) |r| {
        x_bf[r * in_dim] = row_vals[r];
        x_bf[r * in_dim + 1] = row_vals[r];
    }
    const x_raw = mlx.mlx_array_new_data(x_bf.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x_raw);

    const suh_h = try alloc.alloc(u16, in_dim);
    defer alloc.free(suh_h);
    @memset(suh_h, exl3.f32ToF16Bits(1.0));
    const suh = mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);

    const slot_ids = try alloc.alloc(u32, rows);
    defer alloc.free(slot_ids);
    @memset(slot_ids, 0);
    const slots = mlx.mlx_array_new_data(slot_ids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);

    var prep = try kernels.prepareIndexedI8(s, x_raw, suh, slots);
    defer prep.deinit();
    try mlx.check(mlx.mlx_array_eval(prep.q));
    try mlx.check(mlx.mlx_array_eval(prep.scales));

    const q_raw: [*]const i8 = @ptrCast(mlx.mlx_array_data_uint8(prep.q) orelse return error.Unreadable);
    const q_host = q_raw[0 .. rows * in_dim];
    const s_host = (mlx.mlx_array_data_float32(prep.scales) orelse return error.Unreadable)[0..rows];
    // Tiny normal (0) and subnormal (1) must be rescued (negative scale flag, non-zero i8 codes, finite).
    for (0..2) |r| {
        try t.expect(std.math.isFinite(s_host[r]));
        try t.expect(s_host[r] < 0.0);
        var nz: usize = 0;
        for (q_host[r * in_dim .. (r + 1) * in_dim]) |qv| {
            try t.expect(qv >= -127 and qv <= 127);
            if (qv != 0) nz += 1;
        }
        try t.expect(nz > 0);
    }
    // Huge finite (2) must stay finite and clamped.
    try t.expect(std.math.isFinite(s_host[2]));
    try t.expect(s_host[2] > 0.0);
    for (q_host[2 * in_dim .. 3 * in_dim]) |qv| try t.expect(qv >= -127 and qv <= 127);
    // NaN (3) and +Inf (4) must yield non-finite scales and clamped zeros.
    for (3..5) |r| {
        try t.expect(!std.math.isFinite(s_host[r]));
        for (q_host[r * in_dim .. (r + 1) * in_dim]) |qv| try t.expectEqual(@as(i8, 0), qv);
    }

    // Run through innerDenseNaxI8 with non-zero weights: tiny/subnormal rows must stay finite; NaN/Inf rows must be NaN.
    var prng = std.Random.DefaultPrng.init(0x9191);
    const rnd = prng.random();
    const tr_h = try alloc.alloc(u16, (in_dim / 16) * (out_dim / 16) * 64);
    defer alloc.free(tr_h);
    for (tr_h) |*v| v.* = rnd.int(u16);
    const trellis = mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(trellis);

    // Replace huge row 2 with a FP16-representable finite value (0x4100 = 8.0) before running innerDenseNaxI8.
    x_bf[2 * in_dim] = 0x4100;
    x_bf[2 * in_dim + 1] = 0x4100;
    const x_nax = mlx.mlx_array_new_data(x_bf.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x_nax);
    var prep_nax = try kernels.prepareIndexedI8(s, x_nax, suh, slots);
    defer prep_nax.deinit();
    const inner = try kernels.innerDenseNaxI8(s, prep_nax, trellis);
    defer _ = mlx.mlx_array_free(inner);
    var inner_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inner_f);
    try mlx.check(mlx.mlx_astype(&inner_f, inner, .float32, s));
    try mlx.check(mlx.mlx_array_eval(inner_f));
    const y_host = (mlx.mlx_array_data_float32(inner_f) orelse return error.Unreadable)[0 .. rows * out_dim];
    for (0..3) |r| {
        for (y_host[r * out_dim .. (r + 1) * out_dim]) |yv| try t.expect(std.math.isFinite(yv));
    }
    for (3..5) |r| {
        for (y_host[r * out_dim .. (r + 1) * out_dim]) |yv| try t.expect(std.math.isNan(yv));
    }
}

test "exl3 dense i8 nax: batched groups > 1 matches fp16 sorted reference across tail and multi-tile rows" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const s = mlx.gpuStream();
    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    kernels.setDecodeParams(kernels.SPEC1_W15);
    try kernels.SPEC1_W15.requireTable();
    const groups: usize = 4;
    const in_dim: usize = 256;
    const out_dim: usize = 256;
    const rate_n: u32 = 64;
    if (!kernels.int8NaxServes(kernels.SPEC1_W15, .{ .n = rate_n }, @intCast(out_dim))) return error.SkipZigTest;

    var prng = std.Random.DefaultPrng.init(0x70a8_1234);
    const rnd = prng.random();
    const it = in_dim / 16;
    const ot = out_dim / 16;
    const tr_h = try alloc.alloc(u16, groups * it * ot * rate_n);
    defer alloc.free(tr_h);
    for (tr_h) |*v| v.* = rnd.int(u16);
    const trellis = mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ @intCast(groups), @intCast(it), @intCast(ot), @intCast(rate_n) }, 4, .uint16);
    defer _ = mlx.mlx_array_free(trellis);

    const suh_h = try alloc.alloc(u16, groups * in_dim);
    defer alloc.free(suh_h);
    for (suh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
    const suh = mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ @intCast(groups), @intCast(in_dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);

    for ([_]usize{ 17, 145 }) |rows_per_grp| {
        const total_rows = groups * rows_per_grp;
        const ids = try alloc.alloc(u32, total_rows);
        defer alloc.free(ids);
        for (0..groups) |g| @memset(ids[g * rows_per_grp .. (g + 1) * rows_per_grp], @intCast(g));
        const eids = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(total_rows)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(eids);

        const xh = try alloc.alloc(u16, total_rows * in_dim);
        defer alloc.free(xh);
        for (xh) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) + rnd.float(f32) - 1.0) * 0.5);
        const x_raw = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(total_rows), @intCast(in_dim) }, 2, .float16);
        defer _ = mlx.mlx_array_free(x_raw);

        const prep_f16 = try kernels.prepareIndexed(s, x_raw, suh, eids);
        defer _ = mlx.mlx_array_free(prep_f16);
        const tab = try kernels.gemmWindowTable(s, eids, @intCast(total_rows), 32, true);
        defer _ = mlx.mlx_array_free(tab.starts);
        defer _ = mlx.mlx_array_free(tab.nlives);
        const want = try kernels.innerGemmSortedTable(s, prep_f16, trellis, eids, 32, true, tab);
        defer _ = mlx.mlx_array_free(want);

        var prep_i8 = try kernels.prepareIndexedI8(s, x_raw, suh, eids);
        defer prep_i8.deinit();
        const got = try kernels.innerDenseNaxI8(s, prep_i8, trellis);
        defer _ = mlx.mlx_array_free(got);

        var wf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wf);
        var gf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gf);
        try mlx.check(mlx.mlx_astype(&wf, want, .float32, s));
        try mlx.check(mlx.mlx_astype(&gf, got, .float32, s));
        try mlx.check(mlx.mlx_array_eval(wf));
        try mlx.check(mlx.mlx_array_eval(gf));
        const count = total_rows * out_dim;
        const wp = (mlx.mlx_array_data_float32(wf) orelse return error.Unreadable)[0..count];
        const gp = (mlx.mlx_array_data_float32(gf) orelse return error.Unreadable)[0..count];
        var se: f64 = 0;
        var sr: f64 = 0;
        for (wp, gp) |wv, gv| {
            try t.expect(std.math.isFinite(gv));
            const d = @as(f64, gv) - @as(f64, wv);
            se += d * d;
            sr += @as(f64, wv) * @as(f64, wv);
        }
        try t.expect(@sqrt(se / @max(sr, 1e-12)) < 0.015);
    }
}

fn evalAsF32Slice(alloc: std.mem.Allocator, s: mlx.mlx_stream, arr: mlx.mlx_array) ![]f32 {
    _ = s;
    try mlx.check(mlx.mlx_array_eval(arr));
    const n = mlx.mlx_array_size(arr);
    const out = try alloc.alloc(f32, n);
    errdefer alloc.free(out);
    switch (mlx.mlx_array_dtype(arr)) {
        .float32 => {
            const p = mlx.mlx_array_data_float32(arr) orelse return error.Unreadable;
            @memcpy(out, p[0..n]);
        },
        .float16 => {
            const p = mlx.mlx_array_data_uint16(arr) orelse return error.Unreadable;
            for (out, p[0..n]) |*d, bits| d.* = exl3.f16BitsToF32(bits);
        },
        .bfloat16 => {
            const p = mlx.mlx_array_data_uint16(arr) orelse return error.Unreadable;
            for (out, p[0..n]) |*d, bits| d.* = @bitCast(@as(u32, bits) << 16);
        },
        else => return error.BadExl3Shape,
    }
    return out;
}

/// Exact reference via `projectRows` split into `<= ROWS_NAX_BF16_MAX` halves so any `rows <= 32` and `groups >= 1`
/// gets an independent production-kernel baseline.
fn projectRowsRef(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, groups: usize, rows: usize) !mlx.mlx_array {
    const mode: project_rows.Mode = .{ .exact = true };
    if (rows <= @as(usize, @intCast(project_rows.ROWS_NAX_BF16_MAX))) {
        return project_rows.projectRows(s, x, trellis, suh, svh, mode);
    }
    const in_dim = mlx.getShape(x)[1];
    const half: c_int = project_rows.ROWS_NAX_BF16_MAX;
    const rows_i: c_int = @intCast(rows);
    var per_grp = try std.heap.page_allocator.alloc(mlx.mlx_array, groups);
    defer std.heap.page_allocator.free(per_grp);
    var made_g: usize = 0;
    defer for (per_grp[0..made_g]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (0..groups) |g| {
        const g_i: c_int = @intCast(g);
        var tg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tg);
        const tsh = mlx.getShape(trellis);
        try mlx.check(mlx.mlx_slice(&tg, trellis, &[_]c_int{ g_i, 0, 0, 0 }, 4, &[_]c_int{ g_i + 1, tsh[1], tsh[2], tsh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        var sug = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sug);
        try mlx.check(mlx.mlx_slice(&sug, suh, &[_]c_int{ g_i, 0 }, 2, &[_]c_int{ g_i + 1, in_dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var svg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(svg);
        try mlx.check(mlx.mlx_slice(&svg, svh, &[_]c_int{ g_i, 0 }, 2, &[_]c_int{ g_i + 1, tsh[2] * 16 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var parts: [2]mlx.mlx_array = @splat(.{});
        defer for (parts) |p| {
            _ = mlx.mlx_array_free(p);
        };
        const r0 = g_i * rows_i;
        for (&parts, [_][2]c_int{ .{ r0, r0 + half }, .{ r0 + half, r0 + rows_i } }) |*part, span| {
            var xp = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xp);
            try mlx.check(mlx.mlx_slice(&xp, x, &[_]c_int{ span[0], 0 }, 2, &[_]c_int{ span[1], in_dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
            part.* = try project_rows.projectRows(s, xp, tg, sug, svg, mode);
        }
        const v = mlx.mlx_vector_array_new_data(&parts, parts.len);
        defer _ = mlx.mlx_vector_array_free(v);
        per_grp[g] = mlx.mlx_array_new();
        made_g += 1;
        try mlx.check(mlx.mlx_concatenate_axis(&per_grp[g], v, 0, s));
    }
    if (groups == 1) {
        const res = per_grp[0];
        made_g = 0;
        return res;
    }
    const gv = mlx.mlx_vector_array_new_data(per_grp.ptr, per_grp.len);
    defer _ = mlx.mlx_vector_array_free(gv);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, gv, 0, s));
    return out;
}

fn expectRelRmse(want: []const f32, got: []const f32, max_rel: f64) !void {
    const t = std.testing;
    try t.expectEqual(want.len, got.len);
    var se: f64 = 0;
    var sr: f64 = 0;
    var max_abs: f64 = 0;
    var max_ref: f64 = 0;
    for (want, got) |wv, gv| {
        try t.expect(std.math.isFinite(gv));
        const d = @as(f64, gv) - @as(f64, wv);
        se += d * d;
        sr += @as(f64, wv) * @as(f64, wv);
        max_abs = @max(max_abs, @abs(d));
        max_ref = @max(max_ref, @abs(@as(f64, wv)));
    }
    try t.expect(@sqrt(se / @max(sr, 1e-12)) < max_rel);
    try t.expect(max_abs < @max(max_ref * 0.15, 0.25));
}

fn makeRandomInput(alloc: std.mem.Allocator, rnd: std.Random, rows: usize, in_dim: usize, dt: mlx.mlx_dtype) !mlx.mlx_array {
    switch (dt) {
        .float32 => {
            const buf = try alloc.alloc(f32, rows * in_dim);
            defer alloc.free(buf);
            for (buf) |*v| v.* = (rnd.float(f32) + rnd.float(f32) - 1.0) * 0.5;
            return host_side.made(mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .float32));
        },
        .float16 => {
            const buf = try alloc.alloc(u16, rows * in_dim);
            defer alloc.free(buf);
            for (buf) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) + rnd.float(f32) - 1.0) * 0.5);
            return host_side.made(mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .float16));
        },
        .bfloat16 => {
            const buf = try alloc.alloc(u16, rows * in_dim);
            defer alloc.free(buf);
            for (buf) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) + rnd.float(f32) - 1.0) * 0.5)) >> 16);
            return host_side.made(mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16));
        },
        else => unreachable,
    }
}

test "exl3 row32 auto nsplit heuristic covers wide, narrow, and grouped dense shapes" {
    const t = std.testing;
    // Wide N (OB >= 256) folds to nsplit = 1 (single GEMM + fused H128*svh epilogue).
    try t.expectEqual(@as(c_int, 1), project_rows.row32AutoNsplit(1280, 32768, 1));
    try t.expectEqual(@as(c_int, 1), project_rows.row32AutoNsplit(2560, 151936, 1));
    try t.expectEqual(@as(c_int, 1), project_rows.row32AutoNsplit(5120, 129280, 1));
    // Narrow N splits K to saturate GPU cores.
    try t.expectEqual(@as(c_int, 8), project_rows.row32AutoNsplit(8192, 5120, 1));
    try t.expectEqual(@as(c_int, 4), project_rows.row32AutoNsplit(2560, 10240, 1));
    try t.expect(project_rows.row32AutoNsplit(5120, 2304, 1) >= 8);
    try t.expectEqual(@as(c_int, 20), project_rows.row32AutoNsplit(2560, 640, 1));
    // Grouped dense scales total output blocks by groups.
    try t.expectEqual(@as(c_int, 1), project_rows.row32AutoNsplit(512, 4096, 8));
    // Zero / degenerate dimensions return 1 without dividing by zero.
    try t.expectEqual(@as(c_int, 1), project_rows.row32AutoNsplit(256, 0, 1));
    try t.expectEqual(@as(c_int, 1), project_rows.row32AutoNsplit(0, 256, 1));
    try t.expectEqual(@as(c_int, 1), project_rows.row32AutoNsplit(256, 256, 0));
    try t.expectEqual(@as(c_int, 1), project_rows.row32AutoNsplit(256, -128, 1));
}

/// Exact FP32 host reference for dense EXL3 projection `y = (x * suh * H128) * W * H128 * svh`.
fn colWorker(
    dst: []f32,
    sc: []const f32,
    tr: []const u16,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    ot: usize,
    n: u32,
    dec: exl3.Decode,
    tn_lo: usize,
    tn_hi: usize,
) void {
    const Vec = @Vector(16, f32);
    var tile_u16: [exl3.TILE_VALUES]u16 = undefined;
    var tile_f: [16]Vec = undefined;
    for (0..in_dim / 16) |tk| for (tn_lo..tn_hi) |tn| {
        exl3.decodeTile(tr[(tk * ot + tn) * n ..][0..n], .{ .n = n }, dec, &tile_u16);
        for (0..16) |r| {
            var row_v: [16]f32 = undefined;
            for (0..16) |c| row_v[c] = exl3.f16BitsToF32(tile_u16[r * 16 + c]);
            tile_f[r] = row_v;
        }
        for (0..rows) |k| {
            const crow = sc[k * in_dim + tk * 16 ..][0..16];
            const dptr = dst[k * out_dim + tn * 16 ..][0..16];
            var acc: Vec = dptr.*;
            for (0..16) |r| {
                const sv: Vec = @splat(crow[r]);
                acc += sv * tile_f[r];
            }
            dptr.* = acc;
        }
    };
}

fn hostDenseRef(
    alloc: std.mem.Allocator,
    x_f32: []const f32,
    tr: []const u16,
    suh: []const u16,
    svh: []const u16,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    n: u32,
    dec: exl3.Decode,
) ![]f32 {
    const sc = try alloc.alloc(f32, rows * in_dim);
    defer alloc.free(sc);
    for (0..rows) |r| {
        const xrow = x_f32[r * in_dim ..][0..in_dim];
        const crow = sc[r * in_dim ..][0..in_dim];
        for (xrow, suh, crow) |v, sb, *o| o.* = v * exl3.f16BitsToF32(sb);
        var b: usize = 0;
        while (b < in_dim) : (b += exl3.HAD_DIM) exl3.hadamard128(crow[b..][0..exl3.HAD_DIM]);
    }
    const dst = try alloc.alloc(f32, rows * out_dim);
    errdefer alloc.free(dst);
    @memset(dst, 0);
    const ot = out_dim / 16;
    const total_work = (in_dim / 16) * ot * rows;
    if (ot >= 4 and total_work >= 4096) {
        const n_threads = @min(@as(usize, 8), ot);
        var handles: [8]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..n_threads - 1) |t| {
            const tn_lo = t * ot / n_threads;
            const tn_hi = (t + 1) * ot / n_threads;
            const h = std.Thread.spawn(.{}, colWorker, .{ dst, sc, tr, rows, in_dim, out_dim, ot, n, dec, tn_lo, tn_hi }) catch break;
            handles[spawned] = h;
            spawned += 1;
        }
        const last_lo = spawned * ot / n_threads;
        colWorker(dst, sc, tr, rows, in_dim, out_dim, ot, n, dec, last_lo, ot);
        for (handles[0..spawned]) |h| h.join();
    } else {
        colWorker(dst, sc, tr, rows, in_dim, out_dim, ot, n, dec, 0, ot);
    }
    for (0..rows) |r| {
        const drow = dst[r * out_dim ..][0..out_dim];
        var o: usize = 0;
        while (o < out_dim) : (o += exl3.HAD_DIM) exl3.hadamard128(drow[o..][0..exl3.HAD_DIM]);
        for (drow, svh) |*v, sb| v.* *= exl3.f16BitsToF32(sb);
    }
    return dst;
}

test "exl3 row32 i8 & bf16: parity across tail M=1..32, nsplit, codebooks, rates, dtypes, and Cooler metallib" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const s = mlx.gpuStream();
    const was_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = was_eng;
    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);

    var prng = std.Random.DefaultPrng.init(0x32a8_9911);
    const rnd = prng.random();
    const in_dim: usize = 512; // 4 K-blocks (tests nsplit=1, 2, and non-divisible 3!)
    const out_dim: usize = 256;

    const suh_h = try alloc.alloc(u16, in_dim);
    defer alloc.free(suh_h);
    for (suh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
    const svh_h = try alloc.alloc(u16, out_dim);
    defer alloc.free(svh_h);
    for (svh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
    mlx.engine.enabled = false;
    const suh = mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const svh = mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);

    // 1. Tail & full M (1, 7, 16, 17, 20, 24, 31, 32) across nsplit=1, 2, 3 and all 4 new entrypoints.
    //    Compute exact FP32 host truth ONCE for 32 rows (dense projection is row-independent).
    try kernels.SPEC1_W15.requireTable();
    kernels.setDecodeParams(kernels.SPEC1_W15);
    {
        const rate_n: u32 = 64;
        const tr_h = try alloc.alloc(u16, (in_dim / 16) * (out_dim / 16) * rate_n);
        defer alloc.free(tr_h);
        for (tr_h) |*v| v.* = rnd.int(u16);
        const trellis = mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16);
        defer _ = mlx.mlx_array_free(trellis);

        const x32_h = try alloc.alloc(u16, 32 * in_dim);
        defer alloc.free(x32_h);
        const x32_f32 = try alloc.alloc(f32, 32 * in_dim);
        defer alloc.free(x32_f32);
        for (x32_h, x32_f32) |*v, *vf| {
            const b: u16 = @truncate(@as(u32, @bitCast((rnd.float(f32) + rnd.float(f32) - 1.0) * 0.5)) >> 16);
            v.* = b;
            vf.* = @bitCast(@as(u32, b) << 16);
        }
        const want32 = try hostDenseRef(alloc, x32_f32, tr_h, suh_h, svh_h, 32, in_dim, out_dim, rate_n, kernels.SPEC1_W15);
        defer alloc.free(want32);

        // Full 8 rows x 3 nsplits Cartesian sweep on Cooler (precompiled sushi.metallib).
        {
            const prev_eng = mlx.engine.enabled;
            defer mlx.engine.enabled = prev_eng;
            mlx.engine.enabled = true;
            const es = mlx.engine.stream();
            const scope = mlx.engine.enter(es);
            defer scope.end();
            defer side_cache.dropAll(1);

            const trellis_e = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16));
            defer _ = mlx.mlx_array_free(trellis_e);
            const suh_e = try host_side.made(mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16));
            defer _ = mlx.mlx_array_free(suh_e);
            const svh_e = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16));
            defer _ = mlx.mlx_array_free(svh_e);

            for ([_]usize{ 1, 7, 16, 17, 20, 24, 31, 32 }) |rows| {
                const want = want32[0 .. rows * out_dim];
                const x_e = try host_side.made(mlx.mlx_array_new_data(x32_h.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16));
                defer _ = mlx.mlx_array_free(x_e);
                for ([_]c_int{ 1, 2, 3 }) |nsplit| {
                    const y_i8 = try project_rows.projectRowsI8(es, x_e, trellis_e, suh_e, svh_e, nsplit);
                    defer _ = mlx.mlx_array_free(y_i8);
                    const got_i8 = try evalAsF32Slice(alloc, es, y_i8);
                    defer alloc.free(got_i8);
                    try expectRelRmse(want, got_i8, 0.015);
                }
            }
        }

        // MLX JIT orthogonal sweep covering all 4 entrypoints across both FOLD=1 (nsplit=1) and FOLD=0 (nsplit=2, 3)
        // plus tail & full M boundaries (Cooler above covers the full 8 rows x 3 nsplits Cartesian grid for projectRowsI8).
        mlx.engine.enabled = false;
        const MlxCase = struct { rows: usize, i8: ?c_int, sp: ?c_int, f16: ?c_int, pq: ?c_int };
        for ([_]MlxCase{
            .{ .rows = 16, .i8 = null, .sp = null, .f16 = null, .pq = 1 },
            .{ .rows = 17, .i8 = 1, .sp = 1, .f16 = null, .pq = null },
            .{ .rows = 20, .i8 = null, .sp = null, .f16 = 1, .pq = null },
            .{ .rows = 31, .i8 = null, .sp = 3, .f16 = null, .pq = null },
            .{ .rows = 32, .i8 = 3, .sp = null, .f16 = 2, .pq = 2 },
        }) |mc| {
            const want = want32[0 .. mc.rows * out_dim];
            const x = mlx.mlx_array_new_data(x32_h.ptr, &[_]c_int{ @intCast(mc.rows), @intCast(in_dim) }, 2, .bfloat16);
            defer _ = mlx.mlx_array_free(x);

            if (mc.i8) |nsplit| {
                const y_i8 = try project_rows.projectRowsI8(s, x, trellis, suh, svh, nsplit);
                defer _ = mlx.mlx_array_free(y_i8);
                const got_i8 = try evalAsF32Slice(alloc, s, y_i8);
                defer alloc.free(got_i8);
                try expectRelRmse(want, got_i8, 0.015);
            }
            if (mc.sp) |nsplit| {
                const y_sp = try project_rows.projectRowsI8SinglePass(s, x, trellis, suh, svh, nsplit);
                defer _ = mlx.mlx_array_free(y_sp);
                const got_sp = try evalAsF32Slice(alloc, s, y_sp);
                defer alloc.free(got_sp);
                try expectRelRmse(want, got_sp, 0.015);
            }
            if (mc.f16) |nsplit| {
                const y_f16 = try project_rows.projectRowsNax32(s, x, trellis, suh, svh, nsplit);
                defer _ = mlx.mlx_array_free(y_f16);
                const got_f16 = try evalAsF32Slice(alloc, s, y_f16);
                defer alloc.free(got_f16);
                try expectRelRmse(want, got_f16, 0.005);
            }
            if (mc.pq) |nsplit| {
                const y_pq = try project_rows.projectRowsNax32Prepared(s, x, trellis, suh, svh, nsplit);
                defer _ = mlx.mlx_array_free(y_pq);
                const got_pq = try evalAsF32Slice(alloc, s, y_pq);
                defer alloc.free(got_pq);
                try expectRelRmse(want, got_pq, 0.005);
            }
        }
    }

    // 2. Rates 1.5..8 bpw (n24..n128) & codebooks (SPEC1 w15, PAIR1 w16, MCG w15/w16, MUL1 w16) & dtypes (f16/bf16/f32).
    //    Full 22 (codebook, rate) x dtype matrix runs on Cooler (precompiled sushi.metallib) against exact FP32 host
    //    truth; MLX JIT verifies scalar tabled (f16/f32) and pair1 (bf16) against the exact same reference.
    const Combo = struct { dec: exl3.Decode, rates: []const u32, mlx_rate: ?u32 };
    const combos = [_]Combo{
        .{ .dec = kernels.SPEC1_W15, .rates = &.{ 24, 32, 40, 48, 56, 64, 80, 96, 128 }, .mlx_rate = 64 },
        .{ .dec = .{ .codebook = .pair1, .window = .w16 }, .rates = &.{ 24, 32, 40, 48, 56, 64 }, .mlx_rate = 48 },
        .{ .dec = .{ .codebook = .mcg, .window = .w15 }, .rates = &.{ 32, 48, 64 }, .mlx_rate = null },
        .{ .dec = .{ .codebook = .mcg, .window = .w16 }, .rates = &.{ 32, 64 }, .mlx_rate = null },
        .{ .dec = .mul1, .rates = &.{ 32, 64 }, .mlx_rate = null },
    };
    {
        const rows: usize = 24;
        const x_f32 = try alloc.alloc(f32, rows * in_dim);
        defer alloc.free(x_f32);
        const x_f16 = try alloc.alloc(u16, rows * in_dim);
        defer alloc.free(x_f16);
        const x_f16_f32 = try alloc.alloc(f32, rows * in_dim);
        defer alloc.free(x_f16_f32);
        const x_bf16 = try alloc.alloc(u16, rows * in_dim);
        defer alloc.free(x_bf16);
        const x_bf16_f32 = try alloc.alloc(f32, rows * in_dim);
        defer alloc.free(x_bf16_f32);
        for (x_f32, x_f16, x_f16_f32, x_bf16, x_bf16_f32) |*df, *dh, *dhf, *db, *dbf| {
            const v = (rnd.float(f32) + rnd.float(f32) - 1.0) * 0.5;
            df.* = v;
            const hb = exl3.f32ToF16Bits(v);
            dh.* = hb;
            dhf.* = exl3.f16BitsToF32(hb);
            const bb: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
            db.* = bb;
            dbf.* = @bitCast(@as(u32, bb) << 16);
        }

        for (combos) |c| {
            try c.dec.requireTable();
            kernels.setDecodeParams(c.dec);
            for (c.rates) |rate_n| {
                if (!kernels.int8NaxServes(c.dec, .{ .n = rate_n }, @intCast(out_dim))) continue;
                const tr_h = try alloc.alloc(u16, (in_dim / 16) * (out_dim / 16) * rate_n);
                defer alloc.free(tr_h);
                for (tr_h) |*v| v.* = rnd.int(u16);

                const dts: []const mlx.mlx_dtype = if (rate_n == 64 and c.dec.codebook == .spec1)
                    &.{ .float16, .bfloat16, .float32 }
                else
                    &.{.bfloat16};
                var wants: [3][]f32 = @splat(&.{});
                defer for (wants) |w| if (w.len > 0) alloc.free(w);
                for (dts, 0..) |dt, di| {
                    const xref = switch (dt) {
                        .float32 => x_f32,
                        .float16 => x_f16_f32,
                        .bfloat16 => x_bf16_f32,
                        else => unreachable,
                    };
                    wants[di] = try hostDenseRef(alloc, xref, tr_h, suh_h, svh_h, rows, in_dim, out_dim, rate_n, c.dec);
                }

                // Cooler (non-nested scope): runs all 22 (codebook, rate) x dtype combos via sushi.metallib.
                {
                    const prev_eng = mlx.engine.enabled;
                    defer mlx.engine.enabled = prev_eng;
                    mlx.engine.enabled = true;
                    const es = mlx.engine.stream();
                    const scope = mlx.engine.enter(es);
                    defer scope.end();
                    defer side_cache.dropAll(1);

                    const suh_e = try host_side.made(mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16));
                    defer _ = mlx.mlx_array_free(suh_e);
                    const svh_e = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16));
                    defer _ = mlx.mlx_array_free(svh_e);
                    const trellis_e = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16));
                    defer _ = mlx.mlx_array_free(trellis_e);

                    for (dts, 0..) |dt, di| {
                        const x_e = switch (dt) {
                            .float32 => try host_side.made(mlx.mlx_array_new_data(x_f32.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .float32)),
                            .float16 => try host_side.made(mlx.mlx_array_new_data(x_f16.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .float16)),
                            .bfloat16 => try host_side.made(mlx.mlx_array_new_data(x_bf16.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16)),
                            else => unreachable,
                        };
                        defer _ = mlx.mlx_array_free(x_e);

                        const y_e = try project_rows.projectRowsI8(es, x_e, trellis_e, suh_e, svh_e, 1);
                        defer _ = mlx.mlx_array_free(y_e);
                        try t.expectEqual(dt, mlx.mlx_array_dtype(y_e));
                        const got_e = try evalAsF32Slice(alloc, es, y_e);
                        defer alloc.free(got_e);
                        try expectRelRmse(wants[di], got_e, 0.015);
                    }
                }

                // MLX JIT (strictly outside Cooler scope): verifies scalar/tabled (f16, f32) and pair1 (bf16).
                if (c.mlx_rate) |mr| if (rate_n == mr) {
                    const prev_eng_mlx = mlx.engine.enabled;
                    defer mlx.engine.enabled = prev_eng_mlx;
                    mlx.engine.enabled = false;
                    const trellis_m = mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16);
                    defer _ = mlx.mlx_array_free(trellis_m);

                    for (dts, 0..) |dt, di| {
                        if (c.dec.codebook == .spec1 and dt == .bfloat16) continue; // covered in Section 1
                        const x_m = switch (dt) {
                            .float32 => mlx.mlx_array_new_data(x_f32.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .float32),
                            .float16 => mlx.mlx_array_new_data(x_f16.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .float16),
                            .bfloat16 => mlx.mlx_array_new_data(x_bf16.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16),
                            else => unreachable,
                        };
                        defer _ = mlx.mlx_array_free(x_m);
                        const y_m = try project_rows.projectRowsI8(s, x_m, trellis_m, suh, svh, 1);
                        defer _ = mlx.mlx_array_free(y_m);
                        try t.expectEqual(dt, mlx.mlx_array_dtype(y_m));
                        const got_m = try evalAsF32Slice(alloc, s, y_m);
                        defer alloc.free(got_m);
                        try expectRelRmse(wants[di], got_m, 0.015);
                    }
                };
            }
        }
    }

    // 3. Cooler engine stream (precompiled `sushi_exl3_dense_row32_i8` PSOs in `sushi.metallib` — 0 late pipelines)
    //    against exact FP32 host truth across SPEC1_W15 & PAIR1_W16, f16/bf16/f32, rows=16/24/32, and nsplit=1/2.
    for ([_]exl3.Decode{ kernels.SPEC1_W15, .{ .codebook = .pair1, .window = .w16 } }) |dec| {
        try dec.requireTable();
        kernels.setDecodeParams(dec);
        const rate_n: u32 = 48;
        const tr_h = try alloc.alloc(u16, (in_dim / 16) * (out_dim / 16) * rate_n);
        defer alloc.free(tr_h);
        for (tr_h) |*v| v.* = rnd.int(u16);

        const x_f32 = try alloc.alloc(f32, 32 * in_dim);
        defer alloc.free(x_f32);
        const x_ref = try alloc.alloc(f32, 32 * in_dim);
        defer alloc.free(x_ref);
        const x_u16 = try alloc.alloc(u16, 32 * in_dim);
        defer alloc.free(x_u16);

        const prev_eng_c = mlx.engine.enabled;
        defer mlx.engine.enabled = prev_eng_c;
        mlx.engine.enabled = true;
        const es = mlx.engine.stream();
        const scope = mlx.engine.enter(es);
        defer scope.end();
        defer side_cache.dropAll(1);

        const trellis_e = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16));
        defer _ = mlx.mlx_array_free(trellis_e);
        const suh_e = try host_side.made(mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16));
        defer _ = mlx.mlx_array_free(suh_e);
        const svh_e = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16));
        defer _ = mlx.mlx_array_free(svh_e);

        for ([_]mlx.mlx_dtype{ .float16, .bfloat16, .float32 }) |dt| {
            for (x_f32) |*v| v.* = (rnd.float(f32) + rnd.float(f32) - 1.0) * 0.5;
            if (dt == .float16) {
                for (x_u16, x_ref, x_f32) |*d, *rf, v| {
                    const hb = exl3.f32ToF16Bits(v);
                    d.* = hb;
                    rf.* = exl3.f16BitsToF32(hb);
                }
            } else if (dt == .bfloat16) {
                for (x_u16, x_ref, x_f32) |*d, *rf, v| {
                    const bb: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
                    d.* = bb;
                    rf.* = @bitCast(@as(u32, bb) << 16);
                }
            } else {
                @memcpy(x_ref, x_f32);
            }
            const want32 = try hostDenseRef(alloc, x_ref, tr_h, suh_h, svh_h, 32, in_dim, out_dim, rate_n, dec);
            defer alloc.free(want32);

            for ([_]usize{ 16, 24, 32 }) |rows| {
                const want = want32[0 .. rows * out_dim];
                const x_e = if (dt == .float32)
                    try host_side.made(mlx.mlx_array_new_data(x_f32.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .float32))
                else
                    try host_side.made(mlx.mlx_array_new_data(x_u16.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, dt));
                defer _ = mlx.mlx_array_free(x_e);

                for ([_]c_int{ 1, 2 }) |nsplit| {
                    const y = try project_rows.projectRowsI8(es, x_e, trellis_e, suh_e, svh_e, nsplit);
                    defer _ = mlx.mlx_array_free(y);
                    try t.expectEqual(dt, mlx.mlx_array_dtype(y));
                    const got = try evalAsF32Slice(alloc, es, y);
                    defer alloc.free(got);
                    try expectRelRmse(want, got, 0.015);
                }
            }
        }
    }
}

test "exl3 row32 i8 & bf16: groups > 1 (4 and 8) batched dense parity across tail M=17, 24, 32" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    try kernels.SPEC1_W15.requireTable();
    kernels.setDecodeParams(kernels.SPEC1_W15);

    var prng = std.Random.DefaultPrng.init(0x8832_1177);
    const rnd = prng.random();
    const in_dim: usize = 256;
    const out_dim: usize = 256;
    const rate_n: u32 = 48;

    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;

    for ([_]usize{ 4, 8 }) |groups| {
        const tr_h = try alloc.alloc(u16, groups * (in_dim / 16) * (out_dim / 16) * rate_n);
        defer alloc.free(tr_h);
        for (tr_h) |*v| v.* = rnd.int(u16);
        const suh_h = try alloc.alloc(u16, groups * in_dim);
        defer alloc.free(suh_h);
        for (suh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
        const svh_h = try alloc.alloc(u16, groups * out_dim);
        defer alloc.free(svh_h);
        for (svh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
        const x32_bf = try alloc.alloc(u16, groups * 32 * in_dim);
        defer alloc.free(x32_bf);
        for (x32_bf) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) + rnd.float(f32) - 1.0) * 0.5)) >> 16);

        // Compute exact FP32 host truth per group ONCE for all 32 rows.
        const want32_host = try alloc.alloc(f32, groups * 32 * out_dim);
        defer alloc.free(want32_host);
        {
            const x32_f32 = try alloc.alloc(f32, 32 * in_dim);
            defer alloc.free(x32_f32);
            const per_tr = (in_dim / 16) * (out_dim / 16) * rate_n;
            for (0..groups) |g| {
                for (x32_bf[g * 32 * in_dim ..][0 .. 32 * in_dim], x32_f32) |bits, *dst| dst.* = @bitCast(@as(u32, bits) << 16);
                const wg = try hostDenseRef(alloc, x32_f32, tr_h[g * per_tr ..][0..per_tr], suh_h[g * in_dim ..][0..in_dim], svh_h[g * out_dim ..][0..out_dim], 32, in_dim, out_dim, rate_n, kernels.SPEC1_W15);
                defer alloc.free(wg);
                @memcpy(want32_host[g * 32 * out_dim ..][0 .. 32 * out_dim], wg);
            }
        }

        // 1. Cooler (sushi.metallib) covers full groups=4,8 x M=17,24,32 x nsplit=1,2 for projectRowsI8 in one eval.
        const EvalItem = struct { arr: mlx.mlx_array, rows: usize, tol: f64 };
        const want_buf = try alloc.alloc(f32, groups * 32 * out_dim);
        defer alloc.free(want_buf);
        {
            mlx.engine.enabled = true;
            const s = mlx.engine.stream();
            const scope = mlx.engine.enter(s);
            defer scope.end();
            defer side_cache.dropAll(1);

            const trellis = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ @intCast(groups), @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16));
            defer _ = mlx.mlx_array_free(trellis);
            const suh = try host_side.made(mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ @intCast(groups), @intCast(in_dim) }, 2, .float16));
            defer _ = mlx.mlx_array_free(suh);
            const svh = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ @intCast(groups), @intCast(out_dim) }, 2, .float16));
            defer _ = mlx.mlx_array_free(svh);

            var items: [8]EvalItem = undefined;
            var n_items: usize = 0;
            defer for (items[0..n_items]) |it| {
                _ = mlx.mlx_array_free(it.arr);
            };
            const eval_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(eval_vec);

            for ([_]usize{ 17, 24, 32 }) |rows| {
                const x_sub_bf = try alloc.alloc(u16, groups * rows * in_dim);
                defer alloc.free(x_sub_bf);
                for (0..groups) |g| @memcpy(x_sub_bf[g * rows * in_dim ..][0 .. rows * in_dim], x32_bf[g * 32 * in_dim ..][0 .. rows * in_dim]);
                const x_flat = try host_side.made(mlx.mlx_array_new_data(x_sub_bf.ptr, &[_]c_int{ @intCast(groups * rows), @intCast(in_dim) }, 2, .bfloat16));
                defer _ = mlx.mlx_array_free(x_flat);

                for ([_]c_int{ 1, 2 }) |nsplit| {
                    const y = try project_rows.projectRowsI8(s, x_flat, trellis, suh, svh, nsplit);
                    defer _ = mlx.mlx_array_free(y);
                    var f32a = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_astype(&f32a, y, .float32, s));
                    items[n_items] = .{ .arr = f32a, .rows = rows, .tol = 0.015 };
                    n_items += 1;
                    try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, f32a));
                }
            }
            try mlx.check(mlx.mlx_eval(eval_vec));
            for (items[0..n_items]) |it| {
                const got = (mlx.mlx_array_data_float32(it.arr) orelse return error.F32Unreadable)[0 .. groups * it.rows * out_dim];
                if (it.rows == 32) {
                    try expectRelRmse(want32_host, got, it.tol);
                } else {
                    const sub_want = want_buf[0 .. groups * it.rows * out_dim];
                    for (0..groups) |g| {
                        @memcpy(sub_want[g * it.rows * out_dim ..][0 .. it.rows * out_dim], want32_host[g * 32 * out_dim ..][0 .. it.rows * out_dim]);
                    }
                    try expectRelRmse(sub_want, got, it.tol);
                }
            }
        }

        // 2. MLX JIT covers projectRowsI8SinglePass (all M=17,24,32 x nsplit=1,2), projectRowsNax32 (M=32 x nsplit=1,2),
        //    and projectRowsI8 cross-check (groups=4, M=17, nsplit=1) in ONE batched MLX eval.
        {
            mlx.engine.enabled = false;
            const ms = mlx.gpuStream();
            const trellis_m = mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ @intCast(groups), @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16);
            defer _ = mlx.mlx_array_free(trellis_m);
            const suh_m = mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ @intCast(groups), @intCast(in_dim) }, 2, .float16);
            defer _ = mlx.mlx_array_free(suh_m);
            const svh_m = mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ @intCast(groups), @intCast(out_dim) }, 2, .float16);
            defer _ = mlx.mlx_array_free(svh_m);

            var items: [12]EvalItem = undefined;
            var n_items: usize = 0;
            defer for (items[0..n_items]) |it| {
                _ = mlx.mlx_array_free(it.arr);
            };
            const eval_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(eval_vec);

            for ([_]usize{ 17, 24, 32 }) |rows| {
                const x_sub_bf = try alloc.alloc(u16, groups * rows * in_dim);
                defer alloc.free(x_sub_bf);
                for (0..groups) |g| @memcpy(x_sub_bf[g * rows * in_dim ..][0 .. rows * in_dim], x32_bf[g * 32 * in_dim ..][0 .. rows * in_dim]);
                const x_flat = mlx.mlx_array_new_data(x_sub_bf.ptr, &[_]c_int{ @intCast(groups * rows), @intCast(in_dim) }, 2, .bfloat16);
                defer _ = mlx.mlx_array_free(x_flat);

                for ([_]c_int{ 1, 2 }) |nsplit| {
                    const y_sp = try project_rows.projectRowsI8SinglePass(ms, x_flat, trellis_m, suh_m, svh_m, nsplit);
                    defer _ = mlx.mlx_array_free(y_sp);
                    var f_sp = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_astype(&f_sp, y_sp, .float32, ms));
                    items[n_items] = .{ .arr = f_sp, .rows = rows, .tol = 0.015 };
                    n_items += 1;
                    try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, f_sp));

                    if (groups == 4 and rows == 17 and nsplit == 1) {
                        const y_i8 = try project_rows.projectRowsI8(ms, x_flat, trellis_m, suh_m, svh_m, nsplit);
                        defer _ = mlx.mlx_array_free(y_i8);
                        var f_i8 = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_astype(&f_i8, y_i8, .float32, ms));
                        items[n_items] = .{ .arr = f_i8, .rows = rows, .tol = 0.015 };
                        n_items += 1;
                        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, f_i8));
                    }
                    if (rows == 32) {
                        const y_bf = try project_rows.projectRowsNax32(ms, x_flat, trellis_m, suh_m, svh_m, nsplit);
                        defer _ = mlx.mlx_array_free(y_bf);
                        var f_bf = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_astype(&f_bf, y_bf, .float32, ms));
                        items[n_items] = .{ .arr = f_bf, .rows = rows, .tol = 0.005 };
                        n_items += 1;
                        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, f_bf));
                    }
                }
            }
            try mlx.check(mlx.mlx_eval(eval_vec));
            for (items[0..n_items]) |it| {
                const got = (mlx.mlx_array_data_float32(it.arr) orelse return error.F32Unreadable)[0 .. groups * it.rows * out_dim];
                if (it.rows == 32) {
                    try expectRelRmse(want32_host, got, it.tol);
                } else {
                    const sub_want = want_buf[0 .. groups * it.rows * out_dim];
                    for (0..groups) |g| {
                        @memcpy(sub_want[g * it.rows * out_dim ..][0 .. it.rows * out_dim], want32_host[g * 32 * out_dim ..][0 .. it.rows * out_dim]);
                    }
                    try expectRelRmse(sub_want, got, it.tol);
                }
            }
        }
    }
}

test "exl3 row32 i8: zero, bf16 tiny/subnormal, huge finite, NaN/Inf, and zero cross-row contamination" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    try kernels.SPEC1_W15.requireTable();
    kernels.setDecodeParams(kernels.SPEC1_W15);

    var prng = std.Random.DefaultPrng.init(0x32ed_9901);
    const rnd = prng.random();
    const in_dim: usize = 256;
    const out_dim: usize = 128;
    const rate_n: u32 = 64;

    const tr_h = try alloc.alloc(u16, (in_dim / 16) * (out_dim / 16) * rate_n);
    defer alloc.free(tr_h);
    for (tr_h) |*v| v.* = rnd.int(u16);
    const suh_h = try alloc.alloc(u16, in_dim);
    defer alloc.free(suh_h);
    @memset(suh_h, exl3.f32ToF16Bits(1.0));
    const svh_h = try alloc.alloc(u16, out_dim);
    defer alloc.free(svh_h);
    @memset(svh_h, exl3.f32ToF16Bits(1.0));

    const checkRows = struct {
        fn check(got: []const f32, ref_f: []const f32, rows: usize, od: usize) !void {
            for (0..rows) |r| {
                const row_got = got[r * od .. (r + 1) * od];
                const row_ref = ref_f[r * od .. (r + 1) * od];
                if (r == 0 or (r >= 8 and r + 1 < rows)) {
                    try expectRelRmse(row_ref, row_got, 0.015);
                } else if (r == 1) {
                    for (row_got) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
                } else if (r == 2 or r == 4) {
                    var nz: usize = 0;
                    for (row_got) |v| {
                        try std.testing.expect(std.math.isFinite(v));
                        if (v != 0.0) nz += 1;
                    }
                    try std.testing.expect(nz > 0);
                } else if (r == 3) {
                    for (row_got) |v| try std.testing.expect(std.math.isFinite(v));
                } else {
                    for (row_got) |v| try std.testing.expect(std.math.isNan(v));
                }
            }
        }
    }.check;

    for ([_]usize{ 20, 32 }) |rows| {
        const x_bf = try alloc.alloc(u16, rows * in_dim);
        defer alloc.free(x_bf);
        @memset(x_bf, 0);
        // Normal rows: 0 and 8..rows-2.
        for (0..rows) |r| {
            if (r == 0 or (r >= 8 and r + 1 < rows)) {
                for (0..in_dim) |c| x_bf[r * in_dim + c] = @truncate(@as(u32, @bitCast((rnd.float(f32) - 0.5) * 0.5)) >> 16);
            }
        }
        // Row 1: exact all-zero row (already 0).
        // Row 2: BF16 tiny normal (0x0081 ~ 1.185e-38) across block 0 (H128 concentrates to ~1.34e-37 > min normal).
        @memset(x_bf[2 * in_dim .. 2 * in_dim + 128], 0x0081);
        // Row 3: BF16 subnormal (0x0001 ~ 9.18e-41) across block 0 (stays finite).
        @memset(x_bf[3 * in_dim .. 3 * in_dim + 128], 0x0001);
        // Row 4: huge finite BF16 (0x7800 ~ 2.1e34, far above FP16 max 65504) so output stays finite in bf16.
        x_bf[4 * in_dim] = 0x7800;
        // Rows 5, 6, 7 and last row (tail clamp probe): NaN, +Inf, -Inf, NaN.
        x_bf[5 * in_dim] = 0x7FC0;
        x_bf[6 * in_dim] = 0x7F80;
        x_bf[7 * in_dim] = 0xFF80;
        x_bf[(rows - 1) * in_dim + 128] = 0x7FC0;

        // Compute exact FP32 host reference ONCE.
        const x_f32 = try alloc.alloc(f32, rows * in_dim);
        defer alloc.free(x_f32);
        for (x_bf, x_f32) |bits, *dst| dst.* = @bitCast(@as(u32, bits) << 16);
        const ref_f = try hostDenseRef(alloc, x_f32, tr_h, suh_h, svh_h, rows, in_dim, out_dim, rate_n, kernels.SPEC1_W15);
        defer alloc.free(ref_f);

        // 1. projectRowsI8 (nsplit=1, 2) on Cooler (sushi.metallib) in one eval.
        {
            mlx.engine.enabled = true;
            const s = mlx.engine.stream();
            const scope = mlx.engine.enter(s);
            defer scope.end();
            defer side_cache.dropAll(1);

            const trellis = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16));
            defer _ = mlx.mlx_array_free(trellis);
            const suh = try host_side.made(mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16));
            defer _ = mlx.mlx_array_free(suh);
            const svh = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16));
            defer _ = mlx.mlx_array_free(svh);
            const x = try host_side.made(mlx.mlx_array_new_data(x_bf.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(x);

            var gots: [2]mlx.mlx_array = @splat(.{});
            defer for (gots) |g| {
                if (g.ctx != null) _ = mlx.mlx_array_free(g);
            };
            for ([_]c_int{ 1, 2 }, 0..) |nsplit, ni| {
                const y = try project_rows.projectRowsI8(s, x, trellis, suh, svh, nsplit);
                defer _ = mlx.mlx_array_free(y);
                gots[ni] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&gots[ni], y, .float32, s));
            }
            const ev = mlx.mlx_vector_array_new_data(&gots, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            for (gots) |gc| {
                const got = (mlx.mlx_array_data_float32(gc) orelse return error.F32Unreadable)[0 .. rows * out_dim];
                try checkRows(got, ref_f, rows, out_dim);
            }
        }

        // 2. projectRowsI8SinglePass (nsplit=1, 2) on MLX JIT in one eval.
        {
            mlx.engine.enabled = false;
            const ms = mlx.gpuStream();
            const trellis = mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16);
            defer _ = mlx.mlx_array_free(trellis);
            const suh = mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16);
            defer _ = mlx.mlx_array_free(suh);
            const svh = mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16);
            defer _ = mlx.mlx_array_free(svh);
            const x = mlx.mlx_array_new_data(x_bf.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16);
            defer _ = mlx.mlx_array_free(x);

            var gots: [2]mlx.mlx_array = @splat(.{});
            defer for (gots) |g| {
                if (g.ctx != null) _ = mlx.mlx_array_free(g);
            };
            for ([_]c_int{ 1, 2 }, 0..) |nsplit, ni| {
                const y = try project_rows.projectRowsI8SinglePass(ms, x, trellis, suh, svh, nsplit);
                defer _ = mlx.mlx_array_free(y);
                gots[ni] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&gots[ni], y, .float32, ms));
            }
            const ev = mlx.mlx_vector_array_new_data(&gots, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            for (gots) |gc| {
                const got = (mlx.mlx_array_data_float32(gc) orelse return error.F32Unreadable)[0 .. rows * out_dim];
                try checkRows(got, ref_f, rows, out_dim);
            }
        }
    }

    // Verify BF16 subnormal (0x0001 ~ 9.18e-41) is genuinely rescued (non-zero!) when suh lifts into normal range
    // (a broken float(bf16) load would FTZ 0x0001 -> 0 before multiplying by suh, producing all zeros).
    {
        const rows: usize = 20;
        const x_bf = try alloc.alloc(u16, rows * in_dim);
        defer alloc.free(x_bf);
        @memset(x_bf, 0);
        @memset(x_bf[0..128], 0x0001);
        @memset(x_bf[19 * in_dim .. 19 * in_dim + 128], 0x0001);
        const suh_big_h = try alloc.alloc(u16, in_dim);
        defer alloc.free(suh_big_h);
        @memset(suh_big_h, exl3.f32ToF16Bits(16384.0));

        // projectRowsI8 on Cooler
        {
            mlx.engine.enabled = true;
            const s = mlx.engine.stream();
            const scope = mlx.engine.enter(s);
            defer scope.end();
            defer side_cache.dropAll(1);
            const trellis = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16));
            defer _ = mlx.mlx_array_free(trellis);
            const suh_big = try host_side.made(mlx.mlx_array_new_data(suh_big_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16));
            defer _ = mlx.mlx_array_free(suh_big);
            const svh = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16));
            defer _ = mlx.mlx_array_free(svh);
            const x = try host_side.made(mlx.mlx_array_new_data(x_bf.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(x);
            const y = try project_rows.projectRowsI8(s, x, trellis, suh_big, svh, 1);
            defer _ = mlx.mlx_array_free(y);
            const got = try evalAsF32Slice(alloc, s, y);
            defer alloc.free(got);
            for ([_]usize{ 0, 19 }) |r| {
                var nz: usize = 0;
                for (got[r * out_dim .. (r + 1) * out_dim]) |v| {
                    try t.expect(std.math.isFinite(v));
                    if (v != 0.0) nz += 1;
                }
                try t.expect(nz > 0);
            }
        }
        // projectRowsI8SinglePass on MLX JIT
        {
            mlx.engine.enabled = false;
            const ms = mlx.gpuStream();
            const trellis = mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16);
            defer _ = mlx.mlx_array_free(trellis);
            const suh_big = mlx.mlx_array_new_data(suh_big_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16);
            defer _ = mlx.mlx_array_free(suh_big);
            const svh = mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16);
            defer _ = mlx.mlx_array_free(svh);
            const x = mlx.mlx_array_new_data(x_bf.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16);
            defer _ = mlx.mlx_array_free(x);
            const y = try project_rows.projectRowsI8SinglePass(ms, x, trellis, suh_big, svh, 1);
            defer _ = mlx.mlx_array_free(y);
            const got = try evalAsF32Slice(alloc, ms, y);
            defer alloc.free(got);
            for ([_]usize{ 0, 19 }) |r| {
                var nz: usize = 0;
                for (got[r * out_dim .. (r + 1) * out_dim]) |v| {
                    try t.expect(std.math.isFinite(v));
                    if (v != 0.0) nz += 1;
                }
                try t.expect(nz > 0);
            }
        }
    }
}

test "exl3 row32: host shape/dtype guards and Cooler unentered side-scope slots allocation" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const s = mlx.gpuStream();
    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    try kernels.SPEC1_W15.requireTable();
    kernels.setDecodeParams(kernels.SPEC1_W15);

    const in_dim: usize = 256;
    const out_dim: usize = 256;
    const rate_n: u32 = 48;
    const rows: usize = 20;

    var prng = std.Random.DefaultPrng.init(0x55aa_3201);
    const rnd = prng.random();
    const tr_h = try alloc.alloc(u16, (in_dim / 16) * (out_dim / 16) * rate_n);
    defer alloc.free(tr_h);
    for (tr_h) |*v| v.* = rnd.int(u16);
    const suh_h = try alloc.alloc(u16, in_dim);
    defer alloc.free(suh_h);
    for (suh_h) |*v| v.* = exl3.f32ToF16Bits(1.0);
    const svh_h = try alloc.alloc(u16, out_dim);
    defer alloc.free(svh_h);
    for (svh_h) |*v| v.* = exl3.f32ToF16Bits(1.0);

    const x = try makeRandomInput(alloc, rnd, rows, in_dim, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    const trellis = mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16);
    defer _ = mlx.mlx_array_free(trellis);
    const suh_ok = mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh_ok);
    const svh_ok = mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh_ok);

    // 1. Bad suh dtype (.bfloat16) and bad grouped suh size (1 group instead of 2) fail with BadExl3Shape.
    const suh_bf16 = mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(suh_bf16);
    try expectError(error.BadExl3Shape, project_rows.projectRowsI8(s, x, trellis, suh_bf16, svh_ok, 1));
    try expectError(error.BadExl3Shape, project_rows.projectRowsI8SinglePass(s, x, trellis, suh_bf16, svh_ok, 1));
    try expectError(error.BadExl3Shape, project_rows.projectRowsNax32(s, x, trellis, suh_bf16, svh_ok, 1));
    try expectError(error.BadExl3Shape, project_rows.projectRowsNax32Prepared(s, x, trellis, suh_bf16, svh_ok, 1));

    const tr2_h = try alloc.alloc(u16, 2 * (in_dim / 16) * (out_dim / 16) * rate_n);
    defer alloc.free(tr2_h);
    @memset(tr2_h, 0);
    const trellis_g2 = mlx.mlx_array_new_data(tr2_h.ptr, &[_]c_int{ 2, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16);
    defer _ = mlx.mlx_array_free(trellis_g2);
    const x_g2 = try makeRandomInput(alloc, rnd, 2 * 17, in_dim, .bfloat16);
    defer _ = mlx.mlx_array_free(x_g2);
    const svh2_h = try alloc.alloc(u16, 2 * out_dim);
    defer alloc.free(svh2_h);
    @memset(svh2_h, exl3.f32ToF16Bits(1.0));
    const svh_g2 = mlx.mlx_array_new_data(svh2_h.ptr, &[_]c_int{ 2, @intCast(out_dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh_g2);
    // 1-group suh passed to 2-group projection must be rejected before GPU launch.
    try expectError(error.BadExl3Shape, project_rows.projectRowsI8(s, x_g2, trellis_g2, suh_ok, svh_g2, 1));
    try expectError(error.BadExl3Shape, project_rows.projectRowsI8SinglePass(s, x_g2, trellis_g2, suh_ok, svh_g2, 1));
    try expectError(error.BadExl3Shape, project_rows.projectRowsNax32(s, x_g2, trellis_g2, suh_ok, svh_g2, 1));
    try expectError(error.BadExl3Shape, project_rows.projectRowsNax32Prepared(s, x_g2, trellis_g2, suh_ok, svh_g2, 1));
    // Invalid nsplit and mismatched svh rejected up front by projectRowsI8.
    try expectError(error.BadExl3Shape, project_rows.projectRowsI8(s, x, trellis, suh_ok, svh_g2, 1));
    try expectError(error.BadExl3Shape, project_rows.projectRowsI8(s, x, trellis, suh_ok, svh_ok, 0));

    // 2. out_tiles == 0 rejected with BadExl3Shape (no div-by-zero in row32AutoNsplit).
    var trellis_zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(trellis_zero);
    try mlx.check(mlx.mlx_zeros(&trellis_zero, &[_]c_int{ 1, @intCast(in_dim / 16), 0, @intCast(rate_n) }, 4, .uint16, s));
    var svh_zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(svh_zero);
    try mlx.check(mlx.mlx_zeros(&svh_zero, &[_]c_int{ 1, 0 }, 2, .float16, s));
    try expectError(error.BadExl3Shape, project_rows.projectRowsI8(s, x, trellis_zero, suh_ok, svh_zero, null));
    try expectError(error.BadExl3Shape, project_rows.projectRowsI8SinglePass(s, x, trellis_zero, suh_ok, svh_zero, null));
    try expectError(error.BadExl3Shape, project_rows.projectRowsNax32(s, x, trellis_zero, suh_ok, svh_zero, null));
    try expectError(error.BadExl3Shape, project_rows.projectRowsNax32Prepared(s, x, trellis_zero, suh_ok, svh_zero, null));
    const slots_h = try alloc.alloc(u32, rows);
    defer alloc.free(slots_h);
    @memset(slots_h, 0);
    const slots_m = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots_m);
    var prep_ok = try kernels.prepareIndexedI8(s, x, suh_ok, slots_m);
    defer prep_ok.deinit();
    try expectError(error.BadExl3Shape, project_rows.projectRowsI8Prepared(s, prep_ok, trellis_zero, svh_zero, .bfloat16, null));

    // 3. Cooler stream call WITHOUT an outer `mlx.engine.enter(es)` scope: getRow32Slots must enter `host_side.enter(s)`
    // itself so the cached slots handle belongs to side 1 and frees cleanly on `side_cache.dropAll(1)`.
    const ref_arr = try projectRowsRef(s, x, trellis, suh_ok, svh_ok, 1, rows);
    defer _ = mlx.mlx_array_free(ref_arr);
    const want = try evalAsF32Slice(alloc, s, ref_arr);
    defer alloc.free(want);

    const x_u16 = try alloc.alloc(u16, rows * in_dim);
    defer alloc.free(x_u16);
    try mlx.check(mlx.mlx_array_eval(x));
    const x_src: [*]const u16 = @ptrCast(@alignCast(mlx.mlx_array_data_bfloat16(x).?));
    @memcpy(x_u16, x_src[0 .. rows * in_dim]);

    const was_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = was_eng;
    mlx.engine.enabled = true;
    const es = mlx.engine.stream();
    // Allocate Cooler inputs inside a temporary scope, then exit it so `host_side.making() == 0`.
    var trellis_e: mlx.mlx_array = .{};
    defer if (trellis_e.ctx != null) {
        _ = mlx.mlx_array_free(trellis_e);
    };
    var suh_e: mlx.mlx_array = .{};
    defer if (suh_e.ctx != null) {
        _ = mlx.mlx_array_free(suh_e);
    };
    var svh_e: mlx.mlx_array = .{};
    defer if (svh_e.ctx != null) {
        _ = mlx.mlx_array_free(svh_e);
    };
    var x_e: mlx.mlx_array = .{};
    defer if (x_e.ctx != null) {
        _ = mlx.mlx_array_free(x_e);
    };
    {
        const scope = mlx.engine.enter(es);
        defer scope.end();
        trellis_e = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16));
        suh_e = try host_side.made(mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16));
        svh_e = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16));
        x_e = try host_side.made(mlx.mlx_array_new_data(x_u16.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16));
    }
    try t.expectEqual(@as(u1, 0), host_side.making());
    side_cache.dropAll(1);
    defer side_cache.dropAll(1);
    const y_e = try project_rows.projectRowsI8(es, x_e, trellis_e, suh_e, svh_e, 1);
    defer _ = mlx.mlx_array_free(y_e);
    const got = try evalAsF32Slice(alloc, es, y_e);
    defer alloc.free(got);
    try expectRelRmse(want, got, 0.015);
}

test "exl3 int8 sorted gemm rejects zero rows or zero out_dim and Cooler NAX probes/window tables stay on engine side with mlx_at_rest" {
    try mlx.requireGpu();
    const t = std.testing;
    const alloc = t.allocator;
    const dec = exl3.Decode.tabled(.spec1, .w15);
    kernels.setDecodeParams(dec);
    const s = mlx.gpuStream();

    // 1. gemmSortedI8Into rejects n == 0 and out_dim == 0 with BadExl3Shape (preventing uint(0)-1 OOB in Metal).
    const rate_n: usize = 16; // n=16 (2 bpw)
    const in_dim: usize = 128;
    const zero_u32 = [_]u32{0};
    const one_u32 = [_]u32{1};
    const eids = mlx.mlx_array_new_data(&zero_u32, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eids);
    const starts = mlx.mlx_array_new_data(&zero_u32, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(starts);
    const nlives = mlx.mlx_array_new_data(&one_u32, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(nlives);
    const tab: kernels.WindowTable = .{ .starts = starts, .nlives = nlives, .nwin = 1 };

    const tr_ok_h = try alloc.alloc(u16, 1 * (in_dim / 16) * 8 * rate_n);
    defer alloc.free(tr_ok_h);
    @memset(tr_ok_h, 0);
    const tr_ok = mlx.mlx_array_new_data(tr_ok_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), 8, @intCast(rate_n) }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_ok);

    const xq_zero = mlx.mlx_array_new_data(null, &[_]c_int{ 0, @intCast(in_dim) }, 2, .int8);
    defer _ = mlx.mlx_array_free(xq_zero);
    const xs_zero = mlx.mlx_array_new_data(null, &[_]c_int{ 0, @intCast(in_dim / 128) }, 2, .float32);
    defer _ = mlx.mlx_array_free(xs_zero);
    try expectError(error.BadExl3Shape, kernels.innerGemmSortedTableOrderedI8(s, .{ .q = xq_zero, .scales = xs_zero }, tr_ok, eids, 32, true, tab, .pack));

    const xq_h = std.mem.zeroes([in_dim]i8);
    const xs_h = [_]f32{1.0};
    const xq_one = mlx.mlx_array_new_data(&xq_h, &[_]c_int{ 1, @intCast(in_dim) }, 2, .int8);
    defer _ = mlx.mlx_array_free(xq_one);
    const xs_one = mlx.mlx_array_new_data(&xs_h, &[_]c_int{ 1, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(xs_one);
    const tr_zero = mlx.mlx_array_new_data(null, &[_]c_int{ 1, @intCast(in_dim / 16), 0, @intCast(rate_n) }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_zero);
    try expectError(error.BadExl3Shape, kernels.innerGemmSortedTableOrderedI8(s, .{ .q = xq_one, .scales = xs_one }, tr_zero, eids, 32, true, tab, .pack));

    // 2. Cooler-stream NAX probe and window-table builders enter host_side.enter(es) themselves so calls without an
    // outer mlx.engine.enter(es) scope never touch MLX or fail under mlx_at_rest.
    const was_eng = mlx.engine.enabled;
    const was_rest = mlx.engine.mlx_at_rest.on.load(.acquire);
    defer {
        mlx.engine.mlx_at_rest.on.store(was_rest, .release);
        mlx.engine.enabled = was_eng;
    }
    mlx.engine.enabled = true;
    const es = mlx.engine.stream();
    var eids_e: mlx.mlx_array = .{};
    defer if (eids_e.ctx != null) {
        _ = mlx.mlx_array_free(eids_e);
    };
    {
        const scope = mlx.engine.enter(es);
        defer scope.end();
        const ev = [_]u32{ 0, 0, 1, 1 };
        eids_e = try host_side.made(mlx.mlx_array_new_data(&ev, &[_]c_int{4}, 1, .uint32));
    }
    const nax_on = kernels.gemmNaxOn();
    const off_scope = mlx.engine.makers(false);
    defer off_scope.end();
    try t.expectEqual(@as(u1, 0), host_side.making());
    mlx.engine.mlx_at_rest.on.store(true, .release);
    const breaks_before = mlx.rest_breaks.load(.acquire);

    const tab_aligned = try kernels.gemmWindowTable(es, eids_e, 4, 32, true);
    defer _ = mlx.mlx_array_free(tab_aligned.starts);
    defer _ = mlx.mlx_array_free(tab_aligned.nlives);
    try t.expect(mlx.engine.isOurs(tab_aligned.starts));
    try t.expect(mlx.engine.isOurs(tab_aligned.nlives));

    const tab_stride = try kernels.gemmWindowTable(es, eids_e, 4, 32, false);
    defer _ = mlx.mlx_array_free(tab_stride.starts);
    defer _ = mlx.mlx_array_free(tab_stride.nlives);
    try t.expect(mlx.engine.isOurs(tab_stride.starts));
    try t.expect(mlx.engine.isOurs(tab_stride.nlives));

    if (nax_on) {
        var taken = kernels.takeGemmNaxForTest(dec, .pack);
        defer taken.putBack();
        try kernels.prepareGemmNax(dec, .pack, es);
        try kernels.prepareGemmNaxI8(dec, .pack, es);
    }
    try t.expectEqual(breaks_before, mlx.rest_breaks.load(.acquire));
}

test "exl3 dense i8 fast: decode-once BM=32 BN=128 bit-exact inner and fused epilogue across dense and grouped shapes" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const s = mlx.gpuStream();
    const prev_dec = kernels.activeDecode();
    const prev_fast = kernels.dense_i8_fast_force;
    defer {
        kernels.setDecodeParams(prev_dec);
        kernels.dense_i8_fast_force = prev_fast;
    }
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    try dec.requireTable();
    if (!kernels.int8NaxServes(dec, .{ .n = 48 }, 128)) return error.SkipZigTest;

    var prng = std.Random.DefaultPrng.init(0x4a_d3_18_01);
    const rnd = prng.random();

    const Case = struct { groups: usize, rows: usize, in_dim: usize, out_dim: usize, n: u32 };
    const cases = [_]Case{
        // Dense DSv41 shapes (incl. L=4096, K=5120/1280/6144, N=5120/1280/25600)
        .{ .groups = 1, .rows = 4096, .in_dim = 1280, .out_dim = 5120, .n = 48 },
        .{ .groups = 1, .rows = 137, .in_dim = 5120, .out_dim = 1280, .n = 48 },
        .{ .groups = 1, .rows = 65, .in_dim = 6144, .out_dim = 256, .n = 48 },
        .{ .groups = 1, .rows = 33, .in_dim = 128, .out_dim = 25600, .n = 48 },
        // Grouped wo_a shapes (G=2, 4, 8)
        .{ .groups = 2, .rows = 67, .in_dim = 256, .out_dim = 256, .n = 48 },
        .{ .groups = 4, .rows = 129, .in_dim = 1024, .out_dim = 1024, .n = 48 },
        .{ .groups = 8, .rows = 35, .in_dim = 256, .out_dim = 256, .n = 48 },
        .{ .groups = 3, .rows = 1, .in_dim = 256, .out_dim = 128, .n = 48 },
        .{ .groups = 1, .rows = 96, .in_dim = 512, .out_dim = 384, .n = 48 },
    };

    for (cases) |c| {
        const it = c.in_dim / 16;
        const ot = c.out_dim / 16;
        const tr_h = try alloc.alloc(u16, c.groups * it * ot * c.n);
        defer alloc.free(tr_h);
        rnd.bytes(std.mem.sliceAsBytes(tr_h));
        const trellis = mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ @intCast(c.groups), @intCast(it), @intCast(ot), @intCast(c.n) }, 4, .uint16);
        defer _ = mlx.mlx_array_free(trellis);

        const suh_h = try alloc.alloc(u16, c.groups * c.in_dim);
        defer alloc.free(suh_h);
        for (suh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
        const suh = mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ @intCast(c.groups), @intCast(c.in_dim) }, 2, .float16);
        defer _ = mlx.mlx_array_free(suh);

        const svh_h = try alloc.alloc(u16, c.groups * c.out_dim);
        defer alloc.free(svh_h);
        for (svh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
        const svh = mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ @intCast(c.groups), @intCast(c.out_dim) }, 2, .float16);
        defer _ = mlx.mlx_array_free(svh);

        const total_rows = c.groups * c.rows;
        const ids = try alloc.alloc(u32, total_rows);
        defer alloc.free(ids);
        for (0..c.groups) |g| @memset(ids[g * c.rows .. (g + 1) * c.rows], @intCast(g));
        const slots = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(total_rows)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(slots);

        const xh = try alloc.alloc(u16, total_rows * c.in_dim);
        defer alloc.free(xh);
        for (xh, 0..) |*v, i| {
            // Row 1 of every group is tiny (< 2^-110 after H128) so `prepareIndexedI8` flags a negative
            // rescue scale: this drives the fast kernel's `neg_s` path, where the positive-scale rows of the
            // same 16-row fragment also go through the vector `nax_i8_deq`, bit-exact with the reference.
            const tiny = (i / c.in_dim) % c.rows == 1;
            const f: f32 = (rnd.float(f32) - 0.5) * 0.25 * (if (tiny) std.math.ldexp(@as(f32, 1), -120) else 1.0);
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        const x_raw = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(total_rows), @intCast(c.in_dim) }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(x_raw);

        var prep = try kernels.prepareIndexedI8(s, x_raw, suh, slots);
        defer prep.deinit();
        if (c.rows > 1) {
            try mlx.check(mlx.mlx_array_eval(prep.scales));
            const kb = c.in_dim / 128;
            const sc_host = (mlx.mlx_array_data_float32(prep.scales) orelse return error.Unreadable)[0 .. total_rows * kb];
            for (0..c.groups) |g| {
                for (0..kb) |b| {
                    try t.expect(sc_host[(g * c.rows + 1) * kb + b] < 0.0);
                    try t.expect(sc_host[(g * c.rows) * kb + b] > 0.0);
                }
            }
        }

        // 1. Enqueue unfused inner_ref, inner_fast, ref_fin, fused_contig (and fused_rm if grouped),
        //    then evaluate in ONE GPU sync instead of 4-5 serial syncs per case.
        kernels.dense_i8_fast_force = false;
        const inner_ref = try kernels.innerDenseNaxI8(s, prep, trellis);
        defer _ = mlx.mlx_array_free(inner_ref);

        kernels.dense_i8_fast_force = true;
        const inner_fast = try kernels.innerDenseNaxI8Fast(s, prep, trellis, null);
        defer _ = mlx.mlx_array_free(inner_fast);

        // 2. Fused f32 epilogue (contiguous + grouped side-by-side) vs baseline inner + finishIndexedAs.
        const ref_fin = try kernels.finishIndexedAs(s, inner_ref, svh, slots, .float32);
        defer _ = mlx.mlx_array_free(ref_fin);

        const fused_contig = try kernels.denseNaxI8FastFused(s, prep, trellis, svh, null, .float32, false);
        defer _ = mlx.mlx_array_free(fused_contig);

        var fused_rm: mlx.mlx_array = .{};
        if (c.groups > 1) {
            fused_rm = try kernels.denseNaxI8FastFused(s, prep, trellis, svh, null, .float32, true);
        }
        defer if (fused_rm.ctx != null) {
            _ = mlx.mlx_array_free(fused_rm);
        };

        const ev = if (c.groups > 1)
            mlx.mlx_vector_array_new_data(&.{ inner_ref, inner_fast, ref_fin, fused_contig, fused_rm }, 5)
        else
            mlx.mlx_vector_array_new_data(&.{ inner_ref, inner_fast, ref_fin, fused_contig }, 4);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        const n_el = total_rows * c.out_dim;
        const ref_u16 = (mlx.mlx_array_data_uint16(inner_ref) orelse return error.Unreadable)[0..n_el];
        const fast_u16 = (mlx.mlx_array_data_uint16(inner_fast) orelse return error.Unreadable)[0..n_el];
        try t.expectEqualSlices(u16, ref_u16, fast_u16);

        const ref_f32 = (mlx.mlx_array_data_float32(ref_fin) orelse return error.Unreadable)[0..n_el];
        const fused_f32 = (mlx.mlx_array_data_float32(fused_contig) orelse return error.Unreadable)[0..n_el];

        var max_diff: f32 = 0.0;
        for (ref_f32, fused_f32) |rv, fv| {
            try t.expect(std.math.isFinite(fv));
            const d = @abs(fv - rv);
            if (d > max_diff) max_diff = d;
        }
        try t.expect(max_diff <= 2e-2);

        if (c.groups > 1) {
            const rm_sh = mlx.getShape(fused_rm);
            try t.expectEqual(@as(c_int, @intCast(c.rows)), rm_sh[0]);
            try t.expectEqual(@as(c_int, @intCast(c.groups * c.out_dim)), rm_sh[1]);
            const rm_f32 = (mlx.mlx_array_data_float32(fused_rm) orelse return error.Unreadable)[0..n_el];
            for (0..c.groups) |g| {
                for (0..c.rows) |r| {
                    const src_off = (g * c.rows + r) * c.out_dim;
                    const dst_off = r * (c.groups * c.out_dim) + g * c.out_dim;
                    try t.expectEqualSlices(f32, fused_f32[src_off..][0..c.out_dim], rm_f32[dst_off..][0..c.out_dim]);
                }
            }
        }
    }
}

test "exl3 routed GEMM grid order: column tiles fastest only on a narrowing GEMM over a big window table, windows fastest otherwise or switched off" {
    const t = std.testing;
    defer {
        kernels.prefill_fast_override = null;
        kernels.shape_grid_override = null;
    }
    kernels.prefill_fast_override = true;
    kernels.shape_grid_override = true;
    try t.expect(!kernels.gemmGridYx(5120, 512, 1093, 32));
    try t.expect(!kernels.gemmGridYx(5120, 1152, 709, 64));
    try t.expect(kernels.gemmGridYx(5120, 512, 864, 32));
    try t.expect(kernels.gemmGridYx(5120, 512, 480, 64));
    try t.expect(kernels.gemmGridYx(512, 5120, 1093, 32));
    try t.expect(!kernels.gemmGridYx(5120, 512, 1, 32));
    kernels.shape_grid_override = false;
    try t.expect(kernels.gemmGridYx(5120, 512, 1093, 32));
    kernels.prefill_fast_override = false;
    try t.expect(!kernels.gemmGridYx(512, 5120, 1093, 32));
}

test "exl3 dense i8 fast: column slices OT_STRIDE/OT_LO, bf16/f16/f32 outputs, ROW_MAJOR_OUT, non-NAX fallback, and Cooler poison" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const prev_eng = mlx.engine.enabled;
    const prev_poison = mlx.engine.poison.byte;
    const prev_dec = kernels.activeDecode();
    const prev_fast = kernels.dense_i8_fast_force;
    defer {
        kernels.setDecodeParams(prev_dec);
        kernels.dense_i8_fast_force = prev_fast;
        mlx.engine.poison.byte = prev_poison;
        mlx.engine.enabled = prev_eng;
    }
    const dec = exl3.Decode.tabled(.spec1, .w15);
    kernels.setDecodeParams(dec);
    try dec.requireTable();
    if (!kernels.int8NaxServes(dec, .{ .n = 48 }, 128)) return error.SkipZigTest;

    // 1. Non-NAX fallback: device.forceMatrix(false) disables denseI8FastServes cleanly.
    {
        const no_nax = device.forceMatrix(false);
        defer no_nax.end();
        try t.expect(!kernels.denseI8FastServes(mlx.gpuStream()));
        try t.expect(!kernels.int8PrefillActive());
    }

    var prng = std.Random.DefaultPrng.init(0x7e57_d180);
    const rnd = prng.random();
    mlx.engine.enabled = true;
    mlx.engine.poison.byte = 0xFF;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    // 2. Column slice (`OT_STRIDE = 24` -> 384 cols; `OT_LO = 0, 1, 4, 8` including odd `ot_lo = 1`!)
    //    over odd rows = 1, 17, 31, 32, 33, 65 across bf16/f16/f32 outputs on Cooler engine with 0xFF poison.
    const in_dim: usize = 256;
    const full_out: usize = 384;
    const slice_out: usize = 128;
    const it = in_dim / 16;
    const full_ot = full_out / 16;
    const slice_ot = slice_out / 16;
    const n: u32 = 48;

    const tr_h = try alloc.alloc(u16, it * full_ot * n);
    defer alloc.free(tr_h);
    for (tr_h) |*v| v.* = rnd.int(u16);
    const trellis = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(it), @intCast(full_ot), @intCast(n) }, 4, .uint16));
    defer _ = mlx.mlx_array_free(trellis);

    const suh_h = try alloc.alloc(u16, in_dim);
    defer alloc.free(suh_h);
    for (suh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
    const suh = try host_side.made(mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(suh);

    const svh_h = try alloc.alloc(u16, slice_out);
    defer alloc.free(svh_h);
    for (svh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
    const svh = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ 1, @intCast(slice_out) }, 2, .float16));
    defer _ = mlx.mlx_array_free(svh);

    // Unaligned ot_lo (not multiple of 8 tiles = 128 cols) must be rejected consistently across all three entry points.
    {
        const bad_ids = [_]u32{0};
        const bad_slots = try host_side.made(mlx.mlx_array_new_data(&bad_ids, &[_]c_int{1}, 1, .uint32));
        defer _ = mlx.mlx_array_free(bad_slots);
        const bad_xh = try alloc.alloc(u16, in_dim);
        defer alloc.free(bad_xh);
        @memset(bad_xh, 0);
        const bad_x = try host_side.made(mlx.mlx_array_new_data(bad_xh.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(bad_x);
        var bad_prep = try kernels.prepareIndexedI8(es, bad_x, suh, bad_slots);
        defer bad_prep.deinit();
        for ([_]c_int{ 1, 4 }) |bad_lo| {
            const bad_view: kernels.TileView = .{ .it = @intCast(it), .it_lo = 0, .ot = @intCast(slice_ot), .ot_lo = bad_lo };
            try expectError(error.BadExl3Shape, kernels.innerDenseNaxI8OnTheFly(es, bad_prep, trellis, bad_view));
            try expectError(error.BadExl3Shape, kernels.innerDenseNaxI8Fast(es, bad_prep, trellis, bad_view));
            try expectError(error.BadExl3Shape, kernels.denseNaxI8FastFused(es, bad_prep, trellis, svh, bad_view, .bfloat16, false));
        }
    }

    for ([_]c_int{ 0, 8 }) |ot_lo| {
        const view: kernels.TileView = .{ .it = @intCast(it), .it_lo = 0, .ot = @intCast(slice_ot), .ot_lo = ot_lo };
        for ([_]usize{ 1, 17, 31, 32, 33, 65 }) |rows| {
            const ids = try alloc.alloc(u32, rows);
            defer alloc.free(ids);
            @memset(ids, 0);
            const slots = try host_side.made(mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32));
            defer _ = mlx.mlx_array_free(slots);

            const xh = try alloc.alloc(u16, rows * in_dim);
            defer alloc.free(xh);
            for (xh) |*v| {
                const f: f32 = (rnd.float(f32) - 0.5) * 0.5;
                v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
            }
            const x_raw = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(x_raw);

            var prep = try kernels.prepareIndexedI8(es, x_raw, suh, slots);
            defer prep.deinit();

            const inner_ref = try kernels.innerDenseNaxI8OnTheFly(es, prep, trellis, view);
            defer _ = mlx.mlx_array_free(inner_ref);
            const inner_fast = try kernels.innerDenseNaxI8Fast(es, prep, trellis, view);
            defer _ = mlx.mlx_array_free(inner_fast);
            try mlx.check(mlx.mlx_array_eval(inner_ref));
            try mlx.check(mlx.mlx_array_eval(inner_fast));
            const n_el = rows * slice_out;
            try t.expectEqualSlices(u16, (mlx.mlx_array_data_uint16(inner_ref) orelse return error.Unreadable)[0..n_el], (mlx.mlx_array_data_uint16(inner_fast) orelse return error.Unreadable)[0..n_el]);

            for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
                const fin_ref = try kernels.finishIndexedAs(es, inner_ref, svh, slots, dt);
                defer _ = mlx.mlx_array_free(fin_ref);
                const fin_got = try kernels.denseNaxI8FastFused(es, prep, trellis, svh, view, dt, false);
                defer _ = mlx.mlx_array_free(fin_got);
                try mlx.check(mlx.mlx_array_eval(fin_ref));
                try mlx.check(mlx.mlx_array_eval(fin_got));
                if (dt == .float32) {
                    try t.expectEqualSlices(u32, (mlx.mlx_array_data_uint32(fin_ref) orelse return error.Unreadable)[0..n_el], (mlx.mlx_array_data_uint32(fin_got) orelse return error.Unreadable)[0..n_el]);
                } else {
                    try t.expectEqualSlices(u16, (mlx.mlx_array_data_uint16(fin_ref) orelse return error.Unreadable)[0..n_el], (mlx.mlx_array_data_uint16(fin_got) orelse return error.Unreadable)[0..n_el]);
                }
            }
        }
    }

    // Multi-group ROW_MAJOR_OUT=true vs grouped finishIndexedAs + transpose/reshape across odd rows and dtypes.
    {
        const groups: usize = 3;
        const rows: usize = 35;
        const tr_g = try alloc.alloc(u16, groups * it * slice_ot * n);
        defer alloc.free(tr_g);
        for (tr_g) |*v| v.* = rnd.int(u16);
        const tre_g = try host_side.made(mlx.mlx_array_new_data(tr_g.ptr, &[_]c_int{ @intCast(groups), @intCast(it), @intCast(slice_ot), @intCast(n) }, 4, .uint16));
        defer _ = mlx.mlx_array_free(tre_g);
        const suh_g_h = try alloc.alloc(u16, groups * in_dim);
        defer alloc.free(suh_g_h);
        for (suh_g_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
        const suh_g = try host_side.made(mlx.mlx_array_new_data(suh_g_h.ptr, &[_]c_int{ @intCast(groups), @intCast(in_dim) }, 2, .float16));
        defer _ = mlx.mlx_array_free(suh_g);
        const svh_g_h = try alloc.alloc(u16, groups * slice_out);
        defer alloc.free(svh_g_h);
        for (svh_g_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
        const svh_g = try host_side.made(mlx.mlx_array_new_data(svh_g_h.ptr, &[_]c_int{ @intCast(groups), @intCast(slice_out) }, 2, .float16));
        defer _ = mlx.mlx_array_free(svh_g);
        const slots_g_h = try alloc.alloc(u32, groups * rows);
        defer alloc.free(slots_g_h);
        for (0..groups) |g| @memset(slots_g_h[g * rows .. (g + 1) * rows], @intCast(g));
        const slots_g = try host_side.made(mlx.mlx_array_new_data(slots_g_h.ptr, &[_]c_int{@intCast(groups * rows)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(slots_g);
        const xg_h = try alloc.alloc(u16, groups * rows * in_dim);
        defer alloc.free(xg_h);
        for (xg_h) |*v| {
            const f: f32 = (rnd.float(f32) - 0.5) * 0.5;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        const xg = try host_side.made(mlx.mlx_array_new_data(xg_h.ptr, &[_]c_int{ @intCast(groups * rows), @intCast(in_dim) }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(xg);
        var prep_g = try kernels.prepareIndexedI8(es, xg, suh_g, slots_g);
        defer prep_g.deinit();
        const inner_g = try kernels.innerDenseNaxI8OnTheFly(es, prep_g, tre_g, null);
        defer _ = mlx.mlx_array_free(inner_g);
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
            const fin_g = try kernels.finishIndexedAs(es, inner_g, svh_g, slots_g, dt);
            defer _ = mlx.mlx_array_free(fin_g);
            const rm = try kernels.denseNaxI8FastFused(es, prep_g, tre_g, svh_g, null, dt, true);
            defer _ = mlx.mlx_array_free(rm);
            try mlx.check(mlx.mlx_array_eval(fin_g));
            try mlx.check(mlx.mlx_array_eval(rm));
            const sh = mlx.getShape(rm);
            try t.expectEqual(@as(c_int, @intCast(rows)), sh[0]);
            try t.expectEqual(@as(c_int, @intCast(groups * slice_out)), sh[1]);
            for (0..rows) |r| {
                for (0..groups) |g| {
                    const src_off = (g * rows + r) * slice_out;
                    const dst_off = r * groups * slice_out + g * slice_out;
                    if (dt == .float32) {
                        const s32 = (mlx.mlx_array_data_uint32(fin_g) orelse return error.Unreadable)[src_off .. src_off + slice_out];
                        const d32 = (mlx.mlx_array_data_uint32(rm) orelse return error.Unreadable)[dst_off .. dst_off + slice_out];
                        try t.expectEqualSlices(u32, s32, d32);
                    } else {
                        const s16 = (mlx.mlx_array_data_uint16(fin_g) orelse return error.Unreadable)[src_off .. src_off + slice_out];
                        const d16 = (mlx.mlx_array_data_uint16(rm) orelse return error.Unreadable)[dst_off .. dst_off + slice_out];
                        try t.expectEqualSlices(u16, s16, d16);
                    }
                }
            }
        }
    }
}

test "exl3 moe_i8_bn64: multi-expert window runs with inactive SGs, KB=1..3, tile_view, yx grid, and poison match BN=32 bit-exact" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const moe_i8_bn64 = @import("moe_i8_bn64.zig");
    const prev_eng = mlx.engine.enabled;
    const prev_poison = mlx.engine.poison.byte;
    const prev_dec = kernels.activeDecode();
    defer {
        kernels.setDecodeParams(prev_dec);
        mlx.engine.poison.byte = prev_poison;
        mlx.engine.enabled = prev_eng;
    }
    const dec = exl3.Decode.tabled(.spec1, .w15);
    kernels.setDecodeParams(dec);
    try dec.requireTable();
    if (!kernels.int8NaxServes(dec, .{ .n = 48 }, 128)) return error.SkipZigTest;

    mlx.engine.enabled = true;
    mlx.engine.poison.byte = 0xFF;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    var prng = std.Random.DefaultPrng.init(0x7e57_b640);
    const rnd = prng.random();
    const nexp: usize = 5;
    const n: u32 = 48;
    // Test KB=1 (128), KB=2 (256), KB=3 (384, exercises double-buffer wrap kb=0->1->2) with multi-expert runs in one window!
    for ([_]usize{ 128, 256, 384 }) |in_dim| {
        const out_dim: usize = 256; // 4 BN=64 column TGs
        const it = in_dim / 16;
        const ot = out_dim / 16;
        // Pair-major (tile_major) layout: [nexp, it, ot, n] words where each opair has it*2 tiles
        const tr_h = try alloc.alloc(u16, nexp * it * ot * n);
        defer alloc.free(tr_h);
        for (tr_h) |*v| v.* = rnd.int(u16);
        const trellis = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ @intCast(nexp), @intCast(it), @intCast(ot), @intCast(n) }, 4, .uint16));
        defer _ = mlx.mlx_array_free(trellis);

        // Craft 2 windows (so yx can activate when nwin > 1):
        // Window 0: 3 experts packed in one win=64 window: eid=0 (1 row -> 3 inactive SGs), eid=1 (17 rows -> 2 active, 2 inactive), eid=2 (5 rows -> 1 active, 3 inactive), total 23 rows.
        // Window 1: 2 experts: eid=3 (49 rows -> 4 active SGs, tail 1 row on SG3), eid=4 (15 rows -> 1 active), total 64 rows.
        const total_rows: usize = 23 + 64;
        var eids_h: [total_rows]u32 = undefined;
        @memset(eids_h[0..1], 0);
        @memset(eids_h[1..18], 1);
        @memset(eids_h[18..23], 2);
        @memset(eids_h[23..72], 3);
        @memset(eids_h[72..87], 4);
        const eids = try host_side.made(mlx.mlx_array_new_data(&eids_h, &[_]c_int{@intCast(total_rows)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(eids);

        const starts_h = [_]u32{ 0, 23 };
        const nlives_h = [_]u32{ 23, 64 };
        const starts = try host_side.made(mlx.mlx_array_new_data(&starts_h, &[_]c_int{2}, 1, .uint32));
        defer _ = mlx.mlx_array_free(starts);
        const nlives = try host_side.made(mlx.mlx_array_new_data(&nlives_h, &[_]c_int{2}, 1, .uint32));
        defer _ = mlx.mlx_array_free(nlives);
        const tab: kernels.WindowTable = .{ .starts = starts, .nlives = nlives, .nwin = 2 };

        const suh_h = try alloc.alloc(u16, nexp * in_dim);
        defer alloc.free(suh_h);
        for (suh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
        const suh = try host_side.made(mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ @intCast(nexp), @intCast(in_dim) }, 2, .float16));
        defer _ = mlx.mlx_array_free(suh);

        const xh = try alloc.alloc(u16, total_rows * in_dim);
        defer alloc.free(xh);
        for (xh) |*v| {
            const f: f32 = (rnd.float(f32) - 0.5) * 0.5;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        const x_raw = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(total_rows), @intCast(in_dim) }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(x_raw);

        var prep = try kernels.prepareIndexedI8(es, x_raw, suh, eids);
        defer prep.deinit();

        const tiles: kernels.TileView = .{ .it = @intCast(it), .ot = @intCast(ot) };
        const ref = try kernels.residentGemmSorted(es, prep.q, prep.scales, trellis, eids, 64, tab, .tile_major, tiles, null);
        defer _ = mlx.mlx_array_free(ref);
        const got = try moe_i8_bn64.gemmSorted(es, prep.q, prep.scales, trellis, eids, 64, tab, tiles, null);
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(ref));
        try mlx.check(mlx.mlx_array_eval(got));
        const n_el = total_rows * out_dim;
        try t.expectEqualSlices(u16, (mlx.mlx_array_data_uint16(ref) orelse return error.Unreadable)[0..n_el], (mlx.mlx_array_data_uint16(got) orelse return error.Unreadable)[0..n_el]);
    }
}

test "exl3 uniform verify: serial bytes through 16, Cooler INT8 and FP16 NAX at 17..64 and SIMD fallback" {
    try @import("rate_groups_test.zig").checkWideVerify(false);
}

test "exl3 moe_i8_bn128 sparse routing, resident bounds and grid" {
    const bn = @import("moe_i8_bn128.zig");
    const t = std.testing;
    try t.expect(bn.preferFor(64, 512, 10, .pack));
    try t.expect(bn.preferFor(64, 256, 8, .pack));
    try t.expect(bn.preferFor(17, 34, 4, .tile_major));
    try t.expect(!bn.preferFor(17, 33, 4, .tile_major));
    try t.expect(!bn.preferFor(64, 127, 8, .pack));
    try t.expect(!bn.preferFor(65, 512, 10, .pack));
    try t.expect(!bn.preferFor(16, 512, 10, .pack));
    const view: kernels.TileView = .{ .it = 32, .ot = 40, .it_lo = 8, .ot_lo = 8 };
    try t.expect(view.fits(40, 48));
    try t.expect(!view.fits(39, 48));
    try t.expect(!view.fits(40, 47));
    const matrix = device.forceMatrix(true);
    defer matrix.end();
    const failed = kernels.gemm_nax_failed;
    defer kernels.gemm_nax_failed = failed;
    kernels.gemm_nax_failed = false;
    try t.expect(bn.serves(view, .pack));
    try t.expect(bn.serves(view, .tile_major));
    try t.expect(!bn.serves(.{ .it = 8, .ot = 8, .ot_lo = 1 }, .tile_major));
    try t.expect(!bn.serves(.{ .it = 8, .ot = 4 }, .pack));
    try t.expectEqual([2]c_int{ 640, 11 }, try bn.grid(640, 11, false));
    try t.expectEqual([2]c_int{ 1408, 5 }, try bn.grid(640, 11, true));
    try expectError(error.BadExl3Shape, bn.grid(640, std.math.maxInt(c_int), true));
}

test "exl3 moe_i8_bn128 matches BN32 on sliced pack and pair-major runs of 1 7 16 17 33 48" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const t = std.testing;
    const prev_eng = mlx.engine.enabled;
    const prev_dec = kernels.activeDecode();
    const prev_grid = kernels.prefill_fast_override;
    defer {
        kernels.prefill_fast_override = prev_grid;
        kernels.setDecodeParams(prev_dec);
        mlx.engine.enabled = prev_eng;
    }
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = host_side.enter(s);
    defer scope.end();
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    if (!kernels.int8NaxServes(dec, .{ .n = 64 }, 256)) return error.SkipZigTest;

    const rows = 122;
    var ids: [rows]u32 = undefined;
    var at: usize = 0;
    for ([_]usize{ 1, 7, 16, 17, 33, 48 }, 0..) |len, eid| {
        @memset(ids[at..][0..len], @intCast(eid));
        at += len;
    }
    const eids = try host_side.made(mlx.mlx_array_new_data(&ids, &[_]c_int{rows}, 1, .uint32));
    defer _ = mlx.mlx_array_free(eids);
    const starts = try host_side.made(mlx.mlx_array_new_data(&[_]u32{ 0, 41, 74 }, &[_]c_int{3}, 1, .uint32));
    defer _ = mlx.mlx_array_free(starts);
    const nlives = try host_side.made(mlx.mlx_array_new_data(&[_]u32{ 41, 33, 48 }, &[_]c_int{3}, 1, .uint32));
    defer _ = mlx.mlx_array_free(nlives);
    var prng = std.Random.DefaultPrng.init(0xb128);
    const rnd = prng.random();
    const words = try t.allocator.alloc(u16, 6 * 24 * 24 * 64);
    defer t.allocator.free(words);
    rnd.bytes(std.mem.sliceAsBytes(words));
    const trellis = try host_side.made(mlx.mlx_array_new_data(words.ptr, &[_]c_int{ 6, 24, 24, 64 }, 4, .uint16));
    defer _ = mlx.mlx_array_free(trellis);
    var q: [rows * 256]i8 = undefined;
    rnd.bytes(std.mem.asBytes(&q));
    const x = try host_side.made(mlx.mlx_array_new_data(&q, &[_]c_int{ rows, 256 }, 2, .int8));
    defer _ = mlx.mlx_array_free(x);
    var scales: [rows * 2]f32 = undefined;
    for (&scales, 0..) |*v, i| v.* = if (i % 3 == 0) -0x1p54 else 0x1p-9;
    const xs = try host_side.made(mlx.mlx_array_new_data(&scales, &[_]c_int{ rows, 2 }, 2, .float32));
    defer _ = mlx.mlx_array_free(xs);
    const tiles: kernels.TileView = .{ .it = 16, .ot = 16, .it_lo = 8, .ot_lo = 8 };
    for ([_]kernels.TileOrder{ .pack, .tile_major }) |order| {
        var tab: kernels.WindowTable = .{ .starts = starts, .nlives = nlives, .nwin = 3 };
        const ref = try kernels.residentGemmSorted(s, x, xs, trellis, eids, 64, tab, order, tiles, null);
        defer _ = mlx.mlx_array_free(ref);
        tab.sparse_verify = true;
        for ([_]bool{ false, true }) |yx| {
            kernels.prefill_fast_override = yx;
            const before = @import("moe_i8_bn128.zig").calls;
            const got = try kernels.residentGemmSorted(s, x, xs, trellis, eids, 64, tab, order, tiles, null);
            defer _ = mlx.mlx_array_free(got);
            try t.expectEqual(before + 1, @import("moe_i8_bn128.zig").calls);
            try t.expectEqualSlices(u8, try reduceOutBytes(ref), try reduceOutBytes(got));
        }
    }
}

test "exl3 moe_i8_bm32 and moe_i8_bn64: serves bounds, pair-major ot_lo guard, and grid dimensions" {
    const bm32 = @import("moe_i8_bm32.zig");
    const bn64 = @import("moe_i8_bn64.zig");
    const t = std.testing;
    const matrix = device.forceMatrix(true);
    defer matrix.end();
    const failed = kernels.gemm_nax_failed;
    defer kernels.gemm_nax_failed = failed;
    kernels.gemm_nax_failed = false;

    const ok_view: kernels.TileView = .{ .it = 16, .ot = 12, .it_lo = 8, .ot_lo = 4 };
    try t.expect(bm32.serves(ok_view, .pack));
    try t.expect(bm32.serves(ok_view, .tile_major));
    try t.expect(bn64.serves(ok_view, .pack));
    try t.expect(bn64.serves(ok_view, .tile_major));

    // Odd ot_lo rejected in pair-major, accepted in pack; non-multiple-of-4 ot rejected in both.
    try t.expect(bm32.serves(.{ .it = 8, .ot = 8, .ot_lo = 1 }, .pack));
    try t.expect(!bm32.serves(.{ .it = 8, .ot = 8, .ot_lo = 1 }, .tile_major));
    try t.expect(bn64.serves(.{ .it = 8, .ot = 8, .ot_lo = 1 }, .pack));
    try t.expect(!bn64.serves(.{ .it = 8, .ot = 8, .ot_lo = 1 }, .tile_major));
    try t.expect(!bm32.serves(.{ .it = 8, .ot = 6 }, .pack));
    try t.expect(!bn64.serves(.{ .it = 8, .ot = 6 }, .pack));

    // Grid dimensions: bm32 = 4 SGs (128 threads), bn64 = 8 SGs (256 threads), both BN=64.
    try t.expectEqual([2]c_int{ 640, 11 }, try bm32.grid(320, 11, false));
    try t.expectEqual([2]c_int{ 1408, 5 }, try bm32.grid(320, 11, true));
    try t.expectEqual([2]c_int{ 1280, 11 }, try bn64.grid(320, 11, false));
    try t.expectEqual([2]c_int{ 2816, 5 }, try bn64.grid(320, 11, true));
    try expectError(error.BadExl3Shape, bm32.grid(96, 1, false));
    try expectError(error.BadExl3Shape, bn64.grid(96, 1, false));
}

test "exl3 PAIR1 NAX 3-tier parity: BM=16 BN=128, BM=32 BN=64, 8-SG 64x64, and BN=32 match exact host reference and each other across M=1..128, odd K/N, tile slices, negative scales, pack/tile_major, and PAIR1 rates 1.5..4.0 bpw" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const bm32 = @import("moe_i8_bm32.zig");
    const bn64 = @import("moe_i8_bn64.zig");
    const bn128 = @import("moe_i8_bn128.zig");
    const prev_eng = mlx.engine.enabled;
    const prev_poison = mlx.engine.poison.byte;
    const prev_dec = kernels.activeDecode();
    const prev_fast = kernels.prefill_fast_override;
    defer {
        kernels.prefill_fast_override = prev_fast;
        kernels.setDecodeParams(prev_dec);
        mlx.engine.poison.byte = prev_poison;
        mlx.engine.enabled = prev_eng;
    }
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);

    // Every one of the 21 PAIR1 rates (1.500..4.000 bpw) must resolve valid pair1Pair + int8WeightScale.
    var r_n: u32 = 24;
    while (r_n <= 64) : (r_n += 2) {
        try t.expect(exl3.pair1Pair(.{ .n = r_n }) != null);
        try t.expect(exl3.int8WeightScale(dec, .{ .n = r_n }) != null);
    }

    mlx.engine.enabled = true;
    mlx.engine.poison.byte = 0xFF;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    // Part A: Exact host FP32 reference parity across M = 1, 4, 5, 7, 8, 16, 17, 31, 32, 33, 64, 65, 96, 128
    // and multiple PAIR1 rates (1.5, 1.75, 2.0, 2.5, 2.75, 3.0, 3.5, 4.0 bpw), odd K=384 (KB=3) & N=256.
    const test_rates = [_]u32{ 24, 28, 32, 40, 44, 48, 56, 64 };
    const test_ms = [_]usize{ 1, 4, 5, 7, 8, 16, 17, 31, 32, 33, 64, 65, 96, 128 };
    var prng = std.Random.DefaultPrng.init(0x9a12_1a00);
    const rnd = prng.random();

    for (test_rates, 0..) |rate_n, ri| {
        const rate: exl3.Rate = .{ .n = rate_n };
        const wscale = exl3.int8WeightScale(dec, rate) orelse return error.TestUnexpectedResult;
        const in_dim: usize = if (ri % 3 == 0) 128 else if (ri % 3 == 1) 256 else 384;
        const out_dim: usize = if (ri % 2 == 0) 128 else 256;
        const it = in_dim / 16;
        const ot = out_dim / 16;
        const kb = in_dim / 128;
        const e_hw = it * ot * rate_n;

        const tr_pack = try alloc.alloc(u16, e_hw);
        defer alloc.free(tr_pack);
        rnd.bytes(std.mem.sliceAsBytes(tr_pack));
        const tr_pm = try alloc.alloc(u16, e_hw);
        defer alloc.free(tr_pm);
        for (0..it) |tk| {
            for (0..ot) |oj| {
                const pm_idx = (((oj >> 1) * it + tk) << 1) + (oj & 1);
                @memcpy(tr_pm[pm_idx * rate_n ..][0..rate_n], tr_pack[(tk * ot + oj) * rate_n ..][0..rate_n]);
            }
        }
        const t_pack = try host_side.made(mlx.mlx_array_new_data(tr_pack.ptr, &[_]c_int{ 1, @intCast(it), @intCast(ot), @intCast(rate_n) }, 4, .uint16));
        defer _ = mlx.mlx_array_free(t_pack);
        const t_pm = try host_side.made(mlx.mlx_array_new_data(tr_pm.ptr, &[_]c_int{ 1, @intCast(it), @intCast(ot), @intCast(rate_n) }, 4, .uint16));
        defer _ = mlx.mlx_array_free(t_pm);

        // Decode the trellis and quantize to i8 ONCE per rate (shared across both m_rows in m_pair).
        const w_inner = try alloc.alloc(u16, in_dim * out_dim);
        defer alloc.free(w_inner);
        exl3.reconstructInner(tr_pack, in_dim, out_dim, rate, dec, w_inner);
        const inv_sw_h: f16 = @bitCast(wscale.inv_sw_h_bits);
        const w_i8 = try alloc.alloc(i8, in_dim * out_dim);
        defer alloc.free(w_i8);
        for (w_inner, 0..) |wb, idx| {
            const wf: f16 = @as(f16, @bitCast(wb)) * @as(f16, 1.0 / 4096.0);
            const qh: f16 = @mulAdd(f16, wf, inv_sw_h, @as(f16, 0.375));
            w_i8[idx] = @bitCast(@as(u8, @truncate(@as(u16, @bitCast(qh)))));
        }

        // Pick two representative M values per rate so all 14 M values and all 8 rates are exercised quickly.
        const m_pair = [_]usize{ test_ms[(ri * 2) % test_ms.len], test_ms[(ri * 2 + 1) % test_ms.len] };
        for (m_pair) |m_rows| {
            const x_h = try alloc.alloc(i8, m_rows * in_dim);
            defer alloc.free(x_h);
            for (x_h) |*v| v.* = @intCast(rnd.intRangeAtMost(i32, -64, 64));
            const xs_h = try alloc.alloc(f32, m_rows * kb);
            defer alloc.free(xs_h);
            for (xs_h, 0..) |*v, i| v.* = if (i % 7 == 0) -0x1p54 else (0.002 + rnd.float(f32) * 0.008);
            const eids_h = try alloc.alloc(u32, m_rows);
            defer alloc.free(eids_h);
            @memset(eids_h, 0);

            const nwin: usize = (m_rows + 63) / 64;
            var starts_h: [2]u32 = .{ 0, 64 };
            var nlives_h: [2]u32 = .{ @intCast(@min(m_rows, 64)), @intCast(if (m_rows > 64) m_rows - 64 else 0) };

            const x_arr = try host_side.made(mlx.mlx_array_new_data(x_h.ptr, &[_]c_int{ @intCast(m_rows), @intCast(in_dim) }, 2, .int8));
            defer _ = mlx.mlx_array_free(x_arr);
            const xs_arr = try host_side.made(mlx.mlx_array_new_data(xs_h.ptr, &[_]c_int{ @intCast(m_rows), @intCast(kb) }, 2, .float32));
            defer _ = mlx.mlx_array_free(xs_arr);
            const eids_arr = try host_side.made(mlx.mlx_array_new_data(eids_h.ptr, &[_]c_int{@intCast(m_rows)}, 1, .uint32));
            defer _ = mlx.mlx_array_free(eids_arr);
            const st_arr = try host_side.made(mlx.mlx_array_new_data(&starts_h, &[_]c_int{@intCast(nwin)}, 1, .uint32));
            defer _ = mlx.mlx_array_free(st_arr);
            const nl_arr = try host_side.made(mlx.mlx_array_new_data(&nlives_h, &[_]c_int{@intCast(nwin)}, 1, .uint32));
            defer _ = mlx.mlx_array_free(nl_arr);

            const ref_host = try alloc.alloc(u16, m_rows * out_dim);
            defer alloc.free(ref_host);
            for (0..m_rows) |r| {
                for (0..out_dim) |o| {
                    var fsum: f32 = 0.0;
                    for (0..kb) |bi| {
                        var acc: i32 = 0;
                        for (0..128) |kk| {
                            const k_idx = bi * 128 + kk;
                            acc += @as(i32, x_h[r * in_dim + k_idx]) * @as(i32, w_i8[k_idx * out_dim + o]);
                        }
                        const sc = xs_h[r * kb + bi];
                        if (sc < 0.0) {
                            fsum += std.math.ldexp(@as(f32, @floatFromInt(acc)) * (-sc), -64);
                        } else {
                            fsum = @mulAdd(f32, @floatFromInt(acc), sc, fsum);
                        }
                    }
                    const fh: f16 = @floatCast(fsum * wscale.sw_f32);
                    ref_host[r * out_dim + o] = @bitCast(fh);
                }
            }

            const tiles: kernels.TileView = .{ .it = @intCast(it), .ot = @intCast(ot) };
            for ([_]struct { order: kernels.TileOrder, tr: mlx.mlx_array }{
                .{ .order = .pack, .tr = t_pack },
                .{ .order = .tile_major, .tr = t_pm },
            }) |lay| {
                const base_tab: kernels.WindowTable = .{ .starts = st_arr, .nlives = nl_arr, .nwin = @intCast(nwin) };
                const y_bn32 = try kernels.residentGemmSorted(s, x_arr, xs_arr, lay.tr, eids_arr, 64, base_tab, lay.order, tiles, null);
                defer _ = mlx.mlx_array_free(y_bn32);

                var tab16 = base_tab;
                tab16.moe_i8_schedule = .bm16_bn128;
                const c16 = bn128.calls;
                const y16 = try kernels.residentGemmSorted(s, x_arr, xs_arr, lay.tr, eids_arr, 64, tab16, lay.order, tiles, null);
                defer _ = mlx.mlx_array_free(y16);
                try t.expectEqual(c16 + 1, bn128.calls);

                var tab32 = base_tab;
                tab32.moe_i8_schedule = .bm32_bn64;
                const c32 = bm32.calls;
                const y32 = try kernels.residentGemmSorted(s, x_arr, xs_arr, lay.tr, eids_arr, 64, tab32, lay.order, tiles, null);
                defer _ = mlx.mlx_array_free(y32);
                try t.expectEqual(c32 + 1, bm32.calls);

                var tab64 = base_tab;
                tab64.moe_i8_schedule = .bm64_bn64_8sg;
                const c64 = bn64.calls;
                const y64 = try kernels.residentGemmSorted(s, x_arr, xs_arr, lay.tr, eids_arr, 64, tab64, lay.order, tiles, null);
                defer _ = mlx.mlx_array_free(y64);
                try t.expectEqual(c64 + 1, bn64.calls);

                // Evaluate all 4 schedules in ONE GPU sync.
                const ev = mlx.mlx_vector_array_new_data(&.{ y_bn32, y16, y32, y64 }, 4);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));

                const bytes_bn32 = try reduceOutBytes(y_bn32);
                const got_u16 = std.mem.bytesAsSlice(u16, bytes_bn32);
                for (ref_host, got_u16) |want_b, got_b| {
                    const wf: f32 = @floatCast(@as(f16, @bitCast(want_b)));
                    const gf: f32 = @floatCast(@as(f16, @bitCast(got_b)));
                    try t.expect(std.math.isFinite(gf));
                    try t.expect(@abs(gf - wf) <= @max(@as(f32, 2e-2), @abs(wf) * 2e-2));
                }

                // All 3 upgraded NAX schedules MUST match BN=32 bit-exact (byte-for-byte)!
                try t.expectEqualSlices(u8, bytes_bn32, try reduceOutBytes(y16));
                try t.expectEqualSlices(u8, bytes_bn32, try reduceOutBytes(y32));
                try t.expectEqualSlices(u8, bytes_bn32, try reduceOutBytes(y64));
            }
        }
    }

    // Part B: Multi-expert runs + resident tile slices (it_lo=8, ot_lo=4) + grid_yx={false, true} across all 3 schedules!
    const nexp: usize = 6;
    const run_lens = [_]usize{ 1, 5, 17, 33, 64, 8 }; // sum = 128 across 3 windows: [23, 33, 72->split 64+8]
    const total_rows: usize = 1 + 5 + 17 + 33 + 64 + 8;
    var ids_m: [total_rows]u32 = undefined;
    var pos: usize = 0;
    for (run_lens, 0..) |len, eid| {
        @memset(ids_m[pos..][0..len], @intCast(eid));
        pos += len;
    }
    const eids_m = try host_side.made(mlx.mlx_array_new_data(&ids_m, &[_]c_int{@intCast(total_rows)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(eids_m);
    const st_m = try host_side.made(mlx.mlx_array_new_data(&[_]u32{ 0, 23, 56, 120 }, &[_]c_int{4}, 1, .uint32));
    defer _ = mlx.mlx_array_free(st_m);
    const nl_m = try host_side.made(mlx.mlx_array_new_data(&[_]u32{ 23, 33, 64, 8 }, &[_]c_int{4}, 1, .uint32));
    defer _ = mlx.mlx_array_free(nl_m);

    const slice_n: u32 = 40;
    const words_m = try alloc.alloc(u16, nexp * 24 * 24 * slice_n);
    defer alloc.free(words_m);
    rnd.bytes(std.mem.sliceAsBytes(words_m));
    const tr_m = try host_side.made(mlx.mlx_array_new_data(words_m.ptr, &[_]c_int{ @intCast(nexp), 24, 24, @intCast(slice_n) }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr_m);
    var q_m: [total_rows * 256]i8 = undefined;
    rnd.bytes(std.mem.asBytes(&q_m));
    const x_m = try host_side.made(mlx.mlx_array_new_data(&q_m, &[_]c_int{ @intCast(total_rows), 256 }, 2, .int8));
    defer _ = mlx.mlx_array_free(x_m);
    var sc_m: [total_rows * 2]f32 = undefined;
    for (&sc_m, 0..) |*v, i| v.* = if (i % 5 == 0) -0x1p54 else 0x1p-9;
    const xs_m = try host_side.made(mlx.mlx_array_new_data(&sc_m, &[_]c_int{ @intCast(total_rows), 2 }, 2, .float32));
    defer _ = mlx.mlx_array_free(xs_m);

    const view_slice: kernels.TileView = .{ .it = 16, .ot = 16, .it_lo = 8, .ot_lo = 8 };
    for ([_]kernels.TileOrder{ .pack, .tile_major }) |order| {
        const ref_tab: kernels.WindowTable = .{ .starts = st_m, .nlives = nl_m, .nwin = 4 };
        const ref = try kernels.residentGemmSorted(s, x_m, xs_m, tr_m, eids_m, 64, ref_tab, order, view_slice, null);
        defer _ = mlx.mlx_array_free(ref);
        const ref_bytes = try reduceOutBytes(ref);

        for ([_]bool{ false, true }) |yx| {
            kernels.prefill_fast_override = yx;
            for ([_]@import("policy.zig").MoeI8Schedule{ .bm16_bn128, .bm32_bn64, .bm64_bn64_8sg }) |sched| {
                var tab = ref_tab;
                tab.moe_i8_schedule = sched;
                const got = try kernels.residentGemmSorted(s, x_m, xs_m, tr_m, eids_m, 64, tab, order, view_slice, null);
                defer _ = mlx.mlx_array_free(got);
                try t.expectEqualSlices(u8, ref_bytes, try reduceOutBytes(got));
            }
        }
    }
}

test "exl3 PAIR1 prepared GEMV keeps adjacent half sums and paired float FMAs" {
    const header = comptime kernel_src.codebookHelpers(.pair1, .w16);
    try std.testing.expect(std.mem.indexOf(u8, header, "return h.xz + h.yw;") != null);
    for ([_][]const u8{
        src_fused.PAIR_GEMV_PREPARED_SOURCE,
        src_fused.DOWN_PREPARED_SOURCE,
        try src_fused.pairPreparedGroupedText(2),
        try src_fused.pairPreparedGroupedTextFor(2, true),
        try src_fused.downPreparedGroupedText(2),
    }) |source| {
        try std.testing.expect(std.mem.indexOf(u8, source, "const float2 sum = fma(x, w, float2(") != null);
    }
}

test "splithunt: kernels_source_f16 nax_i8_store16 must guard 4-col vector tail at ODIM=65 (sibling of #1111)" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    // Run nax_i8_store16 from src/exl3/kernels_source_f16.zig (used by GEMM_NAX_I8_DENSE_SOURCE via nax_i8_store32)
    // with obase=64, odim=65 into an output buffer padded with canary values at cols 65..67.
    const body =
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\const short2 origin = nax_origin(lane);
        \\float acc[16];
        \\for (uint i = 0u; i < 16u; i++) acc[i] = 1.0f;
        \\// Pre-fill row 0..15 with sentinel 7.0f in cols 64..67 (16 * 68 buffer, odim passed as 65).
        \\if (lane == 0u) {
        \\  for (uint r = 0u; r < 16u; r++) {
        \\    for (uint c = 0u; c < 68u; c++) y[r * 68u + c] = half(7.0f);
        \\  }
        \\}
        \\simdgroup_barrier(mem_flags::mem_device);
        \\// Call nax_i8_store16 on row 0 with odim=65, obase=64: must write col 64 ONLY and NEVER clobber cols 65..67!
        \\nax_i8_store16(acc, y, 0u, 65u, 64u, origin, 1u, 1.0f);
    ;
    const header = comptime kernel_src.codebookHelpers(.pair1, .w16) ++ src_f16.GEMM_NAX_FRAGS;
    const ins = [_][*:0]const u8{"dummy"};
    const outs = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new("splithunt_nax_i8_store16_f16_tail", in_vec, out_vec, body, header, true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);

    var dummy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dummy);
    try mlx.check(mlx.mlx_zeros(&dummy, &.{1}, 1, .float32, s));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ 16, 68 }, 2, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    const iv = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{dummy}, 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    var out_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_f32);
    try mlx.check(mlx.mlx_astype(&out_f32, out, .float32, s));
    try mlx.check(mlx.mlx_array_eval(out_f32));
    const data = mlx.mlx_array_data_float32(out_f32) orelse return error.Unreadable;
    // Col 64 must be written (1.0), and cols 65..67 (OOB beyond odim=65) must retain sentinel 7.0!
    try t.expectEqual(@as(f32, 1.0), data[64]);
    try t.expectEqual(@as(f32, 7.0), data[65]);
    try t.expectEqual(@as(f32, 7.0), data[66]);
    try t.expectEqual(@as(f32, 7.0), data[67]);
}

test "splithunt2: GEMM_NAX_I8_SOURCE must write ODIM%4!=0 remainder columns instead of silently skipping them" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    // GEMM_NAX_I8_SOURCE (kernels_source_i8.zig:118-125) guards `uint(ODIM) - col >= 4u` and
    // `uint(ODIM) - (col + 16u) >= 4u` with NO scalar tail fallback (unlike nax_i8_store16 & nax_store).
    // With foldResidentGemm (OT_STRIDE=2, OT_LO=0) and ODIM=17, col 16 is valid (< 17) with tail=1 < 4,
    // so GEMM_NAX_I8_SOURCE leaves col 16 untouched (stale canary 7.0 instead of the computed dot product)!
    const src_i8 = @import("kernels_source_i8.zig");
    const folded = comptime src_f16.foldResidentGemm(src_i8.GEMM_NAX_I8_SOURCE, false);
    const body =
        \\if (thread_index_in_threadgroup == 0u && threadgroup_position_in_grid.x == 0u && threadgroup_position_in_grid.y == 0u) {
        \\  for (uint c = 0u; c < uint(ODIM); c++) y[c] = half(7.0f);
        \\}
        \\threadgroup_barrier(mem_flags::mem_device);
        \\
    ++ folded;
    const header = comptime src_f16.GEMM_NAX_INCLUDES ++ kernel_src.codebookHelpers(.pair1, .w16) ++ src_f16.GEMM_NAX_FRAGS;
    const ins = [_][*:0]const u8{ "x", "xs", "trellis", "eids", "wstarts", "wnlive" };
    const outs = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new("splithunt2_gemm_nax_i8_tail_col", in_vec, out_vec, body, header, true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);

    const idim: c_int = 128;
    const odim: c_int = 17;
    const nhw: c_int = 64;
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_zeros(&x, &.{ 1, idim }, 2, .int8, s));
    var xs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xs);
    try mlx.check(mlx.mlx_ones(&xs, &.{ 1, 1 }, 2, .float32, s));
    var trellis = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(trellis);
    // 1 expert, IT=8, OT_STRIDE=2, NHW=64 halfwords
    try mlx.check(mlx.mlx_zeros(&trellis, &.{ 1, 8, 2, nhw }, 4, .uint16, s));
    const eids = try mlx.newData(&[_]i32{0}, &.{1}, .int32);
    defer _ = mlx.mlx_array_free(eids);
    const wstarts = try mlx.newData(&[_]i32{0}, &.{1}, .int32);
    defer _ = mlx.mlx_array_free(wstarts);
    const wnlive = try mlx.newData(&[_]i32{1}, &.{1}, .int32);
    defer _ = mlx.mlx_array_free(wnlive);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ 1, odim }, 2, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IDIM", idim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ODIM", odim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NHW", nhw));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WIN", 64));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INV_SW_H", 0x3C00));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IT_STRIDE", 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IT_LO", 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "OT_STRIDE", 2));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "OT_LO", 0));

    const in_arr = [_]mlx.mlx_array{ x, xs, trellis, eids, wstarts, wnlive };
    const iv = mlx.mlx_vector_array_new_data(&in_arr, in_arr.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    var out_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_f32);
    try mlx.check(mlx.mlx_astype(&out_f32, out, .float32, s));
    try mlx.check(mlx.mlx_array_eval(out_f32));
    const data = mlx.mlx_array_data_float32(out_f32) orelse return error.Unreadable;
    // x == 0 -> EVERY valid output column 0..16 MUST be written as 0.0 (not left as stale 7.0)!
    for (0..@intCast(odim)) |c| {
        try t.expectEqual(@as(f32, 0.0), data[c]);
    }
}

test "exl3 EnvBool parses and caches atomically with release/acquire" {
    const t = std.testing;
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    try t.expectEqual(@as(u8, 0), kernels.EnvBool.parse(null));
    try t.expectEqual(@as(u8, 0), kernels.EnvBool.parse(""));
    for ([_][]const u8{ "0", "f", "False", "n", "NO" }) |s| try t.expectEqual(@as(u8, 1), kernels.EnvBool.parse(s));
    for ([_][]const u8{ "1", "true", "Y", "on" }) |s| try t.expectEqual(@as(u8, 2), kernels.EnvBool.parse(s));

    const key = "SUSHI_TEST_EXL3_ENV_BOOL";
    defer _ = env.unsetenv(key);

    _ = env.unsetenv(key);
    var c_unset: kernels.EnvBool = .{};
    try t.expectEqual(@as(?bool, null), c_unset.get(key));

    try t.expectEqual(@as(c_int, 0), env.setenv(key, "0", 1));
    var c_false: kernels.EnvBool = .{};
    try t.expectEqual(@as(?bool, false), c_false.get(key));
    try t.expectEqual(@as(c_int, 0), env.setenv(key, "1", 1));
    try t.expectEqual(@as(?bool, false), c_false.get(key));

    var c_true: kernels.EnvBool = .{};
    try t.expectEqual(@as(?bool, true), c_true.get(key));
}

test "exl3 GEMM_NAX_KPAR f16_kpar parity across KPAR=8, KPAR=4, odd IT, pack/tile_major, and Cooler" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const dec = PAIR1_W16;
    const prev_dec = kernels.activeDecode();
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(prev_dec);
    const prev_yx = kernels.prefill_fast_override;
    defer kernels.prefill_fast_override = prev_yx;

    var prng = std.Random.DefaultPrng.init(0xF16B_A91C);
    const rnd = prng.random();

    const Cases = [_]struct { it: usize, ot: usize, rate_n: u32, runs: []const usize }{
        // Even IT (16 tiles = 256), KPAR=8 (runs 1, 5, 16) + KPAR=4 (runs 17, 25, 32) across 4 windows
        .{ .it = 16, .ot = 8, .rate_n = 32, .runs = &.{ 1, 5, 16, 17, 25, 32 } },
        // Non-4-multiple rate n=38, both KPAR=8 & KPAR=4 + multi-run windows
        .{ .it = 8, .ot = 8, .rate_n = 38, .runs = &.{ 3, 16, 19, 32 } },
        // Rate n=48, KPAR=8 + KPAR=4 + multi-run window + 37-row split (32 + 5 continuation tail on KPAR=4)
        .{ .it = 16, .ot = 8, .rate_n = 48, .runs = &.{ 1, 14, 17, 37 } },
    };

    for ([_]bool{ false, true }) |use_cooler| {
        const prev_eng = mlx.engine.enabled;
        defer mlx.engine.enabled = prev_eng;
        mlx.engine.enabled = use_cooler;
        const s = if (use_cooler) mlx.engine.stream() else mlx.gpuStream();
        const scope = if (use_cooler) mlx.engine.enter(s) else host_side.enter(s);
        defer scope.end();
        defer if (use_cooler) side_cache.dropAll(1);

        for (Cases) |case| {
            const it = case.it;
            const ot = case.ot;
            const in_dim = it * 16;
            const out_dim = ot * 16;
            const nexp = case.runs.len;
            const rate: exl3.Rate = .{ .n = case.rate_n };

            var total_rows: usize = 0;
            for (case.runs) |rlen| total_rows += rlen;
            const eids_h = try alloc.alloc(u32, total_rows);
            defer alloc.free(eids_h);
            var starts_list: [16]u32 = undefined;
            var nlives_list: [16]u32 = undefined;
            var nwin: usize = 0;
            var pos: usize = 0;
            for (case.runs, 0..) |rlen, eid| {
                @memset(eids_h[pos..][0..rlen], @intCast(eid));
                var rem = rlen;
                var cur = pos;
                while (rem > 0) {
                    const take = @min(rem, 32);
                    // Pack adjacent small runs into the same <=32 window when possible so multi-run windows are exercised.
                    if (rem == rlen and nwin > 0 and nlives_list[nwin - 1] + take <= 32) {
                        nlives_list[nwin - 1] += @intCast(take);
                    } else {
                        starts_list[nwin] = @intCast(cur);
                        nlives_list[nwin] = @intCast(take);
                        nwin += 1;
                    }
                    cur += take;
                    rem -= take;
                }
                pos += rlen;
            }

            const e_hw = it * ot * case.rate_n;
            const tr_pack = try alloc.alloc(u16, nexp * e_hw);
            defer alloc.free(tr_pack);
            rnd.bytes(std.mem.sliceAsBytes(tr_pack));
            const tr_pm = try alloc.alloc(u16, nexp * e_hw);
            defer alloc.free(tr_pm);
            for (0..nexp) |e| {
                const src_e = tr_pack[e * e_hw ..][0..e_hw];
                const dst_e = tr_pm[e * e_hw ..][0..e_hw];
                for (0..it) |tk| {
                    for (0..ot) |oj| {
                        const pm_idx = (((oj >> 1) * it + tk) << 1) + (oj & 1);
                        @memcpy(dst_e[pm_idx * case.rate_n ..][0..case.rate_n], src_e[(tk * ot + oj) * case.rate_n ..][0..case.rate_n]);
                    }
                }
            }

            const x_h = try alloc.alloc(u16, total_rows * in_dim);
            defer alloc.free(x_h);
            for (x_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2.0 - 1.0) * 0.5);

            // Compute host f32 reference per expert via exl3.reconstructInner.
            const ref_h = try alloc.alloc(f32, total_rows * out_dim);
            defer alloc.free(ref_h);
            const w_inner = try alloc.alloc(u16, in_dim * out_dim);
            defer alloc.free(w_inner);
            var r_off: usize = 0;
            for (case.runs, 0..) |rlen, e| {
                exl3.reconstructInner(tr_pack[e * e_hw ..][0..e_hw], in_dim, out_dim, rate, dec, w_inner);
                for (0..rlen) |dr| {
                    const r = r_off + dr;
                    for (0..out_dim) |o| {
                        var sum: f32 = 0.0;
                        for (0..in_dim) |k| {
                            sum = @mulAdd(f32, exl3.f16BitsToF32(x_h[r * in_dim + k]), exl3.f16BitsToF32(w_inner[k * out_dim + o]), sum);
                        }
                        ref_h[r * out_dim + o] = sum;
                    }
                }
                r_off += rlen;
            }

            const x_arr = try host_side.made(mlx.mlx_array_new_data(x_h.ptr, &[_]c_int{ @intCast(total_rows), @intCast(in_dim) }, 2, .float16));
            defer _ = mlx.mlx_array_free(x_arr);
            const eids_arr = try host_side.made(mlx.mlx_array_new_data(eids_h.ptr, &[_]c_int{@intCast(total_rows)}, 1, .uint32));
            defer _ = mlx.mlx_array_free(eids_arr);
            const st_arr = try host_side.made(mlx.mlx_array_new_data(&starts_list, &[_]c_int{@intCast(nwin)}, 1, .uint32));
            defer _ = mlx.mlx_array_free(st_arr);
            const nl_arr = try host_side.made(mlx.mlx_array_new_data(&nlives_list, &[_]c_int{@intCast(nwin)}, 1, .uint32));
            defer _ = mlx.mlx_array_free(nl_arr);
            const t_pack = try host_side.made(mlx.mlx_array_new_data(tr_pack.ptr, &[_]c_int{ @intCast(nexp), @intCast(it), @intCast(ot), @intCast(case.rate_n) }, 4, .uint16));
            defer _ = mlx.mlx_array_free(t_pack);
            const t_pm = try host_side.made(mlx.mlx_array_new_data(tr_pm.ptr, &[_]c_int{ @intCast(nexp), @intCast(it), @intCast(ot), @intCast(case.rate_n) }, 4, .uint16));
            defer _ = mlx.mlx_array_free(t_pm);

            const tiles: kernels.TileView = .{ .it = @intCast(it), .ot = @intCast(ot) };
            const tab: kernels.WindowTable = .{ .starts = st_arr, .nlives = nl_arr, .nwin = @intCast(nwin), .f16_kpar = true };
            for ([_]bool{ false, true }) |yx| {
                kernels.prefill_fast_override = yx;
                for ([_]struct { order: kernels.TileOrder, tr: mlx.mlx_array }{
                    .{ .order = .pack, .tr = t_pack },
                    .{ .order = .tile_major, .tr = t_pm },
                }) |lay| {
                    const y_kpar = try kernels.residentGemmSortedFor(s, x_arr, null, lay.tr, eids_arr, 32, tab, lay.order, tiles, null, dec);
                    defer _ = mlx.mlx_array_free(y_kpar);
                    var y_f32 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(y_f32);
                    try mlx.check(mlx.mlx_astype(&y_f32, y_kpar, .float32, s));
                    try mlx.check(mlx.mlx_array_eval(y_f32));
                    const got = mlx.mlx_array_data_float32(y_f32) orelse return error.Unreadable;
                    var max_abs: f32 = 0.0;
                    var sum_sq: f64 = 0.0;
                    var ref_sq: f64 = 0.0;
                    for (ref_h, got[0 .. total_rows * out_dim]) |want_v, got_v| {
                        try t.expect(std.math.isFinite(got_v));
                        const diff = @abs(got_v - want_v);
                        if (diff > max_abs) max_abs = diff;
                        sum_sq += @as(f64, diff) * @as(f64, diff);
                        ref_sq += @as(f64, want_v) * @as(f64, want_v);
                    }
                    const rel_rms = @sqrt(sum_sq / @max(ref_sq, 1e-12));
                    try t.expect(rel_rms < 2e-3);
                    try t.expect(max_abs < 5e-2);
                }
            }
        }
    }

    // Odd-IT coverage (IT = 9 -> in_dim = 144, out_dim = 64) for both GEMM_NAX_KPAR_SOURCE and GEMM_NAX_KPAR_TM_SOURCE,
    // exercising the `(IT & 1u) != 0u && k == 0u` tail across both KPAR=8 (runs 3, 16) and KPAR=4 (runs 19, 32).
    {
        const s = mlx.gpuStream();
        const it: usize = 9;
        const ot: usize = 4;
        const in_dim = it * 16;
        const out_dim = ot * 16;
        const rate_n: u32 = 38;
        const rate: exl3.Rate = .{ .n = rate_n };
        const runs = [_]usize{ 3, 16, 19, 32 };
        const nexp = runs.len;
        const total_rows: usize = 3 + 16 + 19 + 32;
        var eids_h: [total_rows]u32 = undefined;
        var pos: usize = 0;
        for (runs, 0..) |rlen, eid| {
            @memset(eids_h[pos..][0..rlen], @intCast(eid));
            pos += rlen;
        }
        const starts_h = [_]u32{ 0, 19, 38 };
        const nlives_h = [_]u32{ 19, 19, 32 };

        const e_hw = it * ot * rate_n;
        const tr_pack = try alloc.alloc(u16, nexp * e_hw);
        defer alloc.free(tr_pack);
        rnd.bytes(std.mem.sliceAsBytes(tr_pack));
        const tr_pm = try alloc.alloc(u16, nexp * e_hw);
        defer alloc.free(tr_pm);
        for (0..nexp) |e| {
            const src_e = tr_pack[e * e_hw ..][0..e_hw];
            const dst_e = tr_pm[e * e_hw ..][0..e_hw];
            for (0..it) |tk| {
                for (0..ot) |oj| {
                    const pm_idx = (((oj >> 1) * it + tk) << 1) + (oj & 1);
                    @memcpy(dst_e[pm_idx * rate_n ..][0..rate_n], src_e[(tk * ot + oj) * rate_n ..][0..rate_n]);
                }
            }
        }
        const x_h = try alloc.alloc(u16, total_rows * in_dim);
        defer alloc.free(x_h);
        for (x_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2.0 - 1.0) * 0.5);
        const ref_h = try alloc.alloc(f32, total_rows * out_dim);
        defer alloc.free(ref_h);
        const w_inner = try alloc.alloc(u16, in_dim * out_dim);
        defer alloc.free(w_inner);
        var r_off: usize = 0;
        for (runs, 0..) |rlen, e| {
            exl3.reconstructInner(tr_pack[e * e_hw ..][0..e_hw], in_dim, out_dim, rate, dec, w_inner);
            for (0..rlen) |dr| {
                const r = r_off + dr;
                for (0..out_dim) |o| {
                    var sum: f32 = 0.0;
                    for (0..in_dim) |k| {
                        sum = @mulAdd(f32, exl3.f16BitsToF32(x_h[r * in_dim + k]), exl3.f16BitsToF32(w_inner[k * out_dim + o]), sum);
                    }
                    ref_h[r * out_dim + o] = sum;
                }
            }
            r_off += rlen;
        }

        const x_arr = try mlx.newData(x_h.ptr, &.{ @intCast(total_rows), @intCast(in_dim) }, .float16);
        defer _ = mlx.mlx_array_free(x_arr);
        const eids_arr = try mlx.newData(&eids_h, &.{@intCast(total_rows)}, .uint32);
        defer _ = mlx.mlx_array_free(eids_arr);
        const st_arr = try mlx.newData(&starts_h, &.{3}, .uint32);
        defer _ = mlx.mlx_array_free(st_arr);
        const nl_arr = try mlx.newData(&nlives_h, &.{3}, .uint32);
        defer _ = mlx.mlx_array_free(nl_arr);
        const t_pack = try mlx.newData(tr_pack.ptr, &.{ @intCast(nexp), @intCast(it), @intCast(ot), @intCast(rate_n) }, .uint16);
        defer _ = mlx.mlx_array_free(t_pack);
        const t_pm = try mlx.newData(tr_pm.ptr, &.{ @intCast(nexp), @intCast(it), @intCast(ot), @intCast(rate_n) }, .uint16);
        defer _ = mlx.mlx_array_free(t_pm);

        const header = comptime src_f16.GEMM_NAX_INCLUDES ++ kernel_src.codebookHelpers(.pair1, .w16) ++ src_f16.GEMM_NAX_FRAGS;
        const ins = [_][*:0]const u8{ "x", "trellis", "eids", "wstarts", "wnlive" };
        const outs = [_][*:0]const u8{"y"};
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);

        inline for (.{
            .{ "test_gemm_nax_kpar_odd_it_pack", src_f16.GEMM_NAX_KPAR_SOURCE, t_pack },
            .{ "test_gemm_nax_kpar_odd_it_tm", src_f16.GEMM_NAX_KPAR_TM_SOURCE, t_pm },
        }) |spec| {
            const k = mlx.mlx_fast_metal_kernel_new(spec[0], in_vec, out_vec, spec[1], header, true, false);
            defer _ = mlx.mlx_fast_metal_kernel_free(k);
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ @intCast(total_rows), @intCast(out_dim) }, 2, .float16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @as(c_int, @intCast(out_dim / 32)) * 256, 3, 1));
            inline for (.{ "NHW", "IDIM", "ODIM", "WIN" }, .{ @as(c_int, @intCast(rate_n)), @as(c_int, @intCast(in_dim)), @as(c_int, @intCast(out_dim)), @as(c_int, 32) }) |nm, val|
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, nm, val));
            const in_arr = [_]mlx.mlx_array{ x_arr, spec[2], eids_arr, st_arr, nl_arr };
            const iv = mlx.mlx_vector_array_new_data(&in_arr, in_arr.len);
            defer _ = mlx.mlx_vector_array_free(iv);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
            var y_out = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_out);
            try mlx.check(mlx.mlx_vector_array_get(&y_out, ov, 0));
            var y_f32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_f32);
            try mlx.check(mlx.mlx_astype(&y_f32, y_out, .float32, s));
            try mlx.check(mlx.mlx_array_eval(y_f32));
            const got = mlx.mlx_array_data_float32(y_f32) orelse return error.Unreadable;
            var max_abs: f32 = 0.0;
            var sum_sq: f64 = 0.0;
            var ref_sq: f64 = 0.0;
            for (ref_h, got[0 .. total_rows * out_dim]) |want_v, got_v| {
                try t.expect(std.math.isFinite(got_v));
                const diff = @abs(got_v - want_v);
                if (diff > max_abs) max_abs = diff;
                sum_sq += @as(f64, diff) * @as(f64, diff);
                ref_sq += @as(f64, want_v) * @as(f64, want_v);
            }
            const rel_rms = @sqrt(sum_sq / @max(ref_sq, 1e-12));
            try t.expect(rel_rms < 2e-3);
            try t.expect(max_abs < 5e-2);
        }
    }
}
