//! The prefill GEMM of a one-bank trellis linear (a trunk weight) past the multi-row kernel: the bank decoded once to
//! its f16 weight, then MLX's GEMM. Every row reads the same bank, so one decode serves the whole chunk, where the
//! sorted GEMM decodes the bank again for every 32-row window. MLX's regular NAX GEMM sums each output as the sorted
//! GEMM does (16x32x16 MMAs, k ascending, one f32 accumulator, stored f16), so the inner plane is its bytes.
const std = @import("std");
const trellis_call = @import("call.zig");
const mlx = @import("tensor_host").tensor;
const kernels = @import("expert_trellis_kernels.zig");
const fmt = @import("expert_trellis.zig");
const src_f16 = @import("kernels_source_f16.zig");
const kernel_src = @import("kernel_source.zig");

/// Test and bench seam: false keeps every linear on the sorted GEMM.
pub var enabled: bool = true;
pub fn setEnabled(v: bool) void {
    if (comptime trellis_call.remote) return trellis_call.call("trunk_gemm_setEnabled", .{v});
    enabled = v;
}
/// Inner planes taken through the decoded path, for a test.
pub var decoded_calls: u64 = 0;

/// A trellis bank `[G, in/16, out/16, n]` decoded to its f16 weight `[G, out, in]` (`[out, in]` when G == 1):
/// the values the GEMMs' fragment reader hands their MMAs, each at its (bank, output, input) place.
pub const DENSE_SOURCE: [:0]const u8 =
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint OT = uint(ODIM) / 16u;
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint pair = uint(threadgroup_position_in_grid.x) * 4u + uint(simdgroup_index_in_threadgroup);
    \\if (pair >= OT / 2u) return;
    \\const uint tk = uint(threadgroup_position_in_grid.y);
    \\const size_t grp = size_t(threadgroup_position_in_grid.z);
    \\const size_t bank_t = grp * (size_t(IDIM) / 16u) * (size_t)OT * PACKED_W;
    \\const size_t bank_y = grp * (size_t)ODIM * (size_t)IDIM;
    \\const device uint *words = (const device uint *)trellis + bank_t + ((size_t)tk * (size_t)OT + pair * 2u) * PACKED_W;
    \\const nfrag w0 = nax_wfrag_k<N, true>(words, lane);
    \\const nfrag w1 = nax_wfrag_k<N, true>(words + PACKED_W, lane);
    \\const short2 o = nax_origin(lane);
    \\const size_t k = (size_t)tk * 16u + uint(o.x);
    \\const size_t n0 = (size_t)pair * 32u + uint(o.y);
    \\*(device half4 *)(y + bank_y + n0 * IDIM + k) = half4(w0[0], w0[1], w0[2], w0[3]);
    \\*(device half4 *)(y + bank_y + (n0 + 8u) * IDIM + k) = half4(w0[4], w0[5], w0[6], w0[7]);
    \\*(device half4 *)(y + bank_y + (n0 + 16u) * IDIM + k) = half4(w1[0], w1[1], w1[2], w1[3]);
    \\*(device half4 *)(y + bank_y + (n0 + 24u) * IDIM + k) = half4(w1[4], w1[5], w1[6], w1[7]);
;

pub const DENSE_COLUMNS_SOURCE = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(DENSE_SOURCE, "* (size_t)OT * PACKED_W", "* (size_t)OT_STRIDE * PACKED_W"),
    "(size_t)tk * (size_t)OT + pair * 2u",
    "(size_t)tk * (size_t)OT_STRIDE + uint(OT_LO) + pair * 2u",
);

pub const DENSE_FOLD_COLUMNS_SOURCE = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(DENSE_SOURCE, "* (size_t)OT * PACKED_W", "* (OT_STRIDE != 0 ? (size_t)OT_STRIDE : (size_t)(OT)) * PACKED_W"),
    "(size_t)tk * (size_t)OT + pair * 2u",
    "(size_t)tk * (OT_STRIDE != 0 ? (size_t)OT_STRIDE : (size_t)(OT)) + uint(OT_LO) + pair * 2u",
);

var dense_slots: kernel_src.KernelSlots = kernel_src.no_kernels;
var dense_columns_slots: kernel_src.KernelSlots = kernel_src.no_kernels;
const DenseKey = struct { groups: c_int, in_dim: c_int, out_dim: c_int, n: c_int, ot_stride: c_int, ot_lo: c_int };
var dense_cfgs: kernel_src.CfgCache(DenseKey, 32) = .{};

/// The bank's weight as f16 `[out, in]` (or `[G, out, in]` for G > 1) under the active decode parameters.
pub fn decodeDense(s: mlx.mlx_stream, trellis: mlx.mlx_array) anyerror!mlx.mlx_array {
    if (comptime trellis_call.remote) return trellis_call.call("trunk_gemm_decodeDense", .{s, trellis});
    return decodeDenseFor(s, trellis, kernels.activeDecode());
}

pub fn decodeDenseFor(s: mlx.mlx_stream, trellis: mlx.mlx_array, dec: fmt.Decode) anyerror!mlx.mlx_array {
    if (comptime trellis_call.remote) return trellis_call.call("trunk_gemm_decodeDenseFor", .{s, trellis, dec});
    const tsh = mlx.getShape(trellis);
    if (tsh.len != 4) return error.BadTrellisShape;
    return decodeDenseColumnsFor(s, trellis, 0, tsh[2], dec);
}

pub fn decodeDenseColumns(s: mlx.mlx_stream, trellis: mlx.mlx_array, ot_lo: c_int, ot: c_int) !mlx.mlx_array {
    return decodeDenseColumnsFor(s, trellis, ot_lo, ot, kernels.activeDecode());
}

pub fn decodeDenseColumnsFor(s: mlx.mlx_stream, trellis: mlx.mlx_array, ot_lo: c_int, ot: c_int, policy_dec: fmt.Decode) !mlx.mlx_array {
    const tsh = mlx.getShape(trellis);
    if (tsh.len != 4 or tsh[0] < 1 or ot < 2 or @rem(ot, 2) != 0 or ot_lo < 0 or ot > tsh[2] or ot_lo > tsh[2] - ot)
        return error.BadTrellisShape;
    const strided = ot != tsh[2];
    const groups = tsh[0];
    const in_dim = tsh[1] * 16;
    const out_dim = ot * 16;
    const rate = try kernels.packedRate(tsh[3]);
    const dec = policy_dec.effectiveForRate(rate);
    const key = DenseKey{ .groups = groups, .in_dim = in_dim, .out_dim = out_dim, .n = @intCast(rate.n), .ot_lo = ot_lo, .ot_stride = tsh[2] };
    const cfg = dense_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        if (groups == 1) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ out_dim, in_dim }, 2, .float16));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ groups, out_dim, in_dim }, 3, .float16));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divFloor(@divExact(ot, 2) + 3, 4) * 128, tsh[1], groups));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(rate.n)));
        if (strided) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_STRIDE", tsh[2]));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_LO", ot_lo));
        }
        dense_cfgs.put(key, c);
        break :blk c;
    };
    const header = src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS;
    const k = if (strided)
        try kernel_src.codebookKernelWith(&dense_columns_slots, dec, "sushi_trellis_trunk_columns_nax", &.{"trellis"}, &.{"y"}, DENSE_COLUMNS_SOURCE, header)
    else
        try kernel_src.codebookKernelWith(&dense_slots, dec, "sushi_trellis_trunk_dense_nax", &.{"trellis"}, &.{"y"}, DENSE_SOURCE, header);
    const ov = try kernels.applyOuts(s, k, &.{trellis}, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Below this many rows the decode pass costs more than the sorted GEMM saves.
pub const DECODED_MIN_ROWS: c_int = 1024;
/// The widest bank decoded whole; a wider one (an lm_head) keeps the sorted GEMM.
pub const DECODED_MAX_WEIGHTS: usize = 1 << 25;
/// The decoded path's scratch at its peak: one bank's f16 weight, and the previous one MLX's cache may still hold.
pub const DECODED_SCRATCH_BYTES: u64 = 2 * DECODED_MAX_WEIGHTS * 2;

/// Whether a one-bank linear of `rows` x `in` -> `out` takes the decoded path; `billed` says its caller's transient
/// bill holds `DECODED_SCRATCH_BYTES`.
/// Whether a decoded weight can serve on this machine at all: the route is on and the GPU runs MLX's NAX GEMM.
pub fn decodedCanServe() bool {
    if (comptime trellis_call.remote) return trellis_call.call("trunk_gemm_decodedCanServe", .{});
    if (@import("builtin").is_test) if (can_serve_for_test) |v| return v;
    return enabled and kernels.gemmNaxOn();
}
/// Test seam: whether this machine's GPU serves the decoded weight, in place of asking it.
pub var can_serve_for_test: ?bool = null;

pub fn decodedServes(billed: bool, rows: c_int, in: c_int, out: c_int) bool {
    if (comptime trellis_call.remote) return trellis_call.call("trunk_gemm_decodedServes", .{billed, rows, in, out});
    return decodedServesWith(billed, rows, in, out, 1, DECODED_MIN_ROWS, DECODED_MAX_WEIGHTS);
}

/// Generalized `decodedServes` for callers that bill a custom decoded scratch cap or grouped banks.
pub fn decodedServesWith(billed: bool, rows: c_int, in: c_int, out: c_int, groups: usize, min_rows: c_int, max_weights: usize) bool {
    if (comptime trellis_call.remote) return trellis_call.call("trunk_gemm_decodedServesWith", .{billed, rows, in, out, groups, min_rows, max_weights});
    return decodedCanServe() and billed and rows >= min_rows and
        groups * @as(usize, @intCast(in)) * @as(usize, @intCast(out)) <= max_weights and
        denseOrderMatches(rows, in, out);
}

/// Whether MLX's matmul of `rows` x `in` by `in` x `out` takes its regular NAX GEMM: k ascending in 16-wide MMAs into
/// one f32 accumulator per output, the sorted GEMM's order. MLX splits K (another sum order) when K is large against
/// the output (`steel_matmul_axpby`, mlx 0.32.3).
pub fn denseOrderMatches(rows: c_int, in: c_int, out: c_int) bool {
    if (comptime trellis_call.remote) return trellis_call.call("trunk_gemm_denseOrderMatches", .{rows, in, out});
    const mx = @max(rows, out);
    return kernels.gemmNaxOn() and !(in >= 3 * mx or (mx <= 1024 and in > 2 * mx));
}

/// `inner`'s bytes by another road: the bank decoded to f16 once, then MLX's GEMM. Only where `denseOrderMatches`.
pub fn innerDense(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array) anyerror!mlx.mlx_array {
    if (comptime trellis_call.remote) return trellis_call.call("trunk_gemm_innerDense", .{s, x, trellis});
    const ts = mlx.getShape(trellis);
    if (ts.len != 4) return error.BadTrellisShape;
    return innerDenseColumns(s, x, trellis, 0, ts[2]);
}

pub fn innerDenseColumns(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, ot_lo: c_int, ot: c_int) anyerror!mlx.mlx_array {
    if (comptime trellis_call.remote) return trellis_call.call("trunk_gemm_innerDenseColumns", .{s, x, trellis, ot_lo, ot});
    decoded_calls += 1;
    const w = try decodeDenseColumns(s, trellis, ot_lo, ot);
    defer _ = mlx.mlx_array_free(w);
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, w, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, x, wt, s));
    return out;
}

/// `innerDense` for a G-bank grouped linear (`x` `[G * rows, in]`, `trellis` `[G, in/16, out/16, n]`): decodes all G
/// banks in one launch and multiplies them in one batched NAX GEMM.
pub fn innerDenseGrouped(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, groups: c_int) anyerror!mlx.mlx_array {
    if (comptime trellis_call.remote) return trellis_call.call("trunk_gemm_innerDenseGrouped", .{s, x, trellis, groups});
    decoded_calls += 1;
    const xsh = mlx.getShape(x);
    const rows = @divExact(xsh[0], groups);
    const in_dim = xsh[1];
    const w = try decodeDense(s, trellis);
    defer _ = mlx.mlx_array_free(w);
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose_axes(&wt, w, &[_]c_int{ 0, 2, 1 }, 3, s));
    var x3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x3);
    try mlx.check(mlx.mlx_reshape(&x3, x, &[_]c_int{ groups, rows, in_dim }, 3, s));
    var y3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y3);
    try mlx.check(mlx.mlx_matmul(&y3, x3, wt, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y3, &[_]c_int{ xsh[0], mlx.getShape(y3)[2] }, 2, s));
    return out;
}

const FILL_THREADS = 8;
const FILL_MIN = 65536;

/// Fills `words` with the PRNG stream, parallel over 8 threads with jump-ahead SplitMix64 when large.
fn fillBytes(words: []u16, rnd: std.Random) void {
    if (words.len < FILL_MIN) {
        rnd.bytes(std.mem.sliceAsBytes(words));
        return;
    }
    const base_seed = rnd.int(u64);
    const Ctx = struct {
        words: []u16,
        base: u64,
        start_byte: usize,
        fn run(ctx: *@This()) void {
            var s = ctx.base +% ((@as(u64, ctx.start_byte) / 8) *% 0x9e3779b97f4a7c15);
            const bytes = std.mem.sliceAsBytes(ctx.words);
            var i: usize = 0;
            while (i + 8 <= bytes.len) : (i += 8) {
                std.mem.writeInt(u64, bytes[i..][0..8], splitMix64(&s), .little);
            }
            if (i < bytes.len) {
                var tail: [8]u8 = undefined;
                std.mem.writeInt(u64, &tail, splitMix64(&s), .little);
                @memcpy(bytes[i..], tail[0 .. bytes.len - i]);
            }
        }
    };
    var ctxs: [FILL_THREADS]Ctx = undefined;
    var threads: [FILL_THREADS]std.Thread = undefined;
    var spawned: usize = 0;
    const total = words.len;
    const n_active = FILL_THREADS;
    var i: usize = 0;
    while (i < n_active) : (i += 1) {
        const start = ((total * i) / n_active) & ~@as(usize, 3);
        const end = if (i + 1 == n_active) total else ((total * (i + 1)) / n_active) & ~@as(usize, 3);
        ctxs[i] = .{ .words = words[start..end], .base = base_seed, .start_byte = start * 2 };
        if (start >= end) continue;
        if (i + 1 == n_active) {
            ctxs[i].run();
        } else {
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
                ctxs[i].run();
                continue;
            };
            spawned += 1;
        }
    }
    for (threads[0..spawned]) |th| th.join();
}

fn splitMix64(s: *u64) u64 {
    s.* +%= 0x9e3779b97f4a7c15;
    var z = s.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn fillXs(xs: []u16, rnd: std.Random) void {
    if (xs.len < FILL_MIN) {
        for (xs) |*v| v.* = fmt.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 0.5);
        return;
    }
    var seeds: [FILL_THREADS]u64 = @splat(0);
    for (&seeds) |*sd| sd.* = rnd.int(u64);
    const Ctx = struct {
        xs: []u16,
        seed: u64,
        fn run(ctx: *@This()) void {
            const trellis_fmt = @import("expert_trellis.zig");
            var s = ctx.seed;
            for (ctx.xs) |*v| {
                const r = splitMix64(&s);
                const f = @as(f32, @floatFromInt(r >> 40)) / @as(f32, 1 << 24);
                v.* = trellis_fmt.f32ToF16Bits((f * 2 - 1) * 0.5);
            }
        }
    };
    var ctxs: [FILL_THREADS]Ctx = undefined;
    var threads: [FILL_THREADS]std.Thread = undefined;
    var spawned: usize = 0;
    const total = xs.len;
    const n_active = FILL_THREADS;
    var i: usize = 0;
    while (i < n_active) : (i += 1) {
        const start = (total * i) / n_active;
        const end = (total * (i + 1)) / n_active;
        ctxs[i] = .{ .xs = xs[start..end], .seed = seeds[i] };
        if (start >= end) continue;
        if (i + 1 == n_active) {
            ctxs[i].run();
        } else {
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
                ctxs[i].run();
                continue;
            };
            spawned += 1;
        }
    }
    for (threads[0..spawned]) |th| th.join();
}

fn checkTiles(words: []const u16, dp: [*]const u16, in: usize, out: usize, n: u32, dec: fmt.Decode) !void {
    const tk_n = in / 16;
    const tn_n = out / 16;
    var errs: [FILL_THREADS]?anyerror = @splat(null);
    const Ctx = struct {
        words: []const u16,
        dp: [*]const u16,
        in: usize,
        tn_n: usize,
        n: u32,
        dec: fmt.Decode,
        tk_start: usize,
        tk_end: usize,
        err: *?anyerror,
        fn run(ctx: *@This()) void {
            var tile: [fmt.TILE_VALUES]u16 = undefined;
            var tk = ctx.tk_start;
            while (tk < ctx.tk_end) : (tk += 1) {
                var tn: usize = 0;
                while (tn < ctx.tn_n) : (tn += 1) {
                    fmt.decodeTile(ctx.words[(tk * ctx.tn_n + tn) * ctx.n ..][0..ctx.n], .{ .n = ctx.n }, ctx.dec, &tile);
                    for (0..16) |r| for (0..16) |col| {
                        const want = tile[r * 16 + col];
                        const got = ctx.dp[(tn * 16 + col) * ctx.in + tk * 16 + r];
                        if (want != got) {
                            ctx.err.* = error.TileMismatch;
                            return;
                        }
                    };
                }
            }
        }
    };
    var ctxs: [FILL_THREADS]Ctx = undefined;
    var threads: [FILL_THREADS]std.Thread = undefined;
    var spawned: usize = 0;
    var i: usize = 0;
    while (i < FILL_THREADS) : (i += 1) {
        const start = (tk_n * i) / FILL_THREADS;
        const end = (tk_n * (i + 1)) / FILL_THREADS;
        ctxs[i] = .{ .words = words, .dp = dp, .in = in, .tn_n = tn_n, .n = n, .dec = dec, .tk_start = start, .tk_end = end, .err = &errs[i] };
        if (start >= end) continue;
        if (i + 1 == FILL_THREADS) {
            ctxs[i].run();
        } else {
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
                ctxs[i].run();
                continue;
            };
            spawned += 1;
        }
    }
    for (threads[0..spawned]) |th| th.join();
    for (errs) |e| if (e) |err| return err;
}

test "trunk gemm: the dense decode is the host tile decode, and MLX's GEMM over it writes the sorted GEMM's bytes where the order matches" {
    try mlx.requireGpu();
    const t = std.testing;
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const linear = @import("linear.zig");
    const s = mlx.gpuStream();
    defer kernels.setDecodeParams(.mul1);
    var prng = std.Random.DefaultPrng.init(0x7e7);
    const rnd = prng.random();
    const Case = struct { in: usize, out: usize, n: u32, dec: fmt.Decode, rows: []const c_int };
    for ([_]Case{
        .{ .in = 2560, .out = 640, .n = 96, .dec = kernels.SPEC1_W15, .rows = &.{1300} },
        .{ .in = 6144, .out = 2560, .n = 96, .dec = kernels.SPEC1_W15, .rows = &.{4096} },
        .{ .in = 640, .out = 2560, .n = 64, .dec = kernels.SPEC1_W15, .rows = &.{33} },
        .{ .in = 512, .out = 384, .n = 48, .dec = .mcg, .rows = &.{200} },
    }) |c| {
        kernels.setDecodeParams(c.dec);
        const words = try t.allocator.alloc(u16, (c.in / 16) * (c.out / 16) * c.n);
        defer t.allocator.free(words);
        fillBytes(words, rnd);
        const tr = mlx.mlx_array_new_data(words.ptr, &[_]c_int{ 1, @intCast(c.in / 16), @intCast(c.out / 16), @intCast(c.n) }, 4, .uint16);
        defer _ = mlx.mlx_array_free(tr);
        const dense = try decodeDense(s, tr);
        defer _ = mlx.mlx_array_free(dense);
        try mlx.check(mlx.mlx_array_eval(dense));
        const dp: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(dense) orelse return error.Unreadable);
        if (c.out == 640) {
            for ([_]c_int{ 0, 8, 24 }) |lo| {
                const shard = try decodeDenseColumns(s, tr, lo, 8);
                defer _ = mlx.mlx_array_free(shard);
                try mlx.check(mlx.mlx_array_eval(shard));
                const sp: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(shard) orelse return error.Unreadable);
                const start = @as(usize, @intCast(lo)) * 16 * c.in;
                const len = 128 * c.in;
                try t.expectEqual(len, mlx.mlx_array_size(shard));
                try t.expectEqualSlices(u16, dp[start..][0..len], sp[0..len]);
            }
        }
        try checkTiles(words, dp, c.in, c.out, c.n, c.dec);
        for (c.rows) |rows| {
            try t.expect(denseOrderMatches(rows, @intCast(c.in), @intCast(c.out)));
            const xs = try t.allocator.alloc(u16, @as(usize, @intCast(rows)) * c.in);
            defer t.allocator.free(xs);
            fillXs(xs, rnd);
            const x = mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ rows, @intCast(c.in) }, 2, .float16);
            defer _ = mlx.mlx_array_free(x);
            const ids = try t.allocator.alloc(u32, @intCast(rows));
            defer t.allocator.free(ids);
            @memset(ids, 0);
            const slots = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{rows}, 1, .uint32);
            defer _ = mlx.mlx_array_free(slots);
            const tab = try linear.windowTable(1, @intCast(rows), kernels.gemmWindowRows());
            defer _ = mlx.mlx_array_free(tab.starts);
            defer _ = mlx.mlx_array_free(tab.nlives);
            const want = try kernels.innerGemmSortedTable(s, x, tr, slots, kernels.gemmWindowRows(), true, tab);
            defer _ = mlx.mlx_array_free(want);
            const got = try innerDense(s, x, tr);
            defer _ = mlx.mlx_array_free(got);
            try mlx.check(mlx.mlx_array_eval(want));
            try mlx.check(mlx.mlx_array_eval(got));
            const len: usize = mlx.mlx_array_size(want);
            const wp: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(want) orelse return error.Unreadable);
            const gp: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(got) orelse return error.Unreadable);
            try t.expectEqualSlices(u16, wp[0..len], gp[0..len]);
        }
    }
}

test "trunk gemm: a billed one-bank linear past the decoded width takes the decoded path with the sorted GEMM's bytes" {
    try mlx.requireGpu();
    const t = std.testing;
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const linear = @import("linear.zig");
    const s = mlx.gpuStream();
    defer kernels.setDecodeParams(.mul1);
    var prng = std.Random.DefaultPrng.init(0x7e8);
    const rnd = prng.random();
    const in: usize = 2560;
    const out: usize = 512;
    const n: u32 = 96;
    const rows: c_int = DECODED_MIN_ROWS + 3;
    const words = try t.allocator.alloc(u16, (in / 16) * (out / 16) * n);
    defer t.allocator.free(words);
    for (words) |*v| v.* = rnd.int(u16);
    const suh_v = try t.allocator.alloc(u16, in);
    defer t.allocator.free(suh_v);
    for (suh_v) |*v| v.* = fmt.f32ToF16Bits(0.01 + rnd.float(f32) * 0.05);
    const svh_v = try t.allocator.alloc(u16, out);
    defer t.allocator.free(svh_v);
    for (svh_v) |*v| v.* = fmt.f32ToF16Bits(0.5 + rnd.float(f32));
    const xs = try t.allocator.alloc(u16, @as(usize, @intCast(rows)) * in);
    defer t.allocator.free(xs);
    for (xs) |*v| v.* = @truncate(@as(u32, @bitCast(rnd.float(f32) * 2 - 1)) >> 16);
    const p: @import("root.zig").Proj = .{
        .trellis = mlx.mlx_array_new_data(words.ptr, &[_]c_int{ 1, @intCast(in / 16), @intCast(out / 16), @intCast(n) }, 4, .uint16),
        .suh = mlx.mlx_array_new_data(suh_v.ptr, &[_]c_int{ 1, @intCast(in) }, 2, .float16),
        .svh = mlx.mlx_array_new_data(svh_v.ptr, &[_]c_int{ 1, @intCast(out) }, 2, .float16),
    };
    defer for ([_]mlx.mlx_array{ p.trellis, p.suh, p.svh }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const x = mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ rows, @intCast(in) }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    const was_i8 = kernels.int8_prefill_force;
    kernels.int8_prefill_force = false;
    defer kernels.int8_prefill_force = was_i8;
    var got: [2]mlx.mlx_array = undefined;
    for (&got, [_]bool{ false, true }) |*g, billed| {
        const before = decoded_calls;
        g.* = try linear.linearWith(s, x, p, kernels.SPEC1_W15, .{ .decoded_billed = billed });
        try mlx.check(mlx.mlx_array_eval(g.*));
        try t.expectEqual(before + @intFromBool(billed), decoded_calls);
    }
    defer for (got) |g| {
        _ = mlx.mlx_array_free(g);
    };
    const len: usize = mlx.mlx_array_size(got[0]);
    var f: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (f) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (&f, got) |*dst, g| {
        try mlx.check(mlx.mlx_astype(dst, g, .float32, s));
        try mlx.check(mlx.mlx_array_eval(dst.*));
    }
    const a: [*]const u32 = @ptrCast(mlx.mlx_array_data_float32(f[0]) orelse return error.Unreadable);
    const b: [*]const u32 = @ptrCast(mlx.mlx_array_data_float32(f[1]) orelse return error.Unreadable);
    try t.expectEqualSlices(u32, a[0..len], b[0..len]);
}

test "trunk gemm: real pack trunk banks, every shape the gate allows writes the sorted GEMM bytes at 1024, 2048 and 4096 rows" {
    try mlx.requireGpu();
    const t = std.testing;
    const dir = std.mem.span(std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest);
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const linear = @import("linear.zig");
    const trace = @import("policy.zig").trellisEnv("PARITY_TRACE") != null;
    const s = mlx.gpuStream();
    kernels.setDecodeParams(kernels.SPEC1_W15);
    defer kernels.setDecodeParams(.mul1);

    // One real bank per (in, out) the trunk layers hold.
    const Bank = struct { in: c_int, out: c_int, trellis: mlx.mlx_array };
    var banks: [16]Bank = undefined;
    var n_banks: usize = 0;
    defer for (banks[0..n_banks]) |b| {
        _ = mlx.mlx_array_free(b.trellis);
    };
    var layer: usize = 0;
    while (true) : (layer += 1) {
        const path = try std.fmt.allocPrint(t.allocator, "{s}/trunk-stq-L{d:0>2}.safetensors", .{ dir, layer });
        defer t.allocator.free(path);
        const f = std.Io.Dir.cwd().openFile(t.io, path, .{}) catch break;
        defer f.close(t.io);
        var word: [8]u8 = undefined;
        if (try f.readPositionalAll(t.io, &word, 0) != 8) return error.TruncatedSafetensors;
        const hlen: usize = @intCast(std.mem.readInt(u64, &word, .little));
        const hdr = try t.allocator.alloc(u8, hlen);
        defer t.allocator.free(hdr);
        if (try f.readPositionalAll(t.io, hdr, 8) != hlen) return error.TruncatedSafetensors;
        var parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, hdr, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadSafetensorsHeader;
        var it = parsed.value.object.iterator();
        outer: while (it.next()) |entry| {
            if (!std.mem.endsWith(u8, entry.key_ptr.*, ".trellis") or entry.value_ptr.* != .object) continue;
            const obj = entry.value_ptr.object;
            const sh_v = obj.get("shape") orelse continue;
            const offs_v = obj.get("data_offsets") orelse continue;
            if (sh_v != .array or sh_v.array.items.len != 3 or offs_v != .array or offs_v.array.items.len != 2) continue;
            var sh: [3]c_int = undefined;
            for (sh_v.array.items, &sh) |d, *dst| {
                if (d != .integer) continue :outer;
                dst.* = std.math.cast(c_int, d.integer) orelse continue :outer;
            }
            if (sh[2] != 96) continue;
            const in = sh[0] * 16;
            const out = sh[1] * 16;
            const seen = for (banks[0..n_banks]) |b| {
                if (b.in == in and b.out == out) break true;
            } else false;
            if (seen or n_banks == banks.len) continue;
            const lo_v = offs_v.array.items[0];
            const hi_v = offs_v.array.items[1];
            if (lo_v != .integer or hi_v != .integer or lo_v.integer < 0 or hi_v.integer < lo_v.integer) continue;
            const lo: u64 = @intCast(lo_v.integer);
            const hi: u64 = @intCast(hi_v.integer);
            const raw = try t.allocator.alloc(u8, @intCast(hi - lo));
            defer t.allocator.free(raw);
            if (try f.readPositionalAll(t.io, raw, 8 + hlen + lo) != raw.len) return error.TruncatedSafetensors;
            const dt_v = obj.get("dtype") orelse continue;
            if (dt_v != .string) continue;
            const dt_s = dt_v.string;
            const dtype: mlx.mlx_dtype = if (std.mem.eql(u8, dt_s, "U16")) .uint16 else if (std.mem.eql(u8, dt_s, "I16")) .int16 else if (std.mem.eql(u8, dt_s, "U8")) .uint8 else continue;
            const bank = try mlx.newData(raw.ptr, &[_]c_int{ 1, sh[0], sh[1], sh[2] }, dtype);
            banks[n_banks] = .{ .in = in, .out = out, .trellis = bank };
            n_banks += 1;
        }
    }
    // A pack whose trunk is affine holds no trellis banks to check.
    if (n_banks == 0) return error.SkipZigTest;
    try t.expect(n_banks >= 5);

    var prng = std.Random.DefaultPrng.init(0x7e9);
    const rnd = prng.random();
    var allowed: usize = 0;
    var refused: usize = 0;
    for (banks[0..n_banks]) |b| for ([_]c_int{ 1024, 2048, 4096 }) |rows| {
        const ok = denseOrderMatches(rows, b.in, b.out);
        if (ok) allowed += 1 else refused += 1;
        const xs = try t.allocator.alloc(u16, @as(usize, @intCast(rows)) * @as(usize, @intCast(b.in)));
        defer t.allocator.free(xs);
        fillXs(xs, rnd);
        const x = mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ rows, b.in }, 2, .float16);
        defer _ = mlx.mlx_array_free(x);
        const ids = try t.allocator.alloc(u32, @intCast(rows));
        defer t.allocator.free(ids);
        @memset(ids, 0);
        const slots = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{rows}, 1, .uint32);
        defer _ = mlx.mlx_array_free(slots);
        const tab = try linear.windowTable(1, @intCast(rows), kernels.gemmWindowRows());
        defer _ = mlx.mlx_array_free(tab.starts);
        defer _ = mlx.mlx_array_free(tab.nlives);
        const want = try kernels.innerGemmSortedTable(s, x, b.trellis, slots, kernels.gemmWindowRows(), true, tab);
        defer _ = mlx.mlx_array_free(want);
        const got = try innerDense(s, x, b.trellis);
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(want));
        try mlx.check(mlx.mlx_array_eval(got));
        const len: usize = mlx.mlx_array_size(want);
        const wp: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(want) orelse return error.Unreadable);
        const gp: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(got) orelse return error.Unreadable);
        var differ: usize = 0;
        for (wp[0..len], gp[0..len]) |a, c| differ += @intFromBool(a != c);
        if (trace) std.debug.print("trunk gemm {d}x{d}->{d}: gate {s}, {d} of {d} outputs differ\n", .{ rows, b.in, b.out, if (ok) "allows" else "refuses", differ, len });
        if (ok) try t.expectEqual(@as(usize, 0), differ);
    };
    try t.expect(allowed > 0 and refused > 0);
}

test "trunk gemm: only a billed call takes the decoded path, and only from the minimum rows and within the width cap" {
    try mlx.requireGpu();
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const was = enabled;
    defer enabled = was;
    enabled = true;
    try std.testing.expect(!decodedServes(false, DECODED_MIN_ROWS, 1024, 512));
    try std.testing.expect(decodedServes(true, DECODED_MIN_ROWS, 1024, 512));
    try std.testing.expect(!decodedServes(true, DECODED_MIN_ROWS - 1, 1024, 512));
    try std.testing.expect(!decodedServes(true, DECODED_MIN_ROWS, 1 << 13, 1 << 13));
    try std.testing.expect(decodedServesWith(true, DECODED_MIN_ROWS, 8192, 5120, 1, DECODED_MIN_ROWS, 1 << 26));
    try std.testing.expect(decodedServesWith(true, 2048, 4096, 1024, 8, DECODED_MIN_ROWS, 1 << 26));
    enabled = false;
    try std.testing.expect(!decodedServes(true, DECODED_MIN_ROWS, 1024, 512));
}

test "trunk gemm: grouped dense decode and batched matmul write the sorted GEMM's bytes bit for bit" {
    try mlx.requireGpu();
    const t = std.testing;
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const linear = @import("linear.zig");
    const s = mlx.gpuStream();
    defer kernels.setDecodeParams(.mul1);
    kernels.setDecodeParams(kernels.SPEC1_W15);
    var prng = std.Random.DefaultPrng.init(0x7ea);
    const rnd = prng.random();
    const groups: usize = 4;
    const in: usize = 512;
    const out: usize = 256;
    const n: u32 = 80;
    const rows: c_int = 1024;
    const words = try t.allocator.alloc(u16, groups * (in / 16) * (out / 16) * n);
    defer t.allocator.free(words);
    rnd.bytes(std.mem.sliceAsBytes(words));
    const tr = mlx.mlx_array_new_data(words.ptr, &[_]c_int{ @intCast(groups), @intCast(in / 16), @intCast(out / 16), @intCast(n) }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const xs = try t.allocator.alloc(u16, groups * @as(usize, @intCast(rows)) * in);
    defer t.allocator.free(xs);
    fillXs(xs, rnd);
    const x = mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ @intCast(groups * @as(usize, @intCast(rows))), @intCast(in) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x);
    const inputs = try linear.gemmInputs(groups, @intCast(rows), kernels.gemmWindowRows());
    const want = try kernels.innerGemmSortedTable(s, x, tr, inputs.slots, kernels.gemmWindowRows(), true, inputs.tab);
    defer _ = mlx.mlx_array_free(want);
    const got = try innerDenseGrouped(s, x, tr, @intCast(groups));
    defer _ = mlx.mlx_array_free(got);
    try mlx.check(mlx.mlx_array_eval(want));
    try mlx.check(mlx.mlx_array_eval(got));
    const len: usize = mlx.mlx_array_size(want);
    const wp: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(want) orelse return error.Unreadable);
    const gp: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(got) orelse return error.Unreadable);
    try t.expectEqualSlices(u16, wp[0..len], gp[0..len]);
}

test "trunk gemm: default int8 prefill bypasses decodeDense on linearWith at M >= DECODED_MIN_ROWS" {
    try mlx.requireGpu();
    const t = std.testing;
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const was_i8 = kernels.int8_prefill_force;
    defer kernels.int8_prefill_force = was_i8;
    kernels.int8_prefill_force = true;
    if (!kernels.int8PrefillActive()) return error.SkipZigTest;
    const linear = @import("linear.zig");
    const s = mlx.gpuStream();
    kernels.setDecodeParams(kernels.SPEC1_W15);
    defer kernels.setDecodeParams(.mul1);
    var prng = std.Random.DefaultPrng.init(0x7eb);
    const rnd = prng.random();
    const in: usize = 512;
    const out: usize = 256;
    const n: u32 = 64;
    const rows: c_int = DECODED_MIN_ROWS;
    const words = try t.allocator.alloc(u16, (in / 16) * (out / 16) * n);
    defer t.allocator.free(words);
    for (words) |*v| v.* = rnd.int(u16);
    const suh_v = try t.allocator.alloc(u16, in);
    defer t.allocator.free(suh_v);
    const svh_v = try t.allocator.alloc(u16, out);
    defer t.allocator.free(svh_v);
    for (suh_v) |*v| v.* = fmt.f32ToF16Bits(0.05 + rnd.float(f32) * 0.05);
    for (svh_v) |*v| v.* = fmt.f32ToF16Bits(0.5 + rnd.float(f32));
    const xs = try t.allocator.alloc(u16, @as(usize, @intCast(rows)) * in);
    defer t.allocator.free(xs);
    for (xs) |*v| v.* = @truncate(@as(u32, @bitCast(rnd.float(f32) * 2 - 1)) >> 16);
    const p: @import("root.zig").Proj = .{
        .trellis = mlx.mlx_array_new_data(words.ptr, &[_]c_int{ 1, @intCast(in / 16), @intCast(out / 16), @intCast(n) }, 4, .uint16),
        .suh = mlx.mlx_array_new_data(suh_v.ptr, &[_]c_int{ 1, @intCast(in) }, 2, .float16),
        .svh = mlx.mlx_array_new_data(svh_v.ptr, &[_]c_int{ 1, @intCast(out) }, 2, .float16),
    };
    defer for ([_]mlx.mlx_array{ p.trellis, p.suh, p.svh }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const x = mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ rows, @intCast(in) }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    const before = decoded_calls;
    const y_i8 = try linear.linearWith(s, x, p, kernels.SPEC1_W15, .{ .decoded_billed = true });
    defer _ = mlx.mlx_array_free(y_i8);
    try mlx.check(mlx.mlx_array_eval(y_i8));
    try t.expectEqual(before, decoded_calls);
    kernels.int8_prefill_force = false;
    const y_f16 = try linear.linearWith(s, x, p, kernels.SPEC1_W15, .{ .decoded_billed = true });
    defer _ = mlx.mlx_array_free(y_f16);
    try mlx.check(mlx.mlx_array_eval(y_f16));
    try t.expectEqual(before + 1, decoded_calls);
}
