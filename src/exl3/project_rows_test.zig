//! EXL3 multi-row projection parity, geometry, counted, dynamic, SMAT, NAX, and row-32 INT8 test implementations.
//! Invoked by thin `test "..."` wrappers in `project_rows.zig` so `build.zig`'s `exl3_test_bins` stays unchanged.
const std = @import("std");
const device = @import("sushi_device");
const policy = @import("policy.zig");
const exl3 = @import("expert_exl3.zig");
const kernel_src = @import("kernel_source.zig");
const mlx = @import("mlx_host").mlx;
const host_side = @import("host_side.zig");
const side_cache = @import("side_cache.zig");
const kernels = @import("expert_exl3_kernels.zig");
const src_f16 = @import("kernels_source_f16.zig");
const src = @import("project_rows_source.zig");
const dispatch = @import("project_rows_dispatch.zig");
const pr = @import("project_rows.zig");
const expectError = @import("test_expect.zig").expectError;

const Mode = pr.Mode;
const RowsGeom = pr.RowsGeom;
const NaxSplit = policy.NaxSplit;
const Pending = pr.Pending;
const RowsLaunch = pr.RowsLaunch;
const PROJECT_ROWS_MAX = pr.PROJECT_ROWS_MAX;
const ROWS_NAX_BF16_MAX = pr.ROWS_NAX_BF16_MAX;
const ROWS_SMAT_MAX = pr.ROWS_SMAT_MAX;
const NAX_ROWS_MAX = pr.NAX_ROWS_MAX;
const COUNTED_ROWS_MAX = pr.COUNTED_ROWS_MAX;
const rowsChunk = policy.rowsChunk;
const tileViewFitsRow32 = pr.tileViewFitsRow32;

const ROWS_INS = src.ROWS_INS;
const ROWS_HELPERS = src.ROWS_HELPERS;
const ROWS_SOURCE = src.ROWS_SOURCE;
const ROWS_SMAT_SOURCE = src.ROWS_SMAT_SOURCE;
const ROWS_NAX_SOURCE = src.ROWS_NAX_SOURCE;
const ROWS_NAX_FRAGS = src.ROWS_NAX_FRAGS;
const ROWS_SMAT_FRAGS = src.ROWS_SMAT_FRAGS;

const rowsMax = pr.rowsMax;
const rowsFolds = policy.rowsFolds;
const rowsGeometry = pr.rowsGeometry;
const rowsGeometryFor = pr.rowsGeometryFor;
const dynCap = dispatch.dynCap;
const dynGeom = dispatch.dynGeom;
const rowsKernel = pr.rowsKernel;
const rowsThruKernel = pr.rowsThruKernel;
const countedFits = pr.countedFits;
const pairFits = pr.pairFits;
const launchRowsCounted = pr.launchRowsCounted;
const launchRowsCountedBounded = pr.launchRowsCountedBounded;
const launchRowsPair = pr.launchRowsPair;
const projectRows = pr.projectRows;
const projectRowsWith = pr.projectRowsWith;
const projectRowsSegmented = pr.projectRowsSegmented;
const launchRows = pr.launchRows;
const launchRowsParts = pr.launchRowsParts;
const launchRowsFrom = pr.launchRowsFrom;
const launchRowsNormed = pr.launchRowsNormed;
const launchRowsRope = pr.launchRowsRope;
const widenedNaxGeometry = dispatch.widenedNaxGeometry;
const pinCfg = pr.pinCfg;
const Norm = pr.Norm;
const Rope = pr.Rope;
const KvRing = pr.KvRing;
const normedFits = pr.normedFits;
const normedRingFits = pr.normedRingFits;
const ropeFits = pr.ropeFits;
const parseSegBounds = pr.parseSegBounds;
const Row32Route = pr.Row32Route;
const row32I8Route = pr.row32I8Route;
const row32EpilogueFits = pr.row32EpilogueFits;
const segmentedRow32I8Fits = pr.segmentedRow32I8Fits;
const projectRowsI8Serves = pr.projectRowsI8Serves;
const beginRow32Scope = pr.beginRow32Scope;
const endRow32Scope = pr.endRow32Scope;
const freeZeroedArrays = pr.freeZeroedArrays;
const tryCountedBf16 = pr.tryCountedBf16;

/// How many template sets a dynamic-rows launch of this shape compiles over every row total: one a cap.
fn dynTemplates(in_dim: c_int, out_dim: c_int, groups: c_int, n: u32, mode: Mode, expected: NaxSplit) !usize {
    const Set = struct { cap: c_int, geom: RowsGeom };
    var seen: [@intCast(ROWS_NAX_BF16_MAX)]Set = undefined;
    var count: usize = 0;
    for (1..@as(usize, @intCast(ROWS_NAX_BF16_MAX)) + 1) |rows| {
        const l: RowsLaunch = .{ .in_dim = in_dim, .out_dim = out_dim, .rows = @intCast(rows), .groups = groups, .n = n, .out_dt = .bfloat16 };
        const d: Set = .{ .cap = dynCap(l.rows), .geom = dynGeom(l, rowsGeometry(in_dim, out_dim, @intCast(rows), groups, @intCast(l.n), mode)) };
        try std.testing.expectEqual(expected, NaxSplit{ .kph = d.geom.kph, .nsplit = d.geom.nsplit });
        for (seen[0..count]) |x| {
            if (std.meta.eql(x, d)) break;
        } else {
            seen[count] = d;
            count += 1;
        }
    }
    return count;
}

/// The multi-row kernels preparing each row from the next row's activations: the defect the
/// multi-row parity bar must convict.
const ROWS_ROW_MUTANT = .{ "x + (size_t)r * uint(IDIM) + k;", "x + (size_t)((r + 1u) % uint(ROWS)) * uint(IDIM) + k;" };

var rows_mutant_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_smat_mutant_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_nax_mutant_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

fn rowsMutantKernel(g: RowsGeom) !mlx.mlx_fast_metal_kernel {
    const dec = kernels.activeDecode();
    if (g.nax) return kernel_src.codebookKernelWith(&rows_nax_mutant_kernel, dec, "sushi_exl3_rows_nax_row_mutant", &ROWS_INS, &.{"y"}, src_f16.metalReplaceFound(ROWS_NAX_SOURCE, ROWS_ROW_MUTANT[0], ROWS_ROW_MUTANT[1]), ROWS_NAX_FRAGS);
    if (g.smat) return kernel_src.codebookKernelWith(&rows_smat_mutant_kernel, dec, "sushi_exl3_rows_smat_row_mutant", &ROWS_INS, &.{"y"}, src_f16.metalReplaceFound(ROWS_SMAT_SOURCE, ROWS_ROW_MUTANT[0], ROWS_ROW_MUTANT[1]), ROWS_SMAT_FRAGS);
    return kernel_src.codebookKernelWith(&rows_mutant_kernel, dec, "sushi_exl3_rows_row_mutant", &ROWS_INS, &.{"y"}, src_f16.metalReplaceFound(ROWS_SOURCE, ROWS_ROW_MUTANT[0], ROWS_ROW_MUTANT[1]), ROWS_HELPERS);
}

/// The unnormalized 128-point Walsh-Hadamard transform, in f64.
fn hadamard128F64(v: *[exl3.HAD_DIM]f64) void {
    var h: usize = 1;
    while (h < exl3.HAD_DIM) : (h *= 2) {
        var i: usize = 0;
        while (i < exl3.HAD_DIM) : (i += 2 * h) {
            for (i..i + h) |j| {
                const a = v[j];
                v[j] = a + v[j + h];
                v[j + h] = a - v[j + h];
            }
        }
    }
}

pub const RowsCase = struct {
    n: u32,
    in_dim: usize,
    out_dim: usize,
    rows: usize,
    seed: u64,
    geom: ?RowsGeom = null,
    mutate: kernels.Exl3Mutation = .none,
    mutant_rows: bool = false,
};

/// `projectRows` and `projectIndexed` (each row its own slot) against the f64 projection of the same
/// decoded weights. A projection's output is an orthonormal rotation (psc * H128) of its inner sums, so
/// each 128-wide output block is scored in inner space: its error L2 (over svh) against the L2 of the
/// block's summand magnitudes, the inner bar's scale. A correct arm carries the prepared input's and the
/// output's f16 stores, `projectIndexed` also the inner's, and f32 accumulations `in_dim` and 128 deep.
pub fn rowsParityStats(c: RowsCase) !kernels.Exl3GemmParityStats {
    const dec: exl3.Decode = .{ .codebook = .mcg, .window = .w15 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const rate: exl3.Rate = .{ .n = c.n };
    const it = c.in_dim / 16;
    const ot = c.out_dim / 16;
    const nh = rate.halfwords();
    var prng = std.Random.DefaultPrng.init(c.seed);
    const rnd = prng.random();
    const tr = try alloc.alloc(u16, it * ot * nh);
    rnd.bytes(std.mem.sliceAsBytes(tr));
    const suh = try alloc.alloc(u16, c.in_dim);
    const svh = try alloc.alloc(u16, c.out_dim);
    for ([2][]u16{ suh, svh }) |v| for (v) |*e| {
        const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
        e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
    };
    const xh = try alloc.alloc(u16, c.rows * c.in_dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const zeros = try alloc.alloc(u32, c.rows);
    @memset(zeros, 0);
    const x_a = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(c.rows), @intCast(c.in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(x_a);
    const tr3 = try host_side.made(mlx.mlx_array_new_data(tr.ptr, &[_]c_int{ @intCast(it), @intCast(ot), @intCast(nh) }, 3, .uint16));
    defer _ = mlx.mlx_array_free(tr3);
    var tr4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tr4);
    try mlx.check(mlx.mlx_reshape(&tr4, tr3, &[_]c_int{ 1, @intCast(it), @intCast(ot), @intCast(nh) }, 4, s));
    const suh_a = try host_side.made(mlx.mlx_array_new_data(suh.ptr, &[_]c_int{ 1, @intCast(c.in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(suh_a);
    const svh_a = try host_side.made(mlx.mlx_array_new_data(svh.ptr, &[_]c_int{ 1, @intCast(c.out_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(svh_a);
    const slots = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{@intCast(c.rows)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots);
    const geom = c.geom orelse rowsGeometry(@intCast(c.in_dim), @intCast(c.out_dim), @intCast(c.rows), 1, @intCast(nh), .{});
    const got_a = try projectRowsWith(s, x_a, tr3, suh_a, svh_a, geom, if (c.mutant_rows) try rowsMutantKernel(geom) else try rowsKernel(geom), null);
    defer _ = mlx.mlx_array_free(got_a);
    const comp_a = try kernels.projectIndexed(s, x_a, tr4, suh_a, svh_a, slots);
    defer _ = mlx.mlx_array_free(comp_a);
    var got_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_c);
    var comp_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(comp_c);
    try mlx.check(mlx.mlx_contiguous(&got_c, got_a, false, s));
    try mlx.check(mlx.mlx_contiguous(&comp_c, comp_a, false, s));
    const ev = mlx.mlx_vector_array_new_data(&.{ got_c, comp_c }, 2);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    const got = mlx.mlx_array_data_float16(got_c) orelse return error.F16Unreadable;
    const comp = mlx.mlx_array_data_float16(comp_c) orelse return error.F16Unreadable;

    const ref_dec = kernels.mutatedDecode(dec, c.mutate);
    const w = try alloc.alloc(f64, c.in_dim * c.out_dim);
    var tile: [exl3.TILE_VALUES]u16 = undefined;
    for (0..it) |tk| for (0..ot) |tn| {
        exl3.decodeTile(tr[(tk * ot + tn) * nh ..][0..nh], rate, ref_dec, &tile);
        for (0..16) |r| for (0..16) |cc| {
            w[(tk * 16 + r) * c.out_dim + tn * 16 + cc] = exl3.f16BitsToF32(tile[r * 16 + cc]);
        };
    };
    const psc: f64 = exl3.HAD_SCALE;
    const prep = try alloc.alloc(f64, c.in_dim);
    const inner = try alloc.alloc(f64, c.out_dim);
    const amag = try alloc.alloc(f64, c.out_dim);
    var st = kernels.Exl3GemmParityStats{ .n = c.rows * c.out_dim, .ceiling = 3 * kernels.Exl3GemmParity.U_F16 + @as(f64, @floatFromInt(c.in_dim + exl3.HAD_DIM)) * kernels.Exl3GemmParity.U_F32 };
    var se_k: f64 = 0;
    var se_c: f64 = 0;
    var blocks: usize = 0;
    const V4 = @Vector(4, f64);
    for (0..c.rows) |r| {
        for (prep, 0..) |*p, k| p.* = @as(f64, exl3.f16BitsToF32(xh[r * c.in_dim + k])) * exl3.f16BitsToF32(suh[k]);
        var b: usize = 0;
        while (b < c.in_dim) : (b += exl3.HAD_DIM) {
            hadamard128F64(prep[b..][0..exl3.HAD_DIM]);
            for (prep[b..][0..exl3.HAD_DIM]) |*p| p.* *= psc;
        }
        @memset(inner, 0);
        @memset(amag, 0);
        for (prep, 0..) |p, k| {
            const pv: V4 = @splat(p);
            const wrow = w[k * c.out_dim ..][0..c.out_dim];
            var col: usize = 0;
            while (col + 4 <= c.out_dim) : (col += 4) {
                const prod = pv * @as(V4, wrow[col..][0..4].*);
                inner[col..][0..4].* = @as(V4, inner[col..][0..4].*) + prod;
                amag[col..][0..4].* = @as(V4, amag[col..][0..4].*) + @abs(prod);
            }
        }
        b = 0;
        while (b < c.out_dim) : (b += exl3.HAD_DIM) {
            const blk = inner[b..][0..exl3.HAD_DIM];
            hadamard128F64(blk);
            var a2: f64 = 0;
            var ek: f64 = 0;
            var ec: f64 = 0;
            for (b..b + exl3.HAD_DIM) |o| {
                const sv: f64 = exl3.f16BitsToF32(svh[o]);
                const want = inner[o] * psc * sv;
                const g: f64 = @floatCast(got[r * c.out_dim + o]);
                const cv: f64 = @floatCast(comp[r * c.out_dim + o]);
                if (!std.math.isFinite(g) or !std.math.isFinite(cv)) {
                    st.finite = false;
                    return st;
                }
                a2 += amag[o] * amag[o];
                ek += ((g - want) / sv) * ((g - want) / sv);
                ec += ((cv - want) / sv) * ((cv - want) / sv);
            }
            const mk = @sqrt(ek / a2);
            const mc = @sqrt(ec / a2);
            st.kern_max = @max(st.kern_max, mk);
            st.comp_max = @max(st.comp_max, mc);
            se_k += mk * mk;
            se_c += mc * mc;
            blocks += 1;
        }
    }
    st.rms_kern = @sqrt(se_k / @as(f64, @floatFromInt(blocks)));
    st.rms_comp = @sqrt(se_c / @as(f64, @floatFromInt(blocks)));
    return st;
}

fn rowsVerdict(c: RowsCase) !?kernels.Exl3GemmParityFail {
    const st = try rowsParityStats(c);
    return kernels.exl3GemmParityVerdict(st.finite, st.kern_max, st.rms_kern, st.rms_comp, st.ceiling);
}

const RowsBatchItem = struct {
    rows: usize,
    geom: RowsGeom,
};

/// Evaluates multiple `(rows, geom)` launches on ONE shared fixture, ONE decoded host f64 truth,
/// ONE `projectIndexed` reference, and ONE batched `mlx_eval`.
fn rowsParityBatch(n: u32, in_dim: usize, out_dim: usize, seed: u64, items: []const RowsBatchItem) !void {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const dec: exl3.Decode = .{ .codebook = .mcg, .window = .w15 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var max_rows: usize = 0;
    for (items) |it| max_rows = @max(max_rows, it.rows);
    const rate: exl3.Rate = .{ .n = n };
    const it_n = in_dim / 16;
    const ot_n = out_dim / 16;
    const nh = rate.halfwords();
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const tr = try alloc.alloc(u16, it_n * ot_n * nh);
    rnd.bytes(std.mem.sliceAsBytes(tr));
    const suh = try alloc.alloc(u16, in_dim);
    const svh = try alloc.alloc(u16, out_dim);
    for ([2][]u16{ suh, svh }) |v| for (v) |*e| {
        const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
        e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
    };
    const xh = try alloc.alloc(u16, max_rows * in_dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const zeros = try alloc.alloc(u32, max_rows);
    @memset(zeros, 0);

    const tr3 = try host_side.made(mlx.mlx_array_new_data(tr.ptr, &[_]c_int{ @intCast(it_n), @intCast(ot_n), @intCast(nh) }, 3, .uint16));
    defer _ = mlx.mlx_array_free(tr3);
    var tr4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tr4);
    try mlx.check(mlx.mlx_reshape(&tr4, tr3, &[_]c_int{ 1, @intCast(it_n), @intCast(ot_n), @intCast(nh) }, 4, s));
    const suh_a = try host_side.made(mlx.mlx_array_new_data(suh.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(suh_a);
    const svh_a = try host_side.made(mlx.mlx_array_new_data(svh.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(svh_a);
    const x_max = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(max_rows), @intCast(in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(x_max);
    const slots = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{@intCast(max_rows)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots);

    const comp_a = try kernels.projectIndexed(s, x_max, tr4, suh_a, svh_a, slots);
    defer _ = mlx.mlx_array_free(comp_a);
    var comp_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(comp_c);
    try mlx.check(mlx.mlx_contiguous(&comp_c, comp_a, false, s));

    const got_cs = try alloc.alloc(mlx.mlx_array, items.len);
    var made: usize = 0;
    defer for (got_cs[0..made]) |gc| {
        _ = mlx.mlx_array_free(gc);
    };
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_vector_array_append_value(ev, comp_c));

    for (items, 0..) |item, idx| {
        const x_a = if (item.rows == max_rows) x_max else try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(item.rows), @intCast(in_dim) }, 2, .float16));
        defer if (item.rows != max_rows) {
            _ = mlx.mlx_array_free(x_a);
        };
        const got_a = try projectRowsWith(s, x_a, tr3, suh_a, svh_a, item.geom, try rowsKernel(item.geom), null);
        defer _ = mlx.mlx_array_free(got_a);
        got_cs[idx] = mlx.mlx_array_new();
        made += 1;
        try mlx.check(mlx.mlx_contiguous(&got_cs[idx], got_a, false, s));
        try mlx.check(mlx.mlx_vector_array_append_value(ev, got_cs[idx]));
    }
    try mlx.check(mlx.mlx_eval(ev));
    const comp = mlx.mlx_array_data_float16(comp_c) orelse return error.F16Unreadable;

    // Decode weights & compute f64 want / amag / composite error ONCE for all max_rows.
    const w = try alloc.alloc(f64, in_dim * out_dim);
    var tile: [exl3.TILE_VALUES]u16 = undefined;
    for (0..it_n) |tk| for (0..ot_n) |tn| {
        exl3.decodeTile(tr[(tk * ot_n + tn) * nh ..][0..nh], rate, dec, &tile);
        for (0..16) |r| for (0..16) |cc| {
            w[(tk * 16 + r) * out_dim + tn * 16 + cc] = exl3.f16BitsToF32(tile[r * 16 + cc]);
        };
    };
    const psc: f64 = exl3.HAD_SCALE;
    const prep = try alloc.alloc(f64, in_dim);
    const wants = try alloc.alloc(f64, max_rows * out_dim);
    const n_blocks_row = out_dim / exl3.HAD_DIM;
    const block_a2 = try alloc.alloc(f64, max_rows * n_blocks_row);
    const block_mc = try alloc.alloc(f64, max_rows * n_blocks_row);
    const sv_f64 = try alloc.alloc(f64, out_dim);
    for (svh, sv_f64) |bits, *dst| dst.* = exl3.f16BitsToF32(bits);
    const amag = try alloc.alloc(f64, out_dim);
    const V4 = @Vector(4, f64);
    var comp_finite = true;
    for (0..max_rows) |r| {
        for (prep, 0..) |*p, k| p.* = @as(f64, exl3.f16BitsToF32(xh[r * in_dim + k])) * exl3.f16BitsToF32(suh[k]);
        var b: usize = 0;
        while (b < in_dim) : (b += exl3.HAD_DIM) {
            hadamard128F64(prep[b..][0..exl3.HAD_DIM]);
            for (prep[b..][0..exl3.HAD_DIM]) |*p| p.* *= psc;
        }
        const inner = wants[r * out_dim ..][0..out_dim];
        @memset(inner, 0);
        @memset(amag, 0);
        for (prep, 0..) |p, k| {
            const pv: V4 = @splat(p);
            const wrow = w[k * out_dim ..][0..out_dim];
            var col: usize = 0;
            while (col + 4 <= out_dim) : (col += 4) {
                const prod = pv * @as(V4, wrow[col..][0..4].*);
                inner[col..][0..4].* = @as(V4, inner[col..][0..4].*) + prod;
                amag[col..][0..4].* = @as(V4, amag[col..][0..4].*) + @abs(prod);
            }
        }
        var bi: usize = 0;
        b = 0;
        while (b < out_dim) : ({
            b += exl3.HAD_DIM;
            bi += 1;
        }) {
            hadamard128F64(inner[b..][0..exl3.HAD_DIM]);
            var a2: f64 = 0;
            var ec: f64 = 0;
            for (b..b + exl3.HAD_DIM) |o| {
                const sv = sv_f64[o];
                inner[o] = inner[o] * psc * sv;
                const cv: f64 = @floatCast(comp[r * out_dim + o]);
                if (!std.math.isFinite(cv)) comp_finite = false;
                a2 += amag[o] * amag[o];
                ec += ((cv - inner[o]) / sv) * ((cv - inner[o]) / sv);
            }
            block_a2[r * n_blocks_row + bi] = a2;
            block_mc[r * n_blocks_row + bi] = @sqrt(ec / a2);
        }
    }

    const ceiling = 3 * kernels.Exl3GemmParity.U_F16 + @as(f64, @floatFromInt(in_dim + exl3.HAD_DIM)) * kernels.Exl3GemmParity.U_F32;
    for (items, 0..) |item, idx| {
        const got = mlx.mlx_array_data_float16(got_cs[idx]) orelse return error.F16Unreadable;
        var st = kernels.Exl3GemmParityStats{ .n = item.rows * out_dim, .ceiling = ceiling, .finite = comp_finite };
        var se_k: f64 = 0;
        var se_c: f64 = 0;
        var blocks: usize = 0;
        if (st.finite) {
            outer: for (0..item.rows) |r| {
                const wrow = wants[r * out_dim ..][0..out_dim];
                var bi: usize = 0;
                var b: usize = 0;
                while (b < out_dim) : ({
                    b += exl3.HAD_DIM;
                    bi += 1;
                }) {
                    var ek: f64 = 0;
                    for (b..b + exl3.HAD_DIM) |o| {
                        const g: f64 = @floatCast(got[r * out_dim + o]);
                        if (!std.math.isFinite(g)) {
                            st.finite = false;
                            break :outer;
                        }
                        const d = (g - wrow[o]) / sv_f64[o];
                        ek += d * d;
                    }
                    const mk = @sqrt(ek / block_a2[r * n_blocks_row + bi]);
                    const mc = block_mc[r * n_blocks_row + bi];
                    st.kern_max = @max(st.kern_max, mk);
                    st.comp_max = @max(st.comp_max, mc);
                    se_k += mk * mk;
                    se_c += mc * mc;
                    blocks += 1;
                }
            }
            if (st.finite) {
                st.rms_kern = @sqrt(se_k / @as(f64, @floatFromInt(blocks)));
                st.rms_comp = @sqrt(se_c / @as(f64, @floatFromInt(blocks)));
            }
        }
        try kernels.reportGemmParity(st);
    }
}

/// A random bank of `groups` matrices with up to `PROJECT_ROWS_MAX` activation rows each, run through a chosen multi-row
/// kernel; the output is the f16 bits, `[groups * rows, out]`.
const RowsRig = struct {
    in: usize,
    out: usize,
    groups: usize,
    n: u32,
    tr: []u16,
    suh: []u16,
    svh: []u16,
    xh: []u16,

    fn init(alloc: std.mem.Allocator, seed: u64, in: usize, out: usize, groups: usize, n: u32) !RowsRig {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const rate: exl3.Rate = .{ .n = n };
        const tr = try alloc.alloc(u16, groups * (in / 16) * (out / 16) * rate.halfwords());
        if (tr.len >= (1 << 20)) {
            const words = std.mem.sliceAsBytes(tr);
            const n_threads: usize = 8;
            const per = (words.len / n_threads) & ~@as(usize, 7);
            const Fill = struct {
                fn run(slice: []u8, start_byte: usize, s: u64) void {
                    var state: u64 = s +% ((@as(u64, start_byte) / 8) *% 0x9e3779b97f4a7c15);
                    var i: usize = 0;
                    while (i + 8 <= slice.len) : (i += 8) {
                        state +%= 0x9e3779b97f4a7c15;
                        var z = state;
                        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
                        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
                        z ^= z >> 31;
                        std.mem.writeInt(u64, slice[i..][0..8], z, .little);
                    }
                    if (i < slice.len) {
                        state +%= 0x9e3779b97f4a7c15;
                        var z = state;
                        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
                        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
                        z ^= z >> 31;
                        var tmp: [8]u8 = undefined;
                        std.mem.writeInt(u64, &tmp, z, .little);
                        const rem = slice.len - i;
                        @memcpy(slice[i..], tmp[0..rem]);
                    }
                }
            };
            var threads: [n_threads]std.Thread = undefined;
            var spawned: usize = 0;
            for (0..n_threads) |tid| {
                const start = tid * per;
                const end = if (tid == n_threads - 1) words.len else start + per;
                if (tid == n_threads - 1) {
                    Fill.run(words[start..end], start, seed);
                    continue;
                }
                threads[spawned] = std.Thread.spawn(.{}, Fill.run, .{ words[start..end], start, seed }) catch {
                    Fill.run(words[start..end], start, seed);
                    continue;
                };
                spawned += 1;
            }
            for (threads[0..spawned]) |th| th.join();
        } else {
            rnd.bytes(std.mem.sliceAsBytes(tr));
        }
        const suh = try alloc.alloc(u16, groups * in);
        const svh = try alloc.alloc(u16, groups * out);
        for ([2][]u16{ suh, svh }) |v| for (v) |*e| {
            const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
            e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
        };
        const xh = try alloc.alloc(u16, groups * @as(usize, @intCast(NAX_ROWS_MAX)) * in);
        for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
        return .{ .in = in, .out = out, .groups = groups, .n = n, .tr = tr, .suh = suh, .svh = svh, .xh = xh };
    }

    /// Resident GPU tensors uploaded once per stream so callers avoid re-uploading huge trellises on every launch.
    const Uploaded = struct {
        tr: mlx.mlx_array,
        suh: mlx.mlx_array,
        svh: mlx.mlx_array,

        fn init(rig: RowsRig) !Uploaded {
            const rate: exl3.Rate = .{ .n = rig.n };
            const tr = try host_side.made(mlx.mlx_array_new_data(rig.tr.ptr, &[_]c_int{ @intCast(rig.groups), @intCast(rig.in / 16), @intCast(rig.out / 16), @intCast(rate.halfwords()) }, 4, .uint16));
            errdefer _ = mlx.mlx_array_free(tr);
            const suh = try host_side.made(mlx.mlx_array_new_data(rig.suh.ptr, &[_]c_int{ @intCast(rig.groups), @intCast(rig.in) }, 2, .float16));
            errdefer _ = mlx.mlx_array_free(suh);
            const svh = try host_side.made(mlx.mlx_array_new_data(rig.svh.ptr, &[_]c_int{ @intCast(rig.groups), @intCast(rig.out) }, 2, .float16));
            return .{ .tr = tr, .suh = suh, .svh = svh };
        }

        fn deinit(self: Uploaded) void {
            _ = mlx.mlx_array_free(self.tr);
            _ = mlx.mlx_array_free(self.suh);
            _ = mlx.mlx_array_free(self.svh);
        }

        fn launchRun(self: Uploaded, rig: RowsRig, alloc: std.mem.Allocator, s: mlx.mlx_stream, first: usize, rows: usize, geom: RowsGeom, kernel: mlx.mlx_fast_metal_kernel) !mlx.mlx_array {
            const pool: usize = @intCast(NAX_ROWS_MAX);
            const xs = try alloc.alloc(u16, rig.groups * rows * rig.in);
            for (0..rig.groups) |g| @memcpy(xs[g * rows * rig.in ..][0 .. rows * rig.in], rig.xh[(g * pool + first) * rig.in ..][0 .. rows * rig.in]);
            const x = try host_side.made(mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ @intCast(rig.groups * rows), @intCast(rig.in) }, 2, .float16));
            defer _ = mlx.mlx_array_free(x);
            const y = try projectRowsWith(s, x, self.tr, self.suh, self.svh, geom, kernel, null);
            defer _ = mlx.mlx_array_free(y);
            var yc = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(yc);
            try mlx.check(mlx.mlx_contiguous(&yc, y, false, s));
            return yc;
        }

        fn launchProject(self: Uploaded, rig: RowsRig, s: mlx.mlx_stream, first: usize, rows: usize, mode: Mode) !mlx.mlx_array {
            const x = try host_side.made(mlx.mlx_array_new_data(rig.xh[first * rig.in ..].ptr, &[_]c_int{ @intCast(rows), @intCast(rig.in) }, 2, .float16));
            defer _ = mlx.mlx_array_free(x);
            const y = try projectRows(s, x, self.tr, self.suh, self.svh, mode);
            defer _ = mlx.mlx_array_free(y);
            var yc = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(yc);
            try mlx.check(mlx.mlx_contiguous(&yc, y, false, s));
            return yc;
        }
    };

    fn u16View(arr: mlx.mlx_array, count: usize) ![]const u16 {
        const ptr = mlx.mlx_array_data_float16(arr) orelse return error.F16Unreadable;
        return @as([*]const u16, @ptrCast(ptr))[0..count];
    }
};

const SIMD_ROWS_DECODES = [_]struct { dec: exl3.Decode, n: u32 }{
    .{ .dec = exl3.Decode.tabled(.spec1, .w15), .n = 64 },
    .{ .dec = .{ .codebook = .pair1, .window = .w16 }, .n = 32 },
    .{ .dec = .{ .codebook = .mcg, .window = .w15 }, .n = 48 },
};

pub fn testCase00() !void {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const shapes = [_][2]usize{ .{ 512, 640 }, .{ 6144, 384 } };
    // One row takes the one-row arm, three the multi-row arm.
    for ([_]u32{ 40, 64, 112 }) |n| {
        for (shapes) |sh| {
            for ([_]usize{ 1, 3 }) |rows| {
                try kernels.reportGemmParity(try rowsParityStats(.{ .n = n, .out_dim = sh[0], .in_dim = sh[1], .rows = rows, .seed = 1301 }));
            }
        }
    }
}

pub fn testCase01() !void {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    // The launch classes `rowsGeometryFor` serves: SIMD folded (lm_head-wide), one-row and multi-row k splits; NAX at one
    // simdgroup per pair folded and split, and at sliced k folded and split, each with its served fragment reader.
    const geoms = [_]RowsGeom{
        .{ .tgrp = 4, .kph = 2, .nsplit = 1, .chunk = 384 },
        .{ .tgrp = 1, .kph = 4, .nsplit = 3, .chunk = 128 },
        .{ .tgrp = 2, .kph = 4, .nsplit = 3, .chunk = 128 },
        .{ .tgrp = 4, .kph = 1, .nsplit = 1, .chunk = 0, .nax = true, .unr = 2, .r32 = true, .sw = true },
        .{ .tgrp = 4, .kph = 1, .nsplit = 3, .chunk = 0, .nax = true, .unr = 2, .r32 = true, .sw = true },
        .{ .tgrp = 4, .kph = 4, .nsplit = 1, .chunk = 0, .nax = true, .r32 = true, .sw = true },
        .{ .tgrp = 4, .kph = 2, .nsplit = 3, .chunk = 0, .nax = true, .r32 = true, .sw = true },
    };
    var items: [geoms.len * 2]RowsBatchItem = undefined;
    var n_items: usize = 0;
    for (geoms) |g0| {
        if (g0.nax and !kernels.gemmNaxOn()) continue;
        for ([_]usize{ 1, 8 }) |rows| {
            var g = g0;
            if (g.nax) g.chunk = rowsChunk(384, @intCast(rows), g.nsplit);
            items[n_items] = .{ .rows = rows, .geom = g };
            n_items += 1;
        }
    }
    // n48 takes the 64-bit reader, n96 the 32-bit one with its four-word read.
    for ([_]u32{ 48, 96 }) |n| try rowsParityBatch(n, 384, 512, 1401 + n, items[0..n_items]);
}

pub fn testCase02() !void {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const nax = rowsGeometryFor(256, 256, 3, 1, 0, true);
    const simd_g: RowsGeom = .{ .tgrp = 1, .kph = 4, .nsplit = 2, .chunk = 128 };
    const both = [_]RowsBatchItem{ .{ .rows = 3, .geom = simd_g }, .{ .rows = 3, .geom = nax } };
    const items: []const RowsBatchItem = if (kernels.gemmNaxOn()) &both else both[0..1];
    for ([_]u32{ 16, 24, 32, 42, 48, 64, 80, 96, 128 }) |n| {
        try rowsParityBatch(n, 256, 256, 1601 + n, items);
    }
}

pub fn testCase03() !void {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const t = std.testing;
    for ([_][2]usize{ .{ 512, 640 }, .{ 6144, 384 } }) |sh| {
        for (2..5) |rows| {
            try t.expect(try rowsVerdict(.{ .n = 112, .out_dim = sh[0], .in_dim = sh[1], .rows = rows, .seed = 1501, .mutant_rows = true }) != null);
        }
        try t.expect(try rowsVerdict(.{ .n = 112, .out_dim = sh[0], .in_dim = sh[1], .rows = 3, .seed = 1503, .mutate = .window }) != null);
    }
}

// A SIMD multi-row launch computes each row exactly as a one-row launch does: the k split and the order of
// every row's sums do not depend on the row count, so a verify row on a machine without NAX equals its serial step.
pub fn testCase04() !void {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    defer kernels.setDecodeParams(.mul1);
    // A two-bank launch; linear.zig's exact-rows test holds one-bank launches under the SIMD profile.
    const d = SIMD_ROWS_DECODES[2];
    kernels.setDecodeParams(d.dec);
    const sh = [3]usize{ 384, 256, 2 };
    const rig = try RowsRig.init(alloc, 0x51d0 + sh[0], sh[0], sh[1], sh[2], d.n);
    const up = try RowsRig.Uploaded.init(rig);
    defer up.deinit();
    const g1 = rowsGeometryFor(@intCast(sh[0]), @intCast(sh[1]), 1, @intCast(sh[2]), @intCast(d.n), false);
    const k1 = try rowsKernel(g1);
    const max_r: usize = @intCast(PROJECT_ROWS_MAX);
    var alone_arrs: [max_r]mlx.mlx_array = @splat(.{});
    defer for (alone_arrs) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    const row_counts = [_]usize{ 2, max_r };
    var many_arrs: [row_counts.len]mlx.mlx_array = @splat(.{});
    defer for (many_arrs) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    for (0..max_r) |r| {
        alone_arrs[r] = try up.launchRun(rig, alloc, s, r, 1, g1, k1);
        try mlx.check(mlx.mlx_vector_array_append_value(ev, alone_arrs[r]));
    }
    for (row_counts, 0..) |rows, ci| {
        const g = rowsGeometryFor(@intCast(sh[0]), @intCast(sh[1]), @intCast(rows), @intCast(sh[2]), @intCast(d.n), false);
        many_arrs[ci] = try up.launchRun(rig, alloc, s, 0, rows, g, try rowsKernel(g));
        try mlx.check(mlx.mlx_vector_array_append_value(ev, many_arrs[ci]));
    }
    try mlx.check(mlx.mlx_eval(ev));
    var alone: [max_r][]const u16 = undefined;
    for (0..max_r) |r| alone[r] = try RowsRig.u16View(alone_arrs[r], sh[2] * sh[1]);
    for (row_counts, 0..) |rows, ci| {
        const many = try RowsRig.u16View(many_arrs[ci], sh[2] * rows * sh[1]);
        for (0..rows) |r| {
            for (0..sh[2]) |grp| try std.testing.expectEqualSlices(u16, alone[r][grp * sh[1] ..][0..sh[1]], many[(grp * rows + r) * sh[1] ..][0..sh[1]]);
        }
    }
}

// In exact mode the lm_head keeps the SIMD arm, whose launch holds eight rows, while a wide verify brings up to
// sixteen: its head rows go eight or fewer at a time, each still its one-row launch.
pub fn testCase05() !void {
    try mlx.requireGpu();
    if (rowsMax(.{ .exact = true, .wide = true }) < NAX_ROWS_MAX) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    defer kernels.setDecodeParams(.mul1);
    const d = SIMD_ROWS_DECODES[1];
    try d.dec.requireTable();
    kernels.setDecodeParams(d.dec);
    const out: usize = 129280;
    const rig = try RowsRig.init(alloc, 0x1ead, 5120, out, 1, d.n);
    try std.testing.expect(!rowsGeometry(5120, 129280, 9, 1, 64, .{ .exact = true, .wide = true }).nax);
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    const pool: usize = @intCast(NAX_ROWS_MAX);
    const row_counts = [_]usize{ 9, 13, 16, 17, 25, 32 };
    for ([_]bool{ false, true }) |on_engine| {
        mlx.engine.enabled = on_engine;
        const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();
        const scope = if (on_engine) mlx.engine.enter(s) else null;
        defer if (scope) |sc| sc.end();
        defer if (on_engine) side_cache.dropAll(1);

        const up = try RowsRig.Uploaded.init(rig);
        defer up.deinit();
        var one_arrs: [pool]mlx.mlx_array = @splat(.{});
        defer for (one_arrs) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        var many_arrs: [row_counts.len]mlx.mlx_array = @splat(.{});
        defer for (many_arrs) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        for (0..pool) |r| {
            one_arrs[r] = try up.launchProject(rig, s, r, 1, .{ .exact = true });
            try mlx.check(mlx.mlx_vector_array_append_value(ev, one_arrs[r]));
        }
        for (row_counts, 0..) |rows, ci| {
            many_arrs[ci] = try up.launchProject(rig, s, 0, rows, .{ .exact = true, .wide = true });
            try mlx.check(mlx.mlx_vector_array_append_value(ev, many_arrs[ci]));
        }
        try mlx.check(mlx.mlx_eval(ev));
        var ones: [pool][]const u16 = undefined;
        for (0..pool) |r| ones[r] = try RowsRig.u16View(one_arrs[r], out);
        for (row_counts, 0..) |rows, ci| {
            const many = try RowsRig.u16View(many_arrs[ci], rows * out);
            for (0..rows) |r| try std.testing.expectEqualSlices(u16, ones[r], many[r * out ..][0..out]);
        }
    }
}

// Past eight rows the NAX arm feeds the tile's second eight rows, which were zero; a row's sums never see another row's,
// so a 9- to 16-row verify row keeps the bytes of its one-row decode tick.
pub fn testCase06() !void {
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    defer kernels.setDecodeParams(.mul1);
    const exact: Mode = .{ .exact = true };
    const dec = exl3.Decode.tabled(.spec1, .w15);
    const n: u32 = 96;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    const max_r: usize = @intCast(ROWS_NAX_BF16_MAX);
    const row_counts = [_]usize{ 9, max_r };
    // A bank and a deep k split; trunk.zig's wide verify test holds a one-bank launch.
    for ([_][3]usize{ .{ 1024, 256, 2 }, .{ 131072, 256, 1 } }) |sh| {
        const rig = try RowsRig.init(alloc, 0x9a16 + sh[0] + n, sh[0], sh[1], sh[2], n);
        const up = try RowsRig.Uploaded.init(rig);
        defer up.deinit();
        const g1 = rowsGeometry(@intCast(sh[0]), @intCast(sh[1]), 1, @intCast(sh[2]), @intCast(n), exact);
        const k1 = try rowsKernel(g1);
        var alone_arrs: [max_r]mlx.mlx_array = @splat(.{});
        defer for (alone_arrs) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        var many_arrs: [row_counts.len]mlx.mlx_array = @splat(.{});
        defer for (many_arrs) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        for (0..max_r) |r| {
            alone_arrs[r] = try up.launchRun(rig, alloc, s, r, 1, g1, k1);
            try mlx.check(mlx.mlx_vector_array_append_value(ev, alone_arrs[r]));
        }
        // 9 and 16 rows stage the two chunk widths `rowsChunk` gives past eight.
        for (row_counts, 0..) |rows, ci| {
            const g = rowsGeometry(@intCast(sh[0]), @intCast(sh[1]), @intCast(rows), @intCast(sh[2]), @intCast(n), exact);
            many_arrs[ci] = try up.launchRun(rig, alloc, s, 0, rows, g, try rowsKernel(g));
            try mlx.check(mlx.mlx_vector_array_append_value(ev, many_arrs[ci]));
        }
        try mlx.check(mlx.mlx_eval(ev));
        var alone: [max_r][]const u16 = undefined;
        for (0..max_r) |r| alone[r] = try RowsRig.u16View(alone_arrs[r], sh[2] * sh[1]);
        for (row_counts, 0..) |rows, ci| {
            const many = try RowsRig.u16View(many_arrs[ci], sh[2] * rows * sh[1]);
            for (0..sh[2]) |grp| for (0..rows) |r|
                try std.testing.expectEqualSlices(u16, alone[r][grp * sh[1] ..][0..sh[1]], many[(grp * rows + r) * sh[1] ..][0..sh[1]]);
        }
    }
}

pub fn testCase07() !void {
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    defer kernels.setDecodeParams(.mul1);
    const exact: Mode = .{ .exact = true };
    const dec = exl3.Decode.tabled(.spec1, .w15);
    const n: u32 = 96;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    defer pr.dyn_rows = false;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    const max_r: usize = @intCast(ROWS_NAX_BF16_MAX);
    // A bank on the folded launch and a deep k split through the finish (all 1..16 rows on Cooler sushi.metallib).
    {
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        defer side_cache.dropAll(1);
        for ([_][3]usize{ .{ 1024, 256, 2 }, .{ 131072, 256, 1 } }) |sh| {
            const rig = try RowsRig.init(alloc, 0x70a1 + sh[0] + n, sh[0], sh[1], sh[2], n);
            const up = try RowsRig.Uploaded.init(rig);
            defer up.deinit();
            const g1 = rowsGeometry(@intCast(sh[0]), @intCast(sh[1]), 1, @intCast(sh[2]), @intCast(n), exact);
            const k1 = try rowsKernel(g1);
            var alone_arrs: [max_r]mlx.mlx_array = @splat(.{});
            defer for (alone_arrs) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a);
            };
            var many_arrs: [max_r]mlx.mlx_array = @splat(.{});
            defer for (many_arrs) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a);
            };
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            pr.dyn_rows = false;
            for (0..max_r) |r| {
                alone_arrs[r] = try up.launchRun(rig, alloc, s, r, 1, g1, k1);
                try mlx.check(mlx.mlx_vector_array_append_value(ev, alone_arrs[r]));
            }
            pr.dyn_rows = true;
            for (1..max_r + 1) |rows| {
                const g = rowsGeometry(@intCast(sh[0]), @intCast(sh[1]), @intCast(rows), @intCast(sh[2]), @intCast(n), exact);
                many_arrs[rows - 1] = try up.launchRun(rig, alloc, s, 0, rows, g, try rowsKernel(g));
                try mlx.check(mlx.mlx_vector_array_append_value(ev, many_arrs[rows - 1]));
            }
            try mlx.check(mlx.mlx_eval(ev));
            var alone: [max_r][]const u16 = undefined;
            for (0..max_r) |r| alone[r] = try RowsRig.u16View(alone_arrs[r], sh[2] * sh[1]);
            for (1..max_r + 1) |rows| {
                const many = try RowsRig.u16View(many_arrs[rows - 1], sh[2] * rows * sh[1]);
                for (0..sh[2]) |grp| for (0..rows) |r| {
                    errdefer std.debug.print("joined rows: {d}x{d} bank of {d}, {d} rows, row {d} of group {d}\n", .{ sh[0], sh[1], sh[2], rows, r, grp });
                    try std.testing.expectEqualSlices(u16, alone[r][grp * sh[1] ..][0..sh[1]], many[(grp * rows + r) * sh[1] ..][0..sh[1]]);
                };
            }
            // Every total ran one template set a cap: eight rows' and the cap's.
            try std.testing.expectEqual(@as(usize, 2), try dynTemplates(@intCast(sh[0]), @intCast(sh[1]), @intCast(sh[2]), n, exact, .{ .kph = g1.kph, .nsplit = g1.nsplit }));
        }
    }
    {
        const profile = device.withProfile(device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
        defer profile.end();
        try std.testing.expectEqual(@as(usize, 2), try dynTemplates(8192, 5120, 1, 80, exact, .{ .kph = 1, .nsplit = 8 }));
        // Class.d (`ultra_all`) uses kph=1, nsplit=8 across all rates on 8192 -> 5120 to avoid the 160-TG cliff.
        try std.testing.expectEqual(@as(usize, 2), try dynTemplates(8192, 5120, 1, 64, exact, .{ .kph = 1, .nsplit = 8 }));
    }
    {
        const profile = device.withProfile(device.Profile.from("g17s", .{ .major = 26, .minor = 2 }, false));
        defer profile.end();
        try std.testing.expectEqual(@as(usize, 2), try dynTemplates(8192, 5120, 1, 64, exact, .{ .kph = 2, .nsplit = 4 }));
    }
}

pub fn testCase08() !void {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    kernels.setDecodeParams(.{ .codebook = .mcg, .window = .w15 });
    defer kernels.setDecodeParams(.mul1);
    for ([_][3]c_int{ .{ 131072, 256, 1 }, .{ 6144, 2560, 2 }, .{ 512, 2560, 2 } }) |c| {
        const words = try t.allocator.alloc(u16, @intCast(@divExact(c[0], 16) * @divExact(c[1], 16) * 112));
        defer t.allocator.free(words);
        @memset(words, 0x5a5a);
        const ones = try t.allocator.alloc(u16, @intCast(@max(c[0], c[1]) * 4));
        defer t.allocator.free(ones);
        @memset(ones, exl3.f32ToF16Bits(1.0));
        const x = mlx.mlx_array_new_data(ones.ptr, &[_]c_int{ 4, c[1] }, 2, .float16);
        defer _ = mlx.mlx_array_free(x);
        const tr = mlx.mlx_array_new_data(words.ptr, &[_]c_int{ @divExact(c[1], 16), @divExact(c[0], 16), 112 }, 3, .uint16);
        defer _ = mlx.mlx_array_free(tr);
        const suh = mlx.mlx_array_new_data(ones.ptr, &[_]c_int{c[1]}, 1, .float16);
        defer _ = mlx.mlx_array_free(suh);
        const svh = mlx.mlx_array_new_data(ones.ptr, &[_]c_int{c[0]}, 1, .float16);
        defer _ = mlx.mlx_array_free(svh);
        kernels.resetFusedDispatchCount();
        const y = try projectRows(s, x, tr, suh, svh, .{});
        defer _ = mlx.mlx_array_free(y);
        try t.expectEqual(@as(u32, @intCast(c[2])), kernels.fusedDispatchCount());
        try t.expectEqualSlices(c_int, &.{ 4, c[0] }, mlx.getShape(y));
    }
}

pub fn testCase09() !void {
    try mlx.requireGpu();
    const nax = kernels.gemmNaxOn();
    try std.testing.expectEqual(PROJECT_ROWS_MAX, rowsMax(.{}));
    try std.testing.expect(!rowsGeometry(2560, 12288, 1, 1, 64, .{}).nax);
    try std.testing.expectEqual(nax, rowsGeometry(2560, 12288, 2, 1, 64, .{}).nax);
    try std.testing.expectEqual(PROJECT_ROWS_MAX, rowsMax(.{ .wide = true }));
    try std.testing.expectEqual(if (nax) NAX_ROWS_MAX else ROWS_SMAT_MAX, rowsMax(.{ .exact = true, .wide = true }));
    try std.testing.expectEqual(nax, rowsGeometry(2560, 12288, 1, 1, 64, .{ .exact = true }).nax);
    try std.testing.expect(!rowsGeometry(5120, 129280, 1, 1, 64, .{ .exact = true }).nax);
    try std.testing.expectEqual(PROJECT_ROWS_MAX, rowsMax(.{ .exact = true }));
}

pub fn testCase10() !void {
    const t = std.testing;
    // 1. NAX_ULTRA_K6 activation & fallback rules (host-level geometry checks across profiles).
    {
        const ultra = device.withProfile(device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
        defer ultra.end();
        const ultra_cases = [_]struct { in: c_int, out: c_int, kph: c_int, nsplit: c_int }{
            .{ .in = 16384, .out = 3072, .kph = 4, .nsplit = 8 },
            .{ .in = 8192, .out = 3072, .kph = 4, .nsplit = 8 },
            .{ .in = 1024, .out = 16384, .kph = 4, .nsplit = 1 },
            .{ .in = 3072, .out = 16384, .kph = 4, .nsplit = 2 },
            .{ .in = 3072, .out = 8192, .kph = 4, .nsplit = 2 },
            .{ .in = 3072, .out = 13824, .kph = 4, .nsplit = 2 },
            .{ .in = 13824, .out = 3072, .kph = 4, .nsplit = 9 },
            .{ .in = 3072, .out = 120832, .kph = 1, .nsplit = 1 },
        };
        for (ultra_cases) |c| {
            const g = rowsGeometryFor(c.in, c.out, 1, 1, 96, true);
            try t.expectEqual(c.kph, g.kph);
            try t.expectEqual(c.nsplit, g.nsplit);
            try t.expectEqual(@as(c_int, 2), g.unr);
        }
        // Non-K6 (n=64) on M5 Ultra must NOT hit NAX_ULTRA_K6.
        try t.expect(rowsGeometryFor(1024, 16384, 1, 1, 64, true).nsplit > 1);
        try t.expect(rowsGeometryFor(3072, 120832, 1, 1, 64, true).nsplit > 1);
        // Non-divisible k_slice falls back to UNR=1 cleanly.
        pr.nax_geom_force = .{ .kph = 4, .nsplit = 3 };
        defer pr.nax_geom_force = null;
        try t.expectEqual(@as(c_int, 1), rowsGeometryFor(192, 256, 1, 1, 96, true).unr);
        try t.expectEqual(@as(c_int, 2), rowsGeometryFor(384, 256, 1, 1, 96, true).unr);
    }
    {
        const max_p = device.withProfile(device.Profile.from("g17s", .{ .major = 26, .minor = 2 }, false));
        defer max_p.end();
        try t.expect(rowsGeometryFor(1024, 16384, 1, 1, 96, true).nsplit > 1);
        try t.expect(rowsGeometryFor(3072, 120832, 1, 1, 96, true).nsplit > 1);
    }
    {
        const simd_p = device.withProfile(device.simdOnly());
        defer simd_p.end();
        try t.expect(!rowsGeometry(1024, 16384, 1, 1, 96, .{ .exact = true }).nax);
        try t.expect(!rowsGeometry(3072, 120832, 1, 1, 96, .{ .exact = true }).nax);
    }

    // 2. GPU bit-exactness of UNR=2 vs UNR=1 on KPH=2 and KPH=4 (folded and split, 1/8/12 rows, n=48/96).
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    defer kernels.setDecodeParams(.mul1);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    const k_cases = [_]struct { kph: c_int, nsplit: c_int }{
        .{ .kph = 2, .nsplit = 1 },
        .{ .kph = 2, .nsplit = 3 },
        .{ .kph = 4, .nsplit = 1 },
        .{ .kph = 4, .nsplit = 3 },
    };
    const row_list = [_]usize{ 1, 8, 12 };
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    // Full 2 n x 4 (kph,nsplit) x 3 rows matrix on Cooler (sushi.metallib) in one eval per n, plus MLX JIT cross-check.
    {
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        defer side_cache.dropAll(1);
        for ([_]u32{ 48, 96 }) |n| {
            const rig = try RowsRig.init(alloc, 0x2002 + n, 384, 512, 1, n);
            const up = try RowsRig.Uploaded.init(rig);
            defer up.deinit();
            var y1s: [k_cases.len * row_list.len]mlx.mlx_array = @splat(.{});
            var y2s: [k_cases.len * row_list.len]mlx.mlx_array = @splat(.{});
            var counts: [k_cases.len * row_list.len]usize = undefined;
            var idx: usize = 0;
            defer for (0..idx) |i| {
                _ = mlx.mlx_array_free(y1s[i]);
                _ = mlx.mlx_array_free(y2s[i]);
            };
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            for (k_cases) |kc| {
                for (row_list) |rows| {
                    const chunk = rowsChunk(384, @intCast(rows), kc.nsplit);
                    const g1: RowsGeom = .{ .tgrp = 4, .kph = kc.kph, .nsplit = kc.nsplit, .chunk = chunk, .nax = true, .unr = 1, .r32 = true, .sw = true };
                    const g2: RowsGeom = .{ .tgrp = 4, .kph = kc.kph, .nsplit = kc.nsplit, .chunk = chunk, .nax = true, .unr = 2, .r32 = true, .sw = true };
                    y1s[idx] = try up.launchRun(rig, alloc, s, 0, rows, g1, try rowsKernel(g1));
                    y2s[idx] = try up.launchRun(rig, alloc, s, 0, rows, g2, try rowsKernel(g2));
                    counts[idx] = rows * 512;
                    try mlx.check(mlx.mlx_vector_array_append_value(ev, y1s[idx]));
                    try mlx.check(mlx.mlx_vector_array_append_value(ev, y2s[idx]));
                    idx += 1;
                }
            }
            try mlx.check(mlx.mlx_eval(ev));
            for (0..idx) |i| {
                try t.expectEqualSlices(u16, try RowsRig.u16View(y1s[i], counts[i]), try RowsRig.u16View(y2s[i], counts[i]));
            }
        }
    }
    // MLX JIT cross-check on KPH=4, nsplit=3, rows=8, n=96.
    {
        mlx.engine.enabled = false;
        const ms = mlx.gpuStream();
        const rig = try RowsRig.init(alloc, 0x2002 + 96, 384, 512, 1, 96);
        const up = try RowsRig.Uploaded.init(rig);
        defer up.deinit();
        const chunk = rowsChunk(384, 8, 3);
        const g1: RowsGeom = .{ .tgrp = 4, .kph = 4, .nsplit = 3, .chunk = chunk, .nax = true, .unr = 1, .r32 = true, .sw = true };
        const g2: RowsGeom = .{ .tgrp = 4, .kph = 4, .nsplit = 3, .chunk = chunk, .nax = true, .unr = 2, .r32 = true, .sw = true };
        const y1 = try up.launchRun(rig, alloc, ms, 0, 8, g1, try rowsKernel(g1));
        defer _ = mlx.mlx_array_free(y1);
        const y2 = try up.launchRun(rig, alloc, ms, 0, 8, g2, try rowsKernel(g2));
        defer _ = mlx.mlx_array_free(y2);
        const ev = mlx.mlx_vector_array_new_data(&.{ y1, y2 }, 2);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
        try t.expectEqualSlices(u16, try RowsRig.u16View(y1, 8 * 512), try RowsRig.u16View(y2, 8 * 512));
    }
}

pub fn testCase11() !void {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    defer kernels.setDecodeParams(.mul1);

    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xc007_f170);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    // Case A: in=4096, out=256, nsplit=32 (> old 24 cap), kph=1 (NAX) / kph=4 (SIMD), rows=1,3,8 (exercises gv0+gv1).
    // Case B: in=1152, out=256, nsplit=9 (Hy4 dense_down split), kph=4 (NAX), rows=1,8.
    const shapes = [_]struct { in: c_int, out: c_int, nsplit: c_int, kph: c_int, nax: bool, rows: []const c_int }{
        .{ .in = 4096, .out = 256, .nsplit = 32, .kph = 1, .nax = true, .rows = &.{ 1, 3, 8 } },
        .{ .in = 1152, .out = 256, .nsplit = 9, .kph = 4, .nax = true, .rows = &.{ 1, 8 } },
        .{ .in = 4096, .out = 256, .nsplit = 32, .kph = 4, .nax = false, .rows = &.{ 1, 3, 8 } },
    };

    for (shapes) |sh| {
        if (sh.nax and !kernels.gemmNaxOn()) continue;
        const rate: exl3.Rate = .{ .n = 96 };
        const in_u: usize = @intCast(sh.in);
        const out_u: usize = @intCast(sh.out);
        var trs: [2]mlx.mlx_array = undefined;
        var suhs: [2]mlx.mlx_array = undefined;
        var svhs: [2]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (0..made) |bi| {
            _ = mlx.mlx_array_free(trs[bi]);
            _ = mlx.mlx_array_free(suhs[bi]);
            _ = mlx.mlx_array_free(svhs[bi]);
        };
        for (0..2) |bi| {
            const tr_h = try alloc.alloc(u16, (in_u / 16) * (out_u / 16) * rate.halfwords());
            rnd.bytes(std.mem.sliceAsBytes(tr_h));
            const su_h = try alloc.alloc(u16, in_u);
            const sv_h = try alloc.alloc(u16, out_u);
            for (su_h) |*v| v.* = exl3.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.005 + rnd.float(f32) * 0.02));
            for (sv_h) |*v| v.* = exl3.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.5 + rnd.float(f32)));
            trs[bi] = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &.{ 1, @divExact(sh.in, 16), @divExact(sh.out, 16), @intCast(rate.halfwords()) }, 4, .uint16));
            errdefer _ = mlx.mlx_array_free(trs[bi]);
            suhs[bi] = try host_side.made(mlx.mlx_array_new_data(su_h.ptr, &.{ 1, sh.in }, 2, .float16));
            errdefer _ = mlx.mlx_array_free(suhs[bi]);
            svhs[bi] = try host_side.made(mlx.mlx_array_new_data(sv_h.ptr, &.{ 1, sh.out }, 2, .float16));
            made += 1;
        }
        const nw_f = try alloc.alloc(f32, out_u);
        for (nw_f) |*v| v.* = 0.5 + rnd.float(f32);
        const nw_f32 = try host_side.made(mlx.mlx_array_new_data(nw_f.ptr, &.{sh.out}, 1, .float32));
        defer _ = mlx.mlx_array_free(nw_f32);
        var nw_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nw_bf16);
        try mlx.check(mlx.mlx_astype(&nw_bf16, nw_f32, .bfloat16, s));
        const eps_v = [_]f32{1e-5};
        const eps = try host_side.made(mlx.mlx_array_new_data(&eps_v, &.{1}, 1, .float32));
        defer _ = mlx.mlx_array_free(eps);

        for (sh.rows) |rows| {
            const xf = try alloc.alloc(f32, @as(usize, @intCast(rows)) * in_u);
            for (xf) |*v| v.* = (rnd.float(f32) * 2 - 1) * 2.0;
            const x = try host_side.made(mlx.mlx_array_new_data(xf.ptr, &.{ rows, sh.in }, 2, .float32));
            defer _ = mlx.mlx_array_free(x);

            const l: RowsLaunch = .{ .in_dim = sh.in, .out_dim = sh.out, .rows = rows, .groups = 1, .n = rate.n, .out_dt = .float32, .thru = true };
            const g: RowsGeom = if (sh.nax)
                .{ .tgrp = 4, .kph = sh.kph, .nsplit = sh.nsplit, .chunk = rowsChunk(sh.in, rows, sh.nsplit), .nax = true, .unr = 2, .r32 = true, .sw = true }
            else
                .{ .tgrp = if (rows == 1) 1 else 2, .kph = 4, .nsplit = sh.nsplit, .chunk = rowsChunk(sh.in, rows, sh.nsplit) };

            const tk = try rowsThruKernel(g);
            const n_elem: usize = @intCast(rows * sh.out);
            // Enqueue all 4 checks (thru, stored, bf16/f32 norm, pair) and evaluate in ONE GPU sync.
            const ref_thru = try launchRows(s, x, trs[0], suhs[0], svhs[0], l, g, tk, null, null);
            defer _ = mlx.mlx_array_free(ref_thru);
            const got_thru = (try launchRowsCounted(s, x, trs[0], suhs[0], svhs[0], l, g, .thru)).?;
            defer _ = mlx.mlx_array_free(got_thru);

            var ref_stored = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_stored);
            try mlx.check(mlx.mlx_astype(&ref_stored, ref_thru, .bfloat16, s));
            const got_stored = (try launchRowsCounted(s, x, trs[0], suhs[0], svhs[0], l, g, .stored)).?;
            defer _ = mlx.mlx_array_free(got_stored);

            const nws = [_]mlx.mlx_array{ nw_bf16, nw_f32 };
            var ref_norms: [2]mlx.mlx_array = @splat(.{});
            var got_norms: [2]mlx.mlx_array = @splat(.{});
            defer for (0..2) |ni| {
                if (ref_norms[ni].ctx != null) _ = mlx.mlx_array_free(ref_norms[ni]);
                if (got_norms[ni].ctx != null) _ = mlx.mlx_array_free(got_norms[ni]);
            };
            for (nws, 0..) |nw, ni| {
                const norm: Norm = .{ .w = nw, .eps = eps, .cols = sh.out };
                ref_norms[ni] = try launchRowsNormed(s, x, trs[0], suhs[0], svhs[0], l, g, tk, @splat(sh.out), null, norm);
                got_norms[ni] = (try launchRowsCounted(s, x, trs[0], suhs[0], svhs[0], l, g, .{ .normed = norm })).?;
            }

            const ref_up = try launchRows(s, x, trs[1], suhs[1], svhs[1], l, g, tk, null, null);
            defer _ = mlx.mlx_array_free(ref_up);
            var sig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sig);
            try mlx.check(mlx.mlx_sigmoid(&sig, ref_thru, s));
            var silu = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(silu);
            try mlx.check(mlx.mlx_multiply(&silu, ref_thru, sig, s));
            var ref_pair = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_pair);
            try mlx.check(mlx.mlx_multiply(&ref_pair, silu, ref_up, s));
            const got_pair = (try launchRowsPair(s, x, .{ trs[0], suhs[0], svhs[0] }, .{ trs[1], suhs[1], svhs[1] }, l, g)).?;
            defer _ = mlx.mlx_array_free(got_pair);

            const ev = mlx.mlx_vector_array_new_data(&.{ ref_thru, got_thru, ref_stored, got_stored, ref_norms[0], got_norms[0], ref_norms[1], got_norms[1], ref_pair, got_pair }, 10);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(ref_thru) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_float32(got_thru) orelse return error.Unreadable)[0..n_elem]);
            try t.expectEqualSlices(u16, (mlx.mlx_array_data_uint16(ref_stored) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_uint16(got_stored) orelse return error.Unreadable)[0..n_elem]);
            for (0..2) |ni| {
                try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(ref_norms[ni]) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_float32(got_norms[ni]) orelse return error.Unreadable)[0..n_elem]);
            }
            try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(ref_pair) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_float32(got_pair) orelse return error.Unreadable)[0..n_elem]);
        }
    }
}

pub fn testCase12() !void {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.engine.stream();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;

    const g: RowsGeom = .{ .tgrp = 4, .kph = 2, .nsplit = 4, .chunk = 256, .nax = true, .unr = 2, .r32 = true, .sw = true };
    const base_l: RowsLaunch = .{ .in_dim = 1024, .out_dim = 1024, .rows = 8, .groups = 1, .n = 64, .out_dt = .float32, .thru = true };
    try t.expect(countedFits(s, base_l, g, .thru));
    var bad_g = g;
    bad_g.unr = 1;
    try t.expect(!countedFits(s, base_l, bad_g, .thru));
    var bad_l = base_l;
    bad_l.rows = 0;
    try t.expect(!countedFits(s, bad_l, g, .thru));
    bad_l.rows = PROJECT_ROWS_MAX + 1;
    try t.expect(!countedFits(s, bad_l, g, .thru));
    bad_l.rows = NAX_ROWS_MAX;
    try t.expect(!countedFits(s, bad_l, g, .thru));

    const bf2048: [2048]u16 = @splat(0);
    const f0 = [_]f32{1e-5};
    const iv0 = [_]i32{0};
    const scope = host_side.enter(s);
    defer scope.end();
    const w_ok = try host_side.made(mlx.mlx_array_new_data(&bf2048, &.{2048}, 1, .bfloat16));
    defer _ = mlx.mlx_array_free(w_ok);
    const w_hi = try host_side.made(mlx.mlx_array_new_data(&bf2048, &.{1024}, 1, .bfloat16));
    defer _ = mlx.mlx_array_free(w_hi);
    const eps_f = try host_side.made(mlx.mlx_array_new_data(&f0, &.{1}, 1, .float32));
    defer _ = mlx.mlx_array_free(eps_f);
    const pos_i = try host_side.made(mlx.mlx_array_new_data(&iv0, &.{1}, 1, .int32));
    defer _ = mlx.mlx_array_free(pos_i);

    const ring_g: RowsGeom = .{ .tgrp = 1, .kph = 4, .nsplit = 2, .chunk = 512, .nax = false };
    const norm_ok: Norm = .{ .w = w_ok, .eps = eps_f, .cols = 2048 };
    const ring_l_ok: RowsLaunch = .{ .in_dim = 1024, .out_dim = 4096, .rows = 1, .groups = 1, .n = 64, .out_dt = .bfloat16, .thru = false };
    const kr_ok: KvRing = .{ .kw = w_ok, .freqs = eps_f, .pos = pos_i, .ring = w_ok, .cap = 64, .kv_dim = 2048, .rd = 64, .qat = false };
    try t.expect(normedRingFits(ring_l_ok, ring_g, .{ 2048, 4096, 4096 }, norm_ok, kr_ok));

    // Keep out_dim <= 4096 so normedFits passes and ONLY kv_dim > 2048 causes normedRingFits to return false.
    const norm_hi: Norm = .{ .w = w_hi, .eps = eps_f, .cols = 1024 };
    const ring_l_hi: RowsLaunch = .{ .in_dim = 1024, .out_dim = 3200, .rows = 1, .groups = 1, .n = 64, .out_dt = .bfloat16, .thru = false };
    const kr_hi: KvRing = .{ .kw = w_hi, .freqs = eps_f, .pos = pos_i, .ring = w_hi, .cap = 64, .kv_dim = 2176, .rd = 64, .qat = false };
    try t.expect(normedFits(ring_l_hi, ring_g, .{ 1024, 3200, 3200 }, norm_hi));
    try t.expect(!normedRingFits(ring_l_hi, ring_g, .{ 1024, 3200, 3200 }, norm_hi, kr_hi));

    // pinCfg must cache distinct configs for thru=false (OutT=f32) vs thru=true (OutT=bf16) at identical launch geometry.
    const l_plain: RowsLaunch = .{ .in_dim = 512, .out_dim = 512, .rows = 2, .groups = 1, .n = 64, .out_dt = .float32, .thru = false };
    var l_thru = l_plain;
    l_thru.thru = true;
    const p1 = try pinCfg(l_plain, ring_g, null);
    const p2 = try pinCfg(l_thru, ring_g, null);
    try t.expect(p1.cfg.ctx != p2.cfg.ctx);
}

fn expectLmHeadClose(ref_f32: []const f32, got_f32: []const f32, rows: usize, n: u32, dt: mlx.mlx_dtype) !void {
    const t = std.testing;
    var max_diff: f32 = 0;
    var max_abs: f32 = 0;
    var sum_sq_diff: f64 = 0;
    var sum_sq_ref: f64 = 0;
    for (ref_f32, got_f32) |rf, gf| {
        try t.expect(std.math.isFinite(gf));
        const d = @abs(rf - gf);
        if (d > max_diff) max_diff = d;
        if (@abs(rf) > max_abs) max_abs = @abs(rf);
        sum_sq_diff += @as(f64, d) * @as(f64, d);
        sum_sq_ref += @as(f64, rf) * @as(f64, rf);
    }
    const rms_diff = @sqrt(sum_sq_diff / @as(f64, @floatFromInt(ref_f32.len)));
    const rms_ref = @sqrt(sum_sq_ref / @as(f64, @floatFromInt(ref_f32.len)));
    errdefer std.debug.print("lm_head_nax n={d} {s} rows={d}: max_diff={d:.4} max_abs={d:.4} rms_diff={d:.6} rms_ref={d:.4}\n", .{ n, @tagName(dt), rows, max_diff, max_abs, rms_diff, rms_ref });
    try t.expect(rms_diff <= 2e-3 * rms_ref);
    try t.expect(max_diff <= 5e-3 * max_abs + 0.05);
}

pub fn testCase13() !void {
    const t = std.testing;
    const mode: Mode = .{ .exact = true, .wide = true, .lm_head_nax = true };
    const geom_cases = [_]struct { arch: [:0]const u8, n: c_int, nsplit: c_int }{
        .{ .arch = "g17d", .n = 96, .nsplit = 1 },
        .{ .arch = "g17d", .n = 64, .nsplit = 2 },
        .{ .arch = "g17s", .n = 96, .nsplit = 2 },
        .{ .arch = "g17s", .n = 64, .nsplit = 2 },
    };
    for (geom_cases) |gc| {
        const prof = device.withProfile(device.Profile.from(gc.arch, .{ .major = 26, .minor = 2 }, false));
        defer prof.end();
        for ([_][2]c_int{ .{ 5120, 129280 }, .{ 3072, 120832 } }) |dims| {
            for (1..@as(usize, @intCast(NAX_ROWS_MAX)) + 1) |r| {
                const g_off = rowsGeometry(dims[0], dims[1], @intCast(r), 1, gc.n, .{ .exact = true, .wide = true });
                try t.expect(!g_off.nax);
                const g = rowsGeometry(dims[0], dims[1], @intCast(r), 1, gc.n, mode);
                try t.expectEqual(r > @as(usize, @intCast(PROJECT_ROWS_MAX)), g.nax);
                if (g.nax) {
                    const want_kph: c_int = if (std.mem.eql(u8, gc.arch, "g17d") and gc.n == 96 and dims[0] == 5120) 2 else 1;
                    try t.expectEqual(want_kph, g.kph);
                    try t.expectEqual(gc.nsplit, g.nsplit);
                }
            }
        }
    }

    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    // n=96 exercises folded kph=1,nsplit=1 on M5 Ultra; n=64 exercises nsplit=2 (ROWS_FINISH_SOURCE) on all NAX GPUs.
    // Full 2 dims x 2 rates x 2 rows (1, 9) x 2 dtypes matrix runs on Cooler (sushi.metallib) uploading each 300-500 MB
    // trellis ONCE and batching (y_ref, y_nax, y) per launch; MLX JIT cross-checks 3072x120832 n=64 rows=9 f16.
    for ([_][2]usize{ .{ 5120, 129280 }, .{ 3072, 120832 } }) |dims| {
        const in = dims[0];
        const out = dims[1];
        for ([_]u32{ 96, 64 }) |n| {
            var arena = std.heap.ArenaAllocator.init(t.allocator);
            defer arena.deinit();
            const alloc = arena.allocator();
            const rig = try RowsRig.init(alloc, 0x1ead + n + out, in, out, 1, n);
            const xf32_host = try alloc.alloc(f32, @as(usize, @intCast(NAX_ROWS_MAX)) * in);
            for (rig.xh, xf32_host) |bits, *f| f.* = exl3.f16BitsToF32(bits);

            {
                mlx.engine.enabled = true;
                const s = mlx.engine.stream();
                const scope = mlx.engine.enter(s);
                defer scope.end();
                defer side_cache.dropAll(1);

                const up = try RowsRig.Uploaded.init(rig);
                defer up.deinit();

                if (n == 96) {
                    const r1_ref = try up.launchProject(rig, s, 0, 1, .{ .exact = true, .wide = true });
                    defer _ = mlx.mlx_array_free(r1_ref);
                    const r1_got = try up.launchProject(rig, s, 0, 1, mode);
                    defer _ = mlx.mlx_array_free(r1_got);
                    const r8_ref = try up.launchProject(rig, s, 0, 8, .{ .exact = true, .wide = true });
                    defer _ = mlx.mlx_array_free(r8_ref);
                    const r8_got = try up.launchProject(rig, s, 0, 8, mode);
                    defer _ = mlx.mlx_array_free(r8_got);
                    const ev = mlx.mlx_vector_array_new_data(&.{ r1_ref, r1_got, r8_ref, r8_got }, 4);
                    defer _ = mlx.mlx_vector_array_free(ev);
                    try mlx.check(mlx.mlx_eval(ev));
                    try t.expectEqualSlices(u16, try RowsRig.u16View(r1_ref, out), try RowsRig.u16View(r1_got, out));
                    try t.expectEqualSlices(u16, try RowsRig.u16View(r8_ref, 8 * out), try RowsRig.u16View(r8_got, 8 * out));
                }

                for ([_]usize{ 9, 16 }) |rows| {
                    const g = rowsGeometry(@intCast(in), @intCast(out), @intCast(rows), 1, @intCast(n), mode);
                    try t.expect(g.nax);
                    if (n == 64) try t.expectEqual(@as(c_int, 2), g.nsplit);
                    const want_dispatches: u32 = if (g.nsplit > 1) 2 else 1;

                    for ([_]mlx.mlx_dtype{ .float16, .float32 }) |dt| {
                        const x = if (dt == .float16)
                            try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &[_]c_int{ @intCast(rows), @intCast(in) }, 2, .float16))
                        else
                            try host_side.made(mlx.mlx_array_new_data(xf32_host.ptr, &[_]c_int{ @intCast(rows), @intCast(in) }, 2, .float32));
                        defer _ = mlx.mlx_array_free(x);

                        const y_ref = try projectRows(s, x, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true });
                        defer _ = mlx.mlx_array_free(y_ref);
                        const y_nax = try projectRows(s, x, up.tr, up.suh, up.svh, .{ .exact = false, .wide = true });
                        defer _ = mlx.mlx_array_free(y_nax);
                        kernels.resetFusedDispatchCount();
                        const y = try projectRows(s, x, up.tr, up.suh, up.svh, mode);
                        defer _ = mlx.mlx_array_free(y);
                        try t.expectEqual(want_dispatches, kernels.fusedDispatchCount());
                        try t.expectEqual(dt, mlx.mlx_array_dtype(y));

                        var r_f32 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(r_f32);
                        var n_f32 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(n_f32);
                        var g_f32 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(g_f32);
                        try mlx.check(mlx.mlx_astype(&r_f32, y_ref, .float32, s));
                        try mlx.check(mlx.mlx_astype(&n_f32, y_nax, .float32, s));
                        try mlx.check(mlx.mlx_astype(&g_f32, y, .float32, s));
                        const ev = mlx.mlx_vector_array_new_data(&.{ r_f32, n_f32, g_f32 }, 3);
                        defer _ = mlx.mlx_vector_array_free(ev);
                        try mlx.check(mlx.mlx_eval(ev));
                        const count = rows * out;
                        const ref_f32 = (mlx.mlx_array_data_float32(r_f32) orelse return error.Unreadable)[0..count];
                        const nax_f32 = (mlx.mlx_array_data_float32(n_f32) orelse return error.Unreadable)[0..count];
                        const got_f32 = (mlx.mlx_array_data_float32(g_f32) orelse return error.Unreadable)[0..count];
                        try t.expectEqualSlices(f32, nax_f32, got_f32);
                        try expectLmHeadClose(ref_f32, got_f32, rows, n, dt);
                    }
                }
            }

            if (in == 3072 and n == 64) {
                mlx.engine.enabled = false;
                const ms = mlx.gpuStream();
                const up = try RowsRig.Uploaded.init(rig);
                defer up.deinit();
                const rows: usize = 9;
                const x = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &[_]c_int{ @intCast(rows), @intCast(in) }, 2, .float16));
                defer _ = mlx.mlx_array_free(x);
                const y_nax = try projectRows(ms, x, up.tr, up.suh, up.svh, .{ .exact = false, .wide = true });
                defer _ = mlx.mlx_array_free(y_nax);
                kernels.resetFusedDispatchCount();
                const y = try projectRows(ms, x, up.tr, up.suh, up.svh, mode);
                defer _ = mlx.mlx_array_free(y);
                try t.expectEqual(@as(u32, 2), kernels.fusedDispatchCount());
                try t.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(y));
                var nc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(nc);
                var gc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(gc);
                try mlx.check(mlx.mlx_contiguous(&nc, y_nax, false, ms));
                try mlx.check(mlx.mlx_contiguous(&gc, y, false, ms));
                const ev = mlx.mlx_vector_array_new_data(&.{ nc, gc }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                try t.expectEqualSlices(u16, try RowsRig.u16View(nc, rows * out), try RowsRig.u16View(gc, rows * out));
            }
        }
    }
}

fn bf16FromF32(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

fn expectRowsMatch(alone: []const []const u16, got: []const u16, rows: usize, out_dim: usize, bounds: ?[3]c_int, segs: usize) !void {
    const t = std.testing;
    if (bounds) |b| {
        const starts: [4]usize = .{ 0, @intCast(b[0]), @intCast(b[1]), @intCast(b[2]) };
        for (0..segs) |seg| {
            const lo = starts[seg];
            const hi = starts[seg + 1];
            const w = hi - lo;
            for (0..rows) |r| {
                try t.expectEqualSlices(u16, alone[r][lo..hi], got[lo * rows + r * w ..][0..w]);
            }
        }
    } else {
        for (0..rows) |r| try t.expectEqualSlices(u16, alone[r], got[r * out_dim ..][0..out_dim]);
    }
}

fn checkFlashNextParity(
    gpa: std.mem.Allocator,
    s: mlx.mlx_stream,
    in_dim: usize,
    out_dim: usize,
    n: u32,
    dt: mlx.mlx_dtype,
    bounds: ?[3]c_int,
    segs: usize,
    seed: u64,
    static_rows: []const usize,
    dyn_rows_list: []const usize,
) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();

    var max_rows: usize = 1;
    for (static_rows) |r| max_rows = @max(max_rows, r);
    for (dyn_rows_list) |r| max_rows = @max(max_rows, r);

    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const tr_h = try alloc.alloc(u16, (in_dim / 16) * (out_dim / 16) * n);
    rnd.bytes(std.mem.sliceAsBytes(tr_h));
    const su_h = try alloc.alloc(u16, segs * in_dim);
    const sv_h = try alloc.alloc(u16, out_dim);
    for ([2][]u16{ su_h, sv_h }) |v| for (v) |*e| {
        const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
        e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
    };
    const x_h = try alloc.alloc(u16, max_rows * in_dim);
    for (x_h) |*v| {
        const f = rnd.float(f32) * 2 - 1;
        v.* = if (dt == .bfloat16) bf16FromF32(f) else exl3.f32ToF16Bits(f);
    }

    const exact_wide: Mode = .{ .exact = true, .wide = true };
    const tr_shape = [_]c_int{ 1, @divExact(@as(c_int, @intCast(in_dim)), 16), @divExact(@as(c_int, @intCast(out_dim)), 16), @intCast(n) };
    const su_shape = [_]c_int{ @intCast(segs), @intCast(in_dim) };
    const sv_shape = [_]c_int{ 1, @intCast(out_dim) };

    const tr = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &tr_shape, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr);
    const suh = try host_side.made(mlx.mlx_array_new_data(su_h.ptr, &su_shape, 2, .float16));
    defer _ = mlx.mlx_array_free(suh);
    const svh = try host_side.made(mlx.mlx_array_new_data(sv_h.ptr, &sv_shape, 2, .float16));
    defer _ = mlx.mlx_array_free(svh);

    // Batch all 1-row baseline, static_rows, and dyn_rows_list launches into ONE GPU sync barrier.
    const y1s = try alloc.alloc(mlx.mlx_array, max_rows);
    var made_y1: usize = 0;
    defer for (y1s[0..made_y1]) |y1| {
        _ = mlx.mlx_array_free(y1);
    };
    for (0..max_rows) |r| {
        const x1 = try host_side.made(mlx.mlx_array_new_data(x_h[r * in_dim ..].ptr, &.{ 1, @intCast(in_dim) }, 2, dt));
        defer _ = mlx.mlx_array_free(x1);
        y1s[r] = if (bounds) |b|
            try projectRowsSegmented(s, x1, tr, suh, svh, b, exact_wide)
        else
            try projectRows(s, x1, tr, suh, svh, exact_wide);
        made_y1 += 1;
    }
    const y1_vec = mlx.mlx_vector_array_new_data(y1s.ptr, y1s.len);
    defer _ = mlx.mlx_vector_array_free(y1_vec);
    var y1_cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y1_cat);
    try mlx.check(mlx.mlx_concatenate_axis(&y1_cat, y1_vec, 0, s));
    var y1_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y1_c);
    try mlx.check(mlx.mlx_contiguous(&y1_c, y1_cat, false, s));

    const total_many = static_rows.len + dyn_rows_list.len;
    const many_cs = try alloc.alloc(mlx.mlx_array, total_many);
    const many_rows = try alloc.alloc(usize, total_many);
    var made_m: usize = 0;
    defer for (many_cs[0..made_m]) |mc| {
        _ = mlx.mlx_array_free(mc);
    };
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_vector_array_append_value(ev, y1_c));

    for (static_rows) |rows| {
        const xm = try host_side.made(mlx.mlx_array_new_data(x_h.ptr, &.{ @intCast(rows), @intCast(in_dim) }, 2, dt));
        defer _ = mlx.mlx_array_free(xm);
        const ym = if (bounds) |b|
            try projectRowsSegmented(s, xm, tr, suh, svh, b, exact_wide)
        else
            try projectRows(s, xm, tr, suh, svh, exact_wide);
        defer _ = mlx.mlx_array_free(ym);
        many_cs[made_m] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&many_cs[made_m], ym, false, s));
        many_rows[made_m] = rows;
        try mlx.check(mlx.mlx_vector_array_append_value(ev, many_cs[made_m]));
        made_m += 1;
    }

    if (dyn_rows_list.len > 0) {
        pr.dyn_rows = true;
        defer pr.dyn_rows = false;
        for (dyn_rows_list) |rows| {
            const xm = try host_side.made(mlx.mlx_array_new_data(x_h.ptr, &.{ @intCast(rows), @intCast(in_dim) }, 2, dt));
            defer _ = mlx.mlx_array_free(xm);
            const ym = if (bounds) |b|
                try projectRowsSegmented(s, xm, tr, suh, svh, b, exact_wide)
            else
                try projectRows(s, xm, tr, suh, svh, exact_wide);
            defer _ = mlx.mlx_array_free(ym);
            many_cs[made_m] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&many_cs[made_m], ym, false, s));
            many_rows[made_m] = rows;
            try mlx.check(mlx.mlx_vector_array_append_value(ev, many_cs[made_m]));
            made_m += 1;
        }
    }

    try mlx.check(mlx.mlx_eval(ev));
    const u16Ptr = struct {
        fn get(arr: mlx.mlx_array, count: usize, d: mlx.mlx_dtype) ![]const u16 {
            const ptr: [*]const u16 = switch (d) {
                .float16 => @ptrCast(mlx.mlx_array_data_float16(arr) orelse return error.F16Unreadable),
                .bfloat16 => mlx.mlx_array_data_bfloat16(arr) orelse return error.Unreadable,
                else => unreachable,
            };
            return ptr[0..count];
        }
    }.get;
    const alone_flat = try u16Ptr(y1_c, max_rows * out_dim, dt);
    const alone = try alloc.alloc([]const u16, max_rows);
    for (alone, 0..) |*a, r| a.* = alone_flat[r * out_dim ..][0..out_dim];
    for (0..made_m) |mi| {
        const rows = many_rows[mi];
        try expectRowsMatch(alone, try u16Ptr(many_cs[mi], rows * out_dim, dt), rows, out_dim, bounds, segs);
    }
}

pub fn testCase14() !void {
    const t = std.testing;
    const exact_wide: Mode = .{ .exact = true, .wide = true };
    const tuned = [_]struct { in: c_int, out: c_int, kph: c_int, nsplit: c_int, ultra_kph: c_int, ultra_nsplit: c_int }{
        .{ .in = 6144, .out = 2560, .kph = 4, .nsplit = 6, .ultra_kph = 1, .ultra_nsplit = 16 },
        .{ .in = 2560, .out = 16384, .kph = 4, .nsplit = 5, .ultra_kph = 1, .ultra_nsplit = 5 },
        .{ .in = 2560, .out = 13312, .kph = 4, .nsplit = 5, .ultra_kph = 1, .ultra_nsplit = 5 },
        .{ .in = 2560, .out = 248320, .kph = 2, .nsplit = 1, .ultra_kph = 1, .ultra_nsplit = 1 },
    };
    const shared_shapes = [_][2]c_int{ .{ 2560, 1280 }, .{ 640, 2560 } };

    // 1. Host geometry contract on M5 Max (g17s): tuned splits, NAX on (including 2560 -> 248320), UNR=2, tgrp=4,
    //    chunk=256 at rows=16; groups > 1 does not match; shared-expert shapes stay on kph == 1, nsplit >= 2 across rows 1..16.
    {
        const prof = device.withProfile(device.Profile.from("g17s", .{ .major = 26, .minor = 2 }, false));
        defer prof.end();
        for ([_]c_int{ 64, 96 }) |n| {
            for (tuned) |c| {
                for (1..@as(usize, @intCast(NAX_ROWS_MAX)) + 1) |rows| {
                    const g = rowsGeometry(c.in, c.out, @intCast(rows), 1, n, exact_wide);
                    try t.expect(g.nax);
                    try t.expectEqual(@as(c_int, 4), g.tgrp);
                    try t.expectEqual(c.kph, g.kph);
                    try t.expectEqual(c.nsplit, g.nsplit);
                    try t.expectEqual(@as(c_int, 2), g.unr);
                    try t.expectEqual(c.nsplit == 1, rowsFolds(g));
                    try t.expectEqual(@as(c_int, 0), @rem(g.chunk, 128));
                    if (rows == @as(usize, @intCast(ROWS_NAX_BF16_MAX))) try t.expectEqual(@as(c_int, 256), g.chunk);
                    if (rows == @as(usize, @intCast(NAX_ROWS_MAX))) try t.expectEqual(@as(c_int, 128), g.chunk);
                }
                const g2 = rowsGeometry(c.in, c.out, 1, 2, n, exact_wide);
                try t.expect(g2.nax);
                try t.expectEqual(@as(c_int, 1), g2.kph);
            }
            for (shared_shapes) |sh| {
                for (1..@as(usize, @intCast(NAX_ROWS_MAX)) + 1) |rows| {
                    const g = rowsGeometry(sh[0], sh[1], @intCast(rows), 1, n, exact_wide);
                    try t.expect(g.nax);
                    try t.expectEqual(@as(c_int, 4), g.tgrp);
                    try t.expectEqual(@as(c_int, 2), g.unr);
                    try t.expectEqual(@as(c_int, 1), g.kph);
                    try t.expect(g.nsplit >= 2);
                    try t.expect(!rowsFolds(g));
                }
            }
        }
    }

    // 2. Host geometry contract on M5 Ultra (g17d): unmeasured Flash-Next shapes keep the fallback heuristic splits.
    {
        const prof = device.withProfile(device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
        defer prof.end();
        for ([_]c_int{ 64, 96 }) |n| {
            for (tuned) |c| {
                for (1..@as(usize, @intCast(NAX_ROWS_MAX)) + 1) |rows| {
                    const g = rowsGeometry(c.in, c.out, @intCast(rows), 1, n, exact_wide);
                    try t.expect(g.nax);
                    try t.expectEqual(c.ultra_kph, g.kph);
                    try t.expectEqual(c.ultra_nsplit, g.nsplit);
                    try t.expectEqual(c.ultra_nsplit == 1, rowsFolds(g));
                }
            }
            for (shared_shapes) |sh| {
                const g = rowsGeometry(sh[0], sh[1], 1, 1, n, exact_wide);
                try t.expect(g.nax);
                try t.expectEqual(@as(c_int, 1), g.kph);
                try t.expect(g.nsplit >= 2);
            }
        }
    }

    // 3. SIMD-only profile: NAX stays off across all Flash-Next and shared-expert shapes.
    {
        const prof = device.withProfile(device.simdOnly());
        defer prof.end();
        for ([_]c_int{ 64, 96 }) |n| {
            for (tuned) |c| {
                for ([_]c_int{ 1, 8, NAX_ROWS_MAX }) |rows| {
                    const g = rowsGeometry(c.in, c.out, rows, 1, n, exact_wide);
                    try t.expect(!g.nax);
                }
            }
            for (shared_shapes) |sh| {
                const g = rowsGeometry(sh[0], sh[1], 1, 1, n, exact_wide);
                try t.expect(!g.nax);
            }
        }
    }

    // 4. GPU per-row byte identity across rows 1..16 (including chunk=256 and 32,768 B PART_F SRAM cap),
    //    K6/K4, bf16/f16, static + pr.dyn_rows, and Cooler mlx.engine.stream() (ROW_CAP=16 metallib FC path).
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    // Unsegmented, segmented, and folded shapes on both Cooler's engine stream (precompiled sushi.metallib: full row
    // sweep across every shape) and MLX's stream (orthogonal sweep covering all 4 geometry classes, K6/bf16 & K4/f16,
    // static & pr.dyn_rows, and every boundary row count 1..32 without redundant JIT specializations).
    const max_rows: usize = @intCast(NAX_ROWS_MAX);
    const bf16_max: usize = @intCast(ROWS_NAX_BF16_MAX);
    const full_rows = [_]usize{ 2, 9, bf16_max, 17, max_rows };
    const full_dyn = [_]usize{ 1, 2, 9, bf16_max };
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    // Cooler (precompiled sushi.metallib): full 1..32 row sweep across all unsegmented, segmented, and folded shapes.
    {
        const prev_eng = mlx.engine.enabled;
        defer mlx.engine.enabled = prev_eng;
        mlx.engine.enabled = true;
        const es = mlx.engine.stream();
        const scope = mlx.engine.enter(es);
        defer scope.end();

        try checkFlashNextParity(t.allocator, es, 6144, 2560, 96, .bfloat16, null, 1, 0x9401, &full_rows, &full_dyn);
        try checkFlashNextParity(t.allocator, es, 6144, 2560, 64, .float16, null, 1, 0x9411, &full_rows, &.{});
        try checkFlashNextParity(t.allocator, es, 2560, 16384, 96, .bfloat16, .{ 10240, 16384, 16384 }, 2, 0x9402, &full_rows, &full_dyn);
        try checkFlashNextParity(t.allocator, es, 2560, 16384, 64, .float16, .{ 10240, 16384, 16384 }, 2, 0x9412, &full_rows, &.{});
        try checkFlashNextParity(t.allocator, es, 2560, 13312, 96, .bfloat16, .{ 12288, 12800, 13312 }, 3, 0x9403, &full_rows, &full_dyn);
        try checkFlashNextParity(t.allocator, es, 2560, 13312, 64, .float16, .{ 12288, 12800, 13312 }, 3, 0x9413, &full_rows, &.{});
        {
            pr.nax_geom_force = .{ .kph = 2, .nsplit = 1 };
            defer pr.nax_geom_force = null;
            try checkFlashNextParity(t.allocator, es, 2560, 256, 96, .bfloat16, null, 1, 0x9404, &full_rows, &full_dyn);
            try checkFlashNextParity(t.allocator, es, 2560, 256, 64, .float16, null, 1, 0x9414, &full_rows, &.{});
        }
    }

    // MLX JIT: orthogonal cover across all 3 geometry classes (unseg, segmented, folded), K6/bf16 & K4/f16,
    // and both static & pr.dyn_rows (Cooler above covers all 8 shapes across 1..32 rows and full pr.dyn_rows).
    {
        const prev_eng = mlx.engine.enabled;
        defer mlx.engine.enabled = prev_eng;
        mlx.engine.enabled = false;
        const ms = mlx.gpuStream();
        const scope = mlx.engine.enter(ms);
        defer scope.end();

        try checkFlashNextParity(t.allocator, ms, 6144, 2560, 96, .bfloat16, null, 1, 0x9401, &.{ bf16_max, max_rows }, &.{ 2, bf16_max });
        try checkFlashNextParity(t.allocator, ms, 2560, 13312, 64, .float16, .{ 12288, 12800, 13312 }, 3, 0x9413, &.{bf16_max}, &.{});
        {
            pr.nax_geom_force = .{ .kph = 2, .nsplit = 1 };
            defer pr.nax_geom_force = null;
            try checkFlashNextParity(t.allocator, ms, 2560, 256, 96, .bfloat16, null, 1, 0x9404, &.{bf16_max}, &.{9});
        }
    }
}

pub fn testCase15() !void {
    const decode = kernels.activeDecode();
    defer kernels.setDecodeParams(decode);
    kernels.setDecodeParams(.{ .codebook = .alpha });
    const geom: RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 5, .chunk = 256, .nax = true, .unr = 2 };
    const cases = [_]struct { arch: []const u8, out_dim: c_int, tgrp: c_int }{
        .{ .arch = "applegpu_g17d", .out_dim = 8192, .tgrp = 4 },
        .{ .arch = "applegpu_g17d", .out_dim = 16384, .tgrp = 8 },
        .{ .arch = "applegpu_g17s", .out_dim = 8192, .tgrp = 8 },
    };
    for (cases) |case| {
        const profile = device.withProfile(device.Profile.from(case.arch, .{ .major = 26, .minor = 2 }, false));
        defer profile.end();
        const l: RowsLaunch = .{ .in_dim = 1280, .out_dim = case.out_dim, .rows = 1, .groups = 1, .n = 80, .out_dt = .bfloat16 };
        try std.testing.expectEqual(case.tgrp, widenedNaxGeometry(mlx.engine.stream(), l, geom).tgrp);
    }
}

pub fn testCase16() !void {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    kernels.setDecodeParams(dec);

    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    mlx.engine.enabled = true;
    const es = mlx.engine.stream();
    const eng = mlx.engine.enter(es);
    defer eng.end();

    const Shape = struct { in: usize, out: usize, groups: usize, n: u32, dt: mlx.mlx_dtype };
    const shapes = [_]Shape{
        .{ .in = 512, .out = 512, .groups = 1, .n = 96, .dt = .bfloat16 },
        .{ .in = 512, .out = 512, .groups = 1, .n = 96, .dt = .float32 },
        .{ .in = 256, .out = 512, .groups = 8, .n = 96, .dt = .bfloat16 },
    };
    const mode_i8: Mode = .{ .exact = true, .wide = true, .i8_row32 = true };
    const mode_bf16: Mode = .{ .exact = true, .wide = true, .i8_row32 = false };

    beginRow32Scope();
    defer endRow32Scope();

    for (shapes, 0..) |sh, si| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const rig = try RowsRig.init(a, 0x3281 + si, sh.in, sh.out, sh.groups, sh.n);
        const rate: exl3.Rate = .{ .n = sh.n };
        const tr = try host_side.made(mlx.mlx_array_new_data(rig.tr.ptr, &[_]c_int{ @intCast(sh.groups), @intCast(sh.in / 16), @intCast(sh.out / 16), @intCast(rate.halfwords()) }, 4, .uint16));
        defer _ = mlx.mlx_array_free(tr);
        const suh = try host_side.made(mlx.mlx_array_new_data(rig.suh.ptr, &[_]c_int{ @intCast(sh.groups), @intCast(sh.in) }, 2, .float16));
        defer _ = mlx.mlx_array_free(suh);
        const svh = try host_side.made(mlx.mlx_array_new_data(rig.svh.ptr, &[_]c_int{ @intCast(sh.groups), @intCast(sh.out) }, 2, .float16));
        defer _ = mlx.mlx_array_free(svh);

        for ([_]usize{ 17, 24, 32 }) |rows| {
            const xs = try a.alloc(u16, sh.groups * rows * sh.in);
            const pool: usize = @intCast(NAX_ROWS_MAX);
            for (0..sh.groups) |g| @memcpy(xs[g * rows * sh.in ..][0 .. rows * sh.in], rig.xh[g * pool * sh.in ..][0 .. rows * sh.in]);
            const x16 = try host_side.made(mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ @intCast(sh.groups * rows), @intCast(sh.in) }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, x16, sh.dt, es));
            try mlx.check(mlx.mlx_array_eval(x));

            try t.expect(projectRowsI8Serves(x, tr, suh, svh, mode_i8));
            const y_i8 = try projectRows(es, x, tr, suh, svh, mode_i8);
            defer _ = mlx.mlx_array_free(y_i8);
            const y_bf = try projectRows(es, x, tr, suh, svh, mode_bf16);
            defer _ = mlx.mlx_array_free(y_bf);
            try t.expectEqual(sh.dt, mlx.mlx_array_dtype(y_i8));
            try t.expectEqual(sh.dt, mlx.mlx_array_dtype(y_bf));

            var y_i8_f32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_i8_f32);
            try mlx.check(mlx.mlx_astype(&y_i8_f32, y_i8, .float32, es));
            try mlx.check(mlx.mlx_array_eval(y_i8_f32));
            var y_bf_f32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_bf_f32);
            try mlx.check(mlx.mlx_astype(&y_bf_f32, y_bf, .float32, es));
            try mlx.check(mlx.mlx_array_eval(y_bf_f32));

            const n_elem = sh.groups * rows * sh.out;
            const a_ptr = mlx.mlx_array_data_float32(y_i8_f32).?;
            const b_ptr = mlx.mlx_array_data_float32(y_bf_f32).?;
            var err_sq: f64 = 0;
            var ref_sq: f64 = 0;
            for (0..n_elem) |i| {
                try t.expect(std.math.isFinite(a_ptr[i]));
                const d = @as(f64, a_ptr[i]) - @as(f64, b_ptr[i]);
                err_sq += d * d;
                ref_sq += @as(f64, b_ptr[i]) * @as(f64, b_ptr[i]);
            }
            const rel_rms = @sqrt(err_sq / @max(ref_sq, 1e-12));
            try t.expect(rel_rms < 0.03);
        }
    }

    // Vocab-head (`lm_head`) monotonicity: with `lm_head_nax = false, i8_row32 = true` when INT8 is unavailable
    // (`int8_prefill_force = false`), `rowsGeometry` stays SIMD (`g.nax == false`) at both 24 rows and 8-row chunks
    // so `projectRows` falls back cleanly to 3x8 SIMD chunking without `error.BadExl3Shape`.
    {
        const lm_mode: Mode = .{ .exact = true, .wide = true, .lm_head_nax = false, .i8_row32 = true };
        for ([_][2]c_int{ .{ 5120, 129280 }, .{ 3072, 120832 } }) |vh| {
            try t.expect(!rowsGeometry(vh[0], vh[1], 24, 1, 32, lm_mode).nax);
            try t.expect(!rowsGeometry(vh[0], vh[1], 8, 1, 32, lm_mode).nax);
        }
        const prev_i8 = kernels.int8_prefill_force;
        defer kernels.int8_prefill_force = prev_i8;
        kernels.int8_prefill_force = false;
        const in_d: c_int = 3072;
        const out_d: c_int = 120832;
        const rows_v: c_int = 24;
        var x_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_v);
        try mlx.check(mlx.mlx_zeros(&x_v, &[_]c_int{ rows_v, in_d }, 2, .bfloat16, es));
        var tr_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tr_v);
        try mlx.check(mlx.mlx_zeros(&tr_v, &[_]c_int{ 1, @divExact(in_d, 16), @divExact(out_d, 16), 32 }, 4, .uint16, es));
        var suh_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(suh_v);
        try mlx.check(mlx.mlx_zeros(&suh_v, &[_]c_int{ 1, in_d }, 2, .float16, es));
        var svh_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(svh_v);
        try mlx.check(mlx.mlx_zeros(&svh_v, &[_]c_int{ 1, out_d }, 2, .float16, es));
        try t.expect(!projectRowsI8Serves(x_v, tr_v, suh_v, svh_v, lm_mode));
        const y_v = try projectRows(es, x_v, tr_v, suh_v, svh_v, lm_mode);
        defer _ = mlx.mlx_array_free(y_v);
        try mlx.check(mlx.mlx_array_eval(y_v));
        try t.expectEqualSlices(c_int, &.{ rows_v, out_d }, mlx.getShape(y_v));
    }
}

pub fn testCase17() !void {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    // 1. Predicate checks: admits BF16 .stored at rows=1..3, groups=1 and grouped banks; rejects grouped through launches,
    //    tgrp>4, pair1, rows>PROJECT_ROWS_MAX.
    const g_smat: RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 5, .chunk = 512, .smat = true };
    const g_simd42: RowsGeom = .{ .tgrp = 4, .kph = 2, .nsplit = 4, .chunk = 512 };
    const l_bf: RowsLaunch = .{ .in_dim = 2560, .out_dim = 16384, .rows = 3, .groups = 1, .n = 80, .out_dt = .bfloat16, .thru = false };
    try t.expect(countedFits(es, l_bf, g_smat, .stored));
    try t.expect(!countedFits(es, l_bf, g_smat, .thru));
    const l_q4: RowsLaunch = .{ .in_dim = 4096, .out_dim = 2048, .rows = 3, .groups = 1, .n = 96, .out_dt = .bfloat16, .thru = false };
    try t.expect(countedFits(es, l_q4, g_simd42, .stored));
    var g_simd42_fold = g_simd42;
    g_simd42_fold.nsplit = 1;
    try t.expect(!countedFits(es, l_q4, g_simd42_fold, .stored));
    var bad_l = l_bf;
    bad_l.groups = 2;
    try t.expect(countedFits(es, bad_l, g_smat, .stored));
    bad_l.thru = true;
    bad_l.out_dt = .float32;
    try t.expect(!countedFits(es, bad_l, g_smat, .thru));
    bad_l = l_bf;
    bad_l.out_dt = .float16;
    try t.expect(!countedFits(es, bad_l, g_smat, .stored));
    bad_l = l_bf;
    bad_l.rows = PROJECT_ROWS_MAX + 1;
    try t.expect(!countedFits(es, bad_l, g_smat, .stored));
    var bad_g = g_smat;
    bad_g.tgrp = 8;
    try t.expect(!countedFits(es, l_bf, bad_g, .stored));
    kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
    try t.expect(!countedFits(es, l_bf, g_smat, .stored));
    kernels.setDecodeParams(dec);

    // 2. Bit-exact BF16 parity + dispatch drop across unsegmented and SB1..SB3 segmented shapes on both SIMD and NAX.
    const Case = struct { in: usize, out: usize, n: u32, segs: usize, bounds: [3]c_int };
    const cases = [_]Case{
        .{ .in = 640, .out = 2560, .n = 80, .segs = 1, .bounds = .{ 2560, 2560, 2560 } },
        .{ .in = 2560, .out = 16384, .n = 80, .segs = 2, .bounds = .{ 10240, 16384, 16384 } },
        .{ .in = 2560, .out = 13312, .n = 80, .segs = 3, .bounds = .{ 12288, 12800, 13312 } },
        .{ .in = 2048, .out = 9216, .n = 80, .segs = 3, .bounds = .{ 4096, 8192, 9216 } },
        .{ .in = 4096, .out = 2048, .n = 96, .segs = 1, .bounds = .{ 2048, 2048, 2048 } },
        .{ .in = 2048, .out = 640, .n = 96, .segs = 1, .bounds = .{ 640, 640, 640 } },
    };
    const arms: []const bool = if (kernels.gemmNaxOn()) &.{ false, true } else &.{false};
    for (arms) |want_nax| {
        const dev_scope = device.forceMatrix(want_nax);
        defer dev_scope.end();
        for (cases, 0..) |c, ci| {
            var arena = std.heap.ArenaAllocator.init(t.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var prng = std.Random.DefaultPrng.init(0xbc10 + ci + @as(u64, @intFromBool(want_nax)) * 100);
            const rnd = prng.random();
            const tr_h = try a.alloc(u16, (c.in / 16) * (c.out / 16) * c.n);
            rnd.bytes(std.mem.sliceAsBytes(tr_h));
            const su_h = try a.alloc(u16, c.segs * c.in);
            const sv_h = try a.alloc(u16, c.out);
            for ([2][]u16{ su_h, sv_h }) |v| for (v) |*e| {
                const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
                e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
            };
            const tr = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &.{ 1, @divExact(@as(c_int, @intCast(c.in)), 16), @divExact(@as(c_int, @intCast(c.out)), 16), @intCast(c.n) }, 4, .uint16));
            defer _ = mlx.mlx_array_free(tr);
            const suh = try host_side.made(mlx.mlx_array_new_data(su_h.ptr, &.{ @intCast(c.segs), @intCast(c.in) }, 2, .float16));
            defer _ = mlx.mlx_array_free(suh);
            const svh = try host_side.made(mlx.mlx_array_new_data(sv_h.ptr, &.{ 1, @intCast(c.out) }, 2, .float16));
            defer _ = mlx.mlx_array_free(svh);

            for ([_]c_int{ 1, COUNTED_ROWS_MAX, COUNTED_ROWS_MAX + 1 }) |rows| {
                const x_h = try a.alloc(u16, @as(usize, @intCast(rows)) * c.in);
                for (x_h) |*v| v.* = bf16FromF32(rnd.float(f32) * 2 - 1);
                const x = try host_side.made(mlx.mlx_array_new_data(x_h.ptr, &.{ rows, @intCast(c.in) }, 2, .bfloat16));
                defer _ = mlx.mlx_array_free(x);
                const g = rowsGeometry(@intCast(c.in), @intCast(c.out), rows, 1, @intCast(c.n), .{ .exact = true, .wide = true });
                const l: RowsLaunch = .{ .in_dim = @intCast(c.in), .out_dim = @intCast(c.out), .rows = rows, .groups = 1, .n = c.n, .out_dt = .bfloat16 };

                const b_arg: ?[3]c_int = if (c.segs > 1) c.bounds else null;
                const d0 = kernels.fusedDispatchCount();
                const ref = try launchRows(es, x, tr, suh, svh, l, g, try rowsKernel(g), b_arg, null);
                defer _ = mlx.mlx_array_free(ref);
                const d_ref = kernels.fusedDispatchCount() - d0;
                try t.expectEqual(@as(u32, 2), d_ref);

                const d1 = kernels.fusedDispatchCount();
                const got = if (c.segs > 1)
                    try projectRowsSegmented(es, x, tr, suh, svh, c.bounds, .{ .exact = true, .wide = true })
                else
                    try projectRows(es, x, tr, suh, svh, .{ .exact = true, .wide = true });
                defer _ = mlx.mlx_array_free(got);
                const d_got = kernels.fusedDispatchCount() - d1;
                if (rows <= COUNTED_ROWS_MAX) {
                    try t.expectEqual(@as(u32, 0), d_got);
                } else {
                    try t.expectEqual(@as(u32, 2), d_got);
                }

                const ev = mlx.mlx_vector_array_new_data(&.{ ref, got }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const n_elem = @as(usize, @intCast(rows)) * c.out;
                const r_ptr = mlx.mlx_array_data_bfloat16(ref) orelse return error.Unreadable;
                const g_ptr = mlx.mlx_array_data_bfloat16(got) orelse return error.Unreadable;
                try t.expectEqualSlices(u16, r_ptr[0..n_elem], g_ptr[0..n_elem]);
            }
        }
    }
}

pub fn testCase18() !void {
    const t = std.testing;
    try mlx.requireGpu();
    const simd_scope = device.forceMatrix(false);
    defer simd_scope.end();

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    // 1. 1-vs-N bit identity across rows 1..8 on all four Qwen4-MoE trunk shapes (including folded 2048->12288).
    const scalar_rows = [_]usize{ 2, 4, 8 };
    try checkFlashNextParity(t.allocator, es, 2048, 12288, 96, .bfloat16, .{ 4096, 8192, 12288 }, 3, 0xb401, &scalar_rows, &.{});
    try checkFlashNextParity(t.allocator, es, 4096, 2048, 96, .bfloat16, null, 1, 0xb402, &scalar_rows, &.{});
    try checkFlashNextParity(t.allocator, es, 2048, 9216, 96, .bfloat16, .{ 4096, 8192, 9216 }, 3, 0xb403, &scalar_rows, &.{});
    try checkFlashNextParity(t.allocator, es, 2048, 640, 96, .bfloat16, null, 1, 0xb404, &scalar_rows, &.{});

    // 2. Folded 2048->12288 single-dispatch + F32 parity vs ROWS_SMAT reference across segmented SB1..SB3.
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xb410);
    const rnd = prng.random();
    const in_d: usize = 2048;
    const out_d: usize = 12288;
    const n: u32 = 96;
    const bounds = [3]c_int{ 4096, 8192, 12288 };
    const tr_h = try a.alloc(u16, (in_d / 16) * (out_d / 16) * n);
    rnd.bytes(std.mem.sliceAsBytes(tr_h));
    const su_h = try a.alloc(u16, 3 * in_d);
    const sv_h = try a.alloc(u16, out_d);
    for ([2][]u16{ su_h, sv_h }) |v| for (v) |*e| {
        const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
        e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
    };
    const tr = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &.{ 1, in_d / 16, out_d / 16, n }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr);
    const suh = try host_side.made(mlx.mlx_array_new_data(su_h.ptr, &.{ 3, in_d }, 2, .float16));
    defer _ = mlx.mlx_array_free(suh);
    const svh = try host_side.made(mlx.mlx_array_new_data(sv_h.ptr, &.{ 1, out_d }, 2, .float16));
    defer _ = mlx.mlx_array_free(svh);

    const x_h = try a.alloc(f32, 2 * in_d);
    for (x_h) |*v| v.* = rnd.float(f32) * 2 - 1;
    const xf = try host_side.made(mlx.mlx_array_new_data(x_h.ptr, &.{ 2, in_d }, 2, .float32));
    defer _ = mlx.mlx_array_free(xf);
    var xb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xb);
    try mlx.check(mlx.mlx_astype(&xb, xf, .bfloat16, es));

    const g_fold = rowsGeometry(in_d, out_d, 2, 1, n, .{ .exact = true, .wide = true });
    try t.expect(!g_fold.nax and !g_fold.smat and g_fold.tgrp == 4 and g_fold.kph == 2 and g_fold.nsplit == 1 and rowsFolds(g_fold));
    const d0 = kernels.fusedDispatchCount();
    const y_fold = try projectRowsSegmented(es, xb, tr, suh, svh, bounds, .{ .exact = true, .wide = true });
    defer _ = mlx.mlx_array_free(y_fold);
    try t.expectEqual(@as(u32, 1), kernels.fusedDispatchCount() - d0);

    pr.smat_force = true;
    defer pr.smat_force = null;
    const y_ref = try projectRowsSegmented(es, xb, tr, suh, svh, bounds, .{ .exact = true, .wide = true });
    defer _ = mlx.mlx_array_free(y_ref);

    var y_fold_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_fold_f);
    var y_ref_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_ref_f);
    try mlx.check(mlx.mlx_astype(&y_fold_f, y_fold, .float32, es));
    try mlx.check(mlx.mlx_astype(&y_ref_f, y_ref, .float32, es));
    const ev = mlx.mlx_vector_array_new_data(&.{ y_fold_f, y_ref_f }, 2);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    const got_f = (mlx.mlx_array_data_float32(y_fold_f) orelse return error.Unreadable)[0 .. 2 * out_d];
    const ref_f = (mlx.mlx_array_data_float32(y_ref_f) orelse return error.Unreadable)[0 .. 2 * out_d];
    var sum_sq_err: f64 = 0;
    var sum_sq_ref: f64 = 0;
    for (ref_f, got_f) |rf, gf| {
        try t.expect(std.math.isFinite(gf));
        const d: f64 = @as(f64, gf) - @as(f64, rf);
        sum_sq_err += d * d;
        sum_sq_ref += @as(f64, rf) * @as(f64, rf);
    }
    const rel_rmse = std.math.sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
    try t.expect(rel_rmse < 1e-2);
}

pub fn testCase19() !void {
    const t = std.testing;
    try mlx.requireGpu();
    const simd_scope = device.forceMatrix(false);
    defer simd_scope.end();

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    // 1. 1-vs-N bit identity across rows 1..16 (static + pr.dyn_rows) on 2560/2048 trunk shapes at N=80 (k=5) and N=96 (k=6):
    //    default policy keeps 1..8 on scalar SIMD and auto-engages ROWS_SMAT at 9..16 (and 1..16 on shared-expert shapes);
    //    `pr.smat_force = true` exercises ROWS_SMAT across the entire 1..16 range.
    const smat_rows = [_]usize{ 2, 8, 9, 16 };
    const smat_dyn = [_]usize{ 1, 8, 9, 16 };
    // Auto-engaged shared-expert shape (`640 -> 2560`) holds 1-vs-16 bit identity without `pr.smat_force`.
    try t.expect(rowsGeometry(640, 2560, 1, 1, 80, .{ .exact = true, .wide = true }).smat);
    try t.expect(!rowsGeometry(2560, 16384, 8, 1, 80, .{ .exact = true, .wide = true }).smat);
    try t.expect(rowsGeometry(2560, 16384, 9, 1, 80, .{ .exact = true, .wide = true }).smat);
    try checkFlashNextParity(t.allocator, es, 640, 2560, 80, .bfloat16, null, 1, 0xa300, &smat_rows, &smat_dyn);
    {
        pr.smat_force = true;
        defer pr.smat_force = null;
        try checkFlashNextParity(t.allocator, es, 2560, 16384, 80, .bfloat16, .{ 10240, 16384, 16384 }, 2, 0xa301, &smat_rows, &smat_dyn);
        try checkFlashNextParity(t.allocator, es, 6144, 2560, 80, .bfloat16, null, 1, 0xa302, &smat_rows, &smat_dyn);
        try checkFlashNextParity(t.allocator, es, 2560, 13312, 80, .bfloat16, .{ 12288, 12800, 13312 }, 3, 0xa303, &smat_rows, &.{});
        try checkFlashNextParity(t.allocator, es, 2048, 9216, 80, .bfloat16, .{ 4096, 8192, 9216 }, 3, 0xa304, &smat_rows, &smat_dyn);
        try checkFlashNextParity(t.allocator, es, 4096, 2048, 80, .bfloat16, null, 1, 0xa305, &smat_rows, &.{});
        try checkFlashNextParity(t.allocator, es, 2048, 12288, 96, .bfloat16, null, 1, 0xa306, &smat_rows, &.{});
        pr.nax_geom_force = .{ .kph = 1, .nsplit = 1 };
        defer pr.nax_geom_force = null;
        try checkFlashNextParity(t.allocator, es, 2560, 256, 80, .bfloat16, null, 1, 0xa307, &smat_rows, &smat_dyn);
    }

    // 2. F32 numerical parity (<1e-2 max abs diff vs scalar SIMD F32 reference) across rates N in {32, 48, 64, 80, 96} and rows 1..16.
    const exact_wide: Mode = .{ .exact = true, .wide = true };
    for ([_]u32{ 32, 48, 64, 80, 96 }, 0..) |n, ni| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const in_d: usize = 512;
        const out_d: usize = 512;
        const rig = try RowsRig.init(a, 0xa400 + ni, in_d, out_d, 1, n);
        const up = try RowsRig.Uploaded.init(rig);
        defer up.deinit();

        for ([_]usize{ 1, 8, 9, 16 }) |rows| {
            const x16 = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &.{ @intCast(rows), @intCast(in_d) }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16);
            var xf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xf);
            try mlx.check(mlx.mlx_astype(&xf, x16, .float32, es));

            pr.smat_force = if (rows > PROJECT_ROWS_MAX) null else true;
            const y_smat = try projectRows(es, xf, up.tr, up.suh, up.svh, exact_wide);
            defer _ = mlx.mlx_array_free(y_smat);

            pr.smat_force = false;
            defer pr.smat_force = null;
            const y_ref = try projectRows(es, xf, up.tr, up.suh, up.svh, exact_wide);
            defer _ = mlx.mlx_array_free(y_ref);

            const ev = mlx.mlx_vector_array_new_data(&.{ y_smat, y_ref }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const n_elem = rows * out_d;
            const got_f = (mlx.mlx_array_data_float32(y_smat) orelse return error.Unreadable)[0..n_elem];
            const ref_f = (mlx.mlx_array_data_float32(y_ref) orelse return error.Unreadable)[0..n_elem];
            var max_diff: f32 = 0;
            for (ref_f, got_f) |rf, gf| {
                try t.expect(std.math.isFinite(gf));
                const d = @abs(rf - gf);
                if (d > max_diff) max_diff = d;
            }
            try t.expect(max_diff < 1e-2);
        }
    }
}

pub fn testCase20() !void {
    const t = std.testing;
    try mlx.requireGpu();

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Shared-expert shape 640 -> 2560 where off-NAX policy.rowsGeometry auto-enables g.smat = true for rows 1..16.
    const rig = try RowsRig.init(a, 0x9901, 640, 2560, 1, 80);
    const up = try RowsRig.Uploaded.init(rig);
    defer up.deinit();

    // 1. Off-NAX auto-SMAT: thru & pend across rows 1..16 (ROW_CAP=16 parity), plus counted predicate tightening.
    {
        const simd_scope = device.forceMatrix(false);
        defer simd_scope.end();

        const g1 = rowsGeometry(640, 2560, 1, 1, 80, .{ .exact = true, .wide = true });
        try t.expect(g1.smat and !g1.nax);

        // 1A: SMAT thru_bf16 across rows 1, 4, 8, 9, 16 matches cast_f32(projectRows(cast_bf16(xf))) bit-for-bit on ALL rows.
        for ([_]c_int{ 1, 4, 8, 9, 16 }) |rows| {
            const x16 = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &.{ rows, 640 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16);
            var xf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xf);
            try mlx.check(mlx.mlx_astype(&xf, x16, .float32, es));
            var xbf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf);
            try mlx.check(mlx.mlx_astype(&xbf, xf, .bfloat16, es));

            const y_smat = try projectRows(es, xf, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true, .thru_bf16 = true });
            defer _ = mlx.mlx_array_free(y_smat);
            const y_bf = try projectRows(es, xbf, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(y_bf);
            var y_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_ref);
            try mlx.check(mlx.mlx_astype(&y_ref, y_bf, .float32, es));

            const ev = mlx.mlx_vector_array_new_data(&.{ y_smat, y_ref }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const n_elem: usize = @intCast(rows * 2560);
            const got = (mlx.mlx_array_data_float32(y_smat) orelse return error.Unreadable)[0..n_elem];
            const ref = (mlx.mlx_array_data_float32(y_ref) orelse return error.Unreadable)[0..n_elem];
            var any_nz = false;
            for (got) |v| {
                try t.expect(std.math.isFinite(v));
                if (v != 0) any_nz = true;
            }
            try t.expect(any_nz);
            try t.expectEqualSlices(f32, ref, got);
        }

        // 1B/1C/1D: SMAT countedFits rejects .thru, .stored (thru=true), .normed, and pairFits.
        {
            const l_thru: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = 1, .groups = 1, .n = 80, .out_dt = .float32, .thru = true };
            try t.expect(!countedFits(es, l_thru, g1, .thru));
            try t.expect(!countedFits(es, l_thru, g1, .stored));
            try t.expect(!pairFits(es, l_thru, g1));

            var nw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nw);
            try mlx.check(mlx.mlx_ones(&nw, &.{2560}, 1, .bfloat16, es));
            var eps_v = [_]f32{1e-6};
            const eps = try host_side.made(mlx.mlx_array_new_data(&eps_v, &.{1}, 1, .float32));
            defer _ = mlx.mlx_array_free(eps);
            const norm: Norm = .{ .w = nw, .eps = eps, .cols = 2560 };
            try t.expect(!countedFits(es, l_thru, g1, .{ .normed = norm }));

            // Direct BF16 .stored and .f32_out still fit at rows=1..4 on SMAT and match launchRows bit-for-bit.
            for ([_]c_int{ 1, 4 }) |rows| {
                const gr = rowsGeometry(640, 2560, rows, 1, 80, .{ .exact = true, .wide = true });
                try t.expect(gr.smat and !gr.nax);
                const x16 = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &.{ rows, 640 }, 2, .float16));
                defer _ = mlx.mlx_array_free(x16);
                var xbf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(xbf);
                try mlx.check(mlx.mlx_astype(&xbf, x16, .bfloat16, es));

                const l_st: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = rows, .groups = 1, .n = 80, .out_dt = .bfloat16 };
                try t.expect(countedFits(es, l_st, gr, .stored));
                const y_st = (try launchRowsCounted(es, xbf, up.tr, up.suh, up.svh, l_st, gr, .stored)).?;
                defer _ = mlx.mlx_array_free(y_st);
                const r_st = try launchRows(es, xbf, up.tr, up.suh, up.svh, l_st, gr, try rowsKernel(gr), null, null);
                defer _ = mlx.mlx_array_free(r_st);

                const l_f32: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = rows, .groups = 1, .n = 80, .in_dt = .bfloat16, .out_dt = .float32 };
                try t.expect(countedFits(es, l_f32, gr, .f32_out));
                const y_f32 = (try launchRowsCounted(es, xbf, up.tr, up.suh, up.svh, l_f32, gr, .f32_out)).?;
                defer _ = mlx.mlx_array_free(y_f32);
                const r_f32 = try launchRows(es, xbf, up.tr, up.suh, up.svh, l_f32, gr, try rowsKernel(gr), null, null);
                defer _ = mlx.mlx_array_free(r_f32);

                const ev = mlx.mlx_vector_array_new_data(&.{ y_st, r_st, y_f32, r_f32 }, 4);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const n_elem: usize = @intCast(rows * 2560);
                try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(r_st) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_bfloat16(y_st) orelse return error.Unreadable)[0..n_elem]);
                try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(r_f32) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_float32(y_f32) orelse return error.Unreadable)[0..n_elem]);
            }
        }

        // 1E: SMAT pending (`launchRowsFrom`) across rows 1, 4, 8, 9, 16 matches finish + launchRows bit-for-bit.
        {
            const rig_b = try RowsRig.init(a, 0x9902, 2560, 1280, 1, 80);
            const up_b = try RowsRig.Uploaded.init(rig_b);
            defer up_b.deinit();
            for ([_]c_int{ 1, 4, 8, 9, 16 }) |rows| {
                const ga = rowsGeometry(640, 2560, rows, 1, 80, .{ .exact = true, .wide = true });
                const gb = rowsGeometry(2560, 1280, rows, 1, 80, .{ .exact = true, .wide = true });
                try t.expect(ga.smat and gb.smat and !gb.nax);

                const x16 = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &.{ rows, 640 }, 2, .float16));
                defer _ = mlx.mlx_array_free(x16);
                var xbf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(xbf);
                try mlx.check(mlx.mlx_astype(&xbf, x16, .bfloat16, es));

                const la: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = rows, .groups = 1, .n = 80, .out_dt = .bfloat16 };
                const lb: RowsLaunch = .{ .in_dim = 2560, .out_dim = 1280, .rows = rows, .groups = 1, .n = 80, .out_dt = .bfloat16 };
                const part = try launchRowsParts(es, xbf, up.tr, up.suh, up.svh, la, ga);
                defer _ = mlx.mlx_array_free(part);

                const pend: Pending = .{ .xsplit = ga.nsplit, .xodim = 2560, .xdt = .bfloat16 };
                const got = try launchRowsFrom(es, part, up.svh, pend, up_b.tr, up_b.suh, up_b.svh, lb, gb, null);
                defer _ = mlx.mlx_array_free(got);

                const mid = try launchRows(es, xbf, up.tr, up.suh, up.svh, la, ga, try rowsKernel(ga), null, null);
                defer _ = mlx.mlx_array_free(mid);
                const ref = try launchRows(es, mid, up_b.tr, up_b.suh, up_b.svh, lb, gb, try rowsKernel(gb), null, null);
                defer _ = mlx.mlx_array_free(ref);

                const ev = mlx.mlx_vector_array_new_data(&.{ got, ref }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const n_elem: usize = @intCast(rows * 1280);
                try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(ref) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_bfloat16(got) orelse return error.Unreadable)[0..n_elem]);
            }
        }
    }

    // 2. Direct BF16 countedFits rejects rows = 5..8 on all 3 arms (NAX, SIMD-scalar, SIMD-smat) and NAX unr=1.
    for ([_]struct { nax: bool, smat: ?bool }{
        .{ .nax = true, .smat = null },
        .{ .nax = false, .smat = false },
        .{ .nax = false, .smat = true },
    }) |arm| {
        if (arm.nax and !kernels.gemmNaxOn()) continue;
        const ds = device.forceMatrix(arm.nax);
        defer ds.end();
        pr.smat_force = arm.smat;
        defer pr.smat_force = null;

        for ([_]c_int{ 5, 8 }) |rows| {
            const gr = rowsGeometry(640, 2560, rows, 1, 80, .{ .exact = true, .wide = true });
            const l_st: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = rows, .groups = 1, .n = 80, .out_dt = .bfloat16 };
            const l_f32: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = rows, .groups = 1, .n = 80, .in_dt = .bfloat16, .out_dt = .float32 };
            try t.expect(!countedFits(es, l_st, gr, .stored));
            try t.expect(!countedFits(es, l_f32, gr, .f32_out));
        }
        if (arm.nax) {
            var g1 = rowsGeometry(640, 2560, 1, 1, 80, .{ .exact = true, .wide = true });
            g1.unr = 1;
            const l_st: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = 1, .groups = 1, .n = 80, .out_dt = .bfloat16 };
            try t.expect(!countedFits(es, l_st, g1, .stored));
        }
    }

    // 3. pr.dyn_rows=true cleanly falls back for F32 input, folded BF16->F32, and .pair1 on both NAX and SMAT.
    {
        const rig_fold = try RowsRig.init(a, 0x9903, 128, 128, 1, 64);
        const up_fold = try RowsRig.Uploaded.init(rig_fold);
        defer up_fold.deinit();

        for ([_]bool{ true, false }) |want_nax| {
            if (want_nax and !kernels.gemmNaxOn()) continue;
            const ds = device.forceMatrix(want_nax);
            defer ds.end();
            pr.smat_force = if (want_nax) null else true;
            defer pr.smat_force = null;

            const x16 = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &.{ 2, 640 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16);
            var xf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xf);
            try mlx.check(mlx.mlx_astype(&xf, x16, .float32, es));

            pr.dyn_rows = false;
            const ref_f32 = try projectRows(es, xf, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(ref_f32);
            pr.dyn_rows = true;
            defer pr.dyn_rows = false;
            const got_f32 = try projectRows(es, xf, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(got_f32);

            // Folded (nsplit=1) BF16->F32 under pr.dyn_rows=true.
            const x16_f = try host_side.made(mlx.mlx_array_new_data(rig_fold.xh.ptr, &.{ 2, 128 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16_f);
            var xbf_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf_f);
            try mlx.check(mlx.mlx_astype(&xbf_f, x16_f, .bfloat16, es));
            pr.dyn_rows = false;
            const ref_fold = try projectRows(es, xbf_f, up_fold.tr, up_fold.suh, up_fold.svh, .{ .exact = true, .wide = true, .out_f32 = true });
            defer _ = mlx.mlx_array_free(ref_fold);
            pr.dyn_rows = true;
            const got_fold = try projectRows(es, xbf_f, up_fold.tr, up_fold.suh, up_fold.svh, .{ .exact = true, .wide = true, .out_f32 = true });
            defer _ = mlx.mlx_array_free(got_fold);

            // .pair1 BF16 under pr.dyn_rows=true.
            kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
            defer kernels.setDecodeParams(dec);
            pr.dyn_rows = false;
            const ref_p1 = try projectRows(es, xbf_f, up_fold.tr, up_fold.suh, up_fold.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(ref_p1);
            pr.dyn_rows = true;
            const got_p1 = try projectRows(es, xbf_f, up_fold.tr, up_fold.suh, up_fold.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(got_p1);

            const ev = mlx.mlx_vector_array_new_data(&.{ ref_f32, got_f32, ref_fold, got_fold, ref_p1, got_p1 }, 6);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(ref_f32) orelse return error.Unreadable)[0 .. 2 * 2560], (mlx.mlx_array_data_float32(got_f32) orelse return error.Unreadable)[0 .. 2 * 2560]);
            try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(ref_fold) orelse return error.Unreadable)[0 .. 2 * 128], (mlx.mlx_array_data_float32(got_fold) orelse return error.Unreadable)[0 .. 2 * 128]);
            try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(ref_p1) orelse return error.Unreadable)[0 .. 2 * 128], (mlx.mlx_array_data_bfloat16(got_p1) orelse return error.Unreadable)[0 .. 2 * 128]);
        }
    }

    // 4. .pair1 NAX_TUNED (kph=4, ROW_CAP=8 and ROW_CAP=16) parity vs off-NAX SIMD + row-0 bit identity.
    if (kernels.gemmNaxOn()) {
        const rig_p1 = try RowsRig.init(a, 0x9904, 5120, 1792, 1, 64);
        const up_p1 = try RowsRig.Uploaded.init(rig_p1);
        defer up_p1.deinit();
        kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
        defer kernels.setDecodeParams(dec);

        var row0_ref: [1792]u16 = undefined;
        for ([_]c_int{ 1, 2, 9 }) |rows| {
            const gp1 = rowsGeometry(5120, 1792, rows, 1, 64, .{ .exact = true, .wide = true });
            try t.expect(gp1.nax and gp1.kph == 4 and gp1.nsplit == 5);
            const x16 = try host_side.made(mlx.mlx_array_new_data(rig_p1.xh.ptr, &.{ rows, 5120 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16);
            var xbf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf);
            try mlx.check(mlx.mlx_astype(&xbf, x16, .bfloat16, es));
            const y = try projectRows(es, xbf, up_p1.tr, up_p1.suh, up_p1.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(y);
            var y_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_f);
            try mlx.check(mlx.mlx_astype(&y_f, y, .float32, es));

            const simd_y_f = blk: {
                const simd_s = device.forceMatrix(false);
                defer simd_s.end();
                const sy = try projectRows(es, xbf, up_p1.tr, up_p1.suh, up_p1.svh, .{ .exact = true, .wide = true });
                defer _ = mlx.mlx_array_free(sy);
                var sy_f = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sy_f);
                try mlx.check(mlx.mlx_astype(&sy_f, sy, .float32, es));
                break :blk sy_f;
            };
            defer _ = mlx.mlx_array_free(simd_y_f);

            const ev = mlx.mlx_vector_array_new_data(&.{ y, y_f, simd_y_f }, 3);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const n_elem: usize = @intCast(rows * 1792);
            const got_u16 = (mlx.mlx_array_data_bfloat16(y) orelse return error.Unreadable)[0..n_elem];
            const got_f = (mlx.mlx_array_data_float32(y_f) orelse return error.Unreadable)[0..n_elem];
            const ref_f = (mlx.mlx_array_data_float32(simd_y_f) orelse return error.Unreadable)[0..n_elem];
            var max_diff: f32 = 0;
            var max_abs: f32 = 0;
            for (got_f, ref_f) |g, r| {
                try t.expect(std.math.isFinite(g));
                max_abs = @max(max_abs, @abs(g));
                max_diff = @max(max_diff, @abs(g - r));
            }
            try t.expect(max_abs > 1e-2);
            try t.expect(max_diff < 2e-2 * @max(@as(f32, 1.0), max_abs));
            if (rows == 1) @memcpy(&row0_ref, got_u16[0..1792]) else try t.expectEqualSlices(u16, &row0_ref, got_u16[0..1792]);
        }
    }

    // 4B: .pair1 k-split (256->256) and folded (128->128) BF16->F32 and F32->F32 cross-arm parity (NAX & SMAT vs SIMD-scalar).
    {
        const rig_ks = try RowsRig.init(a, 0x9905, 256, 256, 1, 64);
        const up_ks = try RowsRig.Uploaded.init(rig_ks);
        defer up_ks.deinit();
        const rig_fl = try RowsRig.init(a, 0x9906, 128, 128, 1, 64);
        const up_fl = try RowsRig.Uploaded.init(rig_fl);
        defer up_fl.deinit();
        kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
        defer kernels.setDecodeParams(dec);

        var ref_ks_bf: [2 * 256]f32 = undefined;
        var ref_ks_f32: [2 * 256]f32 = undefined;
        var ref_fl_bf: [2 * 128]f32 = undefined;
        var ref_fl_f32: [2 * 128]f32 = undefined;

        for ([_]struct { nax: bool, smat: ?bool, is_ref: bool }{
            .{ .nax = false, .smat = false, .is_ref = true },
            .{ .nax = false, .smat = true, .is_ref = false },
            .{ .nax = true, .smat = null, .is_ref = false },
        }) |arm| {
            if (arm.nax and !kernels.gemmNaxOn()) continue;
            const ds = device.forceMatrix(arm.nax);
            defer ds.end();
            pr.smat_force = arm.smat;
            defer pr.smat_force = null;

            const x16_ks = try host_side.made(mlx.mlx_array_new_data(rig_ks.xh.ptr, &.{ 2, 256 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16_ks);
            var xbf_ks = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf_ks);
            try mlx.check(mlx.mlx_astype(&xbf_ks, x16_ks, .bfloat16, es));
            var xf_ks = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xf_ks);
            try mlx.check(mlx.mlx_astype(&xf_ks, x16_ks, .float32, es));

            const y_ks_bf = try projectRows(es, xbf_ks, up_ks.tr, up_ks.suh, up_ks.svh, .{ .exact = true, .wide = true, .out_f32 = true });
            defer _ = mlx.mlx_array_free(y_ks_bf);
            const y_ks_f32 = try projectRows(es, xf_ks, up_ks.tr, up_ks.suh, up_ks.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(y_ks_f32);

            const x16_fl = try host_side.made(mlx.mlx_array_new_data(rig_fl.xh.ptr, &.{ 2, 128 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16_fl);
            var xbf_fl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf_fl);
            try mlx.check(mlx.mlx_astype(&xbf_fl, x16_fl, .bfloat16, es));
            var xf_fl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xf_fl);
            try mlx.check(mlx.mlx_astype(&xf_fl, x16_fl, .float32, es));

            const y_fl_bf = try projectRows(es, xbf_fl, up_fl.tr, up_fl.suh, up_fl.svh, .{ .exact = true, .wide = true, .out_f32 = true });
            defer _ = mlx.mlx_array_free(y_fl_bf);
            const y_fl_f32 = try projectRows(es, xf_fl, up_fl.tr, up_fl.suh, up_fl.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(y_fl_f32);

            // 4C: .pair1 thru_bf16=true cleanly falls back to cast_f32(projectRows(cast_bf16(x))) bit-for-bit.
            const y_thru = try projectRows(es, xf_ks, up_ks.tr, up_ks.suh, up_ks.svh, .{ .exact = true, .wide = true, .thru_bf16 = true });
            defer _ = mlx.mlx_array_free(y_thru);
            const y_thru_bf = try projectRows(es, xbf_ks, up_ks.tr, up_ks.suh, up_ks.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(y_thru_bf);
            var y_thru_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_thru_ref);
            try mlx.check(mlx.mlx_astype(&y_thru_ref, y_thru_bf, .float32, es));

            const ev = mlx.mlx_vector_array_new_data(&.{ y_ks_bf, y_ks_f32, y_fl_bf, y_fl_f32, y_thru, y_thru_ref }, 6);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));

            const g_ks_bf = (mlx.mlx_array_data_float32(y_ks_bf) orelse return error.Unreadable)[0 .. 2 * 256];
            const g_ks_f32 = (mlx.mlx_array_data_float32(y_ks_f32) orelse return error.Unreadable)[0 .. 2 * 256];
            const g_fl_bf = (mlx.mlx_array_data_float32(y_fl_bf) orelse return error.Unreadable)[0 .. 2 * 128];
            const g_fl_f32 = (mlx.mlx_array_data_float32(y_fl_f32) orelse return error.Unreadable)[0 .. 2 * 128];
            const g_thru = (mlx.mlx_array_data_float32(y_thru) orelse return error.Unreadable)[0 .. 2 * 256];
            const r_thru = (mlx.mlx_array_data_float32(y_thru_ref) orelse return error.Unreadable)[0 .. 2 * 256];
            try t.expectEqualSlices(f32, r_thru, g_thru);

            if (arm.is_ref) {
                @memcpy(&ref_ks_bf, g_ks_bf);
                @memcpy(&ref_ks_f32, g_ks_f32);
                @memcpy(&ref_fl_bf, g_fl_bf);
                @memcpy(&ref_fl_f32, g_fl_f32);
                var max_abs: f32 = 0;
                for (g_ks_bf) |v| max_abs = @max(max_abs, @abs(v));
                try t.expect(max_abs > 1e-2);
            } else {
                for ([_]struct { got: []const f32, ref: []const f32 }{
                    .{ .got = g_ks_bf, .ref = &ref_ks_bf },
                    .{ .got = g_ks_f32, .ref = &ref_ks_f32 },
                    .{ .got = g_fl_bf, .ref = &ref_fl_bf },
                    .{ .got = g_fl_f32, .ref = &ref_fl_f32 },
                }) |pair| {
                    var max_diff: f32 = 0;
                    var max_abs: f32 = 0;
                    for (pair.got, pair.ref) |gv, rv| {
                        try t.expect(std.math.isFinite(gv));
                        max_abs = @max(max_abs, @abs(rv));
                        max_diff = @max(max_diff, @abs(gv - rv));
                    }
                    try t.expect(max_abs > 1e-2);
                    try t.expect(max_diff < 2e-2 * @max(@as(f32, 1.0), max_abs));
                }
            }
        }

        // 4C-f16: float16 input with thru_bf16=true on spec1 also cleanly falls back bit-identically.
        kernels.setDecodeParams(dec);
        {
            const x16_ks = try host_side.made(mlx.mlx_array_new_data(rig_ks.xh.ptr, &.{ 2, 256 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16_ks);
            var xbf_ks = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf_ks);
            try mlx.check(mlx.mlx_astype(&xbf_ks, x16_ks, .bfloat16, es));
            const y_got = try projectRows(es, x16_ks, up_ks.tr, up_ks.suh, up_ks.svh, .{ .exact = true, .wide = true, .thru_bf16 = true });
            defer _ = mlx.mlx_array_free(y_got);
            const y_bf = try projectRows(es, xbf_ks, up_ks.tr, up_ks.suh, up_ks.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(y_bf);
            var y_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_ref);
            try mlx.check(mlx.mlx_astype(&y_ref, y_bf, .float32, es));
            const ev = mlx.mlx_vector_array_new_data(&.{ y_got, y_ref }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(y_ref) orelse return error.Unreadable)[0 .. 2 * 256], (mlx.mlx_array_data_float32(y_got) orelse return error.Unreadable)[0 .. 2 * 256]);
        }

        // 4D: Folded NAX tail-RoPE on .pair1 (`sushi_exl3_rows_nax_rope_pair1`, KPH=1 & KPH=4, ROW_CAP=8 & 16, bf16 & f32).
        if (kernels.gemmNaxOn()) {
            kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
            defer kernels.setDecodeParams(dec);
            var freqs_h: [32]f32 = undefined;
            for (&freqs_h, 0..) |*f, i| f.* = 0.01 * @as(f32, @floatFromInt(i + 1));
            const freqs = try host_side.made(mlx.mlx_array_new_data(&freqs_h, &.{32}, 1, .float32));
            defer _ = mlx.mlx_array_free(freqs);

            for ([_]c_int{ 1, 4 }) |kph| {
                pr.nax_geom_force = .{ .kph = kph, .nsplit = 1 };
                defer pr.nax_geom_force = null;
                for ([_]c_int{ 2, 9 }) |rows| {
                    var pos_h: [9]i32 = undefined;
                    for (pos_h[0..@intCast(rows)], 0..) |*p, i| p.* = @intCast(i + 3);
                    const pos = try host_side.made(mlx.mlx_array_new_data(&pos_h, &.{rows}, 1, .int32));
                    defer _ = mlx.mlx_array_free(pos);
                    const rp: Rope = .{ .freqs = freqs, .pos = pos, .hd = 128, .rd = 64 };
                    const g_rp = rowsGeometry(128, 128, rows, 1, 64, .{ .exact = true, .wide = true });
                    try t.expect(g_rp.nax and rowsFolds(g_rp) and g_rp.kph == kph and g_rp.unr == 2);

                    const x16_rp = try host_side.made(mlx.mlx_array_new_data(rig_fl.xh.ptr, &.{ rows, 128 }, 2, .float16));
                    defer _ = mlx.mlx_array_free(x16_rp);

                    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
                        var x_rp = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(x_rp);
                        try mlx.check(mlx.mlx_astype(&x_rp, x16_rp, dt, es));
                        const l_rp: RowsLaunch = .{ .in_dim = 128, .out_dim = 128, .rows = rows, .groups = 1, .n = 64, .out_dt = dt };
                        try t.expect(ropeFits(l_rp, g_rp, rp));

                        const got_rp = try launchRowsRope(es, x_rp, up_fl.tr, up_fl.suh, up_fl.svh, l_rp, g_rp, rp);
                        defer _ = mlx.mlx_array_free(got_rp);
                        const base_rp = try launchRows(es, x_rp, up_fl.tr, up_fl.suh, up_fl.svh, l_rp, g_rp, try rowsKernel(g_rp), null, null);
                        defer _ = mlx.mlx_array_free(base_rp);

                        var got_f = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(got_f);
                        var base_f = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(base_f);
                        try mlx.check(mlx.mlx_astype(&got_f, got_rp, .float32, es));
                        try mlx.check(mlx.mlx_astype(&base_f, base_rp, .float32, es));

                        const ev = mlx.mlx_vector_array_new_data(&.{ got_f, base_f }, 2);
                        defer _ = mlx.mlx_vector_array_free(ev);
                        try mlx.check(mlx.mlx_eval(ev));
                        const n_elem: usize = @intCast(rows * 128);
                        const gf = (mlx.mlx_array_data_float32(got_f) orelse return error.Unreadable)[0..n_elem];
                        const bf = (mlx.mlx_array_data_float32(base_f) orelse return error.Unreadable)[0..n_elem];

                        var max_diff: f32 = 0;
                        var max_abs: f32 = 0;
                        for (0..@intCast(rows)) |r| {
                            const pf: f32 = @floatFromInt(pos_h[r]);
                            const row_off = r * 128;
                            // Unrotated head [0..64) matches base exactly.
                            for (0..64) |c| {
                                max_abs = @max(max_abs, @abs(bf[row_off + c]));
                                max_diff = @max(max_diff, @abs(gf[row_off + c] - bf[row_off + c]));
                            }
                            // Rotated tail [64..128) matches host cos/sin rotation of base.
                            var c: usize = 64;
                            while (c < 128) : (c += 2) {
                                const theta = pf * freqs_h[(c - 64) / 2];
                                const cs = @cos(theta);
                                const sn = @sin(theta);
                                const x1 = bf[row_off + c];
                                const x2 = bf[row_off + c + 1];
                                const e0 = x1 * cs - x2 * sn;
                                const e1 = x1 * sn + x2 * cs;
                                max_abs = @max(max_abs, @max(@abs(e0), @abs(e1)));
                                max_diff = @max(max_diff, @abs(gf[row_off + c] - e0));
                                max_diff = @max(max_diff, @abs(gf[row_off + c + 1] - e1));
                            }
                        }
                        try t.expect(max_abs > 1e-2);
                        const rel_tol: f32 = if (dt == .float32) 1e-5 else 2e-2;
                        try t.expect(max_diff < rel_tol * @max(@as(f32, 1.0), max_abs));
                    }
                }
            }
        }
    }
}

pub fn testCase21() !void {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    // 1. Counter-page capacity: a bank's every 128-wide block takes its own counter, so `groups · out / 128` must fit
    //    the page; grouped through and normed launches stay one-bank.
    {
        const g_smat: RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 5, .chunk = 512, .smat = true };
        var l: RowsLaunch = .{ .in_dim = 2560, .out_dim = 16384, .rows = 2, .groups = 2, .n = 80, .out_dt = .bfloat16 };
        try t.expectEqual(@as(usize, 2 * 128), host_side.counters(es));
        try t.expect(countedFits(es, l, g_smat, .stored));
        l.groups = 3;
        try t.expect(!countedFits(es, l, g_smat, .stored));
        l.groups = 2;
        l.in_dt = .bfloat16;
        l.out_dt = .float32;
        try t.expect(countedFits(es, l, g_smat, .f32_out));
        l.groups = 3;
        try t.expect(!countedFits(es, l, g_smat, .f32_out));
        const g_simd: RowsGeom = .{ .tgrp = 2, .kph = 4, .nsplit = 4, .chunk = 512 };
        const l_thru: RowsLaunch = .{ .in_dim = 2048, .out_dim = 1024, .rows = 2, .groups = 2, .n = 80, .out_dt = .float32, .thru = true };
        try t.expect(!countedFits(es, l_thru, g_simd, .thru));
        try t.expect(!countedFits(es, l_thru, g_simd, .stored));
    }

    // 2. Bit-exact parity of the one-dispatch grouped counted launch with the two-dispatch `launchRows` + `rows_finish`
    //    across banks of 2 and 4, rows 1..4, BF16->BF16 (`.stored`) and BF16->F32 (`.f32_out`), on every arm.
    const Case = struct { in: usize, out: usize, groups: usize, n: u32, must_fit: bool };
    const cases = [_]Case{
        .{ .in = 4096, .out = 1024, .groups = 4, .n = 80, .must_fit = true },
        .{ .in = 4096, .out = 1024, .groups = 2, .n = 80, .must_fit = true },
        .{ .in = 256, .out = 256, .groups = 4, .n = 64, .must_fit = false },
        .{ .in = 256, .out = 256, .groups = 2, .n = 64, .must_fit = false },
    };
    const Arm = struct { nax: bool, smat: ?bool };
    const arms = [_]Arm{ .{ .nax = true, .smat = null }, .{ .nax = false, .smat = false }, .{ .nax = false, .smat = true } };
    var compared: usize = 0;
    for (cases, 0..) |c, ci| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const rig = try RowsRig.init(a, 0x6a00 + ci, c.in, c.out, c.groups, c.n);
        const up = try RowsRig.Uploaded.init(rig);
        defer up.deinit();
        const gi: c_int = @intCast(c.groups);
        for (arms) |arm| {
            if (arm.nax and !kernels.gemmNaxOn()) continue;
            const ds = device.forceMatrix(arm.nax);
            defer ds.end();
            pr.smat_force = arm.smat;
            defer pr.smat_force = null;
            for ([_]c_int{ 1, COUNTED_ROWS_MAX, COUNTED_ROWS_MAX + 1 }) |rows| {
                const ru: usize = @intCast(rows);
                const x_h = try a.alloc(u16, c.groups * ru * c.in);
                var prng = std.Random.DefaultPrng.init(0x6b00 + ci * 16 + ru);
                for (x_h) |*v| v.* = bf16FromF32(prng.random().float(f32) * 2 - 1);
                const x = try host_side.made(mlx.mlx_array_new_data(x_h.ptr, &.{ gi * rows, @intCast(c.in) }, 2, .bfloat16));
                defer _ = mlx.mlx_array_free(x);
                const g = rowsGeometry(@intCast(c.in), @intCast(c.out), rows, gi, @intCast(c.n), .{ .exact = true, .wide = true });
                try t.expectEqual(arm.nax, g.nax);
                const l_st: RowsLaunch = .{ .in_dim = @intCast(c.in), .out_dim = @intCast(c.out), .rows = rows, .groups = gi, .n = c.n, .out_dt = .bfloat16 };
                const l_f32: RowsLaunch = .{ .in_dim = @intCast(c.in), .out_dim = @intCast(c.out), .rows = rows, .groups = gi, .n = c.n, .in_dt = .bfloat16, .out_dt = .float32 };
                const fits_st = countedFits(es, l_st, g, .stored);
                try t.expectEqual(fits_st, countedFits(es, l_f32, g, .f32_out));
                if (c.must_fit) try t.expect(fits_st);
                if (!fits_st) continue;

                // A grouped bank's segmented launch is refused, not mis-finished.
                const seg: [3]c_int = .{ 512, @intCast(c.out), @intCast(c.out) };
                if (c.out > 512) {
                    try expectError(error.BadExl3Shape, launchRowsCountedBounded(es, x, up.tr, up.suh, up.svh, l_st, g, seg, .stored));
                    try t.expect((try tryCountedBf16(es, x, up.tr, up.suh, up.svh, l_st, g, seg)) == null);
                }

                const y_st = (try launchRowsCounted(es, x, up.tr, up.suh, up.svh, l_st, g, .stored)).?;
                defer _ = mlx.mlx_array_free(y_st);
                const y_f32 = (try launchRowsCounted(es, x, up.tr, up.suh, up.svh, l_f32, g, .f32_out)).?;
                defer _ = mlx.mlx_array_free(y_f32);
                const d0 = kernels.fusedDispatchCount();
                const r_st = try launchRows(es, x, up.tr, up.suh, up.svh, l_st, g, try rowsKernel(g), null, null);
                defer _ = mlx.mlx_array_free(r_st);
                try t.expectEqual(@as(u32, 2), kernels.fusedDispatchCount() - d0);
                const r_f32 = try launchRows(es, x, up.tr, up.suh, up.svh, l_f32, g, try rowsKernel(g), null, null);
                defer _ = mlx.mlx_array_free(r_f32);

                // The production path (`projectRows`, as `linear.run` takes it) rides the counted launch up to
                // `COUNTED_ROWS_MAX` rows, with no fused dispatch.
                const d1 = kernels.fusedDispatchCount();
                const p_st = try projectRows(es, x, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true });
                defer _ = mlx.mlx_array_free(p_st);
                const p_f32 = try projectRows(es, x, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true, .out_f32 = true });
                defer _ = mlx.mlx_array_free(p_f32);
                try t.expectEqual(@as(u32, if (rows <= COUNTED_ROWS_MAX) 0 else 4), kernels.fusedDispatchCount() - d1);

                const ev = mlx.mlx_vector_array_new_data(&.{ y_st, y_f32, r_st, r_f32, p_st, p_f32 }, 6);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const n_elem = c.groups * ru * c.out;
                for ([_]mlx.mlx_array{ y_st, y_f32, p_st, p_f32 }) |o| {
                    try t.expectEqualSlices(c_int, &.{ gi * rows, @intCast(c.out) }, mlx.getShape(o));
                }
                const want_st = (mlx.mlx_array_data_bfloat16(r_st) orelse return error.Unreadable)[0..n_elem];
                const want_f32 = (mlx.mlx_array_data_float32(r_f32) orelse return error.Unreadable)[0..n_elem];
                var any_nz = false;
                for (want_f32) |v| {
                    try t.expect(std.math.isFinite(v));
                    if (v != 0) any_nz = true;
                }
                try t.expect(any_nz);
                try t.expectEqualSlices(u16, want_st, (mlx.mlx_array_data_bfloat16(y_st) orelse return error.Unreadable)[0..n_elem]);
                try t.expectEqualSlices(f32, want_f32, (mlx.mlx_array_data_float32(y_f32) orelse return error.Unreadable)[0..n_elem]);
                try t.expectEqualSlices(u16, want_st, (mlx.mlx_array_data_bfloat16(p_st) orelse return error.Unreadable)[0..n_elem]);
                try t.expectEqualSlices(f32, want_f32, (mlx.mlx_array_data_float32(p_f32) orelse return error.Unreadable)[0..n_elem]);
                compared += 1;
            }
        }
    }
    try t.expect(compared > 0);
}

pub fn testCase22() !void {
    const t = std.testing;
    const dec = exl3.Decode.tabled(.spec1, .w15);
    const mode_on: Mode = .{ .exact = true, .wide = true, .i8_row32 = true };
    const mode_off: Mode = .{ .exact = true, .wide = true, .i8_row32 = false };
    const mode_thru: Mode = .{ .exact = true, .wide = true, .i8_row32 = true, .thru_bf16 = true };

    const split = pr.row32_i8.row32AutoNsplitForCores;
    try t.expectEqual(@as(c_int, 4), split(2560, 2560, 1, 40));
    try t.expectEqual(@as(c_int, 10), split(2560, 2560, 1, 64));
    try t.expectEqual(@as(c_int, 8), split(8192, 5120, 1, 60));
    try t.expectEqual(@as(c_int, 8), split(8192, 5120, 1, 0));
    try t.expectEqual(@as(c_int, 1), split(8192, 59 * 128, 1, 59));
    try t.expectEqual(@as(c_int, 4), split(8192, 16 * 128, 1, 24));
    try t.expect(split(8192, 39 * 128, 1, 40) > 1);
    for ([_]c_int{ 5120, 6144, 8192 }) |out| {
        try t.expectEqual(@as(c_int, 1), split(8192, out, 1, 40));
        try t.expect(split(8192, out, 1, 64) > 1);
    }
    for ([_]u32{ 40, 64 }) |cores| {
        var profile = device.current();
        profile.gpu_cores = cores;
        const scope = device.withProfile(profile);
        defer scope.end();
        try t.expectEqual(if (cores == 40) Row32Route.row32_i8_folded else Row32Route.row32_i8_split, row32I8Route(8192, 5120, 24, 1, 80, .bfloat16, mode_on, dec, true));
        try t.expect(split(5120, 4096, 1, cores) > 1);
        try t.expect(row32EpilogueFits(.q_norm, 5120, 4096, 24, 1, 80, .bfloat16, mode_on, dec, true));
        try t.expect(row32EpilogueFits(.row_major, 4096, 1024, 24, 8, 80, .bfloat16, mode_on, dec, true));
        try t.expect(row32EpilogueFits(.hc_expand, 8192, 5120, 24, 1, 80, .bfloat16, mode_on, dec, true));
        for ([_]c_int{ 8192, 16384 }) |out| {
            try t.expect(row32EpilogueFits(.rope, 1280, out, 24, 1, 80, .bfloat16, mode_on, dec, true));
            try t.expect(pr.row32AutoNsplit(1280, out, 1) > 1);
        }
    }

    // The original route expectations below describe the Ultra profile.
    var ultra = device.current();
    ultra.gpu_cores = 64;
    const ultra_scope = device.withProfile(ultra);
    defer ultra_scope.end();

    // 1. Segment parsing for 1-, 2-, 3-, and 4-segment stacked banks plus invalid bounds rejection.
    {
        const p1 = try parseSegBounds(1280, .{ 1280, 1280, 1280 });
        try t.expectEqual(@as(usize, 1), p1.count);
        try t.expectEqual(@as(c_int, 0), p1.starts[0]);
        try t.expectEqual(@as(c_int, 1280), p1.ends[0]);

        const p2 = try parseSegBounds(1792, .{ 1280, 1792, 1792 });
        try t.expectEqual(@as(usize, 2), p2.count);
        try t.expectEqualSlices(c_int, &.{ 0, 1280 }, p2.starts[0..2]);
        try t.expectEqualSlices(c_int, &.{ 1280, 1792 }, p2.ends[0..2]);

        const p3 = try parseSegBounds(2304, .{ 1280, 1792, 2304 });
        try t.expectEqual(@as(usize, 3), p3.count);
        try t.expectEqualSlices(c_int, &.{ 0, 1280, 1792 }, p3.starts[0..3]);
        try t.expectEqualSlices(c_int, &.{ 1280, 1792, 2304 }, p3.ends[0..3]);

        const p4 = try parseSegBounds(1024, .{ 256, 512, 768 });
        try t.expectEqual(@as(usize, 4), p4.count);
        try t.expectEqualSlices(c_int, &.{ 0, 256, 512, 768 }, p4.starts[0..4]);
        try t.expectEqualSlices(c_int, &.{ 256, 512, 768, 1024 }, p4.ends[0..4]);

        try expectError(error.BadExl3Shape, parseSegBounds(1792, .{ 1200, 1792, 1792 }));
        try expectError(error.BadExl3Shape, parseSegBounds(1792, .{ 1280, 1024, 1792 }));
        try expectError(error.BadExl3Shape, parseSegBounds(1792, .{ 1280, 2048, 2048 }));
    }

    // 2. Strict 1..16 guardrail: rows <= 16 never route to row-32 INT8 or row-32 epilogues.
    for ([_]c_int{ 1, 4, 8, 16 }) |rows| {
        try t.expectEqual(Row32Route.below_row32, row32I8Route(5120, 1280, rows, 1, 80, .bfloat16, mode_on, dec, true));
        try t.expect(!segmentedRow32I8Fits(5120, 1792, .{ 1280, 1792, 1792 }, rows, 80, .bfloat16, mode_on, dec, true));
        try t.expect(!row32EpilogueFits(.q_norm, 5120, 1280, rows, 1, 80, .bfloat16, mode_on, dec, true));
        try t.expect(!row32EpilogueFits(.rope, 1280, 16384, rows, 1, 80, .bfloat16, mode_on, dec, true));
        try t.expect(!row32EpilogueFits(.row_major, 4096, 1024, rows, 8, 80, .bfloat16, mode_on, dec, true));
        try t.expect(!row32EpilogueFits(.hc_expand, 8192, 5120, rows, 1, 80, .bfloat16, mode_on, dec, true));
    }

    // 3. Row-32 INT8 single-read segmented & epilogue routing across rows = 17, 24, 32 on DeepSeek-V4.1 shapes.
    for ([_]c_int{ 17, 24, 32 }) |rows| {
        // in_shared 2-seg (wq_a 1280 + wkv 512) and 3-seg ratio-1 (+ comp.wkv 512) at stock N=80 & folded N=96.
        for ([_]c_int{ 80, 96 }) |n| {
            try t.expect(segmentedRow32I8Fits(5120, 1792, .{ 1280, 1792, 1792 }, rows, n, .bfloat16, mode_on, dec, true));
            try t.expect(segmentedRow32I8Fits(5120, 2304, .{ 1280, 1792, 2304 }, rows, n, .bfloat16, mode_on, dec, true));
            try t.expect(row32EpilogueFits(.q_norm, 5120, 1280, rows, 1, n, .bfloat16, mode_on, dec, true));
            // comp.shared (wkv 512 + wgate 512) takes f32 input.
            try t.expect(segmentedRow32I8Fits(5120, 1024, .{ 512, 1024, 1024 }, rows, n, .float32, mode_on, dec, true));
            // wo_a grouped (8 x [4096 -> 1024], nsplit = 4) -> fused rowMajor.
            try t.expectEqual(Row32Route.row32_i8_split, row32I8Route(4096, 1024, rows, 8, n, .bfloat16, mode_on, dec, true));
            try t.expect(row32EpilogueFits(.row_major, 4096, 1024, rows, 8, n, .bfloat16, mode_on, dec, true));
            // wo_b (8192 -> 5120, nsplit = 8) -> fused hcExpand.
            try t.expectEqual(Row32Route.row32_i8_split, row32I8Route(8192, 5120, rows, 1, n, .bfloat16, mode_on, dec, true));
            try t.expect(row32EpilogueFits(.hc_expand, 8192, 5120, rows, 1, n, .bfloat16, mode_on, dec, true));
            // wq_b TP2/TP4 (1280 -> 16384 / 8192, nsplit > 1) -> fused rope; TP1 (1280 -> 32768, nsplit = 1) keeps folded + in-place rope.
            try t.expectEqual(Row32Route.row32_i8_split, row32I8Route(1280, 16384, rows, 1, n, .bfloat16, mode_on, dec, true));
            try t.expect(row32EpilogueFits(.rope, 1280, 16384, rows, 1, n, .bfloat16, mode_on, dec, true));
            try t.expectEqual(Row32Route.row32_i8_folded, row32I8Route(1280, 32768, rows, 1, n, .bfloat16, mode_on, dec, true));
            try t.expect(!row32EpilogueFits(.rope, 1280, 32768, rows, 1, n, .bfloat16, mode_on, dec, true));
            // q_norm cap (> 4096 rejected by capRmsNorm).
            try t.expect(!row32EpilogueFits(.q_norm, 8192, 5120, rows, 1, n, .bfloat16, mode_on, dec, true));
        }

        // Mode/hardware/override guardrails cleanly fall back.
        try t.expect(!segmentedRow32I8Fits(5120, 1792, .{ 1280, 1792, 1792 }, rows, 80, .bfloat16, mode_off, dec, true));
        try t.expect(!segmentedRow32I8Fits(5120, 1792, .{ 1280, 1792, 1792 }, rows, 80, .bfloat16, mode_thru, dec, true));
        try t.expect(!segmentedRow32I8Fits(5120, 1792, .{ 1280, 1792, 1792 }, rows, 80, .bfloat16, mode_on, dec, false));
        try t.expect(!row32EpilogueFits(.hc_expand, 8192, 5120, rows, 1, 80, .bfloat16, mode_off, dec, true));
        try t.expect(!row32EpilogueFits(.row_major, 4096, 1024, rows, 8, 80, .bfloat16, mode_on, dec, false));
    }

    // 4. Out-of-range rows (> 64) and test force seams cleanly fall back.
    try t.expectEqual(Row32Route.fallback, row32I8Route(5120, 1280, 65, 1, 80, .bfloat16, mode_on, dec, true));
    try t.expect(!segmentedRow32I8Fits(5120, 1792, .{ 1280, 1792, 1792 }, 65, 80, .bfloat16, mode_on, dec, true));
    {
        pr.nax_force = false;
        defer pr.nax_force = null;
        try t.expectEqual(Row32Route.fallback, row32I8Route(5120, 1280, 24, 1, 80, .bfloat16, mode_on, dec, true));
    }
    // 5. Column-slice TileView validation for sushi_exl3_dense_row32_i8_columns (bounds, alignment, full input range).
    try t.expect(tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = 0, .it = 320, .ot = 80 }, 320, 112));
    try t.expect(tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = 80, .it = 320, .ot = 32 }, 320, 112));
    try t.expect(!tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = -8, .it = 320, .ot = 32 }, 320, 112));
    try t.expect(!tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = 88, .it = 320, .ot = 32 }, 320, 112));
    try t.expect(!tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = 4, .it = 320, .ot = 32 }, 320, 112));
    try t.expect(!tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = 0, .it = 320, .ot = 4 }, 320, 112));
    try t.expect(!tileViewFitsRow32(.{ .it_lo = 8, .ot_lo = 0, .it = 312, .ot = 80 }, 320, 112));
    try t.expect(!tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = 0, .it = 160, .ot = 80 }, 320, 112));
}

pub fn testCase23() !void {
    const t = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    const Partial = struct {
        fn run(outs: []mlx.mlx_array) !void {
            var made: usize = 0;
            errdefer freeZeroedArrays(outs[0..made]);
            var a0 = [_]f32{ 1.0, 2.0 };
            outs[0] = try host_side.made(mlx.mlx_array_new_data(&a0, &.{2}, 1, .float32));
            made = 1;
            var a1 = [_]f32{ 3.0, 4.0 };
            outs[1] = try host_side.made(mlx.mlx_array_new_data(&a1, &.{2}, 1, .float32));
            made = 2;
            return error.MlxError;
        }
    };

    var outs: [3]mlx.mlx_array = @splat(.{});
    defer for (outs) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try expectError(error.MlxError, Partial.run(&outs));
    try t.expect(outs[0].ctx == null);
    try t.expect(outs[1].ctx == null);
    try t.expect(outs[2].ctx == null);
}

/// `ROWS_NAX_SOURCE` stages a chunk of every row in `prep` and reads it from the matrix units: the walk must
/// keep both halves, funnel one fragment at a time without `wf[UNR][2]`, and double buffer `prep` whenever
/// `tgm`'s partial block has the room without growing threadgroup memory.
pub fn testCase24() !void {
    const t = std.testing;
    const ms = ROWS_NAX_SOURCE;
    try t.expect(std.mem.indexOf(u8, ms, "constexpr uint PREP_F = uint(ROWS) * uint(CHUNK) / 2u;") != null);
    try t.expect(std.mem.indexOf(u8, ms, "alignas(16) threadgroup float tgm[PREP_F > PART_F ? PREP_F : PART_F];") != null);
    try t.expect(std.mem.indexOf(u8, ms, "constexpr uint NBUF = PART_F >= 2u * PREP_F ? 2u : 1u;") != null);
    try t.expect(std.mem.indexOf(u8, ms, "if constexpr (NBUF == 1u) {") != null);
    try t.expect(std.mem.indexOf(u8, ms, "threadgroup half *pb = prep + (buf * uint(ROWS) + r) * uint(CHUNK) + b;") != null);
    try t.expect(std.mem.indexOf(u8, ms, "const threadgroup half *pl = prep + (buf * uint(ROWS) + xrow) * uint(CHUNK);") != null);
    try t.expect(std.mem.indexOf(u8, ms, "const threadgroup half *pl8 = prep + (buf * uint(ROWS) + xrow8) * uint(CHUNK);") != null);
    try t.expect(std.mem.indexOf(u8, ms, "nfrag wf[UNR][2];") == null);
    try t.expect(std.mem.indexOf(u8, ms, "const nfrag wf0 = rows_wfrag<N, R32, SW>(wp, lane);") != null);
    try t.expect(std.mem.indexOf(u8, ms, "const nfrag wf1 = rows_wfrag<N, R32, SW>(wp + PACKED_W, lane);") != null);
    try t.expect(std.mem.indexOf(u8, ms, "tk += uint(UNR) * uint(KPH)") != null);
    try t.expect(std.mem.indexOf(u8, src.ROWS_NAX_DYN_SOURCE, "prep + (buf * RN + r) * uint(CHUNK) + b;") != null);
    try t.expect(std.mem.indexOf(u8, src.ROWS_NAX_DYN_SOURCE, "prep + (buf * RN + xrow) * uint(CHUNK);") != null);
    try t.expect(std.mem.indexOf(u8, src.ROWS_NAX_ROPE_SOURCE, "if constexpr (NBUF == 1u) {") != null);
    try t.expect(std.mem.indexOf(u8, src.ROWS_NAX_ROPE_SOURCE, "exl3_rope_lane<OutT>") != null);
}

pub fn testCase25() !void {
    var profile = device.current();
    profile.gpu_cores = 40;
    const scope = device.withProfile(profile);
    defer scope.end();
    const t = std.testing;
    const dec = exl3.Decode.tabled(.spec1, .w15);
    const mode: Mode = .{ .exact = true, .wide = true, .i8_row32 = true };
    const was = pr.dyn_rows;
    pr.dyn_rows = true;
    defer pr.dyn_rows = was;
    for ([_]c_int{ 17, 24, 32, 33, 40, 48, 63, 64 }) |rows| {
        try t.expectEqual(Row32Route.row32_i8_split, row32I8Route(2048, 2048, rows, 1, 64, .bfloat16, mode, dec, true));
        try t.expect(segmentedRow32I8Fits(2560, 16384, .{ 10240, 16384, 16384 }, rows, 64, .bfloat16, mode, dec, true));
        try t.expect(segmentedRow32I8Fits(2560, 7168, .{ 6144, 6656, 7168 }, rows, 64, .bfloat16, mode, dec, true));
        try t.expect(segmentedRow32I8Fits(2560, 1280, .{ 640, 1280, 1280 }, rows, 64, .bfloat16, mode, dec, true));
        try t.expect(segmentedRow32I8Fits(2048, 12288, .{ 8192, 12288, 12288 }, rows, 64, .bfloat16, mode, dec, true));
        try t.expect(segmentedRow32I8Fits(2048, 5120, .{ 4096, 4608, 5120 }, rows, 64, .bfloat16, mode, dec, true));
        try t.expect(segmentedRow32I8Fits(2048, 1024, .{ 512, 1024, 1024 }, rows, 64, .bfloat16, mode, dec, true));
        if (rows > 32) {
            try t.expectEqual(Row32Route.fallback, row32I8Route(2048, 2048, rows, 2, 64, .bfloat16, mode, dec, true));
            try t.expect(!row32EpilogueFits(.rope, 2048, 2048, rows, 1, 64, .bfloat16, mode, dec, true));
        }
    }
    for ([_]c_int{ 1, 16, 65 }) |rows| {
        try t.expect(!segmentedRow32I8Fits(2048, 1024, .{ 512, 1024, 1024 }, rows, 64, .bfloat16, mode, dec, true));
    }
    var off = mode;
    off.i8_row32 = false;
    try t.expectEqual(Row32Route.fallback, row32I8Route(2048, 2048, 40, 1, 64, .bfloat16, off, dec, true));
    off = mode;
    off.thru_bf16 = true;
    try t.expectEqual(Row32Route.fallback, row32I8Route(2048, 2048, 40, 1, 64, .bfloat16, off, dec, true));
    try t.expectEqual(Row32Route.fallback, row32I8Route(2048, 2048, 40, 1, 64, .bfloat16, mode, dec, false));
    const prev = pr.nax_geom_force;
    pr.nax_geom_force = .{ .kph = 1, .nsplit = 1 };
    defer pr.nax_geom_force = prev;
    try t.expectEqual(Row32Route.fallback, row32I8Route(2048, 2048, 40, 1, 64, .bfloat16, mode, dec, true));
}

fn expectJoinedParity(got: []const u16, ref: []const u16) !void {
    var err: f64 = 0;
    var power: f64 = 0;
    for (got, ref) |g, r| {
        const value: f64 = @as(f32, @bitCast(@as(u32, g) << 16));
        const want: f64 = @as(f32, @bitCast(@as(u32, r) << 16));
        try std.testing.expect(std.math.isFinite(value) and std.math.isFinite(want));
        err += (value - want) * (value - want);
        power += want * want;
    }
    // A silent fall back to the BF16 reference would have zero error.
    try std.testing.expect(err > 0 and power > 0 and @sqrt(err / power) < 0.01);
}

pub fn testCase26() !void {
    const t = std.testing;
    const trunk = @import("trunk.zig");
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.int8PrefillActive()) return error.SkipZigTest;
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    const prev = kernels.activeDecode();
    defer kernels.setDecodeParams(prev);
    kernels.setDecodeParams(dec);
    const enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = enabled;
    const s = mlx.engine.stream();
    const eng = mlx.engine.enter(s);
    defer eng.end();
    const joined = trunk.joinedRows(true);
    defer _ = trunk.joinedRows(joined);
    const bf: Mode = .{ .exact = true, .wide = true };
    const int8: Mode = .{ .exact = true, .wide = true, .i8_row32 = true };
    const in = 256;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // One impulse per Hadamard block isolates weight rounding for the 1% check.
    // Vary both row and block so swapped or duplicated chunk boundaries fail.
    const data = try a.alloc(u16, 65 * in);
    @memset(data, 0);
    for (0..65) |r| {
        data[r * in + r] = bf16FromF32(1);
        data[r * in + 255 - r] = bf16FromF32(-0.5);
    }
    for (1..4) |segs| {
        const width: c_int = if (segs == 1) 512 else if (segs == 2) 1280 else 2048;
        const bounds: [3]c_int = if (segs == 3) .{ 1024, 1536, 2048 } else if (segs == 2) .{ 768, 1280, 1280 } else @splat(width);
        const rig = try RowsRig.init(a, 0x8420 + segs, in, @intCast(width), 1, 64);
        const bank = try RowsRig.Uploaded.init(rig);
        defer bank.deinit();
        const scales = try a.alloc(u16, segs * in);
        for (scales, 0..) |*v, i| v.* = exl3.f32ToF16Bits(if (i / in == 0) 1 else if (i / in == 1) -0.5 else 0.25);
        const suh = try host_side.made(mlx.mlx_array_new_data(scales.ptr, &.{ @intCast(segs), in }, 2, .float16));
        defer _ = mlx.mlx_array_free(suh);
        const sh: trunk.Shared = .{
            .p = .{ .trellis = bank.tr, .suh = suh, .svh = bank.svh },
            .cols = .{ 0, bounds[0], bounds[1], bounds[2], width },
            .count = segs,
        };
        const widths: []const c_int = if (segs == 1) &.{ 64, 33, 40, 48, 65 } else &.{ 64, 24, 32, 40, 16 };
        for (widths) |rows| {
            const gs = try @import("linear.zig").GemmScope.begin();
            defer gs.end();
            const x = try host_side.made(mlx.mlx_array_new_data(data.ptr, &.{ rows, in }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(x);
            if (rows == 65) {
                try t.expect(!projectRowsI8Serves(x, bank.tr, suh, bank.svh, int8));
                continue;
            }
            var got: [3]mlx.mlx_array = @splat(.{});
            defer freeZeroedArrays(got[0..segs]);
            if (rows == 40) {
                const simd = device.forceMatrix(false);
                defer simd.end();
                try t.expect(!pr.projectRowsSegmentedI8Serves(x, bank.tr, suh, bank.svh, bounds, int8));
                try t.expect(!try trunk.sharedProject(s, x, sh, dec, got[0..segs], true));
            }
            const ref = if (segs == 1)
                try projectRows(s, x, bank.tr, suh, bank.svh, bf)
            else
                try projectRowsSegmented(s, x, bank.tr, suh, bank.svh, bounds, bf);
            defer _ = mlx.mlx_array_free(ref);
            const late = mlx.engine.latePipelines();
            {
                const seal = rows != 64 and rows > 16;
                if (seal) mlx.engine.seal(true);
                defer if (seal) mlx.engine.seal(false);
                if (segs == 1) {
                    try t.expect(projectRowsI8Serves(x, bank.tr, suh, bank.svh, int8));
                    got[0] = try projectRows(s, x, bank.tr, suh, bank.svh, int8);
                } else {
                    try t.expectEqual(rows > 16, pr.projectRowsSegmentedI8Serves(x, bank.tr, suh, bank.svh, bounds, int8));
                    try t.expect(try trunk.sharedProject(s, x, sh, dec, got[0..segs], true));
                }
                try t.expectEqual(late, mlx.engine.latePipelines());
            }
            var solo: [16][3]mlx.mlx_array = @splat(@splat(.{}));
            defer if (rows == 16) {
                for (&solo) |*part| freeZeroedArrays(part[0..segs]);
            };
            if (rows == 16) {
                for (&solo, 0..) |*part, r| {
                    const one = try host_side.made(mlx.mlx_array_new_data(data[r * in ..].ptr, &.{ 1, in }, 2, .bfloat16));
                    defer _ = mlx.mlx_array_free(one);
                    try t.expect(try trunk.sharedProject(s, one, sh, dec, part[0..segs], true));
                }
            }
            // Exercise the unpadded 17+16 split too, after the sealed joined launch.
            var direct: mlx.mlx_array = .{};
            defer _ = mlx.mlx_array_free(direct);
            if (rows == 33) {
                const was = trunk.joinedRows(false);
                defer _ = trunk.joinedRows(was);
                direct = try pr.projectRowsI8(s, x, bank.tr, suh, bank.svh, null);
            }
            try mlx.check(mlx.mlx_array_eval(ref));
            const want = mlx.mlx_array_data_bfloat16(ref) orelse return error.Unreadable;
            for (got[0..segs], 0..) |y, i| {
                const cols = sh.cols[i + 1] - sh.cols[i];
                try t.expectEqualSlices(c_int, &.{ rows, cols }, mlx.getShape(y));
                try mlx.check(mlx.mlx_array_eval(y));
                const actual = (mlx.mlx_array_data_bfloat16(y) orelse return error.Unreadable)[0..@intCast(rows * cols)];
                const start: usize = @intCast(rows * sh.cols[i]);
                const expected = want[start..][0..actual.len];
                if (rows == 16) {
                    const n: usize = @intCast(cols);
                    for (&solo, 0..) |*part, r| {
                        const single = mlx.mlx_array_data_bfloat16(part[i]) orelse return error.Unreadable;
                        try t.expectEqualSlices(u16, single[0..n], actual[r * n ..][0..n]);
                    }
                    try t.expectEqualSlices(u16, expected, actual);
                } else {
                    try expectJoinedParity(actual, expected);
                    if (rows == 33) {
                        const plain = mlx.mlx_array_data_bfloat16(direct) orelse return error.Unreadable;
                        try t.expectEqualSlices(u16, plain[0..actual.len], actual);
                    }
                }
            }
        }
        // Use the same two-block inputs for folded and split output on both MMA shapes.
        if (segs == 1) {
            const gs = try @import("linear.zig").GemmScope.begin();
            defer gs.end();
            const was = trunk.joinedRows(false);
            defer _ = trunk.joinedRows(was);
            for ([_]c_int{ 15, 25 }) |rows| {
                const x = try host_side.made(mlx.mlx_array_new_data(data.ptr, &.{ rows, in }, 2, .bfloat16));
                defer _ = mlx.mlx_array_free(x);
                const ref = try projectRows(s, x, bank.tr, suh, bank.svh, bf);
                defer _ = mlx.mlx_array_free(ref);
                try mlx.check(mlx.mlx_array_eval(ref));
                const count: usize = @intCast(rows * width);
                const want = (mlx.mlx_array_data_bfloat16(ref) orelse return error.Unreadable)[0..count];
                for ([_]c_int{ 1, 2 }) |splits| {
                    const y = try pr.projectRowsI8(s, x, bank.tr, suh, bank.svh, splits);
                    defer _ = mlx.mlx_array_free(y);
                    try mlx.check(mlx.mlx_array_eval(y));
                    try t.expectEqualSlices(c_int, &.{ rows, width }, mlx.getShape(y));
                    try expectJoinedParity((mlx.mlx_array_data_bfloat16(y) orelse return error.Unreadable)[0..count], want);
                }
            }
        }
    }
}

pub fn testCase27() !void {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    kernels.setDecodeParams(dec);

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = mlx.engine.stream();
    const eng = mlx.engine.enter(es);
    defer eng.end();

    // Multi-chunk ROW_CAP=1 wide NAX (`TGRP=8`, `tgm[256]` = 512 halves):
    // CHUNK=256 fits 2 buffers (512 halves); CHUNK=384 and CHUNK=512 exceed 512 halves and MUST keep NBUF=1
    // (regression test for OOB threadgroup staging on chunk 1 in rows_nax and rows_nax_pend).
    const Case = struct { in_dim: c_int, chunk: c_int };
    for ([_]Case{
        .{ .in_dim = 2048, .chunk = 256 },
        .{ .in_dim = 1536, .chunk = 384 },
        .{ .in_dim = 2048, .chunk = 512 },
    }, 0..) |c, ci| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const rig = try RowsRig.init(a, 0x7610 + ci, @intCast(c.in_dim), 256, 1, 80);
        const up = try RowsRig.Uploaded.init(rig);
        defer up.deinit();

        const x16 = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &.{ 1, c.in_dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(x16);
        var xbf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xbf);
        try mlx.check(mlx.mlx_astype(&xbf, x16, .bfloat16, es));
        try mlx.check(mlx.mlx_array_eval(xbf));

        const l: RowsLaunch = .{ .in_dim = c.in_dim, .out_dim = 256, .rows = 1, .groups = 1, .n = 80, .out_dt = .bfloat16 };
        const g_ref: RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 2, .chunk = c.chunk, .nax = true, .unr = 2, .r32 = true, .sw = true };
        const g_wide: RowsGeom = .{ .tgrp = 8, .kph = 1, .nsplit = 2, .chunk = c.chunk, .nax = true, .unr = 2, .r32 = true, .sw = true };

        const y_ref = try launchRows(es, xbf, up.tr, up.suh, up.svh, l, g_ref, try rowsKernel(g_ref), null, null);
        defer _ = mlx.mlx_array_free(y_ref);
        const y_wide = try launchRows(es, xbf, up.tr, up.suh, up.svh, l, g_wide, try rowsKernel(g_wide), null, null);
        defer _ = mlx.mlx_array_free(y_wide);

        // Also test `rows_nax_pend` (`launchRowsFrom`) with `TGRP=8, CHUNK=c.chunk`.
        const rig_a = try RowsRig.init(a, 0x7710 + ci, 256, @intCast(c.in_dim), 1, 80);
        const up_a = try RowsRig.Uploaded.init(rig_a);
        defer up_a.deinit();
        const xa16 = try host_side.made(mlx.mlx_array_new_data(rig_a.xh.ptr, &.{ 1, 256 }, 2, .float16));
        defer _ = mlx.mlx_array_free(xa16);
        var xabf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xabf);
        try mlx.check(mlx.mlx_astype(&xabf, xa16, .bfloat16, es));
        const la: RowsLaunch = .{ .in_dim = 256, .out_dim = c.in_dim, .rows = 1, .groups = 1, .n = 80, .out_dt = .bfloat16 };
        const ga: RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 2, .chunk = 128, .nax = true, .unr = 2, .r32 = true, .sw = true };
        const part = try launchRowsParts(es, xabf, up_a.tr, up_a.suh, up_a.svh, la, ga);
        defer _ = mlx.mlx_array_free(part);
        const pend: Pending = .{ .xsplit = ga.nsplit, .xodim = c.in_dim, .xdt = .bfloat16 };
        const p_ref = try launchRowsFrom(es, part, up_a.svh, pend, up.tr, up.suh, up.svh, l, g_ref, null);
        defer _ = mlx.mlx_array_free(p_ref);
        const p_wide = try launchRowsFrom(es, part, up_a.svh, pend, up.tr, up.suh, up.svh, l, g_wide, null);
        defer _ = mlx.mlx_array_free(p_wide);

        const ev = mlx.mlx_vector_array_new_data(&.{ y_ref, y_wide, p_ref, p_wide }, 4);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
        try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(y_ref) orelse return error.Unreadable)[0..256], (mlx.mlx_array_data_bfloat16(y_wide) orelse return error.Unreadable)[0..256]);
        try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(p_ref) orelse return error.Unreadable)[0..256], (mlx.mlx_array_data_bfloat16(p_wide) orelse return error.Unreadable)[0..256]);
    }
}
