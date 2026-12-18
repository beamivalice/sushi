//! Dense trellis linears: a trunk weight stored as a one-bank (or, for a grouped projection, G-bank) EXL3/STQ
//! projection and served by the expert kernels. Up to `PROJECT_ROWS_MAX` rows ride the multi-row kernel (two
//! dispatches, each weight decoded once for every row); wider chunks the sorted GEMM over a window table built on the
//! host from the known row order, so no GPU drain.
const std = @import("std");
const exl3_call = @import("call.zig");
const mlx = @import("mlx_host").mlx;
const host_side = @import("host_side.zig");
const device = @import("sushi_device");
const exl3 = @import("expert_exl3.zig");
const kernels = @import("expert_exl3_kernels.zig");
const project_rows = @import("project_rows.zig");
const project_rows_dispatch = @import("project_rows_dispatch.zig");
const trunk_gemm = @import("trunk_gemm.zig");
const root = @import("root.zig");
const expectError = @import("test_expect.zig").expectError;

/// Tests and the trunk bench: `rows` is the served arm up to `PROJECT_ROWS_MAX`, `gemm` the sorted GEMM at any width,
/// `gemv` the indexed GEMV (one row per bank).
pub const Arm = enum { rows, gemm, gemv };

/// Per-call launch options; the default is a plain serial call.
pub const Opts = struct {
    rows: project_rows.Mode = .{},
    /// The caller's transient bill holds `trunk_gemm.DECODED_SCRATCH_BYTES` (or `decoded_max_weights` f16); others keep the sorted GEMM.
    decoded_billed: bool = false,
    decoded_max_weights: usize = trunk_gemm.DECODED_MAX_WEIGHTS,
    decoded_min_rows: c_int = trunk_gemm.DECODED_MIN_ROWS,
};

/// `x` [rows, in] through the one-bank projection `p` (trellis [1, in/16, out/16, n]): [rows, out] in x's dtype.
pub fn linear(s: mlx.mlx_stream, x: mlx.mlx_array, p: root.Proj, dec: exl3.Decode) anyerror!mlx.mlx_array {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linear", .{s, x, p, dec});
    return linearWith(s, x, p, dec, .{});
}

pub fn linearWith(s: mlx.mlx_stream, x: mlx.mlx_array, p: root.Proj, dec: exl3.Decode, opts: Opts) anyerror!mlx.mlx_array {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearWith", .{s, x, p, dec, opts});
    const rows: usize = @intCast(mlx.getShape(x)[0]);
    return run(s, x, p, dec, 1, rows, opts);
}

/// `x` [G, rows, in] through the G-bank projection `p` (bank g serves x[g]): [G, rows, out] in x's dtype.
pub fn linearGrouped(s: mlx.mlx_stream, x: mlx.mlx_array, p: root.Proj, dec: exl3.Decode) anyerror!mlx.mlx_array {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearGrouped", .{s, x, p, dec});
    return linearGroupedWith(s, x, p, dec, .{});
}

pub fn linearGroupedWith(s: mlx.mlx_stream, x: mlx.mlx_array, p: root.Proj, dec: exl3.Decode, opts: Opts) anyerror!mlx.mlx_array {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearGroupedWith", .{s, x, p, dec, opts});
    const sh = mlx.getShape(x);
    if (sh.len != 3) return error.BadExl3Shape;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ sh[0] * sh[1], sh[2] }, 2, s));
    const y = try run(s, flat, p, dec, @intCast(sh[0]), @intCast(sh[1]), opts);
    defer _ = mlx.mlx_array_free(y);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y, &[_]c_int{ sh[0], sh[1], mlx.getShape(y)[1] }, 3, s));
    return out;
}

/// `x` `[G, rows, in]` through the G-bank `a`, then that result as `[rows, G * mid]` through the one-bank `b`:
/// `linearGroupedWith` then `linearWith`, bit for bit, in one dispatch fewer, because `b`'s launch sums `a`'s k-split
/// partials where it reads its input. Null, with nothing made, when the two are not launches this serves: a row count
/// past one multi-row launch, an `a` whose launch has no finish, a forced arm. With `expand` the result is `b`'s rows
/// expanded into it (`linearExpanded`), or null where `b`'s finish cannot.
pub fn linearPair(s: mlx.mlx_stream, x: mlx.mlx_array, a: root.Proj, b: root.Proj, dec_a: exl3.Decode, dec_b: exl3.Decode, opts: Opts, expand: ?project_rows.Expand) anyerror!?mlx.mlx_array {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearPair", .{s, x, a, b, dec_a, dec_b, opts, expand});
    if (force_arm != null or dec_b.codebook == .pair1) return null;
    const xs = mlx.getShape(x);
    const ta = mlx.getShape(a.trellis);
    const tb = mlx.getShape(b.trellis);
    if (xs.len != 3 or ta.len != 4 or tb.len != 4 or ta[0] != xs[0] or tb[0] != 1) return error.BadExl3Shape;
    const groups = xs[0];
    const rows = xs[1];
    const in = xs[2];
    const mid = ta[2] * 16;
    const out = tb[2] * 16;
    const dt = mlx.mlx_array_dtype(x);
    if (ta[1] * 16 != in or tb[1] * 16 != groups * mid or @rem(in, 128) != 0 or @rem(mid, 128) != 0 or @rem(out, 128) != 0) return error.BadExl3Shape;
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return error.BadExl3Shape;
    if (rows < 1 or rows > project_rows.rowsMax(opts.rows)) return null;
    const ga = project_rows.rowsGeometry(in, mid, rows, groups, ta[3], opts.rows);
    var gb = project_rows.rowsGeometry(groups * mid, out, rows, 1, tb[3], opts.rows);
    // Four output tile pairs share one finish of the input partials. Each pair keeps its four K phases.
    if (!gb.nax and !gb.smat and rows == 1 and (groups == 2 or groups == 4) and mid == 1024 and out == 5120 and
        ga.nsplit == 8 and tb[3] == 80 and dt == .bfloat16 and dec_b.codebook.isHashMask())
    {
        const gpu = device.current();
        if (gpu.has(.matrix_g17) and (gpu.class == .s or gpu.class == .d)) gb.tgrp = 4;
    }
    for ([_]project_rows.RowsGeom{ ga, gb }) |g| if (rows > project_rows.geomRowsMax(g)) return null;
    if (gb.smat and dt != .bfloat16) return null;
    if (!project_rows.hasFinish(ga)) return null;
    const lb: project_rows.RowsLaunch = .{ .in_dim = groups * mid, .out_dim = out, .rows = rows, .groups = 1, .n = (try kernels.packedRate(tb[3])).n, .out_dt = dt };
    const fitted = if (expand) |e| project_rows.fitExpand(lb, gb, e) orelse return null else null;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ groups * rows, in }, 2, s));
    try dec_a.requireTable();
    kernels.setDecodeParams(dec_a);
    const part = try project_rows.launchRowsParts(s, flat, a.trellis, a.suh, a.svh, .{ .in_dim = in, .out_dim = mid, .rows = rows, .groups = groups, .n = (try kernels.packedRate(ta[3])).n, .out_dt = dt }, ga);
    defer _ = mlx.mlx_array_free(part);
    try dec_b.requireTable();
    kernels.setDecodeParams(dec_b);
    return try project_rows.launchRowsFrom(s, part, a.svh, .{ .xsplit = ga.nsplit, .xodim = mid, .xdt = dt }, b.trellis, b.suh, b.svh, lb, gb, fitted);
}

/// A one-bank launch's k-split partials, `[rows * nsplit, out]` f32: row r's split s at row `r * nsplit + s`.
pub const Parts = struct { part: mlx.mlx_array, nsplit: c_int, out: c_int };

/// `linearWith` of f32 rows `x` `[rows, in]` through bf16 (`opts.rows.thru_bf16`) left as its launch's partials, for a
/// reader that finishes them as `rows_finish_thru` does: the parts summed in order, H128, `psc · svh`, the bf16
/// rounding. The caller frees `part`. Null, with nothing made, where the launch folds its finish or does not serve the
/// rows (a forced arm, rows past one multi-row launch, a bank of another shape).
pub fn linearParts(s: mlx.mlx_stream, x: mlx.mlx_array, p: root.Proj, dec: exl3.Decode, opts: Opts) anyerror!?Parts {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearParts", .{s, x, p, dec, opts});
    if (p.columns != null or force_arm != null or !opts.rows.thru_bf16 or dec.codebook == .pair1) return null;
    const xs = mlx.getShape(x);
    const t = mlx.getShape(p.trellis);
    if (xs.len != 2 or t.len != 4 or t[0] != 1 or t[1] * 16 != xs[1] or mlx.mlx_array_dtype(x) != .float32) return null;
    const rows = xs[0];
    const in = xs[1];
    const out = t[2] * 16;
    if (@rem(in, 128) != 0 or @rem(out, 128) != 0 or rows < 1 or rows > project_rows.rowsMax(opts.rows)) return null;
    const g = project_rows.rowsGeometry(in, out, rows, 1, t[3], opts.rows);
    if (rows > project_rows.geomRowsMax(g) or !project_rows.hasFinish(g)) return null;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    const l: project_rows.RowsLaunch = .{ .in_dim = in, .out_dim = out, .rows = rows, .groups = 1, .n = (try kernels.packedRate(t[3])).n, .out_dt = .float32, .thru = true };
    return .{ .part = try project_rows.launchRowsParts(s, x, p.trellis, p.suh, p.svh, l, g), .nsplit = g.nsplit, .out = out };
}

/// The one-bank through launch of f32 rows `x` [rows, in] through `p` that a counted launch takes, or null where none
/// serves (a forced arm, rows past one multi-row launch, a bank of another shape).
fn countedLaunch(x: mlx.mlx_array, p: root.Proj, opts: Opts) !?struct { l: project_rows.RowsLaunch, g: project_rows.RowsGeom } {
    if (p.columns != null or force_arm != null or !opts.rows.thru_bf16) return null;
    const xs = mlx.getShape(x);
    const t = mlx.getShape(p.trellis);
    if (xs.len != 2 or t.len != 4 or t[0] != 1 or t[1] * 16 != xs[1] or mlx.mlx_array_dtype(x) != .float32) return null;
    const rows = xs[0];
    if (@rem(xs[1], 128) != 0 or @rem(t[2] * 16, 128) != 0 or rows < 1 or rows > project_rows.rowsMax(opts.rows)) return null;
    const g = project_rows.rowsGeometry(xs[1], t[2] * 16, rows, 1, t[3], opts.rows);
    if (rows > project_rows.geomRowsMax(g)) return null;
    return .{ .l = .{ .in_dim = xs[1], .out_dim = t[2] * 16, .rows = rows, .groups = 1, .n = (try kernels.packedRate(t[3])).n, .out_dt = .float32, .thru = true }, .g = g };
}

/// `linearParts`' launch finishing its own partials where the stream has a counter page (`project_rows.launchRowsCounted`):
/// the rows `[rows, out]` that `linearWith` through bf16 gives (f32; bf16 when `c` is `stored`; rms-normed when
/// `normed`), one dispatch. Null, with nothing launched, where `linearParts` is null or the stream has no page.
pub fn linearCounted(s: mlx.mlx_stream, x: mlx.mlx_array, p: root.Proj, dec: exl3.Decode, opts: Opts, c: project_rows.Counted) anyerror!?mlx.mlx_array {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearCounted", .{s, x, p, dec, opts, c});
    if (dec.codebook == .pair1) return null;
    const k = (try countedLaunch(x, p, opts)) orelse return null;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    if (!project_rows.countedFits(s, k.l, k.g, c)) return null;
    return project_rows.launchRowsCounted(s, x, p.trellis, p.suh, p.svh, k.l, k.g, c);
}

/// `silu(linearWith(x, gate)) · linearWith(x, up)` through bf16 of f32 rows `x` [rows, in], two banks of one shape, in
/// one counted launch (`project_rows.launchRowsPair`): `[rows, out]` f32, the bytes of the two launches, their finishes
/// and an f32 SwiGLU as MLX's Sigmoid and Multiply give it. Null, with nothing launched, where no counted launch serves.
pub fn linearPairCounted(s: mlx.mlx_stream, x: mlx.mlx_array, gate: root.Proj, up: root.Proj, dec: exl3.Decode, opts: Opts) anyerror!?mlx.mlx_array {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearPairCounted", .{s, x, gate, up, dec, opts});
    if (dec.codebook == .pair1) return null;
    const k = (try countedLaunch(x, gate, opts)) orelse return null;
    if (!std.mem.eql(c_int, mlx.getShape(gate.trellis), mlx.getShape(up.trellis))) return null;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    if (!project_rows.pairFits(s, k.l, k.g)) return null;
    return project_rows.launchRowsPair(s, x, .{ gate.trellis, gate.suh, gate.svh }, .{ up.trellis, up.suh, up.svh }, k.l, k.g);
}

/// Whether decode-once dense INT8 NAX serves this linear call: caller must bill decoded scratch (`opts.decoded_billed`),
/// `rows` must reach `DENSE_I8_FAST_MIN_ROWS` (and any explicit `opts.decoded_min_rows` override), and 1-byte `int8`
/// weight scratch must fit inside FP16's `2 * opts.decoded_max_weights` byte envelope (excluding `lm_head`).
fn denseI8FastServesOpts(s: mlx.mlx_stream, rows: usize, in_dim: c_int, out_dim: c_int, groups: usize, opts: Opts) bool {
    if (!opts.decoded_billed) return false;
    const min_rows: c_int = if (opts.decoded_min_rows == trunk_gemm.DECODED_MIN_ROWS)
        kernels.DENSE_I8_FAST_MIN_ROWS
    else
        @max(kernels.DENSE_I8_FAST_MIN_ROWS, opts.decoded_min_rows);
    const cap = std.math.mul(usize, 2, opts.decoded_max_weights) catch std.math.maxInt(usize);
    return kernels.denseI8FastServesDims(s, rows, in_dim, out_dim, groups, min_rows, cap);
}

/// `linearGroupedWith` whose result leaves as `[rows, G * out]`, bank g's columns from `g * out`: what a transpose and
/// a reshape of it give, without their copy, because the launch's finish writes the rows that way. Null, with nothing
/// made, where no such finish serves: a row count past one multi-row launch, a launch that folds its finish, a forced arm.
pub fn linearGroupedRows(s: mlx.mlx_stream, x: mlx.mlx_array, p: root.Proj, dec: exl3.Decode, opts: Opts) anyerror!?mlx.mlx_array {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearGroupedRows", .{s, x, p, dec, opts});
    if (force_arm != null) return null;
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(p.trellis);
    if (xs.len != 3 or ts.len != 4 or ts[0] != xs[0] or ts[1] * 16 != xs[2]) return error.BadExl3Shape;
    const groups = xs[0];
    const rows = xs[1];
    const out = ts[2] * 16;
    if (@rem(xs[2], 128) != 0 or @rem(out, 128) != 0) return null;
    if (rows < 1) return null;
    if (rows > project_rows.rowsMax(opts.rows)) {
        if (p.columns != null or opts.rows.thru_bf16 or opts.rows.out_f32 or
            mlx.mlx_array_dtype(p.trellis) != .uint16 or mlx.mlx_array_dtype(p.suh) != .float16 or mlx.mlx_array_dtype(p.svh) != .float16 or
            !denseI8FastServesOpts(s, @intCast(rows), xs[2], out, @intCast(groups), opts)) return null;
        try dec.requireTable();
        const rate = try kernels.packedRate(ts[3]);
        if (!kernels.int8NaxServes(dec, rate, out)) return null;
        const scope = host_side.enter(s);
        defer scope.end();
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ groups * rows, xs[2] }, 2, s));
        const inputs = try gemmInputs(@intCast(groups), @intCast(rows), kernels.gemmWindowRows());
        kernels.setDecodeParams(dec);
        var prepared = try kernels.prepareIndexedI8(s, flat, p.suh, inputs.slots);
        defer prepared.deinit();
        return try kernels.denseNaxI8FastFused(s, prepared, p.trellis, p.svh, null, mlx.mlx_array_dtype(x), true);
    }
    if (rows > project_rows.ROWS_NAX_BF16_MAX) {
        if (p.columns != null or mlx.mlx_array_dtype(p.trellis) != .uint16) return null;
        const dt = mlx.mlx_array_dtype(x);
        if (!project_rows.row32EpilogueFits(.row_major, xs[2], out, rows, groups, ts[3], dt, opts.rows, dec, kernels.int8PrefillActive())) return null;
        if (mlx.mlx_array_dtype(p.suh) != .float16 or mlx.mlx_array_size(p.suh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(xs[2]))) return null;
        if (mlx.mlx_array_dtype(p.svh) != .float16 or mlx.mlx_array_size(p.svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out))) return null;
        const nsplit = project_rows.row32AutoNsplit(xs[2], out, groups);
        if (nsplit <= 1) return null;
        const out_dt: mlx.mlx_dtype = if (opts.rows.out_f32) .float32 else dt;
        const l: project_rows.RowsLaunch = .{ .in_dim = xs[2], .out_dim = out, .rows = rows, .groups = groups, .n = (try kernels.packedRate(ts[3])).n, .out_dt = out_dt };
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ groups * rows, xs[2] }, 2, s));
        try dec.requireTable();
        kernels.setDecodeParams(dec);
        const part = try project_rows.launchRowsI8Parts(s, flat, p.trellis, p.suh, p.svh, out_dt, nsplit, null);
        defer _ = mlx.mlx_array_free(part);
        return try project_rows.rowsFinishRowMajor(s, part, p.svh, l, nsplit);
    }
    const g = project_rows.rowsGeometry(xs[2], out, rows, groups, ts[3], opts.rows);
    if (rows > project_rows.geomRowsMax(g) or !project_rows.hasFinish(g)) return null;
    const l: project_rows.RowsLaunch = .{ .in_dim = xs[2], .out_dim = out, .rows = rows, .groups = groups, .n = (try kernels.packedRate(ts[3])).n, .out_dt = mlx.mlx_array_dtype(x) };
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ groups * rows, xs[2] }, 2, s));
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    const part = try project_rows.launchRowsParts(s, flat, p.trellis, p.suh, p.svh, l, g);
    defer _ = mlx.mlx_array_free(part);
    return try project_rows.rowsFinishRowMajor(s, part, p.svh, l, g.nsplit);
}

/// `linearWith` whose rows leave expanded into `expand`'s streams `[rows, hc, out]`: stream i of a row y is
/// `fma(post[i], y, sum over j of fma(comb[j][i], x[j], acc))` in x's dtype, y rounded to it first. The launch's finish
/// does it, so the expand costs no dispatch. Null, with nothing made, where no such finish serves: a row count past
/// one multi-row launch, a launch that folds its finish, a forced arm, streams of another dtype or shape.
pub fn linearExpanded(s: mlx.mlx_stream, x: mlx.mlx_array, p: root.Proj, dec: exl3.Decode, opts: Opts, expand: project_rows.Expand) anyerror!?mlx.mlx_array {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearExpanded", .{s, x, p, dec, opts, expand});
    if (force_arm != null) return null;
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(p.trellis);
    if (xs.len != 2 or ts.len != 4 or ts[0] != 1 or ts[1] * 16 != xs[1]) return error.BadExl3Shape;
    const rows = xs[0];
    const out = ts[2] * 16;
    const dt = mlx.mlx_array_dtype(x);
    if (@rem(xs[1], 128) != 0 or @rem(out, 128) != 0) return null;
    if (rows < 1 or rows > project_rows.rowsMax(opts.rows)) return null;
    if (rows > project_rows.ROWS_NAX_BF16_MAX) {
        if (p.columns != null or mlx.mlx_array_dtype(p.trellis) != .uint16) return null;
        const out_dt: mlx.mlx_dtype = if (opts.rows.out_f32) .float32 else dt;
        const fitted = project_rows.fitExpandDims(rows, out, out_dt, expand) orelse return null;
        if (!project_rows.row32EpilogueFits(.hc_expand, xs[1], out, rows, 1, ts[3], dt, opts.rows, dec, kernels.int8PrefillActive())) return null;
        if (mlx.mlx_array_dtype(p.suh) != .float16 or mlx.mlx_array_size(p.suh) != @as(usize, @intCast(xs[1]))) return null;
        if (mlx.mlx_array_dtype(p.svh) != .float16 or mlx.mlx_array_size(p.svh) != @as(usize, @intCast(out))) return null;
        const nsplit = project_rows.row32AutoNsplit(xs[1], out, 1);
        if (nsplit <= 1) return null;
        const l: project_rows.RowsLaunch = .{ .in_dim = xs[1], .out_dim = out, .rows = rows, .groups = 1, .n = (try kernels.packedRate(ts[3])).n, .out_dt = out_dt };
        try dec.requireTable();
        kernels.setDecodeParams(dec);
        const part = try project_rows.launchRowsI8Parts(s, x, p.trellis, p.suh, p.svh, out_dt, nsplit, null);
        defer _ = mlx.mlx_array_free(part);
        return try project_rows.rowsFinishExpand(s, part, p.svh, l, nsplit, fitted);
    }
    const g = project_rows.rowsGeometry(xs[1], out, rows, 1, ts[3], opts.rows);
    if (rows > project_rows.geomRowsMax(g)) return null;
    const l: project_rows.RowsLaunch = .{ .in_dim = xs[1], .out_dim = out, .rows = rows, .groups = 1, .n = (try kernels.packedRate(ts[3])).n, .out_dt = dt };
    const fitted = project_rows.fitExpand(l, g, expand) orelse return null;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    const part = try project_rows.launchRowsParts(s, x, p.trellis, p.suh, p.svh, l, g);
    defer _ = mlx.mlx_array_free(part);
    return try project_rows.rowsFinishExpand(s, part, p.svh, l, g.nsplit, fitted);
}

/// Projects `x` `[rows, in]` (`17..32` rows) through two independent one-bank STQ linears `(a, b)` sharing `dec`,
/// deduplicating `prepareIndexedI8(x)` into one `sushi_exl3_token_pair_unsorted_i8` dispatch.
/// Returns null, with nothing launched, when the row-32 INT8 pair path does not serve `(a, b)`.
pub fn linearPairSharedI8(s: mlx.mlx_stream, x: mlx.mlx_array, a: root.Proj, b: root.Proj, dec_a: exl3.Decode, dec_b: exl3.Decode, opts: Opts) anyerror!?[2]mlx.mlx_array {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearPairSharedI8", .{s, x, a, b, dec_a, dec_b, opts});
    if (force_arm != null or !std.meta.eql(dec_a, dec_b)) return null;
    const xs = mlx.getShape(x);
    if (xs.len != 2) return null;
    const rows = xs[0];
    if (rows <= project_rows.ROWS_NAX_BF16_MAX or rows > project_rows.rowsMax(opts.rows)) return null;
    if (!opts.rows.i8_row32 or opts.rows.thru_bf16) return null;
    const scope = host_side.enter(s);
    defer scope.end();
    try dec_a.requireTable();
    kernels.setDecodeParams(dec_a);
    if (!project_rows.projectRowsPairI8Serves(x, a.trellis, a.suh, a.svh, a.columns, b.trellis, b.suh, b.svh, b.columns, opts.rows)) return null;
    const out_dt: mlx.mlx_dtype = if (opts.rows.out_f32) .float32 else mlx.mlx_array_dtype(x);
    return try project_rows.projectRowsPairI8(s, x, a.trellis, a.suh, a.svh, a.columns, b.trellis, b.suh, b.svh, b.columns, out_dt);
}

/// The most linears one shared-input launch serves.
pub const SHARED_MAX: usize = 4;

/// Linears that read the same rows, stacked along the output into one bank: trellis `[1, in/16, out/16, n]`, `suh`
/// `[S, in]` (one row per linear), `svh` `[1, out]`; linear s owns columns `cols[s]..cols[s + 1]`, each a multiple of 128.
pub const Shared = struct { p: root.Proj, cols: [SHARED_MAX + 1]c_int, count: usize, geo: ?*const Geo = null };

/// What a one-bank trunk linear's decode-width launches need from its weight, read once when the weight is bound: the
/// shape and rate, and per row count the launch geometry and its pinned configs (for `bf16` inputs, the trunk's).
/// A launch that finds no entry runs as `linearWith` does, reading the shapes off its operands.
pub const Geo = struct {
    in: c_int,
    out: c_int,
    n: u32,
    rows: [@intCast(project_rows.ROWS_NAX_BF16_MAX)]?Row = @splat(null),
    /// What `init` was asked, which names the geo in `get`.
    key: Key = .{},

    const Key = struct { shape: [4]c_int = @splat(0), dtype: mlx.mlx_dtype = .uint16, bounds: ?[3]c_int = null, nax: bool = false, exact: bool = true, smat_force: ?bool = null };

    pub const Row = struct {
        g: project_rows.RowsGeom,
        pin: project_rows.PinnedCfg,
        counted: project_rows_dispatch.PinnedCounted = .{},
    };

    /// `trellis` is `[1, in/16, out/16, n]`; `bounds` are the segment bounds of a stacked bank. `mode.exact` picks the
    /// arm a row count runs on, so the geo serves only launches of that `exact` (`linearGeo` declines the others). A
    /// weight the multi-row kernels do not take gets an empty geo.
    pub fn init(trellis: mlx.mlx_array, bounds: ?[3]c_int, mode: project_rows.Mode) anyerror!Geo {
        if (comptime exl3_call.remote) return exl3_call.call("linear_Geo_init", .{trellis, bounds, mode});
        var geo: Geo = .{ .in = 0, .out = 0, .n = 0 };
        const ts = mlx.getShape(trellis);
        if (ts.len == 4) geo.key = .{ .shape = ts[0..4].*, .dtype = mlx.mlx_array_dtype(trellis), .bounds = bounds, .nax = kernels.gemmNaxOn(), .exact = mode.exact, .smat_force = project_rows.smat_force };
        if (ts.len != 4 or ts[0] != 1 or mlx.mlx_array_dtype(trellis) != .uint16) return geo;
        const in = ts[1] * 16;
        const out = ts[2] * 16;
        if (@rem(in, 128) != 0 or @rem(out, 128) != 0) return geo;
        const rate = kernels.packedRate(ts[3]) catch return geo;
        geo.in = in;
        geo.out = out;
        geo.n = rate.n;
        for (&geo.rows, 1..) |*slot, rows| {
            const g = project_rows.rowsGeometry(in, out, @intCast(rows), 1, ts[3], .{ .exact = mode.exact });
            if (rows > project_rows.geomRowsMax(g)) continue;
            const l: project_rows.RowsLaunch = .{ .in_dim = in, .out_dim = out, .rows = @intCast(rows), .groups = 1, .n = rate.n, .out_dt = .bfloat16 };
            slot.* = .{
                .g = g,
                .pin = try project_rows.pinCfg(l, g, bounds),
                .counted = try project_rows_dispatch.pinCountedCfg(l, g, bounds),
            };
        }
        return geo;
    }

    /// The geo of a bank of `trellis`'s shape, made on first ask and kept for the process beside the configs it pins
    /// (banks of one shape share it), so a `Linear` holds a pointer. Not locked: ask on the MLX-owning thread.
    pub fn get(trellis: mlx.mlx_array, bounds: ?[3]c_int, mode: project_rows.Mode) anyerror!*const Geo {
        if (comptime exl3_call.remote) return exl3_call.call("linear_Geo_get", .{trellis, bounds, mode});
        const ts = mlx.getShape(trellis);
        if (ts.len != 4) return &empty_geo;
        const key: Key = .{ .shape = ts[0..4].*, .dtype = mlx.mlx_array_dtype(trellis), .bounds = bounds, .nax = kernels.gemmNaxOn(), .exact = mode.exact, .smat_force = project_rows.smat_force };
        for (geos.items) |g| if (std.meta.eql(g.key, key)) return g;
        const made = try std.heap.smp_allocator.create(Geo);
        errdefer std.heap.smp_allocator.destroy(made);
        made.* = try init(trellis, bounds, mode);
        try geos.append(std.heap.smp_allocator, made);
        return made;
    }

    /// The launch of `rows` rows, or null when it is not one the multi-row kernels serve.
    pub fn row(self: *const Geo, rows: c_int) ?Row {
        if (rows < 1 or rows > project_rows.ROWS_NAX_BF16_MAX) return null;
        return self.rows[@intCast(rows - 1)];
    }

    pub fn launch(self: *const Geo, rows: c_int) project_rows.RowsLaunch {
        return .{ .in_dim = self.in, .out_dim = self.out, .rows = rows, .groups = 1, .n = self.n, .out_dt = .bfloat16 };
    }
};

var geos: std.ArrayList(*const Geo) = .empty;
const empty_geo: Geo = .{ .in = 0, .out = 0, .n = 0 };

/// `x` [rows, in] in bf16 through the one-bank projection `p` whose `geo` holds the launch, or null when it does not:
/// the rows past the multi-row arm, a `force_arm` seam, a weight `geo` is empty for, a NAX launch after the NAX latch
/// set (the shape-reading path then picks the SIMD arm). [rows, out] otherwise, as `linearWith`.
pub fn linearGeo(s: mlx.mlx_stream, x: mlx.mlx_array, rows: c_int, p: root.Proj, geo: *const Geo, dec: exl3.Decode, opts: Opts) anyerror!?mlx.mlx_array {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearGeo", .{s, x, rows, p, geo, dec, opts});
    if (p.columns != null or force_arm != null or opts.rows.thru_bf16 or opts.rows.exact != geo.key.exact or rows > project_rows.rowsMax(opts.rows)) return null;
    const r = geo.row(rows) orelse return null;
    if (r.g.nax and !kernels.gemmNaxOn()) return null;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    var l = geo.launch(rows);
    if (opts.rows.out_f32) {
        l.in_dt = .bfloat16;
        l.out_dt = .float32;
    }
    const eff = dec.effectiveForRate(.{ .n = l.n });
    if (geo.key.bounds == null) {
        if (try project_rows_dispatch.tryPinnedCountedBf16(s, x, p.trellis, p.suh, p.svh, r.g, eff, r.counted, opts.rows.out_f32)) |y| return y;
    } else {
        if (try project_rows.tryCountedBf16(s, x, p.trellis, p.suh, p.svh, l, r.g, @splat(l.out_dim))) |y| return y;
    }
    return try project_rows.launchRows(s, x, p.trellis, p.suh, p.svh, l, r.g, try project_rows.rowsKernelFor(r.g, eff), null, if (opts.rows.out_f32) null else r.pin);
}

/// `x` [rows, in] (rows <= `project_rows.rowsMax(opts.rows)`) through every linear of `sh` in one multi-row launch: `outs[s]` is
/// linear s's [rows, width] in x's dtype (the caller frees each). A row holds the bar of its own linear's launch; the
/// sum order may differ from it, since the launch splits k for the stacked width.
pub fn linearShared(s: mlx.mlx_stream, x: mlx.mlx_array, sh: Shared, dec: exl3.Decode, outs: []mlx.mlx_array) anyerror!void {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearShared", .{s, x, sh, dec, outs});
    return linearSharedWith(s, x, sh, dec, outs, .{});
}

pub fn linearSharedWith(s: mlx.mlx_stream, x: mlx.mlx_array, sh: Shared, dec: exl3.Decode, outs: []mlx.mlx_array, opts: Opts) anyerror!void {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearSharedWith", .{s, x, sh, dec, outs, opts});
    try dec.requireTable();
    if (outs.len != sh.count) return error.BadExl3Shape;
    const rows: c_int = mlx.getShape(x)[0];
    kernels.setDecodeParams(dec);
    const total = sh.cols[sh.count];
    var bounds: [3]c_int = @splat(total);
    for (1..sh.count) |i| bounds[i - 1] = sh.cols[i];
    if (sh.p.columns == null and rows > project_rows.ROWS_NAX_BF16_MAX and rows <= project_rows.rowsMax(opts.rows) and
        project_rows.projectRowsSegmentedI8ServesFor(x, sh.p.trellis, sh.p.suh, sh.p.svh, bounds, opts.rows, dec))
    {
        const out_dt: mlx.mlx_dtype = if (opts.rows.out_f32) .float32 else mlx.mlx_array_dtype(x);
        try project_rows.projectRowsSegmentedI8Outs(s, x, sh.p.trellis, sh.p.suh, sh.p.svh, bounds, out_dt, null, outs);
        return;
    }
    const flat = try project_rows.projectRowsSegmented(s, x, sh.p.trellis, sh.p.suh, sh.p.svh, bounds, opts.rows);
    defer _ = mlx.mlx_array_free(flat);
    try splitShared(s, flat, rows, sh, outs);
}

/// `linearSharedWith` for bf16 `x` [rows, in] whose `sh.geo` holds the launch; false, with nothing made, when it does not.
pub fn linearSharedGeo(s: mlx.mlx_stream, x: mlx.mlx_array, rows: c_int, sh: Shared, dec: exl3.Decode, outs: []mlx.mlx_array, opts: Opts) anyerror!bool {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearSharedGeo", .{s, x, rows, sh, dec, outs, opts});
    const geo = sh.geo orelse return false;
    if (force_arm != null or opts.rows.thru_bf16 or opts.rows.exact != geo.key.exact or rows > project_rows.rowsMax(opts.rows)) return false;
    const r = geo.row(rows) orelse return false;
    if (r.g.nax and !kernels.gemmNaxOn()) return false;
    if (outs.len != sh.count) return error.BadExl3Shape;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    var bounds: [3]c_int = @splat(sh.cols[sh.count]);
    for (1..sh.count) |i| bounds[i - 1] = sh.cols[i];
    var l = geo.launch(rows);
    if (opts.rows.out_f32) {
        l.in_dt = .bfloat16;
        l.out_dt = .float32;
    }
    const eff = dec.effectiveForRate(.{ .n = l.n });
    const y = (if (geo.key.bounds != null and std.mem.eql(c_int, &geo.key.bounds.?, &bounds))
        try project_rows_dispatch.tryPinnedCountedBf16(s, x, sh.p.trellis, sh.p.suh, sh.p.svh, r.g, eff, r.counted, opts.rows.out_f32)
    else
        try project_rows.tryCountedBf16(s, x, sh.p.trellis, sh.p.suh, sh.p.svh, l, r.g, bounds)) orelse
        try project_rows.launchRows(s, x, sh.p.trellis, sh.p.suh, sh.p.svh, l, r.g, try project_rows.rowsKernelFor(r.g, eff), bounds, if (opts.rows.out_f32) null else r.pin);
    defer _ = mlx.mlx_array_free(y);
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, y, &[_]c_int{rows * geo.out}, 1, s));
    try splitShared(s, flat, rows, sh, outs);
    return true;
}

/// `linearSharedWith` whose first linear's output leaves as `mlx_fast_rms_norm(it, norm.w, eps)`: the same bytes, the
/// finish and the norm in one dispatch. False, with nothing made, when the launch is not one this serves.
pub fn linearSharedNormed(s: mlx.mlx_stream, x: mlx.mlx_array, sh: Shared, dec: exl3.Decode, outs: []mlx.mlx_array, opts: Opts, norm: project_rows.Norm) anyerror!bool {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearSharedNormed", .{s, x, sh, dec, outs, opts, norm});
    if (outs.len != sh.count) return error.BadExl3Shape;
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(sh.p.trellis);
    if (xs.len != 2 or ts.len != 4 or ts[0] != 1 or ts[1] * 16 != xs[1]) return error.BadExl3Shape;
    const rows = xs[0];
    const out = ts[2] * 16;
    if (force_arm != null or rows < 1 or rows > project_rows.rowsMax(opts.rows)) return false;
    var bounds: [3]c_int = @splat(sh.cols[sh.count]);
    for (1..sh.count) |i| bounds[i - 1] = sh.cols[i];
    if (rows > project_rows.ROWS_NAX_BF16_MAX) {
        if (sh.p.columns != null or sh.count < 1 or sh.count > SHARED_MAX or sh.cols[0] != 0 or sh.cols[sh.count] != out) return false;
        const dt = mlx.mlx_array_dtype(x);
        const out_dt: mlx.mlx_dtype = if (opts.rows.out_f32) .float32 else dt;
        const seg0_w = sh.cols[1];
        if (seg0_w <= 0 or norm.cols != seg0_w) return false;
        if (!project_rows.row32EpilogueFits(.q_norm, xs[1], seg0_w, rows, 1, ts[3], dt, opts.rows, dec, kernels.int8PrefillActive())) return false;
        if (mlx.mlx_array_dtype(norm.w) != out_dt or mlx.mlx_array_dtype(norm.eps) != .float32) return false;
        if (mlx.mlx_array_size(norm.w) != @as(usize, @intCast(norm.cols))) return false;
        if (!project_rows.projectRowsSegmentedI8ServesFor(x, sh.p.trellis, sh.p.suh, sh.p.svh, bounds, opts.rows, dec)) return false;
        try dec.requireTable();
        kernels.setDecodeParams(dec);
        try project_rows.projectRowsSegmentedI8Outs(s, x, sh.p.trellis, sh.p.suh, sh.p.svh, bounds, out_dt, norm, outs);
        return true;
    }
    const g = project_rows.rowsGeometry(xs[1], out, rows, 1, ts[3], opts.rows);
    if (rows > project_rows.geomRowsMax(g)) return false;
    const thru = opts.rows.thru_bf16;
    if (thru and dec.codebook == .pair1) return false;
    const l: project_rows.RowsLaunch = .{ .in_dim = xs[1], .out_dim = out, .rows = rows, .groups = 1, .n = (try kernels.packedRate(ts[3])).n, .out_dt = if (thru) .float32 else mlx.mlx_array_dtype(x), .thru = thru };
    if (!project_rows.normedFits(l, g, bounds, norm)) return false;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    const pin: ?project_rows.PinnedCfg = if (sh.geo) |geo| (if (!thru and l.out_dt == .bfloat16 and opts.rows.exact == geo.key.exact) (if (geo.row(rows)) |r| (if (std.meta.eql(r.g, g)) r.pin else null) else null) else null) else null;
    const eff = dec.effectiveForRate(.{ .n = l.n });
    const y = try project_rows.launchRowsNormed(s, x, sh.p.trellis, sh.p.suh, sh.p.svh, l, g, if (thru) try project_rows.rowsThruKernelFor(g, eff) else try project_rows.rowsKernelFor(g, eff), bounds, pin, norm);
    defer _ = mlx.mlx_array_free(y);
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, y, &[_]c_int{rows * out}, 1, s));
    try splitShared(s, flat, rows, sh, outs);
    return true;
}

const NormedRingPlan = struct {
    l: project_rows.RowsLaunch,
    g: project_rows.RowsGeom,
    bounds: [3]c_int,
    pin: ?project_rows.PinnedCfg,
};

fn prepareNormedRing(x: mlx.mlx_array, sh: Shared, dec: exl3.Decode, opts: Opts, norm: project_rows.Norm, kr: project_rows.KvRing) !?NormedRingPlan {
    if (sh.count != 2) return null;
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(sh.p.trellis);
    if (xs.len != 2 or ts.len != 4 or ts[0] != 1 or ts[1] * 16 != xs[1]) return error.BadExl3Shape;
    const rows = xs[0];
    const out = ts[2] * 16;
    if (force_arm != null or rows < 1 or rows > project_rows.rowsMax(opts.rows)) return null;
    const g = project_rows.rowsGeometry(xs[1], out, rows, 1, ts[3], opts.rows);
    if (rows > project_rows.geomRowsMax(g)) return null;
    var bounds: [3]c_int = @splat(sh.cols[sh.count]);
    for (1..sh.count) |i| bounds[i - 1] = sh.cols[i];
    const l: project_rows.RowsLaunch = .{ .in_dim = xs[1], .out_dim = out, .rows = rows, .groups = 1, .n = (try kernels.packedRate(ts[3])).n, .out_dt = mlx.mlx_array_dtype(x) };
    if (!project_rows.normedRingFits(l, g, bounds, norm, kr)) return null;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    const pin: ?project_rows.PinnedCfg = if (sh.geo) |geo| (if (l.out_dt == .bfloat16 and opts.rows.exact == geo.key.exact) (if (geo.row(rows)) |r| (if (std.meta.eql(r.g, g)) r.pin else null) else null) else null) else null;
    return .{ .l = l, .g = g, .bounds = bounds, .pin = pin };
}

/// `linearSharedNormed` for a 2-segment `[q_lora, kv_row]` attention input that writes normed `q_lora` `[rows, norm.cols]`
/// and the updated KV ring `[cap, kv_dim]` in one finish dispatch, eliminating `ropeKvRing`.
pub fn linearSharedNormedRing(s: mlx.mlx_stream, x: mlx.mlx_array, sh: Shared, dec: exl3.Decode, opts: Opts, norm: project_rows.Norm, kr: project_rows.KvRing) anyerror!?project_rows.NormedRingOut {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearSharedNormedRing", .{s, x, sh, dec, opts, norm, kr});
    const plan = try prepareNormedRing(x, sh, dec, opts, norm, kr) orelse return null;
    const eff = dec.effectiveForRate(.{ .n = plan.l.n });
    return try project_rows.launchRowsNormedRing(s, x, sh.p.trellis, sh.p.suh, sh.p.svh, plan.l, plan.g, try project_rows.rowsKernelFor(plan.g, eff), plan.bounds, plan.pin, norm, kr);
}

/// `linearWith` for a one-bank query projection whose `rp.hd`-channel heads leave tail-rotated by `rp.rd` in-register,
/// returning null when the launch does not serve it.
pub fn linearRope(s: mlx.mlx_stream, x: mlx.mlx_array, p: root.Proj, dec: exl3.Decode, opts: Opts, rp: project_rows.Rope) anyerror!?mlx.mlx_array {
    if (comptime exl3_call.remote) return exl3_call.call("linear_linearRope", .{s, x, p, dec, opts, rp});
    if (force_arm != null) return null;
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(p.trellis);
    if (xs.len != 2 or ts.len != 4 or ts[0] != 1 or ts[1] * 16 != xs[1]) return error.BadExl3Shape;
    const rows = xs[0];
    const out: c_int = if (p.columns) |tiles| blk: {
        if (!tiles.fits(ts[1], ts[2]) or tiles.it_lo != 0 or tiles.it != ts[1] or @rem(tiles.ot, 8) != 0 or
            mlx.mlx_array_dtype(p.trellis) != .uint16 or
            mlx.mlx_array_size(p.svh) != @as(usize, @intCast(tiles.ot)) * 16)
            return error.BadExl3Shape;
        break :blk tiles.ot * 16;
    } else ts[2] * 16;
    const dt = mlx.mlx_array_dtype(x);
    if (@rem(xs[1], 128) != 0 or @rem(out, 128) != 0) return null;
    if (rows < 1 or rows > project_rows.rowsMax(opts.rows)) return null;
    if (rows > project_rows.ROWS_NAX_BF16_MAX) {
        if (p.columns != null or mlx.mlx_array_dtype(p.trellis) != .uint16 or !project_rows.ropeDimsFit(out, rp)) return null;
        if (!project_rows.row32EpilogueFits(.rope, xs[1], out, rows, 1, ts[3], dt, opts.rows, dec, kernels.int8PrefillActive())) return null;
        if (mlx.mlx_array_dtype(p.suh) != .float16 or mlx.mlx_array_size(p.suh) != @as(usize, @intCast(xs[1]))) return null;
        if (mlx.mlx_array_dtype(p.svh) != .float16 or mlx.mlx_array_size(p.svh) != @as(usize, @intCast(out))) return null;
        const nsplit = project_rows.row32AutoNsplit(xs[1], out, 1);
        if (nsplit <= 1) return null;
        const out_dt: mlx.mlx_dtype = if (opts.rows.out_f32) .float32 else dt;
        const l: project_rows.RowsLaunch = .{ .in_dim = xs[1], .out_dim = out, .rows = rows, .groups = 1, .n = (try kernels.packedRate(ts[3])).n, .out_dt = out_dt };
        try dec.requireTable();
        kernels.setDecodeParams(dec);
        const part = try project_rows.launchRowsI8Parts(s, x, p.trellis, p.suh, p.svh, out_dt, nsplit, null);
        defer _ = mlx.mlx_array_free(part);
        return try project_rows.rowsFinishRope(s, part, p.svh, l, nsplit, rp);
    }
    const g = if (p.columns != null)
        project_rows.columnRowsGeometry(xs[1], out, rows, ts[3], opts.rows)
    else
        project_rows.rowsGeometry(xs[1], out, rows, 1, ts[3], opts.rows);
    if (rows > project_rows.geomRowsMax(g)) return null;
    const l: project_rows.RowsLaunch = .{
        .in_dim = xs[1],
        .out_dim = out,
        .rows = rows,
        .groups = 1,
        .n = (try kernels.packedRate(ts[3])).n,
        .out_dt = dt,
        .ot_stride = if (p.columns != null) ts[2] else 0,
        .ot_lo = if (p.columns) |tiles| tiles.ot_lo else 0,
    };
    if (!project_rows.ropeKernelFits(l, g, dec.codebook)) return null;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    if (!project_rows.ropeFits(l, g, rp)) return null;
    return try project_rows.launchRowsRope(s, x, p.trellis, p.suh, p.svh, l, g, rp);
}

fn splitShared(s: mlx.mlx_stream, flat: mlx.mlx_array, rows: c_int, sh: Shared, outs: []mlx.mlx_array) !void {
    var made: usize = 0;
    errdefer project_rows.freeZeroedArrays(outs[0..made]);
    for (outs, 0..) |*o, i| {
        const c0 = sh.cols[i];
        const c1 = sh.cols[i + 1];
        var part = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(part);
        try mlx.check(mlx.mlx_slice(&part, flat, &[_]c_int{c0 * rows}, 1, &[_]c_int{c1 * rows}, 1, &[_]c_int{1}, 1, s));
        o.* = mlx.mlx_array_new();
        made += 1;
        try mlx.check(mlx.mlx_reshape(o, part, &[_]c_int{ rows, c1 - c0 }, 2, s));
    }
}

pub var force_arm: ?Arm = null;
pub fn setForceArm(v: ?Arm) void {
    if (comptime exl3_call.remote) return exl3_call.call("linear_setForceArm", .{v});
    force_arm = v;
}
pub fn isForceArmSet() bool {
    if (comptime exl3_call.remote) return exl3_call.call("linear_isForceArmSet", .{});
    return force_arm != null;
}

pub const TrellisSliceBounds = struct {
    reshape_in: ?[4]c_int = null,
    start: [4]c_int,
    stop: [4]c_int,
    out_shape: [4]c_int,
};

pub fn trellisSliceBounds(ts: []const c_int, tiles: kernels.TileView, order: kernels.TileOrder) !TrellisSliceBounds {
    if (ts.len != 4 or !tiles.fits(ts[1], ts[2])) return error.BadExl3Shape;
    if (order == .tile_major) {
        if (@rem(ts[2], 2) != 0 or @rem(tiles.ot_lo, 2) != 0 or @rem(tiles.ot, 2) != 0) return error.BadExl3Shape;
        return .{
            .reshape_in = .{ ts[0], @divExact(ts[2], 2), ts[1], ts[3] * 2 },
            .start = .{ 0, @divExact(tiles.ot_lo, 2), tiles.it_lo, 0 },
            .stop = .{ ts[0], @divExact(tiles.ot_lo + tiles.ot, 2), tiles.it_lo + tiles.it, ts[3] * 2 },
            .out_shape = .{ ts[0], tiles.it, tiles.ot, ts[3] },
        };
    }
    return .{
        .start = .{ 0, tiles.it_lo, tiles.ot_lo, 0 },
        .stop = .{ ts[0], tiles.it_lo + tiles.it, tiles.ot_lo + tiles.ot, ts[3] },
        .out_shape = .{ ts[0], tiles.it, tiles.ot, ts[3] },
    };
}

/// Materializes a contiguous `[E, tiles.it, tiles.ot, packed]` view of `tiles` for non-NAX GEMMs.
pub fn sliceTrellisView(s: mlx.mlx_stream, trellis: mlx.mlx_array, tiles: kernels.TileView, order: kernels.TileOrder) !mlx.mlx_array {
    const b = try trellisSliceBounds(mlx.getShape(trellis), tiles, order);
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    if (b.reshape_in) |tm_shape| {
        var tm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tm);
        try mlx.check(mlx.mlx_reshape(&tm, trellis, &tm_shape, 4, s));
        try mlx.check(mlx.mlx_slice(&view, tm, &b.start, 4, &b.stop, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        var contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, view, false, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, contig, &b.out_shape, 4, s));
        return out;
    }
    try mlx.check(mlx.mlx_slice(&view, trellis, &b.start, 4, &b.stop, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, view, false, s));
    return out;
}

/// `x` [groups * rows, in], bank g's rows contiguous.
fn run(s: mlx.mlx_stream, x: mlx.mlx_array, p: root.Proj, dec: exl3.Decode, groups: usize, rows: usize, opts: Opts) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    try dec.requireTable();
    const tsh = mlx.getShape(p.trellis);
    if (tsh.len != 4 or tsh[0] != groups) return error.BadExl3Shape;
    kernels.setDecodeParams(dec);
    const use_rows = (force_arm orelse if (rows <= project_rows.rowsMax(opts.rows)) Arm.rows else Arm.gemm) == .rows;
    if (p.columns) |tiles| {
        if (groups != 1 or !tiles.fits(tsh[1], tsh[2]) or tiles.it != tsh[1] or tiles.it_lo != 0)
            return error.BadExl3Shape;
        if (use_rows)
            return project_rows.projectColumns(s, x, p.trellis, p.suh, p.svh, tiles, opts.rows);
    } else if (use_rows)
        return project_rows.projectRows(s, x, p.trellis, p.suh, p.svh, opts.rows);
    // Past the rows arm a launch through bf16 is the casts around the bf16 launch, which it stands for.
    if (opts.rows.thru_bf16) {
        var inner_opts = opts;
        inner_opts.rows.thru_bf16 = false;
        var xb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xb);
        try mlx.check(mlx.mlx_astype(&xb, x, .bfloat16, s));
        const y = try run(s, xb, p, dec, groups, rows, inner_opts);
        defer _ = mlx.mlx_array_free(y);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, y, .float32, s));
        return out;
    }
    const inputs = try gemmInputs(groups, rows, kernels.gemmWindowRows());
    const slots = inputs.slots;
    const in_dim: c_int = mlx.getShape(x)[1];
    const out_dim: c_int = (if (p.columns) |tiles| tiles.ot else tsh[2]) * 16;
    const rate = try kernels.packedRate(tsh[3]);
    const use_i8 = (force_arm orelse .gemm) == .gemm and @rem(in_dim, 128) == 0 and kernels.int8NaxServes(dec, rate, out_dim);
    const out_dt = if (opts.rows.out_f32) .float32 else mlx.mlx_array_dtype(x);
    if (use_i8 and denseI8FastServesOpts(s, rows, in_dim, out_dim, groups, opts)) {
        var prepared = try kernels.prepareIndexedI8(s, x, p.suh, slots);
        defer prepared.deinit();
        return kernels.denseNaxI8FastFused(s, prepared, p.trellis, p.svh, p.columns, out_dt, false);
    }
    var prepared_f16: ?mlx.mlx_array = null;
    defer if (prepared_f16) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const inner = if (use_i8) blk: {
        var prepared = try kernels.prepareIndexedI8(s, x, p.suh, slots);
        defer prepared.deinit();
        break :blk try kernels.innerDenseNaxI8OnTheFly(s, prepared, p.trellis, p.columns);
    } else blk: {
        const prepared = try kernels.prepareIndexed(s, x, p.suh, slots);
        prepared_f16 = prepared;
        if (p.columns) |tiles| {
            if (trunk_gemm.decodedServesWith(opts.decoded_billed, @intCast(rows), in_dim, out_dim, groups, opts.decoded_min_rows, opts.decoded_max_weights))
                break :blk try trunk_gemm.innerDenseColumns(s, prepared, p.trellis, tiles.ot_lo, tiles.ot);
            if (kernels.gemmNaxOn())
                break :blk try kernels.residentGemmSorted(s, prepared, null, p.trellis, slots, kernels.gemmWindowRows(), inputs.tab, .pack, tiles, null);
            const sub = try sliceTrellisView(s, p.trellis, tiles, .pack);
            defer _ = mlx.mlx_array_free(sub);
            break :blk try kernels.innerGemmSortedTable(s, prepared, sub, slots, kernels.gemmWindowRows(), true, inputs.tab);
        }
        if ((force_arm orelse .gemm) == .gemm) {
            if (trunk_gemm.decodedServesWith(opts.decoded_billed, @intCast(rows), in_dim, out_dim, groups, opts.decoded_min_rows, opts.decoded_max_weights)) {
                break :blk if (groups == 1)
                    try trunk_gemm.innerDense(s, prepared, p.trellis)
                else
                    try trunk_gemm.innerDenseGrouped(s, prepared, p.trellis, @intCast(groups));
            }
            break :blk try kernels.innerGemmSortedTable(s, prepared, p.trellis, slots, kernels.gemmWindowRows(), true, inputs.tab);
        }
        break :blk try kernels.indexedGemvCoopF16(s, prepared, p.trellis, slots);
    };
    defer _ = mlx.mlx_array_free(inner);
    return kernels.finishIndexedAs(s, inner, p.svh, slots, out_dt);
}

/// What a GEMM-arm call of `groups` banks of `rows` rows needs: each row's bank id, and the window table over them.
pub const GemmInputs = struct { slots: mlx.mlx_array, tab: kernels.WindowTable };

const GemmKey = struct { groups: usize, rows: usize, win: c_int };
const gemm_cache_len = 8;
const GemmRing = struct {
    entries: [gemm_cache_len]?struct { key: GemmKey, inputs: GemmInputs } = @splat(null),
    next: usize = 0,
};
/// One ring for each side of the host (`host_side.making`): an array belongs to the side that made it, which alone
/// uses it and frees it.
var gemm_cache: [2]GemmRing = .{ .{}, .{} };

/// Frees the inputs side `side` cached (`host_side.of`): a host whose engine no model holds any more gives them back.
pub fn dropGemmInputs(side: u1) void {
    if (comptime exl3_call.remote) return exl3_call.call("linear_dropGemmInputs", .{side});
    const ring = &gemm_cache[side];
    for (&ring.entries) |*e| {
        if (e.*) |old| for ([_]mlx.mlx_array{ old.inputs.slots, old.inputs.tab.starts, old.inputs.tab.nlives }) |a| {
            _ = mlx.mlx_array_free(a);
        };
        e.* = null;
    }
    ring.next = 0;
}

const GemmScopeList = std.ArrayList(struct { key: GemmKey, inputs: GemmInputs });

/// A wide forward's GEMM inputs (D97), from `GemmScope.begin` to its `end`: made by the forward and found by it alone,
/// so its dry probe records the builds its execution makes, and freed at its end, so no process-wide entry holds the
/// bytes of the region that made them. One scope at a time.
var gemm_scope: ?GemmScopeList = null;

pub const GemmScope = struct {
    pub const Saved = struct {
        gemm: ?GemmScopeList,
        row32: ?project_rows.Row32ScopeList,
    };

    pub fn begin() error{GemmScopeOpen}!GemmScope {
        if (comptime exl3_call.remote) return exl3_call.call("linear_GemmScope_begin", .{});
        if (gemm_scope != null) return error.GemmScopeOpen;
        gemm_scope = .empty;
        project_rows.beginRow32Scope();
        return .{};
    }

    pub fn end(self: GemmScope) void {
        if (comptime exl3_call.remote) return exl3_call.call("linear_GemmScope_end", .{self});
        project_rows.endRow32Scope();
        var list = gemm_scope.?;
        for (list.items) |e| for ([_]mlx.mlx_array{ e.inputs.slots, e.inputs.tab.starts, e.inputs.tab.nlives }) |a| {
            _ = mlx.mlx_array_free(a);
        };
        list.deinit(std.heap.page_allocator);
        gemm_scope = null;
    }

    /// Detaches any open scope while a forward is suspended so a hosted execution can open its own scope cleanly.
    pub fn suspendScope() Saved {
        if (comptime exl3_call.remote) return exl3_call.call("linear_GemmScope_suspendScope", .{});
        const saved = gemm_scope;
        gemm_scope = null;
        return .{ .gemm = saved, .row32 = project_rows.suspendRow32Scope() };
    }

    /// Restores the suspended forward's scope once the hosted execution has ended.
    pub fn resumeScope(saved: Saved) void {
        if (comptime exl3_call.remote) return exl3_call.call("linear_GemmScope_resumeScope", .{saved});
        std.debug.assert(gemm_scope == null);
        gemm_scope = saved.gemm;
        project_rows.resumeRow32Scope(saved.row32);
    }
};

/// The inputs depend on `(groups, rows, win)` alone, and a prefill chunk's trellis linears all share them, so they are
/// built and uploaded once. The handles are the cache's (or the open `GemmScope`'s): valid until a later call evicts them
/// or the scope ends, never freed by the caller.
pub fn gemmInputs(groups: usize, rows: usize, win: c_int) anyerror!GemmInputs {
    if (comptime exl3_call.remote) return exl3_call.call("linear_gemmInputs", .{groups, rows, win});
    const key = GemmKey{ .groups = groups, .rows = rows, .win = win };
    if (gemm_scope) |*list| {
        for (list.items) |e| if (std.meta.eql(e.key, key)) return e.inputs;
        const made = try buildGemmInputs(groups, rows, win);
        list.append(std.heap.page_allocator, .{ .key = key, .inputs = made }) catch {
            for ([_]mlx.mlx_array{ made.slots, made.tab.starts, made.tab.nlives }) |a| _ = mlx.mlx_array_free(a);
            return error.OutOfMemory;
        };
        return made;
    }
    const ring = &gemm_cache[host_side.making()];
    for (ring.entries) |e| if (e) |hit| if (std.meta.eql(hit.key, key)) return hit.inputs;
    if (host_side.dry() or host_side.arenaActive()) return error.CacheFillDry;
    const made = try buildGemmInputs(groups, rows, win);
    const at = ring.next;
    if (ring.entries[at]) |old| for ([_]mlx.mlx_array{ old.inputs.slots, old.inputs.tab.starts, old.inputs.tab.nlives }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    ring.entries[at] = .{ .key = key, .inputs = made };
    ring.next = (at + 1) % gemm_cache_len;
    return ring.entries[at].?.inputs;
}

fn buildGemmInputs(groups: usize, rows: usize, win: c_int) !GemmInputs {
    const alloc = std.heap.page_allocator;
    const ids = try alloc.alloc(u32, groups * rows);
    defer alloc.free(ids);
    for (ids, 0..) |*v, i| v.* = @intCast(i / rows);
    const slots = try host_side.made(mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(ids.len)}, 1, .uint32));
    errdefer _ = mlx.mlx_array_free(slots);
    return .{ .slots = slots, .tab = try windowTable(groups, rows, win) };
}

/// Windows of at most `win` rows that never straddle two banks.
pub fn windowTable(groups: usize, rows: usize, win: c_int) anyerror!kernels.WindowTable {
    if (comptime exl3_call.remote) return exl3_call.call("linear_windowTable", .{groups, rows, win});
    const w: usize = @intCast(win);
    const per = (rows + w - 1) / w;
    const alloc = std.heap.page_allocator;
    const starts = try alloc.alloc(u32, groups * per);
    defer alloc.free(starts);
    const lives = try alloc.alloc(u32, groups * per);
    defer alloc.free(lives);
    for (0..groups) |g| for (0..per) |i| {
        starts[g * per + i] = @intCast(g * rows + i * w);
        lives[g * per + i] = @intCast(@min(w, rows - i * w));
    };
    const n: c_int = @intCast(groups * per);
    const st = try host_side.made(mlx.mlx_array_new_data(starts.ptr, &[_]c_int{n}, 1, .uint32));
    errdefer _ = mlx.mlx_array_free(st);
    return .{ .starts = st, .nlives = try host_side.made(mlx.mlx_array_new_data(lives.ptr, &[_]c_int{n}, 1, .uint32)), .nwin = n };
}

/// One bank's weight as the kernels apply it, `W^T = diag(suh) H M H diag(svh)` in f32 `[in, out]` (M the decoded
/// trellis): the dense twin a test runs beside the kernels.
fn runStrip(words: []const u16, suh: []const u16, sv_f32: []const f32, out: usize, n: u32, dec: exl3.Decode, dst: []f32, b_start: usize, b_end: usize) void {
    var tile: [exl3.TILE_VALUES]u16 = undefined;
    var col: [exl3.HAD_DIM]f32 = undefined;
    var cols8: [exl3.HAD_DIM]exl3.HadVec8 = undefined;
    const ot = out / 16;
    const tk_end = b_end / 16;
    var tk = b_start / 16;
    while (tk < tk_end) : (tk += 1) {
        for (0..ot) |tn| {
            exl3.decodeTile(words[(tk * ot + tn) * n ..][0..n], .{ .n = n }, dec, &tile);
            for (0..16) |r| {
                exl3.f16BitsSliceToF32(tile[r * 16 ..][0..16], dst[(tk * 16 + r) * out + tn * 16 ..][0..16]);
            }
        }
    }
    var b: usize = b_start;
    while (b < b_end) : (b += exl3.HAD_DIM) {
        var j: usize = 0;
        while (j + exl3.had_lanes8 <= out) : (j += exl3.had_lanes8) {
            for (0..exl3.HAD_DIM) |r| cols8[r] = dst[(b + r) * out + j ..][0..exl3.had_lanes8].*;
            exl3.hadamard128Cols8(&cols8);
            for (0..exl3.HAD_DIM) |r| dst[(b + r) * out + j ..][0..exl3.had_lanes8].* = cols8[r];
        }
        while (j < out) : (j += 1) {
            for (&col, 0..) |*v2, i| v2.* = dst[(b + i) * out + j];
            exl3.hadamard128(col[0..exl3.HAD_DIM]);
            for (col, 0..) |v2, i| dst[(b + i) * out + j] = v2;
        }
    }
    for (b_start..b_end) |i| {
        const row = dst[i * out ..][0..out];
        var o: usize = 0;
        while (o < out) : (o += exl3.HAD_DIM) exl3.hadamard128(row[o..][0..exl3.HAD_DIM]);
        const su = exl3.f16BitsToF32(suh[i]);
        const suv: @Vector(8, f32) = @splat(su);
        var c: usize = 0;
        while (c + 8 <= out) : (c += 8) {
            const sv_v: @Vector(8, f32) = sv_f32[c..][0..8].*;
            row[c..][0..8].* = @as(@Vector(8, f32), row[c..][0..8].*) * (suv * sv_v);
        }
        while (c < out) : (c += 1) row[c] *= su * sv_f32[c];
    }
}

fn stripWorker(words: []const u16, suh: []const u16, sv_f32: []const f32, out: usize, n: u32, dec: exl3.Decode, dst: []f32, b_start: usize, b_end: usize) void {
    runStrip(words, suh, sv_f32, out, n, dec, dst, b_start, b_end);
}

pub fn decodeDense(alloc: std.mem.Allocator, words: []const u16, suh: []const u16, svh: []const u16, in: usize, out: usize, n: u32, dec: exl3.Decode, dst: []f32) anyerror!void {
    if (comptime exl3_call.remote) return exl3_call.call("linear_decodeDense", .{alloc, words, suh, svh, in, out, n, dec, dst});
    if (dst.len != in * out or words.len != (in / 16) * (out / 16) * n) return error.BadExl3Shape;
    const sv_f32 = try alloc.alloc(f32, out);
    defer alloc.free(sv_f32);
    exl3.f16BitsSliceToF32(svh, sv_f32);
    if (in >= exl3.HAD_DIM and in % exl3.HAD_DIM == 0 and in * out >= 262_144) {
        const n_blocks = in / exl3.HAD_DIM;
        const n_threads = @min(@as(usize, 8), n_blocks);
        const per = (n_blocks + n_threads - 1) / n_threads;
        var threads: [8]std.Thread = undefined;
        var spawned: usize = 0;
        var t: usize = 0;
        while (t < n_threads) : (t += 1) {
            const blk_start = t * per;
            if (blk_start >= n_blocks) break;
            const blk_end = @min(blk_start + per, n_blocks);
            const b_start = blk_start * exl3.HAD_DIM;
            const b_end = blk_end * exl3.HAD_DIM;
            if (t == n_threads - 1 or blk_end == n_blocks) {
                runStrip(words, suh, sv_f32, out, n, dec, dst, b_start, b_end);
            } else {
                threads[spawned] = std.Thread.spawn(.{}, stripWorker, .{ words, suh, sv_f32, out, n, dec, dst, b_start, b_end }) catch {
                    runStrip(words, suh, sv_f32, out, n, dec, dst, b_start, b_end);
                    continue;
                };
                spawned += 1;
            }
        }
        for (threads[0..spawned]) |h| h.join();
        return;
    }
    runStrip(words, suh, sv_f32, out, n, dec, dst, 0, in);
}

// ---- Tests ----

const Host = struct {
    words: []u16,
    suh: []u16,
    svh: []u16,
    p: root.Proj,

    fn init(alloc: std.mem.Allocator, rnd: std.Random, groups: usize, in: usize, out: usize, n: u32) !Host {
        const words = try alloc.alloc(u16, groups * (in / 16) * (out / 16) * n);
        rnd.bytes(std.mem.sliceAsBytes(words));
        const suh = try alloc.alloc(u16, groups * in);
        for (suh) |*v| v.* = exl3.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.002 + rnd.float(f32) * 0.02));
        const svh = try alloc.alloc(u16, groups * out);
        for (svh) |*v| v.* = exl3.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.5 + rnd.float(f32)));
        const g: c_int = @intCast(groups);
        return .{ .words = words, .suh = suh, .svh = svh, .p = .{
            .trellis = try host_side.made(mlx.mlx_array_new_data(words.ptr, &[_]c_int{ g, @intCast(in / 16), @intCast(out / 16), @intCast(n) }, 4, .uint16)),
            .suh = try host_side.made(mlx.mlx_array_new_data(suh.ptr, &[_]c_int{ g, @intCast(in) }, 2, .float16)),
            .svh = try host_side.made(mlx.mlx_array_new_data(svh.ptr, &[_]c_int{ g, @intCast(out) }, 2, .float16)),
        } };
    }

    fn deinit(self: *Host) void {
        for ([_]mlx.mlx_array{ self.p.trellis, self.p.suh, self.p.svh }) |a| _ = mlx.mlx_array_free(a);
    }

    /// Bank g's dense twin (`decodeDense`): `x` times it is `project`'s answer, with the tiles decoded once.
    fn decodeGroup(self: *const Host, alloc: std.mem.Allocator, g: usize, in: usize, out: usize, n: u32, dec: exl3.Decode, dst: []f32) !void {
        const per = (in / 16) * (out / 16) * n;
        try decodeDense(alloc, self.words[g * per ..][0..per], self.suh[g * in ..][0..in], self.svh[g * out ..][0..out], in, out, n, dec, dst);
    }

    /// Bank g's projection of `x` in f32 from the host tile decode.
    fn project(self: *const Host, alloc: std.mem.Allocator, g: usize, x: []const f32, in: usize, out: usize, n: u32, dec: exl3.Decode, dst: []f32) !void {
        const sc = try alloc.alloc(f32, in);
        defer alloc.free(sc);
        for (x, self.suh[g * in ..][0..in], sc) |v, sb, *o| o.* = v * exl3.f16BitsToF32(sb);
        var b: usize = 0;
        while (b < in) : (b += exl3.HAD_DIM) exl3.hadamard128(sc[b..][0..exl3.HAD_DIM]);
        @memset(dst, 0);
        const ot = out / 16;
        const tr = self.words[g * (in / 16) * ot * n ..];
        const Ctx = struct {
            tr: []const u16,
            sc: []const f32,
            dst: []f32,
            n: u32,
            dec: exl3.Decode,
            ot: usize,
            tk_lo: usize,
            tk_hi: usize,
            tn_lo: usize,
            tn_hi: usize,

            fn run(ctx: *const @This()) void {
                var tile: [exl3.TILE_VALUES]u16 = undefined;
                for (ctx.tk_lo..ctx.tk_hi) |tk| for (ctx.tn_lo..ctx.tn_hi) |tn| {
                    exl3.decodeTile(ctx.tr[(tk * ctx.ot + tn) * ctx.n ..][0..ctx.n], .{ .n = ctx.n }, ctx.dec, &tile);
                    for (0..16) |r| {
                        const s = @as(@Vector(8, f32), @splat(ctx.sc[tk * 16 + r]));
                        const lo: @Vector(8, f32) = .{
                            exl3.f16BitsToF32(tile[r * 16 + 0]), exl3.f16BitsToF32(tile[r * 16 + 1]),
                            exl3.f16BitsToF32(tile[r * 16 + 2]), exl3.f16BitsToF32(tile[r * 16 + 3]),
                            exl3.f16BitsToF32(tile[r * 16 + 4]), exl3.f16BitsToF32(tile[r * 16 + 5]),
                            exl3.f16BitsToF32(tile[r * 16 + 6]), exl3.f16BitsToF32(tile[r * 16 + 7]),
                        };
                        const hi: @Vector(8, f32) = .{
                            exl3.f16BitsToF32(tile[r * 16 + 8]),  exl3.f16BitsToF32(tile[r * 16 + 9]),
                            exl3.f16BitsToF32(tile[r * 16 + 10]), exl3.f16BitsToF32(tile[r * 16 + 11]),
                            exl3.f16BitsToF32(tile[r * 16 + 12]), exl3.f16BitsToF32(tile[r * 16 + 13]),
                            exl3.f16BitsToF32(tile[r * 16 + 14]), exl3.f16BitsToF32(tile[r * 16 + 15]),
                        };
                        const dl: @Vector(8, f32) = ctx.dst[tn * 16 ..][0..8].*;
                        const dh: @Vector(8, f32) = ctx.dst[tn * 16 + 8 ..][0..8].*;
                        ctx.dst[tn * 16 ..][0..8].* = dl + s * lo;
                        ctx.dst[tn * 16 + 8 ..][0..8].* = dh + s * hi;
                    }
                };
            }
        };
        const tk_total = in / 16;
        const n_active: usize = if (ot >= 4 and tk_total * ot >= 256) @min(ot, 8) else 1;
        var ctxs: [8]Ctx = undefined;
        var threads: [8]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..n_active) |i| {
            ctxs[i] = .{
                .tr = tr,
                .sc = sc,
                .dst = dst,
                .n = n,
                .dec = dec,
                .ot = ot,
                .tk_lo = 0,
                .tk_hi = tk_total,
                .tn_lo = (ot * i) / n_active,
                .tn_hi = (ot * (i + 1)) / n_active,
            };
        }
        for (0..n_active - 1) |i| {
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
                Ctx.run(&ctxs[i]);
                continue;
            };
            spawned += 1;
        }
        Ctx.run(&ctxs[n_active - 1]);
        for (threads[0..spawned]) |th| th.join();
        var o: usize = 0;
        while (o < out) : (o += exl3.HAD_DIM) exl3.hadamard128(dst[o..][0..exl3.HAD_DIM]);
        for (dst, self.svh[g * out ..][0..out]) |*v, sb| v.* *= exl3.f16BitsToF32(sb);
    }
};

test "exl3 linear: the dense twin of a bank multiplies as the host projection does" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7a1);
    const rnd = prng.random();
    const in: usize = 256;
    const out: usize = 384;
    const dec = exl3.Decode.tabled(.spec1, .w15);
    var h = try Host.init(alloc, rnd, 1, in, out, 48);
    defer h.deinit();
    const w = try alloc.alloc(f32, in * out);
    try decodeDense(alloc, h.words, h.suh, h.svh, in, out, 48, dec, w);
    const x = try alloc.alloc(f32, in);
    for (x) |*v| v.* = rnd.float(f32) * 2 - 1;
    const want = try alloc.alloc(f32, out);
    try h.project(alloc, 0, x, in, out, 48, dec, want);
    const got = try alloc.alloc(f32, out);
    @memset(got, 0);
    for (0..in) |i| for (0..out) |j| {
        got[j] += x[i] * w[i * out + j];
    };
    try t.expect(relRms(got, want) < 1e-5);
}

fn relRms(got: []const f32, want: []const f32) f64 {
    var ss: f64 = 0;
    var ref: f64 = 0;
    for (got, want) |a, b| {
        ss += (@as(f64, a) - b) * (@as(f64, a) - b);
        ref += @as(f64, b) * b;
    }
    return @sqrt(ss / @max(ref, 1e-30));
}

fn hostF32(s: mlx.mlx_stream, a: mlx.mlx_array, out: *mlx.mlx_array) ![]const f32 {
    try mlx.check(mlx.mlx_astype(out, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(out.*));
    return (mlx.mlx_array_data_float32(out.*) orelse return error.Unreadable)[0..mlx.mlx_array_size(out.*)];
}

fn hostF32Pair(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array, ca: *mlx.mlx_array, cb: *mlx.mlx_array) ![2][]const f32 {
    try mlx.check(mlx.mlx_astype(ca, a, .float32, s));
    try mlx.check(mlx.mlx_astype(cb, b, .float32, s));
    const ev = mlx.mlx_vector_array_new_data(&.{ ca.*, cb.* }, 2);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    return .{
        (mlx.mlx_array_data_float32(ca.*) orelse return error.Unreadable)[0..mlx.mlx_array_size(ca.*)],
        (mlx.mlx_array_data_float32(cb.*) orelse return error.Unreadable)[0..mlx.mlx_array_size(cb.*)],
    };
}

fn denseMatmulF32(x: []const f32, w: []const f32, dst: []f32, rows: usize, in_dim: usize, out_dim: usize) void {
    @memset(dst, 0);
    const V8 = @Vector(8, f32);
    for (0..rows) |r| {
        const xrow = x[r * in_dim ..][0..in_dim];
        const drow = dst[r * out_dim ..][0..out_dim];
        for (xrow, 0..) |xv, i| {
            const xvec: V8 = @splat(xv);
            const wrow = w[i * out_dim ..][0..out_dim];
            var col: usize = 0;
            while (col + 8 <= out_dim) : (col += 8) {
                drow[col..][0..8].* = @as(V8, drow[col..][0..8].*) + xvec * @as(V8, wrow[col..][0..8].*);
            }
            while (col < out_dim) : (col += 1) drow[col] += xv * wrow[col];
        }
    }
}

/// `v` rounded to bf16 (nearest even), as an activation of the served dtype carries it.
fn bf16Bits(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Worst measured over the cases below is 4.1e-4 (f16 stores on the prepared input and the output, f32 sums), past the
/// output dtype's own rounding.
const LINEAR_BAR: f64 = 1.5e-3;
const LINEAR_I8_BAR: f64 = 1.5e-2;

fn roundTo(dt: mlx.mlx_dtype, v: f32) f32 {
    return switch (dt) {
        .float16 => exl3.f16BitsToF32(exl3.f32ToF16Bits(v)),
        .bfloat16 => bf16ToF32(bf16Bits(v)),
        else => v,
    };
}

test "exl3 linear: one-bank and grouped trellis linears hold the f32-truth bar on their served arm, every STQ codebook and activation dtype" {
    const t = std.testing;
    const ms = mlx.gpuStream();
    if (!mlx.streamIsGpu(ms)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x11ea);
    const rnd = prng.random();
    const cases = [_]struct { dec: exl3.Decode, n: u32 }{
        .{ .dec = exl3.Decode.tabled(.spec1, .w15), .n = 64 },
        .{ .dec = .{ .codebook = .pair1, .window = .w16 }, .n = 32 },
        .{ .dec = .{ .codebook = .mcg, .window = .w16 }, .n = 48 },
    };
    const dts = [_]mlx.mlx_dtype{ .float16, .bfloat16, .float32 };
    const row_list = [_]usize{ 1, 3, 70 };
    const in: usize = 384;
    const out: usize = 256;
    var failed: usize = 0;
    // Full 18-case (codebook x groups x rows x dtype) matrix on Cooler (sushi.metallib) batched per (case, groups),
    // plus orthogonal MLX JIT cross-checks covering all 3 codebooks, both group counts, all 3 arms, and all 3 dtypes.
    for (cases, 0..) |cs, ci| for ([_]usize{ 1, 2 }) |groups| {
        const dense = try alloc.alloc(f32, groups * in * out);
        var host_words: []u16 = &.{};
        var host_suh: []u16 = &.{};
        var host_svh: []u16 = &.{};
        const RowData = struct { xs: []f32, xb: []u16, want: []f32, floor: f64, dt: mlx.mlx_dtype };
        var rdata: [row_list.len]RowData = undefined;
        {
            mlx.engine.enabled = true;
            const s = mlx.engine.stream();
            const scope = mlx.engine.enter(s);
            defer scope.end();
            defer @import("side_cache.zig").dropAll(1);

            var h = try Host.init(alloc, rnd, groups, in, out, cs.n);
            defer h.deinit();
            host_words = h.words;
            host_suh = h.suh;
            host_svh = h.svh;
            for (0..groups) |g| try h.decodeGroup(alloc, g, in, out, cs.n, cs.dec, dense[g * in * out ..][0 .. in * out]);

            var cys: [row_list.len]mlx.mlx_array = @splat(.{});
            var ran_cooler: [row_list.len]bool = @splat(false);
            defer for (cys) |cy| {
                if (cy.ctx != null) _ = mlx.mlx_array_free(cy);
            };
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            for (row_list, 0..) |rows, ri| {
                const dt = dts[(ci + groups + ri) % dts.len];
                const xs = try alloc.alloc(f32, groups * rows * in);
                for (xs) |*v| v.* = (rnd.float(f32) * 2 - 1) * 30;
                const xb = try alloc.alloc(u16, xs.len);
                if (dt != .float32) for (xb, xs) |*b, *v| {
                    b.* = if (dt == .float16) exl3.f32ToF16Bits(v.*) else bf16Bits(v.*);
                    v.* = if (dt == .float16) exl3.f16BitsToF32(b.*) else bf16ToF32(b.*);
                };
                const want = try alloc.alloc(f32, groups * rows * out);
                for (0..groups) |g| denseMatmulF32(xs[g * rows * in ..][0 .. rows * in], dense[g * in * out ..][0 .. in * out], want[g * rows * out ..][0 .. rows * out], rows, in, out);
                const stored = try alloc.alloc(f32, want.len);
                for (stored, want) |*o, v| o.* = roundTo(dt, v);
                rdata[ri] = .{ .xs = xs, .xb = xb, .want = want, .floor = relRms(stored, want), .dt = dt };

                // `sushi_exl3_rows_pair1` precompiles bf16/f16 outputs only; pair1 + f32 runs on the MLX JIT path below.
                if (cs.dec.codebook == .pair1 and dt == .float32 and rows <= kernels.DECODE_ROWS_MAX) continue;
                const x = if (groups == 1)
                    try host_side.made(mlx.mlx_array_new_data(if (dt == .float32) @ptrCast(xs.ptr) else @ptrCast(xb.ptr), &[_]c_int{ @intCast(rows), @intCast(in) }, 2, dt))
                else
                    try host_side.made(mlx.mlx_array_new_data(if (dt == .float32) @ptrCast(xs.ptr) else @ptrCast(xb.ptr), &[_]c_int{ @intCast(groups), @intCast(rows), @intCast(in) }, 3, dt));
                defer _ = mlx.mlx_array_free(x);
                const y = if (groups == 1) try linear(s, x, h.p, cs.dec) else try linearGrouped(s, x, h.p, cs.dec);
                defer _ = mlx.mlx_array_free(y);
                try t.expectEqual(groups * rows * out, mlx.mlx_array_size(y));
                cys[ri] = mlx.mlx_array_new();
                ran_cooler[ri] = true;
                try mlx.check(mlx.mlx_astype(&cys[ri], y, .float32, s));
                try mlx.check(mlx.mlx_vector_array_append_value(ev, cys[ri]));
            }
            try mlx.check(mlx.mlx_eval(ev));
            for (row_list, 0..) |rows, ri| {
                if (!ran_cooler[ri]) continue;
                const got = (mlx.mlx_array_data_float32(cys[ri]) orelse return error.Unreadable)[0..mlx.mlx_array_size(cys[ri])];
                for (got) |v| try t.expect(std.math.isFinite(v));
                const err = relRms(got, rdata[ri].want);
                const bar = if (rows > kernels.DECODE_ROWS_MAX and kernels.int8NaxServes(cs.dec, .{ .n = cs.n }, @intCast(out))) LINEAR_I8_BAR else LINEAR_BAR;
                if (err >= @sqrt(bar * bar + rdata[ri].floor * rdata[ri].floor)) {
                    std.debug.print("linear {s} n{d} groups {d} rows {d} {s}: relRms {d}\n", .{ @tagName(cs.dec.codebook), cs.n, groups, rows, @tagName(rdata[ri].dt), err });
                    failed += 1;
                }
            }
        }
        // MLX JIT covers any pair1+f32 rows case plus orthogonal cross-checks across all 3 codebooks, groups, arms, and dtypes.
        const mlx_ri: ?usize = if (ci == 0 and groups == 1) 0 else if (ci == 1 and groups == 2) 1 else if (ci == 2 and groups == 1) 2 else null;
        for (row_list, 0..) |rows, ri| {
            const need_mlx = (mlx_ri != null and mlx_ri.? == ri) or (cs.dec.codebook == .pair1 and rdata[ri].dt == .float32 and rows <= kernels.DECODE_ROWS_MAX);
            if (!need_mlx) continue;
            mlx.engine.enabled = false;
            const g_i: c_int = @intCast(groups);
            const p: root.Proj = .{
                .trellis = mlx.mlx_array_new_data(host_words.ptr, &[_]c_int{ g_i, @intCast(in / 16), @intCast(out / 16), @intCast(cs.n) }, 4, .uint16),
                .suh = mlx.mlx_array_new_data(host_suh.ptr, &[_]c_int{ g_i, @intCast(in) }, 2, .float16),
                .svh = mlx.mlx_array_new_data(host_svh.ptr, &[_]c_int{ g_i, @intCast(out) }, 2, .float16),
            };
            defer for ([_]mlx.mlx_array{ p.trellis, p.suh, p.svh }) |a| {
                _ = mlx.mlx_array_free(a);
            };
            const rd = rdata[ri];
            const x = if (groups == 1)
                mlx.mlx_array_new_data(if (rd.dt == .float32) @ptrCast(rd.xs.ptr) else @ptrCast(rd.xb.ptr), &[_]c_int{ @intCast(rows), @intCast(in) }, 2, rd.dt)
            else
                mlx.mlx_array_new_data(if (rd.dt == .float32) @ptrCast(rd.xs.ptr) else @ptrCast(rd.xb.ptr), &[_]c_int{ g_i, @intCast(rows), @intCast(in) }, 3, rd.dt);
            defer _ = mlx.mlx_array_free(x);
            const y = if (groups == 1) try linear(ms, x, p, cs.dec) else try linearGrouped(ms, x, p, cs.dec);
            defer _ = mlx.mlx_array_free(y);
            try t.expectEqual(groups * rows * out, mlx.mlx_array_size(y));
            var cy = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cy);
            const got = try hostF32(ms, y, &cy);
            for (got) |v| try t.expect(std.math.isFinite(v));
            const err = relRms(got, rd.want);
            const bar = if (rows > kernels.DECODE_ROWS_MAX and kernels.int8NaxServes(cs.dec, .{ .n = cs.n }, @intCast(out))) LINEAR_I8_BAR else LINEAR_BAR;
            if (err >= @sqrt(bar * bar + rd.floor * rd.floor)) failed += 1;
        }
    };
    try t.expectEqual(@as(usize, 0), failed);
}

test "exl3 linear: bf16 or f32 rows past the f16 range stay finite and hold the bar on the multi-row kernel, folded or split" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer @import("side_cache.zig").dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x0f16);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    // 512 -> 256 splits k and finishes in a second dispatch; 256 -> 40960 folds the finish into the launch on NAX.
    for ([_][2]usize{ .{ 512, 256 }, .{ 256, 40960 } }) |shape| {
        const in = shape[0];
        const out = shape[1];
        var h = try Host.init(alloc, rnd, 1, in, out, 64);
        defer h.deinit();
        // The 256x40960 bank's tiles are decoded once, not once per row.
        const dense = try alloc.alloc(f32, in * out);
        try h.decodeGroup(alloc, 0, in, out, 64, dec, dense);
        const Sub = struct { dt: mlx.mlx_dtype, rows: usize };
        const subs = [_]Sub{
            .{ .dt = .bfloat16, .rows = 1 },
            .{ .dt = .bfloat16, .rows = 5 },
            .{ .dt = .float32, .rows = 1 },
            .{ .dt = .float32, .rows = 5 },
        };
        var cys: [subs.len]mlx.mlx_array = @splat(.{});
        defer for (cys) |cy| {
            if (cy.ctx != null) _ = mlx.mlx_array_free(cy);
        };
        var wants: [subs.len][]f32 = undefined;
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        for (subs, 0..) |sub, si| {
            const dt = sub.dt;
            const rows = sub.rows;
            // Inputs near 3e5 against suh near 0.01 put outputs past 65504, the f16 ceiling, and keep the prepared
            // input (f16 in threadgroup memory) inside it.
            const xs = try alloc.alloc(f32, rows * in);
            for (xs) |*v| v.* = (rnd.float(f32) * 2 - 1) * 3e5;
            const xb = try alloc.alloc(u16, xs.len);
            if (dt == .bfloat16) for (xb, xs) |*b, *v| {
                b.* = bf16Bits(v.*);
                v.* = bf16ToF32(b.*);
            };
            const x = try host_side.made(mlx.mlx_array_new_data(if (dt == .float32) @ptrCast(xs.ptr) else @ptrCast(xb.ptr), &[_]c_int{ @intCast(rows), @intCast(in) }, 2, dt));
            defer _ = mlx.mlx_array_free(x);
            const y = try linear(s, x, h.p, dec);
            defer _ = mlx.mlx_array_free(y);
            try t.expectEqual(dt, mlx.mlx_array_dtype(y));
            cys[si] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&cys[si], y, .float32, s));
            try mlx.check(mlx.mlx_vector_array_append_value(ev, cys[si]));
            wants[si] = try alloc.alloc(f32, rows * out);
            denseMatmulF32(xs, dense, wants[si], rows, in, out);
        }
        try mlx.check(mlx.mlx_eval(ev));
        for (subs, 0..) |sub, si| {
            const got = (mlx.mlx_array_data_float32(cys[si]) orelse return error.Unreadable)[0..mlx.mlx_array_size(cys[si])];
            const want = wants[si];
            var peak: f32 = 0;
            for (want) |v| peak = @max(peak, @abs(v));
            try t.expect(peak > 65504);
            for (got) |v| try t.expect(std.math.isFinite(v));
            const stored = try alloc.alloc(f32, want.len);
            for (stored, want) |*o, v| o.* = roundTo(sub.dt, v);
            try t.expect(relRms(got, want) < @sqrt(LINEAR_BAR * LINEAR_BAR + relRms(stored, want) * relRms(stored, want)));
        }
    }
}

test "exl3 linear: linears sharing their input in one launch each hold the f32-truth bar of their own projection" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer @import("side_cache.zig").dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x5ea1);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    const in: usize = 512;
    // wq_a | wkv | the compressor's wkv at DeepSeek's proportions, and two equal linears (wkv | wgate).
    for ([_][]const usize{ &.{ 640, 256, 256 }, &.{ 384, 128, 256, 128 } }) |widths| {
        var hosts: [SHARED_MAX]Host = undefined;
        var denses: [SHARED_MAX][]f32 = undefined;
        var cols: [SHARED_MAX + 1]c_int = @splat(0);
        for (widths, 0..) |w, i| {
            hosts[i] = try Host.init(alloc, rnd, 1, in, w, 64);
            cols[i + 1] = cols[i] + @as(c_int, @intCast(w));
            denses[i] = try alloc.alloc(f32, in * w);
            try hosts[i].decodeGroup(alloc, 0, in, w, 64, dec, denses[i]);
        }
        defer for (hosts[0..widths.len]) |*h| h.deinit();
        var tr: [SHARED_MAX]mlx.mlx_array = undefined;
        var su: [SHARED_MAX]mlx.mlx_array = undefined;
        var sv: [SHARED_MAX]mlx.mlx_array = undefined;
        for (hosts[0..widths.len], 0..) |h, i| {
            tr[i] = h.p.trellis;
            su[i] = h.p.suh;
            sv[i] = h.p.svh;
        }
        var cat: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
        defer for (cat) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for ([_][]mlx.mlx_array{ tr[0..widths.len], su[0..widths.len], sv[0..widths.len] }, [_]c_int{ 2, 0, 1 }, 0..) |parts, axis, k| {
            const v = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
            defer _ = mlx.mlx_vector_array_free(v);
            try mlx.check(mlx.mlx_concatenate_axis(&cat[k], v, axis, s));
        }
        const sh: Shared = .{ .p = .{ .trellis = cat[0], .suh = cat[1], .svh = cat[2] }, .cols = cols, .count = widths.len };
        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 5 }) |rows| {
            const xs = try alloc.alloc(f32, rows * in);
            for (xs) |*v| v.* = (rnd.float(f32) * 2 - 1) * 30;
            const xb = try alloc.alloc(u16, xs.len);
            if (dt == .bfloat16) for (xb, xs) |*b, *v| {
                b.* = bf16Bits(v.*);
                v.* = bf16ToF32(b.*);
            };
            const x = try host_side.made(mlx.mlx_array_new_data(if (dt == .float32) @ptrCast(xs.ptr) else @ptrCast(xb.ptr), &[_]c_int{ @intCast(rows), @intCast(in) }, 2, dt));
            defer _ = mlx.mlx_array_free(x);
            var outs: [SHARED_MAX]mlx.mlx_array = undefined;
            try linearShared(s, x, sh, dec, outs[0..widths.len]);
            defer for (outs[0..widths.len]) |o| {
                _ = mlx.mlx_array_free(o);
            };
            var cys: [SHARED_MAX]mlx.mlx_array = @splat(.{});
            defer for (cys[0..widths.len]) |cy| {
                if (cy.ctx != null) _ = mlx.mlx_array_free(cy);
            };
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            for (widths, 0..) |w, i| {
                try t.expectEqual(dt, mlx.mlx_array_dtype(outs[i]));
                try t.expectEqualSlices(c_int, &.{ @intCast(rows), @intCast(w) }, mlx.getShape(outs[i]));
                cys[i] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&cys[i], outs[i], .float32, s));
                try mlx.check(mlx.mlx_vector_array_append_value(ev, cys[i]));
            }
            try mlx.check(mlx.mlx_eval(ev));
            for (widths, 0..) |w, i| {
                const got = (mlx.mlx_array_data_float32(cys[i]) orelse return error.Unreadable)[0..mlx.mlx_array_size(cys[i])];
                const want = try alloc.alloc(f32, got.len);
                denseMatmulF32(xs, denses[i], want, rows, in, w);
                for (got) |v| try t.expect(std.math.isFinite(v));
                const stored = try alloc.alloc(f32, want.len);
                for (stored, want) |*o, v| o.* = roundTo(dt, v);
                const floor = relRms(stored, want);
                try t.expect(relRms(got, want) < @sqrt(LINEAR_BAR * LINEAR_BAR + floor * floor));
            }
        };
    }
}

const exact: Opts = .{ .rows = .{ .exact = true } };

test "exl3 linear: with exact rows a row has the same bytes at widths 1 to 8 at Flash-Next's trunk shapes, stacked, on the machine's own arm and on SIMD" {
    try mlx.requireGpu();
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    // The arm follows the hardware, never the row count.
    for (1..9) |rows| try std.testing.expectEqual(kernels.gemmNaxOn(), project_rows.rowsGeometry(2560, 12288, @intCast(rows), 1, 64, exact.rows).nax);
    {
        mlx.engine.enabled = true;
        const es = mlx.engine.stream();
        const scope = mlx.engine.enter(es);
        defer scope.end();
        defer @import("side_cache.zig").dropAll(1);
        try exactRowsCase(es, true);
    }
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    for (1..9) |rows| try std.testing.expect(!project_rows.rowsGeometry(2560, 12288, @intCast(rows), 1, 64, exact.rows).nax);
    mlx.engine.enabled = false;
    try exactRowsCase(mlx.gpuStream(), false);
}

/// Rows 1 to 8 of an exact call equal the same row alone, on one bank, and on three linears stacked into one launch.
fn exactRowsCase(s: mlx.mlx_stream, full: bool) !void {
    const t = std.testing;
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xe4ac7);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    // A k-split launch with a finish, and an lm_head-wide one that folds it: the chunk is the same at every width of both.
    const all_shapes = [_][3]usize{ .{ 2560, 12288, 48 }, .{ 256, 131072, 32 } };
    const shapes = if (full) all_shapes[0..] else all_shapes[0..1];
    const widths: []const usize = if (full) &.{ 2, 8 } else &.{ 2, 5 };
    const solo_n: usize = widths[widths.len - 1];
    for (shapes) |sh| {
        var h = try Host.init(alloc, rnd, 1, sh[0], sh[1], @intCast(sh[2]));
        defer h.deinit();
        const xb = try alloc.alloc(u16, solo_n * sh[0]);
        for (xb) |*b| b.* = bf16Bits((rnd.float(f32) * 2 - 1) * 4);
        var solo_arrays: [8]mlx.mlx_array = @splat(.{});
        var wide_arrays: [2]mlx.mlx_array = @splat(.{});
        defer for (solo_arrays[0..solo_n]) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        defer for (wide_arrays[0..widths.len]) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        for (0..solo_n) |r| {
            const row = try host_side.made(mlx.mlx_array_new_data(xb[r * sh[0] ..].ptr, &[_]c_int{ 1, @intCast(sh[0]) }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(row);
            const y = try linearWith(s, row, h.p, dec, exact);
            defer _ = mlx.mlx_array_free(y);
            solo_arrays[r] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&solo_arrays[r], y, .float32, s));
            try mlx.check(mlx.mlx_vector_array_append_value(ev, solo_arrays[r]));
        }
        for (widths, 0..) |width, wi| {
            const part = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &[_]c_int{ @intCast(width), @intCast(sh[0]) }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(part);
            const y = try linearWith(s, part, h.p, dec, exact);
            defer _ = mlx.mlx_array_free(y);
            wide_arrays[wi] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&wide_arrays[wi], y, .float32, s));
            try mlx.check(mlx.mlx_vector_array_append_value(ev, wide_arrays[wi]));
        }
        try mlx.check(mlx.mlx_eval(ev));
        var solo: [8][]const f32 = undefined;
        for (0..solo_n) |r| solo[r] = (mlx.mlx_array_data_float32(solo_arrays[r]) orelse return error.Unreadable)[0..sh[1]];
        for (widths, 0..) |width, wi| {
            const got = (mlx.mlx_array_data_float32(wide_arrays[wi]) orelse return error.Unreadable)[0 .. width * sh[1]];
            for (0..width) |r| try t.expectEqualSlices(u8, std.mem.sliceAsBytes(solo[r]), std.mem.sliceAsBytes(got[r * sh[1] ..][0..sh[1]]));
        }
    }

    // Stacked: three linears that share an input, each row of the one launch the row alone in the same launch.
    const in: usize = 2560;
    const stacked_widths = [3]usize{ 1280, 512, 512 };
    var h = try Host.init(alloc, rnd, 1, in, stacked_widths[0] + stacked_widths[1] + stacked_widths[2], 48);
    defer h.deinit();
    const suh_tiled_h = try alloc.alloc(u16, 3 * in);
    for (0..3) |i| @memcpy(suh_tiled_h[i * in ..][0..in], h.suh);
    const tiled = try host_side.made(mlx.mlx_array_new_data(suh_tiled_h.ptr, &[_]c_int{ 3, @intCast(in) }, 2, .float16));
    defer _ = mlx.mlx_array_free(tiled);
    const stacked = Shared{ .p = .{ .trellis = h.p.trellis, .suh = tiled, .svh = h.p.svh }, .cols = .{ 0, 1280, 1792, 2304, 0 }, .count = 3 };
    const xb = try alloc.alloc(u16, solo_n * in);
    for (xb) |*b| b.* = bf16Bits((rnd.float(f32) * 2 - 1) * 4);
    var want_arrays: [3][8]mlx.mlx_array = @splat(@splat(.{}));
    var got_arrays: [2][3]mlx.mlx_array = @splat(@splat(.{}));
    defer for (0..3) |i| for (0..solo_n) |r| {
        if (want_arrays[i][r].ctx != null) _ = mlx.mlx_array_free(want_arrays[i][r]);
    };
    defer for (0..widths.len) |wi| for (0..3) |i| {
        if (got_arrays[wi][i].ctx != null) _ = mlx.mlx_array_free(got_arrays[wi][i]);
    };
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    for (0..solo_n) |r| {
        const row = try host_side.made(mlx.mlx_array_new_data(xb[r * in ..].ptr, &[_]c_int{ 1, @intCast(in) }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(row);
        var outs: [3]mlx.mlx_array = undefined;
        try linearSharedWith(s, row, stacked, dec, &outs, exact);
        for (outs, 0..) |o, i| {
            defer _ = mlx.mlx_array_free(o);
            want_arrays[i][r] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&want_arrays[i][r], o, .float32, s));
            try mlx.check(mlx.mlx_vector_array_append_value(ev, want_arrays[i][r]));
        }
    }
    for (widths, 0..) |width, wi| {
        const part = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &[_]c_int{ @intCast(width), @intCast(in) }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(part);
        var outs: [3]mlx.mlx_array = undefined;
        try linearSharedWith(s, part, stacked, dec, &outs, exact);
        for (outs, 0..) |o, i| {
            defer _ = mlx.mlx_array_free(o);
            got_arrays[wi][i] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&got_arrays[wi][i], o, .float32, s));
            try mlx.check(mlx.mlx_vector_array_append_value(ev, got_arrays[wi][i]));
        }
    }
    try mlx.check(mlx.mlx_eval(ev));
    for (widths, 0..) |width, wi| {
        for (0..3) |i| {
            const got = (mlx.mlx_array_data_float32(got_arrays[wi][i]) orelse return error.Unreadable)[0 .. width * stacked_widths[i]];
            for (0..width) |r| {
                const want = (mlx.mlx_array_data_float32(want_arrays[i][r]) orelse return error.Unreadable)[0..stacked_widths[i]];
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got[r * stacked_widths[i] ..][0..stacked_widths[i]]));
            }
        }
    }
}

test "exl3 linear: with exact rows a row has the same bytes at widths 1 to 6 at DeepSeek's trunk shapes, and the lm_head keeps its serial launch's" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer @import("side_cache.zig").dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x0ea5);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    const shapes = [_]struct { in: usize, out: usize, n: u32, groups: usize }{
        .{ .in = 5120, .out = 1792, .n = 64, .groups = 1 },
        .{ .in = 1280, .out = 32768, .n = 64, .groups = 1 },
        .{ .in = 4096, .out = 1024, .n = 64, .groups = 8 },
        .{ .in = 8192, .out = 5120, .n = 64, .groups = 1 },
        .{ .in = 5120, .out = 129280, .n = 96, .groups = 1 },
    };
    for (shapes) |sh| {
        var h = try Host.init(alloc, rnd, sh.groups, sh.in, sh.out, sh.n);
        defer h.deinit();
        const xb = try alloc.alloc(u16, sh.groups * 6 * sh.in);
        for (xb) |*b| b.* = bf16Bits((rnd.float(f32) * 2 - 1) * 4);
        const x1_h = try alloc.alloc(u16, sh.groups * sh.in);
        for (0..sh.groups) |g| @memcpy(x1_h[g * sh.in ..][0..sh.in], xb[g * 6 * sh.in ..][0..sh.in]);
        const x1 = try host_side.made(mlx.mlx_array_new_data(x1_h.ptr, &[_]c_int{ @intCast(sh.groups), 1, @intCast(sh.in) }, 3, .bfloat16));
        defer _ = mlx.mlx_array_free(x1);
        const x6 = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &[_]c_int{ @intCast(sh.groups), 6, @intCast(sh.in) }, 3, .bfloat16));
        defer _ = mlx.mlx_array_free(x6);

        const y1 = try linearGroupedWith(s, x1, h.p, dec, exact);
        defer _ = mlx.mlx_array_free(y1);
        const y6 = try linearGroupedWith(s, x6, h.p, dec, exact);
        defer _ = mlx.mlx_array_free(y6);
        var c1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c1);
        var c6 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c6);
        try mlx.check(mlx.mlx_astype(&c1, y1, .float32, s));
        try mlx.check(mlx.mlx_astype(&c6, y6, .float32, s));
        var cs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cs);
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_vector_array_append_value(ev, c1));
        try mlx.check(mlx.mlx_vector_array_append_value(ev, c6));
        if (sh.out == 129280) {
            const serial = try linearGrouped(s, x1, h.p, dec);
            defer _ = mlx.mlx_array_free(serial);
            try mlx.check(mlx.mlx_astype(&cs, serial, .float32, s));
            try mlx.check(mlx.mlx_vector_array_append_value(ev, cs));
        }
        try mlx.check(mlx.mlx_eval(ev));
        const one_row = (mlx.mlx_array_data_float32(c1) orelse return error.Unreadable)[0 .. sh.groups * sh.out];
        const got = (mlx.mlx_array_data_float32(c6) orelse return error.Unreadable)[0 .. sh.groups * 6 * sh.out];
        if (sh.out == 129280) {
            const ser = (mlx.mlx_array_data_float32(cs) orelse return error.Unreadable)[0 .. sh.groups * sh.out];
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(one_row), std.mem.sliceAsBytes(ser));
        }
        for (0..sh.groups) |g| try t.expectEqualSlices(u8, std.mem.sliceAsBytes(one_row[g * sh.out ..][0..sh.out]), std.mem.sliceAsBytes(got[g * 6 * sh.out ..][0..sh.out]));
    }
}

const BackendKind = enum { nax, engine, simd };

test "exl3 linear: a pair whose second launch sums the first's partials gives the two launches' bytes at DeepSeek's wo shapes and small ones, 1 to 16 rows, on the machine's arm and SIMD, MLX's stream and the engine's" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    mlx.engine.enabled = false;
    try pairCase(mlx.gpuStream(), .nax);
    mlx.engine.enabled = true;
    try pairCase(mlx.engine.stream(), .engine);
    mlx.engine.enabled = false;
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    try std.testing.expect(!kernels.gemmNaxOn());
    try pairCase(mlx.gpuStream(), .simd);
}

test "exl3 linear: a stacked launch whose first linear leaves rms-normed gives the launch's, its finish's and MLX's rms norm's bytes, one and three rows, on the machine's arm and SIMD, MLX's stream and the engine's" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    mlx.engine.enabled = false;
    try normedCase(mlx.gpuStream(), .nax);
    mlx.engine.enabled = true;
    try normedCase(mlx.engine.stream(), .engine);
    mlx.engine.enabled = false;
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    try std.testing.expect(!kernels.gemmNaxOn());
    try normedCase(mlx.gpuStream(), .simd);
}

test "exl3 linear: a launch whose finish expands its rows into streams gives the host expand of the launch's bytes, alone and as a pair's second, one and three rows, on the machine's arm and SIMD, MLX's stream and the engine's" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    mlx.engine.enabled = false;
    try expandedCase(mlx.gpuStream(), .nax);
    mlx.engine.enabled = true;
    try expandedCase(mlx.engine.stream(), .engine);
    mlx.engine.enabled = false;
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    try std.testing.expect(!kernels.gemmNaxOn());
    try expandedCase(mlx.gpuStream(), .simd);
}

/// The oracle is the host's f32 fma chain over the plain launch's rows, rounded to the dtype.
fn expandedCase(s: mlx.mlx_stream, backend: BackendKind) !void {
    const t = std.testing;
    const scope = if (backend == .engine) mlx.engine.enter(s) else null;
    defer if (scope) |sc| sc.end();
    defer if (backend == .engine) @import("side_cache.zig").dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xe8a1);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    // DeepSeek's wo_a and wo_b with its four streams, then a one-bank first launch with three.
    const shapes = [_]struct { groups: usize, in: usize, mid: usize, out: usize, n: u32, hc: usize }{
        .{ .groups = 8, .in = 4096, .mid = 1024, .out = 5120, .n = 64, .hc = 4 },
        .{ .groups = 1, .in = 384, .mid = 256, .out = 128, .n = 96, .hc = 3 },
    };
    const Run = struct { dt: mlx.mlx_dtype, opts: Opts, rows: usize };
    const full_runs = [_][]const Run{
        &.{ .{ .dt = .bfloat16, .opts = .{}, .rows = 1 }, .{ .dt = .bfloat16, .opts = exact, .rows = 1 }, .{ .dt = .bfloat16, .opts = .{}, .rows = 3 }, .{ .dt = .float32, .opts = exact, .rows = 3 } },
        &.{ .{ .dt = .bfloat16, .opts = .{}, .rows = 1 }, .{ .dt = .float32, .opts = exact, .rows = 1 }, .{ .dt = .bfloat16, .opts = .{}, .rows = 3 }, .{ .dt = .float32, .opts = .{}, .rows = 3 } },
    };
    const compact_runs = [_][]const Run{
        &.{.{ .dt = .bfloat16, .opts = exact, .rows = 3 }},
        &.{.{ .dt = .float32, .opts = .{}, .rows = 1 }},
    };
    const per_shape = if (backend == .engine) full_runs else compact_runs;
    var served: usize = 0;
    var expected: usize = 0;
    for (shapes, per_shape) |sh, runs| {
        expected += runs.len;
        var ha = try Host.init(alloc, rnd, sh.groups, sh.in, sh.mid, sh.n);
        defer ha.deinit();
        var hb = try Host.init(alloc, rnd, 1, sh.groups * sh.mid, sh.out, sh.n);
        defer hb.deinit();
        // `wide` changes no launch of eight rows or fewer.
        for (runs) |rc| {
            const dt = rc.dt;
            const opts = rc.opts;
            const rows = rc.rows;
            const hc = sh.hc;
            const nx = sh.groups * rows * sh.in;
            const xf = try alloc.alloc(f32, nx);
            const xb = try alloc.alloc(u16, nx);
            for (xf, xb) |*f, *bits| {
                f.* = (rnd.float(f32) * 2 - 1) * 4;
                bits.* = bf16Bits(f.*);
            }
            const x = try host_side.made(mlx.mlx_array_new_data(if (dt == .float32) @ptrCast(xf.ptr) else @ptrCast(xb.ptr), &[_]c_int{ @intCast(sh.groups), @intCast(rows), @intCast(sh.in) }, 3, dt));
            defer _ = mlx.mlx_array_free(x);
            const ns = rows * hc * sh.out;
            const sf = try alloc.alloc(f32, ns);
            const sb = try alloc.alloc(u16, ns);
            for (sf, sb) |*f, *bits| {
                bits.* = bf16Bits((rnd.float(f32) * 2 - 1) * 3);
                if (dt == .float32) f.* = (rnd.float(f32) * 2 - 1) * 3 else f.* = bf16ToF32(bits.*);
            }
            const streams = try host_side.made(mlx.mlx_array_new_data(if (dt == .float32) @ptrCast(sf.ptr) else @ptrCast(sb.ptr), &[_]c_int{ @intCast(rows), @intCast(hc), @intCast(sh.out) }, 3, dt));
            defer _ = mlx.mlx_array_free(streams);
            const postv = try alloc.alloc(f32, rows * hc);
            for (postv) |*v| v.* = rnd.float(f32) * 2;
            const combv = try alloc.alloc(f32, rows * hc * hc);
            for (combv) |*v| v.* = rnd.float(f32);
            const post = try host_side.made(mlx.mlx_array_new_data(postv.ptr, &[_]c_int{ @intCast(rows), @intCast(hc) }, 2, .float32));
            defer _ = mlx.mlx_array_free(post);
            const comb = try host_side.made(mlx.mlx_array_new_data(combv.ptr, &[_]c_int{ @intCast(rows), @intCast(hc), @intCast(hc) }, 3, .float32));
            defer _ = mlx.mlx_array_free(comb);
            const e: project_rows.Expand = .{ .x = streams, .post = post, .comb = comb };

            const mid = try linearGroupedWith(s, x, ha.p, dec, opts);
            defer _ = mlx.mlx_array_free(mid);
            var turned = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(turned);
            try mlx.check(mlx.mlx_transpose_axes(&turned, mid, &[_]c_int{ 1, 0, 2 }, 3, s));
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_reshape(&flat, turned, &[_]c_int{ @intCast(rows), @intCast(sh.groups * sh.mid) }, 2, s));
            const plain = try linearWith(s, flat, hb.p, dec, opts);
            defer _ = mlx.mlx_array_free(plain);
            const alone = (try linearExpanded(s, flat, hb.p, dec, opts, e)) orelse return error.ExpandNotServed;
            defer _ = mlx.mlx_array_free(alone);
            try t.expectEqual(dt, mlx.mlx_array_dtype(alone));
            try t.expectEqualSlices(c_int, &[_]c_int{ @intCast(rows), @intCast(hc), @intCast(sh.out) }, mlx.getShape(alone));
            const paired = (try linearPair(s, x, ha.p, hb.p, dec, dec, opts, e)) orelse return error.ExpandNotServed;
            defer _ = mlx.mlx_array_free(paired);

            var cp = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cp);
            var ca = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ca);
            var cq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cq);
            try mlx.check(mlx.mlx_astype(&cp, plain, .float32, s));
            try mlx.check(mlx.mlx_astype(&ca, alone, .float32, s));
            try mlx.check(mlx.mlx_astype(&cq, paired, .float32, s));
            const ev = mlx.mlx_vector_array_new_data(&.{ cp, ca, cq }, 3);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const y = (mlx.mlx_array_data_float32(cp) orelse return error.Unreadable)[0..mlx.mlx_array_size(cp)];
            const want = try alloc.alloc(f32, ns);
            for (0..rows) |r| for (0..hc) |i| for (0..sh.out) |d| {
                var acc: f32 = 0;
                for (0..hc) |j| acc = @mulAdd(f32, combv[(r * hc + j) * hc + i], sf[(r * hc + j) * sh.out + d], acc);
                const v = @mulAdd(f32, postv[r * hc + i], y[r * sh.out + d], acc);
                want[(r * hc + i) * sh.out + d] = if (dt == .float32) v else bf16ToF32(bf16Bits(v));
            };
            const av = (mlx.mlx_array_data_float32(ca) orelse return error.Unreadable)[0..mlx.mlx_array_size(ca)];
            const qv = (mlx.mlx_array_data_float32(cq) orelse return error.Unreadable)[0..mlx.mlx_array_size(cq)];
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(av));
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(qv));
            served += 1;
        }
    }
    try t.expectEqual(expected, served);
}

/// f32 activations show every ulp of the norm's sums, which bf16 outputs round away; bf16 is the served dtype.
fn normedCase(s: mlx.mlx_stream, backend: BackendKind) !void {
    const t = std.testing;
    const scope = if (backend == .engine) mlx.engine.enter(s) else null;
    defer if (scope) |sc| sc.end();
    defer if (backend == .engine) @import("side_cache.zig").dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x4a55);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    // DeepSeek's wq_a, wkv and a compressor's wkv on one input, then one linear alone.
    const shapes = [_]struct { in: usize, widths: []const usize, n: u32 }{
        .{ .in = 5120, .widths = &.{ 1280, 512, 512 }, .n = 64 },
        .{ .in = 256, .widths = &.{384}, .n = 64 },
    };
    const Run = struct { dt: mlx.mlx_dtype, opts: Opts, rows: usize, amp: f32 };
    const full_runs = [_][]const Run{
        &.{ .{ .dt = .bfloat16, .opts = .{}, .rows = 1, .amp = 4 }, .{ .dt = .bfloat16, .opts = exact, .rows = 1, .amp = 1e-3 }, .{ .dt = .bfloat16, .opts = .{}, .rows = 3, .amp = 4 }, .{ .dt = .float32, .opts = exact, .rows = 3, .amp = 1e-3 } },
        &.{ .{ .dt = .bfloat16, .opts = .{}, .rows = 1, .amp = 1e-3 }, .{ .dt = .bfloat16, .opts = exact, .rows = 1, .amp = 4 }, .{ .dt = .float32, .opts = .{}, .rows = 3, .amp = 4 }, .{ .dt = .float32, .opts = .{}, .rows = 1, .amp = 1e-3 } },
    };
    const compact_runs = [_][]const Run{
        &.{.{ .dt = .bfloat16, .opts = exact, .rows = 3, .amp = 4 }},
        &.{.{ .dt = .float32, .opts = .{}, .rows = 1, .amp = 1e-3 }},
    };
    const per_shape = if (backend == .engine) full_runs else compact_runs;
    var served: usize = 0;
    var expected: usize = 0;
    for (shapes, per_shape) |sh, runs| {
        expected += runs.len;
        var total: usize = 0;
        var cols: [SHARED_MAX + 1]c_int = @splat(0);
        for (sh.widths, 0..) |w, i| {
            total += w;
            cols[i + 1] = @intCast(total);
        }
        var h = try Host.init(alloc, rnd, 1, sh.in, total, sh.n);
        defer h.deinit();
        const suh_rows = try alloc.alloc(u16, sh.widths.len * sh.in);
        for (0..sh.widths.len) |i| @memcpy(suh_rows[i * sh.in ..][0..sh.in], h.suh);
        const tiled = try host_side.made(mlx.mlx_array_new_data(suh_rows.ptr, &[_]c_int{ @intCast(sh.widths.len), @intCast(sh.in) }, 2, .float16));
        defer _ = mlx.mlx_array_free(tiled);
        const stacked = Shared{ .p = .{ .trellis = h.p.trellis, .suh = tiled, .svh = h.p.svh }, .cols = cols, .count = sh.widths.len };
        const eps_v = [_]f32{ 1e-6, 0 };
        const eps = try host_side.made(mlx.mlx_array_new_data(&eps_v, &[_]c_int{2}, 1, .float32));
        defer _ = mlx.mlx_array_free(eps);
        var w_bf16: ?mlx.mlx_array = null;
        var w_f32: ?mlx.mlx_array = null;
        defer if (w_bf16) |a| {
            _ = mlx.mlx_array_free(a);
        };
        defer if (w_f32) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (runs) |rc| {
            const dt = rc.dt;
            const opts = rc.opts;
            const rows = rc.rows;
            const amp = rc.amp;
            const slot = if (dt == .float32) &w_f32 else &w_bf16;
            if (slot.* == null) {
                const wf = try alloc.alloc(f32, sh.widths[0]);
                const wb = try alloc.alloc(u16, sh.widths[0]);
                for (wf, wb) |*f, *bits| {
                    f.* = 0.5 + rnd.float(f32);
                    bits.* = bf16Bits(f.*);
                }
                slot.* = try host_side.made(mlx.mlx_array_new_data(if (dt == .float32) @ptrCast(wf.ptr) else @ptrCast(wb.ptr), &[_]c_int{@intCast(sh.widths[0])}, 1, dt));
            }
            const w = slot.*.?;
            const xf = try alloc.alloc(f32, rows * sh.in);
            const xb = try alloc.alloc(u16, rows * sh.in);
            for (xf, xb) |*f, *bits| {
                f.* = (rnd.float(f32) * 2 - 1) * amp;
                bits.* = bf16Bits(f.*);
            }
            const x = try host_side.made(mlx.mlx_array_new_data(if (dt == .float32) @ptrCast(xf.ptr) else @ptrCast(xb.ptr), &[_]c_int{ @intCast(rows), @intCast(sh.in) }, 2, dt));
            defer _ = mlx.mlx_array_free(x);
            var want: [SHARED_MAX]mlx.mlx_array = undefined;
            try linearSharedWith(s, x, stacked, dec, want[0..sh.widths.len], opts);
            defer for (want[0..sh.widths.len]) |o| {
                _ = mlx.mlx_array_free(o);
            };
            var normed = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(normed);
            try mlx.check(mlx.mlx_fast_rms_norm(&normed, want[0], w, 1e-6, s));
            var got: [SHARED_MAX]mlx.mlx_array = undefined;
            try t.expect(try linearSharedNormed(s, x, stacked, dec, got[0..sh.widths.len], opts, .{ .w = w, .eps = eps, .cols = @intCast(sh.widths[0]) }));
            defer for (got[0..sh.widths.len]) |o| {
                _ = mlx.mlx_array_free(o);
            };
            var cws: [SHARED_MAX]mlx.mlx_array = @splat(.{});
            var cgs: [SHARED_MAX]mlx.mlx_array = @splat(.{});
            defer for (0..sh.widths.len) |i| {
                if (cws[i].ctx != null) _ = mlx.mlx_array_free(cws[i]);
                if (cgs[i].ctx != null) _ = mlx.mlx_array_free(cgs[i]);
            };
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            for (0..sh.widths.len) |i| {
                try t.expectEqual(dt, mlx.mlx_array_dtype(got[i]));
                cws[i] = mlx.mlx_array_new();
                cgs[i] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&cws[i], if (i == 0) normed else want[i], .float32, s));
                try mlx.check(mlx.mlx_astype(&cgs[i], got[i], .float32, s));
                try mlx.check(mlx.mlx_vector_array_append_value(ev, cws[i]));
                try mlx.check(mlx.mlx_vector_array_append_value(ev, cgs[i]));
            }
            try mlx.check(mlx.mlx_eval(ev));
            for (0..sh.widths.len) |i| {
                const wv = (mlx.mlx_array_data_float32(cws[i]) orelse return error.Unreadable)[0..mlx.mlx_array_size(cws[i])];
                const gv = (mlx.mlx_array_data_float32(cgs[i]) orelse return error.Unreadable)[0..mlx.mlx_array_size(cgs[i])];
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(wv), std.mem.sliceAsBytes(gv));
            }
            served += 1;
        }
    }
    try t.expectEqual(expected, served);
}

/// Every pair `linearPair` serves equals the grouped launch, its finish and the one-bank launch; past one multi-row
/// launch it declines.
fn pairCase(s: mlx.mlx_stream, backend: BackendKind) !void {
    const t = std.testing;
    const scope = if (backend == .engine) mlx.engine.enter(s) else null;
    defer if (scope) |sc| sc.end();
    defer if (backend == .engine) @import("side_cache.zig").dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x9a17);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    // DeepSeek's full and rank-local wo pair, plus a one-bank first launch.
    const shapes = [_]struct { groups: usize, in: usize, mid: usize, out: usize, n: u32 }{
        .{ .groups = 8, .in = 4096, .mid = 1024, .out = 5120, .n = 64 },
        .{ .groups = 1, .in = 384, .mid = 256, .out = 128, .n = 96 },
        .{ .groups = 2, .in = 4096, .mid = 1024, .out = 5120, .n = 80 },
    };
    const Run = struct { opts: Opts, rows: usize };
    const wide_exact: Opts = .{ .rows = .{ .exact = true, .wide = true } };
    const full_runs = [_]Run{
        .{ .opts = .{}, .rows = 1 },
        .{ .opts = exact, .rows = 1 },
        .{ .opts = .{}, .rows = 3 },
        .{ .opts = exact, .rows = 16 },
        .{ .opts = wide_exact, .rows = 16 },
    };
    const compact_runs = [_][]const Run{
        &.{.{ .opts = exact, .rows = 3 }},
        &.{ .{ .opts = .{}, .rows = 1 }, .{ .opts = wide_exact, .rows = 16 } },
        &.{ .{ .opts = .{}, .rows = 1 }, .{ .opts = exact, .rows = 1 } },
    };
    for (shapes, 0..) |sh, si| {
        if (sh.n == 80 and backend != .engine) continue;
        const runs: []const Run = if (backend == .engine and sh.n != 80) &full_runs else compact_runs[si];
        var ha = try Host.init(alloc, rnd, sh.groups, sh.in, sh.mid, sh.n);
        defer ha.deinit();
        var hb = try Host.init(alloc, rnd, 1, sh.groups * sh.mid, sh.out, sh.n);
        defer hb.deinit();
        for (runs) |rc| {
            const opts = rc.opts;
            const rows = rc.rows;
            const xb = try alloc.alloc(u16, sh.groups * rows * sh.in);
            for (xb) |*v| v.* = bf16Bits((rnd.float(f32) * 2 - 1) * 4);
            const x = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &[_]c_int{ @intCast(sh.groups), @intCast(rows), @intCast(sh.in) }, 3, .bfloat16));
            defer _ = mlx.mlx_array_free(x);
            const got = try linearPair(s, x, ha.p, hb.p, dec, dec, opts, null);
            defer if (got) |g| {
                _ = mlx.mlx_array_free(g);
            };
            if (rows > project_rows.rowsMax(opts.rows)) {
                try t.expect(got == null);
                continue;
            }
            try t.expect(got != null);
            try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(got.?));
            const mid = try linearGroupedWith(s, x, ha.p, dec, opts);
            defer _ = mlx.mlx_array_free(mid);
            var turned = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(turned);
            try mlx.check(mlx.mlx_transpose_axes(&turned, mid, &[_]c_int{ 1, 0, 2 }, 3, s));
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_reshape(&flat, turned, &[_]c_int{ @intCast(rows), @intCast(sh.groups * sh.mid) }, 2, s));
            // The first launch alone, its banks side by side in each row, is that transposed copy.
            const side = (try linearGroupedRows(s, x, ha.p, dec, opts)) orelse return error.RowMajorNotServed;
            defer _ = mlx.mlx_array_free(side);
            try t.expectEqualSlices(c_int, mlx.getShape(flat), mlx.getShape(side));
            const want = try linearWith(s, flat, hb.p, dec, opts);
            defer _ = mlx.mlx_array_free(want);

            var cf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cf);
            var cs = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cs);
            var cw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cw);
            var cg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cg);
            try mlx.check(mlx.mlx_astype(&cf, flat, .float32, s));
            try mlx.check(mlx.mlx_astype(&cs, side, .float32, s));
            try mlx.check(mlx.mlx_astype(&cw, want, .float32, s));
            try mlx.check(mlx.mlx_astype(&cg, got.?, .float32, s));
            const ev = mlx.mlx_vector_array_new_data(&.{ cf, cs, cw, cg }, 4);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const fv = (mlx.mlx_array_data_float32(cf) orelse return error.Unreadable)[0..mlx.mlx_array_size(cf)];
            const sv = (mlx.mlx_array_data_float32(cs) orelse return error.Unreadable)[0..mlx.mlx_array_size(cs)];
            const wv = (mlx.mlx_array_data_float32(cw) orelse return error.Unreadable)[0..mlx.mlx_array_size(cw)];
            const gv = (mlx.mlx_array_data_float32(cg) orelse return error.Unreadable)[0..mlx.mlx_array_size(cg)];
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(fv), std.mem.sliceAsBytes(sv));
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(wv), std.mem.sliceAsBytes(gv));
        }
    }
}

test "exl3 linear: a launch through bf16 takes f32 rows and gives f32 rows with the bytes of the rows cast to bf16, the launch and its rows cast back, folded, k-split and past the rows arm, on the machine's arm and SIMD, MLX's stream and the engine's" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    mlx.engine.enabled = false;
    try thruCase(mlx.gpuStream(), .nax);
    mlx.engine.enabled = true;
    try thruCase(mlx.engine.stream(), .engine);
    mlx.engine.enabled = false;
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    try std.testing.expect(!kernels.gemmNaxOn());
    try thruCase(mlx.gpuStream(), .simd);
}

/// Rows that are not bf16 values, ties among them, so the in-register rounding must be the cast's to the bit.
fn thruCase(s: mlx.mlx_stream, backend: BackendKind) !void {
    const t = std.testing;
    const scope = if (backend == .engine) mlx.engine.enter(s) else null;
    defer if (scope) |sc| sc.end();
    defer if (backend == .engine) @import("side_cache.zig").dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7b16);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    // Hy4's q_a and latent up (k-split finishes), a launch NAX folds (DeepSeek's tuned 1280 x 32768), a small one.
    const shapes = [_]struct { in: usize, out: usize, n: u32 }{
        .{ .in = 3072, .out = 1024, .n = 96 },
        .{ .in = 1536, .out = 3072, .n = 96 },
        .{ .in = 1280, .out = 32768, .n = 64 },
        .{ .in = 256, .out = 384, .n = 96 },
    };
    const Run = struct { base: Opts, rows: usize };
    const wide_exact: Opts = .{ .rows = .{ .exact = true, .wide = true } };
    const full_runs = [_]Run{
        .{ .base = .{}, .rows = 1 },
        .{ .base = exact, .rows = 1 },
        .{ .base = .{}, .rows = 3 },
        .{ .base = exact, .rows = 8 },
        .{ .base = .{}, .rows = 12 },
        .{ .base = wide_exact, .rows = 12 },
    };
    const nax_compact = [_][]const Run{
        &.{.{ .base = exact, .rows = 3 }},
        &.{},
        &.{.{ .base = .{}, .rows = 1 }},
        &.{.{ .base = wide_exact, .rows = 12 }},
    };
    const simd_runs = [_][]const Run{
        &.{.{ .base = .{}, .rows = 3 }},
        &.{},
        &.{.{ .base = .{}, .rows = 1 }},
        &.{.{ .base = .{}, .rows = 12 }},
    };
    var served: usize = 0;
    var expected: usize = 0;
    for (shapes, 0..) |sh, si| {
        const runs: []const Run = switch (backend) {
            .engine => &full_runs,
            .nax => nax_compact[si],
            .simd => simd_runs[si],
        };
        if (runs.len == 0) continue;
        expected += runs.len;
        var h = try Host.init(alloc, rnd, 1, sh.in, sh.out, sh.n);
        defer h.deinit();
        for (runs) |rc| {
            const base = rc.base;
            const rows = rc.rows;
            const xf = try alloc.alloc(f32, rows * sh.in);
            for (xf, 0..) |*f, i| {
                const v = (rnd.float(f32) * 2 - 1) * 4;
                f.* = if (i % 7 == 0) @bitCast((@as(u32, @bitCast(v)) & 0xffff0000) | 0x8000) else v;
            }
            const x = try host_side.made(mlx.mlx_array_new_data(xf.ptr, &[_]c_int{ @intCast(rows), @intCast(sh.in) }, 2, .float32));
            defer _ = mlx.mlx_array_free(x);
            var xb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xb);
            try mlx.check(mlx.mlx_astype(&xb, x, .bfloat16, s));
            const plain = try linearWith(s, xb, h.p, dec, base);
            defer _ = mlx.mlx_array_free(plain);
            var opts = base;
            opts.rows.thru_bf16 = true;
            const got = try linearWith(s, x, h.p, dec, opts);
            defer _ = mlx.mlx_array_free(got);
            try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(got));
            var cw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cw);
            var cg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cg);
            const pair = try hostF32Pair(s, plain, got, &cw, &cg);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(pair[0]), std.mem.sliceAsBytes(pair[1]));
            served += 1;
        }
    }
    try t.expectEqual(expected, served);
}

test "exl3 linear: a launch through bf16 whose rows leave rms-normed gives the through launch's rows widened, normed by MLX's f32 rms norm over its weight widened, 1 to 8 rows, on the machine's arm and SIMD, MLX's stream and the engine's" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    mlx.engine.enabled = false;
    try thruNormedCase(mlx.gpuStream(), .nax);
    mlx.engine.enabled = true;
    try thruNormedCase(mlx.engine.stream(), .engine);
    mlx.engine.enabled = false;
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    try std.testing.expect(!kernels.gemmNaxOn());
    try thruNormedCase(mlx.gpuStream(), .simd);
}

/// f32 outputs show every ulp of the norm's sums; the weight is bf16 as Hy4 stores it, or f32.
fn thruNormedCase(s: mlx.mlx_stream, backend: BackendKind) !void {
    const t = std.testing;
    const scope = if (backend == .engine) mlx.engine.enter(s) else null;
    defer if (scope) |sc| sc.end();
    defer if (backend == .engine) @import("side_cache.zig").dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7b17);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    // Hy4's q_a (its q_a_layernorm) and a sparse layer's o (its post_proj_norm).
    const shapes = [_]struct { in: usize, out: usize, n: u32 }{
        .{ .in = 3072, .out = 1024, .n = 96 },
        .{ .in = 8192, .out = 3072, .n = 96 },
    };
    const eps_v = [_]f32{1e-5};
    const eps = try host_side.made(mlx.mlx_array_new_data(&eps_v, &[_]c_int{1}, 1, .float32));
    defer _ = mlx.mlx_array_free(eps);
    const Run = struct { wdt: mlx.mlx_dtype, base: Opts, rows: usize, amp: f32 };
    const full_runs = [_][]const Run{
        &.{ .{ .wdt = .bfloat16, .base = .{}, .rows = 1, .amp = 4 }, .{ .wdt = .bfloat16, .base = exact, .rows = 1, .amp = 1e-3 }, .{ .wdt = .float32, .base = exact, .rows = 3, .amp = 4 }, .{ .wdt = .bfloat16, .base = .{}, .rows = 8, .amp = 1e-3 } },
        &.{ .{ .wdt = .bfloat16, .base = exact, .rows = 1, .amp = 4 }, .{ .wdt = .float32, .base = .{}, .rows = 1, .amp = 1e-3 }, .{ .wdt = .bfloat16, .base = .{}, .rows = 3, .amp = 1e-3 }, .{ .wdt = .float32, .base = exact, .rows = 8, .amp = 4 } },
    };
    const compact_runs = [_][]const Run{
        &.{.{ .wdt = .bfloat16, .base = exact, .rows = 3, .amp = 4 }},
        &.{.{ .wdt = .float32, .base = .{}, .rows = 1, .amp = 1e-3 }},
    };
    const per_shape = if (backend == .engine) full_runs else compact_runs;
    var served: usize = 0;
    var expected: usize = 0;
    for (shapes, per_shape) |sh, runs| {
        expected += runs.len;
        var h = try Host.init(alloc, rnd, 1, sh.in, sh.out, sh.n);
        defer h.deinit();
        const one = Shared{ .p = h.p, .cols = .{ 0, @intCast(sh.out), 0, 0, 0 }, .count = 1 };
        var w_bf16: ?mlx.mlx_array = null;
        var w_f32: ?mlx.mlx_array = null;
        defer if (w_bf16) |a| {
            _ = mlx.mlx_array_free(a);
        };
        defer if (w_f32) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (runs) |rc| {
            const wdt = rc.wdt;
            const base = rc.base;
            const rows = rc.rows;
            const amp = rc.amp;
            const slot = if (wdt == .float32) &w_f32 else &w_bf16;
            if (slot.* == null) {
                const wf = try alloc.alloc(f32, sh.out);
                const wb = try alloc.alloc(u16, sh.out);
                for (wf, wb) |*f, *bits| {
                    bits.* = bf16Bits(0.5 + rnd.float(f32));
                    f.* = if (wdt == .float32) 0.5 + rnd.float(f32) else bf16ToF32(bits.*);
                }
                slot.* = try host_side.made(mlx.mlx_array_new_data(if (wdt == .float32) @ptrCast(wf.ptr) else @ptrCast(wb.ptr), &[_]c_int{@intCast(sh.out)}, 1, wdt));
            }
            const w = slot.*.?;
            var w32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w32);
            try mlx.check(mlx.mlx_astype(&w32, w, .float32, s));
            const xf = try alloc.alloc(f32, rows * sh.in);
            for (xf) |*f| f.* = (rnd.float(f32) * 2 - 1) * amp;
            const x = try host_side.made(mlx.mlx_array_new_data(xf.ptr, &[_]c_int{ @intCast(rows), @intCast(sh.in) }, 2, .float32));
            defer _ = mlx.mlx_array_free(x);
            var opts = base;
            opts.rows.thru_bf16 = true;
            const plain = try linearWith(s, x, h.p, dec, opts);
            defer _ = mlx.mlx_array_free(plain);
            var normed = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(normed);
            try mlx.check(mlx.mlx_fast_rms_norm(&normed, plain, w32, 1e-5, s));
            var got: [1]mlx.mlx_array = undefined;
            try t.expect(try linearSharedNormed(s, x, one, dec, &got, opts, .{ .w = w, .eps = eps, .cols = @intCast(sh.out) }));
            defer _ = mlx.mlx_array_free(got[0]);
            try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(got[0]));
            var cw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cw);
            var cg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cg);
            const pair = try hostF32Pair(s, normed, got[0], &cw, &cg);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(pair[0]), std.mem.sliceAsBytes(pair[1]));
            served += 1;
        }
    }
    try t.expectEqual(expected, served);
}

fn u32Values(a: mlx.mlx_array) ![]const u32 {
    try mlx.check(mlx.mlx_array_eval(a));
    return (mlx.mlx_array_data_uint32(a) orelse return error.Unreadable)[0..mlx.mlx_array_size(a)];
}

test "exl3 linear: inside a GEMM scope a forward's inputs are its own: made and found again there, the process cache neither read nor filled, and freed at its end" {
    try mlx.requireGpu();
    const t = std.testing;
    const outer = try gemmInputs(2, 33, 32);
    {
        const scope = try GemmScope.begin();
        defer scope.end();
        const made = try gemmInputs(2, 33, 32);
        try t.expect(made.slots.ctx != outer.slots.ctx);
        try t.expectEqual(made.slots.ctx, (try gemmInputs(2, 33, 32)).slots.ctx);
        _ = try gemmInputs(2, 917, 32);
        try expectError(error.GemmScopeOpen, GemmScope.begin());
    }
    try t.expectEqual(outer.slots.ctx, (try gemmInputs(2, 33, 32)).slots.ctx);
    for (gemm_cache[host_side.making()].entries) |e| if (e) |hit| try t.expect(hit.key.rows != 917);
}

test "exl3 linear: the GEMM inputs of one groups, rows and window are built once, and equal the bank ids and window table built directly" {
    try mlx.requireGpu();
    const t = std.testing;
    const first = try gemmInputs(3, 70, 32);
    const again = try gemmInputs(3, 70, 32);
    try t.expectEqual(first.slots.ctx, again.slots.ctx);
    try t.expectEqual(first.tab.starts.ctx, again.tab.starts.ctx);
    const direct = try windowTable(3, 70, 32);
    defer _ = mlx.mlx_array_free(direct.starts);
    defer _ = mlx.mlx_array_free(direct.nlives);
    try t.expectEqual(direct.nwin, first.tab.nwin);
    try t.expectEqualSlices(u32, try u32Values(direct.starts), try u32Values(first.tab.starts));
    try t.expectEqualSlices(u32, try u32Values(direct.nlives), try u32Values(first.tab.nlives));
    const ids = try u32Values(first.slots);
    try t.expectEqual(@as(usize, 210), ids.len);
    for (ids, 0..) |v, i| try t.expectEqual(@as(u32, @intCast(i / 70)), v);
    // Past the cache's length the oldest entries go and a fresh build still equals the direct one.
    for (1..gemm_cache_len + 2) |k| _ = try gemmInputs(1, 40 + k, 32);
    const rebuilt = try gemmInputs(3, 70, 32);
    try t.expectEqualSlices(u32, try u32Values(direct.starts), try u32Values(rebuilt.tab.starts));
}

test "exl3 Ultra pins the K5 query projection geometry at every decode width" {
    const scope = device.withProfile(device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
    defer scope.end();
    inline for (.{ 80, 64 }) |n| {
        var weight = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(weight);
        try mlx.check(mlx.mlx_zeros(&weight, &[_]c_int{ 1, 80, 2048, n }, 4, .uint16, mlx.gpuStream()));
        const geo = try Geo.init(weight, null, .{ .exact = true });
        for (geo.rows) |slot| {
            const g = slot.?.g;
            try std.testing.expectEqual(@as(c_int, 2), g.kph);
            try std.testing.expectEqual(@as(c_int, 1), g.nsplit);
        }
    }
}

test "exl3 linear: linearSharedNormedRing in-place matches out-of-place bit-for-bit and mutates ring in place" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    mlx.engine.enabled = true;
    defer kernels.setDecodeParams(.mul1);

    const s = mlx.engine.stream();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x9a41);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);

    const in_dim: usize = 1024;
    const q_cols: usize = 1536;
    const kv_dim: usize = 512;
    const out_dim: usize = q_cols + kv_dim;
    const rd: usize = 64;
    const cap: usize = 16;

    var h = try Host.init(alloc, rnd, 1, in_dim, out_dim, 64);
    defer h.deinit();
    const sh: Shared = .{ .p = h.p, .cols = .{ 0, @intCast(q_cols), @intCast(out_dim), 0, 0 }, .count = 2 };

    const qw_bits = try alloc.alloc(u16, q_cols);
    for (qw_bits) |*b| b.* = bf16Bits(0.5 + rnd.float(f32));
    const q_w = try host_side.made(mlx.mlx_array_new_data(qw_bits.ptr, &[_]c_int{@intCast(q_cols)}, 1, .bfloat16));
    defer _ = mlx.mlx_array_free(q_w);

    const kw_bits = try alloc.alloc(u16, kv_dim);
    for (kw_bits) |*b| b.* = bf16Bits(0.5 + rnd.float(f32));
    const kw = try host_side.made(mlx.mlx_array_new_data(kw_bits.ptr, &[_]c_int{@intCast(kv_dim)}, 1, .bfloat16));
    defer _ = mlx.mlx_array_free(kw);

    const freqs_v = try alloc.alloc(f32, rd / 2);
    for (freqs_v, 0..) |*f, i| f.* = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(rd)));
    const freqs = try host_side.made(mlx.mlx_array_new_data(freqs_v.ptr, &[_]c_int{@intCast(rd / 2)}, 1, .float32));
    defer _ = mlx.mlx_array_free(freqs);

    const eps_v = [_]f32{1e-6};
    const eps = try host_side.made(mlx.mlx_array_new_data(&eps_v, &[_]c_int{1}, 1, .float32));
    defer _ = mlx.mlx_array_free(eps);

    const init_ring = try alloc.alloc(u16, cap * kv_dim);
    for (init_ring) |*b| b.* = bf16Bits((rnd.float(f32) * 2 - 1) * 2.0);

    for ([_]usize{ 1, 6 }) |rows| {
        const xb = try alloc.alloc(u16, rows * in_dim);
        for (xb) |*b| b.* = bf16Bits((rnd.float(f32) * 2 - 1) * 4.0);
        const x = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(x);

        const pos_v = try alloc.alloc(i32, rows);
        for (pos_v, 0..) |*p, i| p.* = @intCast(13 + i);
        const pos = try host_side.made(mlx.mlx_array_new_data(pos_v.ptr, &[_]c_int{@intCast(rows)}, 1, .int32));
        defer _ = mlx.mlx_array_free(pos);

        for ([_]bool{ false, true }) |qat| {
            const ring_ref = try host_side.made(mlx.mlx_array_new_data(init_ring.ptr, &[_]c_int{ @intCast(cap), @intCast(kv_dim) }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(ring_ref);
            var ring_ip = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ring_ip);
            try mlx.check(mlx.engine.copyOwned(&ring_ip, ring_ref));
            try t.expect(try mlx.engine.sole(ring_ip));
            const ring_store_before = mlx.engine.storePointer(ring_ip);
            var qout_ip_arr = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&qout_ip_arr, &[_]c_int{ @intCast(rows), @intCast(q_cols) }, 2, .bfloat16, s));
            const qout_ip = try host_side.made(qout_ip_arr);
            defer _ = mlx.mlx_array_free(qout_ip);
            try t.expect(try mlx.engine.sole(qout_ip));
            const qout_store_before = mlx.engine.storePointer(qout_ip);

            const norm: project_rows.Norm = .{ .w = q_w, .eps = eps, .cols = @intCast(q_cols) };
            const kr_ref: project_rows.KvRing = .{ .kw = kw, .freqs = freqs, .pos = pos, .ring = ring_ref, .cap = @intCast(cap), .kv_dim = @intCast(kv_dim), .rd = @intCast(rd), .qat = qat };
            const kr_ip: project_rows.KvRing = .{ .kw = kw, .freqs = freqs, .pos = pos, .ring = ring_ip, .cap = @intCast(cap), .kv_dim = @intCast(kv_dim), .rd = @intCast(rd), .qat = qat, .qout_in_place = qout_ip };

            const ref = (try linearSharedNormedRing(s, x, sh, dec, .{ .rows = .{ .exact = true } }, norm, kr_ref)) orelse return error.NormedRingSkipped;
            defer _ = mlx.mlx_array_free(ref.q);
            defer _ = mlx.mlx_array_free(ref.ring);

            const got = (try linearSharedNormedRing(s, x, sh, dec, .{ .rows = .{ .exact = true } }, norm, kr_ip)) orelse return error.NormedRingSkipped;
            try t.expect(got.in_place);
            try t.expectEqual(ring_store_before, mlx.engine.storePointer(ring_ip));
            try t.expectEqual(qout_store_before, mlx.engine.storePointer(qout_ip));

            var cq_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cq_ref);
            var cq_ip = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cq_ip);
            const want_q = try alloc.dupe(f32, try hostF32(s, ref.q, &cq_ref));
            const got_q = try alloc.dupe(f32, try hostF32(s, qout_ip, &cq_ip));
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want_q), std.mem.sliceAsBytes(got_q));

            var cr_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cr_ref);
            var cr_ip = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cr_ip);
            const want_r = try alloc.dupe(f32, try hostF32(s, ref.ring, &cr_ref));
            const got_r = try alloc.dupe(f32, try hostF32(s, ring_ip, &cr_ip));
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want_r), std.mem.sliceAsBytes(got_r));
        }
    }
}

test "exl3 linear GEMM arm on Cooler stream without outer enter keeps gemmInputs on side 1 and respects mlx_at_rest" {
    try mlx.requireGpu();
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x71e4);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    const in_dim: usize = 256;
    const out_dim: usize = 256;
    const rows: usize = 40;
    const rate_n: usize = 32;

    const was_eng = mlx.engine.enabled;
    const was_rest = mlx.engine.mlx_at_rest.on.load(.acquire);
    defer {
        dropGemmInputs(1);
        mlx.engine.mlx_at_rest.on.store(was_rest, .release);
        mlx.engine.enabled = was_eng;
    }
    mlx.engine.enabled = true;
    const es = mlx.engine.stream();

    var host = try Host.init(alloc, rnd, 1, in_dim, out_dim, rate_n);
    defer host.deinit();
    const xs = try alloc.alloc(f32, rows * in_dim);
    for (xs) |*v| v.* = (rnd.float(f32) * 2 - 1) * 4.0;
    const xb = try alloc.alloc(u16, xs.len);
    for (xb, xs) |*b, *v| {
        b.* = bf16Bits(v.*);
        v.* = bf16ToF32(b.*);
    }

    var p_e: root.Proj = .{ .trellis = .{}, .suh = .{}, .svh = .{} };
    defer for ([_]mlx.mlx_array{ p_e.trellis, p_e.suh, p_e.svh }) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    var x_e: mlx.mlx_array = .{};
    defer if (x_e.ctx != null) {
        _ = mlx.mlx_array_free(x_e);
    };
    {
        const scope = mlx.engine.enter(es);
        defer scope.end();
        p_e.trellis = try host_side.made(mlx.mlx_array_new_data(host.words.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(rate_n) }, 4, .uint16));
        p_e.suh = try host_side.made(mlx.mlx_array_new_data(host.suh.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16));
        p_e.svh = try host_side.made(mlx.mlx_array_new_data(host.svh.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16));
        x_e = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16));
    }

    _ = kernels.gemmNaxOn();
    dropGemmInputs(0);
    dropGemmInputs(1);
    const off_scope = mlx.engine.makers(false);
    defer off_scope.end();
    try t.expectEqual(@as(u1, 0), host_side.making());
    mlx.engine.mlx_at_rest.on.store(true, .release);
    const breaks_before = mlx.rest_breaks.load(.acquire);

    const y = try linear(es, x_e, p_e, dec);
    defer _ = mlx.mlx_array_free(y);
    try t.expect(mlx.engine.isOurs(y));
    try mlx.check(mlx.mlx_array_eval(y));
    try t.expectEqual(breaks_before, mlx.rest_breaks.load(.acquire));
    try t.expect(gemm_cache[0].entries[0] == null);
    try t.expect(gemm_cache[1].entries[0] != null);
}

test "exl3 linear: BF16-in FP32-out is bit-identical to astype(f32) across single, geo, grouped, segmented, rows=1..40, NAX and SIMD" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer {
        dropGemmInputs(1);
        kernels.setDecodeParams(.mul1);
        mlx.engine.enabled = was;
    }
    const es = mlx.engine.stream();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    const in_dim: usize = 512;
    const out_dim: usize = 512;
    const seg0: usize = 384;
    const seg1: usize = 256;
    const sh_out: usize = seg0 + seg1;
    const groups: usize = 4;
    const rate_n: usize = 64;

    const arms: []const bool = if (kernels.gemmNaxOn()) &.{ false, true } else &.{false};
    for (arms) |want_nax| {
        const dev_scope = device.forceMatrix(want_nax);
        defer dev_scope.end();

        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        var prng = std.Random.DefaultPrng.init(0xF32B + @as(u64, @intFromBool(want_nax)) * 97);
        const rnd = prng.random();

        const scope = mlx.engine.enter(es);
        defer scope.end();

        // 1. Single-bank weight (`[1, in, out]`) + Geo
        var h1 = try Host.init(alloc, rnd, 1, in_dim, out_dim, rate_n);
        defer h1.deinit();
        const geo1 = try Geo.init(h1.p.trellis, null, .{ .exact = true });

        // 2. Grouped weight (`[4, in, out]`)
        var hg = try Host.init(alloc, rnd, groups, in_dim, out_dim, rate_n);
        defer hg.deinit();

        // 3. Segmented shared-input weight (`[1, in, seg0 + seg1]`, 2 suh rows) + Geo
        const sh_tr_h = try alloc.alloc(u16, (in_dim / 16) * (sh_out / 16) * rate_n);
        rnd.bytes(std.mem.sliceAsBytes(sh_tr_h));
        const sh_su_h = try alloc.alloc(u16, 2 * in_dim);
        const sh_sv_h = try alloc.alloc(u16, sh_out);
        for ([2][]u16{ sh_su_h, sh_sv_h }) |v| for (v) |*e| {
            const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
            e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
        };
        const sh_tr = try host_side.made(mlx.mlx_array_new_data(sh_tr_h.ptr, &.{ 1, @intCast(in_dim / 16), @intCast(sh_out / 16), @intCast(rate_n) }, 4, .uint16));
        defer _ = mlx.mlx_array_free(sh_tr);
        const sh_su = try host_side.made(mlx.mlx_array_new_data(sh_su_h.ptr, &.{ 2, @intCast(in_dim) }, 2, .float16));
        defer _ = mlx.mlx_array_free(sh_su);
        const sh_sv = try host_side.made(mlx.mlx_array_new_data(sh_sv_h.ptr, &.{ 1, @intCast(sh_out) }, 2, .float16));
        defer _ = mlx.mlx_array_free(sh_sv);
        const sh_bounds = [3]c_int{ @intCast(seg0), @intCast(sh_out), @intCast(sh_out) };
        const sh_geo = try Geo.init(sh_tr, sh_bounds, .{ .exact = true });
        const sh: Shared = .{
            .p = .{ .trellis = sh_tr, .suh = sh_su, .svh = sh_sv },
            .cols = .{ 0, @intCast(seg0), @intCast(sh_out), 0, 0 },
            .count = 2,
            .geo = &sh_geo,
        };

        const mode_ref: Opts = .{ .rows = .{ .exact = true, .wide = true } };
        const mode_f32: Opts = .{ .rows = .{ .exact = true, .wide = true, .out_f32 = true } };

        for ([_]usize{ 1, 2, 4, 8, 16, 40 }) |rows| {
            const xb = try alloc.alloc(u16, rows * in_dim);
            for (xb) |*b| b.* = bf16Bits((rnd.float(f32) * 2 - 1) * 3.0);
            const x_bf = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(x_bf);
            var x_f32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_f32);
            try mlx.check(mlx.mlx_astype(&x_f32, x_bf, .float32, es));

            // 1a. Single-bank linearWith (counted for rows <= 3, launchRows for 4..16, GEMM for 40)
            const y_ref = try linearWith(es, x_f32, h1.p, dec, mode_ref);
            defer _ = mlx.mlx_array_free(y_ref);
            const d0 = kernels.fusedDispatchCount();
            const y_got = try linearWith(es, x_bf, h1.p, dec, mode_f32);
            defer _ = mlx.mlx_array_free(y_got);
            const d_got = kernels.fusedDispatchCount() - d0;
            if (rows <= @as(usize, @intCast(project_rows.COUNTED_ROWS_MAX))) {
                try t.expectEqual(@as(u32, 0), d_got);
            }
            try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y_got));
            var c_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_ref);
            var c_got = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_got);
            const want1 = try alloc.dupe(f32, try hostF32(es, y_ref, &c_ref));
            const got1 = try alloc.dupe(f32, try hostF32(es, y_got, &c_got));
            try t.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want1)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got1)));

            // 1b. Single-bank linearGeo (rows <= 16)
            if (rows <= @as(usize, @intCast(project_rows.rowsMax(mode_f32.rows)))) {
                if (try linearGeo(es, x_bf, @intCast(rows), h1.p, &geo1, dec, mode_f32)) |y_geo| {
                    defer _ = mlx.mlx_array_free(y_geo);
                    try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y_geo));
                    var c_geo = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(c_geo);
                    const got_geo = try alloc.dupe(f32, try hostF32(es, y_geo, &c_geo));
                    try t.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want1)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got_geo)));
                }
            }

            // 2. Grouped linearGroupedWith (rows = 1..40)
            const xgb = try alloc.alloc(u16, groups * rows * in_dim);
            for (xgb) |*b| b.* = bf16Bits((rnd.float(f32) * 2 - 1) * 3.0);
            const xg_bf = try host_side.made(mlx.mlx_array_new_data(xgb.ptr, &.{ @intCast(groups), @intCast(rows), @intCast(in_dim) }, 3, .bfloat16));
            defer _ = mlx.mlx_array_free(xg_bf);
            var xg_f32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xg_f32);
            try mlx.check(mlx.mlx_astype(&xg_f32, xg_bf, .float32, es));

            const yg_ref = try linearGroupedWith(es, xg_f32, hg.p, dec, mode_ref);
            defer _ = mlx.mlx_array_free(yg_ref);
            const yg_got = try linearGroupedWith(es, xg_bf, hg.p, dec, mode_f32);
            defer _ = mlx.mlx_array_free(yg_got);
            try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(yg_got));
            var cg_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cg_ref);
            var cg_got = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cg_got);
            const wantg = try alloc.dupe(f32, try hostF32(es, yg_ref, &cg_ref));
            const gotg = try alloc.dupe(f32, try hostF32(es, yg_got, &cg_got));
            try t.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(wantg)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(gotg)));

            // 3. Segmented linearSharedWith + linearSharedGeo (rows <= rowsMax)
            if (rows <= @as(usize, @intCast(project_rows.rowsMax(mode_f32.rows)))) {
                var o_ref: [2]mlx.mlx_array = @splat(.{});
                defer for (o_ref) |a| {
                    if (a.ctx != null) _ = mlx.mlx_array_free(a);
                };
                try linearSharedWith(es, x_f32, sh, dec, &o_ref, mode_ref);

                var o_got: [2]mlx.mlx_array = @splat(.{});
                defer for (o_got) |a| {
                    if (a.ctx != null) _ = mlx.mlx_array_free(a);
                };
                const d_sh0 = kernels.fusedDispatchCount();
                try linearSharedWith(es, x_bf, sh, dec, &o_got, mode_f32);
                const d_sh = kernels.fusedDispatchCount() - d_sh0;
                if (rows <= @as(usize, @intCast(project_rows.COUNTED_ROWS_MAX))) {
                    try t.expectEqual(@as(u32, 0), d_sh);
                }

                for (0..2) |si| {
                    try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(o_got[si]));
                    var cs_r = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(cs_r);
                    var cs_g = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(cs_g);
                    const ws = try alloc.dupe(f32, try hostF32(es, o_ref[si], &cs_r));
                    const gs = try alloc.dupe(f32, try hostF32(es, o_got[si], &cs_g));
                    try t.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(ws)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(gs)));
                }

                var o_geo: [2]mlx.mlx_array = @splat(.{});
                defer for (o_geo) |a| {
                    if (a.ctx != null) _ = mlx.mlx_array_free(a);
                };
                if (try linearSharedGeo(es, x_bf, @intCast(rows), sh, dec, &o_geo, mode_f32)) {
                    for (0..2) |si| {
                        try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(o_geo[si]));
                        var cs_r = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(cs_r);
                        var cs_g = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(cs_g);
                        const ws = try alloc.dupe(f32, try hostF32(es, o_ref[si], &cs_r));
                        const gs = try alloc.dupe(f32, try hostF32(es, o_geo[si], &cs_g));
                        try t.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(ws)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(gs)));
                    }
                }
            }
        }
    }
}

test "exl3 linear: row-32 INT8 segmented, q_norm, grouped rowMajor, hcExpand, rope, and pair prep match reference at rows=17,24,32" {
    try mlx.requireGpu();
    if (!kernels.int8PrefillActive()) return error.SkipZigTest;
    const t = std.testing;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer {
        dropGemmInputs(1);
        kernels.setDecodeParams(.mul1);
        mlx.engine.enabled = was;
    }
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xA32E);
    const rnd = prng.random();

    const in_dim: usize = 512;
    const out_dim: usize = 256;
    const seg0: usize = 256;
    const seg1: usize = 128;
    const sh_out: usize = seg0 + seg1;
    const groups: usize = 4;
    const hc: usize = 4;
    const rate_n: usize = 80;

    var ha = try Host.init(alloc, rnd, 1, in_dim, out_dim, rate_n);
    defer ha.deinit();
    var hb = try Host.init(alloc, rnd, 1, in_dim, out_dim, rate_n);
    defer hb.deinit();
    var hg = try Host.init(alloc, rnd, groups, in_dim, out_dim, rate_n);
    defer hg.deinit();

    // Stacked 2-segment bank (`[1, 512, 256 + 128]`).
    const sh_tr_h = try alloc.alloc(u16, (in_dim / 16) * (sh_out / 16) * rate_n);
    rnd.bytes(std.mem.sliceAsBytes(sh_tr_h));
    const sh_su_h = try alloc.alloc(u16, 2 * in_dim);
    const sh_sv_h = try alloc.alloc(u16, sh_out);
    for ([2][]u16{ sh_su_h, sh_sv_h }) |v| for (v) |*e| {
        const mag = std.math.exp2(rnd.float(f32) * 3 - 1.5);
        e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
    };
    const sh_tr = try host_side.made(mlx.mlx_array_new_data(sh_tr_h.ptr, &.{ 1, @intCast(in_dim / 16), @intCast(sh_out / 16), @intCast(rate_n) }, 4, .uint16));
    defer _ = mlx.mlx_array_free(sh_tr);
    const sh_su = try host_side.made(mlx.mlx_array_new_data(sh_su_h.ptr, &.{ 2, @intCast(in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(sh_su);
    const sh_sv = try host_side.made(mlx.mlx_array_new_data(sh_sv_h.ptr, &.{ 1, @intCast(sh_out) }, 2, .float16));
    defer _ = mlx.mlx_array_free(sh_sv);
    const sh: Shared = .{
        .p = .{ .trellis = sh_tr, .suh = sh_su, .svh = sh_sv },
        .cols = .{ 0, @intCast(seg0), @intCast(sh_out), 0, 0 },
        .count = 2,
    };

    const nw_h = try alloc.alloc(u16, seg0);
    for (nw_h) |*v| v.* = bf16Bits(0.5 + rnd.float(f32));
    const nw = try host_side.made(mlx.mlx_array_new_data(nw_h.ptr, &.{@intCast(seg0)}, 1, .bfloat16));
    defer _ = mlx.mlx_array_free(nw);
    var eps_v = [_]f32{1e-6};
    const eps = try host_side.made(mlx.mlx_array_new_data(&eps_v, &.{1}, 1, .float32));
    defer _ = mlx.mlx_array_free(eps);

    var freqs_h: [32]f32 = undefined;
    for (&freqs_h, 0..) |*f, i| f.* = 0.01 * @as(f32, @floatFromInt(i + 1));
    const freqs = try host_side.made(mlx.mlx_array_new_data(&freqs_h, &.{32}, 1, .float32));
    defer _ = mlx.mlx_array_free(freqs);

    const mode_i8: Opts = .{ .rows = .{ .exact = true, .wide = true, .i8_row32 = true } };
    const mode_bf: Opts = .{ .rows = .{ .exact = true, .wide = true, .i8_row32 = false } };

    for ([_]usize{ 17, 24, 32 }) |rows| {
        const gscope = try GemmScope.begin();
        defer gscope.end();
        const r_i: c_int = @intCast(rows);

        const xb = try alloc.alloc(u16, rows * in_dim);
        for (xb) |*b| b.* = bf16Bits((rnd.float(f32) * 2 - 1) * 2.0);
        const x = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ r_i, @intCast(in_dim) }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(x);

        // 1. linearSharedWith & linearSharedNormed (row-32 INT8) vs BF16 chunked parity + bit-exact q_norm fusion.
        var o_i8: [2]mlx.mlx_array = @splat(.{});
        defer for (o_i8) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        try linearSharedWith(es, x, sh, dec, &o_i8, mode_i8);
        var o_bf: [2]mlx.mlx_array = @splat(.{});
        defer for (o_bf) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        try linearSharedWith(es, x, sh, dec, &o_bf, mode_bf);
        var o_norm: [2]mlx.mlx_array = @splat(.{});
        defer for (o_norm) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        try t.expect(try linearSharedNormed(es, x, sh, dec, &o_norm, mode_i8, .{ .w = nw, .eps = eps, .cols = @intCast(seg0) }));
        var ref_norm0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_norm0);
        try mlx.check(mlx.mlx_fast_rms_norm(&ref_norm0, o_i8[0], nw, 1e-6, es));

        // 2. linearGroupedRows (row-32 INT8) vs linearGroupedWith + transpose (bit-identical).
        const xgb = try alloc.alloc(u16, groups * rows * in_dim);
        for (xgb) |*b| b.* = bf16Bits((rnd.float(f32) * 2 - 1) * 2.0);
        const xg = try host_side.made(mlx.mlx_array_new_data(xgb.ptr, &.{ @intCast(groups), r_i, @intCast(in_dim) }, 3, .bfloat16));
        defer _ = mlx.mlx_array_free(xg);
        const rm_got = (try linearGroupedRows(es, xg, hg.p, dec, mode_i8)).?;
        defer _ = mlx.mlx_array_free(rm_got);
        const g_ref = try linearGroupedWith(es, xg, hg.p, dec, mode_i8);
        defer _ = mlx.mlx_array_free(g_ref);
        var g_tr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g_tr);
        try mlx.check(mlx.mlx_transpose_axes(&g_tr, g_ref, &.{ 1, 0, 2 }, 3, es));
        var rm_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rm_ref);
        try mlx.check(mlx.mlx_reshape(&rm_ref, g_tr, &.{ r_i, @intCast(groups * out_dim) }, 2, es));

        // 3. linearExpanded (row-32 INT8) vs linearWith + host HC expand.
        const ex_h = try alloc.alloc(u16, rows * hc * out_dim);
        for (ex_h) |*v| v.* = bf16Bits((rnd.float(f32) * 2 - 1));
        const post_h = try alloc.alloc(f32, rows * hc);
        for (post_h) |*v| v.* = rnd.float(f32);
        const comb_h = try alloc.alloc(f32, rows * hc * hc);
        for (comb_h) |*v| v.* = rnd.float(f32) * 0.25;
        const ex_a = try host_side.made(mlx.mlx_array_new_data(ex_h.ptr, &.{ r_i, @intCast(hc), @intCast(out_dim) }, 3, .bfloat16));
        defer _ = mlx.mlx_array_free(ex_a);
        const post_a = try host_side.made(mlx.mlx_array_new_data(post_h.ptr, &.{ r_i, @intCast(hc) }, 2, .float32));
        defer _ = mlx.mlx_array_free(post_a);
        const comb_a = try host_side.made(mlx.mlx_array_new_data(comb_h.ptr, &.{ r_i, @intCast(hc), @intCast(hc) }, 3, .float32));
        defer _ = mlx.mlx_array_free(comb_a);
        const exp_got = (try linearExpanded(es, x, ha.p, dec, mode_i8, .{ .x = ex_a, .post = post_a, .comb = comb_a })).?;
        defer _ = mlx.mlx_array_free(exp_got);
        const base_a = try linearWith(es, x, ha.p, dec, mode_i8);
        defer _ = mlx.mlx_array_free(base_a);

        // 4. linearRope (row-32 INT8) vs linearWith + host tail RoPE.
        const pos_h = try alloc.alloc(i32, rows);
        for (pos_h, 0..) |*p, i| p.* = @intCast(i + 5);
        const pos_a = try host_side.made(mlx.mlx_array_new_data(pos_h.ptr, &.{r_i}, 1, .int32));
        defer _ = mlx.mlx_array_free(pos_a);
        const rope_got = (try linearRope(es, x, ha.p, dec, mode_i8, .{ .freqs = freqs, .pos = pos_a, .hd = 128, .rd = 64 })).?;
        defer _ = mlx.mlx_array_free(rope_got);

        // 5. linearPairSharedI8 vs 2x linearWith (bit-identical).
        const pair_got = (try linearPairSharedI8(es, x, ha.p, hb.p, dec, dec, mode_i8)).?;
        defer _ = mlx.mlx_array_free(pair_got[0]);
        defer _ = mlx.mlx_array_free(pair_got[1]);
        const base_b = try linearWith(es, x, hb.p, dec, mode_i8);
        defer _ = mlx.mlx_array_free(base_b);

        const ev = mlx.mlx_vector_array_new_data(&.{
            o_i8[0], o_i8[1], o_bf[0], o_bf[1], o_norm[0], o_norm[1],   ref_norm0,
            rm_got,  rm_ref,  exp_got, base_a,  rope_got,  pair_got[0], pair_got[1],
            base_b,
        }, 15);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        // Bit-exact: q_norm fusion, seg1 pass-through, grouped rowMajor, and pair prep deduplication.
        try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(ref_norm0) orelse return error.Unreadable)[0 .. rows * seg0], (mlx.mlx_array_data_bfloat16(o_norm[0]) orelse return error.Unreadable)[0 .. rows * seg0]);
        try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(o_i8[1]) orelse return error.Unreadable)[0 .. rows * seg1], (mlx.mlx_array_data_bfloat16(o_norm[1]) orelse return error.Unreadable)[0 .. rows * seg1]);
        try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(rm_ref) orelse return error.Unreadable)[0 .. rows * groups * out_dim], (mlx.mlx_array_data_bfloat16(rm_got) orelse return error.Unreadable)[0 .. rows * groups * out_dim]);
        try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(base_a) orelse return error.Unreadable)[0 .. rows * out_dim], (mlx.mlx_array_data_bfloat16(pair_got[0]) orelse return error.Unreadable)[0 .. rows * out_dim]);
        try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(base_b) orelse return error.Unreadable)[0 .. rows * out_dim], (mlx.mlx_array_data_bfloat16(pair_got[1]) orelse return error.Unreadable)[0 .. rows * out_dim]);

        // Segmented INT8 vs BF16 numerical parity.
        for ([_]struct { got: mlx.mlx_array, ref: mlx.mlx_array, w: usize }{
            .{ .got = o_i8[0], .ref = o_bf[0], .w = seg0 },
            .{ .got = o_i8[1], .ref = o_bf[1], .w = seg1 },
        }) |seg| {
            const g_u = (mlx.mlx_array_data_bfloat16(seg.got) orelse return error.Unreadable)[0 .. rows * seg.w];
            const r_u = (mlx.mlx_array_data_bfloat16(seg.ref) orelse return error.Unreadable)[0 .. rows * seg.w];
            var num: f64 = 0;
            var den: f64 = 0;
            for (g_u, r_u) |gu, ru| {
                const gf: f64 = @as(f32, @bitCast(@as(u32, gu) << 16));
                const rf: f64 = @as(f32, @bitCast(@as(u32, ru) << 16));
                num += (gf - rf) * (gf - rf);
                den += rf * rf;
            }
            try t.expect(den > 1.0);
            try t.expect(@sqrt(num / den) < 0.03);
        }

        // hcExpand numerical parity vs host reference over base_a.
        {
            const ba = (mlx.mlx_array_data_bfloat16(base_a) orelse return error.Unreadable)[0 .. rows * out_dim];
            const eg = (mlx.mlx_array_data_bfloat16(exp_got) orelse return error.Unreadable)[0 .. rows * hc * out_dim];
            var max_diff: f32 = 0;
            var max_abs: f32 = 0;
            for (0..rows) |r| {
                for (0..out_dim) |c| {
                    const yv: f32 = @bitCast(@as(u32, ba[r * out_dim + c]) << 16);
                    for (0..hc) |i| {
                        var acc: f32 = 0;
                        for (0..hc) |j| {
                            const sv: f32 = @bitCast(@as(u32, ex_h[(r * hc + j) * out_dim + c]) << 16);
                            acc = @mulAdd(f32, comb_h[(r * hc + j) * hc + i], sv, acc);
                        }
                        const want: f32 = @bitCast(@as(u32, bf16Bits(@mulAdd(f32, post_h[r * hc + i], yv, acc))) << 16);
                        const got: f32 = @bitCast(@as(u32, eg[(r * hc + i) * out_dim + c]) << 16);
                        max_abs = @max(max_abs, @abs(want));
                        max_diff = @max(max_diff, @abs(got - want));
                    }
                }
            }
            try t.expect(max_abs > 1e-2);
            try t.expect(max_diff < 2e-2 * @max(@as(f32, 1.0), max_abs));
        }

        // Tail RoPE numerical parity vs host cos/sin over base_a.
        {
            const ba = (mlx.mlx_array_data_bfloat16(base_a) orelse return error.Unreadable)[0 .. rows * out_dim];
            const rg = (mlx.mlx_array_data_bfloat16(rope_got) orelse return error.Unreadable)[0 .. rows * out_dim];
            var max_diff: f32 = 0;
            var max_abs: f32 = 0;
            for (0..rows) |r| {
                const pf: f32 = @floatFromInt(pos_h[r]);
                for (0..out_dim / 128) |h_i| {
                    const base = r * out_dim + h_i * 128;
                    for (0..64) |c| {
                        try t.expectEqual(ba[base + c], rg[base + c]);
                    }
                    var c: usize = 64;
                    while (c < 128) : (c += 2) {
                        const theta = pf * freqs_h[(c - 64) / 2];
                        const cs = @cos(theta);
                        const sn = @sin(theta);
                        const x1: f32 = @bitCast(@as(u32, ba[base + c]) << 16);
                        const x2: f32 = @bitCast(@as(u32, ba[base + c + 1]) << 16);
                        const e0 = x1 * cs - x2 * sn;
                        const e1 = x1 * sn + x2 * cs;
                        const g0: f32 = @bitCast(@as(u32, rg[base + c]) << 16);
                        const g1: f32 = @bitCast(@as(u32, rg[base + c + 1]) << 16);
                        max_abs = @max(max_abs, @max(@abs(e0), @abs(e1)));
                        max_diff = @max(max_diff, @max(@abs(g0 - e0), @abs(g1 - e1)));
                    }
                }
            }
            try t.expect(max_abs > 1e-2);
            try t.expect(max_diff < 2e-2 * @max(@as(f32, 1.0), max_abs));
        }
    }
}

test "exl3 linear: splitShared zeroes freed output handles on partial slice or reshape error" {
    const t = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    defer mlx.armLatchingFaultForTest(0);

    var buf: [512]u16 = @splat(0x3f80);
    const flat = try host_side.made(mlx.mlx_array_new_data(&buf, &.{512}, 1, .bfloat16));
    defer _ = mlx.mlx_array_free(flat);
    const sh: Shared = .{
        .p = undefined,
        .cols = .{ 0, 128, 256, 0, 0 },
        .count = 2,
    };

    var faults: usize = 0;
    var succeeded = false;
    for (1..16) |k| {
        var outs: [2]mlx.mlx_array = @splat(.{});
        defer for (outs) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const had = mlx.errorPending();
        mlx.armLatchingFaultForTest(@intCast(k));
        if (splitShared(s, flat, 2, sh, &outs)) |_| {
            mlx.armLatchingFaultForTest(0);
            try t.expect(outs[0].ctx != null);
            try t.expect(outs[1].ctx != null);
            succeeded = true;
            break;
        } else |err| {
            mlx.armLatchingFaultForTest(0);
            try t.expectEqual(error.MlxError, err);
            mlx.dropLatchedErrorUnless(had);
            try t.expect(outs[0].ctx == null);
            try t.expect(outs[1].ctx == null);
            faults += 1;
        }
    }
    try t.expect(succeeded);
    try t.expectEqual(@as(usize, 4), faults);
}

test "exl3 linear: decodeDenseI8 respects decoded_billed, weight cap, and row floor, falling back to zero-scratch on-the-fly INT8, and linearGroupedRows enters host_side on engine streams" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.int8PrefillActive()) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const es = mlx.engine.stream();
    const prev_df = kernels.dense_i8_fast_force;
    defer kernels.dense_i8_fast_force = prev_df;
    kernels.dense_i8_fast_force = true;
    const prev_arm = force_arm;
    defer force_arm = prev_arm;
    defer kernels.setDecodeParams(.mul1);
    defer @import("side_cache.zig").dropAll(1);

    const dec = exl3.Decode.tabled(.spec1, .w15);
    const in_dim: usize = 512;
    const out_dim: usize = 256;
    const weights: usize = in_dim * out_dim;
    const rows: usize = 40;
    const groups: usize = 2;

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x655f);
    const rnd = prng.random();

    // Build fixtures on the engine side, then exit the engine scope to also verify `linearGroupedRows` enters `host_side` itself.
    var h1: Host = undefined;
    var hg: Host = undefined;
    var x: mlx.mlx_array = .{};
    var xg: mlx.mlx_array = .{};
    var x_small: mlx.mlx_array = .{};
    {
        const scope = mlx.engine.enter(es);
        defer scope.end();
        h1 = try Host.init(alloc, rnd, 1, in_dim, out_dim, 64);
        hg = try Host.init(alloc, rnd, groups, in_dim, out_dim, 64);
        const xb = try alloc.alloc(u16, rows * in_dim);
        for (xb) |*v| v.* = bf16Bits((rnd.float(f32) * 2 - 1) * 1.5);
        x = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16));
        const xgb = try alloc.alloc(u16, groups * rows * in_dim);
        for (xgb) |*v| v.* = bf16Bits((rnd.float(f32) * 2 - 1) * 1.5);
        xg = try host_side.made(mlx.mlx_array_new_data(xgb.ptr, &.{ @intCast(groups), @intCast(rows), @intCast(in_dim) }, 3, .bfloat16));
        x_small = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ 16, @intCast(in_dim) }, 2, .bfloat16));
    }
    defer {
        const scope = mlx.engine.enter(es);
        defer scope.end();
        _ = mlx.mlx_array_free(x);
        _ = mlx.mlx_array_free(xg);
        _ = mlx.mlx_array_free(x_small);
        h1.deinit();
        hg.deinit();
    }

    // 1. Billed in-cap wide call takes decodeDenseI8 (`dense_i8_decode_calls` increments by 1).
    const c0 = kernels.dense_i8_decode_calls;
    const y_fast = try linearWith(es, x, h1.p, dec, .{ .decoded_billed = true, .decoded_max_weights = weights });
    defer {
        const sc = mlx.engine.enter(es);
        defer sc.end();
        _ = mlx.mlx_array_free(y_fast);
    }
    try t.expectEqual(c0 + 1, kernels.dense_i8_decode_calls);

    // 2. Unbilled (`decoded_billed = false`) MUST bypass decodeDenseI8 and match on-the-fly INT8.
    const c1 = kernels.dense_i8_decode_calls;
    const y_unbilled = try linearWith(es, x, h1.p, dec, .{ .decoded_billed = false, .decoded_max_weights = weights });
    defer {
        const sc = mlx.engine.enter(es);
        defer sc.end();
        _ = mlx.mlx_array_free(y_unbilled);
    }
    try t.expectEqual(c1, kernels.dense_i8_decode_calls);

    // 3. Oversized / lm_head-like (`weights > 2 * opts.decoded_max_weights`) MUST bypass decodeDenseI8 even when billed.
    const c2 = kernels.dense_i8_decode_calls;
    const y_overcap = try linearWith(es, x, h1.p, dec, .{ .decoded_billed = true, .decoded_max_weights = (weights / 2) - 1 });
    defer {
        const sc = mlx.engine.enter(es);
        defer sc.end();
        _ = mlx.mlx_array_free(y_overcap);
    }
    try t.expectEqual(c2, kernels.dense_i8_decode_calls);

    // 4. Small rows (`< DENSE_I8_FAST_MIN_ROWS`) forced to GEMM MUST bypass decodeDenseI8 even when billed.
    force_arm = .gemm;
    const c3 = kernels.dense_i8_decode_calls;
    const y_small = try linearWith(es, x_small, h1.p, dec, .{ .decoded_billed = true, .decoded_max_weights = weights });
    defer {
        const sc = mlx.engine.enter(es);
        defer sc.end();
        _ = mlx.mlx_array_free(y_small);
    }
    try t.expectEqual(c3, kernels.dense_i8_decode_calls);
    force_arm = null;

    // 5. `linearGroupedRows` bypasses when unbilled or over-cap, and succeeds WITHOUT an outer `mlx.engine.enter(es)` when billed & in-cap.
    try t.expect((try linearGroupedRows(es, xg, hg.p, dec, .{ .decoded_billed = false })) == null);
    try t.expect((try linearGroupedRows(es, xg, hg.p, dec, .{ .decoded_billed = true, .decoded_max_weights = (groups * weights / 2) - 1 })) == null);
    const c4 = kernels.dense_i8_decode_calls;
    const rm_got = (try linearGroupedRows(es, xg, hg.p, dec, .{ .decoded_billed = true, .decoded_max_weights = groups * weights })).?;
    defer {
        const sc = mlx.engine.enter(es);
        defer sc.end();
        _ = mlx.mlx_array_free(rm_got);
    }
    try t.expectEqual(c4 + 1, kernels.dense_i8_decode_calls);

    // 6. Verify bit-identical outputs between decode-once fused and zero-scratch on-the-fly INT8, and grouped row-major parity.
    {
        const sc = mlx.engine.enter(es);
        defer sc.end();
        const g_ref = try linearGroupedWith(es, xg, hg.p, dec, .{ .decoded_billed = false });
        defer _ = mlx.mlx_array_free(g_ref);
        var g_tr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g_tr);
        try mlx.check(mlx.mlx_transpose_axes(&g_tr, g_ref, &.{ 1, 0, 2 }, 3, es));
        var rm_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rm_ref);
        try mlx.check(mlx.mlx_reshape(&rm_ref, g_tr, &.{ @intCast(rows), @intCast(groups * out_dim) }, 2, es));

        const ev = mlx.mlx_vector_array_new_data(&.{ y_fast, y_unbilled, y_overcap, y_small, rm_got, rm_ref }, 6);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        const n1 = rows * out_dim;
        const fast_b = (mlx.mlx_array_data_bfloat16(y_fast) orelse return error.Unreadable)[0..n1];
        const unb_b = (mlx.mlx_array_data_bfloat16(y_unbilled) orelse return error.Unreadable)[0..n1];
        const ovc_b = (mlx.mlx_array_data_bfloat16(y_overcap) orelse return error.Unreadable)[0..n1];
        try t.expectEqualSlices(u16, unb_b, ovc_b);
        try t.expectEqualSlices(u16, unb_b, fast_b);

        const ng = groups * rows * out_dim;
        const rm_g = (mlx.mlx_array_data_bfloat16(rm_got) orelse return error.Unreadable)[0..ng];
        const rm_r = (mlx.mlx_array_data_bfloat16(rm_ref) orelse return error.Unreadable)[0..ng];
        try t.expectEqualSlices(u16, rm_r, rm_g);
    }
}

test "exl3 linear: decodeDense vectorized tile cast and scale match scalar reference bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(0xD3C0DE);
    const rnd = prng.random();
    const cases = [_]struct { in: usize, out: usize, n: u32, dec: exl3.Decode }{
        .{ .in = 128, .out = 128, .n = 48, .dec = .mcg },
        .{ .in = 128, .out = 256, .n = 40, .dec = exl3.Decode.tabled(.spec1, .w16) },
        .{ .in = 512, .out = 512, .n = 32, .dec = .{ .codebook = .pair1 } }, // exercises multi-thread path (>= 262,144)
    };
    for (cases) |c| {
        const words = try t.allocator.alloc(u16, (c.in / 16) * (c.out / 16) * c.n);
        defer t.allocator.free(words);
        for (words) |*w| w.* = rnd.int(u16);
        const suh = try t.allocator.alloc(u16, c.in);
        defer t.allocator.free(suh);
        const svh = try t.allocator.alloc(u16, c.out);
        defer t.allocator.free(svh);
        for (suh, 0..) |*s, i| s.* = if (i == 0) 0x8000 else exl3.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.01 + rnd.float(f32)));
        for (svh, 0..) |*s, i| s.* = if (i == 0) 0x8000 else exl3.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.1 + rnd.float(f32)));

        const got = try t.allocator.alloc(f32, c.in * c.out);
        defer t.allocator.free(got);
        try decodeDense(t.allocator, words, suh, svh, c.in, c.out, c.n, c.dec, got);

        const want = try t.allocator.alloc(f32, c.in * c.out);
        defer t.allocator.free(want);
        const ot = c.out / 16;
        var tile: [exl3.TILE_VALUES]u16 = undefined;
        for (0..c.in / 16) |tk| for (0..ot) |tn| {
            exl3.decodeTile(words[(tk * ot + tn) * c.n ..][0..c.n], .{ .n = c.n }, c.dec, &tile);
            for (0..16) |r| for (0..16) |col_i| {
                want[(tk * 16 + r) * c.out + tn * 16 + col_i] = exl3.f16BitsToF32(tile[r * 16 + col_i]);
            };
        };
        var col: [exl3.HAD_DIM]f32 = undefined;
        var b: usize = 0;
        while (b < c.in) : (b += exl3.HAD_DIM) {
            for (0..c.out) |j| {
                for (&col, 0..) |*v, i| v.* = want[(b + i) * c.out + j];
                exl3.hadamard128(&col);
                for (col, 0..) |v, i| want[(b + i) * c.out + j] = v;
            }
        }
        for (0..c.in) |i| {
            const row = want[i * c.out ..][0..c.out];
            var o: usize = 0;
            while (o < c.out) : (o += exl3.HAD_DIM) exl3.hadamard128(row[o..][0..exl3.HAD_DIM]);
            const su = exl3.f16BitsToF32(suh[i]);
            for (row, svh) |*v, sv| v.* *= su * exl3.f16BitsToF32(sv);
        }
        for (want, got) |w_v, g_v| try t.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
    }
}

test "exl3 linearGeo: pinned counted path hits for decode rows 1..3 and matches unpinned linearWith bit for bit" {
    const t = std.testing;
    if (!@hasDecl(mlx, "engine")) return;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer {
        kernels.setDecodeParams(.mul1);
        mlx.engine.enabled = was;
    }
    const es = mlx.engine.stream();

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xC0071ED);
    const rnd = prng.random();
    const dec = exl3.Decode.mul1;

    const scope = mlx.engine.enter(es);
    defer scope.end();

    const in_dim: usize = 512;
    const out_dim: usize = 512;
    const rate_n: usize = 48;
    var h = try Host.init(alloc, rnd, 1, in_dim, out_dim, rate_n);
    defer h.deinit();
    const geo = try Geo.init(h.p.trellis, null, .{ .exact = true });

    for ([_]usize{ 1, 2, 3 }) |rows| {
        const xb = try alloc.alloc(u16, rows * in_dim);
        for (xb) |*b| b.* = bf16Bits((rnd.float(f32) * 2 - 1) * 2.5);
        const x = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(x);

        inline for (.{ false, true }) |out_f32| {
            const opts: Opts = .{ .rows = .{ .exact = true, .out_f32 = out_f32 } };
            const hits0 = project_rows_dispatch.pinned_counted_hits;
            const y_pin = (try linearGeo(es, x, @intCast(rows), h.p, &geo, dec, opts)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(y_pin);
            const hits1 = project_rows_dispatch.pinned_counted_hits;
            if (geo.row(@intCast(rows)).?.counted.blocks > 0) {
                try t.expectEqual(hits0 + 1, hits1);
            }
            const y_ref = try linearWith(es, x, h.p, dec, opts);
            defer _ = mlx.mlx_array_free(y_ref);

            const ev = mlx.mlx_vector_array_new_data(&.{ y_pin, y_ref }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));

            const n = rows * out_dim;
            if (out_f32) {
                const a = (mlx.mlx_array_data_float32(y_pin) orelse return error.Unreadable)[0..n];
                const b = (mlx.mlx_array_data_float32(y_ref) orelse return error.Unreadable)[0..n];
                for (a, b) |av, bv| try t.expectEqual(@as(u32, @bitCast(bv)), @as(u32, @bitCast(av)));
            } else {
                const a = (mlx.mlx_array_data_bfloat16(y_pin) orelse return error.Unreadable)[0..n];
                const b = (mlx.mlx_array_data_bfloat16(y_ref) orelse return error.Unreadable)[0..n];
                try t.expectEqualSlices(u16, b, a);
            }
        }
    }
}

test "exl3 linear: trellisSliceBounds covers pack and tile_major views" {
    const t = std.testing;
    // Column slice in pack order (gate/up): [E=2, IT=32, OT_stride=24, packed=8], view ot_lo=8, ot=16.
    const p_col = try trellisSliceBounds(&.{ 2, 32, 24, 8 }, .{ .ot_lo = 8, .it = 32, .ot = 16 }, .pack);
    try t.expectEqual(@as(?[4]c_int, null), p_col.reshape_in);
    try t.expectEqualSlices(c_int, &.{ 0, 0, 8, 0 }, &p_col.start);
    try t.expectEqualSlices(c_int, &.{ 2, 32, 24, 8 }, &p_col.stop);
    try t.expectEqualSlices(c_int, &.{ 2, 32, 16, 8 }, &p_col.out_shape);

    // Input slice in pack order (down): [E=2, IT_stride=24, OT=32, packed=8], view it_lo=8, it=16.
    const p_in = try trellisSliceBounds(&.{ 2, 24, 32, 8 }, .{ .it_lo = 8, .it = 16, .ot = 32 }, .pack);
    try t.expectEqualSlices(c_int, &.{ 0, 8, 0, 0 }, &p_in.start);
    try t.expectEqualSlices(c_int, &.{ 2, 24, 32, 8 }, &p_in.stop);
    try t.expectEqualSlices(c_int, &.{ 2, 16, 32, 8 }, &p_in.out_shape);

    // Column slice in tile_major order: [E=2, OT_stride/2=12, IT=32, 2*packed=16].
    const tm_col = try trellisSliceBounds(&.{ 2, 32, 24, 8 }, .{ .ot_lo = 8, .it = 32, .ot = 16 }, .tile_major);
    try t.expectEqualSlices(c_int, &.{ 2, 12, 32, 16 }, &tm_col.reshape_in.?);
    try t.expectEqualSlices(c_int, &.{ 0, 4, 0, 0 }, &tm_col.start);
    try t.expectEqualSlices(c_int, &.{ 2, 12, 32, 16 }, &tm_col.stop);
    try t.expectEqualSlices(c_int, &.{ 2, 32, 16, 8 }, &tm_col.out_shape);

    // Input slice in tile_major order: [E=2, OT/2=16, IT_stride=24, 2*packed=16].
    const tm_in = try trellisSliceBounds(&.{ 2, 24, 32, 8 }, .{ .it_lo = 8, .it = 16, .ot = 32 }, .tile_major);
    try t.expectEqualSlices(c_int, &.{ 2, 16, 24, 16 }, &tm_in.reshape_in.?);
    try t.expectEqualSlices(c_int, &.{ 0, 0, 8, 0 }, &tm_in.start);
    try t.expectEqualSlices(c_int, &.{ 2, 16, 24, 16 }, &tm_in.stop);
    try t.expectEqualSlices(c_int, &.{ 2, 16, 32, 8 }, &tm_in.out_shape);

    // Out-of-bounds view rejected.
    try expectError(error.BadExl3Shape, trellisSliceBounds(&.{ 2, 32, 24, 8 }, .{ .ot_lo = 16, .it = 32, .ot = 16 }, .pack));
    // Odd outer tile count rejected in tile_major.
    try expectError(error.BadExl3Shape, trellisSliceBounds(&.{ 2, 32, 25, 8 }, .{ .ot_lo = 0, .it = 32, .ot = 16 }, .tile_major));
}
