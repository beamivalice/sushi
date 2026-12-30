//! Contract tests between `metallib_trellis.zig` and runtime `sushi_trellis` dispatch
//! (`project_rows.RowsLaunch`/`countedKernelFits`/`dynRowsFits`/`ropeKernelFits`/`columnVariant`
//! and `kernels.residentGemmVariant`). Separated from `metallib_trellis.zig` so `gen-metallib`
//! and `metallib_resolve.o` never depend on runtime `sushi_trellis`.
const std = @import("std");
const custom = @import("metallib_custom.zig");
const dense = @import("metallib_trellis_dense.zig");
const moe = @import("metallib_trellis_moe.zig");
const rg = @import("metallib_trellis_rg.zig");
const mt = @import("metallib_trellis.zig");
const trellis_mod = @import("sushi_trellis");
const format = trellis_mod.format;
const Dtype = custom.Dtype;
const KernelSpec = custom.KernelSpec;
const RuntimeInput = custom.RuntimeInput;
const RuntimeTarg = custom.RuntimeTarg;
const Resolved = custom.Resolved;
const resolve = mt.resolve;
const lowRegPairG2 = mt.lowRegPairG2;

fn buildRowsArgs(
    buf: *[24]RuntimeTarg,
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    n: c_int,
    g: trellis_mod.policy.RowsGeom,
    out_t: Dtype,
    fold: bool,
) []const RuntimeTarg {
    var k: usize = 0;
    buf[k] = .{ .name = "OutT", .value = .{ .dtype = out_t } };
    k += 1;
    buf[k] = .{ .name = "IDIM", .value = .{ .int = in_dim } };
    k += 1;
    buf[k] = .{ .name = "ODIM", .value = .{ .int = out_dim } };
    k += 1;
    buf[k] = .{ .name = "ROWS", .value = .{ .int = rows } };
    k += 1;
    buf[k] = .{ .name = "GROUPS", .value = .{ .int = groups } };
    k += 1;
    buf[k] = .{ .name = "TGRP", .value = .{ .int = g.tgrp } };
    k += 1;
    buf[k] = .{ .name = "KPH", .value = .{ .int = g.kph } };
    k += 1;
    buf[k] = .{ .name = "NSPLIT", .value = .{ .int = g.nsplit } };
    k += 1;
    buf[k] = .{ .name = "CHUNK", .value = .{ .int = g.chunk } };
    k += 1;
    buf[k] = .{ .name = "FOLD", .value = .{ .int = @intFromBool(fold) } };
    k += 1;
    buf[k] = .{ .name = "NHW", .value = .{ .int = n } };
    k += 1;
    if (g.nax) {
        buf[k] = .{ .name = "UNR", .value = .{ .int = g.unr } };
        k += 1;
        buf[k] = .{ .name = "R32", .value = .{ .int = @intFromBool(g.r32) } };
        k += 1;
        buf[k] = .{ .name = "SW", .value = .{ .int = @intFromBool(g.sw) } };
        k += 1;
    }
    buf[k] = .{ .name = "SB1", .value = .{ .int = out_dim } };
    k += 1;
    buf[k] = .{ .name = "SB2", .value = .{ .int = out_dim } };
    k += 1;
    buf[k] = .{ .name = "SB3", .value = .{ .int = out_dim } };
    k += 1;
    return buf[0..k];
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "exl3 metallib contract: default-ON NAX_ULTRA_K6_WIDE schedules resolve on M5 Ultra with =0 opt-out and non-Class.d unchanged" {
    const testing = std.testing;
    const pol = trellis_mod.policy;
    const dev = trellis_mod.device;

    const saved_k6 = if (std.c.getenv("SUSHI_TRELLIS_M5U_K6_TRUNK")) |p| try testing.allocator.dupeSentinel(u8, std.mem.span(p), 0) else null;
    defer if (saved_k6) |v| {
        _ = setenv("SUSHI_TRELLIS_M5U_K6_TRUNK", v.ptr, 1);
        testing.allocator.free(v);
    } else {
        _ = unsetenv("SUSHI_TRELLIS_M5U_K6_TRUNK");
    };
    const saved_opt = if (std.c.getenv("SUSHI_M5U_KERNEL_OPT")) |p| try testing.allocator.dupeSentinel(u8, std.mem.span(p), 0) else null;
    defer if (saved_opt) |v| {
        _ = setenv("SUSHI_M5U_KERNEL_OPT", v.ptr, 1);
        testing.allocator.free(v);
    } else {
        _ = unsetenv("SUSHI_M5U_KERNEL_OPT");
    };

    _ = unsetenv("SUSHI_TRELLIS_M5U_K6_TRUNK");
    _ = unsetenv("SUSHI_M5U_KERNEL_OPT");

    const prof_ultra = dev.Profile.from("applegpu_g17d", .{ .major = 26, .minor = 4 }, false);
    const prof_max = dev.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false);
    var name_buf: [128]u8 = undefined;
    var args_buf: [24]RuntimeTarg = undefined;
    var res: Resolved = .{};
    const ins = [_]RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "suh", .dtype = .float16 },
        .{ .name = "svh", .dtype = .float16 },
    };

    // Default-ON on matrix_g17 Class.d: every NAX_ULTRA_K6_WIDE shape resolves with its tuned (kph, nsplit).
    for (pol.NAX_ULTRA_K6_WIDE) |t| {
        for ([_]c_int{ 1, 2, 4, 5, 8, 9, 16 }) |rows| {
            const mode: pol.RowsMode = .{ .exact = true, .wide = true, .lm_head_nax = true };
            const g = pol.rowsGeometry(t.in_dim, t.out_dim, rows, t.groups, 96, mode, prof_ultra, null, null, .{});
            try testing.expect(g.nax);
            try testing.expectEqual(t.nsplit, g.nsplit);
            try testing.expectEqual(t.kph, g.kph);
            if (rows > pol.geomRowsMax(g)) continue;
            const fold = pol.rowsFolds(g);
            const kname = try std.fmt.bufPrint(&name_buf, "sushi_trellis_rows_nax_spec1_w15_t37f72431", .{});
            const y_dt: Dtype = if (fold) .bfloat16 else .float32;
            const targs = buildRowsArgs(&args_buf, t.in_dim, t.out_dim, rows, t.groups, 96, g, .bfloat16, fold);
            try testing.expect(resolve(kname, &ins, &.{y_dt}, targs, &res));
        }
    }

    // Non-Class.d (M5 Max g17s) stays off NAX_ULTRA_K6_WIDE and still resolves cleanly.
    const mode: pol.RowsMode = .{ .exact = true, .wide = true, .lm_head_nax = true };
    const lm_max = pol.rowsGeometry(5120, 64640, 5, 1, 96, mode, prof_max, null, null, .{});
    try testing.expect(lm_max.nax and lm_max.nsplit == 10 and !pol.rowsFolds(lm_max));
    const max_targs = buildRowsArgs(&args_buf, 5120, 64640, 5, 1, 96, lm_max, .bfloat16, false);
    try testing.expect(resolve("sushi_trellis_rows_nax_spec1_w15_t37f72431", &ins, &.{.float32}, max_targs, &res));

    // Explicit =0 opt-out (individual and umbrella) restores fallback schedules and resolves cleanly.
    for ([_][*:0]const u8{ "SUSHI_TRELLIS_M5U_K6_TRUNK", "SUSHI_M5U_KERNEL_OPT" }) |env_name| {
        _ = unsetenv("SUSHI_TRELLIS_M5U_K6_TRUNK");
        _ = unsetenv("SUSHI_M5U_KERNEL_OPT");
        _ = setenv(env_name, "0", 1);
        const lm_off = pol.rowsGeometry(5120, 64640, 5, 1, 96, mode, prof_ultra, null, null, .{});
        try testing.expect(lm_off.nax and lm_off.nsplit == 10 and !pol.rowsFolds(lm_off));
        const off_targs = buildRowsArgs(&args_buf, 5120, 64640, 5, 1, 96, lm_off, .bfloat16, false);
        try testing.expect(resolve("sushi_trellis_rows_nax_spec1_w15_t37f72431", &ins, &.{.float32}, off_targs, &res));
    }
}

test "exl3 metallib contract: rowsGeometry, countedKernelFits, dynRowsFits, and ropeFits resolve across profiles and codebooks" {
    const testing = std.testing;
    const pol = trellis_mod.policy;
    const dev = trellis_mod.device;
    const pr = trellis_mod.project_rows;
    const MlxDt = @TypeOf(@as(pr.RowsLaunch, undefined).out_dt);

    const toMlxDt = struct {
        fn f(dt: Dtype) MlxDt {
            return switch (dt) {
                .float16 => .float16,
                .bfloat16 => .bfloat16,
                .float32 => .float32,
                else => unreachable,
            };
        }
    }.f;

    const buildArgs = buildRowsArgs;

    const Shape = struct { in_dim: c_int, out_dim: c_int, groups: c_int, n: c_int };
    const extra_shapes = [_]Shape{
        .{ .in_dim = 2560, .out_dim = 1280, .groups = 1, .n = 80 },
        .{ .in_dim = 640, .out_dim = 2560, .groups = 1, .n = 80 },
        .{ .in_dim = 2048, .out_dim = 1024, .groups = 1, .n = 80 },
        .{ .in_dim = 512, .out_dim = 2048, .groups = 1, .n = 80 },
        .{ .in_dim = 128, .out_dim = 128, .groups = 1, .n = 64 },
        .{ .in_dim = 256, .out_dim = 256, .groups = 1, .n = 64 },
        .{ .in_dim = 5120, .out_dim = 129280, .groups = 1, .n = 96 },
        .{ .in_dim = 3072, .out_dim = 120832, .groups = 1, .n = 96 },
        // Grouped direct-BF16 counted banks (`[G, rows, in] -> [G, rows, out]`, e.g. a grouped output-LoRA `wo_a`).
        .{ .in_dim = 4096, .out_dim = 1024, .groups = 4, .n = 80 },
        .{ .in_dim = 4096, .out_dim = 1024, .groups = 2, .n = 80 },
        .{ .in_dim = 256, .out_dim = 256, .groups = 4, .n = 64 },
        // DS4.1 NAX_TUNED ultra_all K4/K6 schedules (`5120->1792`, `1280->32768`, `8192->5120`).
        .{ .in_dim = 5120, .out_dim = 1792, .groups = 1, .n = 64 },
        .{ .in_dim = 1280, .out_dim = 32768, .groups = 1, .n = 64 },
        .{ .in_dim = 8192, .out_dim = 5120, .groups = 1, .n = 64 },
        .{ .in_dim = 8192, .out_dim = 5120, .groups = 1, .n = 96 },
    };
    var shape_buf: [pol.NAX_TUNED.len + pol.NAX_ULTRA_K4.len + pol.NAX_ULTRA_K5.len + pol.NAX_ULTRA_K6.len + pol.NAX_ULTRA_K6_WIDE.len + pol.SIMD_TUNED.len + pol.SIMD_SCALAR_TUNED.len + extra_shapes.len]Shape = undefined;
    var n_shapes: usize = 0;
    for (pol.NAX_TUNED) |t| {
        shape_buf[n_shapes] = .{ .in_dim = t.in_dim, .out_dim = t.out_dim, .groups = t.groups, .n = 80 };
        n_shapes += 1;
    }
    for (pol.NAX_ULTRA_K4) |t| {
        shape_buf[n_shapes] = .{ .in_dim = t.in_dim, .out_dim = t.out_dim, .groups = t.groups, .n = 64 };
        n_shapes += 1;
    }
    for (pol.NAX_ULTRA_K5) |t| {
        shape_buf[n_shapes] = .{ .in_dim = t.in_dim, .out_dim = t.out_dim, .groups = t.groups, .n = 80 };
        n_shapes += 1;
    }
    for (pol.NAX_ULTRA_K6) |t| {
        shape_buf[n_shapes] = .{ .in_dim = t.in_dim, .out_dim = t.out_dim, .groups = t.groups, .n = 96 };
        n_shapes += 1;
    }
    for (pol.NAX_ULTRA_K6_WIDE) |t| {
        shape_buf[n_shapes] = .{ .in_dim = t.in_dim, .out_dim = t.out_dim, .groups = t.groups, .n = 96 };
        n_shapes += 1;
    }
    for (pol.SIMD_TUNED) |t| {
        shape_buf[n_shapes] = .{ .in_dim = t.in_dim, .out_dim = t.out_dim, .groups = t.groups, .n = 80 };
        n_shapes += 1;
    }
    for (pol.SIMD_SCALAR_TUNED) |t| {
        shape_buf[n_shapes] = .{ .in_dim = t.in_dim, .out_dim = t.out_dim, .groups = t.groups, .n = 96 };
        n_shapes += 1;
    }
    for (extra_shapes) |sh| {
        shape_buf[n_shapes] = sh;
        n_shapes += 1;
    }

    const ok_os: dev.Os = .{ .major = 26, .minor = 4 };
    const profiles = [_]dev.Profile{
        dev.Profile.from("applegpu_g17s", ok_os, false),
        dev.Profile.from("applegpu_g17d", ok_os, false),
        dev.Profile.from("applegpu_g16s", ok_os, false),
        dev.Profile.from("applegpu_g13c", ok_os, false),
    };
    const codecs = [_]struct { cb: format.Codebook, suffix: []const u8 }{
        .{ .cb = .spec1, .suffix = "spec1_w15_t37f72431" },
        .{ .cb = .pair1, .suffix = "pair1" },
    };
    const dt_pairs = [_]struct { in_dt: Dtype, out_dt: Dtype }{
        .{ .in_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .in_dt = .float16, .out_dt = .float16 },
        .{ .in_dt = .float32, .out_dt = .float32 },
        .{ .in_dt = .bfloat16, .out_dt = .float32 },
    };

    var name_buf: [128]u8 = undefined;
    var args_buf: [24]RuntimeTarg = undefined;
    var res: Resolved = .{};
    var grouped_counted: usize = 0;

    for (profiles) |prof| {
        for (shape_buf[0..n_shapes]) |sh| {
            for ([_]?bool{ null, false, true }) |smat_force| {
                for ([_]c_int{ 1, 2, 4, 5, 8, 9, 16 }) |rows| {
                    const mode: pol.RowsMode = .{ .exact = true, .wide = true, .lm_head_nax = rows > pol.PROJECT_ROWS_MAX };
                    const g = pol.rowsGeometry(sh.in_dim, sh.out_dim, rows, sh.groups, sh.n, mode, prof, null, null, .{ .smat_force = smat_force });
                    if (rows > pol.geomRowsMax(g)) continue;
                    const fold = pol.rowsFolds(g);
                    const arm_prefix: []const u8 = if (g.nax) "sushi_trellis_rows_nax" else if (g.smat) "sushi_trellis_rows_smat" else "sushi_trellis_rows";

                    // 1. Plain dense rows (scalar + pair1) across all (in_dt, out_dt) pairs, including folded out_f32 cast.
                    //    PAIR1 rates span 24..64 (`format.pair1Pair`), so resolve PAIR1 at `n = 64` using its own geometry.
                    for (codecs) |cd| {
                        const n_cd: c_int = if (cd.cb == .pair1 and format.pair1Pair(.{ .n = @intCast(sh.n) }) == null) 64 else sh.n;
                        const g_cd = if (n_cd == sh.n) g else pol.rowsGeometry(sh.in_dim, sh.out_dim, rows, sh.groups, n_cd, mode, prof, null, null, .{ .smat_force = smat_force });
                        if (rows > pol.geomRowsMax(g_cd)) continue;
                        const fold_cd = pol.rowsFolds(g_cd);
                        const pfx_cd: []const u8 = if (g_cd.nax) "sushi_trellis_rows_nax" else if (g_cd.smat) "sushi_trellis_rows_smat" else "sushi_trellis_rows";
                        const kname = try std.fmt.bufPrint(&name_buf, "{s}_{s}", .{ pfx_cd, cd.suffix });
                        for (dt_pairs) |dp| {
                            const x_dt = if (fold_cd and dp.in_dt != dp.out_dt) dp.out_dt else dp.in_dt;
                            const out_t = if (fold_cd) dp.out_dt else x_dt;
                            const y_dt: Dtype = if (fold_cd) dp.out_dt else .float32;
                            const ins = [_]RuntimeInput{
                                .{ .name = "x", .dtype = x_dt },
                                .{ .name = "trellis", .dtype = .uint16 },
                                .{ .name = "suh", .dtype = .float16 },
                                .{ .name = "svh", .dtype = .float16 },
                            };
                            const targs = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, sh.groups, n_cd, g_cd, out_t, fold_cd);
                            try testing.expect(resolve(kname, &ins, &.{y_dt}, targs, &res));
                        }
                    }

                    // 2. Through-bf16 launch (scalar) across rows=1..16 (including off-NAX SMAT rows 1..8).
                    {
                        const kname = try std.fmt.bufPrint(&name_buf, "{s}_thru_spec1_w15_t37f72431", .{arm_prefix});
                        const ins = [_]RuntimeInput{
                            .{ .name = "x", .dtype = .float32 },
                            .{ .name = "trellis", .dtype = .uint16 },
                            .{ .name = "suh", .dtype = .float16 },
                            .{ .name = "svh", .dtype = .float16 },
                        };
                        const targs = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, sh.groups, sh.n, g, .bfloat16, fold);
                        try testing.expect(resolve(kname, &ins, &.{.float32}, targs, &res));
                    }

                    // 3. Pending launch (scalar, groups==1) across rows=1..16 (including off-NAX SMAT rows 1..8).
                    if (sh.groups == 1) {
                        const kname = try std.fmt.bufPrint(&name_buf, "{s}_pend_spec1_w15_t37f72431", .{arm_prefix});
                        const pend_dts: []const Dtype = if (g.smat) &.{.bfloat16} else &.{ .bfloat16, .float16, .float32 };
                        for (pend_dts) |dt| {
                            const ins = [_]RuntimeInput{
                                .{ .name = "x", .dtype = .float32 },
                                .{ .name = "trellis", .dtype = .uint16 },
                                .{ .name = "suh", .dtype = .float16 },
                                .{ .name = "svh", .dtype = .float16 },
                                .{ .name = "xsvh", .dtype = .float16 },
                            };
                            const base_args = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, 1, sh.n, g, dt, fold);
                            var k = base_args.len;
                            args_buf[k] = .{ .name = "XSPLIT", .value = .{ .int = 4 } };
                            k += 1;
                            args_buf[k] = .{ .name = "XODIM", .value = .{ .int = sh.in_dim } };
                            k += 1;
                            args_buf[k] = .{ .name = "XT", .value = .{ .dtype = dt } };
                            k += 1;
                            const y_dt: Dtype = if (fold) dt else .float32;
                            try testing.expect(resolve(kname, &ins, &.{y_dt}, args_buf[0..k], &res));
                        }
                    }

                    // 4. Dynamic rows (`dynRowsFits` -> `rows_{nax,smat}_dyn_scalar`): every admitted case resolves,
                    //    while F32 input, folded BF16->F32, and `.pair1` are rejected.
                    for (codecs) |cd| {
                        for (dt_pairs) |dp| {
                            const l: pr.RowsLaunch = .{
                                .in_dim = sh.in_dim,
                                .out_dim = sh.out_dim,
                                .rows = rows,
                                .groups = sh.groups,
                                .n = @intCast(sh.n),
                                .in_dt = if (dp.in_dt == dp.out_dt) null else toMlxDt(dp.in_dt),
                                .out_dt = toMlxDt(dp.out_dt),
                            };
                            const fits = pr.dynRowsFits(l, g, cd.cb);
                            if (cd.cb == .pair1 or dp.in_dt == .float32 or (fold and dp.out_dt == .float32)) {
                                try testing.expect(!fits);
                            }
                            if (fits) {
                                const dcap: c_int = if (rows <= 8) 8 else pol.ROWS_NAX_BF16_MAX;
                                var dg = g;
                                dg.chunk = pol.rowsChunk(sh.in_dim, dcap, g.nsplit);
                                const kname = try std.fmt.bufPrint(&name_buf, "{s}_dyn_{s}", .{ arm_prefix, cd.suffix });
                                const ins = [_]RuntimeInput{
                                    .{ .name = "x", .dtype = dp.in_dt },
                                    .{ .name = "trellis", .dtype = .uint16 },
                                    .{ .name = "suh", .dtype = .float16 },
                                    .{ .name = "svh", .dtype = .float16 },
                                };
                                const out_t = if (fold) dp.out_dt else dp.in_dt;
                                const y_dt: Dtype = if (fold) dp.out_dt else .float32;
                                const targs = buildArgs(&args_buf, sh.in_dim, sh.out_dim, dcap, sh.groups, sh.n, dg, out_t, fold);
                                try testing.expect(resolve(kname, &ins, &.{y_dt}, targs, &res));
                            }
                        }
                    }

                    // 5. Counted launches (`countedKernelFits` -> `_thru_counted`, `_rms`, `_pair`): every admitted case resolves,
                    //    while SMAT thru/normed/pair, direct BF16 rows 5..8, NAX UNR=1, and `.pair1` are rejected; a grouped
                    //    bank (`groups > 1`) is admitted for direct BF16 `.stored` / `.f32_out` only and resolves at its `GROUPS`.
                    {
                        const CountedCase = struct { kind: pr.CountedKind, thru: bool, in_dt: Dtype, out_dt: Dtype };
                        const c_cases = [_]CountedCase{
                            .{ .kind = .thru, .thru = true, .in_dt = .float32, .out_dt = .float32 },
                            .{ .kind = .stored, .thru = true, .in_dt = .float32, .out_dt = .float32 },
                            .{ .kind = .normed, .thru = true, .in_dt = .float32, .out_dt = .float32 },
                            .{ .kind = .pair, .thru = true, .in_dt = .float32, .out_dt = .float32 },
                            .{ .kind = .stored, .thru = false, .in_dt = .bfloat16, .out_dt = .bfloat16 },
                            .{ .kind = .f32_out, .thru = false, .in_dt = .bfloat16, .out_dt = .float32 },
                        };
                        for (codecs) |cd| {
                            for (c_cases) |cc| {
                                const l: pr.RowsLaunch = .{
                                    .in_dim = sh.in_dim,
                                    .out_dim = sh.out_dim,
                                    .rows = rows,
                                    .groups = sh.groups,
                                    .n = @intCast(sh.n),
                                    .in_dt = if (cc.in_dt == cc.out_dt) null else toMlxDt(cc.in_dt),
                                    .out_dt = toMlxDt(cc.out_dt),
                                    .thru = cc.thru,
                                };
                                const fits = pr.countedKernelFits(l, g, cc.kind, cd.cb);
                                if (cd.cb == .pair1) try testing.expect(!fits);
                                if (g.smat and cc.thru) try testing.expect(!fits);
                                if (sh.groups != 1 and cc.thru) try testing.expect(!fits);
                                if (!cc.thru and rows > pr.COUNTED_BF16_ROWS_MAX) try testing.expect(!fits);
                                if (g.nax) {
                                    var g_u1 = g;
                                    g_u1.unr = 1;
                                    try testing.expect(!pr.countedKernelFits(l, g_u1, cc.kind, cd.cb));
                                }
                                if (fits) {
                                    if (sh.groups != 1) grouped_counted += 1;
                                    const out_t: Dtype = if (cc.thru) .bfloat16 else cc.out_dt;
                                    const fin_dt: Dtype = if (cc.kind == .stored) .bfloat16 else .float32;
                                    const outs = [_]Dtype{ .float32, fin_dt, .uint32 };
                                    switch (cc.kind) {
                                        .thru, .stored, .f32_out => {
                                            const kname = try std.fmt.bufPrint(&name_buf, "{s}_thru_counted_{s}", .{ arm_prefix, cd.suffix });
                                            const ins = [_]RuntimeInput{
                                                .{ .name = "x", .dtype = cc.in_dt },
                                                .{ .name = "trellis", .dtype = .uint16 },
                                                .{ .name = "suh", .dtype = .float16 },
                                                .{ .name = "svh", .dtype = .float16 },
                                            };
                                            const targs = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, sh.groups, sh.n, g, out_t, false);
                                            try testing.expect(resolve(kname, &ins, &outs, targs, &res));
                                        },
                                        .normed => {
                                            const kname = try std.fmt.bufPrint(&name_buf, "{s}_thru_counted_rms_{s}", .{ arm_prefix, cd.suffix });
                                            const ins = [_]RuntimeInput{
                                                .{ .name = "x", .dtype = .float32 },
                                                .{ .name = "trellis", .dtype = .uint16 },
                                                .{ .name = "suh", .dtype = .float16 },
                                                .{ .name = "svh", .dtype = .float16 },
                                                .{ .name = "w", .dtype = .bfloat16 },
                                                .{ .name = "eps", .dtype = .float32 },
                                            };
                                            const targs = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, 1, sh.n, g, out_t, false);
                                            try testing.expect(resolve(kname, &ins, &outs, targs, &res));
                                        },
                                        .pair => {
                                            const kname = try std.fmt.bufPrint(&name_buf, "{s}_thru_counted_pair_{s}", .{ arm_prefix, cd.suffix });
                                            const ins = [_]RuntimeInput{
                                                .{ .name = "x", .dtype = .float32 },
                                                .{ .name = "trellis", .dtype = .uint16 },
                                                .{ .name = "suh", .dtype = .float16 },
                                                .{ .name = "svh", .dtype = .float16 },
                                                .{ .name = "trellis2", .dtype = .uint16 },
                                                .{ .name = "suh2", .dtype = .float16 },
                                                .{ .name = "svh2", .dtype = .float16 },
                                            };
                                            const targs = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, 2, sh.n, g, out_t, false);
                                            try testing.expect(resolve(kname, &ins, &outs, targs, &res));
                                        },
                                    }
                                }
                            }
                        }
                    }

                    // 6. Folded NAX tail-RoPE (`ropeKernelFits` -> `rows_nax_rope_{scalar,pair1}`) across all dtypes.
                    if (fold and g.nax and sh.groups == 1) {
                        for (codecs) |cd| {
                            const n_cd: c_int = if (cd.cb == .pair1 and format.pair1Pair(.{ .n = @intCast(sh.n) }) == null) 64 else sh.n;
                            const g_cd = if (n_cd == sh.n) g else pol.rowsGeometry(sh.in_dim, sh.out_dim, rows, 1, n_cd, mode, prof, null, null, .{ .smat_force = smat_force });
                            if (!pol.rowsFolds(g_cd) or !g_cd.nax) continue;
                            const kname = try std.fmt.bufPrint(&name_buf, "sushi_trellis_rows_nax_rope_{s}", .{cd.suffix});
                            for ([_]Dtype{ .bfloat16, .float16, .float32 }) |dt| {
                                const l_rp: pr.RowsLaunch = .{
                                    .in_dim = sh.in_dim,
                                    .out_dim = sh.out_dim,
                                    .rows = rows,
                                    .groups = 1,
                                    .n = @intCast(n_cd),
                                    .out_dt = toMlxDt(dt),
                                };
                                try testing.expect(pr.ropeKernelFits(l_rp, g_cd, cd.cb));
                                // Folded RoPE rejects mismatched input/output dtype and (pair1 + unr=1).
                                var l_mismatch = l_rp;
                                l_mismatch.in_dt = if (dt == .bfloat16) .float32 else .bfloat16;
                                try testing.expect(!pr.ropeKernelFits(l_mismatch, g_cd, cd.cb));
                                if (cd.cb == .pair1) {
                                    var g_u1 = g_cd;
                                    g_u1.unr = 1;
                                    try testing.expect(!pr.ropeKernelFits(l_rp, g_u1, .pair1));
                                }
                                const ins = [_]RuntimeInput{
                                    .{ .name = "x", .dtype = dt },
                                    .{ .name = "trellis", .dtype = .uint16 },
                                    .{ .name = "suh", .dtype = .float16 },
                                    .{ .name = "svh", .dtype = .float16 },
                                    .{ .name = "freqs", .dtype = .float32 },
                                    .{ .name = "pos", .dtype = .int32 },
                                };
                                const base_args = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, 1, n_cd, g_cd, dt, true);
                                var k = base_args.len;
                                args_buf[k] = .{ .name = "HD", .value = .{ .int = 128 } };
                                k += 1;
                                args_buf[k] = .{ .name = "RD", .value = .{ .int = 64 } };
                                k += 1;
                                var base_res: Resolved = .{};
                                try testing.expect(resolve(kname, &ins, &.{dt}, args_buf[0..k], &base_res));
                                var col_name_buf: [96]u8 = undefined;
                                const col_kname = try std.fmt.bufPrint(&col_name_buf, "sushi_trellis_rows_nax_rope_columns_{s}", .{cd.suffix});
                                // Column variant requires both OT_STRIDE and OT_LO.
                                try testing.expect(!resolve(col_kname, &ins, &.{dt}, args_buf[0..k], &res));
                                const ot = @divExact(sh.out_dim, 16);
                                args_buf[k] = .{ .name = "OT_STRIDE", .value = .{ .int = ot * 4 } };
                                k += 1;
                                try testing.expect(!resolve(col_kname, &ins, &.{dt}, args_buf[0..k], &res));
                                args_buf[k] = .{ .name = "OT_LO", .value = .{ .int = 0 } };
                                k += 1;
                                var col0_res: Resolved = .{};
                                try testing.expect(resolve(col_kname, &ins, &.{dt}, args_buf[0..k], &col0_res));
                                try testing.expectEqualStrings(base_res.fnName(), col0_res.fnName());
                                try testing.expect(!std.mem.eql(u8, base_res.hashKey(), col0_res.hashKey()));
                                args_buf[k - 1] = .{ .name = "OT_LO", .value = .{ .int = ot } };
                                try testing.expect(resolve(col_kname, &ins, &.{dt}, args_buf[0..k], &res));
                                try testing.expectEqualStrings(base_res.fnName(), res.fnName());
                                try testing.expect(!std.mem.eql(u8, base_res.hashKey(), res.hashKey()));
                                try testing.expect(!std.mem.eql(u8, col0_res.hashKey(), res.hashKey()));
                                // Out-of-bounds OT_LO (> OT_STRIDE - ODIM/16) must be rejected by fc_filter.
                                args_buf[k - 1] = .{ .name = "OT_LO", .value = .{ .int = ot * 3 + 1 } };
                                try testing.expect(!resolve(col_kname, &ins, &.{dt}, args_buf[0..k], &res));
                                // Defensive guard: column-sliced rope rejects non-folded SMAT geometry.
                                var l_col = l_rp;
                                l_col.ot_stride = ot * 4;
                                l_col.ot_lo = ot;
                                const g_smat_rope: pol.RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 2, .chunk = 256, .smat = true };
                                try testing.expect(!pr.ropeKernelFits(l_col, g_smat_rope, cd.cb));
                            }
                        }
                    }
                }
            }
        }
    }

    // Synthetic invalid-shape edge guards for `countedKernelFits` (`out_dim <= 0`, non-32-aligned `chunk`).
    try testing.expect(grouped_counted > 0);
    const g_smat_ok: pol.RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 5, .chunk = 512, .smat = true };
    const l_bf_ok: pr.RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = 2, .groups = 1, .n = 80, .out_dt = .bfloat16 };
    try testing.expect(pr.countedKernelFits(l_bf_ok, g_smat_ok, .stored, .spec1));
    var l_bad_odim = l_bf_ok;
    l_bad_odim.out_dim = 0;
    try testing.expect(!pr.countedKernelFits(l_bad_odim, g_smat_ok, .stored, .spec1));
    var g_bad_chunk = g_smat_ok;
    g_bad_chunk.chunk = 16;
    try testing.expect(!pr.countedKernelFits(l_bf_ok, g_bad_chunk, .stored, .spec1));
    // Grouped banks: direct BF16 `.stored` / `.f32_out` admitted at `groups = 4`; F32 through and `groups < 1` rejected.
    var l_grp = l_bf_ok;
    l_grp.groups = 4;
    try testing.expect(pr.countedKernelFits(l_grp, g_smat_ok, .stored, .spec1));
    var l_grp_f32 = l_grp;
    l_grp_f32.in_dt = .bfloat16;
    l_grp_f32.out_dt = .float32;
    try testing.expect(pr.countedKernelFits(l_grp_f32, g_smat_ok, .f32_out, .spec1));
    const g_simd_ok: pol.RowsGeom = .{ .tgrp = 2, .kph = 4, .nsplit = 5, .chunk = 512 };
    const l_grp_thru: pr.RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = 2, .groups = 4, .n = 80, .out_dt = .float32, .thru = true };
    try testing.expect(!pr.countedKernelFits(l_grp_thru, g_simd_ok, .thru, .spec1));
    var l_grp_thru1 = l_grp_thru;
    l_grp_thru1.groups = 1;
    try testing.expect(pr.countedKernelFits(l_grp_thru1, g_simd_ok, .thru, .spec1));
    const g_simd42_ok: pol.RowsGeom = .{ .tgrp = 4, .kph = 2, .nsplit = 8, .chunk = 512 };
    const l_q4_bf: pr.RowsLaunch = .{ .in_dim = 4096, .out_dim = 2048, .rows = 2, .groups = 1, .n = 96, .out_dt = .bfloat16 };
    const l_q4_thru: pr.RowsLaunch = .{ .in_dim = 4096, .out_dim = 2048, .rows = 2, .groups = 1, .n = 96, .out_dt = .float32, .thru = true };
    try testing.expect(pr.countedKernelFits(l_q4_bf, g_simd42_ok, .stored, .spec1));
    var l_q4_f32 = l_q4_bf;
    l_q4_f32.in_dt = .bfloat16;
    l_q4_f32.out_dt = .float32;
    try testing.expect(pr.countedKernelFits(l_q4_f32, g_simd42_ok, .f32_out, .spec1));
    try testing.expect(pr.countedKernelFits(l_q4_thru, g_simd42_ok, .thru, .spec1));
    try testing.expect(pr.countedKernelFits(l_q4_thru, g_simd42_ok, .normed, .spec1));
    try testing.expect(pr.countedKernelFits(l_q4_thru, g_simd42_ok, .pair, .spec1));
    try testing.expect(!pr.countedKernelFits(l_q4_bf, .{ .tgrp = 4, .kph = 4, .nsplit = 8, .chunk = 512 }, .stored, .spec1));
    try testing.expect(!pr.countedKernelFits(l_q4_bf, .{ .tgrp = 2, .kph = 2, .nsplit = 8, .chunk = 512 }, .stored, .spec1));
    try testing.expect(!pr.countedKernelFits(l_q4_bf, .{ .tgrp = 4, .kph = 2, .nsplit = 1, .chunk = 2048 }, .stored, .spec1));
    var l_grp0 = l_grp;
    l_grp0.groups = 0;
    try testing.expect(!pr.countedKernelFits(l_grp0, g_smat_ok, .stored, .spec1));
}

test "adaptive dispatch keeps kernel handles distinct for every resident program" {
    try std.testing.expect(@intFromPtr(trellis_mod.project_rows.columnVariant(false).slots) != @intFromPtr(trellis_mod.project_rows.columnVariant(true).slots));
    var slots: [4]usize = undefined;
    inline for (.{ false, true }, 0..) |a, i| inline for (.{ false, true }, 0..) |b, j| {
        const v = trellis_mod.kernels.residentGemmVariant(a, b);
        const pos = i * 2 + j;
        slots[pos] = @intFromPtr(v.slots);
        try std.testing.expect(std.mem.indexOfScalar(usize, slots[0..pos], slots[pos]) == null);
    };
}

/// Resolve the runtime spelling against every IO/compile-time tuple emitted for
/// this program. ROW_CAP is synthesized by the resolver from the actual ROWS.
const AdaptiveDispatchCheck = struct {
    runtime: []const u8,

    fn pickFcDtype(spec: *const KernelSpec, pname: []const u8, prefer_f32: bool) Dtype {
        for (spec.params) |p| {
            if (!std.mem.eql(u8, p.name, pname)) continue;
            if (prefer_f32) {
                for (p.dtypes) |d| if (d == .float32) return .float32;
            }
            for (p.dtypes) |d| if (d == .bfloat16) return .bfloat16;
            if (p.dtypes.len > 0) return p.dtypes[0];
        }
        return .bfloat16;
    }

    fn tuple(self: AdaptiveDispatchCheck, spec: *const KernelSpec, vals: []const custom.CtVal, in: []const Dtype, out: []const Dtype, emitted: []const u8) !void {
        var inputs: [custom.max_inputs]RuntimeInput = undefined;
        for (in, spec.inputs, 0..) |dt, slot, i| {
            const rt_dt: Dtype = if (dt == .uint8 and slot.ty == .param)
                pickFcDtype(spec, slot.ty.param, false)
            else
                dt;
            inputs[i] = .{ .name = slot.name, .dtype = rt_dt, .scalar = slot.scalar };
        }
        var outs: [custom.max_outputs]Dtype = undefined;
        for (out, spec.outputs, 0..) |dt, slot, i| {
            outs[i] = if (dt == .uint8 and slot.ty == .param)
                pickFcDtype(spec, slot.ty.param, std.mem.eql(u8, slot.ty.param, "Y"))
            else
                dt;
        }
        var args: [64]RuntimeTarg = undefined;
        var len: usize = 0;
        var vi: usize = 0;
        var rows: i32 = 1;
        for (spec.params) |p| {
            if (p.kind.isVariant()) {
                const v = vals[vi];
                vi += 1;
                if (std.mem.eql(u8, p.name, "ROW_CAP")) {
                    rows = v.int;
                    continue;
                }
                if (p.kind == .io_dtype) continue;
                args[len] = .{ .name = p.name, .value = v };
            } else if (p.kind == .fc_io_dtype) {
                continue;
            } else if (p.kind == .fc_dtype) {
                args[len] = .{ .name = p.name, .value = .{ .dtype = pickFcDtype(spec, p.name, false) } };
            } else {
                const key = if (std.mem.startsWith(u8, p.name, "S_")) p.name[2..] else p.name;
                const fixture = std.StaticStringMap(i32).initComptime(.{
                    .{ "NHW", 64 },       .{ "IDIM", 256 },     .{ "ODIM", 256 }, .{ "CHUNK", 256 },
                    .{ "SB1", 256 },      .{ "SB2", 256 },      .{ "SB3", 256 },  .{ "NSPLIT", 2 },
                    .{ "OT_STRIDE", 32 }, .{ "IT_STRIDE", 32 }, .{ "OT_LO", 8 },  .{ "IT_LO", 0 },
                    .{ "FOLD", 0 },
                });
                const int: i32 = if (std.mem.eql(u8, key, "ROWS"))
                    rows
                else if (std.mem.eql(u8, key, "TGRP")) blk: {
                    const wide = rows == 1 and spec.nax and std.mem.startsWith(u8, spec.name, "sushi_trellis_rows");
                    break :blk if (wide) 8 else 4;
                } else fixture.get(key) orelse if (p.ints.len > 0) p.ints[0] else 1;
                args[len] = .{ .name = p.name, .value = .{ .int = int } };
            }
            len += 1;
        }
        var resolved: Resolved = .{};
        if (!resolve(self.runtime, inputs[0..in.len], outs[0..out.len], args[0..len], &resolved)) {
            std.debug.print("unresolved {s}, emitted function {s}\n", .{ self.runtime, emitted });
            return error.UnresolvedAdaptiveKernel;
        }
        try std.testing.expectEqualStrings(emitted, resolved.fnName());
    }

    fn check(spec_name: []const u8, runtime: []const u8) !void {
        for ([_][]const KernelSpec{ &dense.rows_simd_specs, &dense.rows_nax_specs, &dense.gemm_nax_specs, &rg.rg_simd_specs, &rg.fz_simd_specs, &rg.fz_nax_specs, &moe.static_simd_specs }) |specs| {
            for (specs) |*spec| if (std.mem.eql(u8, spec.name, spec_name)) {
                return custom.visitSpec(spec, AdaptiveDispatchCheck{ .runtime = runtime }, tuple);
            };
        }
        return error.MissingAdaptiveKernelSpec;
    }
};

test "adaptive runtime names resolve to their emitted metallib signatures" {
    @setEvalBranchQuota(200000);
    const check = AdaptiveDispatchCheck.check;
    inline for (.{ "", "_spec1_w15_t37f72431", "_pair1" }) |codec| {
        inline for (.{ false, true }) |nax| {
            const spec_base = if (nax) "sushi_trellis_rows_nax" else "sushi_trellis_rows";
            const rt_base = comptime trellis_mod.project_rows.columnVariant(nax).name;
            try check(spec_base, rt_base ++ codec);
        }
        inline for (.{ false, true }) |i8_act| inline for (.{ false, true }) |pm| {
            const spec_base = "sushi_trellis_k4_gemm_nax" ++ (if (i8_act) "_i8" else "") ++ (if (pm) "_tm" else "");
            const rt_base = comptime trellis_mod.kernels.residentGemmVariant(i8_act, pm).name;
            try check(spec_base, rt_base ++ codec);
        };
        inline for (.{
            .{ "sushi_trellis_rows_nax_rope", "sushi_trellis_rows_nax_rope_columns" },
            .{ "sushi_trellis_dense_row32_i8", "sushi_trellis_dense_row32_i8_columns" },
            .{ "sushi_trellis_dense_nax_i8", "sushi_trellis_dense_nax_i8_columns" },
            .{ "sushi_trellis_trunk_dense_nax", "sushi_trellis_trunk_columns_nax" },
        }) |pair|
            try check(pair[0], pair[1] ++ codec);
    }
    inline for (.{ "mid_swiglu", "mid_swiglu_i8", "fz_prefill_mid", "fz_prefill_mid_i8", "fz_prefill_mid_shared_i8" }) |arm| {
        try check("sushi_trellis_" ++ arm, "sushi_trellis_" ++ arm ++ "_resident");
    }
    try check("sushi_trellis_rg_mid", "sushi_trellis_rg_mid_clamp6_resident");
    inline for (.{ "", "_snax" }) |snax| {
        try check("sushi_trellis_fz_mid" ++ snax, "sushi_trellis_fz_mid_spec1_w15_t37f72431_sspec1_w15_n64_t37f72431_clamp6" ++ snax ++ "_resident");
    }
    inline for (.{ false, true }) |pair1| {
        const cb = if (pair1) "pair1_w16" else "spec1_w15";
        const digest = if (pair1) "" else "_t37f72431";
        inline for (.{ "pair", "down" }) |stage| {
            const rate = if (comptime std.mem.eql(u8, stage, "pair")) "_64x64" else "_64x0";
            inline for (.{ "", "_tm" }) |order| {
                inline for (.{ "", "_prepared" }) |prepared| inline for (.{ "", "_g2", "_g4" }) |group| {
                    if (prepared.len > 0 or group.len == 0) {
                        const base = "sushi_trellis_rg_" ++ stage ++ prepared;
                        const lr = comptime std.mem.eql(u8, stage, "pair") and std.mem.eql(u8, prepared, "_prepared") and std.mem.eql(u8, group, "_g2");
                        const lr_s: []const u8 = if (lr and lowRegPairG2()) "_lr" else "";
                        const spec = if (lr and lowRegPairG2()) base ++ group ++ "_lr" else base ++ group;
                        try check(spec, base ++ "_" ++ cb ++ group ++ digest ++ rate ++ order ++ "_resident");
                        if (lr_s.len > 0) try check(spec, base ++ "_" ++ cb ++ group ++ digest ++ rate ++ "_lr" ++ order ++ "_resident");
                    }
                };
                inline for (.{ "", "_snax" }) |snax| inline for (.{ "", "_g2", "_g4" }) |group| {
                    if (comptime snax.len == 0 and std.mem.eql(u8, group, "_g4")) continue;
                    const base = "sushi_trellis_fz_" ++ stage;
                    const lr = comptime std.mem.eql(u8, stage, "pair") and snax.len == 0 and std.mem.eql(u8, group, "_g2");
                    const spec = if (lr and lowRegPairG2()) base ++ group ++ "_lr" else base ++ group ++ snax;
                    const g_s = if (group.len == 0) "_g0" else group;
                    try check(spec, base ++ "_" ++ cb ++ digest ++ "_sspec1_w15_n64_t37f72431" ++ rate ++ g_s ++ snax ++ order ++ "_resident");
                    if (lr and lowRegPairG2()) try check(spec, base ++ "_" ++ cb ++ digest ++ "_sspec1_w15_n64_t37f72431" ++ rate ++ g_s ++ "_lr" ++ order ++ "_resident");
                };
            }
        }
    }
}
