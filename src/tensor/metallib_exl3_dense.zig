//! EXL3 dense / trunk / multi-row metallib compilation units:
//!   - `exl3_rows_simd`: `project_rows` SIMD kernels + all 7 `rows_finish*` kernels
//!   - `exl3_gemm_nax`:  NAX prefill GEMMs (`gemm_nax[_tm|_ref|_i8]`, `trunk_dense_nax[_i8]`, `prefill_grid_transpose`)
//!   - `exl3_rows_nax`:  `project_rows` NAX kernels (`rows_nax`, `_dyn`, `_pend`, `_thru`, `_thru_counted*`)
const std = @import("std");
const custom = @import("metallib_custom.zig");
const common = @import("metallib_exl3_common.zig");
const exl3_mod = @import("sushi_exl3");
const src_f16 = exl3_mod.kernels_source_f16;
const src_i8 = exl3_mod.kernels_source_i8;
const project_rows = exl3_mod.project_rows;
const trunk_gemm = exl3_mod.trunk_gemm;
const prefill_grid = exl3_mod.prefill_grid;
const KernelSpec = custom.KernelSpec;
const InputSlot = custom.InputSlot;
const CtVal = custom.CtVal;

fn srcRows(comptime raw: []const u8, comptime kind: common.RowsSourceKind, comptime is_counted: bool) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            var tr = try common.transformRowsSource(a, raw, kind, is_counted);
            if (std.mem.eql(u8, raw, project_rows.ROWS_NAX_SOURCE) or
                std.mem.eql(u8, raw, project_rows.ROWS_NAX_PEND_SOURCE))
            {
                tr = try common.replaceOnceAlloc(a, tr, "constexpr uint SGS = 4u * uint(KPH);", "constexpr uint COL_GROUPS = ROW_CAP == 1 ? 8u : 4u;\nconstexpr uint SGS = COL_GROUPS * uint(KPH);");
                tr = try common.replaceOnceAlloc(a, tr, "constexpr uint TGT = 8u;", "constexpr uint TGT = 2u * COL_GROUPS;");
                tr = try common.replaceOnceAlloc(a, tr, "const uint col0 = sg & 3u;", "const uint col0 = sg % COL_GROUPS;");
                tr = try common.replaceOnceAlloc(a, tr, "const uint kslice = sg >> 2u;", "const uint kslice = sg / COL_GROUPS;");
                tr = try common.replaceOnceAlloc(a, tr, "threadgroup float tgm[PREP_F > PART_F ? PREP_F : PART_F];", std.fmt.comptimePrint("threadgroup float tgm[ROW_CAP == 1 ? {d}u : (PREP_F > PART_F ? PREP_F : PART_F)];", .{@divExact(project_rows.NAX_WIDE_CHUNK, 2)}));
                tr = try common.replaceOnceAlloc(a, tr, "const uint nb = (c1 - c0) / 8u;\n  threadgroup_barrier(mem_flags::mem_threadgroup);", "const uint nb = (c1 - c0) / 8u;\n  if (ROW_CAP != 1 || c0 != tk0) threadgroup_barrier(mem_flags::mem_threadgroup);");
                tr = try common.replaceOnceAlloc(a, tr, "threadgroup_barrier(mem_flags::mem_threadgroup);\nfor (uint h", "if constexpr (ROW_CAP != 1) threadgroup_barrier(mem_flags::mem_threadgroup);\nfor (uint h");
            }
            return common.fcSingleRateNhw(a, tr);
        }
    }.f;
}

pub const rows_finish_specs = [_]KernelSpec{
    .{
        .name = "sushi_exl3_rows_finish",
        .header = project_rows.ROWS_HELPERS,
        .source = project_rows.ROWS_FINISH_SOURCE,
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("SB1"), common.fcInt("SB2"), common.fcInt("SB3") },
    },
    .{
        .name = "sushi_exl3_rows_finish_thru",
        .header = project_rows.ROWS_HELPERS,
        .source = project_rows.ROWS_FINISH_THRU_SOURCE,
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)) },
        .outputs = &.{common.outSlot("y", common.fix(.float32))},
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("SB1"), common.fcInt("SB2"), common.fcInt("SB3") },
    },
    .{
        .name = "sushi_exl3_rows_finish_dyn",
        .header = project_rows.ROWS_HELPERS,
        .source = project_rows.ROWS_FINISH_DYN_SOURCE,
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("SB1"), common.fcInt("SB2"), common.fcInt("SB3") },
    },
    .{
        .name = "sushi_exl3_rows_finish_rms",
        .header = project_rows.ROWS_HELPERS,
        .source_fn = common.srcClean(project_rows.ROWS_FINISH_RMS_SOURCE),
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)), common.inSlot("w", common.par("OutT")), common.inSlot("eps", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("NORM"), common.fcInt("SB1"), common.fcInt("SB2"), common.fcInt("SB3") },
        .fc_filter = common.capRmsNorm,
    },
    .{
        .name = "sushi_exl3_rows_finish_rms_thru",
        .header = project_rows.ROWS_HELPERS,
        .source_fn = common.srcClean(project_rows.ROWS_FINISH_RMS_THRU_SOURCE),
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)), common.inSlot("w", common.par("W")), common.inSlot("eps", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.fix(.float32))},
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.float32} }, .{ .name = "W", .kind = .io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("NORM"), common.fcInt("SB1"), common.fcInt("SB2"), common.fcInt("SB3") },
        .fc_filter = common.capRmsNorm,
    },
    .{
        .name = "sushi_exl3_rows_finish_rms_ring",
        .header = project_rows.ROWS_RING_HELPERS,
        .source_fn = common.srcClean(project_rows.ROWS_FINISH_RMS_RING_SOURCE),
        .inputs = &.{
            common.inSlot("part", common.fix(.float32)),
            common.inSlot("svh", common.fix(.float16)),
            common.inSlot("w", common.par("OutT")),
            common.inSlot("eps", common.fix(.float32)),
            common.inSlot("kw", common.par("OutT")),
            common.inSlot("freqs", common.fix(.float32)),
            common.inSlot("pos", common.fix(.int32)),
            common.inSlot("ring", common.par("OutT")),
        },
        .outputs = &.{ common.outSlot("qout", common.par("OutT")), common.outSlot("rout", common.par("OutT")) },
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("NORM"), common.fcInt("KV_D"), common.fcInt("RD"), common.fcInt("QAT") },
        .fc_filter = common.capRmsRing,
    },
    .{
        .name = "sushi_exl3_rows_finish_rms_ring_ip",
        .header = if (custom.is_codegen) project_rows.ROWS_RING_HELPERS else "",
        .source_fn = common.srcClean(project_rows.ROWS_FINISH_RMS_RING_IP_SOURCE),
        .inputs = &.{
            common.inSlot("part", common.fix(.float32)),
            common.inSlot("svh", common.fix(.float16)),
            common.inSlot("w", common.par("OutT")),
            common.inSlot("eps", common.fix(.float32)),
            common.inSlot("kw", common.par("OutT")),
            common.inSlot("freqs", common.fix(.float32)),
            common.inSlot("pos", common.fix(.int32)),
        },
        .outputs = &.{ common.outSlot("qout", common.par("OutT")), common.outSlot("rout", common.par("OutT")) },
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("NORM"), common.fcInt("KV_D"), common.fcInt("RD"), common.fcInt("QAT"), common.fcInt("CAP") },
        .fc_filter = common.capRmsRing,
    },
    .{
        .name = "sushi_exl3_rows_finish_rope",
        .header = project_rows.ROWS_HELPERS,
        .source = project_rows.ROWS_FINISH_ROPE_SOURCE,
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)), common.inSlot("freqs", common.fix(.float32)), common.inSlot("pos", common.fix(.int32)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("HD"), common.fcInt("RD") },
    },
    .{
        .name = "sushi_exl3_rows_finish_row_major",
        .header = project_rows.ROWS_HELPERS,
        .source = project_rows.ROWS_FINISH_ROW_MAJOR_SOURCE,
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("SB1"), common.fcInt("SB2"), common.fcInt("SB3"), common.fcInt("GRP") },
    },
    .{
        .name = "sushi_exl3_rows_finish_expand",
        .header = project_rows.ROWS_HELPERS,
        .source_fn = common.srcClean(project_rows.ROWS_FINISH_EXPAND_SOURCE),
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)), common.inSlot("x", common.par("OutT")), common.inSlot("post", common.fix(.float32)), common.inSlot("comb", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("HC") },
        .fc_filter = common.capExpandHc,
    },
};

/// Filter for SIMD `project_rows`: only the 5 served `(ROW_CAP, TGRP, KPH)` geometries
/// `{(1,1,4), (4,2,4), (8,2,4), (4,4,2), (8,4,2)}` and valid `(OutT, Y)` pairs (`Y=f32` when `TGRP<4`, `Y=OutT` when `TGRP==4`).
fn rowsSimdFilter(vals: []const CtVal) bool {
    // Variant order: [OutT, Y, ROW_CAP, TGRP, KPH]
    const out_t = vals[0].dtype;
    const y_t = vals[1].dtype;
    const cap = vals[2].int;
    const tgrp = vals[3].int;
    const kph = vals[4].int;
    const geom_ok = (cap == 1 and tgrp == 1 and kph == 4) or
        ((cap == 4 or cap == 8) and tgrp == 2 and kph == 4) or
        ((cap == 4 or cap == 8) and tgrp == 4 and kph == 2);
    if (!geom_ok) return false;
    if (tgrp < 4) return y_t == .float32;
    return y_t == out_t;
}

fn rowsSimdPendFilter(vals: []const CtVal) bool {
    // Variant order: [OutT, XT, Y, ROW_CAP, TGRP, KPH]
    const out_t = vals[0].dtype;
    const xt = vals[1].dtype;
    const y_t = vals[2].dtype;
    const cap = vals[3].int;
    const tgrp = vals[4].int;
    const kph = vals[5].int;
    if (out_t != xt) return false;
    if (cap == 4 and tgrp == 4 and kph == 4) return out_t == .bfloat16 and y_t == .float32;
    const geom_ok = (cap == 1 and tgrp == 1 and kph == 4) or
        ((cap == 4 or cap == 8) and tgrp == 2 and kph == 4) or
        ((cap == 4 or cap == 8) and tgrp == 4 and kph == 2);
    if (!geom_ok) return false;
    if (tgrp < 4) return y_t == .float32;
    return y_t == out_t;
}

fn rowsSimdThruFilter(vals: []const CtVal) bool {
    // Variant order: [OutT, X, ROW_CAP, TGRP, KPH]
    const n = vals.len;
    const cap = vals[n - 3].int;
    const tgrp = vals[n - 2].int;
    const kph = vals[n - 1].int;
    return (cap == 1 and tgrp == 1 and kph == 4) or
        ((cap == 4 or cap == 8) and tgrp == 2 and kph == 4) or
        ((cap == 4 or cap == 8) and tgrp == 4 and kph == 2);
}

fn rowsSimdCountedFilter(vals: []const CtVal) bool {
    // Variant order: [OutT, (W)?, ROW_CAP, TGRP, KPH]
    const n = vals.len;
    const cap = vals[n - 3].int;
    const tgrp = vals[n - 2].int;
    const kph = vals[n - 1].int;
    return ((cap == 1 and tgrp == 1) or ((cap == 4 or cap == 8) and tgrp == 2)) and kph == 4;
}

fn rowsSimdCountedXFilter(vals: []const CtVal) bool {
    // Variant order: [OutT, X, FIN, ROW_CAP, TGRP, KPH]
    const out_t = vals[0].dtype;
    const x_t = vals[1].dtype;
    const fin_t = vals[2].dtype;
    const cap = vals[3].int;
    if (out_t == .float32) {
        if (x_t != .bfloat16 or fin_t != .float32 or cap > 4) return false;
    } else {
        if (x_t == .bfloat16 and (fin_t != .bfloat16 or cap > 4)) return false;
    }
    return rowsSimdCountedFilter(vals);
}

fn rowsSmatFilter(vals: []const CtVal) bool {
    // Variant order: [OutT, Y, ROW_CAP, KPH]
    const out_t = vals[0].dtype;
    const y_t = vals[1].dtype;
    return y_t == .float32 or y_t == out_t;
}

const rows_ins = [_]InputSlot{
    common.inSlot("x", common.par("OutT")),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
};

const rows_rope_ins = [_]InputSlot{
    common.inSlot("x", common.par("OutT")),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
    common.inSlot("freqs", common.fix(.float32)),
    common.inSlot("pos", common.fix(.int32)),
};

const rows_thru_ins = [_]InputSlot{
    common.inSlot("x", common.par("X")),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
};

const rows_cnt_x_ins = [_]InputSlot{
    common.inSlot("x", common.par("X")),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
};

const rows_pend_ins = [_]InputSlot{
    common.inSlot("x", common.fix(.float32)),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
    common.inSlot("xsvh", common.fix(.float16)),
};

const rows_cnt_rms_ins = [_]InputSlot{
    common.inSlot("x", common.fix(.float32)),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
    common.inSlot("w", common.par("W")),
    common.inSlot("eps", common.fix(.float32)),
};

const rows_cnt_pair_ins = [_]InputSlot{
    common.inSlot("x", common.fix(.float32)),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
    common.inSlot("trellis2", common.fix(.uint16)),
    common.inSlot("suh2", common.fix(.float16)),
    common.inSlot("svh2", common.fix(.float16)),
};

fn columnRowsSpec(comptime original: KernelSpec, comptime suffix: []const u8) KernelSpec {
    const cut = original.name.len - suffix.len;
    var s = original;
    s.name = original.name[0..cut] ++ "_columns" ++ suffix;
    s.params = original.params ++ &[_]custom.ParamSpec{ common.fcInt("OT_STRIDE"), common.fcInt("OT_LO") };
    s.source_fn = custom.codegenFn(struct {
        fn source(a: std.mem.Allocator, arg: usize) ![]const u8 {
            const body = try original.source_fn.?(a, arg);
            return common.replaceOnceAlloc(a, body, "const uint OT = uint(ODIM) / TILE;", project_rows.COLUMN_ADDRESS);
        }
    }.source);
    return s;
}

fn columnRowsSpecs(comptime list: []const KernelSpec, comptime base: []const u8) [4]KernelSpec {
    var result: [4]KernelSpec = undefined;
    var n = 0;
    for (list) |s| {
        if (std.mem.eql(u8, s.name, base ++ "_scalar") or std.mem.eql(u8, s.name, base ++ "_thru_scalar")) {
            result[n] = columnRowsSpec(s, "_scalar");
            if (std.mem.eql(u8, s.name, base ++ "_thru_scalar")) {
                n += 1;
                result[n] = result[n - 1];
                result[n].name = base ++ "_thru_columns_pair1";
                result[n].source_arg = if (s.nax) common.hdr_pair1_rows_nax else common.hdr_pair1_rows_simd;
            }
        } else if (std.mem.eql(u8, s.name, base ++ "_pair1")) {
            result[n] = columnRowsSpec(s, "_pair1");
        } else continue;
        n += 1;
    }
    if (n != result.len) @compileError("missing EXL3 projection kernel");
    return result;
}

pub const rows_simd_specs = rows_simd_base ++ columnRowsSpecs(&rows_simd_base, "sushi_exl3_rows");
const rows_simd_base = [_]KernelSpec{
    .{
        .name = "sushi_exl3_rows_scalar",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_simd,
        .source_fn = srcRows(project_rows.ROWS_SOURCE, .simd, false),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 2, 4 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSimdFilter,
    },
    .{
        .name = "sushi_exl3_rows_pair1",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_pair1_rows_simd,
        .source_fn = srcRows(project_rows.ROWS_SOURCE, .simd, false),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 2, 4 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSimdFilter,
    },
    .{
        .name = "sushi_exl3_rows_pend_scalar",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_simd,
        .source_fn = srcRows(project_rows.ROWS_PEND_SOURCE, .simd, false),
        .inputs = &rows_pend_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats },
            .{ .name = "XT", .kind = .ct_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 2, 4 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
            common.fcInt("XSPLIT"),
            common.fcInt("XODIM"),
        },
        .filter = rowsSimdPendFilter,
    },
    .{
        .name = "sushi_exl3_rows_thru_scalar",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_simd,
        .source_fn = srcRows(project_rows.ROWS_THRU_SOURCE, .simd, false),
        .inputs = &rows_thru_ins,
        .outputs = &.{common.outSlot("y", common.fix(.float32))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "X", .kind = .io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 2, 4 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSimdThruFilter,
    },
    .{
        .name = "sushi_exl3_rows_thru_counted_scalar",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_simd_cnt,
        .source_fn = srcRows(project_rows.ROWS_THRU_COUNTED_SOURCE, .simd, true),
        .inputs = &rows_cnt_x_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.par("FIN")), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "X", .kind = .io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "FIN", .kind = .io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{4} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSimdCountedXFilter,
    },
    .{
        .name = "sushi_exl3_rows_thru_counted_rms_scalar",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_simd_cnt,
        .source_fn = srcRows(project_rows.ROWS_THRU_COUNTED_RMS_SOURCE, .simd, true),
        .inputs = &rows_cnt_rms_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.fix(.float32)), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "W", .kind = .io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{4} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSimdCountedFilter,
    },
    .{
        .name = "sushi_exl3_rows_thru_counted_pair_scalar",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_simd_cnt,
        .source_fn = srcRows(project_rows.ROWS_THRU_COUNTED_PAIR_SOURCE, .simd, true),
        .inputs = &rows_cnt_pair_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.fix(.float32)), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{4} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSimdCountedFilter,
    },
    // Pure-SIMD `simdgroup_matrix<half,8,8>` dense multi-row kernels (1..16 rows, TGRP=4, KPH=1)
    .{
        .name = "sushi_exl3_rows_smat_scalar",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_smat,
        .source_fn = srcRows(project_rows.ROWS_SMAT_SOURCE, .smat, false),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{1} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSmatFilter,
    },
    .{
        .name = "sushi_exl3_rows_smat_pair1",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_pair1_rows_smat,
        .source_fn = srcRows(project_rows.ROWS_SMAT_SOURCE, .smat, false),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{1} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSmatFilter,
    },
    .{
        .name = "sushi_exl3_rows_smat_dyn_scalar",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_smat,
        .source_fn = srcRows(project_rows.ROWS_SMAT_DYN_SOURCE, .smat, false),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.bf_f16 },
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{1} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSmatFilter,
    },
    .{
        .name = "sushi_exl3_rows_smat_pend_scalar",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_smat,
        .source_fn = srcRows(project_rows.ROWS_SMAT_PEND_SOURCE, .smat, false),
        .inputs = &rows_pend_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "XT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{1} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
            common.fcInt("XSPLIT"),
            common.fcInt("XODIM"),
        },
    },
    .{
        .name = "sushi_exl3_rows_smat_thru_scalar",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_smat,
        .source_fn = srcRows(project_rows.ROWS_SMAT_THRU_SOURCE, .smat, false),
        .inputs = &rows_thru_ins,
        .outputs = &.{common.outSlot("y", common.fix(.float32))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "X", .kind = .io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{1} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
    },
    .{
        .name = "sushi_exl3_rows_smat_thru_counted_scalar",
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_smat_cnt,
        .source_fn = srcRows(project_rows.ROWS_SMAT_THRU_COUNTED_SOURCE, .smat, true),
        .inputs = &rows_cnt_x_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.par("OutT")), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "X", .kind = .io_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{4} },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{1} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
    },
};

const dense_nax_p = common.nhwParams(&.{ common.fcInt("IDIM"), common.fcInt("ODIM") });
const dense_columns_p = dense_nax_p ++ [_]custom.ParamSpec{ common.fcInt("OT_STRIDE"), common.fcInt("OT_LO") };

fn denseColumnsFit(args: []const custom.RuntimeTarg) bool {
    const out = common.findIntTarg(args, "ODIM") orelse return false;
    const stride = common.findIntTarg(args, "OT_STRIDE") orelse return false;
    const lo = common.findIntTarg(args, "OT_LO") orelse return false;
    return out > 0 and @rem(out, 32) == 0 and stride >= @divExact(out, 16) and lo >= 0 and lo <= stride - @divExact(out, 16);
}

const gemm_i8_ins = [_]InputSlot{
    common.inSlot("x", common.fix(.int8)),
    common.inSlot("xs", common.fix(.float32)),
    common.inSlot("trellis", common.fix(.uint16)),
    common.idxSlot("eids"),
    common.inSlot("wstarts", common.fix(.uint32)),
    common.inSlot("wnlive", common.fix(.uint32)),
};

const gemm_sorted_i8_p = common.nhwParams(&.{ common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("WIN"), common.fcInt("INV_SW_H") });

const dense_nax_i8_p = common.nhwParams(&.{ common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("INV_SW_H") });

const dense_row32_i8_ins = [_]InputSlot{
    common.inSlot("x", common.fix(.int8)),
    common.inSlot("xs", common.fix(.float32)),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("svh", common.fix(.float16)),
};

const dense_row32_i8_p = [_]custom.ParamSpec{
    .{ .name = "Y", .kind = .io_dtype, .dtypes = &common.floats },
    common.fcInt("NHW"),
    common.fcInt("IDIM"),
    common.fcInt("ODIM"),
    common.fcInt("ROWS"),
    common.fcInt("GROUPS"),
    common.fcInt("NSPLIT"),
    common.fcInt("FOLD"),
    common.fcInt("INV_SW_H"),
};

fn residentGemmSpecs(comptime i8_act: bool, comptime pm: bool) [2]KernelSpec {
    const name = "sushi_exl3_resident_gemm" ++ (if (i8_act) "_i8" else "") ++ (if (pm) "_pm" else "");
    const raw = if (i8_act)
        (if (pm) src_i8.GEMM_NAX_I8_TM_SOURCE else src_i8.GEMM_NAX_I8_SOURCE)
    else
        (if (pm) src_f16.GEMM_NAX_TM_SOURCE else src_f16.GEMM_NAX_SOURCE);
    const params = (if (i8_act) gemm_sorted_i8_p else common.gemm_sorted_p) ++
        [_]custom.ParamSpec{ common.fcInt("IT_STRIDE"), common.fcInt("OT_STRIDE"), common.fcInt("IT_LO"), common.fcInt("OT_LO") };
    return common.pairCodecSpecs(name, true, common.hdr_scalar_nax, common.hdr_pair1_nax, common.srcSingleClean(src_f16.residentGemm(raw, pm)), if (i8_act) &gemm_i8_ins else &common.gemm_ins, &common.gemm_outs, &params);
}

pub const gemm_nax_specs = residentGemmSpecs(false, false) ++ residentGemmSpecs(false, true) ++ residentGemmSpecs(true, false) ++ residentGemmSpecs(true, true) ++
    common.pairCodecSpecs("sushi_exl3_k4_gemm_nax", true, common.hdr_scalar_nax, common.hdr_pair1_nax, common.srcSingleClean(src_f16.GEMM_NAX_SOURCE), &common.gemm_ins, &common.gemm_outs, &common.gemm_sorted_p) ++
    common.pairCodecSpecs("sushi_exl3_k4_gemm_nax_tm", true, common.hdr_scalar_nax, common.hdr_pair1_nax, common.srcSingleClean(src_f16.GEMM_NAX_TM_SOURCE), &common.gemm_ins, &common.gemm_outs, &common.gemm_sorted_p) ++
    common.pairCodecSpecs("sushi_exl3_k4_gemm_nax_i8", true, common.hdr_scalar_nax, common.hdr_pair1_nax, common.srcSingleClean(src_i8.GEMM_NAX_I8_SOURCE), &gemm_i8_ins, &common.gemm_outs, &gemm_sorted_i8_p) ++
    common.pairCodecSpecs("sushi_exl3_k4_gemm_nax_i8_tm", true, common.hdr_scalar_nax, common.hdr_pair1_nax, common.srcSingleClean(src_i8.GEMM_NAX_I8_TM_SOURCE), &gemm_i8_ins, &common.gemm_outs, &gemm_sorted_i8_p) ++
    common.pairCodecSpecs("sushi_exl3_dense_nax_i8", true, common.hdr_scalar_nax, common.hdr_pair1_nax, common.srcSingleClean(src_i8.GEMM_NAX_I8_DENSE_SOURCE), &.{ common.inSlot("x", common.fix(.int8)), common.inSlot("xs", common.fix(.float32)), common.inSlot("trellis", common.fix(.uint16)) }, &common.gemm_outs, &dense_nax_i8_p) ++
    common.pairCodecSpecs("sushi_exl3_dense_nax_i8_columns", true, common.hdr_scalar_nax, common.hdr_pair1_nax, common.srcSingleClean(src_i8.DENSE_I8_COLUMNS), &.{ common.inSlot("x", common.fix(.int8)), common.inSlot("xs", common.fix(.float32)), common.inSlot("trellis", common.fix(.uint16)) }, &common.gemm_outs, &(dense_nax_i8_p ++ [_]custom.ParamSpec{ common.fcInt("OT_STRIDE"), common.fcInt("OT_LO") })) ++
    common.pairCodecSpecs("sushi_exl3_dense_row32_i8", true, common.hdr_scalar_rows_nax, common.hdr_pair1_rows_nax, common.srcSingleClean(src_i8.DENSE_ROW32_I8_SOURCE), &dense_row32_i8_ins, &.{common.outSlot("y", common.par("Y"))}, &dense_row32_i8_p) ++
    common.pairCodecSpecs("sushi_exl3_dense_row32_i8_columns", true, common.hdr_scalar_rows_nax, common.hdr_pair1_rows_nax, common.srcSingleClean(src_i8.DENSE_ROW32_I8_COLUMNS), &dense_row32_i8_ins, &.{common.outSlot("y", common.par("Y"))}, &(dense_row32_i8_p ++ [_]custom.ParamSpec{ common.fcInt("OT_STRIDE"), common.fcInt("OT_LO") })) ++
    common.pairCodecSpecs("sushi_exl3_k4_gemm_nax_ref", true, common.hdr_scalar_nax, common.hdr_pair1_nax, common.srcSingleClean(src_f16.GEMM_NAX_REFERENCE_SOURCE), &common.gemm_ins, &common.gemm_outs, &common.gemm_sorted_p) ++
    common.pairCodecSpecs("sushi_exl3_trunk_dense_nax", true, common.hdr_scalar_nax, common.hdr_pair1_nax, common.srcSingleClean(trunk_gemm.DENSE_SOURCE), &.{common.inSlot("trellis", common.fix(.uint16))}, &.{common.outSlot("y", common.fix(.float16))}, &dense_nax_p) ++
    common.pairCodecSpecsFiltered("sushi_exl3_trunk_columns_nax", true, common.hdr_scalar_nax, common.hdr_pair1_nax, common.srcSingleClean(trunk_gemm.DENSE_COLUMNS_SOURCE), &.{common.inSlot("trellis", common.fix(.uint16))}, &.{common.outSlot("y", common.fix(.float16))}, &dense_columns_p, denseColumnsFit) ++
    common.pairCodecSpecs("sushi_prefill_grid_transpose", true, common.hdr_scalar_nax, common.hdr_pair1_nax, common.srcSingleClean(prefill_grid.SOURCE), &common.gemm_ins, &common.gemm_outs, &common.gemm_sorted_p);

fn rowsNaxFilter(vals: []const CtVal) bool {
    // Variant order: [OutT, Y, ROW_CAP, KPH, UNR]
    const out_t = vals[0].dtype;
    const y_t = vals[1].dtype;
    const cap = vals[2].int;
    const kph = vals[3].int;
    if (y_t != .float32 and y_t != out_t) return false;
    if (cap == 1) return out_t == .bfloat16 and y_t == .float32 and kph == 1 and vals[4].int == 2;
    if (kph == 1 and cap != 16) return false;
    if (kph == 2 and cap != 16) return false;
    if (kph == 4 and cap != 8 and cap != 16) return false;
    return true;
}

fn rowsNaxDynFilter(vals: []const CtVal) bool {
    // Variant order: [OutT, Y, ROW_CAP, KPH, UNR]
    const out_t = vals[0].dtype;
    const y_t = vals[1].dtype;
    const cap = vals[2].int;
    const kph = vals[3].int;
    const unr = vals[4].int;
    if (y_t != .float32 and y_t != out_t) return false;
    if (unr != 2) return false;
    if (kph < 4) return cap == 16;
    return cap == 8 or cap == 16;
}

fn rowsNaxPendFilter(vals: []const CtVal) bool {
    // Variant order: [OutT, XT, Y, ROW_CAP, KPH, UNR]
    const out_t = vals[0].dtype;
    const xt = vals[1].dtype;
    const y_t = vals[2].dtype;
    const cap = vals[3].int;
    const kph = vals[4].int;
    const unr = vals[5].int;
    if (out_t != xt) return false;
    if (y_t != .float32 and y_t != out_t) return false;
    if (unr != 2) return false;
    if (cap == 1) return out_t == .bfloat16 and y_t == .float32 and kph == 1;
    if (kph < 4) return cap == 16;
    return cap == 8 or cap == 16;
}

fn rowsNaxThruFilter(vals: []const CtVal) bool {
    // Variant order: [OutT, (X)?, ROW_CAP, KPH, UNR]
    const n = vals.len;
    const cap = vals[n - 3].int;
    const kph = vals[n - 2].int;
    const unr = vals[n - 1].int;
    if (unr == 1 and kph != 1) return false;
    if (kph < 4) return cap == 16;
    return cap == 8 or cap == 16;
}

fn rowsNaxCountedFilter(vals: []const CtVal) bool {
    // Variant order: [OutT, (W)?, ROW_CAP, KPH, UNR]
    const n = vals.len;
    const unr = vals[n - 1].int;
    return unr == 2;
}

fn rowsNaxCountedXFilter(vals: []const CtVal) bool {
    // Variant order: [OutT, X, FIN, ROW_CAP, KPH, UNR]
    const out_t = vals[0].dtype;
    const x_t = vals[1].dtype;
    const fin_t = vals[2].dtype;
    const cap = vals[3].int;
    if (out_t == .float32) {
        if (x_t != .bfloat16 or fin_t != .float32 or cap > 4) return false;
    } else {
        if (x_t == .bfloat16 and (fin_t != .bfloat16 or cap > 4)) return false;
    }
    return rowsNaxCountedFilter(vals);
}

pub const rows_nax_specs = rows_nax_base ++ columnRowsSpecs(&rows_nax_base, "sushi_exl3_rows_nax");
const rows_nax_base = [_]KernelSpec{
    .{
        .name = "sushi_exl3_rows_nax_scalar",
        .nax = true,
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_nax,
        .source_fn = srcRows(project_rows.ROWS_NAX_SOURCE, .nax, false),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxFilter,
    },
    .{
        .name = "sushi_exl3_rows_nax_pair1",
        .nax = true,
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_pair1_rows_nax,
        .source_fn = srcRows(project_rows.ROWS_NAX_SOURCE, .nax, false),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{2} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxFilter,
    },
    .{
        .name = "sushi_exl3_rows_nax_rope_scalar",
        .nax = true,
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_nax,
        .source_fn = srcRows(project_rows.ROWS_NAX_ROPE_SOURCE, .nax, false),
        .inputs = &rows_rope_ins,
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
            common.fcInt("HD"),
            common.fcInt("RD"),
        },
        .filter = rowsNaxThruFilter,
    },
    .{
        .name = "sushi_exl3_rows_nax_rope_pair1",
        .nax = true,
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_pair1_rows_nax,
        .source_fn = srcRows(project_rows.ROWS_NAX_ROPE_SOURCE, .nax, false),
        .inputs = &rows_rope_ins,
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{2} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
            common.fcInt("HD"),
            common.fcInt("RD"),
        },
        .filter = rowsNaxThruFilter,
    },
    .{
        .name = "sushi_exl3_rows_nax_dyn_scalar",
        .nax = true,
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_nax,
        .source_fn = srcRows(project_rows.ROWS_NAX_DYN_SOURCE, .nax, false),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.bf_f16 },
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxDynFilter,
    },
    .{
        .name = "sushi_exl3_rows_nax_pend_scalar",
        .nax = true,
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_nax,
        .source_fn = srcRows(project_rows.ROWS_NAX_PEND_SOURCE, .nax, false),
        .inputs = &rows_pend_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats },
            .{ .name = "XT", .kind = .ct_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
            common.fcInt("XSPLIT"),
            common.fcInt("XODIM"),
        },
        .filter = rowsNaxPendFilter,
    },
    .{
        .name = "sushi_exl3_rows_nax_thru_scalar",
        .nax = true,
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_nax,
        .source_fn = srcRows(project_rows.ROWS_NAX_THRU_SOURCE, .nax, false),
        .inputs = &rows_thru_ins,
        .outputs = &.{common.outSlot("y", common.fix(.float32))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "X", .kind = .io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxThruFilter,
    },
    .{
        .name = "sushi_exl3_rows_nax_thru_counted_scalar",
        .nax = true,
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_nax_cnt,
        .source_fn = srcRows(project_rows.ROWS_NAX_THRU_COUNTED_SOURCE, .nax, true),
        .inputs = &rows_cnt_x_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.par("FIN")), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "X", .kind = .io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "FIN", .kind = .io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 4, 8 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxCountedXFilter,
    },
    .{
        .name = "sushi_exl3_rows_nax_thru_counted_rms_scalar",
        .nax = true,
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_nax_cnt,
        .source_fn = srcRows(project_rows.ROWS_NAX_THRU_COUNTED_RMS_SOURCE, .nax, true),
        .inputs = &rows_cnt_rms_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.fix(.float32)), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "W", .kind = .io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxCountedFilter,
    },
    .{
        .name = "sushi_exl3_rows_nax_thru_counted_pair_scalar",
        .nax = true,
        .header_fn = custom.codegenFn(common.exl3HeaderFn),
        .source_arg = common.hdr_scalar_rows_nax_cnt,
        .source_fn = srcRows(project_rows.ROWS_NAX_THRU_COUNTED_PAIR_SOURCE, .nax, true),
        .inputs = &rows_cnt_pair_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.fix(.float32)), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 4, 8 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxCountedFilter,
    },
};
