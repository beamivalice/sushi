//! EXL3 MoE utility and single-rate SIMD metallib compilation unit (`exl3_simd`):
//! non-codebook utilities (prepare/finish/mid/reduce/combine/sort/windows/fused prefill helpers)
//! and single-rate SIMD GEMMs / decode GEMVs / cooperative kernels.
const std = @import("std");
const custom = @import("metallib_custom.zig");
const common = @import("metallib_exl3_common.zig");
const exl3_mod = @import("sushi_exl3");
const src_f16 = exl3_mod.kernels_source_f16;
const src_i8 = exl3_mod.kernels_source_i8;
const src_fused = exl3_mod.kernels_source_fused;
const rg_kernels = exl3_mod.rate_groups_kernels;
const project_rows = exl3_mod.project_rows;
const sorted_windows = exl3_mod.sorted_windows;
const coop_rows2 = exl3_mod.coop_rows2;
const shared_trellis = exl3_mod.shared_trellis;
const fuse = exl3_mod.fuse;
const KernelSpec = custom.KernelSpec;
const ParamSpec = custom.ParamSpec;
const InputSlot = custom.InputSlot;

fn srcRgMid(a: std.mem.Allocator, _: usize) ![]const u8 {
    const clean = try common.fcCleanSource(a, src_fused.DECODE_MID_SOURCE);
    defer a.free(clean);
    const clamped = try common.addFcClamp(a, clean);
    defer a.free(clamped);
    return rg_kernels.foldResidentBody(a, clamped, .{ .down = true, .mid = true });
}

fn srcTokenPairUnsorted(a: std.mem.Allocator, _: usize) ![]const u8 {
    return common.replaceOnceAlloc(a, src_f16.TOKEN_PAIR_PREPARE_MULTI_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;");
}

fn srcTokenPairUnsortedI8(a: std.mem.Allocator, _: usize) ![]const u8 {
    return common.replaceOnceAlloc(a, src_i8.TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;");
}

fn srcCombine(a: std.mem.Allocator, chained: usize) ![]const u8 {
    return rg_kernels.combineSource(a, rg_kernels.COMBINE_PLANES, chained != 0);
}

fn srcFzPrefillPrepWith(a: std.mem.Allocator, body_a: []const u8, body_b: []const u8, outs_a: []const [*:0]const u8, outs_b: []const [*:0]const u8) ![]const u8 {
    const a_part: fuse.Part = .{
        .launch = .{ .tgs = .{ 1, 1, 1 }, .threads = 128, .ints = &.{ .{ .name = "IDIM", .value = 0 }, .{ .name = "TOPK", .value = 0 } }, .outs = &.{} },
        .body = body_a,
        .ins = &.{ "x", "suhg", "suhu", "slots", "order" },
        .outs = outs_a,
    };
    const b_part: fuse.Part = .{
        .launch = .{ .tgs = .{ 1, 1, 1 }, .threads = 128, .ints = &.{ .{ .name = "IDIM", .value = 0 }, .{ .name = "TOPK", .value = 0 } }, .outs = &.{} },
        .body = body_b,
        .ins = &.{ "x", "suhg", "suhu", "slots" },
        .outs = outs_b,
    };
    return fuse.sourceRuntime(a, a_part, b_part);
}

fn srcFzPrefillPrep(a: std.mem.Allocator, _: usize) ![]const u8 {
    return srcFzPrefillPrepWith(a, rg_kernels.PREFILL_PAIR_PREP_SOURCE, rg_kernels.SHARED_PREFILL_PREP_SOURCE, &.{ "yg", "yu" }, &.{ "yg", "yu" });
}

fn srcFzPrefillPrepI8(a: std.mem.Allocator, _: usize) ![]const u8 {
    return srcFzPrefillPrepWith(a, rg_kernels.PREFILL_PAIR_PREP_I8_SOURCE, rg_kernels.SHARED_PREFILL_PREP_I8_SOURCE, &.{ "yg", "yg_s", "yu", "yu_s" }, &.{ "yg", "yg_s", "yu", "yu_s" });
}

fn srcFzPrefillPrepSharedI8(a: std.mem.Allocator, _: usize) ![]const u8 {
    return srcFzPrefillPrepWith(a, rg_kernels.PREFILL_PAIR_PREP_SOURCE, rg_kernels.SHARED_PREFILL_PREP_I8_SOURCE, &.{ "yg", "yu" }, &.{ "yg", "yg_s", "yu", "yu_s" });
}

fn srcFzPrefillMidWith(a: std.mem.Allocator, raw_a: []const u8, raw_b: []const u8, outs_a: []const [*:0]const u8, outs_b: []const [*:0]const u8) ![]const u8 {
    const a_body = try common.fcCleanSource(a, raw_a);
    const b_body = try common.fcCleanSource(a, raw_b);
    const a_part: fuse.Part = .{
        .launch = .{ .tgs = .{ 1, 1, 1 }, .threads = 128, .ints = &.{ .{ .name = "ODIM", .value = 0 }, .{ .name = "CLAMP_LIMIT", .value = 0 } }, .outs = &.{} },
        .body = a_body,
        .ins = &rg_kernels.MID_PLANES_INS,
        .outs = outs_a,
    };
    const b_part: fuse.Part = .{
        .launch = .{ .tgs = .{ 1, 1, 1 }, .threads = 128, .ints = &.{ .{ .name = "ODIM", .value = 0 }, .{ .name = "CLAMP_LIMIT", .value = 0 } }, .outs = &.{} },
        .body = b_body,
        .ins = &.{ "ig", "iu", "svhg", "svhu", "suhd" },
        .outs = outs_b,
    };
    return fuse.sourceRuntime(a, a_part, b_part);
}

fn srcFzPrefillMid(a: std.mem.Allocator, _: usize) ![]const u8 {
    return srcFzPrefillMidWith(a, rg_kernels.MID_PLANES_MULTI_SOURCE, rg_kernels.SHARED_MID_MULTI_SOURCE, &.{"yd"}, &.{"yd"});
}

fn srcFzPrefillMidI8(a: std.mem.Allocator, _: usize) ![]const u8 {
    return srcFzPrefillMidWith(a, rg_kernels.MID_PLANES_MULTI_I8_SOURCE, rg_kernels.SHARED_MID_MULTI_I8_SOURCE, &.{ "yd", "yd_s" }, &.{ "yd", "yd_s" });
}

fn srcFzPrefillMidSharedI8(a: std.mem.Allocator, _: usize) ![]const u8 {
    return srcFzPrefillMidWith(a, rg_kernels.MID_PLANES_MULTI_SOURCE, rg_kernels.SHARED_MID_MULTI_I8_SOURCE, &.{"yd"}, &.{ "yd", "yd_s" });
}

fn srcClampedMidDown(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try common.fcCleanSource(a, src_fused.CLAMPED_MIDDLE_DOWN_SOURCE);
    // Clamped middle down allows IDIM up to `tg_caps.clamped_mid_prepared` (`expert_exl3_kernels.zig:7940`).
    s = try common.replaceOnceAlloc(
        a,
        s,
        std.fmt.comptimePrint("threadgroup half prepared[{d}];", .{common.tg_caps.down_prepared}),
        std.fmt.comptimePrint("threadgroup half prepared[{d}];", .{common.tg_caps.clamped_mid_prepared}),
    );
    return common.fcSingleRateNhw(a, s);
}

fn combineInputSlots(comptime chained: bool) [rg_kernels.COMBINE_PLANES + (if (chained) 3 else 2)]InputSlot {
    var out: [rg_kernels.COMBINE_PLANES + (if (chained) 3 else 2)]InputSlot = undefined;
    out[0] = common.inSlot("eids", common.fix(.uint32));
    out[1] = common.inSlot("meta", common.fix(.uint32));
    comptime var k: usize = 2;
    if (chained) {
        out[k] = common.inSlot("prev", common.fix(.float16));
        k += 1;
    }
    inline for (0..rg_kernels.COMBINE_PLANES) |i| {
        out[k + i] = common.inSlot(std.fmt.comptimePrint("p{d}", .{i}), common.fix(.float16));
    }
    return out;
}

const combine_ins_plain = combineInputSlots(false);

const combine_ins_chained = combineInputSlots(true);

fn prefillMidInputSlots() [rg_kernels.MID_PLANES_INS.len + 5 + 1]InputSlot {
    var out: [rg_kernels.MID_PLANES_INS.len + 5 + 1]InputSlot = undefined;
    var k: usize = 0;
    inline for (0..rg_kernels.DIRECT_PLANES) |i| {
        out[k] = common.inSlot(std.fmt.comptimePrint("ig{d}", .{i}), common.fix(.float16));
        k += 1;
    }
    inline for (0..rg_kernels.DIRECT_PLANES) |i| {
        out[k] = common.inSlot(std.fmt.comptimePrint("iu{d}", .{i}), common.fix(.float16));
        k += 1;
    }
    out[k] = common.inSlot("svhg", common.fix(.float16));
    out[k + 1] = common.inSlot("svhu", common.fix(.float16));
    out[k + 2] = common.inSlot("suhd", common.fix(.float16));
    out[k + 3] = common.inSlot("slots", common.fix(.uint32));
    out[k + 4] = common.inSlot("meta", common.fix(.uint32));
    out[k + 5] = common.inSlot("s_ig", common.fix(.float16));
    out[k + 6] = common.inSlot("s_iu", common.fix(.float16));
    out[k + 7] = common.inSlot("s_svhg", common.fix(.float16));
    out[k + 8] = common.inSlot("s_svhu", common.fix(.float16));
    out[k + 9] = common.inSlot("s_suhd", common.fix(.float16));
    out[k + 10] = common.inSlot("fz_grid", common.fix(.uint32));
    return out;
}

const prefill_mid_ins = prefillMidInputSlots();

fn prefillReduceInputSlots() [rg_kernels.REDUCE_PLANES_INS.len]InputSlot {
    var out: [rg_kernels.REDUCE_PLANES_INS.len]InputSlot = undefined;
    var k: usize = 0;
    inline for (0..rg_kernels.DIRECT_PLANES) |i| {
        out[k] = common.inSlot(std.fmt.comptimePrint("inner{d}", .{i}), common.fix(.float16));
        k += 1;
    }
    out[k] = common.inSlot("svh", common.fix(.float16));
    out[k + 1] = common.inSlot("slots", common.fix(.uint32));
    out[k + 2] = common.inSlot("sc", common.fix(.float32));
    out[k + 3] = common.inSlot("s_inner", common.fix(.float16));
    out[k + 4] = common.inSlot("s_svh", common.fix(.float16));
    out[k + 5] = common.inSlot("unit", common.fix(.float32));
    out[k + 6] = common.inSlot("inverse", common.fix(.uint32));
    out[k + 7] = common.inSlot("meta", common.fix(.uint32));
    return out;
}

const prefill_reduce_ins = prefillReduceInputSlots();

const static_simd_specs_base = [_]KernelSpec{
    // 1. Prepare / Finish H128
    .{
        .name = "sushi_exl3_prepare_h128",
        .source = src_f16.PREPARE_SOURCE,
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suh", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{common.outSlot("y", common.fix(.float16))},
        .params = &.{ .{ .name = "X", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM") },
    },
    .{
        .name = "sushi_exl3_prepare_h128_i8",
        .source = src_i8.PREPARE_I8_SOURCE,
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suh", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{ common.outSlot("y", common.fix(.int8)), common.outSlot("scales", common.fix(.float32)) },
        .params = &.{ .{ .name = "X", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM") },
    },
    .{
        .name = "sushi_exl3_finish_h128",
        .source = src_f16.FINISH_SOURCE,
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats }, common.fcInt("ODIM") },
    },
    // 2. SwiGLU mid + decode mid + rg_mid + down_lane_prepare
    .{
        .name = "sushi_exl3_mid_swiglu",
        .source_fn = common.srcClean(src_f16.foldResidentMid(src_f16.MID_MULTI_SOURCE)),
        .inputs = &.{ common.inSlot("ig", common.fix(.float16)), common.inSlot("iu", common.fix(.float16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{common.outSlot("yd", common.fix(.float16))},
        .params = &.{ common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT"), common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) },
    },
    .{
        .name = "sushi_exl3_mid_swiglu_i8",
        .source_fn = common.srcClean(src_f16.foldResidentMid(src_i8.MID_MULTI_I8_SOURCE)),
        .inputs = &.{ common.inSlot("ig", common.fix(.float16)), common.inSlot("iu", common.fix(.float16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{ common.outSlot("yd", common.fix(.int8)), common.outSlot("yd_s", common.fix(.float32)) },
        .params = &.{ common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT"), common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) },
    },
    .{
        .name = "sushi_exl3_decode_mid",
        .source_fn = common.srcClean(src_fused.DECODE_MID_SOURCE),
        .inputs = &.{ common.inSlot("ig", common.fix(.float32)), common.inSlot("iu", common.fix(.float32)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{common.outSlot("prepared", common.fix(.float16))},
        .params = &.{ common.fcInt("IDIM"), common.fcInt("NSPLIT") },
    },
    .{
        .name = "sushi_exl3_rg_mid",
        .source_fn = custom.codegenFn(srcRgMid),
        .inputs = &.{ common.inSlot("ig", common.fix(.float32)), common.inSlot("iu", common.fix(.float32)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{common.outSlot("prepared", common.fix(.float16))},
        .params = &.{ common.fcInt("IDIM"), common.fcInt("NSPLIT"), common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) },
    },
    .{
        .name = "sushi_down_lane_prepare",
        .source_fn = common.srcClean(src_fused.DOWN_LANE_MID_SOURCE),
        .inputs = &.{ common.inSlot("ig", common.fix(.float16)), common.inSlot("iu", common.fix(.float16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{common.outSlot("yd", common.fix(.float16))},
        .params = &.{ common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT") },
    },
    // 3. Down reduces (4 variants + sorted_inverse + shared_trellis + 3 fused + prefill_planes)
    .{
        .name = "sushi_exl3_down_reduce",
        .source_fn = common.srcClean(src_f16.REDUCE_SOURCE),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_exl3_down_reduce_shared",
        .source_fn = common.srcClean(src_f16.REDUCE_SHARED_SOURCE),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")), common.inSlot("shared", common.par("SH")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &common.floats }, .{ .name = "SH", .kind = .io_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .filter = common.sameOrBfFilter,
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_exl3_down_reduce_shared_lead",
        .source_fn = common.srcClean(src_f16.REDUCE_SHARED_SOURCE),
        .inputs = &.{ common.inSlot("shared", common.par("SH")), common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &common.floats }, .{ .name = "SH", .kind = .io_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .filter = common.sameOrBfFilter,
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_exl3_down_reduce_shared_expand",
        .source_fn = common.srcClean(src_f16.REDUCE_SHARED_EXPAND_SOURCE),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.fix(.float32)), common.inSlot("shared", common.par("SH")), common.inSlot("x1", common.par("XT")), common.inSlot("post", common.fix(.float32)), common.inSlot("comb", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &common.bf_f32 }, .{ .name = "XT", .kind = .ct_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SH", .kind = .io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_exl3_down_reduce_gated_shared",
        .source_fn = common.srcClean(src_f16.REDUCE_GATED_SHARED_SOURCE),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")), common.inSlot("shared", common.par("T")), common.inSlot("gate", common.par("T")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_exl3_sorted_inverse_reduce",
        .source_fn = common.srcClean(sorted_windows.SORTED_INVERSE_SOURCE),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("inverse", common.fix(.uint32)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_exl3_sorted_inverse_reduce_shared",
        .source_fn = common.srcClean(sorted_windows.SORTED_INVERSE_SHARED_SOURCE),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("inverse", common.fix(.uint32)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")), common.inSlot("shared", common.par("SH")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &common.floats }, .{ .name = "SH", .kind = .io_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .filter = common.sameOrBfFilter,
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_exl3_sorted_inverse_reduce_shared_expand",
        .source_fn = common.srcClean(sorted_windows.SORTED_INVERSE_SHARED_EXPAND_SOURCE),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("inverse", common.fix(.uint32)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.fix(.float32)), common.inSlot("shared", common.par("SH")), common.inSlot("x1", common.par("XT")), common.inSlot("post", common.fix(.float32)), common.inSlot("comb", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &common.bf_f32 }, .{ .name = "XT", .kind = .ct_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SH", .kind = .io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_exl3_down_reduce_shared_trellis",
        .header = project_rows.ROWS_HELPERS,
        .source_fn = common.srcClean(shared_trellis.REDUCE_SOURCE),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("sc", common.par("SC")), common.inSlot("spart", common.fix(.float32)), common.inSlot("ssvh", common.fix(.float16)), common.inSlot("gate", common.par("T")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SC", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK"), common.fcInt("SNSPLIT") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_exl3_down_reduce_fused_shared",
        .source_fn = common.srcClean(rg_kernels.REDUCE_FUSED_SOURCE),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("sc", common.fix(.float32)), common.inSlot("s_inner", common.par("SI")), common.inSlot("s_svh", common.fix(.float16)), common.inSlot("unit", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &common.floats }, .{ .name = "ST", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats }, .{ .name = "SI", .kind = .io_dtype, .dtypes = &.{ .float16, .float32 } }, common.fcInt("ODIM"), common.fcInt("TOPK"), common.fcInt("S_DOWN_NSPLIT") },
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_exl3_down_reduce_fused_shared_redo",
        .source_fn = common.srcClean(rg_kernels.REDUCE_FUSED_REDO_SOURCE),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("part", common.fix(.float16)), common.inSlot("redo", common.fix(.int32)), common.inSlot("svh", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("sc", common.fix(.float32)), common.inSlot("s_inner", common.par("SI")), common.inSlot("s_svh", common.fix(.float16)), common.inSlot("unit", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &common.floats }, .{ .name = "ST", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats }, .{ .name = "SI", .kind = .io_dtype, .dtypes = &.{ .float16, .float32 } }, common.fcInt("ODIM"), common.fcInt("TOPK"), common.fcInt("S_DOWN_NSPLIT") },
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_exl3_down_reduce_fused_expand",
        .source_fn = common.srcClean(rg_kernels.REDUCE_EXPAND_SOURCE),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("sc", common.fix(.float32)), common.inSlot("s_inner", common.par("SI")), common.inSlot("s_svh", common.fix(.float16)), common.inSlot("unit", common.fix(.float32)), common.inSlot("x1", common.par("XT")), common.inSlot("post", common.fix(.float32)), common.inSlot("comb", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &common.bf_f32 }, .{ .name = "ST", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "XT", .kind = .ct_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SI", .kind = .io_dtype, .dtypes = &.{ .float16, .float32 } }, common.fcInt("ODIM"), common.fcInt("TOPK"), common.fcInt("S_DOWN_NSPLIT") },
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_exl3_down_reduce_fused_shared_lora",
        .source_fn = common.srcClean(rg_kernels.REDUCE_FUSED_LORA_SOURCE),
        .inputs = &.{
            common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)),                         common.inSlot("slots", common.fix(.uint32)),                         common.inSlot("sc", common.fix(.float32)),
            common.inSlot("s_inner", common.par("SI")),   common.inSlot("s_svh", common.fix(.float16)),                       common.inSlot("unit", common.fix(.float32)),                         common.inSlot("mid_d", common.fix(.float32)),
            common.inSlot("b_d", common.par("WT")),       .{ .name = "scale_d", .ty = common.fix(.float32), .scalar = true }, .{ .name = "lora_flags", .ty = common.fix(.int32), .scalar = true }, .{ .name = "rd", .ty = common.fix(.int32), .scalar = true },
        },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.float32} }, .{ .name = "ST", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SI", .kind = .fc_io_dtype, .dtypes = &.{ .float16, .float32 } }, .{ .name = "WT", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("TOPK"), common.fcInt("S_DOWN_NSPLIT") },
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_exl3_down_reduce_fused_expand_lora",
        .source_fn = common.srcClean(rg_kernels.REDUCE_EXPAND_LORA_SOURCE),
        .inputs = &.{
            common.inSlot("inner", common.fix(.float16)),                       common.inSlot("svh", common.fix(.float16)),                          common.inSlot("slots", common.fix(.uint32)),                 common.inSlot("sc", common.fix(.float32)),
            common.inSlot("s_inner", common.par("SI")),                         common.inSlot("s_svh", common.fix(.float16)),                        common.inSlot("unit", common.fix(.float32)),                 common.inSlot("x1", common.par("XT")),
            common.inSlot("post", common.fix(.float32)),                        common.inSlot("comb", common.fix(.float32)),                         common.inSlot("mid_d", common.fix(.float32)),                common.inSlot("b_d", common.par("WT")),
            .{ .name = "scale_d", .ty = common.fix(.float32), .scalar = true }, .{ .name = "lora_flags", .ty = common.fix(.int32), .scalar = true }, .{ .name = "rd", .ty = common.fix(.int32), .scalar = true },
        },
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.float32} }, .{ .name = "ST", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "XT", .kind = .ct_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SI", .kind = .fc_io_dtype, .dtypes = &.{ .float16, .float32 } }, .{ .name = "WT", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("TOPK"), common.fcInt("S_DOWN_NSPLIT") },
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_exl3_prefill_reduce_fused_shared_planes",
        .source_fn = common.srcClean(rg_kernels.PREFILL_REDUCE_PLANES_SOURCE),
        .inputs = &prefill_reduce_ins,
        .outputs = &.{common.outSlot("y", common.fix(.float32))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "ST", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopkFused,
    },
    // 4. Token / Pair / Lane prepare & scatter
    .{
        .name = "sushi_exl3_token_pair_prepare",
        .source = src_f16.TOKEN_PAIR_PREPARE_MULTI_SOURCE,
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots"), common.idxSlot("order") },
        .outputs = &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) },
        .params = &.{ .{ .name = "X", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    .{
        .name = "sushi_exl3_token_pair_unsorted",
        .source_fn = custom.codegenFn(srcTokenPairUnsorted),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) },
        .params = &.{ .{ .name = "X", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    .{
        .name = "sushi_exl3_token_pair_prepare_i8",
        .source = src_i8.TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE,
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots"), common.idxSlot("order") },
        .outputs = &.{ common.outSlot("yg", common.fix(.int8)), common.outSlot("yg_s", common.fix(.float32)), common.outSlot("yu", common.fix(.int8)), common.outSlot("yu_s", common.fix(.float32)) },
        .params = &.{ .{ .name = "X", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    .{
        .name = "sushi_exl3_token_pair_unsorted_i8",
        .source_fn = custom.codegenFn(srcTokenPairUnsortedI8),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{ common.outSlot("yg", common.fix(.int8)), common.outSlot("yg_s", common.fix(.float32)), common.outSlot("yu", common.fix(.int8)), common.outSlot("yu_s", common.fix(.float32)) },
        .params = &.{ .{ .name = "X", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    .{
        .name = "sushi_exl3_token_scatter",
        .source = src_f16.TOKEN_SCATTER_SOURCE,
        .inputs = &.{ common.inSlot("x", common.par("X")), common.idxSlot("order") },
        .outputs = &.{common.outSlot("y", common.par("X"))},
        .params = &.{ .{ .name = "X", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("DIM") },
    },
    .{
        .name = "sushi_exl3_pair_prepare",
        .source = src_fused.PAIR_PREP_SOURCE,
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{common.outSlot("prep", common.fix(.float16))},
        .params = &.{ .{ .name = "X", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    .{
        .name = "sushi_lane_prepare",
        .source = src_fused.LANE_PREP_SOURCE,
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots"), common.idxSlot("order") },
        .outputs = &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) },
        .params = &.{ .{ .name = "X", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    .{
        .name = "sushi_lane_unsorted",
        .source = src_fused.LANE_PREP_UNSORTED_SOURCE,
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) },
        .params = &.{ .{ .name = "X", .kind = .io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    // 5. Window tables & combine & fused prefill stages
    .{
        .name = "sushi_exl3_gpu_windows",
        .source_fn = common.srcClean(sorted_windows.GPU_WINDOW_SOURCE),
        .inputs = &.{ common.inSlot("eids", common.fix(.uint32)), common.idxSlot("order"), common.inSlot("count", common.fix(.uint32)) },
        .outputs = &.{ common.outSlot("starts", common.fix(.uint32)), common.outSlot("nlives", common.fix(.uint32)), common.outSlot("inverse", common.fix(.uint32)) },
        .params = &.{ common.fcInt("WIN"), common.fcInt("EXPERTS") },
        .fc_filter = common.capExperts,
    },
    .{
        .name = "sushi_exl3_rg_windows",
        .source = rg_kernels.GROUP_WINDOW_SOURCE,
        .inputs = &.{ common.inSlot("eids", common.fix(.uint32)), common.idxSlot("order"), common.inSlot("count", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) },
        .outputs = &.{ common.outSlot("starts", common.fix(.uint32)), common.outSlot("nlives", common.fix(.uint32)), common.outSlot("inverse", common.fix(.uint32)), common.outSlot("local", common.fix(.uint32)) },
        .params = &.{ common.fcInt("WIN"), .{ .name = "MAX_EXPERTS", .kind = .ct_int, .ints = &.{512} } },
    },
    .{
        .name = "sushi_exl3_rg_sort_hist",
        .source = rg_kernels.SORT_HIST_SOURCE,
        .inputs = &.{ common.inSlot("slots", common.fix(.uint32)), common.inSlot("params", common.fix(.uint32)) },
        .outputs = &.{common.outSlot("hist", common.fix(.uint32))},
        .params = &.{},
    },
    .{
        .name = "sushi_exl3_rg_sort_scan",
        .source = rg_kernels.SORT_SCAN_SOURCE,
        .inputs = &.{ common.inSlot("hist", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)), common.inSlot("params", common.fix(.uint32)) },
        .outputs = &.{ common.outSlot("offsets", common.fix(.uint32)), common.outSlot("starts", common.fix(.uint32)), common.outSlot("nlives", common.fix(.uint32)) },
        .params = &.{},
    },
    .{
        .name = "sushi_exl3_rg_sort_scatter",
        .source = rg_kernels.SORT_SCATTER_SOURCE,
        .inputs = &.{ common.inSlot("slots", common.fix(.uint32)), common.inSlot("offsets", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)), common.inSlot("params", common.fix(.uint32)) },
        .outputs = &.{ common.outSlot("sorted", common.fix(.uint32)), common.outSlot("order", common.fix(.int32)), common.outSlot("inverse", common.fix(.uint32)), common.outSlot("local", common.fix(.uint32)) },
        .params = &.{},
    },
    .{
        .name = "sushi_exl3_rg_combine",
        .source_fn = custom.codegenFn(srcCombine),
        .source_arg = 0,
        .inputs = &combine_ins_plain,
        .outputs = &.{common.outSlot("y", common.fix(.float16))},
        .params = &.{ common.fcInt("DIM"), common.fcInt("FIRST") },
    },
    .{
        .name = "sushi_exl3_rg_combine_chained",
        .source_fn = custom.codegenFn(srcCombine),
        .source_arg = 1,
        .inputs = &combine_ins_chained,
        .outputs = &.{common.outSlot("y", common.fix(.float16))},
        .params = &.{ common.fcInt("DIM"), common.fcInt("FIRST") },
    },
    .{
        .name = "sushi_exl3_fz_prefill_prep",
        .source_fn = custom.codegenFn(srcFzPrefillPrep),
        .inputs = &.{
            common.inSlot("x", common.fix(.bfloat16)),   common.inSlot("suhg", common.fix(.float16)),   common.inSlot("suhu", common.fix(.float16)),   common.inSlot("slots", common.fix(.uint32)),   common.inSlot("order", common.fix(.int32)),
            common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_suhg", common.fix(.float16)), common.inSlot("s_suhu", common.fix(.float16)), common.inSlot("s_slots", common.fix(.uint32)), common.inSlot("fz_grid", common.fix(.uint32)),
        },
        .outputs = &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)), common.outSlot("s_yg", common.fix(.float16)), common.outSlot("s_yu", common.fix(.float16)) },
        .params = &.{ common.fcInt("IDIM"), common.fcInt("TOPK"), common.fcInt("S_IDIM"), common.fcInt("S_TOPK") },
    },
    .{
        .name = "sushi_exl3_fz_prefill_mid",
        .source_fn = custom.codegenFn(srcFzPrefillMid),
        .inputs = &prefill_mid_ins,
        .outputs = &.{ common.outSlot("yd", common.fix(.float16)), common.outSlot("s_yd", common.fix(.float16)) },
        .params = &.{ common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT"), common.fcInt("S_ODIM"), common.fcInt("S_CLAMP_LIMIT") },
    },
    .{
        .name = "sushi_exl3_fz_prefill_prep_i8",
        .source_fn = custom.codegenFn(srcFzPrefillPrepI8),
        .inputs = &.{
            common.inSlot("x", common.fix(.bfloat16)),   common.inSlot("suhg", common.fix(.float16)),   common.inSlot("suhu", common.fix(.float16)),   common.inSlot("slots", common.fix(.uint32)),   common.inSlot("order", common.fix(.int32)),
            common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_suhg", common.fix(.float16)), common.inSlot("s_suhu", common.fix(.float16)), common.inSlot("s_slots", common.fix(.uint32)), common.inSlot("fz_grid", common.fix(.uint32)),
        },
        .outputs = &.{ common.outSlot("yg", common.fix(.int8)), common.outSlot("yg_s", common.fix(.float32)), common.outSlot("yu", common.fix(.int8)), common.outSlot("yu_s", common.fix(.float32)), common.outSlot("s_yg", common.fix(.int8)), common.outSlot("s_yg_s", common.fix(.float32)), common.outSlot("s_yu", common.fix(.int8)), common.outSlot("s_yu_s", common.fix(.float32)) },
        .params = &.{ common.fcInt("IDIM"), common.fcInt("TOPK"), common.fcInt("S_IDIM"), common.fcInt("S_TOPK") },
    },
    .{
        .name = "sushi_exl3_fz_prefill_mid_i8",
        .source_fn = custom.codegenFn(srcFzPrefillMidI8),
        .inputs = &prefill_mid_ins,
        .outputs = &.{ common.outSlot("yd", common.fix(.int8)), common.outSlot("yd_s", common.fix(.float32)), common.outSlot("s_yd", common.fix(.int8)), common.outSlot("s_yd_s", common.fix(.float32)) },
        .params = &.{ common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT"), common.fcInt("S_ODIM"), common.fcInt("S_CLAMP_LIMIT") },
    },
    .{
        .name = "sushi_exl3_fz_prefill_prep_shared_i8",
        .source_fn = custom.codegenFn(srcFzPrefillPrepSharedI8),
        .inputs = &.{
            common.inSlot("x", common.fix(.bfloat16)),   common.inSlot("suhg", common.fix(.float16)),   common.inSlot("suhu", common.fix(.float16)),   common.inSlot("slots", common.fix(.uint32)),   common.inSlot("order", common.fix(.int32)),
            common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_suhg", common.fix(.float16)), common.inSlot("s_suhu", common.fix(.float16)), common.inSlot("s_slots", common.fix(.uint32)), common.inSlot("fz_grid", common.fix(.uint32)),
        },
        .outputs = &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)), common.outSlot("s_yg", common.fix(.int8)), common.outSlot("s_yg_s", common.fix(.float32)), common.outSlot("s_yu", common.fix(.int8)), common.outSlot("s_yu_s", common.fix(.float32)) },
        .params = &.{ common.fcInt("IDIM"), common.fcInt("TOPK"), common.fcInt("S_IDIM"), common.fcInt("S_TOPK") },
    },
    .{
        .name = "sushi_exl3_fz_prefill_mid_shared_i8",
        .source_fn = custom.codegenFn(srcFzPrefillMidSharedI8),
        .inputs = &prefill_mid_ins,
        .outputs = &.{ common.outSlot("yd", common.fix(.float16)), common.outSlot("s_yd", common.fix(.int8)), common.outSlot("s_yd_s", common.fix(.float32)) },
        .params = &.{ common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT"), common.fcInt("S_ODIM"), common.fcInt("S_CLAMP_LIMIT") },
    },
};

const gemm_smat_p = common.nhwParams(&.{ .{ .name = "WIN", .kind = .ct_int, .ints = &.{ 16, 32 } }, common.fcInt("IDIM"), common.fcInt("ODIM") });

const gemv_idx_p = common.nhwParams(&.{ common.fcInt("IDIM"), common.fcInt("ODIM") });

const down_fused_p = common.nhwParams(&.{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("FUNNEL") });

const pair_gemv_p = common.nhwParams(&.{ .{ .name = "X", .kind = .io_dtype, .dtypes = &common.floats }, common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("FUNNEL") });

const pair_prep_gemv_p = common.nhwParams(&.{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("FUNNEL") });

const down_prep_p = common.nhwParams(&.{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("FUNNEL") });

fn pairGroupedParams(comptime g: i32, comptime otpts: []const i32, comptime prepared: bool) [if (prepared) 9 else 10]ParamSpec {
    if (prepared) {
        return .{
            common.fcInt("NHW"),
            .{ .name = "GROUP", .kind = .ct_int, .ints = &.{g} },
            common.fcIntIn("OTPT", otpts),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("NSPLIT"),
            common.fcInt("TOPK"),
            common.fcInt("FUNNEL"),
            common.fcInt("NSLOTS"),
        };
    }
    return .{
        common.fcInt("NHW"),
        .{ .name = "X", .kind = .io_dtype, .dtypes = &common.bf_f16 },
        .{ .name = "GROUP", .kind = .ct_int, .ints = &.{g} },
        common.fcIntIn("OTPT", otpts),
        common.fcInt("IDIM"),
        common.fcInt("ODIM"),
        common.fcInt("NSPLIT"),
        common.fcInt("TOPK"),
        common.fcInt("FUNNEL"),
        common.fcInt("NSLOTS"),
    };
}

fn downGroupedParams(comptime g: i32, comptime otpts: []const i32) [7]ParamSpec {
    return .{
        common.fcInt("NHW"),
        .{ .name = "GROUP", .kind = .ct_int, .ints = &.{g} },
        common.fcIntIn("OTPT", otpts),
        common.fcInt("IDIM"),
        common.fcInt("ODIM"),
        common.fcInt("FUNNEL"),
        common.fcInt("NSLOTS"),
    };
}

const pg_g2_p = pairGroupedParams(2, &.{ 1, 2 }, false);

const ppg_g2_p = pairGroupedParams(2, &.{ 1, 2 }, true);

const dpg_g2_p = downGroupedParams(2, &.{ 1, 2 });

const clamped_md_p = common.nhwParams(&.{ common.fcIntIn("OTPT", &.{ 1, 4, 8 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT") });

const coop_t1_p = common.nhwParams(&.{ .{ .name = "TILES", .kind = .ct_int, .ints = &.{1} }, common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSLOTS"), common.fcInt("SERIAL_REDUCTION") });

const coop_t2_p = common.nhwParams(&.{ .{ .name = "TILES", .kind = .ct_int, .ints = &.{2} }, common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSLOTS"), common.fcInt("SERIAL_REDUCTION") });

pub const single_simd_specs =
    common.pairCodecSpecs("sushi_exl3_k4_gemm_sorted", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(src_f16.GEMM_SORTED_SOURCE), &common.gemm_ins, &common.gemm_outs, &common.gemm_sorted_p) ++
    common.pairCodecSpecs("sushi_exl3_k4_gemm_sorted_tm", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(src_f16.GEMM_SORTED_TM_SOURCE), &common.gemm_ins, &common.gemm_outs, &common.gemm_sorted_p) ++
    common.pairCodecSpecs("sushi_exl3_k4_gemm_simdmat", false, common.hdr_scalar_smat, common.hdr_pair1_smat, common.srcSingleClean(src_f16.GEMM_SIMDMAT_SOURCE), &common.gemm_ins, &common.gemm_outs, &gemm_smat_p) ++
    common.pairCodecSpecs("sushi_exl3_k4_gemm_simdmat_tm", false, common.hdr_scalar_smat, common.hdr_pair1_smat, common.srcSingleClean(src_f16.GEMM_SIMDMAT_TM_SOURCE), &common.gemm_ins, &common.gemm_outs, &gemm_smat_p) ++
    common.pairCodecSpecs("sushi_exl3_k4_mul1_gemv_indexed", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(src_fused.INDEXED_COOP_SOURCE), &.{ common.inSlot("x", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &gemv_idx_p) ++
    common.pairCodecSpecs("sushi_exl3_indexed_pair_coop", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(src_fused.INDEXED_PAIR_COOP_SOURCE), &.{ common.inSlot("xg", common.fix(.float16)), common.inSlot("xu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.idxSlot("slots") }, &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) }, &gemv_idx_p) ++
    common.pairCodecSpecsFiltered("sushi_exl3_k4_down_fused", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(src_fused.DOWN_FUSED_SOURCE), &.{ common.inSlot("ig", common.fix(.float32)), common.inSlot("iu", common.fix(.float32)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)) }, &.{common.outSlot("y", common.fix(.float16))}, &down_fused_p, common.capDownPrepared) ++
    common.pairCodecSpecsFiltered("sushi_exl3_pair_gemv", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(src_fused.PAIR_GEMV_SOURCE), &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)) }, &pair_gemv_p, common.capPairPrepared) ++
    common.pairCodecSpecsFiltered("sushi_exl3_pair_gemv_prepared", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(src_fused.PAIR_GEMV_PREPARED_SOURCE), &.{ common.inSlot("prep", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)) }, &pair_prep_gemv_p, common.capPairPrepared) ++
    common.pairCodecSpecsFiltered("sushi_exl3_down_prepared", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(src_fused.DOWN_PREPARED_SOURCE), &.{ common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{common.outSlot("y", common.fix(.float16))}, &down_prep_p, common.capDownPrepared) ++
    common.pairCodecSpecs("sushi_exl3_pair_gemv_grouped_g2", false, common.hdr_scalar, common.hdr_pair1, if (custom.is_codegen) common.srcSingleClean(src_fused.pairGroupedSource(2)) else null, &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)) }, &pg_g2_p) ++
    common.pairCodecSpecs("sushi_exl3_pair_gemv_prepared_grouped_g2", false, common.hdr_scalar, common.hdr_pair1, if (custom.is_codegen) common.srcSingleClean(src_fused.pairPreparedGroupedSource(2)) else null, &.{ common.inSlot("prep", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)) }, &ppg_g2_p) ++
    common.pairCodecSpecs("sushi_exl3_down_prepared_grouped_g2", false, common.hdr_scalar, common.hdr_pair1, if (custom.is_codegen) common.srcSingleClean(src_fused.downGroupedSource(2)) else null, &.{ common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{common.outSlot("y", common.fix(.float16))}, &dpg_g2_p) ++
    common.pairCodecSpecs("sushi_lane_pair", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(src_fused.LANE_PAIR_SOURCE), &.{ common.inSlot("xg", common.fix(.float16)), common.inSlot("xu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.idxSlot("slots") }, &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) }, &gemv_idx_p) ++
    common.pairCodecSpecs("sushi_lane_pair_one", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(src_fused.ONE_ROW_PAIR_SOURCE), &.{ common.inSlot("xg", common.fix(.float16)), common.inSlot("xu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.idxSlot("slots") }, &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) }, &gemv_idx_p) ++
    common.pairCodecSpecs("sushi_down_lane_coop", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(src_fused.DOWN_LANE_COOP_SOURCE), &.{ common.inSlot("x", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &gemv_idx_p) ++
    common.pairCodecSpecs("sushi_down_one", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(src_fused.ONE_ROW_COOP_SOURCE), &.{ common.inSlot("x", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &gemv_idx_p) ++
    common.pairCodecSpecsFiltered("sushi_exl3_clamped_middle_down", false, common.hdr_scalar, common.hdr_pair1, custom.codegenFn(srcClampedMidDown), &.{ common.inSlot("ig", common.fix(.float16)), common.inSlot("iu", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &clamped_md_p, common.capClampedMidDown) ++
    common.pairCodecSpecs("sushi_exl3_group2", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(coop_rows2.SOURCE), &.{ common.inSlot("x", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &coop_t1_p) ++
    common.pairCodecSpecs("sushi_exl3_group2_tile2_lane", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(coop_rows2.LANE_TILED_SOURCE), &.{ common.inSlot("x", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &coop_t2_p) ++
    common.pairCodecSpecs("sushi_exl3_group3_tile2_lane", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(coop_rows2.LANE_THREE_SOURCE), &.{ common.inSlot("x", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &coop_t2_p) ++
    common.pairCodecSpecs("sushi_exl3_pair_group2", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(coop_rows2.PAIR_SOURCE), &.{ common.inSlot("xg", common.fix(.float16)), common.inSlot("xu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.idxSlot("slots") }, &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) }, &coop_t1_p) ++
    common.pairCodecSpecs("sushi_exl3_pair_group2_tile2_lane", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(coop_rows2.LANE_TILED_PAIR_SOURCE), &.{ common.inSlot("xg", common.fix(.float16)), common.inSlot("xu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.idxSlot("slots") }, &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) }, &coop_t2_p) ++
    common.pairCodecSpecs("sushi_exl3_pair_group3_tile2_lane", false, common.hdr_scalar, common.hdr_pair1, common.srcSingleClean(coop_rows2.LANE_THREE_PAIR_SOURCE), &.{ common.inSlot("xg", common.fix(.float16)), common.inSlot("xu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.idxSlot("slots") }, &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) }, &coop_t2_p);

pub const static_simd_specs = common.foldResidentFusedSpecs(&static_simd_specs_base, true);
