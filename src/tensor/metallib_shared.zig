//! Shared Sushi Cooler custom kernels catalog (`sushi.metallib`).
//! Covers every shared custom kernel across `src/*.zig` and `src/tensor/matmul.zig`.
//! Single source of truth for both `gen-metallib` and runtime `kernel.zig` resolution.

const std = @import("std");
const custom = @import("metallib_custom.zig");
const matmul = @import("matmul.zig");
const hc = @import("../hc_kernels.zig");
const sparse = @import("../sparse_select.zig");
const sampler = @import("../sampler_draw.zig");
const trunk = @import("../trunk.zig");
const attn = @import("../attn_kernels.zig");
const router = @import("../moe_router.zig");
const stream_compute = @import("../moe_stream_compute.zig");
const gqmv = @import("../moe_gqmv.zig");
const expert_bf16 = @import("../expert_bf16_kernels.zig");
const fast8_dense = @import("../fast8_dense.zig");
const fast6_dense = @import("../fast6_dense.zig");
const fp8 = @import("../fp8_block.zig");
const fp8_int8 = @import("../fp8_int8_nax.zig");
const mtp = @import("../mtp.zig");
const mtp_dense = @import("../mtp_dense_rows.zig");
const mtp_qmv = @import("../mtp_qmv.zig");
const verify_moe = @import("../verify_moe.zig");
const verify_qmm = @import("../verify_qmm.zig");
const affine_int8 = @import("../affine_int8_nax.zig");
const dflash_conv = @import("../dflash_conv.zig");
const dflash_qmv = @import("../dflash_qmv.zig");
const kv_quant = @import("../kv_quant.zig");
const loop_ops = @import("loop_ops.zig");

const KernelSpec = custom.KernelSpec;
const ParamSpec = custom.ParamSpec;
const InputSlot = custom.InputSlot;
const OutputSlot = custom.OutputSlot;
const CtVal = custom.CtVal;
const Dtype = custom.Dtype;

const floats = [_]Dtype{ .bfloat16, .float16, .float32 };
const f16s = [_]Dtype{ .bfloat16, .float16 };
const i32_u32 = [_]Dtype{ .int32, .uint32 };

fn fix(d: Dtype) custom.TypeRef {
    return .{ .fixed = d };
}
fn par(n: []const u8) custom.TypeRef {
    return .{ .param = n };
}

fn ci(v: i32) CtVal {
    return .{ .int = v };
}
fn cd(d: Dtype) CtVal {
    return .{ .dtype = d };
}

// ── Filters ──

fn findIntTarg(targs: []const custom.RuntimeTarg, name: []const u8) ?i32 {
    for (targs) |ta| {
        if (std.mem.eql(u8, ta.name, name)) {
            return switch (ta.value) {
                .int => |v| v,
                .boolean => |b| @intFromBool(b),
                .dtype => null,
            };
        }
    }
    return null;
}

fn isPow2Range(v: i32, lo: i32, hi: i32) bool {
    return v >= lo and v <= hi and (v & (v - 1)) == 0;
}

fn hcMixFcFilter(targs: []const custom.RuntimeTarg) bool {
    const tg = findIntTarg(targs, "TG") orelse return false;
    const r = findIntTarg(targs, "R") orelse return false;
    const m = findIntTarg(targs, "M") orelse return false;
    return tg >= 32 and tg <= 1024 and @rem(tg, 32) == 0 and r * m <= tg;
}

fn hcPrefillUpMixFcFilter(targs: []const custom.RuntimeTarg) bool {
    const r = findIntTarg(targs, "R") orelse return false;
    const h = findIntTarg(targs, "H") orelse return false;
    return r > 0 and @rem(r, 64) == 0 and h > 0 and @rem(h, 16) == 0;
}

fn hcIdentFilter(vals: []const CtVal) bool {
    // vals: [T, WT]
    return vals[1].dtype == vals[0].dtype or vals[0].dtype == .float32;
}

fn indexScoresFcFilter(targs: []const custom.RuntimeTarg) bool {
    const qs_cap = findIntTarg(targs, "QS_CAP") orelse return false;
    const ih = findIntTarg(targs, "IH") orelse return false;
    const ihd = findIntTarg(targs, "IHD") orelse return false;
    return ih >= 1 and ih <= 64 and ihd >= 1 and ihd <= 128 and @as(i64, ih) * @as(i64, ihd) <= @as(i64, qs_cap);
}

fn qsaQsplitFcFilter(targs: []const custom.RuntimeTarg) bool {
    const nsg = findIntTarg(targs, "NSG") orelse return false;
    const nsgt = findIntTarg(targs, "NSGT") orelse return false;
    const ratio = findIntTarg(targs, "RATIO") orelse return false;
    const gs = findIntTarg(targs, "GS") orelse return false;
    const dk = findIntTarg(targs, "DK") orelse return false;
    const dv = findIntTarg(targs, "DV") orelse return false;
    return nsg >= 1 and nsgt >= nsg and nsgt <= 32 and ratio >= 1 and
        dk >= 8 and dk <= 256 and @rem(dk, 8) == 0 and
        dv >= 8 and dv <= 256 and @rem(dv, 8) == 0 and
        gs >= 8 and @rem(gs, 8) == 0 and @rem(dk, gs) == 0 and @rem(dv, gs) == 0;
}

fn gqmvPlainFilter(vals: []const CtVal) bool {
    // vals: [T, ST]
    const t = vals[0].dtype;
    const st = vals[1].dtype;
    return st == t or t == .float32;
}

fn gqmvAffineBaseOk(targs: []const custom.RuntimeTarg) bool {
    const bits = findIntTarg(targs, "BITS") orelse return false;
    const gs = findIntTarg(targs, "GS") orelse return false;
    const vpw: i32 = switch (bits) {
        2 => 16,
        3, 4 => 8,
        8 => 4,
        else => return false,
    };
    return gs > 0 and @rem(gs, vpw) == 0;
}

fn gqmvGateUpFcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!gqmvAffineBaseOk(targs)) return false;
    const kp = findIntTarg(targs, "KP") orelse return false;
    return kp >= 1 and kp <= 64 * 32;
}

fn gqmvGateUpRowsFcFilter(targs: []const custom.RuntimeTarg) bool {
    const topk = findIntTarg(targs, "TOPK") orelse return false;
    return gqmvGateUpFcFilter(targs) and topk >= 1;
}

fn gqmvDownRedFcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!gqmvAffineBaseOk(targs)) return false;
    const topk = findIntTarg(targs, "TOPK") orelse return false;
    const rows = findIntTarg(targs, "ROWS") orelse return false;
    const lpr = findIntTarg(targs, "LPR") orelse return false;
    const kp = findIntTarg(targs, "KP") orelse return false;
    return topk >= 1 and topk <= 32 and rows >= 1 and rows <= 4 and
        isPow2Range(lpr, 1, 32) and @divExact(32, lpr) == rows and
        kp >= 1 and kp <= 64 * lpr;
}

fn qmvRowsFcFilter(targs: []const custom.RuntimeTarg) bool {
    const bits = findIntTarg(targs, "BITS") orelse return false;
    const gs = findIntTarg(targs, "GS") orelse return false;
    const vpt: i32 = switch (bits) {
        2 => 32,
        3, 4 => 16,
        8 => 8,
        else => return false,
    };
    return gs > 0 and @rem(gs, vpt) == 0;
}

fn expertBf16GateUpFcFilter(targs: []const custom.RuntimeTarg) bool {
    const topk = findIntTarg(targs, "TOPK") orelse return false;
    const ndim = findIntTarg(targs, "NDIM") orelse return false;
    const kdim = findIntTarg(targs, "KDIM") orelse return false;
    const lpr = findIntTarg(targs, "LPR") orelse return false;
    const sgs = findIntTarg(targs, "SGS") orelse return false;
    return topk >= 1 and ndim >= 1 and kdim >= 8 and @rem(kdim, 8) == 0 and
        isPow2Range(lpr, 1, 32) and sgs >= 1 and sgs <= 32;
}

fn expertBf16ResGateUpFcFilter(targs: []const custom.RuntimeTarg) bool {
    const topk = findIntTarg(targs, "TOPK") orelse return false;
    const ndim = findIntTarg(targs, "NDIM") orelse return false;
    const kdim = findIntTarg(targs, "KDIM") orelse return false;
    const sgs = findIntTarg(targs, "SGS") orelse return false;
    const gs4 = findIntTarg(targs, "GSTRIDE_4") orelse return false;
    const us4 = findIntTarg(targs, "USTRIDE_4") orelse return false;
    const experts = findIntTarg(targs, "EXPERTS") orelse return false;
    return topk >= 1 and ndim >= 1 and kdim >= 8 and @rem(kdim, 4) == 0 and
        sgs >= 1 and sgs <= 32 and gs4 >= 1 and us4 >= 1 and experts >= 1 and experts < (1 << 22);
}

fn expertBf16DownRedRegFcFilter(targs: []const custom.RuntimeTarg) bool {
    const topk = findIntTarg(targs, "TOPK") orelse return false;
    const ndim = findIntTarg(targs, "NDIM") orelse return false;
    const kdim = findIntTarg(targs, "KDIM") orelse return false;
    const sgs = findIntTarg(targs, "SGS") orelse return false;
    const ssg = findIntTarg(targs, "SSG") orelse return false;
    const ds4 = findIntTarg(targs, "DSTRIDE_4") orelse return false;
    const experts = findIntTarg(targs, "EXPERTS") orelse return false;
    return topk >= 1 and topk <= 32 and ndim >= 1 and kdim >= 8 and @rem(kdim, 4) == 0 and
        sgs >= 1 and sgs <= 32 and ssg >= 1 and ssg <= 32 and (ssg == 1 or sgs == ssg) and
        ds4 >= 1 and experts >= 0 and experts < (1 << 22);
}

fn expertBf16RoutePackFcFilter(targs: []const custom.RuntimeTarg) bool {
    const experts = findIntTarg(targs, "EXPERTS") orelse return false;
    return experts >= 1 and experts < (1 << 22);
}

fn expertBf16ResGateUpGroupedFcFilter(targs: []const custom.RuntimeTarg) bool {
    const topk = findIntTarg(targs, "TOPK") orelse return false;
    const ndim = findIntTarg(targs, "NDIM") orelse return false;
    const kdim = findIntTarg(targs, "KDIM") orelse return false;
    const sgs = findIntTarg(targs, "SGS") orelse return false;
    const gs4 = findIntTarg(targs, "GSTRIDE_4") orelse return false;
    const us4 = findIntTarg(targs, "USTRIDE_4") orelse return false;
    const experts = findIntTarg(targs, "EXPERTS") orelse return false;
    return topk >= 1 and ndim >= 1 and kdim >= 8 and @rem(kdim, 4) == 0 and
        sgs >= 1 and sgs <= 32 and gs4 >= 1 and us4 >= 1 and experts >= 1 and experts < (1 << 22);
}

fn expertBf16ResDownGroupedFcFilter(targs: []const custom.RuntimeTarg) bool {
    const ndim = findIntTarg(targs, "NDIM") orelse return false;
    const kdim = findIntTarg(targs, "KDIM") orelse return false;
    const sgs = findIntTarg(targs, "SGS") orelse return false;
    const ds4 = findIntTarg(targs, "DSTRIDE_4") orelse return false;
    const experts = findIntTarg(targs, "EXPERTS") orelse return false;
    return ndim >= 1 and kdim >= 8 and @rem(kdim, 4) == 0 and
        sgs >= 1 and sgs <= 32 and ds4 >= 1 and experts >= 1 and experts < (1 << 22);
}

fn expertBf16WeightedSumFcFilter(targs: []const custom.RuntimeTarg) bool {
    const topk = findIntTarg(targs, "TOPK") orelse return false;
    const ndim = findIntTarg(targs, "NDIM") orelse return false;
    return topk >= 1 and ndim >= 8 and @rem(ndim, 4) == 0;
}

fn expertBf16DownRedFcFilter(targs: []const custom.RuntimeTarg) bool {
    const topk = findIntTarg(targs, "TOPK") orelse return false;
    const ndim = findIntTarg(targs, "NDIM") orelse return false;
    const kdim = findIntTarg(targs, "KDIM") orelse return false;
    const lpr = findIntTarg(targs, "LPR") orelse return false;
    const npt = findIntTarg(targs, "NPT") orelse return false;
    const ssg = findIntTarg(targs, "SSG") orelse return false;
    const stage = findIntTarg(targs, "STAGE") orelse return false;
    if (topk < 1 or ndim < 1 or npt < 1 or kdim < 8 or @rem(kdim, 8) != 0) return false;
    if (!isPow2Range(lpr, 1, 32) or ssg < 1 or ssg > 32 or @rem(topk, ssg) != 0) return false;
    const blk: i64 = @as(i64, @divExact(32, lpr)) * @as(i64, npt);
    if (blk > 1024 or @as(i64, topk) * blk > 1024) return false;
    if (stage != 0 and @as(i64, ssg) * @as(i64, @divExact(kdim, 8)) > 512) return false;
    return true;
}

fn vqmmBitsOk(bits: i32) bool {
    return bits == 4 or bits == 5 or bits == 6 or bits == 8;
}

fn vqmmKsFcFilter(targs: []const custom.RuntimeTarg) bool {
    const gs = findIntTarg(targs, "GS") orelse return false;
    const bits = findIntTarg(targs, "BITS") orelse return false;
    const k_parts = findIntTarg(targs, "K_PARTS") orelse return false;
    return gs > 0 and vqmmBitsOk(bits) and k_parts >= 1 and k_parts <= 8;
}

fn vqmmMsgFcFilter(targs: []const custom.RuntimeTarg) bool {
    const gs = findIntTarg(targs, "GS") orelse return false;
    const bits = findIntTarg(targs, "BITS") orelse return false;
    const nsg = findIntTarg(targs, "NSG") orelse return false;
    return gs > 0 and vqmmBitsOk(bits) and nsg >= 1;
}

fn vqmmNaxFcFilter(targs: []const custom.RuntimeTarg) bool {
    const gs = findIntTarg(targs, "GS") orelse return false;
    const bits = findIntTarg(targs, "BITS") orelse return false;
    const kconst = findIntTarg(targs, "KCONST") orelse return false;
    return gs > 0 and (bits == 3 or vqmmBitsOk(bits)) and kconst > 0 and @rem(kconst, gs) == 0;
}

fn routerGateFcFilter(targs: []const custom.RuntimeTarg) bool {
    var tx: ?Dtype = null;
    var tout: ?Dtype = null;
    for (targs) |t| {
        if (t.value != .dtype) continue;
        if (std.mem.eql(u8, t.name, "TX")) tx = t.value.dtype;
        if (std.mem.eql(u8, t.name, "TOUT")) tout = t.value.dtype;
    }
    return tx != null and tout != null and tx.? == tout.?;
}

fn fp8GemvFcFilter(targs: []const custom.RuntimeTarg) bool {
    const sgs = findIntTarg(targs, "SGS") orelse return false;
    const k = findIntTarg(targs, "K") orelse return false;
    const tp = findIntTarg(targs, "TP") orelse return false;
    const p0 = findIntTarg(targs, "P0") orelse return false;
    const p1 = findIntTarg(targs, "P1") orelse return false;
    const p2 = findIntTarg(targs, "P2") orelse return false;
    return sgs >= 1 and sgs <= 32 and k > 0 and @rem(k, 128) == 0 and tp >= 1 and
        p0 >= 0 and p1 >= 0 and p2 >= 0 and (@as(i64, p0) + @as(i64, p1) + @as(i64, p2)) > 0;
}

fn samplerDrawFcFilter(targs: []const custom.RuntimeTarg) bool {
    const v = findIntTarg(targs, "V") orelse return false;
    return v >= 1;
}

fn mtpQmvTileFcFilter(targs: []const custom.RuntimeTarg) bool {
    const m = findIntTarg(targs, "M") orelse return false;
    const gs = findIntTarg(targs, "GS") orelse return false;
    const fast = findIntTarg(targs, "FAST") orelse return false;
    const rps = findIntTarg(targs, "RPS") orelse return false;
    const pair_ok = (fast == 1 and rps == 2) or (fast == 0 and rps == 4);
    const vpt: i32 = if (fast != 0) 8 else 4;
    return pair_ok and m >= 1 and gs >= vpt and @rem(gs, vpt) == 0;
}

fn dflashGateUpActFcFilter(targs: []const custom.RuntimeTarg) bool {
    const m = findIntTarg(targs, "M") orelse return false;
    const n = findIntTarg(targs, "N") orelse return false;
    const k = findIntTarg(targs, "K") orelse return false;
    return m >= 1 and n >= 1 and k >= 64 and @rem(k, 64) == 0;
}

fn mtpQmvStreamFcFilter(targs: []const custom.RuntimeTarg) bool {
    const m = findIntTarg(targs, "M") orelse return false;
    const n = findIntTarg(targs, "N") orelse return false;
    const k = findIntTarg(targs, "K") orelse return false;
    const gs = findIntTarg(targs, "GS") orelse return false;
    const sg = findIntTarg(targs, "SG") orelse return false;
    const split = findIntTarg(targs, "SPLIT") orelse return false;
    return m >= 1 and n >= 1 and k >= 256 and @rem(k, 256) == 0 and
        gs >= 8 and @rem(gs, 8) == 0 and sg >= 1 and sg <= 32 and
        (split == 0 or (sg >= 2 and @rem(sg, 2) == 0));
}

// ── Dynamic source builders (build-time only) ──

fn replaceAllAlloc(a: std.mem.Allocator, src: []const u8, needle: []const u8, rep: []const u8) ![]u8 {
    return std.mem.replaceOwned(u8, a, src, needle, rep);
}

fn vqmmFcClean(a: std.mem.Allocator, raw: []const u8) ![]const u8 {
    var s = try replaceAllAlloc(a, raw, "if constexpr (", "if (");
    s = try replaceAllAlloc(a, s, "partials[K_PARTS * ", "partials[8 * ");
    s = try replaceAllAlloc(a, s, "constexpr int K = KCONST;", "const int K = KCONST;");
    s = try replaceAllAlloc(a, s, "constexpr int K_bytes = K * BITS / 8;", "const int K_bytes = K * BITS / 8;");
    s = try replaceAllAlloc(a, s, "constexpr int K_by_gs = K / GS;", "const int K_by_gs = K / GS;");
    s = try replaceAllAlloc(a, s, "constexpr int K_chunk = K / NSG;", "const int K_chunk = K / NSG;");
    s = try replaceAllAlloc(a, s, "static_assert(BITS == 8, \"unsupported NAX affine width\");", "");
    return s;
}

fn vqmmKsSource(a: std.mem.Allocator, arg: usize) ![]const u8 {
    const m = arg / 16;
    const bn = arg % 16;
    return vqmmFcClean(a, try verify_qmm.verifyQmmSource(a, m, bn));
}

fn vqmmMsgSource(a: std.mem.Allocator, arg: usize) ![]const u8 {
    return vqmmFcClean(a, try verify_qmm.verifyQmmMsgSource(a, arg, @intCast(verify_qmm.vqmmMsgBn(@intCast(arg)))));
}

fn vqmmNaxSource(a: std.mem.Allocator, _: usize) ![]const u8 {
    return vqmmFcClean(a, verify_qmm.VQMM_NAX_SOURCE);
}

const attn_pd_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("T") },
    .{ .name = "k", .ty = par("T") },
    .{ .name = "v", .ty = par("T") },
    .{ .name = "scl", .ty = fix(.float32) },
    .{ .name = "win", .ty = fix(.int32) },
    .{ .name = "kr", .ty = fix(.int32) },
    .{ .name = "phase", .ty = fix(.int32) },
    .{ .name = "m_in", .ty = fix(.float32) },
    .{ .name = "l_in", .ty = fix(.float32) },
    .{ .name = "o_in", .ty = fix(.float32) },
    .{ .name = "mask", .ty = fix(.bool_) },
    .{ .name = "skip", .ty = fix(.bool_) },
    .{ .name = "sinks", .ty = fix(.float32) },
};

const attn_pd_outs = [_]OutputSlot{
    .{ .name = "out", .ty = par("T") },
    .{ .name = "m_out", .ty = fix(.float32) },
    .{ .name = "l_out", .ty = fix(.float32) },
    .{ .name = "o_out", .ty = fix(.float32) },
};

const fp8_ins_x = [_]InputSlot{
    .{ .name = "x", .ty = par("T") },
    .{ .name = "w", .ty = fix(.uint8) },
    .{ .name = "scales", .ty = fix(.float32) },
};

const fp8_ins_dq = [_]InputSlot{
    .{ .name = "w", .ty = fix(.uint8) },
    .{ .name = "scales", .ty = fix(.float32) },
};

const fp8_outs_1 = [_]OutputSlot{.{ .name = "y", .ty = par("T") }};
const fp8_outs_3 = [_]OutputSlot{
    .{ .name = "yq", .ty = par("T") },
    .{ .name = "yk", .ty = par("T") },
    .{ .name = "yv", .ty = par("T") },
};

const fp8_common_fcs = [_]ParamSpec{
    .{ .name = "K", .kind = .fc_int },
    .{ .name = "TP", .kind = .fc_int },
    .{ .name = "P0", .kind = .fc_int },
    .{ .name = "P1", .kind = .fc_int },
    .{ .name = "P2", .kind = .fc_int },
    .{ .name = "BPR", .kind = .fc_int },
    .{ .name = "VSB", .kind = .fc_int },
};

const vqmm_ins = [_]InputSlot{
    .{ .name = "x", .ty = par("T") },
    .{ .name = "w_q", .ty = fix(.uint32) },
    .{ .name = "scales", .ty = par("T") },
    .{ .name = "biases", .ty = par("T") },
    .{ .name = "K_size", .ty = fix(.int32), .scalar = true },
    .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
};

const vqmm_outs = [_]OutputSlot{.{ .name = "y", .ty = par("T") }};

const vqmm_ks_specs: [18]KernelSpec = blk: {
    var out: [18]KernelSpec = undefined;
    var idx: usize = 0;
    for (2..8) |m| {
        for ([_]usize{ 2, 4, 8 }) |bn| {
            out[idx] = .{
                .name = std.fmt.comptimePrint("sushi_vqmm_ks_m{d}_n{d}", .{ m, bn }),
                .source_fn = custom.codegenFn(vqmmKsSource),
                .source_arg = m * 16 + bn,
                .inputs = &vqmm_ins,
                .outputs = &vqmm_outs,
                .params = &.{
                    .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
                    .{ .name = "GS", .kind = .fc_int },
                    .{ .name = "BITS", .kind = .fc_int },
                    .{ .name = "K_PARTS", .kind = .fc_int },
                },
                .fc_filter = vqmmKsFcFilter,
            };
            idx += 1;
        }
    }
    break :blk out;
};

const vqmm_msg_specs: [6]KernelSpec = blk: {
    var out: [6]KernelSpec = undefined;
    for (2..8, 0..) |m, idx| {
        out[idx] = .{
            .name = std.fmt.comptimePrint("sushi_vqmm_msg_m{d}", .{m}),
            .source_fn = custom.codegenFn(vqmmMsgSource),
            .source_arg = m,
            .inputs = &vqmm_ins,
            .outputs = &vqmm_outs,
            .params = &.{
                .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
                .{ .name = "GS", .kind = .fc_int },
                .{ .name = "BITS", .kind = .fc_int },
                .{ .name = "NSG", .kind = .fc_int },
            },
            .fc_filter = vqmmMsgFcFilter,
        };
    }
    break :blk out;
};

const static_specs = [_]KernelSpec{
    // ── src/tensor/matmul.zig ──
    .{
        .name = "sushi_group_splitk_accum",
        .source = matmul.group_accum_source,
        .inputs = &.{.{ .name = "parts", .ty = fix(.float32) }},
        .outputs = &.{.{ .name = "out", .ty = par("OUT_T") }},
        .params = &.{
            .{ .name = "PARTS", .kind = .fc_int },
            .{ .name = "MN", .kind = .fc_int },
            .{ .name = "OUT_T", .kind = .ct_dtype, .dtypes = &floats },
        },
    },

    // ── src/hc_kernels.zig (5 shared kernels; DSv41-only HC kernels live in src/dsv41/metallib.zig) ──
    .{
        .name = "sushi_hc_mix",
        .header = hc.HC_HEADER,
        .source = hc.HC_MIX_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("XDT") },
            .{ .name = "fn", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "z", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "M", .kind = .fc_int, .ints = &.{ 1, 4, 8, 12 } },
            .{ .name = "HC", .kind = .fc_int, .ints = &.{ 2, 4, 8 } },
            .{ .name = "XDT", .kind = .io_dtype, .dtypes = &floats },
        },
        .fc_filter = hcMixFcFilter,
    },
    .{
        .name = "hc_ident_norm",
        .source = hc.HC_IDENT_NORM_SOURCE,
        .inputs = &.{
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w", .ty = par("WT") },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "h_out", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ZW", .kind = .fc_int },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
            .{ .name = "WT", .kind = .io_dtype, .dtypes = &floats },
        },
        .filter = hcIdentFilter,
    },
    .{
        .name = "hc_ident_head",
        .source = hc.HC_IDENT_HEAD_SOURCE,
        .inputs = &.{
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w", .ty = par("WT") },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "h_out", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ZW", .kind = .fc_int },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
            .{ .name = "WT", .kind = .io_dtype, .dtypes = &floats },
        },
        .filter = hcIdentFilter,
    },
    .{
        .name = "hc_ident_expand",
        .source = hc.HC_IDENT_EXPAND_SOURCE,
        .inputs = &.{
            .{ .name = "h", .ty = fix(.float32) },
            .{ .name = "y", .ty = par("YDT") },
            .{ .name = "post", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "YDT", .kind = .io_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "hc_ident_mix_expand",
        .header = hc.HC_HEADER,
        .source = hc.HC_IDENT_MIX_EXPAND_SOURCE,
        .inputs = &.{
            .{ .name = "h", .ty = fix(.float32) },
            .{ .name = "y", .ty = par("YDT") },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "fn", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "m", .ty = fix(.float32) },
            .{ .name = "z", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "M", .kind = .fc_int, .ints = &.{ 1, 4, 8, 12 } },
            .{ .name = "HC", .kind = .fc_int, .ints = &.{ 2, 4, 8 } },
            .{ .name = "YDT", .kind = .io_dtype, .dtypes = &floats },
        },
        .fc_filter = hcMixFcFilter,
    },

    // ── src/hc_prefill.zig (3 kernels) ──
    .{
        .name = "sushi_hc_prefill_norm",
        .source = if (custom.is_codegen) @embedFile("../kernels/hc_prefill_norm.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
            .{ .name = "wo", .ty = par("T") },
            .{ .name = "wi", .ty = par("T") },
        },
        .outputs = &.{
            .{ .name = "normed", .ty = par("T") },
            .{ .name = "stream", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "WR", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_hc_prefill_mix",
        .source = if (custom.is_codegen) @embedFile("../kernels/hc_prefill_mix.metal") else "",
        .inputs = &.{
            .{ .name = "up", .ty = par("T") },
            .{ .name = "normed", .ty = par("T") },
            .{ .name = "sigtab", .ty = par("T") },
            .{ .name = "rows", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
        },
    },
    .{
        // The NAX up projection with the mix in its epilogue: MLX's qmm_t_nax tile loop in its K order, so the
        // [rows, 4 * hidden] product is never written and the result is bit-equal to the mix over it.
        .name = "sushi_hc_prefill_upmix",
        .nax = true,
        .header = if (custom.is_codegen) @embedFile("../kernels/hc_prefill_nax_header.metal") else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/hc_prefill_upmix.metal") else "",
        .inputs = &.{
            .{ .name = "act", .ty = par("T") },
            .{ .name = "w", .ty = fix(.uint32) },
            .{ .name = "scales", .ty = par("T") },
            .{ .name = "biases", .ty = par("T") },
            .{ .name = "xn", .ty = par("T") },
            .{ .name = "sigtab", .ty = par("T") },
        },
        .outputs = &.{.{ .name = "mixed", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "BITS", .kind = .ct_int, .ints = &.{ 4, 5, 6, 8 } },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
        },
        .fc_filter = hcPrefillUpMixFcFilter,
    },

    // ── src/sparse_select.zig (5 shared kernels; DSv41 index_tile kernels live in src/dsv41/metallib.zig) ──
    .{
        .name = "sushi_topk",
        .header = sparse.TOPK_HEADER,
        .source = sparse.TOPK_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = fix(.float32) },
            .{ .name = "kk", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.int32) }},
        .params = &.{.{ .name = "TG", .kind = .fc_int }},
    },
    .{
        .name = "sushi_topk_below",
        .header = sparse.TOPK_HEADER,
        .source = sparse.TOPK_BELOW_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = fix(.float32) },
            .{ .name = "kk", .ty = fix(.int32) },
            .{ .name = "lens", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.int32) }},
        .params = &.{.{ .name = "TG", .kind = .fc_int }},
    },
    .{
        .name = "sushi_topk_chunk",
        .header = sparse.TOPK_HEADER,
        .source = sparse.TOPK_CHUNK_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = fix(.float32) },
            .{ .name = "kk", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.int32) }},
        .params = &.{.{ .name = "TG", .kind = .fc_int }},
    },
    .{
        .name = "sushi_topk_merge",
        .header = sparse.TOPK_HEADER,
        .source = sparse.TOPK_MERGE_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = fix(.float32) },
            .{ .name = "ids", .ty = fix(.int32) },
            .{ .name = "kk", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.int32) }},
        .params = &.{.{ .name = "TG", .kind = .fc_int }},
    },
    .{
        .name = "sushi_index_scores",
        .source = sparse.IDX_SCORE_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = fix(.float32) },
            .{ .name = "keys", .ty = par("KT") },
            .{ .name = "w", .ty = par("WDT") },
            .{ .name = "meta", .ty = fix(.int32) },
            .{ .name = "wsc", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "scores", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "QS_CAP", .kind = .ct_int, .ints = &.{ 2048, 4096, 8192 } },
            .{ .name = "IH", .kind = .fc_int },
            .{ .name = "IHD", .kind = .fc_int },
            .{ .name = "KT", .kind = .ct_dtype, .dtypes = &floats },
            .{ .name = "WDT", .kind = .io_dtype, .dtypes = &.{ .float32, .bfloat16 } },
        },
        .fc_filter = indexScoresFcFilter,
    },

    // ── src/sampler_draw.zig (7 kernels) ──
    .{
        .name = "sushi_sampler_draw",
        .header = sampler.HEADER,
        .source = sampler.SOURCE,
        .inputs = &.{
            .{ .name = "logits", .ty = par("T") },
            .{ .name = "fparams", .ty = fix(.float32) },
            .{ .name = "uparams", .ty = fix(.uint32) },
            .{ .name = "keys", .ty = fix(.uint32) },
        },
        .outputs = &.{
            .{ .name = "tok", .ty = fix(.uint32) },
            .{ .name = "route_of", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int, .ints = &.{ 256, 512, 1024 } },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_sd1_p1",
        .header = sampler.SD1_HEADER,
        .source = sampler.SD1_P1_SOURCE,
        .inputs = &.{
            .{ .name = "logits", .ty = par("T") },
            .{ .name = "fparams", .ty = fix(.float32) },
            .{ .name = "uparams", .ty = fix(.uint32) },
            .{ .name = "keys", .ty = fix(.uint32) },
        },
        .outputs = &.{
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pi", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int, .ints = &.{256} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_sd1_p2",
        .header = sampler.SD1_HEADER,
        .source = sampler.SD1_P2_SOURCE,
        .inputs = &.{
            .{ .name = "logits", .ty = par("T") },
            .{ .name = "fparams", .ty = fix(.float32) },
            .{ .name = "uparams", .ty = fix(.uint32) },
            .{ .name = "pm", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "gh", .ty = fix(.uint32) },
            .{ .name = "gm", .ty = fix(.uint32) },
            .{ .name = "gz", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int, .ints = &.{256} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_sd1_p3",
        .header = sampler.SD1_HEADER,
        .source = sampler.SD1_P3_SOURCE,
        .inputs = &.{
            .{ .name = "logits", .ty = par("T") },
            .{ .name = "fparams", .ty = fix(.float32) },
            .{ .name = "uparams", .ty = fix(.uint32) },
            .{ .name = "keys", .ty = fix(.uint32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pi", .ty = fix(.uint32) },
            .{ .name = "gh", .ty = fix(.uint32) },
            .{ .name = "gm", .ty = fix(.uint32) },
            .{ .name = "gz", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "tok", .ty = fix(.uint32) },
            .{ .name = "route_of", .ty = fix(.uint32) },
            .{ .name = "meta", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int, .ints = &.{ 256, 512, 1024 } },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_sd1_p4",
        .header = sampler.SD1_HEADER,
        .source = sampler.SD1_P4_SOURCE,
        .inputs = &.{
            .{ .name = "logits", .ty = par("T") },
            .{ .name = "fparams", .ty = fix(.float32) },
            .{ .name = "uparams", .ty = fix(.uint32) },
            .{ .name = "keys", .ty = fix(.uint32) },
            .{ .name = "meta", .ty = fix(.uint32) },
        },
        .outputs = &.{
            .{ .name = "sub_c", .ty = fix(.uint32) },
            .{ .name = "sub_f", .ty = fix(.uint32) },
            .{ .name = "s_above", .ty = fix(.float32) },
            .{ .name = "pm_a", .ty = fix(.float32) },
            .{ .name = "pi_a", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int, .ints = &.{256} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_sd1_p5",
        .header = sampler.SD1_HEADER,
        .source = sampler.SD1_P5_SOURCE,
        .inputs = &.{
            .{ .name = "logits", .ty = par("T") },
            .{ .name = "fparams", .ty = fix(.float32) },
            .{ .name = "uparams", .ty = fix(.uint32) },
            .{ .name = "keys", .ty = fix(.uint32) },
            .{ .name = "meta", .ty = fix(.uint32) },
            .{ .name = "tok_in", .ty = fix(.uint32) },
            .{ .name = "sub_c", .ty = fix(.uint32) },
            .{ .name = "sub_f", .ty = fix(.uint32) },
            .{ .name = "s_above", .ty = fix(.float32) },
            .{ .name = "pm_a", .ty = fix(.float32) },
            .{ .name = "pi_a", .ty = fix(.uint32) },
        },
        .outputs = &.{
            .{ .name = "tok_out", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int, .ints = &.{ 256, 512, 1024 } },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_sampler_reject",
        .header = sampler.HEADER,
        .source = sampler.REJECT_SOURCE,
        .inputs = &.{
            .{ .name = "v_logits", .ty = par("T") },
            .{ .name = "d_logits", .ty = par("T") },
            .{ .name = "draft_ids", .ty = fix(.uint32) },
            .{ .name = "fparams", .ty = fix(.float32) },
            .{ .name = "uparams", .ty = fix(.uint32) },
            .{ .name = "keys", .ty = fix(.uint32) },
        },
        .outputs = &.{
            .{ .name = "out", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int, .ints = &.{ 256, 512, 1024 } },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_rej_p1",
        .header = sampler.REJ_PAR_HEADER,
        .source = sampler.REJ_P1_SOURCE,
        .inputs = &.{
            .{ .name = "v_logits", .ty = par("T") },
            .{ .name = "d_logits", .ty = par("T") },
            .{ .name = "fparams", .ty = fix(.float32) },
            .{ .name = "uparams", .ty = fix(.uint32) },
        },
        .outputs = &.{
            .{ .name = "pm", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int, .ints = &.{ 256, 512, 1024 } },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_rej_p2",
        .header = sampler.REJ_PAR_HEADER,
        .source = sampler.REJ_P2_SOURCE,
        .inputs = &.{
            .{ .name = "v_logits", .ty = par("T") },
            .{ .name = "d_logits", .ty = par("T") },
            .{ .name = "fparams", .ty = fix(.float32) },
            .{ .name = "uparams", .ty = fix(.uint32) },
            .{ .name = "pm", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "gh", .ty = fix(.uint32) },
            .{ .name = "gm", .ty = fix(.uint32) },
            .{ .name = "gz", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int, .ints = &.{ 256, 512, 1024 } },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_rej_p3",
        .header = sampler.REJ_PAR_HEADER,
        .source = sampler.REJ_P3_SOURCE,
        .inputs = &.{
            .{ .name = "v_logits", .ty = par("T") },
            .{ .name = "d_logits", .ty = par("T") },
            .{ .name = "fparams", .ty = fix(.float32) },
            .{ .name = "uparams", .ty = fix(.uint32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "gh", .ty = fix(.uint32) },
            .{ .name = "gm", .ty = fix(.uint32) },
            .{ .name = "gz", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "stats", .ty = fix(.uint32) },
            .{ .name = "sub_meta", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int, .ints = &.{ 256, 512, 1024 } },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_rej_p4",
        .header = sampler.REJ_PAR_HEADER,
        .source = sampler.REJ_P4_SOURCE,
        .inputs = &.{
            .{ .name = "v_logits", .ty = par("T") },
            .{ .name = "d_logits", .ty = par("T") },
            .{ .name = "fparams", .ty = fix(.float32) },
            .{ .name = "uparams", .ty = fix(.uint32) },
            .{ .name = "sub_meta", .ty = fix(.uint32) },
        },
        .outputs = &.{
            .{ .name = "sub_c", .ty = fix(.uint32) },
            .{ .name = "sub_f", .ty = fix(.uint32) },
            .{ .name = "s_above", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int, .ints = &.{ 256, 512, 1024 } },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_rej_p5",
        .header = sampler.REJ_PAR_HEADER,
        .source = sampler.REJ_P5_SOURCE,
        .inputs = &.{
            .{ .name = "v_logits", .ty = par("T") },
            .{ .name = "d_logits", .ty = par("T") },
            .{ .name = "draft_ids", .ty = fix(.uint32) },
            .{ .name = "fparams", .ty = fix(.float32) },
            .{ .name = "uparams", .ty = fix(.uint32) },
            .{ .name = "keys", .ty = fix(.uint32) },
            .{ .name = "stats", .ty = fix(.uint32) },
            .{ .name = "sub_meta", .ty = fix(.uint32) },
            .{ .name = "sub_c", .ty = fix(.uint32) },
            .{ .name = "sub_f", .ty = fix(.uint32) },
            .{ .name = "s_above", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "out", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int, .ints = &.{ 256, 512, 1024 } },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },

    // ── src/trunk.zig (1 shared kernel; GDN step kernels live in src/qwen4/metallib.zig) ──
    .{
        .name = "sushi_swiglu",
        .source = trunk.SWIGLU_SOURCE,
        .inputs = &.{
            .{ .name = "gate", .ty = par("T") },
            .{ .name = "up", .ty = par("T") },
            .{ .name = "sigtab", .ty = par("T") },
            .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{.{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s }},
    },

    .{
        .name = "sushi_kv_quant_append",
        .source = kv_quant.APPEND_AFFINE_SOURCE,
        .inputs = &.{
            .{ .name = "src_k", .ty = par("T") },
            .{ .name = "src_v", .ty = par("T") },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "k_q", .ty = fix(.uint32) },
            .{ .name = "k_sc", .ty = par("T") },
            .{ .name = "k_bi", .ty = par("T") },
            .{ .name = "v_q", .ty = fix(.uint32) },
            .{ .name = "v_sc", .ty = par("T") },
            .{ .name = "v_bi", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 4, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
        },
    },

    // ── src/attn_kernels.zig (4 kernels, 1 NAX) ──
    .{
        .name = "sushi_attn_pd",
        .header = attn.ATTN_PD_KERNEL_HEADER,
        .source = attn.ATTN_PD_KERNEL_SOURCE,
        .inputs = &attn_pd_ins,
        .outputs = &attn_pd_outs,
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "BDK", .kind = .ct_int, .ints = &.{ 192, 256 } },
            .{ .name = "BDV", .kind = .ct_int, .ints = &.{ 128, 256 } },
            .{ .name = "QSA", .kind = .fc_int },
            .{ .name = "SINK", .kind = .fc_int },
        },
        .ct_tuples = &.{
            &.{ cd(.bfloat16), ci(256), ci(256) },
            &.{ cd(.bfloat16), ci(192), ci(128) },
        },
    },
    .{
        .name = "sushi_attn_pd_nax",
        .nax = true,
        .header = if (custom.is_codegen) @embedFile("../kernels/attn_pd_nax_header.metal") else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/attn_pd_nax.metal") else "",
        .inputs = &attn_pd_ins,
        .outputs = &attn_pd_outs,
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "BDK", .kind = .ct_int, .ints = &.{192} },
            .{ .name = "BDV", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "SINK", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_attn_qsa256_qsplit",
        .disambig = "q",
        .header = attn.KV_UNPACK_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER,
        .source = attn.QSA_ATTN_Q_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "kq", .ty = fix(.uint32) },
            .{ .name = "ksc", .ty = par("T") },
            .{ .name = "kbi", .ty = par("T") },
            .{ .name = "vq", .ty = fix(.uint32) },
            .{ .name = "vsc", .ty = par("T") },
            .{ .name = "vbi", .ty = par("T") },
        },
        .outputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pml", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "NSG", .kind = .fc_int },
            .{ .name = "NSGT", .kind = .fc_int },
            .{ .name = "BK", .kind = .fc_int, .ints = &.{ 16, 32 } },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "QUANT", .kind = .ct_int, .ints = &.{1} },
            .{ .name = "DK", .kind = .fc_int },
            .{ .name = "DV", .kind = .fc_int },
            .{ .name = "SPARSE", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
        .fc_filter = qsaQsplitFcFilter,
    },
    .{
        .name = "sushi_attn_qsa256_qsplit",
        .disambig = "d",
        .header = attn.KV_UNPACK_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER,
        .source = attn.QSA_ATTN_Q_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "kq", .ty = par("T") },
            .{ .name = "ksc", .ty = par("T") },
            .{ .name = "kbi", .ty = par("T") },
            .{ .name = "vq", .ty = par("T") },
            .{ .name = "vsc", .ty = par("T") },
            .{ .name = "vbi", .ty = par("T") },
        },
        .outputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pml", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "NSG", .kind = .fc_int },
            .{ .name = "NSGT", .kind = .fc_int },
            .{ .name = "BK", .kind = .fc_int, .ints = &.{ 16, 32 } },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "QUANT", .kind = .ct_int, .ints = &.{0} },
            .{ .name = "DK", .kind = .fc_int },
            .{ .name = "DV", .kind = .fc_int },
            .{ .name = "SPARSE", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
        .fc_filter = qsaQsplitFcFilter,
    },
    .{
        // Slot-batched (2..4 slots, equal width qL >= 1) variant of the split pass: one launch serves
        // every slot (grid x = q_row, grid z = slot * NSPLIT + split, `meta` carries per-slot kv/capacity & qL).
        // Quantized triples only; dense batched decode keeps the solo dispatch above.
        .name = "sushi_attn_qsa256_qsplit_slots",
        .header = attn.KV_UNPACK_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER,
        .source = attn.QSA_ATTN_SLOTS_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "kq0", .ty = fix(.uint32) },
            .{ .name = "ksc0", .ty = par("T") },
            .{ .name = "kbi0", .ty = par("T") },
            .{ .name = "vq0", .ty = fix(.uint32) },
            .{ .name = "vsc0", .ty = par("T") },
            .{ .name = "vbi0", .ty = par("T") },
            .{ .name = "kq1", .ty = fix(.uint32) },
            .{ .name = "ksc1", .ty = par("T") },
            .{ .name = "kbi1", .ty = par("T") },
            .{ .name = "vq1", .ty = fix(.uint32) },
            .{ .name = "vsc1", .ty = par("T") },
            .{ .name = "vbi1", .ty = par("T") },
            .{ .name = "kq2", .ty = fix(.uint32) },
            .{ .name = "ksc2", .ty = par("T") },
            .{ .name = "kbi2", .ty = par("T") },
            .{ .name = "vq2", .ty = fix(.uint32) },
            .{ .name = "vsc2", .ty = par("T") },
            .{ .name = "vbi2", .ty = par("T") },
            .{ .name = "kq3", .ty = fix(.uint32) },
            .{ .name = "ksc3", .ty = par("T") },
            .{ .name = "kbi3", .ty = par("T") },
            .{ .name = "vq3", .ty = fix(.uint32) },
            .{ .name = "vsc3", .ty = par("T") },
            .{ .name = "vbi3", .ty = par("T") },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pml", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "NSG", .kind = .fc_int },
            .{ .name = "NSGT", .kind = .fc_int },
            .{ .name = "BK", .kind = .fc_int, .ints = &.{ 16, 32 } },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "QUANT", .kind = .ct_int, .ints = &.{1} },
            .{ .name = "DK", .kind = .fc_int },
            .{ .name = "DV", .kind = .fc_int },
            .{ .name = "SPARSE", .kind = .fc_int, .ints = &.{1} },
        },
        .fc_filter = qsaQsplitFcFilter,
    },
    .{
        // Slot-batched (2..8 slots, equal width qL >= 1) bf16/f16 variant of the split pass.
        .name = "sushi_attn_qsa256_qsplit_bf16_slots",
        .header = attn.KV_UNPACK_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER,
        .source = attn.QSA_BF16_SLOTS_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "k0", .ty = par("T") },
            .{ .name = "v0", .ty = par("T") },
            .{ .name = "k1", .ty = par("T") },
            .{ .name = "v1", .ty = par("T") },
            .{ .name = "k2", .ty = par("T") },
            .{ .name = "v2", .ty = par("T") },
            .{ .name = "k3", .ty = par("T") },
            .{ .name = "v3", .ty = par("T") },
            .{ .name = "k4", .ty = par("T") },
            .{ .name = "v4", .ty = par("T") },
            .{ .name = "k5", .ty = par("T") },
            .{ .name = "v5", .ty = par("T") },
            .{ .name = "k6", .ty = par("T") },
            .{ .name = "v6", .ty = par("T") },
            .{ .name = "k7", .ty = par("T") },
            .{ .name = "v7", .ty = par("T") },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pml", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "NSG", .kind = .fc_int },
            .{ .name = "NSGT", .kind = .fc_int },
            .{ .name = "BK", .kind = .fc_int, .ints = &.{ 16, 32 } },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "QUANT", .kind = .ct_int, .ints = &.{0} },
            .{ .name = "DK", .kind = .fc_int },
            .{ .name = "DV", .kind = .fc_int },
            .{ .name = "SPARSE", .kind = .fc_int, .ints = &.{1} },
        },
        .fc_filter = qsaQsplitFcFilter,
    },
    .{
        .name = "sushi_attn_qsa256_qmerge",
        .header = attn.ATTN_QSA256_KERNEL_HEADER,
        .source = attn.QSA_ATTN_MERGE_SOURCE,
        .inputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pml", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{.{ .name = "T", .kind = .ct_dtype, .dtypes = &floats }},
    },

    // ── src/moe_router.zig (4 fc_dtype kernels; collapsed from 75 typed variants) ──
    .{
        .name = "sushi_moe_router_softmax",
        .source = router.ROUTER_SOURCES[0],
        .inputs = &.{.{ .name = "logits", .ty = par("LT") }},
        .outputs = &.{
            .{ .name = "inds", .ty = fix(.uint32) },
            .{ .name = "scores", .ty = par("TOUT") },
        },
        .params = &.{
            .{ .name = "TOUT", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "NE", .kind = .fc_int },
            .{ .name = "NK", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
            .{ .name = "LT", .kind = .fc_io_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_moe_router_sigmoid",
        .source = router.ROUTER_SOURCES[1],
        .inputs = &.{
            .{ .name = "logits", .ty = par("LT") },
            .{ .name = "bias", .ty = par("BT") },
            .{ .name = "scale", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "inds", .ty = fix(.uint32) },
            .{ .name = "scores", .ty = par("TOUT") },
        },
        .params = &.{
            .{ .name = "TOUT", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "NE", .kind = .fc_int },
            .{ .name = "NK", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
            .{ .name = "LT", .kind = .fc_io_dtype, .dtypes = &floats },
            .{ .name = "BT", .kind = .fc_io_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_moe_router_sigmoid_grouped",
        .source = router.ROUTER_SOURCES[2],
        .inputs = &.{
            .{ .name = "logits", .ty = par("LT") },
            .{ .name = "bias", .ty = par("BT") },
            .{ .name = "scale", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "inds", .ty = fix(.uint32) },
            .{ .name = "scores", .ty = par("TOUT") },
        },
        .params = &.{
            .{ .name = "TOUT", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "NE", .kind = .fc_int },
            .{ .name = "NK", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
            .{ .name = "NG", .kind = .fc_int },
            .{ .name = "GSZ", .kind = .fc_int },
            .{ .name = "TOPKG", .kind = .fc_int },
            .{ .name = "LT", .kind = .fc_io_dtype, .dtypes = &floats },
            .{ .name = "BT", .kind = .fc_io_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_moe_router_softmax_gate",
        .source = router.ROUTER_SOURCES[3],
        .inputs = &.{
            .{ .name = "logits", .ty = par("LT") },
            .{ .name = "gx", .ty = par("TX") },
            .{ .name = "gw", .ty = par("TX") },
        },
        .outputs = &.{
            .{ .name = "inds", .ty = fix(.uint32) },
            .{ .name = "scores", .ty = par("TOUT") },
            .{ .name = "glogit", .ty = par("TOUT") },
        },
        .params = &.{
            .{ .name = "GK", .kind = .fc_int },
            .{ .name = "TX", .kind = .fc_dtype, .dtypes = &f16s },
            .{ .name = "TOUT", .kind = .fc_dtype, .dtypes = &f16s },
            .{ .name = "NE", .kind = .fc_int },
            .{ .name = "NK", .kind = .fc_int },
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
            .{ .name = "LT", .kind = .fc_io_dtype, .dtypes = &floats },
        },
        .fc_filter = routerGateFcFilter,
    },

    // ── src/moe_stream_compute.zig (1 kernel) ──
    .{
        .name = "sushi_expert_pick",
        .source = stream_compute.EXPERT_PICK_SOURCE,
        .inputs = &.{
            .{ .name = "ids", .ty = par("IND") },
            .{ .name = "logits", .ty = par("LT") },
            .{ .name = "map", .ty = fix(.int32) },
            .{ .name = "starved", .ty = fix(.uint8) },
            .{ .name = "gap", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "slots", .ty = fix(.int32) },
            .{ .name = "picked", .ty = fix(.int32) },
        },
        .params = &.{
            .{ .name = "IND", .kind = .io_dtype, .dtypes = &i32_u32 },
            .{ .name = "LT", .kind = .io_dtype, .dtypes = &floats },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "E", .kind = .fc_int },
            .{ .name = "LIMIT", .kind = .fc_int },
        },
    },

    // ── src/moe_gqmv.zig (7 kernels) ──
    .{
        .name = "sushi_moe_gather_qmv",
        .header = gqmv.GQMV_AFFINE_HEADER,
        .source = gqmv.GQMV_SOURCES[0],
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w_q", .ty = fix(.uint32) },
            .{ .name = "scales", .ty = par("ST") },
            .{ .name = "biases", .ty = par("ST") },
            .{ .name = "inds", .ty = fix(.uint32) },
            .{ .name = "K_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 8 } },
            .{ .name = "ST", .kind = .io_dtype, .dtypes = &floats },
        },
        .filter = gqmvPlainFilter,
        .fc_filter = gqmvAffineBaseOk,
    },
    .{
        .name = "sushi_moe_gather_qmv_px",
        .header = gqmv.GQMV_AFFINE_HEADER,
        .source = gqmv.GQMV_SOURCES[1],
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w_q", .ty = fix(.uint32) },
            .{ .name = "scales", .ty = par("ST") },
            .{ .name = "biases", .ty = par("ST") },
            .{ .name = "inds", .ty = fix(.uint32) },
            .{ .name = "K_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 8 } },
            .{ .name = "ST", .kind = .io_dtype, .dtypes = &floats },
        },
        .filter = gqmvPlainFilter,
        .fc_filter = gqmvAffineBaseOk,
    },
    .{
        .name = "sushi_moe_gather_qmv_gateup",
        .header = gqmv.GQMV_AFFINE_HEADER,
        .source = gqmv.GQMV_GATEUP_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "wg_q", .ty = fix(.uint32) },
            .{ .name = "g_scales", .ty = par("T") },
            .{ .name = "g_biases", .ty = par("T") },
            .{ .name = "wu_q", .ty = fix(.uint32) },
            .{ .name = "u_scales", .ty = par("T") },
            .{ .name = "u_biases", .ty = par("T") },
            .{ .name = "inds", .ty = fix(.uint32) },
            .{ .name = "sigtab", .ty = par("T") },
            .{ .name = "K_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 8 } },
            .{ .name = "KP", .kind = .fc_int },
        },
        .fc_filter = gqmvGateUpFcFilter,
    },
    .{
        .name = "sushi_moe_gather_qmv_gateup_rows",
        .header = gqmv.GQMV_AFFINE_HEADER,
        .source = gqmv.GQMV_GATEUP_ROWS_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "wg_q", .ty = fix(.uint32) },
            .{ .name = "g_scales", .ty = par("T") },
            .{ .name = "g_biases", .ty = par("T") },
            .{ .name = "wu_q", .ty = fix(.uint32) },
            .{ .name = "u_scales", .ty = par("T") },
            .{ .name = "u_biases", .ty = par("T") },
            .{ .name = "inds", .ty = fix(.uint32) },
            .{ .name = "sigtab", .ty = par("T") },
            .{ .name = "K_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 8 } },
            .{ .name = "KP", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
        },
        .fc_filter = gqmvGateUpRowsFcFilter,
    },
    .{
        .name = "sushi_moe_gather_qmv_downred",
        .header = gqmv.GQMV_AFFINE_HEADER,
        .source = gqmv.GQMV_DOWNRED_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w_q", .ty = fix(.uint32) },
            .{ .name = "scales", .ty = par("T") },
            .{ .name = "biases", .ty = par("T") },
            .{ .name = "inds", .ty = fix(.uint32) },
            .{ .name = "scores", .ty = par("T") },
            .{ .name = "K_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 8 } },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "ROWS", .kind = .fc_int },
            .{ .name = "LPR", .kind = .fc_int },
            .{ .name = "KP", .kind = .fc_int },
        },
        .fc_filter = gqmvDownRedFcFilter,
    },
    .{
        .name = "sushi_moe_gather_qmv_downred_rows",
        .header = gqmv.GQMV_AFFINE_HEADER,
        .source = gqmv.GQMV_DOWNRED_ROWS_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w_q", .ty = fix(.uint32) },
            .{ .name = "scales", .ty = par("T") },
            .{ .name = "biases", .ty = par("T") },
            .{ .name = "inds", .ty = fix(.uint32) },
            .{ .name = "scores", .ty = par("T") },
            .{ .name = "K_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 8 } },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "ROWS", .kind = .fc_int },
            .{ .name = "LPR", .kind = .fc_int },
            .{ .name = "KP", .kind = .fc_int },
        },
        .fc_filter = gqmvDownRedFcFilter,
    },
    .{
        .name = "sushi_qmv_rows",
        .source = gqmv.SUSHI_QMV_ROWS_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w_q", .ty = fix(.uint32) },
            .{ .name = "scales", .ty = par("T") },
            .{ .name = "biases", .ty = par("T") },
            .{ .name = "K_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 3, 4, 8 } },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "RPT", .kind = .fc_int, .ints = &.{ 2, 4 } },
        },
        .fc_filter = qmvRowsFcFilter,
    },

    // ── src/expert_bf16_kernels.zig (8 kernels) ──
    .{
        .name = "sushi_expert_bf16_gateup_swiglu",
        .source = expert_bf16.GATEUP_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "slab", .ty = par("T") },
            .{ .name = "slots", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "h", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "NDIM", .kind = .fc_int },
            .{ .name = "KDIM", .kind = .fc_int },
            .{ .name = "LPR", .kind = .fc_int },
            .{ .name = "SGS", .kind = .fc_int },
            .{ .name = "NPT", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
        },
        .fc_filter = expertBf16GateUpFcFilter,
    },
    .{
        .name = "sushi_expert_bf16_down_reduce",
        .source = expert_bf16.DOWNRED_SOURCE,
        .inputs = &.{
            .{ .name = "h", .ty = par("T") },
            .{ .name = "down", .ty = par("T") },
            .{ .name = "slots", .ty = fix(.int32) },
            .{ .name = "weights", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "NDIM", .kind = .fc_int },
            .{ .name = "KDIM", .kind = .fc_int },
            .{ .name = "LPR", .kind = .fc_int },
            .{ .name = "NPT", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "SSG", .kind = .fc_int },
            .{ .name = "STAGE", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
        .fc_filter = expertBf16DownRedFcFilter,
    },
    .{
        .name = "sushi_expert_bf16_res_gateup_swiglu",
        .source = expert_bf16.RES_GATEUP_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "gate", .ty = par("T") },
            .{ .name = "up", .ty = par("T") },
            .{ .name = "inds", .ty = fix(.uint32), .allow_i32_as_u32 = true },
        },
        .outputs = &.{.{ .name = "h", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "NDIM", .kind = .fc_int },
            .{ .name = "KDIM", .kind = .fc_int },
            .{ .name = "SGS", .kind = .fc_int },
            .{ .name = "GSTRIDE_4", .kind = .fc_int },
            .{ .name = "USTRIDE_4", .kind = .fc_int },
            .{ .name = "EXPERTS", .kind = .fc_int },
        },
        .fc_filter = expertBf16ResGateUpFcFilter,
    },
    .{
        .name = "sushi_expert_bf16_down_reduce_reg",
        .source = expert_bf16.DOWNRED_REG_SOURCE,
        .inputs = &.{
            .{ .name = "h", .ty = par("T") },
            .{ .name = "down", .ty = par("T") },
            .{ .name = "slots", .ty = fix(.uint32), .allow_i32_as_u32 = true },
            .{ .name = "weights", .ty = par("WT") },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "NDIM", .kind = .fc_int },
            .{ .name = "KDIM", .kind = .fc_int },
            .{ .name = "SGS", .kind = .fc_int },
            .{ .name = "SSG", .kind = .fc_int },
            .{ .name = "DSTRIDE_4", .kind = .fc_int },
            .{ .name = "EXPERTS", .kind = .fc_int },
            .{ .name = "WT", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .float32 } },
        },
        .fc_filter = expertBf16DownRedRegFcFilter,
    },
    .{
        .name = "sushi_expert_bf16_route_pack",
        .source = expert_bf16.ROUTE_PACK_SOURCE,
        .inputs = &.{
            .{ .name = "inds", .ty = fix(.uint32), .allow_i32_as_u32 = true },
            .{ .name = "M_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "chunks", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "EXPERTS", .kind = .fc_int },
        },
        .fc_filter = expertBf16RoutePackFcFilter,
    },
    .{
        .name = "sushi_expert_bf16_res_gateup_grouped",
        .source = expert_bf16.RES_GATEUP_GROUPED_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "gate", .ty = par("T") },
            .{ .name = "up", .ty = par("T") },
            .{ .name = "chunks", .ty = fix(.uint32) },
        },
        .outputs = &.{.{ .name = "h", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "NDIM", .kind = .fc_int },
            .{ .name = "KDIM", .kind = .fc_int },
            .{ .name = "SGS", .kind = .fc_int },
            .{ .name = "GSTRIDE_4", .kind = .fc_int },
            .{ .name = "USTRIDE_4", .kind = .fc_int },
            .{ .name = "EXPERTS", .kind = .fc_int },
        },
        .fc_filter = expertBf16ResGateUpGroupedFcFilter,
    },
    .{
        .name = "sushi_expert_bf16_res_down_grouped",
        .source = expert_bf16.RES_DOWN_GROUPED_SOURCE,
        .inputs = &.{
            .{ .name = "h", .ty = par("T") },
            .{ .name = "down", .ty = par("T") },
            .{ .name = "chunks", .ty = fix(.uint32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NDIM", .kind = .fc_int },
            .{ .name = "KDIM", .kind = .fc_int },
            .{ .name = "SGS", .kind = .fc_int },
            .{ .name = "DSTRIDE_4", .kind = .fc_int },
            .{ .name = "EXPERTS", .kind = .fc_int },
        },
        .fc_filter = expertBf16ResDownGroupedFcFilter,
    },
    .{
        .name = "sushi_expert_bf16_weighted_sum",
        .source = expert_bf16.WEIGHTED_SUM_SOURCE,
        .inputs = &.{
            .{ .name = "down_tmp", .ty = par("T") },
            .{ .name = "weights", .ty = par("WT") },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "NDIM", .kind = .fc_int },
            .{ .name = "WT", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .float32 } },
        },
        .fc_filter = expertBf16WeightedSumFcFilter,
    },

    // ── src/fp8_block.zig (8 kernels, 2 NAX) ──
    .{
        .name = "sushi_fp8_block_gemv",
        .header = fp8.E4M3_HEADER,
        .source = fp8.GEMV_DIRECT_CAP ++ fp8.GEMV_HEAD ++ fp8.GEMV_DIRECT ++ fp8.GEMV_TAIL ++ fp8.GEMV_STORE_1,
        .inputs = &fp8_ins_x,
        .outputs = &fp8_outs_1,
        .params = &([_]ParamSpec{
            .{ .name = "M", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "NR", .kind = .fc_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "SGS", .kind = .fc_int },
            .{ .name = "S", .kind = .ignored },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        } ++ fp8_common_fcs),
        .fc_filter = fp8GemvFcFilter,
    },
    .{
        .name = "sushi_fp8_block_gemv3",
        .header = fp8.E4M3_HEADER,
        .source = fp8.GEMV_DIRECT_CAP ++ fp8.GEMV_HEAD ++ fp8.GEMV_DIRECT ++ fp8.GEMV_TAIL ++ fp8.GEMV_STORE_3,
        .inputs = &fp8_ins_x,
        .outputs = &fp8_outs_3,
        .params = &([_]ParamSpec{
            .{ .name = "M", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "NR", .kind = .fc_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "SGS", .kind = .fc_int },
            .{ .name = "S", .kind = .ignored },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        } ++ fp8_common_fcs),
        .fc_filter = fp8GemvFcFilter,
    },
    .{
        .name = "sushi_fp8_block_gemv_staged",
        .header = fp8.E4M3_HEADER,
        .source = fp8.GEMV_STAGED_CAP ++ fp8.GEMV_HEAD ++ fp8.GEMV_STAGED ++ fp8.GEMV_TAIL ++ fp8.GEMV_STORE_1,
        .inputs = &fp8_ins_x,
        .outputs = &fp8_outs_1,
        .params = &([_]ParamSpec{
            .{ .name = "M", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 } },
            .{ .name = "NR", .kind = .ct_int, .ints = &.{4} },
            .{ .name = "SGS", .kind = .fc_int },
            .{ .name = "S", .kind = .ct_int, .ints = &.{1} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        } ++ fp8_common_fcs),
        .fc_filter = fp8GemvFcFilter,
    },
    .{
        .name = "sushi_fp8_block_gemv_staged3",
        .header = fp8.E4M3_HEADER,
        .source = fp8.GEMV_STAGED_CAP ++ fp8.GEMV_HEAD ++ fp8.GEMV_STAGED ++ fp8.GEMV_TAIL ++ fp8.GEMV_STORE_3,
        .inputs = &fp8_ins_x,
        .outputs = &fp8_outs_3,
        .params = &([_]ParamSpec{
            .{ .name = "M", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 } },
            .{ .name = "NR", .kind = .ct_int, .ints = &.{4} },
            .{ .name = "SGS", .kind = .fc_int },
            .{ .name = "S", .kind = .ct_int, .ints = &.{1} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        } ++ fp8_common_fcs),
        .fc_filter = fp8GemvFcFilter,
    },
    .{
        .name = "sushi_fp8_block_dequant",
        .header = fp8.E4M3_HEADER,
        .source = fp8.DEQUANT_BODY ++ fp8.DEQUANT_DST_1 ++ fp8.DEQUANT_TAIL,
        .inputs = &fp8_ins_dq,
        .outputs = &fp8_outs_1,
        .params = &([_]ParamSpec{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        } ++ fp8_common_fcs),
    },
    .{
        .name = "sushi_fp8_block_dequant3",
        .header = fp8.E4M3_HEADER,
        .source = fp8.DEQUANT_BODY ++ fp8.DEQUANT_DST_3 ++ fp8.DEQUANT_TAIL,
        .inputs = &fp8_ins_dq,
        .outputs = &fp8_outs_3,
        .params = &([_]ParamSpec{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        } ++ fp8_common_fcs),
    },
    .{
        .name = "sushi_fp8_block_tile",
        .nax = true,
        .header = if (custom.is_codegen) fp8.TILE_HEADER else "",
        .source = if (custom.is_codegen) fp8.tileSource(false) else "",
        .inputs = &fp8_ins_x,
        .outputs = &fp8_outs_1,
        .params = &([_]ParamSpec{
            .{ .name = "M", .kind = .fc_int },
            .{ .name = "MT", .kind = .fc_int },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
        } ++ fp8_common_fcs),
    },
    .{
        .name = "sushi_fp8_block_tile3",
        .nax = true,
        .header = if (custom.is_codegen) fp8.TILE_HEADER else "",
        .source = if (custom.is_codegen) fp8.tileSource(true) else "",
        .inputs = &fp8_ins_x,
        .outputs = &fp8_outs_3,
        .params = &([_]ParamSpec{
            .{ .name = "M", .kind = .fc_int },
            .{ .name = "MT", .kind = .fc_int },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
        } ++ fp8_common_fcs),
    },

    // ── src/mtp.zig (2 kernels) ──
    .{
        .name = "sushi_mtp_top32_partial",
        .header = mtp.TOP32_ORDINAL_HEADER,
        .source = mtp.TOP32_PARTIAL_SRC,
        .inputs = &.{.{ .name = "logits", .ty = par("LDT") }},
        .outputs = &.{
            .{ .name = "cand_ord", .ty = fix(.uint32) },
            .{ .name = "cand_idx", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "RC", .kind = .fc_int },
            .{ .name = "LDT", .kind = .io_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_mtp_top32_finalize",
        .source = mtp.TOP32_FINAL_SRC,
        .inputs = &.{
            .{ .name = "cand_ord", .ty = fix(.uint32) },
            .{ .name = "cand_idx", .ty = fix(.uint32) },
        },
        .outputs = &.{.{ .name = "token_ids", .ty = fix(.uint32) }},
    },

    // ── src/mtp_dense_rows.zig (2 kernels) ──
    .{
        .name = "mtp_dense_router_rows",
        .source = mtp_dense.ROUTER_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = fix(.bfloat16) },
            .{ .name = "w", .ty = fix(.bfloat16) },
        },
        .outputs = &.{.{ .name = "y", .ty = fix(.bfloat16) }},
    },
    .{
        .name = "mtp_dense_gate_rows",
        .source = mtp_dense.GATE_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = fix(.bfloat16) },
            .{ .name = "w", .ty = fix(.bfloat16) },
        },
        .outputs = &.{.{ .name = "y", .ty = fix(.bfloat16) }},
    },

    // ── src/mtp_qmv.zig (3 kernels) ──
    .{
        .name = "mtp_serial_qmv8_rows",
        .source = mtp_qmv.SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w", .ty = fix(.uint32) },
            .{ .name = "sc", .ty = par("T") },
            .{ .name = "bi", .ty = par("T") },
            .{ .name = "K_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "M", .kind = .fc_int },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "NV", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4 } },
            .{ .name = "FAST", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "RPS", .kind = .fc_int, .ints = &.{ 2, 4 } },
        },
        .fc_filter = mtpQmvTileFcFilter,
    },
    .{
        .name = "mtp_serial_qmv8_rows_stream",
        .source = mtp_qmv.STREAM_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = fix(.bfloat16) },
            .{ .name = "w", .ty = fix(.uint32) },
            .{ .name = "scales", .ty = fix(.bfloat16) },
            .{ .name = "biases", .ty = fix(.bfloat16) },
        },
        .outputs = &.{.{ .name = "y", .ty = fix(.bfloat16) }},
        .params = &.{
            .{ .name = "M", .kind = .fc_int },
            .{ .name = "N", .kind = .fc_int },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "O", .kind = .fc_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "SG", .kind = .fc_int },
            .{ .name = "MT", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7 } },
            .{ .name = "SPLIT", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
        .fc_filter = mtpQmvStreamFcFilter,
    },
    .{
        .name = "mtp_serial_gemv_f32_rows",
        .source = mtp_qmv.F32_GEMV_ROWS_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = fix(.float32) },
            .{ .name = "w", .ty = fix(.float32) },
            .{ .name = "K_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = fix(.float32) }},
    },

    // ── src/verify_moe.zig (4 kernels) ──
    .{
        .name = "verify_expert_reuse",
        .source = verify_moe.VERIFY_EXPERT_REUSE_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w", .ty = fix(.uint32) },
            .{ .name = "sc", .ty = par("T") },
            .{ .name = "bi", .ty = par("T") },
            .{ .name = "ids", .ty = fix(.uint32) },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "N", .kind = .fc_int },
        },
    },
    .{
        .name = "verify_expert_reduce",
        .source = verify_moe.VERIFY_EXPERT_REDUCE_SOURCE,
        .inputs = &.{
            .{ .name = "down", .ty = par("T") },
            .{ .name = "inverse", .ty = fix(.uint32) },
            .{ .name = "scores", .ty = par("T") },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{.{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }},
    },
    .{
        .name = "mtp_coarse_pairs",
        .source = verify_moe.MTP_COARSE_PAIRS_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w", .ty = fix(.uint32) },
            .{ .name = "sc", .ty = par("T") },
            .{ .name = "bi", .ty = par("T") },
            .{ .name = "K_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "RPT", .kind = .fc_int, .ints = &.{ 2, 4 } },
        },
    },
    .{
        .name = "verify_route_pack",
        .source = verify_moe.VERIFY_ROUTE_PACK_SOURCE,
        .inputs = &.{.{ .name = "ids", .ty = fix(.uint32) }},
        .outputs = &.{
            .{ .name = "inverse", .ty = fix(.uint32) },
            .{ .name = "sorted", .ty = fix(.uint32) },
            .{ .name = "lhs", .ty = fix(.uint32) },
        },
    },

    // ── src/verify_qmm.zig NAX kernel (24 SIMD kernels appended below) ──
    .{
        .name = "sushi_vqmm_nax_m16",
        .nax = true,
        .header = if (custom.is_codegen) verify_qmm.VQMM_NAX_HEADER else "",
        .source_fn = custom.codegenFn(vqmmNaxSource),
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w_q", .ty = fix(.uint32) },
            .{ .name = "scales", .ty = par("T") },
            .{ .name = "biases", .ty = par("T") },
            .{ .name = "N_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int },
            .{ .name = "KCONST", .kind = .fc_int },
        },
        .fc_filter = vqmmNaxFcFilter,
    },

    // ── src/affine_int8_nax.zig (7 kernels, 2 NAX) ──
    .{
        .name = "sushi_affine_int8_quant",
        .source = if (custom.is_codegen) affine_int8.QUANT_SOURCE else "",
        .inputs = &.{.{ .name = "x", .ty = par("T") }},
        .outputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 64, 128 } },
        },
    },
    .{
        .name = "sushi_affine_swiglu_int8_quant",
        .header = if (custom.is_codegen) affine_int8.QUANT_HEADER else "",
        .source = if (custom.is_codegen) affine_int8.SWIGLU_QUANT_SOURCE else "",
        .inputs = &.{
            .{ .name = "gate", .ty = par("T") },
            .{ .name = "up", .ty = par("T") },
            .{ .name = "sigtab", .ty = par("T") },
            .{ .name = "limit", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 64, 128 } },
            .{ .name = "CLAMP", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_affine_rmsnorm_int8_quant",
        .header = if (custom.is_codegen) affine_int8.QUANT_HEADER else "",
        .source = if (custom.is_codegen) affine_int8.RMSNORM_QUANT_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 64, 128 } },
        },
    },
    .{
        .name = "sushi_affine_add_rmsnorm_int8_quant",
        .header = if (custom.is_codegen) affine_int8.QUANT_HEADER else "",
        .source = if (custom.is_codegen) affine_int8.ADD_RMSNORM_QUANT_SOURCE else "",
        .inputs = &.{
            .{ .name = "a", .ty = par("T") },
            .{ .name = "b", .ty = par("T") },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "sum", .ty = par("T") },
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 64, 128 } },
        },
    },
    .{
        .name = "sushi_affine_gather_offsets",
        .source = if (custom.is_codegen) affine_int8.GATHER_OFFSETS_SOURCE else "",
        .inputs = &.{
            .{ .name = "indices", .ty = fix(.uint32) },
            .{ .name = "M_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "E_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "offsets", .ty = fix(.int32) }},
    },
    .{
        .name = "sushi_affine_int8_qmm_nax",
        .nax = true,
        .header = if (custom.is_codegen) affine_int8.NAX_HEADER else "",
        .source = if (custom.is_codegen) affine_int8.QMM_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
            .{ .name = "w", .ty = fix(.uint32) },
            .{ .name = "scales", .ty = par("T") },
            .{ .name = "biases", .ty = par("T") },
            .{ .name = "M_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 4, 5, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 64, 128 } },
            .{ .name = "ALIGNED_N", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_affine_int8_gather_qmm_nax",
        .nax = true,
        .header = if (custom.is_codegen) affine_int8.NAX_HEADER else "",
        .source = if (custom.is_codegen) affine_int8.GATHER_QMM_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
            .{ .name = "w", .ty = fix(.uint32) },
            .{ .name = "scales", .ty = par("T") },
            .{ .name = "biases", .ty = par("T") },
            .{ .name = "offsets", .ty = fix(.int32) },
            .{ .name = "M_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "E_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 4, 5, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 64, 128 } },
            .{ .name = "ALIGNED_N", .kind = .fc_bool },
        },
    },

    // ── src/fp8_int8_nax.zig (10 kernels, 5 NAX) ──
    .{
        .name = "sushi_fp8_int8_quant",
        .source = if (custom.is_codegen) fp8_int8.QUANT_SOURCE else "",
        .inputs = &.{.{ .name = "x", .ty = par("T") }},
        .outputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 128 } },
        },
    },
    .{
        .name = "sushi_fp8_swiglu_int8_quant",
        .header = if (custom.is_codegen) fp8_int8.QUANT_HEADER else "",
        .source = if (custom.is_codegen) fp8_int8.SWIGLU_QUANT_SOURCE else "",
        .inputs = &.{
            .{ .name = "gate", .ty = par("T") },
            .{ .name = "up", .ty = par("T") },
            .{ .name = "sigtab", .ty = par("T") },
            .{ .name = "limit", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 128 } },
            .{ .name = "CLAMP", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_fp8_rmsnorm_int8_quant",
        .header = if (custom.is_codegen) fp8_int8.QUANT_HEADER else "",
        .source = if (custom.is_codegen) fp8_int8.RMSNORM_QUANT_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 128 } },
        },
    },
    .{
        .name = "sushi_fp8_add_rmsnorm_int8_quant",
        .header = if (custom.is_codegen) fp8_int8.QUANT_HEADER else "",
        .source = if (custom.is_codegen) fp8_int8.ADD_RMSNORM_QUANT_SOURCE else "",
        .inputs = &.{
            .{ .name = "a", .ty = par("T") },
            .{ .name = "b", .ty = par("T") },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "sum", .ty = par("T") },
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 128 } },
        },
    },
    .{
        .name = "sushi_fp8_gather_offsets",
        .source = if (custom.is_codegen) fp8_int8.GATHER_OFFSETS_SOURCE else "",
        .inputs = &.{
            .{ .name = "indices", .ty = fix(.uint32) },
            .{ .name = "M_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "E_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "offsets", .ty = fix(.int32) }},
    },
    .{
        .name = "sushi_fp8_block_int8_qmm_nax",
        .nax = true,
        .header = if (custom.is_codegen) fp8_int8.NAX_HEADER else "",
        .source = if (custom.is_codegen) fp8_int8.BLOCK_QMM_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
            .{ .name = "w", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.float32) },
            .{ .name = "M_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "BM", .kind = .ct_int, .ints = &.{ 64, 128 } },
            .{ .name = "ALIGNED_N", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_fp8_block_int8_qmm3_nax",
        .nax = true,
        .header = if (custom.is_codegen) fp8_int8.NAX_HEADER else "",
        .source = if (custom.is_codegen) fp8_int8.BLOCK_QMM3_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
            .{ .name = "w", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.float32) },
            .{ .name = "M_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &fp8_outs_3,
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "BM", .kind = .ct_int, .ints = &.{ 64, 128 } },
            .{ .name = "ALIGNED_N", .kind = .fc_bool },
            .{ .name = "TP", .kind = .fc_int },
            .{ .name = "P0", .kind = .fc_int },
            .{ .name = "P1", .kind = .fc_int },
            .{ .name = "P2", .kind = .fc_int },
            .{ .name = "BPR", .kind = .fc_int },
            .{ .name = "VSB", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_fp8_block_int8_gather_qmm_nax",
        .nax = true,
        .header = if (custom.is_codegen) fp8_int8.NAX_HEADER else "",
        .source = if (custom.is_codegen) fp8_int8.BLOCK_GATHER_QMM_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
            .{ .name = "w", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.float32) },
            .{ .name = "offsets", .ty = fix(.int32) },
            .{ .name = "M_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "E_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "BM", .kind = .ct_int, .ints = &.{ 64, 128 } },
            .{ .name = "ALIGNED_N", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_mxfp8_int8_qmm_nax",
        .nax = true,
        .header = if (custom.is_codegen) fp8_int8.NAX_HEADER else "",
        .source = if (custom.is_codegen) fp8_int8.MXFP8_QMM_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
            .{ .name = "w", .ty = fix(.uint32) },
            .{ .name = "scales", .ty = fix(.uint8) },
            .{ .name = "M_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "BM", .kind = .ct_int, .ints = &.{ 64, 128 } },
            .{ .name = "ALIGNED_N", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_mxfp8_int8_gather_qmm_nax",
        .nax = true,
        .header = if (custom.is_codegen) fp8_int8.NAX_HEADER else "",
        .source = if (custom.is_codegen) fp8_int8.MXFP8_GATHER_QMM_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
            .{ .name = "w", .ty = fix(.uint32) },
            .{ .name = "scales", .ty = fix(.uint8) },
            .{ .name = "offsets", .ty = fix(.int32) },
            .{ .name = "M_size", .ty = fix(.int32), .scalar = true },
            .{ .name = "E_size", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "BM", .kind = .ct_int, .ints = &.{ 64, 128 } },
            .{ .name = "ALIGNED_N", .kind = .fc_bool },
        },
    },

    // ── src/dflash_conv.zig (2 kernels) ──
    .{
        .name = "sushi_dflash_two_tap_bf16",
        .source = dflash_conv.SOURCE,
        .inputs = &.{
            .{ .name = "hidden", .ty = fix(.bfloat16) },
            .{ .name = "dynamic", .ty = fix(.bfloat16) },
            .{ .name = "base", .ty = fix(.bfloat16) },
        },
        .outputs = &.{.{ .name = "y", .ty = fix(.bfloat16) }},
        .params = &.{
            .{ .name = "L", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "GS", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_dflash_two_tap_bf16_add",
        .source = dflash_conv.SOURCE_ADD,
        .inputs = &.{
            .{ .name = "hidden", .ty = fix(.bfloat16) },
            .{ .name = "dynamic", .ty = fix(.bfloat16) },
            .{ .name = "base", .ty = fix(.bfloat16) },
            .{ .name = "residual", .ty = fix(.bfloat16) },
        },
        .outputs = &.{.{ .name = "y", .ty = fix(.bfloat16) }},
        .params = &.{
            .{ .name = "L", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "GS", .kind = .fc_int },
        },
    },

    // ── src/dflash_qmv.zig (2 kernels) ──
    .{
        .name = "sushi_dflash_a4_wide",
        .source = dflash_qmv.SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w", .ty = fix(.uint32) },
            .{ .name = "sc", .ty = par("T") },
            .{ .name = "bi", .ty = par("T") },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "M", .kind = .fc_int },
            .{ .name = "N", .kind = .fc_int },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "NV", .kind = .ct_int, .ints = &.{8} },
        },
    },
    .{
        .name = "sushi_dflash_a4_gate_up_act",
        .header = dflash_qmv.ACT_HEADER,
        .source = dflash_qmv.ACT_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = fix(.bfloat16) },
            .{ .name = "gw", .ty = fix(.uint32) },
            .{ .name = "gsc", .ty = fix(.bfloat16) },
            .{ .name = "gbi", .ty = fix(.bfloat16) },
            .{ .name = "uw", .ty = fix(.uint32) },
            .{ .name = "usc", .ty = fix(.bfloat16) },
            .{ .name = "ubi", .ty = fix(.bfloat16) },
            .{ .name = "sigmoid", .ty = fix(.bfloat16) },
        },
        .outputs = &.{.{ .name = "y", .ty = fix(.bfloat16) }},
        .params = &.{
            .{ .name = "M", .kind = .fc_int },
            .{ .name = "N", .kind = .fc_int },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "NV", .kind = .fc_int, .ints = &.{ 3, 8 } },
        },
        .fc_filter = dflashGateUpActFcFilter,
    },

    // ── src/tensor/loop_ops.zig (10 fc_dtype fused decode+prefill recurrent-depth loop kernels) ──
    .{
        .name = "sushi_loop_proj",
        .header = if (custom.is_codegen) loop_ops.LOOP_HEADER else "",
        .source = if (custom.is_codegen) loop_ops.LOOP_PROJ_SOURCE else "",
        .inputs = &.{
            .{ .name = "base", .ty = par("T") },
            .{ .name = "aux", .ty = par("T") },
            .{ .name = "mid", .ty = par("FT") },
            .{ .name = "b", .ty = par("WT") },
            .{ .name = "p0", .ty = par("FT") },
            .{ .name = "p1", .ty = par("FT") },
            .{ .name = "p2", .ty = par("FT") },
            .{ .name = "stats", .ty = par("FT") },
            .{ .name = "scale", .ty = fix(.float32), .scalar = true },
            .{ .name = "flags", .ty = fix(.int32), .scalar = true },
            .{ .name = "eps_s", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "OP", .kind = .fc_int, .ints = &.{ 0, 1, 2, 3, 4, 5 } },
            .{ .name = "LAYOUT", .kind = .fc_int, .ints = &.{ 0, 1, 2 } },
            .{ .name = "GROUPED_W", .kind = .fc_bool },
            .{ .name = "TILE_M", .kind = .fc_int, .ints = &.{ 1, 4 } },
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "WT", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "FT", .kind = .fc_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_loop_entry_norm_concat",
        .header = if (custom.is_codegen) loop_ops.LOOP_HEADER else "",
        .source = if (custom.is_codegen) loop_ops.ENTRY_NORM_CONCAT_SOURCE else "",
        .inputs = &.{
            .{ .name = "anchor", .ty = par("T") },
            .{ .name = "prev", .ty = par("T") },
            .{ .name = "norm_s_w", .ty = par("NSW") },
            .{ .name = "norm_a_w", .ty = par("NAW") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
            .{ .name = "modes", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "cat", .ty = par("OT") },
            .{ .name = "stats", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "NSW", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "NAW", .kind = .fc_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_loop_lora_pair_swiglu",
        .header = if (custom.is_codegen) loop_ops.LOOP_HEADER else "",
        .source = if (custom.is_codegen) loop_ops.LORA_PAIR_SWIGLU_SOURCE else "",
        .inputs = &.{
            .{ .name = "base_g", .ty = par("TG") },
            .{ .name = "base_u", .ty = par("TU") },
            .{ .name = "mid_g", .ty = fix(.float32) },
            .{ .name = "mid_u", .ty = fix(.float32) },
            .{ .name = "b_g", .ty = par("WG") },
            .{ .name = "b_u", .ty = par("WU") },
            .{ .name = "scale_g", .ty = fix(.float32), .scalar = true },
            .{ .name = "scale_u", .ty = fix(.float32), .scalar = true },
            .{ .name = "limit", .ty = fix(.float32), .scalar = true },
            .{ .name = "flags", .ty = fix(.int32), .scalar = true },
            .{ .name = "mg_stride", .ty = fix(.int32), .scalar = true },
            .{ .name = "mg_off", .ty = fix(.int32), .scalar = true },
            .{ .name = "mu_stride", .ty = fix(.int32), .scalar = true },
            .{ .name = "mu_off", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "TG", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "TU", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "WG", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "WU", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_loop_lora_up_rmsnorm",
        .header = if (custom.is_codegen) loop_ops.LORA_UP_RMSNORM_HEADER else "",
        .source = if (custom.is_codegen) loop_ops.LORA_UP_RMSNORM_SOURCE else "",
        .inputs = &.{
            .{ .name = "base", .ty = par("T") },
            .{ .name = "mid", .ty = fix(.float32) },
            .{ .name = "b", .ty = par("WT") },
            .{ .name = "norm_w", .ty = par("NW") },
            .{ .name = "scale", .ty = fix(.float32), .scalar = true },
            .{ .name = "flags", .ty = fix(.int32), .scalar = true },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "CAP", .kind = .fc_int, .ints = &.{ 8, 16, 32 } },
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "WT", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "NW", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_loop_lora_up_expand",
        .header = if (custom.is_codegen) loop_ops.LOOP_HEADER else "",
        .source = if (custom.is_codegen) loop_ops.LORA_UP_EXPAND_SOURCE else "",
        .inputs = &.{
            .{ .name = "base", .ty = par("T") },
            .{ .name = "mid", .ty = fix(.float32) },
            .{ .name = "b", .ty = par("WT") },
            .{ .name = "x", .ty = par("XT") },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32), .scalar = true },
            .{ .name = "flags", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "out", .ty = par("XT") }},
        .params = &.{
            .{ .name = "HC", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "WT", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "XT", .kind = .fc_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_loop_up_proj_ss",
        .header = if (custom.is_codegen) loop_ops.LOOP_HEADER else "",
        .source = if (custom.is_codegen) loop_ops.UP_PROJ_SS_SOURCE else "",
        .inputs = &.{
            .{ .name = "mid", .ty = fix(.float32) },
            .{ .name = "b", .ty = par("WT") },
            .{ .name = "hc_s", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "acc_out", .ty = fix(.float32) },
            .{ .name = "part_ss", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "GROUPED_W", .kind = .fc_bool },
            .{ .name = "TILE_M", .kind = .fc_int, .ints = &.{ 1, 4 } },
            .{ .name = "WT", .kind = .fc_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_loop_up_mix_rms",
        .header = if (custom.is_codegen) loop_ops.LOOP_HEADER else "",
        .source = if (custom.is_codegen) loop_ops.UP_MIX_RMS_SOURCE else "",
        .inputs = &.{
            .{ .name = "base", .ty = par("T") },
            .{ .name = "aux", .ty = par("T") },
            .{ .name = "acc", .ty = fix(.float32) },
            .{ .name = "part_ss", .ty = fix(.float32) },
            .{ .name = "p0", .ty = fix(.float32) },
            .{ .name = "p1", .ty = fix(.float32) },
            .{ .name = "p2", .ty = fix(.float32) },
            .{ .name = "stats", .ty = fix(.float32) },
            .{ .name = "flags", .ty = fix(.int32), .scalar = true },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "MODE", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_loop_lora_up_rope",
        .header = if (custom.is_codegen) loop_ops.LOOP_HEADER else "",
        .source = if (custom.is_codegen) loop_ops.LORA_UP_ROPE_SOURCE else "",
        .inputs = &.{
            .{ .name = "base", .ty = par("T") },
            .{ .name = "mid", .ty = fix(.float32) },
            .{ .name = "b", .ty = par("WT") },
            .{ .name = "freqs", .ty = fix(.float32) },
            .{ .name = "pos", .ty = fix(.int32) },
            .{ .name = "scale", .ty = fix(.float32), .scalar = true },
            .{ .name = "flags", .ty = fix(.int32), .scalar = true },
            .{ .name = "head_dim", .ty = fix(.int32), .scalar = true },
            .{ .name = "rope_dim", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "WT", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_loop_lora_down_splitk",
        .header = if (custom.is_codegen) loop_ops.LOOP_HEADER else "",
        .source = if (custom.is_codegen) loop_ops.LORA_DOWN_SPLITK_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "a_t", .ty = par("WT") },
            .{ .name = "s_k_arg", .ty = fix(.int32), .scalar = true },
            .{ .name = "chunk_k_arg", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "out", .ty = fix(.float32) },
            .{ .name = "part", .ty = fix(.float32) },
            .{ .name = "ctr", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "LAYOUT", .kind = .fc_int, .ints = &.{ 0, 1, 2 } },
            .{ .name = "GROUPED_W", .kind = .fc_bool },
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "WT", .kind = .fc_dtype, .dtypes = &floats },
        },
    },
    .{
        .name = "sushi_loop_lora_up_rmsnorm_mt",
        .header = if (custom.is_codegen) loop_ops.LOOP_HEADER else "",
        .source = if (custom.is_codegen) loop_ops.LORA_UP_RMSNORM_MT_SOURCE else "",
        .inputs = &.{
            .{ .name = "base", .ty = par("T") },
            .{ .name = "mid", .ty = fix(.float32) },
            .{ .name = "b", .ty = par("WT") },
            .{ .name = "norm_w", .ty = par("NW") },
            .{ .name = "scale", .ty = fix(.float32), .scalar = true },
            .{ .name = "flags", .ty = fix(.int32), .scalar = true },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "out", .ty = par("OT") },
            .{ .name = "ctr", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "CTR_OFF", .kind = .fc_int },
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "WT", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "NW", .kind = .fc_dtype, .dtypes = &floats },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &floats },
        },
    },
};

pub const specs: []const KernelSpec = static_specs ++ vqmm_ks_specs ++ vqmm_msg_specs ++
    fast8_dense.metallib_specs ++ fast6_dense.metallib_specs;

/// Engine / Metal / Route contract self-test kernels (6 tiny contract-specific self-tests; excluded from
/// shipping `sushi.metallib` and stitched only into test/ubench metallibs when `include_test_kernels = true`).
pub const test_specs: []const KernelSpec = &.{
    .{
        .name = "sushi_test_add",
        .disambig = "k",
        .source = "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);",
        .inputs = &.{.{ .name = "x", .ty = fix(.float32) }},
        .outputs = &.{.{ .name = "out", .ty = fix(.float32) }},
        .params = &.{.{ .name = "K", .kind = .fc_int }},
    },
    .{
        .name = "sushi_test_add",
        .disambig = "kl",
        .source = "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K) + float(L) * 0.0f;",
        .inputs = &.{.{ .name = "x", .ty = fix(.float32) }},
        .outputs = &.{.{ .name = "out", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "L", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_test_wide_targs",
        .source = "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(A0 + A1 + A2 + A3 + A4 + A5 + A6 + A7 + A8 + A9 + A10 + A11 + A12 + A13 + A14 + A15 + A16);",
        .inputs = &.{.{ .name = "x", .ty = fix(.float32) }},
        .outputs = &.{.{ .name = "out", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "A0", .kind = .fc_int },  .{ .name = "A1", .kind = .fc_int },
            .{ .name = "A2", .kind = .fc_int },  .{ .name = "A3", .kind = .fc_int },
            .{ .name = "A4", .kind = .fc_int },  .{ .name = "A5", .kind = .fc_int },
            .{ .name = "A6", .kind = .fc_int },  .{ .name = "A7", .kind = .fc_int },
            .{ .name = "A8", .kind = .fc_int },  .{ .name = "A9", .kind = .fc_int },
            .{ .name = "A10", .kind = .fc_int }, .{ .name = "A11", .kind = .fc_int },
            .{ .name = "A12", .kind = .fc_int }, .{ .name = "A13", .kind = .fc_int },
            .{ .name = "A14", .kind = .fc_int }, .{ .name = "A15", .kind = .fc_int },
            .{ .name = "A16", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_test_range_copy",
        .source = "uint i = thread_position_in_grid.x; if (i >= uint(r[0]) && i < uint(r[1])) out[i] = x[i];",
        .inputs = &.{
            .{ .name = "x", .ty = fix(.float32) },
            .{ .name = "r", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.float32) }},
    },
    .{
        .name = "sushi_test_counted_sum",
        .source =
        \\const uint g = threadgroup_position_in_grid.x;
        \\device atomic_uint *c = (device atomic_uint *)ctr;
        \\threadgroup bool last[1];
        \\if (thread_index_in_threadgroup == 0) {
        \\  atomic_store_explicit(c + CTR + g, x[g], memory_order_relaxed);
        \\  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        \\  last[0] = atomic_fetch_add_explicit(c, 1u, memory_order_relaxed) == uint(G - 1);
        \\  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (!last[0] || thread_index_in_threadgroup != 0) return;
        \\uint sum = 0;
        \\for (uint i = 0; i < uint(G); i++) sum += atomic_load_explicit(c + CTR + i, memory_order_relaxed);
        \\out[0] = sum;
        \\atomic_store_explicit(c, 0u, memory_order_relaxed);
        ,
        .inputs = &.{.{ .name = "x", .ty = fix(.uint32) }},
        .outputs = &.{
            .{ .name = "out", .ty = fix(.uint32) },
            .{ .name = "ctr", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "CTR", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_test_engine_probe",
        .source =
        \\uint i = thread_position_in_grid.x;
        \\out[i] = T(float(x[i]) * float(SCALE) + float(w[i % uint(w_shape[0])]) + bias);
        \\tail[i] = x_ndim + int(w_strides[0]);
        ,
        .inputs = &.{
            .{ .name = "x", .ty = fix(.float32) },
            .{ .name = "w", .ty = fix(.float32) },
            .{ .name = "bias", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "out", .ty = par("T") },
            .{ .name = "tail", .ty = fix(.int32) },
        },
        .params = &.{
            .{ .name = "SCALE", .kind = .fc_int },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
        },
    },
};

test "FAST8 resolves native f32 head and gathered bf16 embeddings" {
    var out: custom.Resolved = undefined;
    const w = custom.RuntimeInput{ .name = "w", .dtype = .int8 };
    const sc = custom.RuntimeInput{ .name = "sc", .dtype = .float16 };
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_fast8_gemv_w8a16", &.{ .{ .name = "x", .dtype = .bfloat16 }, w, sc }, &.{.float32}, &.{
        .{ .name = "T", .value = cd(.bfloat16) },
        .{ .name = "OT", .value = cd(.float32) },
        .{ .name = "G", .value = ci(128) },
        .{ .name = "NR", .value = ci(4) },
        .{ .name = "BM_V", .value = ci(1) },
        .{ .name = "GROUPED", .value = .{ .boolean = false } },
    }, &out));
    try std.testing.expectEqual(2, out.intSlice().len);
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_fast8_smat_w8a16", &.{ .{ .name = "x", .dtype = .bfloat16 }, w, sc }, &.{.bfloat16}, &.{.{ .name = "T", .value = cd(.bfloat16) }}, &out));
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_fast8_smat_w8a16", &.{ .{ .name = "x", .dtype = .bfloat16 }, w, sc }, &.{.float32}, &.{.{ .name = "T", .value = cd(.bfloat16) }}, &out));
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_fast8_smat_w8a16", &.{ .{ .name = "x", .dtype = .float16 }, w, sc }, &.{.float16}, &.{.{ .name = "T", .value = cd(.float16) }}, &out));
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_fast8_gather_dequant", &.{ w, sc, .{ .name = "ids", .dtype = .uint32 } }, &.{.bfloat16}, &.{}, &out));
}

test "FAST6-G1 resolves quantization, both GEMVs, NAX, fallback and row operations" {
    var out: custom.Resolved = undefined;
    const x = custom.RuntimeInput{ .name = "x", .dtype = .bfloat16 };
    const w = custom.RuntimeInput{ .name = "w", .dtype = .int32 };
    const sc = custom.RuntimeInput{ .name = "sc", .dtype = .float32 };
    const m = custom.RuntimeInput{ .name = "M_size", .dtype = .int32, .scalar = true };
    const t = custom.RuntimeTarg{ .name = "T", .value = cd(.bfloat16) };
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_fast6_g1_quant_a8", &.{ x, m, .{ .name = "RPAD_size", .dtype = .int32, .scalar = true } }, &.{ .int8, .float32 }, &.{t}, &out));
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_fast6_g1_smat_w6a16", &.{ x, w, sc }, &.{.bfloat16}, &.{t}, &out));
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_fast6_g1_smat_w6a16", &.{ x, w, sc }, &.{.float32}, &.{t}, &out));
    for ([_][]const u8{ "sushi_fast6_g1_gemv_w6a16", "sushi_fast6_g1_gemv_w6a16_splitk" }) |name| {
        for ([_]i32{ 1, 2, 4, 8 }) |bm| try std.testing.expect(custom.resolveSpecs(specs, name, &.{ x, w, sc }, &.{.bfloat16}, &.{ t, .{ .name = "BM_V", .value = ci(bm) } }, &out));
    }
    const inputs = [_]custom.RuntimeInput{ .{ .name = "xq", .dtype = .int8 }, .{ .name = "xs", .dtype = .float32 }, w, sc, m };
    for ([_][]const u8{ "sushi_fast6_g1_regnax32", "sushi_fast6_g1_w6a8_fallback" }) |name| {
        try std.testing.expect(custom.resolveSpecs(specs, name, &inputs, &.{.bfloat16}, &.{t}, &out));
    }
    for ([_]i32{ 64, 128 }) |bm| try std.testing.expect(custom.resolveSpecs(specs, "sushi_fast6_g1_tgnax", &inputs, &.{.bfloat16}, &.{ t, .{ .name = "BM_TILE", .value = ci(bm) } }, &out));
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_fast6_g1_dequant_rows", &.{ w, sc, .{ .name = "r0", .dtype = .int32, .scalar = true } }, &.{.bfloat16}, &.{}, &out));
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_fast6_g1_score_shortlist", &.{ x, w, sc, .{ .name = "ids", .dtype = .uint32 } }, &.{.bfloat16}, &.{ t, .{ .name = "IT", .value = cd(.uint32) } }, &out));
}
