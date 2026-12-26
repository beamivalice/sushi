//! Shared Sushi Cooler custom kernels catalog (`sushi.metallib`).
//! Covers every shared custom kernel across `src/*.zig` and `src/tensor/matmul.zig`.
//! Single source of truth for both `gen-metallib` and runtime `kernel.zig` resolution.

const std = @import("std");
const custom = @import("metallib_custom.zig");
const fast8_dense = @import("../kernels/fast8_dense_msl.zig");
const fast6_dense = @import("../kernels/fast6_dense_msl.zig");
const qad_int4 = @import("../kernels/qad_int4_msl.zig");
const matmul = @import("../kernels/msl/matmul.zig");
const hc = @import("../kernels/msl/hc.zig");
const sparse = @import("../kernels/msl/sparse.zig");
const sampler = @import("../kernels/msl/sampler.zig");
const sampler_par = @import("../kernels/msl/sampler_par.zig");
const trunk = @import("../kernels/msl/trunk.zig");
const attn = @import("../kernels/msl/attn.zig");
const router = @import("../kernels/msl/moe_router.zig");
const stream_compute = @import("../kernels/msl/moe_stream_compute.zig");
const gqmv = @import("../kernels/msl/moe_gqmv.zig");
const expert_bf16 = @import("../kernels/msl/expert_bf16.zig");
const fp8 = @import("../kernels/msl/fp8_block.zig");
const fp8_int8 = @import("../kernels/msl/fp8_int8.zig");
const mtp = @import("../kernels/msl/mtp.zig");
const mtp_dense = @import("../kernels/msl/mtp_dense.zig");
const mtp_qmv = @import("../kernels/msl/mtp_qmv.zig");
const verify_moe = @import("../kernels/msl/verify_moe.zig");
const verify_qmm = @import("../kernels/msl/verify_qmm.zig");
const affine_int8 = @import("../kernels/msl/affine_int8.zig");
const kv_quant = @import("../kernels/msl/kv_quant.zig");
const loop_ops = @import("../kernels/msl/loop_ops.zig");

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
        .source = if (custom.is_codegen) matmul.group_accum_source else "",
        .inputs = &.{.{ .name = "parts", .ty = fix(.float32) }},
        .outputs = &.{.{ .name = "out", .ty = par("OUT_T") }},
        .params = &.{
            .{ .name = "PARTS", .kind = .fc_int },
            .{ .name = "MN", .kind = .fc_int },
            .{ .name = "OUT_T", .kind = .ct_dtype, .dtypes = &floats },
        },
    },

    // ── src/hc_kernels.zig (1 shared kernel; DSv41-only HC kernels live in src/dsv41/metallib.zig) ──
    .{
        .name = "sushi_hc_mix",
        .header = if (custom.is_codegen) hc.HC_HEADER else "",
        .source = if (custom.is_codegen) hc.HC_MIX_SOURCE else "",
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
        .header = if (custom.is_codegen) sparse.TOPK_HEADER else "",
        .source = if (custom.is_codegen) sparse.TOPK_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = fix(.float32) },
            .{ .name = "kk", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.int32) }},
        .params = &.{.{ .name = "TG", .kind = .fc_int }},
    },
    .{
        .name = "sushi_topk_below",
        .header = if (custom.is_codegen) sparse.TOPK_HEADER else "",
        .source = if (custom.is_codegen) sparse.TOPK_BELOW_SOURCE else "",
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
        .header = if (custom.is_codegen) sparse.TOPK_HEADER else "",
        .source = if (custom.is_codegen) sparse.TOPK_CHUNK_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = fix(.float32) },
            .{ .name = "kk", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.int32) }},
        .params = &.{.{ .name = "TG", .kind = .fc_int }},
    },
    .{
        .name = "sushi_topk_merge",
        .header = if (custom.is_codegen) sparse.TOPK_HEADER else "",
        .source = if (custom.is_codegen) sparse.TOPK_MERGE_SOURCE else "",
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
        .source = if (custom.is_codegen) sparse.IDX_SCORE_SOURCE else "",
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
        .header = if (custom.is_codegen) sampler.HEADER else "",
        .source = if (custom.is_codegen) sampler.SOURCE else "",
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
        .header = if (custom.is_codegen) sampler_par.SD1_HEADER else "",
        .source = if (custom.is_codegen) sampler_par.SD1_P1_SOURCE else "",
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
        .header = if (custom.is_codegen) sampler_par.SD1_HEADER else "",
        .source = if (custom.is_codegen) sampler_par.SD1_P2_SOURCE else "",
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
        .header = if (custom.is_codegen) sampler_par.SD1_HEADER else "",
        .source = if (custom.is_codegen) sampler_par.SD1_P3_SOURCE else "",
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
        .header = if (custom.is_codegen) sampler_par.SD1_HEADER else "",
        .source = if (custom.is_codegen) sampler_par.SD1_P4_SOURCE else "",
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
        .header = if (custom.is_codegen) sampler_par.SD1_HEADER else "",
        .source = if (custom.is_codegen) sampler_par.SD1_P5_SOURCE else "",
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
        .header = if (custom.is_codegen) sampler.HEADER else "",
        .source = if (custom.is_codegen) sampler.REJECT_SOURCE else "",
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
        .header = if (custom.is_codegen) sampler_par.REJ_PAR_HEADER else "",
        .source = if (custom.is_codegen) sampler_par.REJ_P1_SOURCE else "",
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
            .{ .name = "TG", .kind = .fc_int, .ints = &.{256} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_rej_p2",
        .header = if (custom.is_codegen) sampler_par.REJ_PAR_HEADER else "",
        .source = if (custom.is_codegen) sampler_par.REJ_P2_SOURCE else "",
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
            .{ .name = "TG", .kind = .fc_int, .ints = &.{256} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_rej_p3",
        .header = if (custom.is_codegen) sampler_par.REJ_PAR_HEADER else "",
        .source = if (custom.is_codegen) sampler_par.REJ_P3_SOURCE else "",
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
        .header = if (custom.is_codegen) sampler_par.REJ_PAR_HEADER else "",
        .source = if (custom.is_codegen) sampler_par.REJ_P4_SOURCE else "",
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
            .{ .name = "TG", .kind = .fc_int, .ints = &.{256} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        },
        .fc_filter = samplerDrawFcFilter,
    },
    .{
        .name = "sushi_rej_p5",
        .header = if (custom.is_codegen) sampler_par.REJ_PAR_HEADER else "",
        .source = if (custom.is_codegen) sampler_par.REJ_P5_SOURCE else "",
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
        .source = if (custom.is_codegen) trunk.SWIGLU_SOURCE else "",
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
        .source = if (custom.is_codegen) kv_quant.APPEND_AFFINE_SOURCE else "",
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
    .{
        .name = "sushi_kv_sym_i8_append",
        .source = if (custom.is_codegen) kv_quant.APPEND_SYM_I8_SOURCE else "",
        .inputs = &.{
            .{ .name = "src_k", .ty = par("T") },
            .{ .name = "src_v", .ty = par("T") },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "k_q", .ty = fix(.uint32) },
            .{ .name = "k_sc", .ty = fix(.float16) },
            .{ .name = "v_q", .ty = fix(.uint32) },
            .{ .name = "v_sc", .ty = fix(.float16) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 16, 32, 64, 128 } },
        },
    },
    .{
        .name = "sushi_kv_sym_i8_quantize",
        .source = if (custom.is_codegen) kv_quant.QUANTIZE_SYM_I8_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
        },
        .outputs = &.{
            .{ .name = "q_out", .ty = fix(.uint32) },
            .{ .name = "sc_out", .ty = fix(.float16) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 16, 32, 64, 128 } },
        },
    },
    .{
        .name = "sushi_kv_sym_i8_dequantize",
        .source = if (custom.is_codegen) kv_quant.DEQUANTIZE_SYM_I8_SOURCE else "",
        .inputs = &.{
            .{ .name = "q", .ty = fix(.uint32) },
            .{ .name = "sc", .ty = fix(.float16) },
        },
        .outputs = &.{
            .{ .name = "out", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 16, 32, 64, 128 } },
        },
    },

    // ── src/attn_kernels.zig (4 kernels, 1 NAX) ──
    .{
        .name = "sushi_attn_pd",
        .header = if (custom.is_codegen) attn.ATTN_PD_KERNEL_HEADER else "",
        .source = if (custom.is_codegen) attn.ATTN_PD_KERNEL_SOURCE else "",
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
        .header = if (custom.is_codegen) attn.KV_UNPACK_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER else "",
        .source = if (custom.is_codegen) attn.QSA_ATTN_Q_SOURCE else "",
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
        .header = if (custom.is_codegen) attn.KV_UNPACK_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER else "",
        .source = if (custom.is_codegen) attn.QSA_ATTN_Q_SOURCE else "",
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
        .name = "sushi_attn_qsa256_qsplit",
        .disambig = "s",
        .header = if (custom.is_codegen) attn.KV_UNPACK_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER else "",
        .source = if (custom.is_codegen) attn.QSA_ATTN_Q_SOURCE else "",
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "kq", .ty = fix(.uint32) },
            .{ .name = "ksc", .ty = fix(.float16) },
            .{ .name = "kbi", .ty = fix(.float16) },
            .{ .name = "vq", .ty = fix(.uint32) },
            .{ .name = "vsc", .ty = fix(.float16) },
            .{ .name = "vbi", .ty = fix(.float16) },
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
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{8} },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "QUANT", .kind = .ct_int, .ints = &.{2} },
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
        .disambig = "q",
        .header = if (custom.is_codegen) attn.KV_UNPACK_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER else "",
        .source = if (custom.is_codegen) attn.QSA_ATTN_SLOTS_SOURCE else "",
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
        // Slot-batched (2..4 slots, equal width qL >= 1) sym_i8 variant (fp16 scales, zero bias reads).
        .name = "sushi_attn_qsa256_qsplit_slots",
        .disambig = "s",
        .header = if (custom.is_codegen) attn.KV_UNPACK_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER else "",
        .source = if (custom.is_codegen) attn.QSA_ATTN_SLOTS_SOURCE else "",
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "kq0", .ty = fix(.uint32) },
            .{ .name = "ksc0", .ty = fix(.float16) },
            .{ .name = "kbi0", .ty = fix(.float16) },
            .{ .name = "vq0", .ty = fix(.uint32) },
            .{ .name = "vsc0", .ty = fix(.float16) },
            .{ .name = "vbi0", .ty = fix(.float16) },
            .{ .name = "kq1", .ty = fix(.uint32) },
            .{ .name = "ksc1", .ty = fix(.float16) },
            .{ .name = "kbi1", .ty = fix(.float16) },
            .{ .name = "vq1", .ty = fix(.uint32) },
            .{ .name = "vsc1", .ty = fix(.float16) },
            .{ .name = "vbi1", .ty = fix(.float16) },
            .{ .name = "kq2", .ty = fix(.uint32) },
            .{ .name = "ksc2", .ty = fix(.float16) },
            .{ .name = "kbi2", .ty = fix(.float16) },
            .{ .name = "vq2", .ty = fix(.uint32) },
            .{ .name = "vsc2", .ty = fix(.float16) },
            .{ .name = "vbi2", .ty = fix(.float16) },
            .{ .name = "kq3", .ty = fix(.uint32) },
            .{ .name = "ksc3", .ty = fix(.float16) },
            .{ .name = "kbi3", .ty = fix(.float16) },
            .{ .name = "vq3", .ty = fix(.uint32) },
            .{ .name = "vsc3", .ty = fix(.float16) },
            .{ .name = "vbi3", .ty = fix(.float16) },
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
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{8} },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "QUANT", .kind = .ct_int, .ints = &.{2} },
            .{ .name = "DK", .kind = .fc_int },
            .{ .name = "DV", .kind = .fc_int },
            .{ .name = "SPARSE", .kind = .fc_int, .ints = &.{1} },
        },
        .fc_filter = qsaQsplitFcFilter,
    },
    .{
        // Slot-batched (2..8 slots, equal width qL >= 1) bf16/f16 variant of the split pass.
        .name = "sushi_attn_qsa256_qsplit_bf16_slots",
        .header = if (custom.is_codegen) attn.KV_UNPACK_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER else "",
        .source = if (custom.is_codegen) attn.QSA_BF16_SLOTS_SOURCE else "",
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
        .header = if (custom.is_codegen) attn.ATTN_QSA256_KERNEL_HEADER else "",
        .source = if (custom.is_codegen) attn.QSA_ATTN_MERGE_SOURCE else "",
        .inputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pml", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{.{ .name = "T", .kind = .ct_dtype, .dtypes = &floats }},
    },

    // ── src/router_pf_nax.zig (1 NAX kernel) ──
    .{
        .name = "sushi_router_pf_nax",
        .nax = true,
        .header = if (custom.is_codegen) @embedFile("../kernels/router_pf_nax_header.metal") else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/router_pf_nax.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w", .ty = par("T") },
        },
        .outputs = &.{.{ .name = "logits", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
        },
    },

    // ── src/moe_router.zig (2 fc_dtype kernels) ──
    .{
        .name = "sushi_moe_router_softmax",
        .source = if (custom.is_codegen) router.ROUTER_SOURCES[0] else "",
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
        .name = "sushi_moe_router_softmax_gate",
        .source = if (custom.is_codegen) router.ROUTER_SOURCES[1] else "",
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
        .source = if (custom.is_codegen) stream_compute.EXPERT_PICK_SOURCE else "",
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
        .header = if (custom.is_codegen) gqmv.GQMV_AFFINE_HEADER else "",
        .source = if (custom.is_codegen) gqmv.GQMV_SOURCES[0] else "",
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
        .header = if (custom.is_codegen) gqmv.GQMV_AFFINE_HEADER else "",
        .source = if (custom.is_codegen) gqmv.GQMV_SOURCES[1] else "",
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
        .header = if (custom.is_codegen) gqmv.GQMV_AFFINE_HEADER else "",
        .source = if (custom.is_codegen) gqmv.GQMV_GATEUP_SOURCE else "",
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
        .header = if (custom.is_codegen) gqmv.GQMV_AFFINE_HEADER else "",
        .source = if (custom.is_codegen) gqmv.GQMV_GATEUP_ROWS_SOURCE else "",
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
        .header = if (custom.is_codegen) gqmv.GQMV_AFFINE_HEADER else "",
        .source = if (custom.is_codegen) gqmv.GQMV_DOWNRED_SOURCE else "",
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
        .header = if (custom.is_codegen) gqmv.GQMV_AFFINE_HEADER else "",
        .source = if (custom.is_codegen) gqmv.GQMV_DOWNRED_ROWS_SOURCE else "",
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
        .source = if (custom.is_codegen) gqmv.SUSHI_QMV_ROWS_SOURCE else "",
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
        .source = if (custom.is_codegen) expert_bf16.GATEUP_SOURCE else "",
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
        .source = if (custom.is_codegen) expert_bf16.DOWNRED_SOURCE else "",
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
        .source = if (custom.is_codegen) expert_bf16.RES_GATEUP_SOURCE else "",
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
        .source = if (custom.is_codegen) expert_bf16.DOWNRED_REG_SOURCE else "",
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
        .source = if (custom.is_codegen) expert_bf16.ROUTE_PACK_SOURCE else "",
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
        .source = if (custom.is_codegen) expert_bf16.RES_GATEUP_GROUPED_SOURCE else "",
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
        .source = if (custom.is_codegen) expert_bf16.RES_DOWN_GROUPED_SOURCE else "",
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
        .source = if (custom.is_codegen) expert_bf16.WEIGHTED_SUM_SOURCE else "",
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
        .header = if (custom.is_codegen) fp8.E4M3_HEADER else "",
        .source = if (custom.is_codegen) fp8.GEMV_DIRECT_CAP ++ fp8.GEMV_HEAD ++ fp8.GEMV_DIRECT ++ fp8.GEMV_TAIL ++ fp8.GEMV_STORE_1 else "",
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
        .header = if (custom.is_codegen) fp8.E4M3_HEADER else "",
        .source = if (custom.is_codegen) fp8.GEMV_DIRECT_CAP ++ fp8.GEMV_HEAD ++ fp8.GEMV_DIRECT ++ fp8.GEMV_TAIL ++ fp8.GEMV_STORE_3 else "",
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
        .header = if (custom.is_codegen) fp8.E4M3_HEADER else "",
        .source = if (custom.is_codegen) fp8.GEMV_STAGED_CAP ++ fp8.GEMV_HEAD ++ fp8.GEMV_STAGED ++ fp8.GEMV_TAIL ++ fp8.GEMV_STORE_1 else "",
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
        .header = if (custom.is_codegen) fp8.E4M3_HEADER else "",
        .source = if (custom.is_codegen) fp8.GEMV_STAGED_CAP ++ fp8.GEMV_HEAD ++ fp8.GEMV_STAGED ++ fp8.GEMV_TAIL ++ fp8.GEMV_STORE_3 else "",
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
        .header = if (custom.is_codegen) fp8.E4M3_HEADER else "",
        .source = if (custom.is_codegen) fp8.DEQUANT_BODY ++ fp8.DEQUANT_DST_1 ++ fp8.DEQUANT_TAIL else "",
        .inputs = &fp8_ins_dq,
        .outputs = &fp8_outs_1,
        .params = &([_]ParamSpec{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &floats },
        } ++ fp8_common_fcs),
    },
    .{
        .name = "sushi_fp8_block_dequant3",
        .header = if (custom.is_codegen) fp8.E4M3_HEADER else "",
        .source = if (custom.is_codegen) fp8.DEQUANT_BODY ++ fp8.DEQUANT_DST_3 ++ fp8.DEQUANT_TAIL else "",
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
        .header = if (custom.is_codegen) mtp.TOP32_ORDINAL_HEADER else "",
        .source = if (custom.is_codegen) mtp.TOP32_PARTIAL_SRC else "",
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
        .source = if (custom.is_codegen) mtp.TOP32_FINAL_SRC else "",
        .inputs = &.{
            .{ .name = "cand_ord", .ty = fix(.uint32) },
            .{ .name = "cand_idx", .ty = fix(.uint32) },
        },
        .outputs = &.{.{ .name = "token_ids", .ty = fix(.uint32) }},
    },
    .{
        .name = "sushi_mtp_indirect_gate_step",
        .source = if (custom.is_codegen) mtp.INDIRECT_GATE_STEP_SRC else "",
        .inputs = &.{
            .{ .name = "tok_in", .ty = fix(.uint32) },
            .{ .name = "conf_in", .ty = fix(.float32) },
            .{ .name = "full", .ty = fix(.uint32) },
            .{ .name = "params", .ty = fix(.uint32) },
        },
        .outputs = &.{
            .{ .name = "state", .ty = fix(.uint32) },
            .{ .name = "tokens_out", .ty = fix(.uint32) },
            .{ .name = "confs_out", .ty = fix(.float32) },
            .{ .name = "cond", .ty = fix(.uint32) },
        },
    },
    .{
        .name = "sushi_mtp_indirect_gate_chain",
        .source = if (custom.is_codegen) mtp.INDIRECT_GATE_CHAIN_SRC else "",
        .inputs = &.{
            .{ .name = "confs", .ty = fix(.float32) },
            .{ .name = "full", .ty = fix(.uint32) },
            .{ .name = "params", .ty = fix(.uint32) },
        },
        .outputs = &.{
            .{ .name = "count_out", .ty = fix(.uint32) },
            .{ .name = "cond", .ty = fix(.uint32) },
        },
    },

    // ── src/mtp_dense_rows.zig (2 kernels) ──
    .{
        .name = "mtp_dense_router_rows",
        .source = if (custom.is_codegen) mtp_dense.ROUTER_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = fix(.bfloat16) },
            .{ .name = "w", .ty = fix(.bfloat16) },
        },
        .outputs = &.{.{ .name = "y", .ty = fix(.bfloat16) }},
    },
    .{
        .name = "mtp_dense_gate_rows",
        .source = if (custom.is_codegen) mtp_dense.GATE_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = fix(.bfloat16) },
            .{ .name = "w", .ty = fix(.bfloat16) },
        },
        .outputs = &.{.{ .name = "y", .ty = fix(.bfloat16) }},
    },

    // ── src/mtp_qmv.zig (3 kernels) ──
    .{
        .name = "mtp_serial_qmv8_rows",
        .source = if (custom.is_codegen) mtp_qmv.SOURCE else "",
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
        .source = if (custom.is_codegen) mtp_qmv.STREAM_SOURCE else "",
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
        .source = if (custom.is_codegen) mtp_qmv.F32_GEMV_ROWS_SOURCE else "",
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
        .source = if (custom.is_codegen) verify_moe.VERIFY_EXPERT_REUSE_SOURCE else "",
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
        .source = if (custom.is_codegen) verify_moe.VERIFY_EXPERT_REDUCE_SOURCE else "",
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
        .source = if (custom.is_codegen) verify_moe.MTP_COARSE_PAIRS_SOURCE else "",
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
        .source = if (custom.is_codegen) verify_moe.VERIFY_ROUTE_PACK_SOURCE else "",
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
    fast8_dense.metallib_specs ++ fast6_dense.metallib_specs ++ qad_int4.metallib_specs;

/// Engine / Metal / Route contract self-test and ubench link kernels (excluded from
/// shipping `sushi.metallib` and stitched only into test/ubench metallibs when `include_test_kernels = true`).
const link_dep_dtypes = floats ++ i32_u32;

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
    // `trellis_ubench/bench_util.zig`'s chain link helper: copies `a` and waits on `d`, so
    // dependent bench chains run on the zero-MLX Cooler engine (test/ubench metallibs only).
    // Sentinel `64768.0f` (253 * 256) is exact in bf16/f16/f32/i32/u32 so LLVM cannot fold
    // the `d[0]` load away on narrow float or integer dep buffers; `(LEN > 1)` guards `LEN == 1`.
    .{
        .name = "sushi_trellis_bench_link",
        .source = if (custom.is_codegen)
            \\const uint i = thread_position_in_grid.x;
            \\if (LEN <= 0 || i >= uint(LEN)) return;
            \\out[i] = a[i];
            \\if (i == 0u && float(d[0]) == 64768.0f) out[0] = (LEN > 1) ? a[1] : -a[0];
        else
            "",
        .inputs = &.{
            .{ .name = "a", .ty = par("AT") },
            .{ .name = "d", .ty = par("DT") },
        },
        .outputs = &.{.{ .name = "out", .ty = par("AT") }},
        .params = &.{
            .{ .name = "AT", .kind = .io_dtype, .dtypes = &floats },
            .{ .name = "DT", .kind = .io_dtype, .dtypes = &link_dep_dtypes },
            .{ .name = "LEN", .kind = .fc_int },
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

test "fast8_dense and fast6_dense rotate/quant specs always bind K_OFFSET function constant" {
    const t = std.testing;
    var out: custom.Resolved = undefined;
    const m = custom.RuntimeInput{ .name = "M_size", .dtype = .int32, .scalar = true };
    const rpad = custom.RuntimeInput{ .name = "RPAD_size", .dtype = .int32, .scalar = true };
    const clamp = custom.RuntimeInput{ .name = "clamp_limit", .dtype = .float32, .scalar = true };

    for ([_]custom.Dtype{ .bfloat16, .float16, .float32 }) |dt| {
        const x = custom.RuntimeInput{ .name = "x", .dtype = dt };
        const t_arg = custom.RuntimeTarg{ .name = "T", .value = cd(dt) };

        // 1. Omitted K_OFFSET still binds default K_OFFSET=0 as a function constant (never 0-FC `.stock`).
        try t.expect(custom.resolveSpecs(specs, "sushi_fast8_rotate_a16", &.{x}, &.{dt}, &.{t_arg}, &out));
        try t.expectEqual(@as(usize, 1), out.intSlice().len);
        try t.expectEqual(@as(i32, 0), out.intSlice()[0].value);
        try t.expect(std.mem.indexOf(u8, out.hashKey(), "|i") != null);

        try t.expect(custom.resolveSpecs(specs, "sushi_fast8_quant_a8", &.{x}, &.{ .int8, .float32 }, &.{t_arg}, &out));
        try t.expectEqual(@as(usize, 1), out.intSlice().len);
        try t.expectEqual(@as(i32, 0), out.intSlice()[0].value);

        try t.expect(custom.resolveSpecs(specs, "sushi_fast8_quant_a8_g1", &.{ x, m, rpad }, &.{ .int8, .float32 }, &.{t_arg}, &out));
        try t.expectEqual(@as(usize, 1), out.intSlice().len);
        try t.expectEqual(@as(i32, 0), out.intSlice()[0].value);

        try t.expect(custom.resolveSpecs(specs, "sushi_fast8_swiglu_quant_a8", &.{
            .{ .name = "gate", .dtype = dt },
            .{ .name = "up", .dtype = dt },
            clamp,
        }, &.{ .int8, .float32 }, &.{t_arg}, &out));
        try t.expectEqual(@as(usize, 1), out.intSlice().len);
        try t.expectEqual(@as(i32, 0), out.intSlice()[0].value);

        try t.expect(custom.resolveSpecs(specs, "sushi_fast6_g1_quant_a8", &.{ x, m, rpad }, &.{ .int8, .float32 }, &.{t_arg}, &out));
        try t.expectEqual(@as(usize, 2), out.intSlice().len);
        try t.expectEqual(@as(i32, 0), out.intSlice()[0].value); // ROTATED default
        try t.expectEqual(@as(i32, 0), out.intSlice()[1].value); // K_OFFSET default

        // 2. Explicit non-zero K_OFFSET binds the exact grain offset and distinguishes the cache key.
        var key0_buf: [512]u8 = undefined;
        try t.expect(custom.resolveSpecs(specs, "sushi_fast8_rotate_a16", &.{x}, &.{dt}, &.{ t_arg, .{ .name = "K_OFFSET", .value = ci(0) } }, &out));
        const key0 = key0_buf[0..out.hashKey().len];
        @memcpy(key0, out.hashKey());
        try t.expect(custom.resolveSpecs(specs, "sushi_fast8_rotate_a16", &.{x}, &.{dt}, &.{ t_arg, .{ .name = "K_OFFSET", .value = ci(16) } }, &out));
        try t.expectEqual(@as(usize, 1), out.intSlice().len);
        try t.expectEqual(@as(i32, 16), out.intSlice()[0].value);
        try t.expect(!std.mem.eql(u8, key0, out.hashKey()));

        try t.expect(custom.resolveSpecs(specs, "sushi_fast6_g1_quant_a8", &.{ x, m, rpad }, &.{ .int8, .float32 }, &.{
            t_arg,
            .{ .name = "ROTATED", .value = ci(1) },
            .{ .name = "K_OFFSET", .value = ci(48) },
        }, &out));
        try t.expectEqual(@as(usize, 2), out.intSlice().len);
        try t.expectEqual(@as(i32, 1), out.intSlice()[0].value);
        try t.expectEqual(@as(i32, 48), out.intSlice()[1].value);
    }
}

test "shared sushi_router_pf_nax resolves bf16 and f16 to f32 logits" {
    var out: custom.Resolved = undefined;
    for (f16s) |dt| {
        try std.testing.expect(custom.resolveSpecs(
            specs,
            "sushi_router_pf_nax",
            &.{ .{ .name = "x", .dtype = dt }, .{ .name = "w", .dtype = dt } },
            &.{.float32},
            &.{.{ .name = "T", .value = cd(dt) }},
            &out,
        ));
    }
}

test "QSA split-K sym_i8 (QUANT=2) resolves solo and slots with fp16 scales" {
    var out: custom.Resolved = undefined;
    const q = custom.RuntimeInput{ .name = "q", .dtype = .bfloat16 };
    const scl = custom.RuntimeInput{ .name = "scl", .dtype = .float32 };
    const blks = custom.RuntimeInput{ .name = "blocks", .dtype = .int32 };
    const u32_in = custom.RuntimeInput{ .name = "kq", .dtype = .uint32 };
    const f16_in = custom.RuntimeInput{ .name = "ksc", .dtype = .float16 };
    const solo_ins = [_]custom.RuntimeInput{
        q,
        scl,
        blks,
        u32_in,
        f16_in,
        .{ .name = "kbi", .dtype = .float16 },
        .{ .name = "vq", .dtype = .uint32 },
        .{ .name = "vsc", .dtype = .float16 },
        .{ .name = "vbi", .dtype = .float16 },
    };
    const targs = [_]custom.RuntimeTarg{
        .{ .name = "T", .value = cd(.bfloat16) },
        .{ .name = "NSG", .value = ci(2) },
        .{ .name = "NSGT", .value = ci(4) },
        .{ .name = "BK", .value = ci(16) },
        .{ .name = "RATIO", .value = ci(4) },
        .{ .name = "BITS", .value = ci(8) },
        .{ .name = "GS", .value = ci(16) },
        .{ .name = "QUANT", .value = ci(2) },
        .{ .name = "DK", .value = ci(256) },
        .{ .name = "DV", .value = ci(256) },
        .{ .name = "SPARSE", .value = ci(1) },
    };
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_attn_qsa256_qsplit", &solo_ins, &.{ .float32, .float32 }, &targs, &out));
    const slots_ins = [_]custom.RuntimeInput{
        q,                                      scl,                                    blks,
        .{ .name = "kq0", .dtype = .uint32 },   .{ .name = "ksc0", .dtype = .float16 }, .{ .name = "kbi0", .dtype = .float16 },
        .{ .name = "vq0", .dtype = .uint32 },   .{ .name = "vsc0", .dtype = .float16 }, .{ .name = "vbi0", .dtype = .float16 },
        .{ .name = "kq1", .dtype = .uint32 },   .{ .name = "ksc1", .dtype = .float16 }, .{ .name = "kbi1", .dtype = .float16 },
        .{ .name = "vq1", .dtype = .uint32 },   .{ .name = "vsc1", .dtype = .float16 }, .{ .name = "vbi1", .dtype = .float16 },
        .{ .name = "kq2", .dtype = .uint32 },   .{ .name = "ksc2", .dtype = .float16 }, .{ .name = "kbi2", .dtype = .float16 },
        .{ .name = "vq2", .dtype = .uint32 },   .{ .name = "vsc2", .dtype = .float16 }, .{ .name = "vbi2", .dtype = .float16 },
        .{ .name = "kq3", .dtype = .uint32 },   .{ .name = "ksc3", .dtype = .float16 }, .{ .name = "kbi3", .dtype = .float16 },
        .{ .name = "vq3", .dtype = .uint32 },   .{ .name = "vsc3", .dtype = .float16 }, .{ .name = "vbi3", .dtype = .float16 },
        .{ .name = "meta", .dtype = .int32 },
    };
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_attn_qsa256_qsplit_slots", &slots_ins, &.{ .float32, .float32 }, &targs, &out));
}

test "QAD INT4 resolves all 11 kernels across bf16/f16/f32 and u32/i32 embed ids" {
    var out: custom.Resolved = undefined;
    const x_bf = custom.RuntimeInput{ .name = "x", .dtype = .bfloat16 };
    const x_f16 = custom.RuntimeInput{ .name = "x", .dtype = .float16 };
    const xq = custom.RuntimeInput{ .name = "xq", .dtype = .int8 };
    const xs = custom.RuntimeInput{ .name = "xs", .dtype = .float16 };
    const xsum = custom.RuntimeInput{ .name = "xsum", .dtype = .float32 };
    const wpk = custom.RuntimeInput{ .name = "w_pk", .dtype = .uint8 };
    const wsc = custom.RuntimeInput{ .name = "w_sc", .dtype = .float16 };
    const woff = custom.RuntimeInput{ .name = "w_off", .dtype = .float16 };
    const m = custom.RuntimeInput{ .name = "M_size", .dtype = .int32, .scalar = true };
    const t_bf = custom.RuntimeTarg{ .name = "T", .value = cd(.bfloat16) };
    const t_f16 = custom.RuntimeTarg{ .name = "T", .value = cd(.float16) };

    try std.testing.expect(custom.resolveSpecs(specs, "sushi_qad_quant_a8_per_tok", &.{x_bf}, &.{ .int8, .float16, .float32 }, &.{t_bf}, &out));
    for ([_][]const u8{
        "sushi_qad_gemv_m1_nr2",
        "sushi_qad_gemv_m1_splitk",
        "sushi_qad_nax_kpar_f16_bn16",
        "sushi_qad_nax_kpar_f16_bn32",
        "sushi_qad_prefill_w4a16_f16_128x64",
        "sushi_qad_smat_w4a16",
    }) |name| {
        for (floats) |odt| {
            try std.testing.expect(custom.resolveSpecs(specs, name, &.{ x_bf, wpk, wsc, woff }, &.{odt}, &.{t_bf}, &out));
            try std.testing.expect(custom.resolveSpecs(specs, name, &.{ x_f16, wpk, wsc, woff }, &.{odt}, &.{t_f16}, &out));
        }
    }
    for (floats) |odt| {
        try std.testing.expect(custom.resolveSpecs(specs, "sushi_qad_gemv_w4a8_m1_nr4", &.{ xq, xs, wpk, wsc, woff, m }, &.{odt}, &.{}, &out));
        try std.testing.expect(custom.resolveSpecs(specs, "sushi_qad_nax_kpar_i8_bn32", &.{ xq, xs, xsum, wpk, wsc, woff, m }, &.{odt}, &.{}, &out));
        try std.testing.expect(custom.resolveSpecs(specs, "sushi_qad_prefill_w4a8_64x64_16x64", &.{ xq, xs, xsum, wpk, wsc, woff, m }, &.{odt}, &.{}, &out));
    }
    for (i32_u32) |idt| {
        try std.testing.expect(custom.resolveSpecs(specs, "sushi_qad_embed_gather", &.{ wpk, wsc, woff, .{ .name = "ids", .dtype = idt } }, &.{.bfloat16}, &.{.{ .name = "IT", .value = cd(idt) }}, &out));
    }
}

test "trellis bench link resolves across input and output dtypes" {
    var out: custom.Resolved = undefined;
    const a_bf = custom.RuntimeInput{ .name = "a", .dtype = .bfloat16 };
    const a_f32 = custom.RuntimeInput{ .name = "a", .dtype = .float32 };
    const a_u32 = custom.RuntimeInput{ .name = "a", .dtype = .uint32 };
    const d_bf = custom.RuntimeInput{ .name = "d", .dtype = .bfloat16 };
    const d_f16 = custom.RuntimeInput{ .name = "d", .dtype = .float16 };
    const d_u32 = custom.RuntimeInput{ .name = "d", .dtype = .uint32 };
    const d_i32 = custom.RuntimeInput{ .name = "d", .dtype = .int32 };
    const len = custom.RuntimeTarg{ .name = "LEN", .value = ci(4096) };
    const len1 = custom.RuntimeTarg{ .name = "LEN", .value = ci(1) };
    try std.testing.expect(!custom.resolveSpecs(specs, "sushi_trellis_bench_link", &.{ a_bf, d_bf }, &.{.bfloat16}, &.{len}, &out));
    try std.testing.expect(custom.resolveSpecs(test_specs, "sushi_trellis_bench_link", &.{ a_bf, d_bf }, &.{.bfloat16}, &.{len}, &out));
    try std.testing.expectEqual(@as(usize, 1), out.n_ints);
    try std.testing.expect(custom.resolveSpecs(test_specs, "sushi_trellis_bench_link", &.{ a_f32, d_f16 }, &.{.float32}, &.{len}, &out));
    try std.testing.expectEqual(@as(usize, 1), out.n_ints);
    try std.testing.expect(custom.resolveSpecs(test_specs, "sushi_trellis_bench_link", &.{ a_f32, d_u32 }, &.{.float32}, &.{len1}, &out));
    try std.testing.expectEqual(@as(usize, 1), out.n_ints);
    try std.testing.expect(custom.resolveSpecs(test_specs, "sushi_trellis_bench_link", &.{ a_bf, d_i32 }, &.{.bfloat16}, &.{len}, &out));
    try std.testing.expect(!custom.resolveSpecs(test_specs, "sushi_trellis_bench_link", &.{ a_f32, d_bf }, &.{.bfloat16}, &.{len}, &out));
    try std.testing.expect(!custom.resolveSpecs(test_specs, "sushi_trellis_bench_link", &.{ a_u32, d_bf }, &.{.uint32}, &.{len}, &out));
}

test "metallib stripComments and emitter ignore commented shape/attributes after C++14 digit separators" {
    const a = std.testing.allocator;
    const s1 = try custom.stripComments(a, "uint n = 1'000u; // x_shape thread_position_in_grid\n");
    defer a.free(s1);
    try std.testing.expect(std.mem.indexOf(u8, s1, "x_shape") == null);
    try std.testing.expect(std.mem.indexOf(u8, s1, "thread_position_in_grid") == null);

    const s2 = try custom.stripComments(a, "uint m = 0x1'000u; char c = u8'a'; // x_strides\nconst char* u = \"unterminated\n// x_ndim\n");
    defer a.free(s2);
    try std.testing.expect(std.mem.indexOf(u8, s2, "x_strides") == null);
    try std.testing.expect(std.mem.indexOf(u8, s2, "x_ndim") == null);

    const demo_specs = [_]KernelSpec{.{
        .name = "digit_sep_comment_demo",
        .source = "uint n = 1'000u; // x_shape thread_position_in_grid\ny[0] = x[0] + float(n);",
        .inputs = &.{.{ .name = "x", .ty = fix(.float32) }},
        .outputs = &.{.{ .name = "y", .ty = fix(.float32) }},
    }};
    var emitted: std.ArrayList(u8) = .empty;
    defer emitted.deinit(a);
    try custom.emitSpecsUnitSharded(&emitted, a, &demo_specs, false, .by_spec, 0, 1);
    try std.testing.expect(std.mem.indexOf(u8, emitted.items, "x_shape [[buffer") == null);
    try std.testing.expect(std.mem.indexOf(u8, emitted.items, "thread_position_in_grid [[thread_position_in_grid]]") == null);
}

test "metallib stripComments and emitter splice backslash-newline continuations in line comments" {
    const a = std.testing.allocator;
    const s1 = try custom.stripComments(a, "// unused \\\n x_shape\n// crlf \\\r\n thread_position_in_grid\n");
    defer a.free(s1);
    try std.testing.expect(std.mem.indexOf(u8, s1, "x_shape") == null);
    try std.testing.expect(std.mem.indexOf(u8, s1, "thread_position_in_grid") == null);

    const demo_specs = [_]KernelSpec{.{
        .name = "line_splice_comment_demo",
        .source = "// unused \\\n x_shape\n// crlf \\\r\n thread_position_in_grid\ny[0] = x[0];",
        .inputs = &.{.{ .name = "x", .ty = fix(.float32) }},
        .outputs = &.{.{ .name = "y", .ty = fix(.float32) }},
    }};
    var emitted: std.ArrayList(u8) = .empty;
    defer emitted.deinit(a);
    try custom.emitSpecsUnitSharded(&emitted, a, &demo_specs, false, .by_spec, 0, 1);
    try std.testing.expect(std.mem.indexOf(u8, emitted.items, "x_shape [[buffer") == null);
    try std.testing.expect(std.mem.indexOf(u8, emitted.items, "thread_position_in_grid [[thread_position_in_grid]]") == null);
}
