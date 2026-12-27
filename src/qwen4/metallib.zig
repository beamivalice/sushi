//! Qwen4 precompiled custom kernels catalog (`sushi.metallib`).
//! Covers every Qwen4 custom kernel across `src/qwen4/*.zig`, `src/trunk.zig` (GDN steps), and `src/kernels/{gdn_pipelined,qsa_nax*}.metal`.
//! Single source of truth for `gen-metallib`, runtime `kernel.zig` resolution, and `stock.zig` completeness test.

const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");
const msl = @import("msl.zig");
const trunk = @import("../kernels/msl/trunk.zig");
const attn = @import("../kernels/msl/attn.zig");
const gdn_dec = msl.gdn_dec;
const qgdn = msl.qgdn;
const qsel = msl.qsel;
const qgat = msl.qgat;
const qhc = msl.qhc;
const qattn_k = msl.qattn_k;

const KernelSpec = custom.KernelSpec;
const ParamSpec = custom.ParamSpec;
const InputSlot = custom.InputSlot;
const OutputSlot = custom.OutputSlot;
const Dtype = custom.Dtype;

const floats = [_]Dtype{ .bfloat16, .float16, .float32 };
const f16s = [_]Dtype{ .bfloat16, .float16 };
const bf_f32 = [_]Dtype{ .bfloat16, .float32 };

fn fix(d: Dtype) custom.TypeRef {
    return .{ .fixed = d };
}
fn par(n: []const u8) custom.TypeRef {
    return .{ .param = n };
}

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

fn findDtypeTarg(targs: []const custom.RuntimeTarg, name: []const u8) ?Dtype {
    for (targs) |ta| {
        if (std.mem.eql(u8, ta.name, name)) {
            return switch (ta.value) {
                .dtype => |d| d,
                else => null,
            };
        }
    }
    return null;
}

fn gdnStepFcFilter(targs: []const custom.RuntimeTarg) bool {
    const in_t = findDtypeTarg(targs, "InT") orelse return false;
    const st_t = findDtypeTarg(targs, "StT") orelse return false;
    const out_t = findDtypeTarg(targs, "OutT") orelse return false;
    if (st_t == .float16) return false;
    if (out_t != .bfloat16 and out_t != in_t) return false;
    const dv = findIntTarg(targs, "Dv") orelse return false;
    const hk = findIntTarg(targs, "Hk") orelse return false;
    const hv = findIntTarg(targs, "Hv") orelse return false;
    return dv > 0 and hk > 0 and hv > 0 and @rem(hv, hk) == 0;
}

fn gdnStepSeqFcFilter(targs: []const custom.RuntimeTarg) bool {
    const st_t = findDtypeTarg(targs, "StT") orelse return false;
    if (st_t == .float16) return false;
    return gdnStepFcFilter(targs);
}

fn gdnDecodeRecurFilter(targs: []const custom.RuntimeTarg) bool {
    const hk = findIntTarg(targs, "HK") orelse return false;
    const hv = findIntTarg(targs, "HV") orelse return false;
    const c = findIntTarg(targs, "C") orelse return false;
    return hk > 0 and hv > 0 and @rem(hv, hk) == 0 and c > 0;
}

fn gdnDecodeSeqFilter(targs: []const custom.RuntimeTarg) bool {
    if (!gdnDecodeRecurFilter(targs)) return false;
    const tl = findIntTarg(targs, "TL") orelse return false;
    return tl >= 1;
}

fn qsaRatioFilter(targs: []const custom.RuntimeTarg) bool {
    const ratio = findIntTarg(targs, "RATIO") orelse return false;
    return ratio >= 1;
}

fn qsaTiledRatioFilter(targs: []const custom.RuntimeTarg) bool {
    const ratio = findIntTarg(targs, "RATIO") orelse return false;
    const bk = findIntTarg(targs, "BK") orelse return false;
    return ratio >= 1 and bk > 0 and @rem(bk, ratio) == 0;
}

fn qsaQsplitSlabFcFilter(targs: []const custom.RuntimeTarg) bool {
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

fn qsaSelectFcFilter(targs: []const custom.RuntimeTarg) bool {
    const tgs = findIntTarg(targs, "TGS") orelse return false;
    const k = findIntTarg(targs, "K") orelse return false;
    return tgs >= 32 and tgs <= 1024 and @rem(tgs, 32) == 0 and k >= 1;
}

/// Compile-time filter for `sushi_qsa_score`: base layout uses 4 simdgroups, h4 uses 8.
fn qsaScoreFilter(vals: []const custom.CtVal) bool {
    // vals: [NSGVAL, USEH4VAL, KDIMVAL, SLABVAL]
    const nsg = vals[0].int;
    const useh4 = vals[1].int;
    return (nsg == 4 and useh4 == 0) or (nsg == 8 and useh4 == 1);
}

fn qsaScoreSimdFcFilter(targs: []const custom.RuntimeTarg) bool {
    const arm = findIntTarg(targs, "ARM") orelse return false;
    const nh = findIntTarg(targs, "NHVAL") orelse return false;
    const kdim = findIntTarg(targs, "KDIMVAL") orelse return false;
    return (arm == 0 or arm == 1) and nh >= 1 and (kdim == 128 or kdim == 256);
}

fn idxQNormRopeFcFilter(targs: []const custom.RuntimeTarg) bool {
    const hd = findIntTarg(targs, "HD") orelse return false;
    const rd = findIntTarg(targs, "RD") orelse return false;
    return (hd == 128 or hd == 256) and rd <= hd;
}

fn hcReadNFilter(targs: []const custom.RuntimeTarg) bool {
    const h = findIntTarg(targs, "H") orelse return false;
    // Static staging `xv[16]` in `HC_FUSED_N_SOURCE` requires `PER = H / 256 <= 16`.
    return h > 0 and h <= 4096 and @rem(h, 256) == 0;
}

fn hcReadDFilter(targs: []const custom.RuntimeTarg) bool {
    const gs = findIntTarg(targs, "GS") orelse return false;
    const bits = findIntTarg(targs, "BITS") orelse return false;
    const hc = findIntTarg(targs, "HC") orelse return false;
    const h = findIntTarg(targs, "H") orelse return false;
    const r = findIntTarg(targs, "R") orelse return false;
    const rows = findIntTarg(targs, "ROWS") orelse return false;
    const nrows = findIntTarg(targs, "NROWS") orelse return false;
    if (rows < 1 or rows > 8) return false;
    if (gs <= 0 or h <= 0 or r <= 0 or nrows <= 0) return false;
    if (bits != 2 and bits != 4 and bits != 8) return false;
    const vpw: i32 = @divExact(32, bits);
    const k: i64 = @as(i64, hc) * @as(i64, h);
    const slice_den: i64 = 256 * @as(i64, vpw);
    // Static staging `pw[16]` in `HC_FUSED_D_SOURCE` requires `ITERS = K / (256 * VPW) <= 16`.
    return @rem(k, @as(i64, gs)) == 0 and @rem(k, slice_den) == 0 and @divExact(k, slice_den) <= 16;
}

fn hcReadUFilter(targs: []const custom.RuntimeTarg) bool {
    const hc = findIntTarg(targs, "HC") orelse return false;
    if (hc < 1 or hc > 8) return false;
    const gs = findIntTarg(targs, "GS") orelse return false;
    const bits = findIntTarg(targs, "BITS") orelse return false;
    const h = findIntTarg(targs, "H") orelse return false;
    const r = findIntTarg(targs, "R") orelse return false;
    const rows = findIntTarg(targs, "ROWS") orelse return false;
    const nrows = findIntTarg(targs, "NROWS") orelse return false;
    if (rows < 1 or rows > 8) return false;
    if (gs <= 0 or h <= 0 or r <= 0 or nrows <= 0) return false;
    if (bits != 2 and bits != 4 and bits != 8) return false;
    const vpw: i32 = @divExact(32, bits);
    return @rem(r, vpw) == 0 and @rem(r, gs) == 0;
}

fn hcReadN8Filter(targs: []const custom.RuntimeTarg) bool {
    const h = findIntTarg(targs, "H") orelse return false;
    return h >= 512 and h <= 4096 and @rem(h, 512) == 0;
}

fn hcReadD8Filter(targs: []const custom.RuntimeTarg) bool {
    const gs = findIntTarg(targs, "GS") orelse return false;
    const h = findIntTarg(targs, "H") orelse return false;
    const r = findIntTarg(targs, "R") orelse return false;
    const rows = findIntTarg(targs, "ROWS") orelse return false;
    const nrows = findIntTarg(targs, "NROWS") orelse return false;
    if (rows < 1 or rows > 8) return false;
    return gs >= 16 and @rem(gs, 16) == 0 and
        h >= 512 and h <= 4096 and @rem(h, 512) == 0 and
        r >= 64 and @rem(r, 64) == 0 and @as(i64, r) * 16 >= @as(i64, h) and
        nrows >= 1 and @rem(4 * h, gs) == 0;
}

fn hcReadU8Filter(targs: []const custom.RuntimeTarg) bool {
    const gs = findIntTarg(targs, "GS") orelse return false;
    const h = findIntTarg(targs, "H") orelse return false;
    const r = findIntTarg(targs, "R") orelse return false;
    const rows = findIntTarg(targs, "ROWS") orelse return false;
    const nrows = findIntTarg(targs, "NROWS") orelse return false;
    if (rows < 1 or rows > 8) return false;
    return gs >= 16 and @rem(gs, 16) == 0 and
        h >= 512 and h <= 4096 and @rem(h, 512) == 0 and
        r >= 64 and @rem(r, 64) == 0 and @rem(r, gs) == 0 and
        nrows >= 1;
}

fn hcReadU8NaxFilter(targs: []const custom.RuntimeTarg) bool {
    const h = findIntTarg(targs, "H") orelse return false;
    const r = findIntTarg(targs, "R") orelse return false;
    return h >= 512 and h <= 4096 and @rem(h, 512) == 0 and
        r >= 64 and @rem(r, 64) == 0;
}

fn int8QuantGsOk(targs: []const custom.RuntimeTarg) bool {
    const gs = findIntTarg(targs, "GS") orelse return false;
    const with_qsum = findIntTarg(targs, "WITH_QSUM") orelse return false;
    return if (with_qsum != 0) (gs == 64 or gs == 128) else (gs == 32 or gs == 128);
}

fn gdnNormGateInt8FcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!int8QuantGsOk(targs)) return false;
    const hv = findIntTarg(targs, "HV") orelse return false;
    const dv = findIntTarg(targs, "DV") orelse return false;
    const zs = findIntTarg(targs, "ZSTRIDE") orelse return false;
    const zo = findIntTarg(targs, "ZOFF") orelse return false;
    return hv > 0 and dv == 128 and zo >= 0 and zs >= zo + hv * dv;
}

fn hcMixInt8FcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!int8QuantGsOk(targs)) return false;
    const hc = findIntTarg(targs, "HC") orelse return false;
    const h = findIntTarg(targs, "H") orelse return false;
    return hc >= 1 and hc <= 8 and h >= 128 and h <= 4096 and @rem(h, 128) == 0;
}

fn attnGateInt8FcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!int8QuantGsOk(targs)) return false;
    const h = findIntTarg(targs, "H") orelse return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const gs = findIntTarg(targs, "GS") orelse return false;
    return h >= 1 and d >= 8 and @rem(d, 8) == 0 and @rem(h * d, gs) == 0;
}

const gdn_params = [_]ParamSpec{
    .{ .name = "InT", .kind = .fc_dtype, .dtypes = &floats },
    .{ .name = "StT", .kind = .fc_dtype, .dtypes = &bf_f32 },
    .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &floats },
    .{ .name = "Dk", .kind = .fc_int, .ints = &.{ 32, 64, 96, 128, 160, 192, 224, 256 } },
    .{ .name = "Dv", .kind = .fc_int },
    .{ .name = "Hk", .kind = .fc_int },
    .{ .name = "Hv", .kind = .fc_int },
    .{ .name = "GT", .kind = .fc_io_dtype, .dtypes = &floats },
    .{ .name = "BT", .kind = .fc_io_dtype, .dtypes = &floats },
};

const gdn_seq_params = [_]ParamSpec{
    .{ .name = "InT", .kind = .fc_dtype, .dtypes = &floats },
    .{ .name = "StT", .kind = .fc_dtype, .dtypes = &bf_f32 },
    .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &.{.bfloat16} },
    .{ .name = "Dk", .kind = .fc_int, .ints = &.{ 32, 64, 96, 128, 160, 192, 224, 256 } },
    .{ .name = "Dv", .kind = .fc_int },
    .{ .name = "Hk", .kind = .fc_int },
    .{ .name = "Hv", .kind = .fc_int },
    .{ .name = "GT", .kind = .fc_io_dtype, .dtypes = &floats },
    .{ .name = "BT", .kind = .fc_io_dtype, .dtypes = &floats },
};

const gdn_ins_plain = [_]InputSlot{
    .{ .name = "q", .ty = par("InT") },
    .{ .name = "k", .ty = par("InT") },
    .{ .name = "v", .ty = par("InT") },
    .{ .name = "g", .ty = par("GT") },
    .{ .name = "beta", .ty = par("BT") },
    .{ .name = "state_in", .ty = par("StT") },
    .{ .name = "T", .ty = fix(.int32), .scalar = true },
};

const gdn_ins_seq = gdn_ins_plain ++ [_]InputSlot{
    .{ .name = "seq_stride", .ty = fix(.int32), .scalar = true },
};

const gdn_outs_plain = [_]OutputSlot{
    .{ .name = "y", .ty = par("OutT") },
    .{ .name = "state_out", .ty = par("StT") },
};

const gdn_outs_seq = [_]OutputSlot{
    .{ .name = "y", .ty = par("OutT") },
    .{ .name = "state_seq", .ty = par("StT") },
    .{ .name = "state_out", .ty = par("StT") },
};

const gdn_blocked_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("InT") },
    .{ .name = "k", .ty = par("InT") },
    .{ .name = "v", .ty = par("InT") },
    .{ .name = "g", .ty = par("GT") },
    .{ .name = "beta", .ty = par("InT") },
    .{ .name = "state_in", .ty = par("StT") },
    .{ .name = "T", .ty = fix(.int32), .scalar = true },
};
const gdn_blocked_outs = [_]OutputSlot{
    .{ .name = "y", .ty = par("OutT") },
    .{ .name = "state_out", .ty = par("StT") },
};

const gdn_blocked_params_narrow = [_]ParamSpec{
    .{ .name = "InT", .kind = .ct_dtype, .dtypes = &f16s },
    .{ .name = "StT", .kind = .ct_dtype, .dtypes = &bf_f32 },
    .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
    .{ .name = "Dk", .kind = .ct_int, .ints = &.{128} },
    .{ .name = "Dv", .kind = .fc_int },
    .{ .name = "Hk", .kind = .fc_int },
    .{ .name = "Hv", .kind = .fc_int },
    .{ .name = "GT", .kind = .io_dtype, .dtypes = &bf_f32 },
};

const gdn_blocked_params_all = [_]ParamSpec{
    .{ .name = "InT", .kind = .ct_dtype, .dtypes = &floats },
    .{ .name = "StT", .kind = .ct_dtype, .dtypes = &bf_f32 },
    .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
    .{ .name = "Dk", .kind = .ct_int, .ints = &.{128} },
    .{ .name = "Dv", .kind = .fc_int },
    .{ .name = "Hk", .kind = .fc_int },
    .{ .name = "Hv", .kind = .fc_int },
    .{ .name = "GT", .kind = .io_dtype, .dtypes = &bf_f32 },
};

const gdn_dec_ins = [_]InputSlot{
    .{ .name = "qkv", .ty = par("T") },
    .{ .name = "a_in", .ty = par("T") },
    .{ .name = "b_in", .ty = par("T") },
    .{ .name = "conv_state", .ty = par("T") },
    .{ .name = "state_in", .ty = par("StT") },
    .{ .name = "conv_w", .ty = par("T") },
    .{ .name = "A_log", .ty = par("AL") },
    .{ .name = "dt_bias", .ty = par("T") },
    .{ .name = "q_scale", .ty = par("T"), .scalar = true },
    .{ .name = "k_scale", .ty = par("T"), .scalar = true },
};

const qsa_select_params = [_]ParamSpec{
    .{ .name = "TGS", .kind = .fc_int },
    .{ .name = "K", .kind = .fc_int },
    .{ .name = "DIGITS", .kind = .fc_int, .ints = &.{ 8, 11 } },
};

const hc_du_params = [_]ParamSpec{
    .{ .name = "T", .kind = .fc_dtype, .dtypes = &f16s },
    .{ .name = "GS", .kind = .fc_int },
    .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 4, 8 } },
    .{ .name = "HC", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
    .{ .name = "H", .kind = .fc_int },
    .{ .name = "R", .kind = .fc_int },
    .{ .name = "ROWS", .kind = .fc_int },
    .{ .name = "NROWS", .kind = .fc_int },
};

pub const specs: []const KernelSpec = &.{
    msl.qstate.scatter_kernel,
    // ── trunk.zig GDN step kernels (4 SIMD kernels; Qwen4 is the only Cooler GDN caller) ──
    .{
        .name = "gated_delta_step",
        .source = if (custom.is_codegen) trunk.gdnKernelSource(false, false) else "",
        .inputs = &gdn_ins_plain,
        .outputs = &gdn_outs_plain,
        .params = &gdn_params,
        .fc_filter = gdnStepFcFilter,
    },
    .{
        .name = "gated_delta_step_vec",
        .source = if (custom.is_codegen) trunk.gdnKernelSource(true, false) else "",
        .inputs = &gdn_ins_plain,
        .outputs = &gdn_outs_plain,
        .params = &gdn_params,
        .fc_filter = gdnStepFcFilter,
    },
    .{
        .name = "gated_delta_step_seq",
        .source = if (custom.is_codegen) trunk.gdnKernelSource(false, true) else "",
        .inputs = &gdn_ins_seq,
        .outputs = &gdn_outs_seq,
        .params = &gdn_seq_params,
        .fc_filter = gdnStepSeqFcFilter,
    },
    .{
        .name = "gated_delta_step_seq_vec",
        .source = if (custom.is_codegen) trunk.gdnKernelSource(true, true) else "",
        .inputs = &gdn_ins_seq,
        .outputs = &gdn_outs_seq,
        .params = &gdn_seq_params,
        .fc_filter = gdnStepSeqFcFilter,
    },

    // ── gdn_decode.zig (6 SIMD kernels) ──
    .{
        .name = "sushi_gdn_decode_recur",
        .header = trunk.GDN_KERNEL_HEADER,
        .source = gdn_dec.K1_SOURCE,
        .inputs = &gdn_dec_ins,
        .outputs = &.{
            .{ .name = "y", .ty = par("T") },
            .{ .name = "conv_out", .ty = par("T") },
            .{ .name = "state_out", .ty = par("StT") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "StT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "GATE_F32", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "HK", .kind = .fc_int },
            .{ .name = "HV", .kind = .fc_int },
            .{ .name = "DK", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "DV", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "C", .kind = .fc_int },
            .{ .name = "NT", .kind = .ct_int, .ints = &.{256} },
            .{ .name = "SPLIT", .kind = .ct_int, .ints = &.{4} },
            .{ .name = "AL", .kind = .io_dtype, .dtypes = &bf_f32 },
        },
        .fc_filter = gdnDecodeRecurFilter,
    },
    .{
        .name = "sushi_gdn_decode_recur_seq",
        .header = trunk.GDN_KERNEL_HEADER,
        .source = gdn_dec.K1S_SOURCE,
        .inputs = &gdn_dec_ins,
        .outputs = &.{
            .{ .name = "y", .ty = par("T") },
            .{ .name = "conv_out", .ty = par("T") },
            .{ .name = "state_out", .ty = par("StT") },
            .{ .name = "state_seq", .ty = par("StT") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "StT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "GATE_F32", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "HK", .kind = .fc_int },
            .{ .name = "HV", .kind = .fc_int },
            .{ .name = "DK", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "DV", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "C", .kind = .fc_int },
            .{ .name = "NT", .kind = .ct_int, .ints = &.{256} },
            .{ .name = "SPLIT", .kind = .ct_int, .ints = &.{4} },
            .{ .name = "TL", .kind = .fc_int },
            .{ .name = "AL", .kind = .io_dtype, .dtypes = &bf_f32 },
        },
        .fc_filter = gdnDecodeSeqFilter,
    },
    .{
        .name = "sushi_gdn_decode_recur_seq_nocap",
        .header = trunk.GDN_KERNEL_HEADER,
        .source = gdn_dec.K1S_NOCAP_SOURCE,
        .inputs = &gdn_dec_ins,
        .outputs = &.{
            .{ .name = "y", .ty = par("T") },
            .{ .name = "conv_out", .ty = par("T") },
            .{ .name = "state_out", .ty = par("StT") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "StT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "GATE_F32", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "HK", .kind = .fc_int },
            .{ .name = "HV", .kind = .fc_int },
            .{ .name = "DK", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "DV", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "C", .kind = .fc_int },
            .{ .name = "NT", .kind = .ct_int, .ints = &.{256} },
            .{ .name = "SPLIT", .kind = .ct_int, .ints = &.{4} },
            .{ .name = "TL", .kind = .fc_int },
            .{ .name = "AL", .kind = .io_dtype, .dtypes = &bf_f32 },
        },
        .fc_filter = gdnDecodeSeqFilter,
    },
    .{
        .name = "sushi_gdn_verify_fold",
        .header = trunk.GDN_KERNEL_HEADER,
        .source = gdn_dec.K1S_FOLD_SOURCE,
        .inputs = &(gdn_dec_ins ++ [_]InputSlot{
            .{ .name = "z", .ty = par("T") },
            .{ .name = "norm_w", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        }),
        .outputs = &.{
            .{ .name = "gated", .ty = par("T") },
            .{ .name = "conv_out", .ty = par("T") },
            .{ .name = "state_out", .ty = par("StT") },
            .{ .name = "state_seq", .ty = par("StT") },
            .{ .name = "conv_in", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "StT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "GATE_F32", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "HK", .kind = .fc_int },
            .{ .name = "HV", .kind = .fc_int },
            .{ .name = "DK", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "DV", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "C", .kind = .fc_int },
            .{ .name = "NT", .kind = .fc_int, .ints = &.{ 1024, 2048 } },
            .{ .name = "SPLIT", .kind = .ct_int, .ints = &.{1} },
            .{ .name = "CAP", .kind = .fc_int, .ints = &.{ 2, 4, 9 } },
            .{ .name = "TL", .kind = .fc_int },
            .{ .name = "SWISH", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "AL", .kind = .io_dtype, .dtypes = &bf_f32 },
        },
        .fc_filter = gdnDecodeSeqFilter,
    },
    .{
        .name = "sushi_gdn_decode_fold",
        .header = trunk.GDN_KERNEL_HEADER,
        .source = gdn_dec.K1_FOLD_SOURCE,
        .inputs = &(gdn_dec_ins ++ [_]InputSlot{
            .{ .name = "z", .ty = par("T") },
            .{ .name = "norm_w", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        }),
        .outputs = &.{
            .{ .name = "gated", .ty = par("T") },
            .{ .name = "conv_out", .ty = par("T") },
            .{ .name = "state_out", .ty = par("StT") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "StT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "GATE_F32", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "HK", .kind = .fc_int },
            .{ .name = "HV", .kind = .fc_int },
            .{ .name = "DK", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "DV", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "C", .kind = .fc_int },
            .{ .name = "NT", .kind = .ct_int, .ints = &.{ 256, 512 } },
            .{ .name = "SWISH", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "AL", .kind = .io_dtype, .dtypes = &bf_f32 },
        },
        .fc_filter = gdnDecodeRecurFilter,
    },
    .{
        .name = "sushi_gdn_decode_fold_slots",
        .header = trunk.GDN_KERNEL_HEADER,
        .source = gdn_dec.K1_FOLD_SLOTS_SOURCE,
        .inputs = &.{
            .{ .name = "qkv", .ty = par("T") },
            .{ .name = "a_in", .ty = par("T") },
            .{ .name = "b_in", .ty = par("T") },
            .{ .name = "conv_w", .ty = par("T") },
            .{ .name = "A_log", .ty = par("AL") },
            .{ .name = "dt_bias", .ty = par("T") },
            .{ .name = "q_scale", .ty = par("T"), .scalar = true },
            .{ .name = "k_scale", .ty = par("T"), .scalar = true },
            .{ .name = "z", .ty = par("T") },
            .{ .name = "norm_w", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
            .{ .name = "cs0", .ty = par("T") },
            .{ .name = "si0", .ty = par("StT") },
            .{ .name = "cs1", .ty = par("T") },
            .{ .name = "si1", .ty = par("StT") },
            .{ .name = "cs2", .ty = par("T") },
            .{ .name = "si2", .ty = par("StT") },
            .{ .name = "cs3", .ty = par("T") },
            .{ .name = "si3", .ty = par("StT") },
        },
        .outputs = &.{
            .{ .name = "gated", .ty = par("T") },
            .{ .name = "co0", .ty = par("T") },
            .{ .name = "so0", .ty = par("StT") },
            .{ .name = "co1", .ty = par("T") },
            .{ .name = "so1", .ty = par("StT") },
            .{ .name = "co2", .ty = par("T") },
            .{ .name = "so2", .ty = par("StT") },
            .{ .name = "co3", .ty = par("T") },
            .{ .name = "so3", .ty = par("StT") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "StT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "GATE_F32", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "HK", .kind = .fc_int },
            .{ .name = "HV", .kind = .fc_int },
            .{ .name = "DK", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "DV", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "C", .kind = .fc_int },
            .{ .name = "NT", .kind = .ct_int, .ints = &.{ 256, 512 } },
            .{ .name = "SWISH", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "AL", .kind = .io_dtype, .dtypes = &bf_f32 },
        },
        .fc_filter = gdnDecodeRecurFilter,
    },
    .{
        .name = "sushi_gdn_verify_fold_nocap",
        .header = trunk.GDN_KERNEL_HEADER,
        .source = gdn_dec.K1S_FOLD_NOCAP_SOURCE,
        .inputs = &(gdn_dec_ins ++ [_]InputSlot{
            .{ .name = "z", .ty = par("T") },
            .{ .name = "norm_w", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        }),
        .outputs = &.{
            .{ .name = "gated", .ty = par("T") },
            .{ .name = "conv_out", .ty = par("T") },
            .{ .name = "state_out", .ty = par("StT") },
            .{ .name = "conv_in", .ty = par("T") },
            .{ .name = "ab_out", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "StT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "GATE_F32", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "HK", .kind = .fc_int },
            .{ .name = "HV", .kind = .fc_int },
            .{ .name = "DK", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "DV", .kind = .ct_int, .ints = &.{128} },
            .{ .name = "C", .kind = .fc_int },
            .{ .name = "NT", .kind = .ct_int, .ints = &.{ 256, 512 } },
            .{ .name = "SPLIT", .kind = .ct_int, .ints = &.{1} },
            .{ .name = "CAP", .kind = .fc_int, .ints = &.{ 2, 4, 9 } },
            .{ .name = "TL", .kind = .fc_int },
            .{ .name = "SWISH", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "AL", .kind = .io_dtype, .dtypes = &bf_f32 },
        },
        .fc_filter = gdnDecodeSeqFilter,
    },

    // ── qwen4_gdn.zig (6 SIMD kernels) ──
    .{
        .name = "gated_delta_blocked_tb16",
        .source = if (custom.is_codegen) qgdn.gdnBlockedSource(16) else "",
        .inputs = &gdn_blocked_ins,
        .outputs = &gdn_blocked_outs,
        .params = &gdn_blocked_params_all,
    },
    .{
        .name = "gated_delta_blocked_tb32",
        .source = if (custom.is_codegen) qgdn.gdnBlockedSource(32) else "",
        .inputs = &gdn_blocked_ins,
        .outputs = &gdn_blocked_outs,
        .params = &gdn_blocked_params_narrow,
    },
    .{
        .name = "gated_delta_blocked_tb48",
        .source = if (custom.is_codegen) qgdn.gdnBlockedSource(48) else "",
        .inputs = &gdn_blocked_ins,
        .outputs = &gdn_blocked_outs,
        .params = &gdn_blocked_params_narrow,
    },
    .{
        .name = "gated_delta_pipelined_tb12",
        .source = if (custom.is_codegen) @embedFile("../kernels/gdn_pipelined.metal") else "",
        .inputs = &gdn_blocked_ins,
        .outputs = &gdn_blocked_outs,
        .params = &gdn_blocked_params_all,
    },
    .{
        .name = "sushi_gdn_prework2",
        .header = trunk.GDN_KERNEL_HEADER,
        .source = qgdn.GDN_PREWORK_SOURCE,
        .inputs = &.{
            .{ .name = "qkv", .ty = par("T") },
            .{ .name = "conv_state", .ty = par("T") },
            .{ .name = "conv_w", .ty = par("T") },
            .{ .name = "q_scale", .ty = par("T"), .scalar = true },
            .{ .name = "k_scale", .ty = par("T"), .scalar = true },
            .{ .name = "b_in", .ty = par("T") },
            .{ .name = "a_in", .ty = par("T") },
            .{ .name = "A_log", .ty = par("AL") },
            .{ .name = "dt_bias", .ty = par("T") },
            .{ .name = "sigtab", .ty = par("T") },
            .{ .name = "seq", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "q_out", .ty = par("T") },
            .{ .name = "k_out", .ty = par("T") },
            .{ .name = "v_out", .ty = par("T") },
            .{ .name = "conv_out", .ty = par("T") },
            .{ .name = "g_out", .ty = par("GT") },
            .{ .name = "beta_out", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "GT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "HK", .kind = .fc_int },
            .{ .name = "HV", .kind = .fc_int },
            .{ .name = "DK", .kind = .fc_int },
            .{ .name = "DV", .kind = .fc_int },
            .{ .name = "NKEEP", .kind = .fc_int },
            .{ .name = "C", .kind = .fc_int },
            .{ .name = "TAB", .kind = .fc_int },
            .{ .name = "QSTRIDE", .kind = .fc_int },
            .{ .name = "QOFF", .kind = .fc_int },
            .{ .name = "BSTRIDE", .kind = .fc_int },
            .{ .name = "BOFF", .kind = .fc_int },
            .{ .name = "ASTRIDE", .kind = .fc_int },
            .{ .name = "AOFF", .kind = .fc_int },
            .{ .name = "AL", .kind = .io_dtype, .dtypes = &bf_f32 },
        },
    },
    .{
        .name = "sushi_gdn_normgate",
        .header = if (custom.is_codegen) qgdn.GDN_NORMGATE_HEADER else "",
        .source = if (custom.is_codegen) qgdn.GDN_NORMGATE_SOURCE else "",
        .inputs = &.{
            .{ .name = "y", .ty = par("T") },
            .{ .name = "z", .ty = par("T") },
            .{ .name = "norm_w", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "HV", .kind = .fc_int },
            .{ .name = "DV", .kind = .fc_int },
            .{ .name = "ZSTRIDE", .kind = .fc_int },
            .{ .name = "ZOFF", .kind = .fc_int },
            .{ .name = "SWISH", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
    },
    .{
        .name = "sushi_gdn_normgate_int8",
        .header = if (custom.is_codegen) qgdn.GDN_NORMGATE_HEADER else "",
        .source = if (custom.is_codegen) qgdn.GDN_NORMGATE_INT8_SOURCE else "",
        .inputs = &.{
            .{ .name = "y", .ty = par("T") },
            .{ .name = "z", .ty = par("T") },
            .{ .name = "norm_w", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "HV", .kind = .fc_int },
            .{ .name = "DV", .kind = .fc_int, .ints = &.{128} },
            .{ .name = "ZSTRIDE", .kind = .fc_int },
            .{ .name = "ZOFF", .kind = .fc_int },
            .{ .name = "SWISH", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
            .{ .name = "WITH_QSUM", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
        .fc_filter = gdnNormGateInt8FcFilter,
    },
    .{
        .name = "sushi_qwen4_ple_conv",
        .header = if (custom.is_codegen) qhc.PLE_CONV_HEADER else "",
        .source = if (custom.is_codegen) qhc.PLE_CONV_SOURCE else "",
        .inputs = &.{
            .{ .name = "cat", .ty = fix(.bfloat16) },
            .{ .name = "conv_w", .ty = fix(.bfloat16) },
            .{ .name = "gv", .ty = fix(.bfloat16) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.bfloat16) }},
        .params = &.{
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "DILATION", .kind = .fc_int },
            .{ .name = "FUSE_ACT_ADD", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "VEC4", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
    },

    // ── qwen4_qsa_select.zig (1 NAX + 2 SIMD) ──
    .{
        .name = "sushi_qsa_score",
        .nax = true,
        .header = attn.QSA_SCORE_KERNEL_HEADER,
        .source = qsel.QSA_SCORE_KERNEL_SOURCE,
        .inputs = &.{
            .{ .name = "Q", .ty = fix(.bfloat16) },
            .{ .name = "POOL", .ty = fix(.bfloat16) },
        },
        .outputs = &.{.{ .name = "OUT", .ty = fix(.float32) }},
        .params = &.{
            // Compile-time: NSG sizes the cooperative matmul2d's simdgroup count and USEH4 its
            // row tile, both of which are constexpr in the kernel.
            .{ .name = "NSGVAL", .kind = .ct_int, .ints = &.{ 4, 8 } },
            .{ .name = "USEH4VAL", .kind = .ct_int, .ints = &.{ 0, 1 } },
            .{ .name = "KDIMVAL", .kind = .ct_int, .ints = &.{ 128, 256 } },
            .{ .name = "SLABVAL", .kind = .ct_int, .ints = &.{qsel.QSA_SCORE_SLAB_BLOCKS} },
        },
        .filter = qsaScoreFilter,
    },
    .{
        .name = "sushi_qsa_score_simd",
        .header = qsel.QSA_SCORE_SIMD_KERNEL_HEADER,
        .source = qsel.QSA_SCORE_SIMD_KERNEL_SOURCE,
        .inputs = &.{
            .{ .name = "Q", .ty = fix(.bfloat16) },
            .{ .name = "POOL", .ty = fix(.bfloat16) },
        },
        .outputs = &.{.{ .name = "OUT", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "ARM", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "NHVAL", .kind = .fc_int },
            .{ .name = "KDIMVAL", .kind = .fc_int, .ints = &.{ 128, 256 } },
        },
        .fc_filter = qsaScoreSimdFcFilter,
    },
    .{
        .name = "sushi_qsa_pool_rope",
        .source = qsel.QSA_POOL_ROPE_SOURCE,
        .inputs = &.{
            .{ .name = "kb", .ty = par("T") },
            .{ .name = "norm_w", .ty = par("T") },
            .{ .name = "cosv", .ty = par("T") },
            .{ .name = "sinv", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
            .{ .name = "inv_r", .ty = fix(.float32), .scalar = true },
            .{ .name = "nblk", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "D", .kind = .ct_int, .ints = &.{ 128, 256 } },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "HALF", .kind = .fc_int },
        },
    },

    // ── qwen4_qsa_gather.zig (5 SIMD + 2 NAX) ──
    .{
        .name = "sushi_qsa_tile_union",
        .header = qgat.QSA_TILE_UNION_KERNEL_HEADER,
        .source = qgat.QSA_TILE_UNION_KERNEL_SOURCE,
        .inputs = &.{
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "kl_in", .ty = fix(.int32), .scalar = true },
            .{ .name = "umax_in", .ty = fix(.int32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "unique_blocks", .ty = fix(.int32) },
            .{ .name = "row_mask", .ty = fix(.uint8) },
            .{ .name = "tile_counts", .ty = fix(.int32) },
        },
        .params = &.{
            .{ .name = "RATIO", .kind = .fc_int },
        },
        .fc_filter = qsaRatioFilter,
    },
    .{
        .name = "sushi_attn_qsa256_tiled",
        .header = attn.ATTN_QSA256_KERNEL_HEADER,
        .source = qgat.ATTN_QSA256_TILED_KERNEL_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "k", .ty = par("T") },
            .{ .name = "v", .ty = par("T") },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "unique_blocks", .ty = fix(.int32) },
            .{ .name = "row_mask", .ty = fix(.uint8) },
            .{ .name = "tile_counts", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "RATIO", .kind = .fc_int },
        },
        .fc_filter = qsaTiledRatioFilter,
    },
    .{
        .name = "sushi_attn_qsa256_tiled_packed",
        .header = qgat.QSA_PACKED_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER,
        .source = qgat.ATTN_QSA256_TILED_KERNEL_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "k", .ty = fix(.uint32) },
            .{ .name = "v", .ty = fix(.uint32) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "unique_blocks", .ty = fix(.int32) },
            .{ .name = "row_mask", .ty = fix(.uint8) },
            .{ .name = "tile_counts", .ty = fix(.int32) },
            .{ .name = "ksc", .ty = par("T") },
            .{ .name = "kbi", .ty = par("T") },
            .{ .name = "vsc", .ty = par("T") },
            .{ .name = "vbi", .ty = par("T") },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
        },
        .fc_filter = qsaTiledRatioFilter,
    },
    .{
        .name = "sushi_attn_qsa256",
        .header = attn.ATTN_QSA256_KERNEL_HEADER,
        .source = qgat.ATTN_QSA256_KERNEL_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "k", .ty = par("T") },
            .{ .name = "v", .ty = par("T") },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "RATIO", .kind = .fc_int },
        },
        .fc_filter = qsaRatioFilter,
    },
    .{
        .name = "sushi_attn_qsa256_packed",
        .header = qgat.QSA_PACKED_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER,
        .source = qgat.ATTN_QSA256_KERNEL_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "k", .ty = fix(.uint32) },
            .{ .name = "v", .ty = fix(.uint32) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "ksc", .ty = par("T") },
            .{ .name = "kbi", .ty = par("T") },
            .{ .name = "vsc", .ty = par("T") },
            .{ .name = "vbi", .ty = par("T") },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
        },
        .fc_filter = qsaRatioFilter,
    },
    .{
        .name = "sushi_qsa_nax_precise",
        .nax = true,
        .header = if (custom.is_codegen) @embedFile("../kernels/qsa_nax_header.metal") else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/qsa_nax.metal") else "",
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "k", .ty = par("T") },
            .{ .name = "v", .ty = par("T") },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .ignored },
            .{ .name = "BK", .kind = .ignored },
            .{ .name = "RATIO", .kind = .ignored },
            // The 16-row tile holds two queries of 8 heads (GQA 8) instead of leaving rows 8..15 idle.
            .{ .name = "PAIR", .kind = .ct_bool, .bools = &.{ false, true } },
        },
    },
    .{
        .name = "sushi_qsa_nax_packed",
        .nax = true,
        .header = if (custom.is_codegen) qgat.QSA_PACKED_HEADER ++ @embedFile("../kernels/qsa_nax_header.metal") else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/qsa_nax.metal") else "",
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "k", .ty = fix(.uint32) },
            .{ .name = "v", .ty = fix(.uint32) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "ksc", .ty = par("T") },
            .{ .name = "kbi", .ty = par("T") },
            .{ .name = "vsc", .ty = par("T") },
            .{ .name = "vbi", .ty = par("T") },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{2} },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
        },
        .fc_filter = qsaRatioFilter,
    },

    // ── Qwen4 SSD KV-offload 16 KiB slab kernels (7 SIMD + 2 NAX) ──
    .{
        .name = "sushi_qwen4_slab_append_bf16",
        .source = qgat.SLAB_APPEND_BF16_SOURCE,
        .inputs = &.{
            .{ .name = "k", .ty = fix(.bfloat16) },
            .{ .name = "v", .ty = fix(.bfloat16) },
            .{ .name = "tail_phys", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "slab", .ty = fix(.uint8) }},
        .params = &.{},
    },
    .{
        .name = "sushi_qwen4_slab_append_qfused",
        .source = qgat.SLAB_APPEND_QFUSED_SOURCE,
        .inputs = &.{
            .{ .name = "k", .ty = fix(.bfloat16) },
            .{ .name = "v", .ty = fix(.bfloat16) },
            .{ .name = "tail_phys", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "slab", .ty = fix(.uint8) }},
        .params = &.{},
    },
    .{
        .name = "sushi_qwen4_slab_lut_remap",
        .source = qgat.SLAB_LUT_REMAP_SOURCE,
        .inputs = &.{
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "page_lut", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "phys_out", .ty = fix(.int32) },
            .{ .name = "tail_out", .ty = fix(.int32) },
        },
        .params = &.{},
    },
    .{
        .name = "sushi_qwen4_slab_append_q",
        .source = qgat.SLAB_APPEND_Q_SOURCE,
        .inputs = &.{
            .{ .name = "kq", .ty = fix(.uint32) },
            .{ .name = "ks", .ty = fix(.bfloat16) },
            .{ .name = "kb", .ty = fix(.bfloat16) },
            .{ .name = "vq", .ty = fix(.uint32) },
            .{ .name = "vs", .ty = fix(.bfloat16) },
            .{ .name = "vb", .ty = fix(.bfloat16) },
            .{ .name = "tail_phys", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "slab", .ty = fix(.uint8) }},
        .params = &.{},
    },
    .{
        .name = "sushi_attn_qsa256_qsplit_slab",
        .header = attn.KV_UNPACK_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER,
        .source = attn.QSA_ATTN_Q_SLAB_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "slab", .ty = fix(.uint8) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "tail_phys", .ty = fix(.int32) },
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
            .{ .name = "QUANT", .kind = .fc_int, .ints = &.{ 0, 1, 2 } },
            .{ .name = "DK", .kind = .fc_int },
            .{ .name = "DV", .kind = .fc_int },
        },
        .fc_filter = qsaQsplitSlabFcFilter,
    },
    .{
        .name = "sushi_attn_qsa256_slab",
        .header = qgat.QSA_SLAB_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER,
        .source = qgat.ATTN_QSA256_KERNEL_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "slab", .ty = fix(.uint8) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "tail_phys", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "RATIO", .kind = .fc_int },
        },
        .fc_filter = qsaRatioFilter,
    },
    .{
        .name = "sushi_attn_qsa256_packed_slab",
        .header = qgat.QSA_SLAB_HEADER ++ qgat.QSA_PACKED_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER,
        .source = qgat.ATTN_QSA256_KERNEL_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "slab", .ty = fix(.uint8) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "tail_phys", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
        },
        .fc_filter = qsaRatioFilter,
    },
    .{
        .name = "sushi_attn_qsa256_tiled_slab",
        .header = qgat.QSA_SLAB_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER,
        .source = qgat.ATTN_QSA256_TILED_KERNEL_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "slab", .ty = fix(.uint8) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "unique_blocks", .ty = fix(.int32) },
            .{ .name = "phys_blocks", .ty = fix(.int32) },
            .{ .name = "row_mask", .ty = fix(.uint8) },
            .{ .name = "tile_counts", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "RATIO", .kind = .fc_int },
        },
        .fc_filter = qsaTiledRatioFilter,
    },
    .{
        .name = "sushi_attn_qsa256_tiled_packed_slab",
        .header = qgat.QSA_SLAB_HEADER ++ qgat.QSA_PACKED_HEADER ++ attn.ATTN_QSA256_KERNEL_HEADER,
        .source = qgat.ATTN_QSA256_TILED_KERNEL_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "slab", .ty = fix(.uint8) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "unique_blocks", .ty = fix(.int32) },
            .{ .name = "phys_blocks", .ty = fix(.int32) },
            .{ .name = "row_mask", .ty = fix(.uint8) },
            .{ .name = "tile_counts", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
        },
        .fc_filter = qsaTiledRatioFilter,
    },
    .{
        .name = "sushi_qsa_nax_slab",
        .nax = true,
        .header = if (custom.is_codegen) qgat.QSA_SLAB_HEADER ++ @embedFile("../kernels/qsa_nax_header.metal") else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/qsa_nax.metal") else "",
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "slab", .ty = fix(.uint8) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "tail_phys", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .ignored },
            .{ .name = "BK", .kind = .ignored },
            .{ .name = "RATIO", .kind = .ignored },
        },
    },
    .{
        .name = "sushi_qsa_nax_packed_slab",
        .nax = true,
        .header = if (custom.is_codegen) qgat.QSA_SLAB_HEADER ++ qgat.QSA_PACKED_HEADER ++ @embedFile("../kernels/qsa_nax_header.metal") else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/qsa_nax.metal") else "",
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "slab", .ty = fix(.uint8) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "tail_phys", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{2} },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "BITS", .kind = .fc_int, .ints = &.{ 2, 3, 4, 6, 8 } },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
        },
        .fc_filter = qsaRatioFilter,
    },
    .{
        .name = "sushi_qsa_sym_i8_nax",
        .nax = true,
        .header = if (custom.is_codegen) @embedFile("../kernels/qsa_sym_i8_nax_header.metal") else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/qsa_sym_i8_nax.metal") else "",
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "k", .ty = fix(.uint32) },
            .{ .name = "v", .ty = fix(.uint32) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "ksc", .ty = fix(.float16) },
            .{ .name = "vsc", .ty = fix(.float16) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "GS", .kind = .ct_int, .ints = &.{16} },
        },
        .fc_filter = qsaRatioFilter,
    },
    .{
        .name = "sushi_qsa_sym_i8_nax_slab",
        .nax = true,
        .header = if (custom.is_codegen) qgat.QSA_SLAB_HEADER ++ @embedFile("../kernels/qsa_sym_i8_nax_header.metal") else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/qsa_sym_i8_nax.metal") else "",
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "slab", .ty = fix(.uint8) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "tail_phys", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "GS", .kind = .ct_int, .ints = &.{16} },
        },
        .fc_filter = qsaRatioFilter,
    },
    .{
        .name = "sushi_attn_qsa256_sym_i8",
        .header = if (custom.is_codegen) @embedFile("../kernels/qsa_sym_i8_header.metal") ++ attn.ATTN_QSA256_KERNEL_HEADER else "",
        .source = if (custom.is_codegen) qgat.ATTN_QSA256_KERNEL_SOURCE else "",
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "k", .ty = fix(.uint32) },
            .{ .name = "v", .ty = fix(.uint32) },
            .{ .name = "scl", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
            .{ .name = "ksc", .ty = fix(.float16) },
            .{ .name = "vsc", .ty = fix(.float16) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{ 1, 2, 4, 8 } },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "RATIO", .kind = .fc_int },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{16} },
        },
        .fc_filter = qsaRatioFilter,
    },

    // ── qwen4_qsa_select.zig (4 SIMD select / indexer kernels) ──
    .{
        .name = "sushi_qsa_select",
        .header = qsel.QSA_SELECT_KERNEL_HEADER,
        .source = qsel.QSA_SELECT_KERNEL_SOURCE,
        .inputs = &.{
            .{ .name = "scores", .ty = fix(.float32) },
            .{ .name = "bounds", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "ids", .ty = fix(.int32) }},
        .params = &qsa_select_params,
        .fc_filter = qsaSelectFcFilter,
    },
    .{
        .name = "sushi_qsa_select_split_local",
        .header = qsel.QSA_SELECT_KERNEL_HEADER,
        .source = qsel.QSA_SELECT_SPLIT_LOCAL_SOURCE,
        .inputs = &.{
            .{ .name = "scores", .ty = fix(.float32) },
            .{ .name = "bounds", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "ids", .ty = fix(.int32) }},
        .params = &qsa_select_params,
        .fc_filter = qsaSelectFcFilter,
    },
    .{
        .name = "sushi_qsa_select_split_merge",
        .header = qsel.QSA_SELECT_KERNEL_HEADER,
        .source = qsel.QSA_SELECT_SPLIT_MERGE_SOURCE,
        .inputs = &.{
            .{ .name = "scores", .ty = fix(.float32) },
            .{ .name = "local_ids", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "ids", .ty = fix(.int32) }},
        .params = &qsa_select_params,
        .fc_filter = qsaSelectFcFilter,
    },
    .{
        .name = "sushi_qsa_idx_q_norm_rope",
        .source = qsel.IDX_Q_NORM_ROPE_SOURCE,
        .inputs = &.{
            .{ .name = "qk", .ty = par("T") },
            .{ .name = "qw", .ty = par("T") },
            .{ .name = "angles", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{.{ .name = "oq", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "HD", .kind = .ct_int, .ints = &.{ 128, 256 } },
            .{ .name = "RD", .kind = .fc_int, .ints = &.{ 32, 64, 128, 256 } },
        },
        .fc_filter = idxQNormRopeFcFilter,
    },

    // ── qwen4_hc.zig (SIMD + NAX kernels) ──
    .{
        .name = "sushi_hc_read_n",
        .source = qhc.HC_FUSED_N_SOURCE,
        .inputs = &.{
            .{ .name = "x_in", .ty = par("T") },
            .{ .name = "nw", .ty = par("T") },
            .{ .name = "iw", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "wo_in", .ty = par("T") },
            .{ .name = "wi_in", .ty = par("T") },
        },
        .outputs = &.{
            .{ .name = "xn_out", .ty = par("T") },
            .{ .name = "ipart_out", .ty = fix(.float32) },
            .{ .name = "xs_out", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "HC", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "INJ", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "WR", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
        .fc_filter = hcReadNFilter,
    },
    .{
        .name = "sushi_hc_read_d",
        .source = qhc.HC_FUSED_D_SOURCE,
        .inputs = &.{
            .{ .name = "xn_in", .ty = par("T") },
            .{ .name = "dw_q", .ty = fix(.uint32) },
            .{ .name = "dw_s", .ty = par("T") },
            .{ .name = "dw_b", .ty = par("T") },
            .{ .name = "ipart_in", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "act_out", .ty = par("T") },
            .{ .name = "inj_out", .ty = par("T") },
        },
        .params = &hc_du_params,
        .fc_filter = hcReadDFilter,
    },
    .{
        .name = "sushi_hc_read_u",
        .source = qhc.HC_FUSED_U_SOURCE,
        .inputs = &.{
            .{ .name = "xn_in", .ty = par("T") },
            .{ .name = "act_in", .ty = par("T") },
            .{ .name = "uw_q", .ty = fix(.uint32) },
            .{ .name = "uw_s", .ty = par("T") },
            .{ .name = "uw_b", .ty = par("T") },
        },
        .outputs = &.{.{ .name = "mixed_out", .ty = par("T") }},
        .params = &hc_du_params,
        .fc_filter = hcReadUFilter,
    },
    .{
        .name = "sushi_hc_read_n8",
        .header = qhc.HC_FUSED8_HEADER,
        .source = qhc.HC_FUSED8_N_SOURCE,
        .inputs = &.{
            .{ .name = "x_in", .ty = par("T") },
            .{ .name = "nw", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "wo_in", .ty = par("T") },
            .{ .name = "wi_in", .ty = par("T") },
        },
        .outputs = &.{
            .{ .name = "xn_out", .ty = par("T") },
            .{ .name = "xs_out", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &f16s },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "WR", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
        .fc_filter = hcReadN8Filter,
    },
    .{
        .name = "sushi_hc_read_d8",
        .header = qhc.HC_FUSED8_HEADER,
        .source = qhc.HC_FUSED8_D_SOURCE,
        .inputs = &.{
            .{ .name = "xn_in", .ty = par("T") },
            .{ .name = "dw_q", .ty = fix(.uint32) },
            .{ .name = "dw_s", .ty = par("T") },
            .{ .name = "dw_b", .ty = par("T") },
            .{ .name = "iw", .ty = par("T") },
        },
        .outputs = &.{
            .{ .name = "act_out", .ty = par("T") },
            .{ .name = "ipart_out", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "INJ", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "ROWS", .kind = .fc_int },
            .{ .name = "NROWS", .kind = .fc_int },
        },
        .fc_filter = hcReadD8Filter,
    },
    .{
        .name = "sushi_hc_read_d8_nu",
        .header = qhc.HC_FUSED8_HEADER,
        .source = qhc.HC_FUSED8_D_NOUNROLL_SOURCE,
        .inputs = &.{
            .{ .name = "xn_in", .ty = par("T") },
            .{ .name = "dw_q", .ty = fix(.uint32) },
            .{ .name = "dw_s", .ty = par("T") },
            .{ .name = "dw_b", .ty = par("T") },
            .{ .name = "iw", .ty = par("T") },
        },
        .outputs = &.{
            .{ .name = "act_out", .ty = par("T") },
            .{ .name = "ipart_out", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "INJ", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "ROWS", .kind = .fc_int },
            .{ .name = "NROWS", .kind = .fc_int },
        },
        .fc_filter = hcReadD8Filter,
    },
    .{
        .name = "sushi_hc_read_u8",
        .header = qhc.HC_FUSED8_HEADER,
        .source = qhc.HC_FUSED8_U_SOURCE,
        .inputs = &.{
            .{ .name = "xn_in", .ty = par("T") },
            .{ .name = "act_in", .ty = par("T") },
            .{ .name = "uw_q", .ty = fix(.uint32) },
            .{ .name = "uw_s", .ty = par("T") },
            .{ .name = "uw_b", .ty = par("T") },
            .{ .name = "ipart_in", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "mixed_out", .ty = par("T") },
            .{ .name = "inj_out", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &f16s },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "INJ", .kind = .fc_int, .ints = &.{ 0, 1 } },
            .{ .name = "ROWS", .kind = .fc_int },
            .{ .name = "NROWS", .kind = .fc_int },
        },
        .fc_filter = hcReadU8Filter,
    },
    .{
        .name = "sushi_hc_read_u8_nax",
        .nax = true,
        .header = if (custom.is_codegen) @embedFile("../kernels/hc_prefill_nax_header.metal") else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/hc_read_u8_nax.metal") else "",
        .inputs = &.{
            .{ .name = "xn_in", .ty = par("T") },
            .{ .name = "act_in", .ty = par("T") },
            .{ .name = "uw_q", .ty = fix(.uint32) },
            .{ .name = "uw_s", .ty = par("T") },
            .{ .name = "uw_b", .ty = par("T") },
            .{ .name = "ipart_in", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "mixed_out", .ty = par("T") },
            .{ .name = "inj_out", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "INJ", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
        .fc_filter = hcReadU8NaxFilter,
    },
    .{
        .name = "sushi_hc_read_d8_nax",
        .nax = true,
        .header = if (custom.is_codegen) @embedFile("../kernels/hc_prefill_nax_header.metal") else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/hc_read_d8_nax.metal") else "",
        .inputs = &.{
            .{ .name = "xn_in", .ty = par("T") },
            .{ .name = "dw_q", .ty = fix(.uint32) },
            .{ .name = "dw_s", .ty = par("T") },
            .{ .name = "dw_b", .ty = par("T") },
            .{ .name = "iw", .ty = par("T") },
        },
        .outputs = &.{
            .{ .name = "act_out", .ty = par("T") },
            .{ .name = "ipart_out", .ty = fix(.float32) },
            .{ .name = "dpart_out", .ty = fix(.float32) },
            .{ .name = "cnt", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "INJ", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
        .fc_filter = hcReadU8NaxFilter,
    },
    .{
        .name = "sushi_qwen4_hc_mix_int8",
        .header = if (custom.is_codegen) qhc.HC_MIX_INT8_HEADER else "",
        .source = if (custom.is_codegen) qhc.HC_MIX_INT8_SOURCE else "",
        .inputs = &.{
            .{ .name = "up", .ty = par("T") },
            .{ .name = "normed", .ty = par("T") },
            .{ .name = "sigtab", .ty = par("T") },
        },
        .outputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "HC", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
            .{ .name = "WITH_QSUM", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
        .fc_filter = hcMixInt8FcFilter,
    },

    // ── qwen4_attn_kernels.zig (3 SIMD kernels) ──
    .{
        .name = "sushi_qk_norm_rope",
        .source = qattn_k.QK_NORM_ROPE_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "k", .ty = par("T") },
            .{ .name = "qw", .ty = par("T") },
            .{ .name = "kw", .ty = par("T") },
            .{ .name = "angles", .ty = fix(.float32) },
            .{ .name = "ms", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "oq", .ty = par("T") },
            .{ .name = "ok", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "HQ", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "SCALED", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_qk_norm_rope_256",
        .source = qattn_k.QK_NORM_ROPE_256_SOURCE,
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "k", .ty = par("T") },
            .{ .name = "qw", .ty = par("T") },
            .{ .name = "kw", .ty = par("T") },
            .{ .name = "angles", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32), .scalar = true },
        },
        .outputs = &.{
            .{ .name = "oq", .ty = par("T") },
            .{ .name = "ok", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "HQ", .kind = .fc_int },
            .{ .name = "HK", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_qwen4_attn_gate_int8",
        .header = if (custom.is_codegen) qattn_k.ATTN_GATE_INT8_HEADER else "",
        .source = if (custom.is_codegen) qattn_k.ATTN_GATE_INT8_SOURCE else "",
        .inputs = &.{
            .{ .name = "attn", .ty = par("T") },
            .{ .name = "gate_in", .ty = par("T") },
            .{ .name = "sigtab", .ty = par("T") },
        },
        .outputs = &.{
            .{ .name = "xq", .ty = fix(.int8) },
            .{ .name = "xs", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "GATED", .kind = .fc_int, .ints = &.{ 0, 1, 2 } },
            .{ .name = "GS", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
            .{ .name = "WITH_QSUM", .kind = .fc_int, .ints = &.{ 0, 1 } },
        },
        .fc_filter = attnGateInt8FcFilter,
    },
};

/// Test-only Qwen4 kernels (excluded from shipping `sushi.metallib`; compiled into `test_kernels`).
pub const test_specs: []const KernelSpec = &.{
    .{
        .name = "sushi_qwen4_sigmoid_bf16_oracle",
        .header = if (custom.is_codegen) qgdn.SIGMOID_BF16_HEADER else "",
        .source = if (custom.is_codegen) qgdn.SIGMOID_BF16_ORACLE_SOURCE else "",
        .inputs = &.{.{ .name = "in", .ty = fix(.bfloat16) }},
        .outputs = &.{.{ .name = "out", .ty = fix(.bfloat16) }},
        .params = &.{},
    },
};
