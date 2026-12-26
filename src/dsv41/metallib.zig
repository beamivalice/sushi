//! DSv41 precompiled custom kernels catalog (`sushi.metallib`).
//! Covers every DSv41 custom kernel across `src/dsv41/{dsv41_qat,dsv41_kernels,ubench}.zig` plus DSv41-only HC/index kernels.
//! Single source of truth for `gen-metallib`, runtime `kernel.zig` resolution, and `stock.zig` completeness test.

const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");
const kernel_contracts = @import("kernel_contracts.zig");
const msl = @import("msl.zig");
const metal_def = @import("../kernels/msl/metal_def.zig");
const hck = @import("../kernels/msl/hc.zig");
const qat = msl.qat;
const k = msl.k;
const mj = msl.mj;
const moe = msl.moe;
const ub = msl.ub;

const KernelSpec = custom.KernelSpec;
const InputSlot = custom.InputSlot;
const OutputSlot = custom.OutputSlot;
const CtVal = custom.CtVal;
const Dtype = custom.Dtype;

const bf_f32 = [_]Dtype{ .bfloat16, .float32 };
const bf_f16_f32 = [_]Dtype{ .bfloat16, .float16, .float32 };

const DSV41_FC_HELPERS: [:0]const u8 = @embedFile("../kernels/sushi_fc.h");
const DSV41_EXPERT_FC_HEADER: [:0]const u8 = k.EXPERT_HEADER ++ "\n" ++ @embedFile("../kernels/dsv41/expert_fc.h");
const DSV41_HEADS_FC_HEADER: [:0]const u8 = k.HEADS_HEADER ++ "\n" ++ DSV41_FC_HELPERS ++ @embedFile("../kernels/dsv41/heads_fc.h");
const DSV41_ROPE_PAIR_FC_SNIPPET: [:0]const u8 = @embedFile("../kernels/dsv41/rope_pair_fc.h");
const DSV41_ATTN_EPI_FC_HEADER: [:0]const u8 = k.ATTN_EPI_HEADER ++ "\n" ++ DSV41_ROPE_PAIR_FC_SNIPPET;
const DSV41_ATTN_DEC_NAX_EPI_FC_HEADER: [:0]const u8 = k.ATTN_DEC_NAX_EPI_HEADER ++ "\n" ++ DSV41_ROPE_PAIR_FC_SNIPPET;
const DSV41_ATTN_DEC_SMAT_EPI_FC_HEADER: [:0]const u8 = k.ATTN_DEC_SMAT_EPI_HEADER ++ "\n" ++ DSV41_FC_HELPERS ++ "\n" ++ DSV41_ROPE_PAIR_FC_SNIPPET;
const DSV41_IDX_NAX_FC_HEADER: [:0]const u8 = k.ATTN_NAX_HEADER ++ k.IDX_NAX_HEADER ++ "\n" ++ @embedFile("../kernels/dsv41/idx_nax_fc.h");
const DSV41_IDX_SMAT_FC_HEADER: [:0]const u8 = k.IDX_SMAT_HEADER ++ "\n" ++ @embedFile("../kernels/dsv41/idx_nax_fc.h");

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

fn hcMixNaxFcFilter(targs: []const custom.RuntimeTarg) bool {
    const nk = findIntTarg(targs, "NK") orelse return false;
    return nk > 0 and @rem(nk, 16 * 16) == 0;
}

fn hcStageFcFilter(targs: []const custom.RuntimeTarg) bool {
    const tg = findIntTarg(targs, "TG") orelse return false;
    const nd = findIntTarg(targs, "ND") orelse return false;
    return tg >= 32 and tg <= 1024 and @rem(tg, 32) == 0 and nd >= 1 and nd <= 32;
}

fn hcStageZFcFilter(targs: []const custom.RuntimeTarg) bool {
    const iters = findIntTarg(targs, "ITERS") orelse return false;
    return hcStageFcFilter(targs) and iters >= 1;
}

fn indexTileFilter(vals: []const CtVal) bool {
    // vals: [KT, T]
    const kt = vals[0].int;
    const t = vals[1].dtype;
    return (t == .float32 and kt == 32) or (t != .float32 and kt == 64);
}

fn indexTileFcFilter(targs: []const custom.RuntimeTarg) bool {
    const ih = findIntTarg(targs, "IH") orelse return false;
    const ihd = findIntTarg(targs, "IHD") orelse return false;
    return ih >= 8 and ih <= 64 and @rem(ih, 8) == 0 and ihd >= 8 and ihd <= 128 and @rem(ihd, 8) == 0;
}

fn denseF32xFcFilter(targs: []const custom.RuntimeTarg) bool {
    const rps = findIntTarg(targs, "RPS") orelse return false;
    return rps == 1 or rps == 2 or rps == 4;
}

fn markovRowBatchFcFilter(targs: []const custom.RuntimeTarg) bool {
    const r = findIntTarg(targs, "R") orelse return false;
    const wr = findIntTarg(targs, "WRITE_ROW") orelse return false;
    return r >= 1 and r <= 256 and (wr == 0 or wr == 1);
}

fn hcStageFastFcFilter(targs: []const custom.RuntimeTarg) bool {
    const rblk = findIntTarg(targs, "RBLK") orelse return false;
    return rblk >= 1 and rblk <= 8;
}

fn segFfnInFcFilter(targs: []const custom.RuntimeTarg) bool {
    const r = findIntTarg(targs, "R") orelse return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const hc = findIntTarg(targs, "HC") orelse return false;
    const e = findIntTarg(targs, "E") orelse return false;
    const topk = findIntTarg(targs, "TOPK") orelse return false;
    const iters = findIntTarg(targs, "ITERS") orelse return false;
    const p = findIntTarg(targs, "P") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    const rg = findIntTarg(targs, "RG") orelse return false;
    if (!(r >= 1 and r <= 8 and hc == 4 and d >= 512 and d <= 6144 and @rem(d, 512) == 0 and
        topk >= 1 and topk <= 32 and e >= topk and e <= 1024 and iters >= 1 and
        p == @divExact(d, 128) and g == @divFloor(e + 3, 4) and rg >= 1 and rg <= 3)) return false;
    const t0 = rg * (@divExact(d, 2) + 16);
    const t1 = r * ((2 + hc) * hc + 1);
    const t2 = 2 * r * e;
    return 4 * @max(@max(t0, t1), t2) <= 2040 * 16;
}

fn segFfnInR1FcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!segFfnInFcFilter(targs)) return false;
    const r = findIntTarg(targs, "R") orelse return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const e = findIntTarg(targs, "E") orelse return false;
    const rg = findIntTarg(targs, "RG") orelse return false;
    return r == 1 and rg == 1 and d <= 5120 and e <= 512;
}

fn segGateRouteSplitFcFilter(targs: []const custom.RuntimeTarg) bool {
    const r = findIntTarg(targs, "R") orelse return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const hc = findIntTarg(targs, "HC") orelse return false;
    const e = findIntTarg(targs, "E") orelse return false;
    const topk = findIntTarg(targs, "TOPK") orelse return false;
    const iters = findIntTarg(targs, "ITERS") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    const want_g = if (@rem(d, 1024) == 0) @divFloor(e + 1, 2) else @divFloor(e + 3, 4);
    return r >= 1 and r <= 8 and hc == 4 and d >= 512 and d <= 6144 and @rem(d, 512) == 0 and
        topk >= 1 and topk <= 32 and e >= topk and e <= 1024 and iters >= 1 and
        g == want_g and r * e <= 992 * 4;
}

fn segGateRouteSplitR4FcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!segGateRouteSplitFcFilter(targs)) return false;
    const r = findIntTarg(targs, "R") orelse return false;
    const e = findIntTarg(targs, "E") orelse return false;
    return r * e <= 384 * 4;
}

fn rideOk(targs: []const custom.RuntimeTarg) bool {
    const hc = findIntTarg(targs, "HC") orelse return false;
    const iters = findIntTarg(targs, "ITERS") orelse return false;
    return hc >= 1 and hc <= 5 and iters >= 1;
}

fn attnDecFcFilter(targs: []const custom.RuntimeTarg) bool {
    const d = findIntTarg(targs, "D") orelse return false;
    const rd = findIntTarg(targs, "RD") orelse return false;
    const og = findIntTarg(targs, "OG") orelse return false;
    return d >= 32 and d <= 512 and @rem(d, 32) == 0 and rd >= 0 and rd <= d and @rem(rd, 2) == 0 and og >= 0;
}

fn attnDecRideFcFilter(targs: []const custom.RuntimeTarg) bool {
    return attnDecFcFilter(targs) and rideOk(targs);
}

fn attnDecPackedFcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!attnDecFcFilter(targs)) return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    if (d < 64 or @rem(d, 64) != 0 or g < 2 or @rem(g, 2) != 0 or @rem(d, g) != 0) return false;
    const v = @divExact(d, 32);
    return @rem(g, v) == 0 or @rem(v, g) == 0;
}

fn attnDecPackedRideFcFilter(targs: []const custom.RuntimeTarg) bool {
    return attnDecPackedFcFilter(targs) and rideOk(targs);
}

fn attnSplitFcFilter(targs: []const custom.RuntimeTarg) bool {
    const d = findIntTarg(targs, "D") orelse return false;
    return d >= 32 and d <= 512 and @rem(d, 32) == 0;
}

fn attnSplitRideFcFilter(targs: []const custom.RuntimeTarg) bool {
    return attnSplitFcFilter(targs) and rideOk(targs);
}

fn attnSplitPackedFcFilter(targs: []const custom.RuntimeTarg) bool {
    const d = findIntTarg(targs, "D") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    if (d < 64 or d > 512 or @rem(d, 64) != 0 or g < 2 or @rem(g, 2) != 0 or @rem(d, g) != 0) return false;
    const v = @divExact(d, 32);
    return @rem(g, v) == 0 or @rem(v, g) == 0;
}

fn attnSplitPackedRideFcFilter(targs: []const custom.RuntimeTarg) bool {
    return attnSplitPackedFcFilter(targs) and rideOk(targs);
}

fn attnSoftmaxFcFilter(targs: []const custom.RuntimeTarg) bool {
    const nj = findIntTarg(targs, "NJ") orelse return false;
    return nj >= 1 and nj <= 32;
}

fn attnFusedFcFilter(targs: []const custom.RuntimeTarg) bool {
    const d = findIntTarg(targs, "D") orelse return false;
    const epi = findIntTarg(targs, "EPI") orelse return false;
    const qat_on = findIntTarg(targs, "QAT") orelse 0;
    const rd = findIntTarg(targs, "RD") orelse return false;
    const gin = findIntTarg(targs, "GIN") orelse return false;
    return d >= 64 and d <= 512 and @rem(d, 64) == 0 and rd >= 0 and rd <= d and @rem(rd, 2) == 0 and (epi == 0 or (gin >= 1 and (qat_on == 0 or @rem(d, 256) == 0)));
}

fn attnFusedFp4FcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!attnFusedFcFilter(targs)) return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    return g >= 8 and @rem(g, 8) == 0 and @rem(d, g) == 0;
}

fn attnNaxFcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!attnFusedFcFilter(targs)) return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const epi = findIntTarg(targs, "EPI") orelse return false;
    const gin = findIntTarg(targs, "GIN") orelse return false;
    return (d == 256 or d == 512) and (epi == 0 or @rem(gin, 4) == 0);
}

fn attnNaxFp4FcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!attnNaxFcFilter(targs)) return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    return g >= 8 and @rem(g, 8) == 0 and @rem(d, g) == 0;
}

fn dequantCompFp4FcFilter(targs: []const custom.RuntimeTarg) bool {
    const d = findIntTarg(targs, "D") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    const mode = findIntTarg(targs, "MODE") orelse return false;
    if (d <= 0 or g <= 0) return false;
    return kernel_contracts.DequantCompFp4.fits(@intCast(d), @intCast(g), mode);
}

fn attnDecNaxFcFilter(targs: []const custom.RuntimeTarg) bool {
    const d = findIntTarg(targs, "D") orelse return false;
    const rd = findIntTarg(targs, "RD") orelse return false;
    const og = findIntTarg(targs, "OG") orelse return false;
    return (d == 256 or d == 512) and rd >= 0 and rd <= d and @rem(rd, 2) == 0 and og >= 0;
}

fn attnDecNaxRideFcFilter(targs: []const custom.RuntimeTarg) bool {
    return attnDecNaxFcFilter(targs) and rideOk(targs);
}

fn attnDecNaxPackedFcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!attnDecNaxFcFilter(targs)) return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    return g >= 8 and @rem(g, 8) == 0 and @rem(d, g) == 0;
}

fn attnDecNaxPackedRideFcFilter(targs: []const custom.RuntimeTarg) bool {
    return attnDecNaxPackedFcFilter(targs) and rideOk(targs);
}

fn attnDecNaxMqFcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!attnDecNaxFcFilter(targs)) return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const nsg = findIntTarg(targs, "NSG") orelse return false;
    const qb = findIntTarg(targs, "QB") orelse return false;
    return qb == 2 and d == nsg * 32;
}

fn attnDecNaxPackedMqFcFilter(targs: []const custom.RuntimeTarg) bool {
    return attnDecNaxPackedFcFilter(targs) and attnDecNaxMqFcFilter(targs);
}

fn attnSplitNaxFcFilter(targs: []const custom.RuntimeTarg) bool {
    const d = findIntTarg(targs, "D") orelse return false;
    return d == 256 or d == 512;
}

fn attnSplitNaxRideFcFilter(targs: []const custom.RuntimeTarg) bool {
    return attnSplitNaxFcFilter(targs) and rideOk(targs);
}

fn attnSplitNaxPackedFcFilter(targs: []const custom.RuntimeTarg) bool {
    const d = findIntTarg(targs, "D") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    return (d == 256 or d == 512) and g >= 8 and @rem(g, 8) == 0 and @rem(d, g) == 0;
}

fn attnNaxI8FcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!attnNaxFcFilter(targs)) return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    return g >= 8 and @rem(g, 8) == 0 and @rem(d, g) == 0;
}

fn attnDecNaxI8FcFilter(targs: []const custom.RuntimeTarg) bool {
    if (!attnDecNaxFcFilter(targs)) return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    return g >= 8 and @rem(g, 8) == 0 and @rem(d, g) == 0;
}

fn attnDecNaxI8RideFcFilter(targs: []const custom.RuntimeTarg) bool {
    return attnDecNaxI8FcFilter(targs) and rideOk(targs);
}

fn attnSplitNaxI8FcFilter(targs: []const custom.RuntimeTarg) bool {
    const d = findIntTarg(targs, "D") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    return (d == 256 or d == 512) and g >= 8 and @rem(g, 8) == 0 and @rem(d, g) == 0;
}

fn attnSplitNaxI8RideFcFilter(targs: []const custom.RuntimeTarg) bool {
    return attnSplitNaxI8FcFilter(targs) and rideOk(targs);
}

fn attnSplitNaxPackedRideFcFilter(targs: []const custom.RuntimeTarg) bool {
    return attnSplitNaxPackedFcFilter(targs) and rideOk(targs);
}

fn idxPackedFcFilter(targs: []const custom.RuntimeTarg) bool {
    const ih = findIntTarg(targs, "IH") orelse return false;
    const ihd = findIntTarg(targs, "IHD") orelse return false;
    const g = findIntTarg(targs, "G") orelse return false;
    return ih >= 1 and ih <= 32 and ihd >= 4 and ihd <= 128 and @rem(ihd, 4) == 0 and
        g >= 2 and @rem(g, 2) == 0 and @rem(ihd, g) == 0;
}

fn idxGatherFcFilter(targs: []const custom.RuntimeTarg) bool {
    const bs = findIntTarg(targs, "BS") orelse return false;
    return idxPackedFcFilter(targs) and bs >= 1;
}

fn idxNaxFcFilter(targs: []const custom.RuntimeTarg) bool {
    const rb = findIntTarg(targs, "RB") orelse return false;
    const spr = findIntTarg(targs, "SPR") orelse return false;
    return rb >= 1 and rb <= 4 and spr >= 1 and @as(i64, rb) * @as(i64, spr) <= 6;
}

fn idxNaxGatherFcFilter(targs: []const custom.RuntimeTarg) bool {
    const bs = findIntTarg(targs, "BS") orelse return false;
    return idxNaxFcFilter(targs) and bs >= 1;
}

fn idxNaxWideGatherFcFilter(targs: []const custom.RuntimeTarg) bool {
    const bs = findIntTarg(targs, "BS") orelse return false;
    return bs >= 1;
}

const attn_dec_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("QT") },
    .{ .name = "ring", .ty = par("KT") },
    .{ .name = "comp", .ty = par("KT") },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "sink", .ty = par("ST") },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
    .{ .name = "freqs", .ty = fix(.float32) },
};

const attn_dec_packed_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("QT") },
    .{ .name = "ring", .ty = par("KT") },
    .{ .name = "ccodes", .ty = fix(.uint8) },
    .{ .name = "cscales", .ty = fix(.uint8) },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "sink", .ty = par("ST") },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
    .{ .name = "freqs", .ty = fix(.float32) },
};

const attn_split_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("QT") },
    .{ .name = "ring", .ty = par("KT") },
    .{ .name = "comp", .ty = par("KT") },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "sink", .ty = par("ST") },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
};

const attn_split_packed_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("QT") },
    .{ .name = "ring", .ty = par("KT") },
    .{ .name = "ccodes", .ty = fix(.uint8) },
    .{ .name = "cscales", .ty = fix(.uint8) },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "sink", .ty = par("ST") },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
};

const ride_extra_ins = [_]InputSlot{
    .{ .name = "z", .ty = fix(.float32) },
    .{ .name = "eps", .ty = fix(.float32) },
};

const ride_extra_outs = [_]OutputSlot{
    .{ .name = "pre", .ty = fix(.float32) },
    .{ .name = "post", .ty = fix(.float32) },
    .{ .name = "comb", .ty = fix(.float32) },
};

const attn_fused_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("T") },
    .{ .name = "keys", .ty = par("T") },
    .{ .name = "comp", .ty = par("T") },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "sink", .ty = par("ST") },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
    .{ .name = "freqs", .ty = fix(.float32) },
};

const attn_fused_fp4_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("T") },
    .{ .name = "keys", .ty = par("T") },
    .{ .name = "ccodes", .ty = fix(.uint8) },
    .{ .name = "cscales", .ty = fix(.uint8) },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "sink", .ty = par("ST") },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
    .{ .name = "freqs", .ty = fix(.float32) },
};
const attn_fused_i8_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("T") },
    .{ .name = "keys", .ty = par("T") },
    .{ .name = "ccodes", .ty = fix(.uint8) },
    .{ .name = "cscales", .ty = fix(.float16) },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "sink", .ty = par("ST") },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
    .{ .name = "freqs", .ty = fix(.float32) },
};

const attn_dec_nax_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("T") },
    .{ .name = "ring", .ty = par("T") },
    .{ .name = "comp", .ty = par("T") },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "sink", .ty = par("ST") },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
    .{ .name = "freqs", .ty = fix(.float32) },
};

const attn_dspark_nax_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("T") },
    .{ .name = "win", .ty = par("T") },
    .{ .name = "blk", .ty = par("T") },
    .{ .name = "sink", .ty = par("ST") },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
    .{ .name = "freqs", .ty = fix(.float32) },
};

const attn_dec_nax_packed_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("T") },
    .{ .name = "ring", .ty = par("T") },
    .{ .name = "ccodes", .ty = fix(.uint8) },
    .{ .name = "cscales", .ty = fix(.uint8) },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "sink", .ty = par("ST") },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
    .{ .name = "freqs", .ty = fix(.float32) },
};
const attn_dec_nax_i8_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("T") },
    .{ .name = "ring", .ty = par("T") },
    .{ .name = "ccodes", .ty = fix(.uint8) },
    .{ .name = "cscales", .ty = fix(.float16) },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "sink", .ty = par("ST") },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
    .{ .name = "freqs", .ty = fix(.float32) },
};

const ms4_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("T") },
    .{ .name = "ring0", .ty = par("T") },
    .{ .name = "comp0", .ty = par("T") },
    .{ .name = "topk0", .ty = fix(.int32) },
    .{ .name = "ring1", .ty = par("T") },
    .{ .name = "comp1", .ty = par("T") },
    .{ .name = "topk1", .ty = fix(.int32) },
    .{ .name = "ring2", .ty = par("T") },
    .{ .name = "comp2", .ty = par("T") },
    .{ .name = "topk2", .ty = fix(.int32) },
    .{ .name = "ring3", .ty = par("T") },
    .{ .name = "comp3", .ty = par("T") },
    .{ .name = "topk3", .ty = fix(.int32) },
    .{ .name = "rows", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
};

fn splitNaxSpec(comptime ms4: bool) KernelSpec {
    return .{
        .name = if (ms4) "dsv41_attn_split_nax_ms4" else "dsv41_attn_split_nax",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_NAX_HEADER else "",
        .source = if (custom.is_codegen) (if (ms4) mj.ATTN_SPLIT_NAX_MS4_SOURCE else k.ATTN_SPLIT_NAX_SOURCE) else "",
        .inputs = if (ms4) &ms4_ins else &attn_split_nax_ins,
        .outputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
        },
        .fc_filter = attnSplitNaxFcFilter,
    };
}

fn mergeSpanSpec(comptime ms4: bool) KernelSpec {
    const src = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_merge_span.metal") else "";
    return .{
        .name = if (ms4) "dsv41_attn_merge_span_ms4" else "dsv41_attn_merge_span",
        .header = if (custom.is_codegen) DSV41_HEADS_FC_HEADER else "",
        .source = if (ms4 and custom.is_codegen) mj.mergeMs4Source(src) else src,
        .inputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
            .{ .name = "sink", .ty = par("ST") },
            .{ .name = "meta", .ty = fix(.int32) },
            .{ .name = "freqs", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
        },
    };
}

const attn_split_nax_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("T") },
    .{ .name = "ring", .ty = par("T") },
    .{ .name = "comp", .ty = par("T") },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
};

const attn_split_nax_packed_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("T") },
    .{ .name = "ring", .ty = par("T") },
    .{ .name = "ccodes", .ty = fix(.uint8) },
    .{ .name = "cscales", .ty = fix(.uint8) },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
};
const attn_split_nax_i8_ins = [_]InputSlot{
    .{ .name = "q", .ty = par("T") },
    .{ .name = "ring", .ty = par("T") },
    .{ .name = "ccodes", .ty = fix(.uint8) },
    .{ .name = "cscales", .ty = fix(.float16) },
    .{ .name = "topk", .ty = fix(.int32) },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "scal", .ty = fix(.float32) },
};

const idx_nax_ins = [_]InputSlot{
    .{ .name = "qa", .ty = fix(.float16) },
    .{ .name = "pq", .ty = fix(.float32) },
    .{ .name = "sqr", .ty = fix(.int32) },
    .{ .name = "qf", .ty = fix(.float32) },
    .{ .name = "codes", .ty = fix(.uint8) },
    .{ .name = "scales", .ty = fix(.uint8) },
    .{ .name = "w", .ty = par("W") },
    .{ .name = "meta", .ty = fix(.int32) },
    .{ .name = "wsc", .ty = fix(.float32) },
};

pub const specs: []const KernelSpec = &.{
    // ── dsv41_qat.zig (5 SIMD kernels) ──
    .{
        .name = "dsv41_qat",
        .header = if (custom.is_codegen) qat.QAT_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_qat.metal") else "",
        .inputs = &.{.{ .name = "x", .ty = par("T") }},
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_pack_sym_i8",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_pack_sym_i8.metal") else "",
        .inputs = &.{.{ .name = "x", .ty = par("X") }},
        .outputs = &.{
            .{ .name = "codes", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.float16) },
        },
        .params = &.{
            .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_unpack_sym_i8",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_unpack_sym_i8.metal") else "",
        .inputs = &.{
            .{ .name = "codes", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.float16) },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_unpack_picks_sym_i8",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_unpack_picks_sym_i8.metal") else "",
        .inputs = &.{
            .{ .name = "codes", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.float16) },
            .{ .name = "topk", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "y", .ty = par("T") },
            .{ .name = "ids", .ty = fix(.int32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_pack_fp4",
        .header = if (custom.is_codegen) qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_pack_fp4.metal") else "",
        .inputs = &.{.{ .name = "x", .ty = par("X") }},
        .outputs = &.{
            .{ .name = "codes", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.uint8) },
        },
        .params = &.{
            .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_unpack_fp4",
        .header = if (custom.is_codegen) qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_unpack_fp4.metal") else "",
        .inputs = &.{
            .{ .name = "codes", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.uint8) },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_unpack_picks",
        .header = if (custom.is_codegen) qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_unpack_picks.metal") else "",
        .inputs = &.{
            .{ .name = "codes", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.uint8) },
            .{ .name = "topk", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "y", .ty = par("T") },
            .{ .name = "ids", .ty = fix(.int32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_append_comp_slab",
        .header = "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_append_comp_slab.metal") else "",
        .inputs = &.{
            .{ .name = "codes", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.uint8) },
            .{ .name = "phys_pages", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "slab_pool", .ty = fix(.uint8) }},
        .params = &.{},
    },
    .{
        .name = "dsv41_unpack_picks_slab",
        .header = if (custom.is_codegen) qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_unpack_picks_slab.metal") else "",
        .inputs = &.{
            .{ .name = "slab_pool", .ty = fix(.uint8) },
            .{ .name = "lut", .ty = fix(.int32) },
            .{ .name = "topk", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "y", .ty = par("T") },
            .{ .name = "ids", .ty = fix(.int32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_hc_split",
        .disambig = "4in",
        .source = qat.HC_SPLIT_SOURCE,
        .inputs = &.{
            .{ .name = "mixes", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "ITERS", .kind = .fc_int },
        },
    },

    // ── dsv41_kernels.zig: MoE (4 SIMD kernels) ──
    .{
        .name = "dsv41_moe_gu",
        .header = if (custom.is_codegen) DSV41_EXPERT_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_moe_gu.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "gw", .ty = fix(.uint32) },
            .{ .name = "gs", .ty = fix(.uint8) },
            .{ .name = "uw", .ty = fix(.uint32) },
            .{ .name = "us", .ty = fix(.uint8) },
            .{ .name = "sgw", .ty = fix(.uint32) },
            .{ .name = "sgs", .ty = fix(.uint8) },
            .{ .name = "suw", .ty = fix(.uint32) },
            .{ .name = "sus", .ty = fix(.uint8) },
            .{ .name = "inds", .ty = fix(.uint32), .allow_i32_as_u32 = true },
            .{ .name = "wts", .ty = fix(.float32) },
            .{ .name = "lim", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "RPS", .kind = .ct_int, .ints = &.{2} },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "N", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_moe_dn",
        .header = if (custom.is_codegen) DSV41_EXPERT_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_moe_dn.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "dw", .ty = fix(.uint32) },
            .{ .name = "ds", .ty = fix(.uint8) },
            .{ .name = "sdw", .ty = fix(.uint32) },
            .{ .name = "sds", .ty = fix(.uint8) },
            .{ .name = "inds", .ty = fix(.uint32), .allow_i32_as_u32 = true },
            .{ .name = "res", .ty = par("T") },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "RPS", .kind = .ct_int, .ints = &.{2} },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "N", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_moe_act",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_moe_act.metal") else "",
        .inputs = &.{
            .{ .name = "g", .ty = par("T") },
            .{ .name = "u", .ty = par("T") },
            .{ .name = "wts", .ty = fix(.float32) },
            .{ .name = "lim", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "N", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_moe_combine",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_moe_combine.metal") else "",
        .inputs = &.{
            .{ .name = "dn", .ty = par("T") },
            .{ .name = "inv", .ty = fix(.uint32), .allow_i32_as_u32 = true },
            .{ .name = "sh", .ty = par("T") },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "K", .kind = .fc_int },
        },
    },

    // ── dsv41_kernels.zig: router, top-k, dense f32 (5 SIMD kernels) ──
    .{
        .name = "dsv41_gate",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_gate.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("XT") },
            .{ .name = "w", .ty = par("WT") },
        },
        .outputs = &.{.{ .name = "logits", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "XT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "WT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "SGS", .kind = .fc_int, .ints = &.{4} },
        },
    },
    .{
        .name = "dsv41_route",
        .source = k.ROUTE_SOURCE,
        .inputs = &.{
            .{ .name = "logits", .ty = fix(.float32) },
            .{ .name = "bias", .ty = fix(.float32) },
            .{ .name = "scal", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "idx", .ty = fix(.uint32) },
            .{ .name = "wts", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_route_split",
        .source = k.ROUTE_SPLIT_SOURCE,
        .inputs = &.{
            .{ .name = "logits", .ty = fix(.float32) },
            .{ .name = "bias", .ty = fix(.float32) },
            .{ .name = "scal", .ty = fix(.float32) },
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "idx", .ty = fix(.uint32) },
            .{ .name = "wts", .ty = fix(.float32) },
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_route_split_slots",
        .source = k.ROUTE_SPLIT_SLOTS_SOURCE,
        .inputs = &.{
            .{ .name = "logits", .ty = fix(.float32) },
            .{ .name = "bias", .ty = fix(.float32) },
            .{ .name = "scal", .ty = fix(.float32) },
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "map", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "idx", .ty = fix(.uint32) },
            .{ .name = "wts", .ty = fix(.float32) },
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
            .{ .name = "local", .ty = fix(.int32) },
        },
        .params = &.{
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_dense_f32x",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_dense_f32x.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("OT") },
            .{ .name = "w", .ty = par("W") },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "W", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RPS", .kind = .fc_int, .ints = &.{ 1, 2, 4 } },
        },
        .fc_filter = denseF32xFcFilter,
    },

    // ── dsv41_kernels.zig: rotary & kv row (7 SIMD kernels) ──
    .{
        .name = "dsv41_rope_tail",
        .header = if (custom.is_codegen) qat.QAT_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_rope_tail.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "freqs", .ty = fix(.float32) },
            .{ .name = "pos", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "ROW", .kind = .fc_int },
            .{ .name = "QK", .kind = .fc_int },
            .{ .name = "INV", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_kv_row",
        .header = if (custom.is_codegen) qat.QAT_HEADER ++ "\n" ++ DSV41_FC_HELPERS else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_kv_row.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "freqs", .ty = fix(.float32) },
            .{ .name = "pos", .ty = fix(.int32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_rope_tail_v4",
        .header = qat.QAT_HEADER ++ "\n" ++ k.VEC_LOAD_HEADER,
        .source = k.ROPE_TAIL_V4_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "freqs", .ty = fix(.float32) },
            .{ .name = "pos", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "ROW", .kind = .fc_int },
            .{ .name = "QK", .kind = .fc_int },
            .{ .name = "INV", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_compress_pool_rms",
        .header = k.VEC_LOAD_HEADER,
        .source = k.COMPRESS_POOL_RMS_SOURCE,
        .inputs = &.{
            .{ .name = "kv", .ty = fix(.float32) },
            .{ .name = "gate", .ty = fix(.float32) },
            .{ .name = "w", .ty = par("OT") },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_rope_kv",
        .header = if (custom.is_codegen) qat.QAT_HEADER ++ "\n" ++ DSV41_FC_HELPERS else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_rope_kv.metal") else "",
        .inputs = &.{
            .{ .name = "qx", .ty = par("T") },
            .{ .name = "kx", .ty = par("T") },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "freqs", .ty = fix(.float32) },
            .{ .name = "pos", .ty = fix(.int32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "qout", .ty = par("OT") },
            .{ .name = "kout", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "ROW", .kind = .fc_int },
            .{ .name = "QK", .kind = .fc_int },
            .{ .name = "INV", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_rope_kv_ring",
        .header = if (custom.is_codegen) qat.QAT_HEADER ++ "\n" ++ DSV41_FC_HELPERS else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_rope_kv_ring.metal") else "",
        .inputs = &.{
            .{ .name = "qx", .ty = par("T") },
            .{ .name = "kx", .ty = par("T") },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "freqs", .ty = fix(.float32) },
            .{ .name = "pos", .ty = fix(.int32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "ring", .ty = par("T") },
        },
        .outputs = &.{
            .{ .name = "qout", .ty = par("OT") },
            .{ .name = "rout", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "ROW", .kind = .fc_int },
            .{ .name = "QK", .kind = .fc_int },
            .{ .name = "INV", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "QTG", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_rope_tail_ip",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_rope_tail_ip.metal") else "",
        .inputs = &.{
            .{ .name = "freqs", .ty = fix(.float32) },
            .{ .name = "pos", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "qout", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_kv_row_ring_ip",
        .header = if (custom.is_codegen) qat.QAT_HEADER ++ "\n" ++ DSV41_FC_HELPERS else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_kv_row_ring_ip.metal") else "",
        .inputs = &.{
            .{ .name = "kx", .ty = par("T") },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "freqs", .ty = fix(.float32) },
            .{ .name = "pos", .ty = fix(.int32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "rout", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_rope_kv_ring_ip",
        .header = if (custom.is_codegen) qat.QAT_HEADER ++ "\n" ++ DSV41_FC_HELPERS else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_rope_kv_ring_ip.metal") else "",
        .inputs = &.{
            .{ .name = "kx", .ty = par("T") },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "freqs", .ty = fix(.float32) },
            .{ .name = "pos", .ty = fix(.int32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "qout", .ty = par("T") },
            .{ .name = "rout", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
        },
    },

    // ── dsv41_kernels.zig: attention decode/split/merge/softmax (10 SIMD kernels) ──
    .{
        .name = "dsv41_attn_decode",
        .header = if (custom.is_codegen) DSV41_HEADS_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_decode.metal") else "",
        .inputs = &attn_dec_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "QT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
        },
        .fc_filter = attnDecFcFilter,
    },
    .{
        .name = "dsv41_attn_decode_ride",
        .header = if (custom.is_codegen) DSV41_HEADS_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_decode_ride.metal") else "",
        .inputs = &(attn_dec_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{.{ .name = "out", .ty = par("OT") }} ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "QT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnDecRideFcFilter,
    },
    .{
        .name = "dsv41_attn_split",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_split.metal") else "",
        .inputs = &attn_split_ins,
        .outputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "QT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
        },
        .fc_filter = attnSplitFcFilter,
    },
    .{
        .name = "dsv41_attn_split_ride",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_split_ride.metal") else "",
        .inputs = &(attn_split_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        } ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "QT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnSplitRideFcFilter,
    },
    .{
        .name = "dsv41_attn_decode_packed",
        .header = if (custom.is_codegen) DSV41_HEADS_FC_HEADER ++ "\n" ++ qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_decode_packed.metal") else "",
        .inputs = &attn_dec_packed_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "QT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnDecPackedFcFilter,
    },
    .{
        .name = "dsv41_attn_decode_packed_ride",
        .header = if (custom.is_codegen) DSV41_HEADS_FC_HEADER ++ "\n" ++ qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_decode_packed_ride.metal") else "",
        .inputs = &(attn_dec_packed_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{.{ .name = "out", .ty = par("OT") }} ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "QT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnDecPackedRideFcFilter,
    },
    .{
        .name = "dsv41_attn_split_packed",
        .header = if (custom.is_codegen) qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_split_packed.metal") else "",
        .inputs = &attn_split_packed_ins,
        .outputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "QT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnSplitPackedFcFilter,
    },
    .{
        .name = "dsv41_attn_split_packed_ride",
        .header = if (custom.is_codegen) qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_split_packed_ride.metal") else "",
        .inputs = &(attn_split_packed_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        } ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "QT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnSplitPackedRideFcFilter,
    },
    .{
        .name = "dsv41_attn_merge",
        .header = if (custom.is_codegen) DSV41_HEADS_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_merge.metal") else "",
        .inputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
            .{ .name = "sink", .ty = par("ST") },
            .{ .name = "meta", .ty = fix(.int32) },
            .{ .name = "freqs", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_attn_softmax",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_softmax.metal") else "",
        .inputs = &.{
            .{ .name = "lw", .ty = fix(.float16) },
            .{ .name = "lc", .ty = fix(.float16) },
            .{ .name = "topk", .ty = fix(.int32) },
            .{ .name = "sink", .ty = par("ST") },
            .{ .name = "meta", .ty = fix(.int32) },
            .{ .name = "scal", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "pw", .ty = par("OT") },
            .{ .name = "pc", .ty = par("OT") },
        },
        .params = &.{
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &.{.float16} },
            .{ .name = "NJ", .kind = .fc_int },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
        },
        .fc_filter = attnSoftmaxFcFilter,
    },

    // ── dsv41_kernels.zig: fused prefill attention (2 SIMD + 2 NAX) ──
    .{
        .name = "dsv41_attn_fused",
        .header = if (custom.is_codegen) DSV41_ATTN_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_fused.metal") else "",
        .inputs = &attn_fused_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "EPI", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "GIN", .kind = .fc_int },
        },
        .fc_filter = attnFusedFcFilter,
    },
    .{
        .name = "dsv41_attn_fused_i8",
        .header = if (custom.is_codegen) DSV41_ATTN_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) "#define DSV41_SYM_I8\n" ++ @embedFile("../kernels/dsv41/dsv41_attn_fused_fp4.metal") ++ "\n#undef DSV41_SYM_I8\n" else "",
        .inputs = &attn_fused_i8_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "EPI", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "GIN", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
        },
        .fc_filter = attnFusedFp4FcFilter,
    },
    .{
        .name = "dsv41_attn_fused_fp4",
        .header = if (custom.is_codegen) DSV41_ATTN_EPI_FC_HEADER ++ qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_fused_fp4.metal") else "",
        .inputs = &attn_fused_fp4_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "EPI", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "GIN", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnFusedFp4FcFilter,
    },
    .{
        .name = "dsv41_attn_nax",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_NAX_HEADER ++ DSV41_ATTN_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_nax.metal") else "",
        .inputs = &attn_fused_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{ 16, 32 } },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "EPI", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "GIN", .kind = .fc_int },
        },
        .fc_filter = attnNaxFcFilter,
    },
    .{
        .name = "dsv41_attn_nax_fp4",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_NAX_HEADER ++ DSV41_ATTN_EPI_FC_HEADER ++ k.ATTN_NAX_FP4_PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_nax_fp4.metal") else "",
        .inputs = &attn_fused_fp4_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{ 16, 32 } },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "EPI", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "GIN", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnNaxFp4FcFilter,
    },
    .{
        .name = "dsv41_attn_nax_i8_kt32",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_NAX_HEADER ++ k.ATTN_EPI_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_nax_i8_kt32.metal") else "",
        .inputs = &attn_fused_i8_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .io_dtype, .dtypes = &bf_f32 },
            .{ .name = "EPI", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "GIN", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
        },
        .fc_filter = attnNaxI8FcFilter,
    },
    .{
        .name = "dsv41_dequant_comp_fp4",
        .header = if (custom.is_codegen) k.ATTN_NAX_FP4_PACK_HEADER ++ "\n" ++ k.VEC_LOAD_HEADER else "",
        .source = if (custom.is_codegen) k.DEQUANT_COMP_FP4_SOURCE else "",
        .inputs = &.{
            .{ .name = "ccodes", .ty = .{ .fixed = .uint8 } },
            .{ .name = "cscales", .ty = .{ .fixed = .uint8 } },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
        },
        .fc_filter = dequantCompFp4FcFilter,
    },
    .{
        .name = "dsv41_attn_nax_kt32",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_NAX_HEADER ++ k.ATTN_EPI_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_NAX_KT32_SOURCE else "",
        .inputs = &attn_fused_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .io_dtype, .dtypes = &bf_f32 },
            .{ .name = "EPI", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "GIN", .kind = .fc_int },
        },
        .fc_filter = attnNaxFcFilter,
    },
    .{
        .name = "dsv41_attn_nax_fp4_kt32",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_NAX_HEADER ++ k.ATTN_EPI_HEADER ++ k.ATTN_NAX_FP4_PACK_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_NAX_FP4_KT32_SOURCE else "",
        .inputs = &attn_fused_fp4_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{32} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .io_dtype, .dtypes = &bf_f32 },
            .{ .name = "EPI", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "GIN", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnNaxFp4FcFilter,
    },
    .{
        .name = "dsv41_attn_dec_nax",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_NAX_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_dec_nax.metal") else "",
        .inputs = &attn_dec_nax_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_nax_ride",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_NAX_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_dec_nax_ride.metal") else "",
        .inputs = &(attn_dec_nax_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{.{ .name = "out", .ty = par("OT") }} ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxRideFcFilter,
    },
    splitNaxSpec(false),
    splitNaxSpec(true),
    .{
        .name = "dsv41_attn_split_nax_ride",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_NAX_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_SPLIT_NAX_RIDE_SOURCE else "",
        .inputs = &(attn_split_nax_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        } ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnSplitNaxRideFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_nax_packed",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_NAX_EPI_FC_HEADER ++ "\n" ++ k.ATTN_NAX_FP4_PACK_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_DEC_NAX_PACKED_U16_SOURCE ++ @embedFile("../kernels/dsv41/dsv41_attn_dec_nax_packed.metal") else "",
        .inputs = &attn_dec_nax_packed_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxPackedFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_nax_packed_ride",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_NAX_EPI_FC_HEADER ++ "\n" ++ k.ATTN_NAX_FP4_PACK_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_DEC_NAX_RIDE_PRE ++ k.ATTN_DEC_NAX_PACKED_U16_SOURCE ++ @embedFile("../kernels/dsv41/dsv41_attn_dec_nax_packed.metal") else "",
        .inputs = &(attn_dec_nax_packed_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{.{ .name = "out", .ty = par("OT") }} ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxPackedRideFcFilter,
    },
    .{
        .name = "dsv41_attn_split_nax_packed",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_NAX_HEADER ++ "\n" ++ k.ATTN_NAX_FP4_PACK_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_SPLIT_NAX_PACKED_SOURCE else "",
        .inputs = &attn_split_nax_packed_ins,
        .outputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnSplitNaxPackedFcFilter,
    },
    .{
        .name = "dsv41_attn_split_nax_packed_ride",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_NAX_HEADER ++ "\n" ++ k.ATTN_NAX_FP4_PACK_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_SPLIT_NAX_PACKED_RIDE_SOURCE else "",
        .inputs = &(attn_split_nax_packed_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        } ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnSplitNaxPackedRideFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_nax_i8",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_NAX_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_DEC_NAX_I8_SOURCE else "",
        .inputs = &attn_dec_nax_i8_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxI8FcFilter,
    },
    .{
        .name = "dsv41_attn_dec_nax_i8_ride",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_NAX_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_DEC_NAX_I8_RIDE_SOURCE else "",
        .inputs = &(attn_dec_nax_i8_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{.{ .name = "out", .ty = par("OT") }} ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxI8RideFcFilter,
    },
    .{
        .name = "dsv41_attn_split_nax_i8",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_NAX_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_SPLIT_NAX_I8_SOURCE else "",
        .inputs = &attn_split_nax_i8_ins,
        .outputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "G", .kind = .fc_int },
        },
        .fc_filter = attnSplitNaxI8FcFilter,
    },
    .{
        .name = "dsv41_attn_split_nax_i8_ride",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_NAX_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_SPLIT_NAX_I8_RIDE_SOURCE else "",
        .inputs = &(attn_split_nax_i8_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        } ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnSplitNaxI8RideFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_nax_i8_span",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_NAX_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_DEC_NAX_I8_SPAN_SOURCE else "",
        .inputs = &attn_dec_nax_i8_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxI8FcFilter,
    },
    .{
        .name = "dsv41_attn_dec_smat",
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_SMAT_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_DEC_SMAT_SOURCE else "",
        .inputs = &attn_dec_nax_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_smat_ride",
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_SMAT_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_DEC_SMAT_RIDE_SOURCE else "",
        .inputs = &(attn_dec_nax_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{.{ .name = "out", .ty = par("OT") }} ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxRideFcFilter,
    },
    .{
        .name = "dsv41_attn_split_smat",
        .header = if (custom.is_codegen) k.ATTN_DEC_SMAT_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_SPLIT_SMAT_SOURCE else "",
        .inputs = &attn_split_nax_ins,
        .outputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
        },
        .fc_filter = attnSplitNaxFcFilter,
    },
    .{
        .name = "dsv41_attn_split_smat_ride",
        .header = if (custom.is_codegen) k.ATTN_DEC_SMAT_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_SPLIT_SMAT_RIDE_SOURCE else "",
        .inputs = &(attn_split_nax_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        } ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnSplitNaxRideFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_smat_packed",
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_SMAT_EPI_FC_HEADER ++ "\n" ++ qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_DEC_SMAT_PACKED_SOURCE else "",
        .inputs = &attn_dec_nax_packed_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxPackedFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_smat_packed_ride",
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_SMAT_EPI_FC_HEADER ++ "\n" ++ qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_DEC_SMAT_PACKED_RIDE_SOURCE else "",
        .inputs = &(attn_dec_nax_packed_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{.{ .name = "out", .ty = par("OT") }} ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxPackedRideFcFilter,
    },
    .{
        .name = "dsv41_attn_split_smat_packed",
        .header = if (custom.is_codegen) k.ATTN_DEC_SMAT_HEADER ++ "\n" ++ qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_SPLIT_SMAT_PACKED_SOURCE else "",
        .inputs = &attn_split_nax_packed_ins,
        .outputs = &.{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnSplitNaxPackedFcFilter,
    },
    .{
        .name = "dsv41_attn_split_smat_packed_ride",
        .header = if (custom.is_codegen) k.ATTN_DEC_SMAT_HEADER ++ "\n" ++ qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_SPLIT_SMAT_PACKED_RIDE_SOURCE else "",
        .inputs = &(attn_split_nax_packed_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{
            .{ .name = "pacc", .ty = fix(.float32) },
            .{ .name = "pm", .ty = fix(.float32) },
            .{ .name = "pl", .ty = fix(.float32) },
        } ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnSplitNaxPackedRideFcFilter,
    },

    // ── dsv41_kernels.zig: indexer (4 SIMD + 2 NAX) ──
    .{
        .name = "dsv41_index_scores_fp4",
        .header = if (custom.is_codegen) k.IDX_PACKED_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_index_scores_fp4.metal") else "",
        .inputs = &.{
            .{ .name = "q", .ty = fix(.float32) },
            .{ .name = "codes", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.uint8) },
            .{ .name = "w", .ty = par("W") },
            .{ .name = "meta", .ty = fix(.int32) },
            .{ .name = "wsc", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "scores", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "IH", .kind = .fc_int },
            .{ .name = "IHD", .kind = .fc_int },
            .{ .name = "W", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = idxPackedFcFilter,
    },
    .{
        .name = "dsv41_index_scores_gather",
        .header = if (custom.is_codegen) k.IDX_PACKED_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_index_scores_gather.metal") else "",
        .inputs = &.{
            .{ .name = "q", .ty = fix(.float32) },
            .{ .name = "codes", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.uint8) },
            .{ .name = "w", .ty = par("W") },
            .{ .name = "meta", .ty = fix(.int32) },
            .{ .name = "wsc", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "scores", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "IH", .kind = .fc_int },
            .{ .name = "IHD", .kind = .fc_int },
            .{ .name = "W", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
            .{ .name = "BS", .kind = .fc_int },
        },
        .fc_filter = idxGatherFcFilter,
    },
    .{
        .name = "dsv41_cand_keys",
        .source = k.CAND_KEYS_SOURCE,
        .inputs = &.{
            .{ .name = "pos", .ty = fix(.int32) },
            .{ .name = "blocks", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.int32) }},
        .params = &.{
            .{ .name = "BS", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_index_qprep",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_index_qprep.metal") else "",
        .inputs = &.{
            .{ .name = "q", .ty = fix(.float32) },
            .{ .name = "w", .ty = par("W") },
            .{ .name = "wsc", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "qa", .ty = fix(.float16) },
            .{ .name = "pq", .ty = fix(.float32) },
            .{ .name = "sqr", .ty = fix(.int32) },
        },
        .params = &.{
            .{ .name = "W", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
        },
    },
    .{
        .name = "dsv41_index_scores_nax",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_IDX_NAX_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_index_scores_nax.metal") else "",
        .inputs = &idx_nax_ins,
        .outputs = &.{.{ .name = "scores", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "RB", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4 } },
            .{ .name = "SPR", .kind = .fc_int, .ints = &.{ 1, 2, 3, 6 } },
            .{ .name = "W", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "BS", .kind = .ignored },
        },
        .fc_filter = idxNaxFcFilter,
    },
    .{
        .name = "dsv41_index_scores_nax_gather",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_IDX_NAX_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_index_scores_nax_gather.metal") else "",
        .inputs = &(idx_nax_ins ++ [_]InputSlot{.{ .name = "blocks", .ty = fix(.int32) }}),
        .outputs = &.{.{ .name = "scores", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "RB", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4 } },
            .{ .name = "SPR", .kind = .fc_int, .ints = &.{ 1, 2, 3, 6 } },
            .{ .name = "W", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "BS", .kind = .fc_int },
        },
        .fc_filter = idxNaxGatherFcFilter,
    },
    .{
        .name = "dsv41_index_scores_smat",
        .header = if (custom.is_codegen) DSV41_IDX_SMAT_FC_HEADER else "",
        .source = if (custom.is_codegen) k.IDX_SMAT_SOURCE else "",
        .inputs = &idx_nax_ins,
        .outputs = &.{.{ .name = "scores", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "RB", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4 } },
            .{ .name = "SPR", .kind = .fc_int, .ints = &.{ 1, 2, 3, 6 } },
            .{ .name = "W", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "BS", .kind = .ignored },
        },
        .fc_filter = idxNaxFcFilter,
    },
    .{
        .name = "dsv41_index_scores_smat_gather",
        .header = if (custom.is_codegen) DSV41_IDX_SMAT_FC_HEADER else "",
        .source = if (custom.is_codegen) k.IDX_SMAT_GATHER_SOURCE else "",
        .inputs = &(idx_nax_ins ++ [_]InputSlot{.{ .name = "blocks", .ty = fix(.int32) }}),
        .outputs = &.{.{ .name = "scores", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "RB", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4 } },
            .{ .name = "SPR", .kind = .fc_int, .ints = &.{ 1, 2, 3, 6 } },
            .{ .name = "W", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "BS", .kind = .fc_int },
        },
        .fc_filter = idxNaxGatherFcFilter,
    },
    .{
        .name = "dsv41_index_nax_wide",
        .nax = true,
        .header = if (custom.is_codegen) k.IDX_NAX_WIDE_HEADER else "",
        .source = if (custom.is_codegen) k.IDX_NAX_WIDE_SOURCE else "",
        .inputs = &.{
            .{ .name = "q", .ty = fix(.bfloat16) },
            .{ .name = "codes", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.uint8) },
            .{ .name = "w", .ty = par("W") },
            .{ .name = "meta", .ty = fix(.int32) },
            .{ .name = "wsc", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "scores", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "W", .kind = .io_dtype, .dtypes = &bf_f32 },
        },
    },
    .{
        .name = "dsv41_index_nax_wide_gather",
        .nax = true,
        .header = if (custom.is_codegen) k.IDX_NAX_WIDE_HEADER else "",
        .source = if (custom.is_codegen) k.IDX_NAX_WIDE_GATHER_SOURCE else "",
        .inputs = &.{
            .{ .name = "q", .ty = fix(.bfloat16) },
            .{ .name = "codes", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.uint8) },
            .{ .name = "w", .ty = par("W") },
            .{ .name = "meta", .ty = fix(.int32) },
            .{ .name = "wsc", .ty = fix(.float32) },
            .{ .name = "blocks", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "scores", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "W", .kind = .io_dtype, .dtypes = &bf_f32 },
            .{ .name = "BS", .kind = .fc_int },
        },
        .fc_filter = idxNaxWideGatherFcFilter,
    },

    // ── dsv41_kernels.zig: DSpark draft & Engram (3 SIMD kernels) ──
    .{
        .name = "dsv41_attn_dspark_nax",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_DEC_NAX_EPI_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_dspark_nax.metal") else "",
        .inputs = &attn_dspark_nax_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxFcFilter,
    },
    .{
        .name = "dsv41_attn_dspark_nax_ride",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_DEC_NAX_EPI_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_dspark_nax_ride.metal") else "",
        .inputs = &(attn_dspark_nax_ins ++ ride_extra_ins),
        .outputs = &([_]OutputSlot{.{ .name = "out", .ty = par("OT") }} ++ ride_extra_outs),
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxRideFcFilter,
    },
    .{
        .name = "dsv41_markov_row",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_markov_row.metal") else "",
        .inputs = &.{
            .{ .name = "logits", .ty = fix(.float32) },
            .{ .name = "head", .ty = par("T") },
            .{ .name = "embed", .ty = par("T") },
            .{ .name = "prev", .ty = fix(.int32) },
            .{ .name = "hout", .ty = par("HT") },
            .{ .name = "cw", .ty = fix(.float32) },
            .{ .name = "step", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "row", .ty = fix(.float32) },
            .{ .name = "part_val", .ty = fix(.float32) },
            .{ .name = "part_idx", .ty = fix(.int32) },
            .{ .name = "conf", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "HT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "TG", .kind = .ct_int, .ints = &.{256} },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "WRITE_ROW", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_markov_pick",
        .source = k.MARKOV_PICK_SOURCE,
        .inputs = &.{
            .{ .name = "part_val", .ty = fix(.float32) },
            .{ .name = "part_idx", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "pick", .ty = fix(.int32) }},
    },
    .{
        .name = "dsv41_markov_row_only",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_markov_row_only.metal") else "",
        .inputs = &.{
            .{ .name = "logits", .ty = fix(.float32) },
            .{ .name = "head", .ty = par("T") },
            .{ .name = "embed", .ty = par("T") },
            .{ .name = "prev", .ty = fix(.int32) },
            .{ .name = "hout", .ty = par("HT") },
            .{ .name = "cw", .ty = fix(.float32) },
            .{ .name = "step", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "row", .ty = fix(.float32) },
            .{ .name = "conf", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "HT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "TG", .kind = .ct_int, .ints = &.{256} },
            .{ .name = "R", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_markov_row_masked",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_markov_row_masked.metal") else "",
        .inputs = &.{
            .{ .name = "logits", .ty = fix(.float32) },
            .{ .name = "head", .ty = par("T") },
            .{ .name = "embed", .ty = par("T") },
            .{ .name = "prev", .ty = fix(.int32) },
            .{ .name = "hout", .ty = par("HT") },
            .{ .name = "cw", .ty = fix(.float32) },
            .{ .name = "step", .ty = fix(.int32) },
            .{ .name = "mask", .ty = fix(.bool_) },
        },
        .outputs = &.{
            .{ .name = "row", .ty = fix(.float32) },
            .{ .name = "conf", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "HT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "TG", .kind = .ct_int, .ints = &.{256} },
            .{ .name = "R", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_markov_row_batch",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_markov_row_batch.metal") else "",
        .inputs = &.{
            .{ .name = "logits", .ty = fix(.float32) },
            .{ .name = "head", .ty = par("T") },
            .{ .name = "embed", .ty = par("T") },
            .{ .name = "prevs", .ty = fix(.int32) },
            .{ .name = "hout", .ty = par("HT") },
            .{ .name = "cw", .ty = fix(.float32) },
            .{ .name = "rows", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "row", .ty = fix(.float32) },
            .{ .name = "part_val", .ty = fix(.float32) },
            .{ .name = "part_idx", .ty = fix(.int32) },
            .{ .name = "conf", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "HT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "TG", .kind = .ct_int, .ints = &.{256} },
            .{ .name = "M", .kind = .ct_int, .ints = &.{ 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "WRITE_ROW", .kind = .fc_int },
        },
        .fc_filter = markovRowBatchFcFilter,
    },
    .{
        .name = "dsv41_markov_pick_batch",
        .source = k.MARKOV_PICK_BATCH_SOURCE,
        .inputs = &.{
            .{ .name = "part_val", .ty = fix(.float32) },
            .{ .name = "part_idx", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "pick", .ty = fix(.int32) }},
    },
    .{
        .name = "dsv41_local_argmax_fast",
        .source = k.LOCAL_ARGMAX_FAST_SOURCE,
        .inputs = &.{
            .{ .name = "logits", .ty = fix(.float32) },
            .{ .name = "v_off", .ty = fix(.uint32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.uint32) }},
        .params = &.{
            .{ .name = "TG", .kind = .ct_int, .ints = &.{256} },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
        },
    },
    .{
        .name = "dsv41_local_argmax_masked",
        .source = k.LOCAL_ARGMAX_MASK_SOURCE,
        .inputs = &.{
            .{ .name = "logits", .ty = fix(.float32) },
            .{ .name = "v_off", .ty = fix(.uint32) },
            .{ .name = "mask", .ty = fix(.uint8) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.uint32) }},
        .params = &.{
            .{ .name = "TG", .kind = .ct_int, .ints = &.{256} },
            .{ .name = "BK", .kind = .ct_int, .ints = &.{32} },
        },
    },
    .{
        .name = "dsv41_markov_pack",
        .source = k.MARKOV_PACK_SOURCE,
        .inputs = &.{
            .{ .name = "part_val", .ty = fix(.float32) },
            .{ .name = "part_idx", .ty = fix(.int32) },
            .{ .name = "v_off", .ty = fix(.uint32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.uint32) }},
    },
    .{
        .name = "dsv41_markov_pack_batch",
        .source = if (custom.is_codegen) k.MARKOV_PACK_BATCH_SOURCE else "",
        .inputs = &.{
            .{ .name = "part_val", .ty = fix(.float32) },
            .{ .name = "part_idx", .ty = fix(.int32) },
            .{ .name = "v_off", .ty = fix(.uint32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.uint32) }},
    },
    .{
        .name = "dsv41_markov_global_pick",
        .source = k.MARKOV_GLOBAL_PICK_SOURCE,
        .inputs = &.{
            .{ .name = "gathered", .ty = fix(.uint32) },
        },
        .outputs = &.{.{ .name = "pick", .ty = fix(.int32) }},
    },
    .{
        .name = "dsv41_markov_global_pick_batch",
        .source = if (custom.is_codegen) k.MARKOV_GLOBAL_PICK_BATCH_SOURCE else "",
        .inputs = &.{
            .{ .name = "gathered", .ty = fix(.uint32) },
        },
        .outputs = &.{.{ .name = "pick", .ty = fix(.int32) }},
    },
    .{
        .name = "dsv41_global_pick_u32",
        .source = k.GLOBAL_PICK_U32_SOURCE,
        .inputs = &.{
            .{ .name = "gathered", .ty = fix(.uint32) },
        },
        .outputs = &.{.{ .name = "pick", .ty = fix(.uint32) }},
    },
    .{
        .name = "dsv41_block_max_pin",
        .source = k.BLOCK_MAX_PIN_SOURCE,
        .inputs = &.{
            .{ .name = "scores", .ty = fix(.float32) },
            .{ .name = "lens", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "blocks", .ty = fix(.float32) }},
    },
    .{
        .name = "dsv41_stitch_vocab",
        .source = k.STITCH_VOCAB_SOURCE,
        .inputs = &.{
            .{ .name = "gathered", .ty = par("T") },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f16_f32 },
            .{ .name = "HG", .kind = .fc_int },
            .{ .name = "SZ", .kind = .fc_int },
            .{ .name = "U4G", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_hc_stage_fast",
        .header = if (custom.is_codegen) DSV41_FC_HELPERS else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_hc_stage_fast.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "fn", .ty = fix(.float32) },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "cpre", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "h_out", .ty = par("T") },
            .{ .name = "z_part", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "RBLK", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
        },
        .fc_filter = hcStageFastFcFilter,
    },
    .{
        .name = "dsv41_hc_stage_fast_ex",
        .header = if (custom.is_codegen) DSV41_FC_HELPERS else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_hc_stage_fast_ex.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "y", .ty = par("T") },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
            .{ .name = "cpre", .ty = fix(.float32) },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "fn", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "h_out", .ty = par("T") },
            .{ .name = "z_part", .ty = fix(.float32) },
            .{ .name = "x1_out", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "RBLK", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
        },
        .fc_filter = hcStageFastFcFilter,
    },
    .{
        .name = "dsv41_hc_split_part",
        .source = if (custom.is_codegen) k.HC_SPLIT_PART_SOURCE else "",
        .inputs = &.{
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_hc_expand_v4",
        .header = if (custom.is_codegen) k.VEC_LOAD_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_hc_expand_v4.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "y", .ty = par("T") },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
        },
    },
    .{
        .name = "dsv41_hc_expand_v4_fp32",
        .header = if (custom.is_codegen) k.VEC_LOAD_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_hc_expand_v4_fp32.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "y", .ty = par("T") },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
        },
    },
    .{
        .name = "dsv41_seg_ffn_in_exp",
        .header = if (custom.is_codegen) k.SEG_FFN_IN_HEADER else "",
        .source = if (custom.is_codegen) k.SEG_FFN_IN_EXP_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "y", .ty = par("T") },
            .{ .name = "spre", .ty = fix(.float32) },
            .{ .name = "spost", .ty = fix(.float32) },
            .{ .name = "scomb", .ty = fix(.float32) },
            .{ .name = "fn", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "gate_w", .ty = par("T") },
            .{ .name = "bias", .ty = fix(.float32) },
            .{ .name = "scal", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "map", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "x1", .ty = par("T") },
            .{ .name = "h2", .ty = par("T") },
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
            .{ .name = "idx", .ty = fix(.uint32) },
            .{ .name = "wts", .ty = fix(.float32) },
            .{ .name = "local", .ty = fix(.int32) },
            .{ .name = "parts", .ty = fix(.float32) },
            .{ .name = "scores", .ty = fix(.float32) },
            .{ .name = "ctr", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "E", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
            .{ .name = "P", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "RG", .kind = .fc_int },
            .{ .name = "HAS_MAP", .kind = .fc_int },
        },
        .fc_filter = segFfnInFcFilter,
    },
    .{
        .name = "dsv41_seg_ffn_in_exp_r1",
        .header = if (custom.is_codegen) k.SEG_FFN_IN_HEADER else "",
        .source = if (custom.is_codegen) k.SEG_FFN_IN_EXP_R1_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "y", .ty = par("T") },
            .{ .name = "spre", .ty = fix(.float32) },
            .{ .name = "spost", .ty = fix(.float32) },
            .{ .name = "scomb", .ty = fix(.float32) },
            .{ .name = "fn", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "gate_w", .ty = par("T") },
            .{ .name = "bias", .ty = fix(.float32) },
            .{ .name = "scal", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "map", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "x1", .ty = par("T") },
            .{ .name = "h2", .ty = par("T") },
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
            .{ .name = "idx", .ty = fix(.uint32) },
            .{ .name = "wts", .ty = fix(.float32) },
            .{ .name = "local", .ty = fix(.int32) },
            .{ .name = "parts", .ty = fix(.float32) },
            .{ .name = "scores", .ty = fix(.float32) },
            .{ .name = "ctr", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "E", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
            .{ .name = "P", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "RG", .kind = .fc_int },
            .{ .name = "HAS_MAP", .kind = .fc_int },
        },
        .fc_filter = segFfnInR1FcFilter,
    },
    .{
        .name = "dsv41_seg_ffn_in_plain",
        .header = if (custom.is_codegen) k.SEG_FFN_IN_HEADER else "",
        .source = if (custom.is_codegen) k.SEG_FFN_IN_PLAIN_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "spre", .ty = fix(.float32) },
            .{ .name = "fn", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "gate_w", .ty = par("T") },
            .{ .name = "bias", .ty = fix(.float32) },
            .{ .name = "scal", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "map", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "h2", .ty = par("T") },
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
            .{ .name = "idx", .ty = fix(.uint32) },
            .{ .name = "wts", .ty = fix(.float32) },
            .{ .name = "local", .ty = fix(.int32) },
            .{ .name = "parts", .ty = fix(.float32) },
            .{ .name = "scores", .ty = fix(.float32) },
            .{ .name = "ctr", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "E", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
            .{ .name = "P", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "RG", .kind = .fc_int },
            .{ .name = "HAS_MAP", .kind = .fc_int },
        },
        .fc_filter = segFfnInFcFilter,
    },
    .{
        .name = "dsv41_seg_ffn_in_plain_r1",
        .header = if (custom.is_codegen) k.SEG_FFN_IN_HEADER else "",
        .source = if (custom.is_codegen) k.SEG_FFN_IN_PLAIN_R1_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "spre", .ty = fix(.float32) },
            .{ .name = "fn", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "gate_w", .ty = par("T") },
            .{ .name = "bias", .ty = fix(.float32) },
            .{ .name = "scal", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "map", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "h2", .ty = par("T") },
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
            .{ .name = "idx", .ty = fix(.uint32) },
            .{ .name = "wts", .ty = fix(.float32) },
            .{ .name = "local", .ty = fix(.int32) },
            .{ .name = "parts", .ty = fix(.float32) },
            .{ .name = "scores", .ty = fix(.float32) },
            .{ .name = "ctr", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "E", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
            .{ .name = "P", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "RG", .kind = .fc_int },
            .{ .name = "HAS_MAP", .kind = .fc_int },
        },
        .fc_filter = segFfnInR1FcFilter,
    },
    .{
        .name = "dsv41_seg_gate_route_split",
        .header = if (custom.is_codegen) k.SEG_FFN_IN_HEADER else "",
        .source = if (custom.is_codegen) k.SEG_GATE_ROUTE_SPLIT_SOURCE else "",
        .inputs = &.{
            .{ .name = "h2", .ty = par("T") },
            .{ .name = "gate_w", .ty = par("T") },
            .{ .name = "bias", .ty = fix(.float32) },
            .{ .name = "scal", .ty = fix(.float32) },
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "map", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
            .{ .name = "idx", .ty = fix(.uint32) },
            .{ .name = "wts", .ty = fix(.float32) },
            .{ .name = "local", .ty = fix(.int32) },
            .{ .name = "scores", .ty = fix(.float32) },
            .{ .name = "ctr", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "E", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "HAS_MAP", .kind = .fc_int },
        },
        .fc_filter = segGateRouteSplitFcFilter,
    },
    .{
        .name = "dsv41_seg_gate_route_split_r4",
        .header = if (custom.is_codegen) k.SEG_FFN_IN_HEADER else "",
        .source = if (custom.is_codegen) k.SEG_GATE_ROUTE_SPLIT_R4_SOURCE else "",
        .inputs = &.{
            .{ .name = "h2", .ty = par("T") },
            .{ .name = "gate_w", .ty = par("T") },
            .{ .name = "bias", .ty = fix(.float32) },
            .{ .name = "scal", .ty = fix(.float32) },
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "map", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
            .{ .name = "idx", .ty = fix(.uint32) },
            .{ .name = "wts", .ty = fix(.float32) },
            .{ .name = "local", .ty = fix(.int32) },
            .{ .name = "scores", .ty = fix(.float32) },
            .{ .name = "ctr", .ty = fix(.uint32) },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "E", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
            .{ .name = "NORM", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "HAS_MAP", .kind = .fc_int },
        },
        .fc_filter = segGateRouteSplitR4FcFilter,
    },
    .{
        .name = "dsv41_engram",
        .header = if (custom.is_codegen) k.VEC_LOAD_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_engram.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("OT") },
            .{ .name = "kv", .ty = par("KT") },
            .{ .name = "qk", .ty = fix(.float32) },
            .{ .name = "cst", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "KT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
        },
    },
    .{
        .name = "dsv41_engram_abl",
        .header = if (custom.is_codegen) k.VEC_LOAD_HEADER else "",
        .source = if (custom.is_codegen) k.ENGRAM_ABL_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("OT") },
            .{ .name = "kv", .ty = par("KT") },
            .{ .name = "qk", .ty = fix(.float32) },
            .{ .name = "cst", .ty = fix(.float32) },
            .{ .name = "dir", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "KT", .kind = .io_dtype, .dtypes = &bf_f32 },
        },
    },
    .{
        .name = "dsv41_abl_proj",
        .header = if (custom.is_codegen) k.VEC_LOAD_HEADER else "",
        .source = if (custom.is_codegen) k.ABL_PROJ_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("OT") },
            .{ .name = "dir", .ty = fix(.float32) },
            .{ .name = "cst", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &bf_f16_f32 },
        },
    },
    .{
        .name = "dsv41_engram_pack",
        .header = if (custom.is_codegen) k.VEC_LOAD_HEADER else "",
        .source = if (custom.is_codegen) moe.ENGRAM_PACK_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("OT") },
            .{ .name = "kv", .ty = par("KT") },
            .{ .name = "qk", .ty = fix(.float32) },
            .{ .name = "cst", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("KT") }},
        .params = &.{
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "KT", .kind = .ct_dtype, .dtypes = &bf_f32 },
        },
    },
    .{
        .name = "dsv41_engram_pack_abl",
        .header = if (custom.is_codegen) k.VEC_LOAD_HEADER else "",
        .source = if (custom.is_codegen) moe.ENGRAM_PACK_ABL_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("OT") },
            .{ .name = "kv", .ty = par("KT") },
            .{ .name = "qk", .ty = fix(.float32) },
            .{ .name = "cst", .ty = fix(.float32) },
            .{ .name = "dir", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("KT") }},
        .params = &.{
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "KT", .kind = .ct_dtype, .dtypes = &bf_f32 },
        },
    },
    .{
        .name = "dsv41_engram_apply_packed",
        .header = if (custom.is_codegen) k.VEC_LOAD_HEADER else "",
        .source = if (custom.is_codegen) moe.ENGRAM_APPLY_PACKED_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("OT") },
            .{ .name = "packed", .ty = par("KT") },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "KT", .kind = .ct_dtype, .dtypes = &bf_f32 },
        },
    },
    .{
        .name = "dsv41_engram_apply_packed_abl",
        .header = if (custom.is_codegen) k.VEC_LOAD_HEADER else "",
        .source = if (custom.is_codegen) moe.ENGRAM_APPLY_PACKED_ABL_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("OT") },
            .{ .name = "packed", .ty = par("KT") },
            .{ .name = "dir", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "KT", .kind = .ct_dtype, .dtypes = &bf_f32 },
        },
    },
    .{
        .name = "dsv41_hc_fn_split",
        .source = if (custom.is_codegen) k.HC_FN_SPLIT_SOURCE else "",
        .inputs = &.{
            .{ .name = "fn", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "fnp", .ty = fix(.float16) }},
        .params = &.{},
    },
    .{
        .name = "dsv41_hc_mix_collapse_nax",
        .nax = true,
        .header = if (custom.is_codegen) k.HC_PRE_NAX_HEADER else "",
        .source = if (custom.is_codegen) k.HC_MIX_COLLAPSE_NAX_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = fix(.bfloat16) },
            .{ .name = "fnp", .ty = fix(.float16) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "cpre", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "h_tmp", .ty = fix(.bfloat16) },
            .{ .name = "inv_h", .ty = fix(.float32) },
        },
        .params = &.{},
    },
    .{
        .name = "dsv41_hc_pre_all_nax",
        .nax = true,
        .header = if (custom.is_codegen) k.HC_PRE_NAX_HEADER else "",
        .source = if (custom.is_codegen) k.HC_PRE_ALL_NAX_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = fix(.bfloat16) },
            .{ .name = "fnp", .ty = fix(.float16) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "cpre", .ty = fix(.float32) },
            .{ .name = "w", .ty = fix(.bfloat16) },
        },
        .outputs = &.{
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "h_tmp", .ty = fix(.bfloat16) },
            .{ .name = "inv_h", .ty = fix(.float32) },
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
            .{ .name = "h_out", .ty = fix(.bfloat16) },
        },
        .params = &.{
            .{ .name = "ITERS", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_hc_expand_mix_collapse_nax",
        .nax = true,
        .header = if (custom.is_codegen) k.HC_PRE_NAX_HEADER else "",
        .source = if (custom.is_codegen) k.HC_EXPAND_MIX_COLLAPSE_NAX_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = fix(.bfloat16) },
            .{ .name = "y", .ty = fix(.bfloat16) },
            .{ .name = "spost", .ty = fix(.float32) },
            .{ .name = "scomb", .ty = fix(.float32) },
            .{ .name = "fnp", .ty = fix(.float16) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "cpre", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "h_tmp", .ty = fix(.bfloat16) },
            .{ .name = "inv_h", .ty = fix(.float32) },
            .{ .name = "x1_out", .ty = fix(.bfloat16) },
        },
        .params = &.{},
    },
    .{
        .name = "dsv41_hc_rms_split",
        .header = if (custom.is_codegen) k.VEC_LOAD_HEADER else "",
        .source = if (custom.is_codegen) k.HC_RMS_SPLIT_SOURCE else "",
        .inputs = &.{
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "h_tmp", .ty = fix(.bfloat16) },
            .{ .name = "inv_h", .ty = fix(.float32) },
            .{ .name = "w", .ty = fix(.bfloat16) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
            .{ .name = "h_out", .ty = fix(.bfloat16) },
        },
        .params = &.{
            .{ .name = "ITERS", .kind = .fc_int },
        },
    },

    // ── src/hc_kernels.zig & src/sparse_select.zig: DSv41-only kernels (7 SIMD + 2 NAX) ──
    .{
        .name = "sushi_hc_mix_nax",
        .nax = true,
        .header = metal_def.NAX_HEADER ++ hck.HC_HEADER,
        .source = hck.HC_MIX_NAX_SOURCE,
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "fn", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "z", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "NK", .kind = .fc_int },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "MIXN", .kind = .ct_int, .ints = &.{ 8, 12, 16, 24 } },
            .{ .name = "HC", .kind = .fc_int, .ints = &.{ 2, 4 } },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
        },
        .fc_filter = hcMixNaxFcFilter,
    },
    .{
        .name = "sushi_hc_stage",
        .header = if (custom.is_codegen) hck.HC_HEADER ++ "\n" ++ DSV41_FC_HELPERS else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/sushi_hc_stage.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "cpre", .ty = fix(.float32) },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "fn", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "h_out", .ty = par("T") },
            .{ .name = "z", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int, .ints = &.{ 2, 4 } },
            .{ .name = "ND", .kind = .fc_int },
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f16_f32 },
        },
        .fc_filter = hcStageFcFilter,
    },
    .{
        .name = "sushi_hc_stage_x",
        .header = if (custom.is_codegen) hck.HC_HEADER ++ "\n" ++ DSV41_FC_HELPERS else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/sushi_hc_stage_x.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "y", .ty = par("T") },
            .{ .name = "spost", .ty = fix(.float32) },
            .{ .name = "scomb", .ty = fix(.float32) },
            .{ .name = "cpre", .ty = fix(.float32) },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "fn", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "h_out", .ty = par("T") },
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "x1", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int, .ints = &.{ 2, 4 } },
            .{ .name = "ND", .kind = .fc_int },
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f16_f32 },
        },
        .fc_filter = hcStageFcFilter,
    },
    .{
        .name = "sushi_hc_stage_z",
        .header = if (custom.is_codegen) hck.HC_HEADER ++ "\n" ++ DSV41_FC_HELPERS else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/sushi_hc_stage_z.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "y", .ty = par("T") },
            .{ .name = "za", .ty = fix(.float32) },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "fn", .ty = fix(.float32) },
            .{ .name = "scale", .ty = fix(.float32) },
            .{ .name = "base", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "h_out", .ty = par("T") },
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "x1", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int, .ints = &.{ 2, 4 } },
            .{ .name = "ND", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f16_f32 },
        },
        .fc_filter = hcStageZFcFilter,
    },
    .{
        .name = "sushi_hc_split",
        .source = hck.HC_SPLIT_SOURCE,
        .inputs = &.{
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
        },
        .params = &.{
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_hc_norm",
        .header = if (custom.is_codegen) DSV41_FC_HELPERS else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/sushi_hc_norm.metal") else "",
        .inputs = &.{
            .{ .name = "z", .ty = fix(.float32) },
            .{ .name = "x", .ty = par("T") },
            .{ .name = "cpre", .ty = fix(.float32) },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "eps", .ty = fix(.float32) },
        },
        .outputs = &.{
            .{ .name = "pre", .ty = fix(.float32) },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
            .{ .name = "h_out", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "TG", .kind = .fc_int },
            .{ .name = "HC", .kind = .fc_int },
            .{ .name = "ITERS", .kind = .fc_int },
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f16_f32 },
        },
    },
    .{
        .name = "sushi_hc_expand",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/sushi_hc_expand.metal") else "",
        .inputs = &.{
            .{ .name = "x", .ty = par("T") },
            .{ .name = "y", .ty = par("T") },
            .{ .name = "post", .ty = fix(.float32) },
            .{ .name = "comb", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "HC", .kind = .ct_int, .ints = &.{4} },
            .{ .name = "COPY", .kind = .fc_int },
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f16_f32 },
        },
    },
    .{
        .name = "sushi_index_tile",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/sushi_index_tile.metal") else "",
        .inputs = &.{
            .{ .name = "q", .ty = par("T") },
            .{ .name = "keys", .ty = par("T") },
            .{ .name = "w", .ty = par("WDT") },
            .{ .name = "meta", .ty = fix(.int32) },
            .{ .name = "wsc", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "scores", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "IH", .kind = .fc_int },
            .{ .name = "IHD", .kind = .fc_int },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{ 32, 64 } },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &bf_f16_f32 },
            .{ .name = "WDT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
        },
        .filter = indexTileFilter,
        .fc_filter = indexTileFcFilter,
    },
    .{
        .name = "sushi_index_tile_nax",
        .nax = true,
        .header = if (custom.is_codegen) metal_def.NAX_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/sushi_index_tile_nax.metal") else "",
        .inputs = &.{
            .{ .name = "q", .ty = fix(.bfloat16) },
            .{ .name = "keys", .ty = fix(.bfloat16) },
            .{ .name = "w", .ty = par("WDT") },
            .{ .name = "meta", .ty = fix(.int32) },
            .{ .name = "wsc", .ty = fix(.float32) },
        },
        .outputs = &.{.{ .name = "scores", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "IT", .kind = .ct_int, .ints = &.{4} },
            .{ .name = "WDT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
        },
    },

    // ── dsv41_mla_joined.zig: zero-copy strided MLA decode + batched KV ring (4 SIMD + 2 NAX) ──
    .{
        .name = "dsv41_kv_row_ring_ip_batch",
        .header = if (custom.is_codegen) qat.QAT_HEADER ++ "\n" ++ DSV41_FC_HELPERS else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_kv_row_ring_ip_batch.metal") else "",
        .inputs = &.{
            .{ .name = "kx", .ty = par("T") },
            .{ .name = "w", .ty = par("T") },
            .{ .name = "freqs", .ty = fix(.float32) },
            .{ .name = "pos", .ty = fix(.int32) },
            .{ .name = "eps", .ty = fix(.float32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "r0", .ty = par("T") },
            .{ .name = "r1", .ty = par("T") },
            .{ .name = "r2", .ty = par("T") },
            .{ .name = "r3", .ty = par("T") },
            .{ .name = "r4", .ty = par("T") },
            .{ .name = "r5", .ty = par("T") },
            .{ .name = "r6", .ty = par("T") },
            .{ .name = "r7", .ty = par("T") },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_attn_decode_span",
        .header = if (custom.is_codegen) DSV41_HEADS_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_decode_span.metal") else "",
        .inputs = &attn_dec_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "QT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
        },
        .fc_filter = attnDecFcFilter,
    },
    .{
        .name = "dsv41_attn_decode_packed_span",
        .header = if (custom.is_codegen) DSV41_HEADS_FC_HEADER ++ "\n" ++ qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_decode_packed_span.metal") else "",
        .inputs = &attn_dec_packed_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "QT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnDecPackedFcFilter,
    },
    mergeSpanSpec(false),
    mergeSpanSpec(true),
    .{
        .name = "dsv41_attn_dec_nax_span",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_NAX_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_dec_nax_span.metal") else "",
        .inputs = &attn_dec_nax_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_nax_packed_span",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_NAX_EPI_FC_HEADER ++ "\n" ++ k.ATTN_NAX_FP4_PACK_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_DEC_NAX_PACKED_SPAN_U16_SOURCE ++ @embedFile("../kernels/dsv41/dsv41_attn_dec_nax_packed_span.metal") else "",
        .inputs = &attn_dec_nax_packed_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxPackedFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_nax_span_mq",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_NAX_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_dec_nax_span_mq.metal") else "",
        .inputs = &attn_dec_nax_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "QB", .kind = .ct_int, .ints = &.{2} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxMqFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_nax_packed_span_mq",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_NAX_EPI_FC_HEADER ++ "\n" ++ k.ATTN_NAX_FP4_PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_attn_dec_nax_packed_span_mq.metal") else "",
        .inputs = &attn_dec_nax_packed_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "QB", .kind = .ct_int, .ints = &.{2} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxPackedMqFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_smat_span",
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_SMAT_EPI_FC_HEADER else "",
        .source = if (custom.is_codegen) mj.ATTN_DEC_SMAT_SPAN_SOURCE else "",
        .inputs = &attn_dec_nax_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxFcFilter,
    },
    .{
        .name = "dsv41_attn_dec_smat_packed_span",
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_SMAT_EPI_FC_HEADER ++ "\n" ++ qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) mj.ATTN_DEC_SMAT_PACKED_SPAN_SOURCE else "",
        .inputs = &attn_dec_nax_packed_ins,
        .outputs = &.{.{ .name = "out", .ty = par("OT") }},
        .params = &.{
            .{ .name = "D", .kind = .fc_int, .ints = &.{ 256, 512 } },
            .{ .name = "HB", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "NSG", .kind = .ct_int, .ints = &.{8} },
            .{ .name = "KT", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "ST", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "RD", .kind = .fc_int },
            .{ .name = "QAT", .kind = .fc_int },
            .{ .name = "OG", .kind = .fc_int },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
        .fc_filter = attnDecNaxPackedFcFilter,
    },
    .{
        .name = "dsv41_topk_dedup",
        .source = if (custom.is_codegen) mj.TOPK_DEDUP_SOURCE else "",
        .inputs = &.{
            .{ .name = "topk", .ty = fix(.int32) },
            .{ .name = "meta", .ty = fix(.int32) },
        },
        .outputs = &.{
            .{ .name = "u_ids", .ty = fix(.int32) },
            .{ .name = "remap", .ty = fix(.int32) },
            .{ .name = "u_count", .ty = fix(.int32) },
        },
    },
    .{
        .name = "dsv41_unpack_picks_unique",
        .header = if (custom.is_codegen) qat.PACK_HEADER else "",
        .source = if (custom.is_codegen) @embedFile("../kernels/dsv41/dsv41_unpack_picks_unique.metal") else "",
        .inputs = &.{
            .{ .name = "codes", .ty = fix(.uint8) },
            .{ .name = "scales", .ty = fix(.uint8) },
            .{ .name = "u_ids", .ty = fix(.int32) },
            .{ .name = "u_count", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
    },
};

/// Microbench-only SIMD link helpers from `src/dsv41/ubench.zig` (excluded from shipping
/// `sushi.metallib`; stitched only into test/ubench metallibs when `include_test_kernels = true`).
pub const test_specs: []const KernelSpec = &.{
    .{
        .name = "dsv41_ubench_picks_link",
        .source = if (custom.is_codegen) ub.LINK_SOURCE else "",
        .inputs = &.{
            .{ .name = "topk", .ty = fix(.int32) },
            .{ .name = "rows", .ty = par("R") },
            .{ .name = "ids", .ty = fix(.int32) },
        },
        .outputs = &.{.{ .name = "out", .ty = fix(.int32) }},
        .params = &.{
            .{ .name = "R", .kind = .io_dtype, .dtypes = &bf_f32 },
        },
    },
    .{
        .name = "dsv41_ubench_fusion_link",
        .source = if (custom.is_codegen) ub.FUSION_LINK_SOURCE else "",
        .inputs = &.{
            .{ .name = "base", .ty = par("T") },
            .{ .name = "dep_a", .ty = par("DA") },
            .{ .name = "dep_b", .ty = par("DB") },
        },
        .outputs = &.{.{ .name = "out", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &bf_f32 },
            .{ .name = "DA", .kind = .io_dtype, .dtypes = &bf_f32 },
            .{ .name = "DB", .kind = .io_dtype, .dtypes = &bf_f32 },
            .{ .name = "N", .kind = .fc_int },
        },
    },
};
