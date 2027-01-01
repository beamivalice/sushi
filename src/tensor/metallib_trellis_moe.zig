//! EXL3 MoE utility and single-rate SIMD metallib compilation unit (`trellis_simd`):
//! non-codebook utilities (prepare/finish/mid/reduce/combine/sort/windows/fused prefill helpers)
//! and single-rate SIMD GEMMs / decode GEMVs / cooperative kernels.
const std = @import("std");
const custom = @import("metallib_custom.zig");
const common = @import("metallib_trellis_common.zig");
const trellis_mod = @import("sushi_trellis_sources");
const src_f16 = trellis_mod.kernels_source_f16;
const src_i8 = trellis_mod.kernels_source_i8;
const src_fused = trellis_mod.kernels_source_fused;
const rg_kernels = trellis_mod.rate_groups_kernels;
const project_rows = trellis_mod.project_rows_source;
const sorted_windows = trellis_mod.sorted_windows;
const coop_rows2 = trellis_mod.coop_rows2;
const shared_trellis = trellis_mod.shared_trellis;
const fuse = trellis_mod.fuse;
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

fn transformXLoadVec4Fc(a: std.mem.Allocator, base: []const u8) ![]u8 {
    const old =
        \\  if constexpr (sizeof(x[0]) == 2) {
        \\    auto x_val = x[0];
        \\    if constexpr (float(decltype(x_val)(1.00390625f)) == 1.0f) {
        \\      const ushort4 u = *(const device ushort4 *)((const device ushort *)x + xb);
        \\      x4 = as_type<float4>(uint4(u) << 16u);
        \\    } else {
        \\      x4 = float4(*(const device half4 *)(x + xb));
        \\    }
        \\  } else {
        \\    x4 = float4(*(const device float4 *)(x + xb));
        \\  }
    ;
    const new =
        \\  if (X_DT == SUSHI_DT_BF16) {
        \\    const ushort4 u = *(const device ushort4 *)((const device ushort *)x + xb);
        \\    x4 = as_type<float4>(uint4(u) << 16u);
        \\  } else if (X_DT == SUSHI_DT_F16) {
        \\    x4 = float4(*(const device half4 *)((const device half *)x + xb));
        \\  } else {
        \\    x4 = *(const device float4 *)((const device float *)x + xb);
        \\  }
    ;
    return common.replaceOnceAlloc(a, base, old, new);
}

fn srcXLoadVec4Fc(comptime raw: []const u8) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            return transformXLoadVec4Fc(a, raw);
        }
    }.f;
}

fn srcTokenPairUnsorted(a: std.mem.Allocator, _: usize) ![]const u8 {
    const u = try common.replaceOnceAlloc(a, src_f16.TOKEN_PAIR_PREPARE_MULTI_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;");
    return transformXLoadVec4Fc(a, u);
}

fn srcTokenPairUnsortedI8(a: std.mem.Allocator, _: usize) ![]const u8 {
    const u = try common.replaceOnceAlloc(a, src_i8.TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;");
    return transformI8PrepVec4Fc(a, u);
}

fn transformXLoadFc(a: std.mem.Allocator, base: []const u8, base_var: []const u8) ![]u8 {
    var s = try a.dupe(u8, base);
    for ([_][]const u8{ "", " + 32u", " + 64u", " + 96u" }) |off| {
        const old = try std.fmt.allocPrint(a, "float(x[{s} + lane{s}])", .{ base_var, off });
        const new = try std.fmt.allocPrint(a, "sushi_fc_ld(x, {s} + lane{s}, X_DT)", .{ base_var, off });
        s = try common.replaceOnceAlloc(a, s, old, new);
    }
    return s;
}

fn transformI8LoadFc(a: std.mem.Allocator, base: []const u8) ![]u8 {
    const old = comptime src_i8.i8Load4Block("x_pre");
    const new =
        \\  float x0, x1, x2, x3;
        \\  bool x_pre = false;
        \\  if (X_DT == SUSHI_DT_BF16) {
        \\    const device ushort *xp = (const device ushort *)x;
        \\    const uint u0 = xp[xb + lane];
        \\    const uint u1 = xp[xb + lane + 32u];
        \\    const uint u2 = xp[xb + lane + 64u];
        \\    const uint u3 = xp[xb + lane + 96u];
        \\    const uint a0 = u0 & 0x7FFFu, a1 = u1 & 0x7FFFu, a2 = u2 & 0x7FFFu, a3 = u3 & 0x7FFFu;
        \\    const uint max_ab = simd_max(max(max(a0, a1), max(a2, a3)));
        \\    x_pre = (max_ab > 0u) && (max_ab < 0x0E00u);
        \\    if (x_pre) {
        \\      x0 = (a0 == 0u) ? 0.0f : ((a0 < 0x0080u) ? (((u0 & 0x8000u) ? -1.0f : 1.0f) * float(a0) * 0x1.0p-69f) : as_type<float>((u0 + 0x2000u) << 16u));
        \\      x1 = (a1 == 0u) ? 0.0f : ((a1 < 0x0080u) ? (((u1 & 0x8000u) ? -1.0f : 1.0f) * float(a1) * 0x1.0p-69f) : as_type<float>((u1 + 0x2000u) << 16u));
        \\      x2 = (a2 == 0u) ? 0.0f : ((a2 < 0x0080u) ? (((u2 & 0x8000u) ? -1.0f : 1.0f) * float(a2) * 0x1.0p-69f) : as_type<float>((u2 + 0x2000u) << 16u));
        \\      x3 = (a3 == 0u) ? 0.0f : ((a3 < 0x0080u) ? (((u3 & 0x8000u) ? -1.0f : 1.0f) * float(a3) * 0x1.0p-69f) : as_type<float>((u3 + 0x2000u) << 16u));
        \\    } else {
        \\      x0 = sushi_fc_ld(x, xb + lane, X_DT); x1 = sushi_fc_ld(x, xb + lane + 32u, X_DT); x2 = sushi_fc_ld(x, xb + lane + 64u, X_DT); x3 = sushi_fc_ld(x, xb + lane + 96u, X_DT);
        \\    }
        \\  } else {
        \\    x0 = sushi_fc_ld(x, xb + lane, X_DT); x1 = sushi_fc_ld(x, xb + lane + 32u, X_DT); x2 = sushi_fc_ld(x, xb + lane + 64u, X_DT); x3 = sushi_fc_ld(x, xb + lane + 96u, X_DT);
        \\  }
    ;
    return common.replaceOnceAlloc(a, base, old, new);
}

fn srcXLoadFc(comptime raw: []const u8, comptime base_var: []const u8) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            return transformXLoadFc(a, raw, base_var);
        }
    }.f;
}

fn srcI8PrepFc(comptime raw: []const u8) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            return transformI8LoadFc(a, raw);
        }
    }.f;
}

fn transformI8PrepVec4Fc(a: std.mem.Allocator, base: []const u8) ![]u8 {
    const old =
        \\  if constexpr (sizeof(x[0]) == 2) {
        \\    auto x_val = x[0];
        \\    if constexpr (float(decltype(x_val)(1.00390625f)) == 1.0f) {
        \\      const ushort4 u = *(const device ushort4 *)((const device ushort *)x + xb);
        \\      const uint4 uu = uint4(u);
        \\      const uint4 a = uu & 0x7FFFu;
        \\      const uint max_ab = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
        \\      x_pre = (max_ab > 0u) && (max_ab < 0x0E00u);
        \\      if (x_pre) {
        \\        x4.x = (a.x == 0u) ? 0.0f : ((a.x < 0x0080u) ? (((uu.x & 0x8000u) ? -1.0f : 1.0f) * float(a.x) * 0x1.0p-69f) : as_type<float>((uu.x + 0x2000u) << 16u));
        \\        x4.y = (a.y == 0u) ? 0.0f : ((a.y < 0x0080u) ? (((uu.y & 0x8000u) ? -1.0f : 1.0f) * float(a.y) * 0x1.0p-69f) : as_type<float>((uu.y + 0x2000u) << 16u));
        \\        x4.z = (a.z == 0u) ? 0.0f : ((a.z < 0x0080u) ? (((uu.z & 0x8000u) ? -1.0f : 1.0f) * float(a.z) * 0x1.0p-69f) : as_type<float>((uu.z + 0x2000u) << 16u));
        \\        x4.w = (a.w == 0u) ? 0.0f : ((a.w < 0x0080u) ? (((uu.w & 0x8000u) ? -1.0f : 1.0f) * float(a.w) * 0x1.0p-69f) : as_type<float>((uu.w + 0x2000u) << 16u));
        \\      } else {
        \\        x4 = as_type<float4>(uu << 16u);
        \\      }
        \\    } else {
        \\      x4 = float4(*(const device half4 *)(x + xb));
        \\    }
        \\  } else {
        \\    x4 = float4(*(const device float4 *)(x + xb));
        \\  }
    ;
    const new =
        \\  if (X_DT == SUSHI_DT_BF16) {
        \\    const ushort4 u = *(const device ushort4 *)((const device ushort *)x + xb);
        \\    const uint4 uu = uint4(u);
        \\    const uint4 a = uu & 0x7FFFu;
        \\    const uint max_ab = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
        \\    x_pre = (max_ab > 0u) && (max_ab < 0x0E00u);
        \\    if (x_pre) {
        \\      x4.x = (a.x == 0u) ? 0.0f : ((a.x < 0x0080u) ? (((uu.x & 0x8000u) ? -1.0f : 1.0f) * float(a.x) * 0x1.0p-69f) : as_type<float>((uu.x + 0x2000u) << 16u));
        \\      x4.y = (a.y == 0u) ? 0.0f : ((a.y < 0x0080u) ? (((uu.y & 0x8000u) ? -1.0f : 1.0f) * float(a.y) * 0x1.0p-69f) : as_type<float>((uu.y + 0x2000u) << 16u));
        \\      x4.z = (a.z == 0u) ? 0.0f : ((a.z < 0x0080u) ? (((uu.z & 0x8000u) ? -1.0f : 1.0f) * float(a.z) * 0x1.0p-69f) : as_type<float>((uu.z + 0x2000u) << 16u));
        \\      x4.w = (a.w == 0u) ? 0.0f : ((a.w < 0x0080u) ? (((uu.w & 0x8000u) ? -1.0f : 1.0f) * float(a.w) * 0x1.0p-69f) : as_type<float>((uu.w + 0x2000u) << 16u));
        \\    } else {
        \\      x4 = as_type<float4>(uu << 16u);
        \\    }
        \\  } else if (X_DT == SUSHI_DT_F16) {
        \\    x4 = float4(*(const device half4 *)((const device half *)x + xb));
        \\  } else {
        \\    x4 = *(const device float4 *)((const device float *)x + xb);
        \\  }
    ;
    return common.replaceOnceAlloc(a, base, old, new);
}

// Lane maxima are absolute values. Their unsigned IEEE bits sort in magnitude
// order, with infinities and NaNs above all finite values. One reduction thus
// preserves the finite maximum and flags any invalid lane (zero inv, NaN scale).
fn foldPrepI8Max(a: std.mem.Allocator, body: []const u8, comptime prefix: []const u8, comptime magnitude: []const u8) ![]u8 {
    return common.replaceAllAlloc(
        a,
        body,
        "const bool " ++ prefix ++ "fin = (simd_sum(uint(!metal::isfinite(" ++ magnitude ++ "))) == 0u);\n" ++
            "  const float " ++ prefix ++ "m = simd_max(" ++ magnitude ++ ");",
        "const uint " ++ prefix ++ "bits = simd_max(as_type<uint>(" ++ magnitude ++ "));\n" ++
            "  const bool " ++ prefix ++ "fin = " ++ prefix ++ "bits < 0x7f800000u;\n" ++
            "  const float " ++ prefix ++ "m = as_type<float>(" ++ prefix ++ "bits);",
    );
}

fn srcPrepareH128I8(a: std.mem.Allocator, _: usize) ![]const u8 {
    const body = try transformI8PrepVec4Fc(a, src_i8.PREPARE_I8_SOURCE);
    return foldPrepI8Max(a, body, "o", "oa");
}

fn srcI8PrepVec4Fc(comptime raw: []const u8) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            return transformI8PrepVec4Fc(a, raw);
        }
    }.f;
}

fn srcFinishH128Fc(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try a.dupe(u8, src_f16.FINISH_SOURCE);
    s = try common.replaceOnceAlloc(a, s, "using Out4 = vec<OutT, 4>;\n", "");
    s = try common.replaceOnceAlloc(a, s, "  *(device Out4 *)(y + xb) = Out4((v * sc) * sh);",
        \\  const float4 out4 = (v * sc) * sh;
        \\  if (OutT_DT == SUSHI_DT_BF16) {
        \\    *(device bfloat4 *)((device bfloat *)y + xb) = bfloat4(out4);
        \\  } else if (OutT_DT == SUSHI_DT_F16) {
        \\    *(device half4 *)((device half *)y + xb) = half4(out4);
        \\  } else {
        \\    *(device float4 *)((device float *)y + xb) = out4;
        \\  }
    );
    return s;
}

fn srcTokenScatterFc(a: std.mem.Allocator, _: usize) ![]const u8 {
    return common.replaceOnceAlloc(a, src_f16.TOKEN_SCATTER_SOURCE, "y[(size_t)orig * (size_t)(DIM) + col] = x[(size_t)slot * (size_t)(DIM) + col];",
        \\if (X_DT == SUSHI_DT_F32) ((device uint *)y)[(size_t)orig * (size_t)(DIM) + col] = ((const device uint *)x)[(size_t)slot * (size_t)(DIM) + col];
        \\else ((device ushort *)y)[(size_t)orig * (size_t)(DIM) + col] = ((const device ushort *)x)[(size_t)slot * (size_t)(DIM) + col];
    );
}

fn srcSingleCleanXFc(comptime raw: []const u8) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const clean = try common.fcCleanSource(a, raw);
            const xfc = try transformXLoadFc(a, clean, "xr");
            return common.fcSingleRateNhw(a, xfc);
        }
    }.f;
}

const expand_inputs = [_]InputSlot{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("sc", common.fix(.float32)), common.inSlot("s_inner", common.par("SI")), common.inSlot("s_svh", common.fix(.float16)), common.inSlot("unit", common.fix(.float32)), common.inSlot("x1", common.par("XT")), common.inSlot("post", common.fix(.float32)), common.inSlot("comb", common.fix(.float32)) };
const expand_redo_inputs = expand_inputs ++ [_]InputSlot{ common.inSlot("part", common.fix(.float16)), common.inSlot("redo", common.fix(.int32)) };
const expand_params = [_]ParamSpec{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "ST", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "XT", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SI", .kind = .fc_io_dtype, .dtypes = &.{ .float16, .float32 } }, common.fcInt("ODIM"), common.fcInt("TOPK"), common.fcInt("S_DOWN_NSPLIT") };

const ReduceFcKind = enum {
    plain,
    shared,
    shared_expand,
    gated_shared,
    shared_trellis,
    fused_shared,
    fused_redo,
    fused_expand,
    fused_shared_lora,
    fused_expand_lora,
};

fn srcReduceFc(comptime raw: []const u8, comptime kind: ReduceFcKind) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            var s = try common.fcCleanSource(a, raw);
            switch (kind) {
                .plain => {
                    s = try common.replaceAllAlloc(a, s, "float(sc[row * uint(TOPK) + k])", "sushi_fc_ld(sc, row * uint(TOPK) + k, SC_DT)");
                    s = try common.replaceOnceAlloc(a, s, "y[yb + c] = T(a);", "sushi_fc_st(y, yb + c, a, T_DT);");
                    s = try common.replaceOnceAlloc(a, s,
                        \\  y[yb + lane] = T(a0);
                        \\  y[yb + lane + 32u] = T(a1);
                        \\  y[yb + lane + 64u] = T(a2);
                        \\  y[yb + lane + 96u] = T(a3);
                    ,
                        \\  sushi_fc_st(y, yb + lane, a0, T_DT);
                        \\  sushi_fc_st(y, yb + lane + 32u, a1, T_DT);
                        \\  sushi_fc_st(y, yb + lane + 64u, a2, T_DT);
                        \\  sushi_fc_st(y, yb + lane + 96u, a3, T_DT);
                    );
                },
                .shared => {
                    s = try common.replaceAllAlloc(a, s, "float(sc[row * uint(TOPK) + k])", "sushi_fc_ld(sc, row * uint(TOPK) + k, SC_DT)");
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "y[yb + c] = T(float(T(a)) + float(shared[yb + c]));",
                        "sushi_fc_st(y, yb + c, sushi_fc_round(a, T_DT) + sushi_fc_ld(shared, yb + c, SH_DT), T_DT);",
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\  y[yb + lane] = T(float(T(a0)) + float(shared[yb + lane]));
                        \\  y[yb + lane + 32u] = T(float(T(a1)) + float(shared[yb + lane + 32u]));
                        \\  y[yb + lane + 64u] = T(float(T(a2)) + float(shared[yb + lane + 64u]));
                        \\  y[yb + lane + 96u] = T(float(T(a3)) + float(shared[yb + lane + 96u]));
                    ,
                        \\  sushi_fc_st(y, yb + lane, sushi_fc_round(a0, T_DT) + sushi_fc_ld(shared, yb + lane, SH_DT), T_DT);
                        \\  sushi_fc_st(y, yb + lane + 32u, sushi_fc_round(a1, T_DT) + sushi_fc_ld(shared, yb + lane + 32u, SH_DT), T_DT);
                        \\  sushi_fc_st(y, yb + lane + 64u, sushi_fc_round(a2, T_DT) + sushi_fc_ld(shared, yb + lane + 64u, SH_DT), T_DT);
                        \\  sushi_fc_st(y, yb + lane + 96u, sushi_fc_round(a3, T_DT) + sushi_fc_ld(shared, yb + lane + 96u, SH_DT), T_DT);
                    );
                },
                .shared_expand => {
                    s = try common.replaceOnceAlloc(a, s, "const float shv = float(shared[yb + c]);", "const float shv = sushi_fc_ld(shared, yb + c, SH_DT);");
                    s = try common.replaceOnceAlloc(a, s, "float(x1[xo + j * uint(ODIM) + c])", "sushi_fc_ld(x1, xo + j * uint(ODIM) + c, XT_DT)");
                    s = try common.replaceOnceAlloc(a, s, "const float yv = float(XT(T(float(T(a)) + shv)));", "const float yv = sushi_fc_round(sushi_fc_round(sushi_fc_round(a, T_DT) + shv, T_DT), XT_DT);");
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "y[xo + k * uint(ODIM) + c] = XT(pv[k] * yv + ((p[0] + p[1]) + (p[2] + p[3])));",
                        "sushi_fc_st(y, xo + k * uint(ODIM) + c, pv[k] * yv + ((p[0] + p[1]) + (p[2] + p[3])), XT_DT);",
                    );
                    s = try common.replaceOnceAlloc(a, s, "float(x1[xo + j * uint(ODIM) + lane + 32u * u])", "sushi_fc_ld(x1, xo + j * uint(ODIM) + lane + 32u * u, XT_DT)");
                    s = try common.replaceOnceAlloc(a, s,
                        \\      float(XT(T(float(T(a0)) + float(shared[yb + lane])))),
                        \\      float(XT(T(float(T(a1)) + float(shared[yb + lane + 32u])))),
                        \\      float(XT(T(float(T(a2)) + float(shared[yb + lane + 64u])))),
                        \\      float(XT(T(float(T(a3)) + float(shared[yb + lane + 96u])))),
                    ,
                        \\      sushi_fc_round(sushi_fc_round(sushi_fc_round(a0, T_DT) + sushi_fc_ld(shared, yb + lane, SH_DT), T_DT), XT_DT),
                        \\      sushi_fc_round(sushi_fc_round(sushi_fc_round(a1, T_DT) + sushi_fc_ld(shared, yb + lane + 32u, SH_DT), T_DT), XT_DT),
                        \\      sushi_fc_round(sushi_fc_round(sushi_fc_round(a2, T_DT) + sushi_fc_ld(shared, yb + lane + 64u, SH_DT), T_DT), XT_DT),
                        \\      sushi_fc_round(sushi_fc_round(sushi_fc_round(a3, T_DT) + sushi_fc_ld(shared, yb + lane + 96u, SH_DT), T_DT), XT_DT),
                    );
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "y[xo + k * uint(ODIM) + lane + 32u * u] = XT(pv[k] * yv[u] + ((p[0] + p[1]) + (p[2] + p[3])));",
                        "sushi_fc_st(y, xo + k * uint(ODIM) + lane + 32u * u, pv[k] * yv[u] + ((p[0] + p[1]) + (p[2] + p[3])), XT_DT);",
                    );
                },
                .gated_shared, .shared_trellis => {
                    s = try common.replaceAllAlloc(a, s, "float(sc[row * uint(TOPK) + k])", "sushi_fc_ld(sc, row * uint(TOPK) + k, SC_DT)");
                    const gate_old =
                        \\const T lg = gate[row];
                        \\    const T ex = T(metal::precise::exp(float(metal::abs(lg))));
                        \\    const T rc = T(1.0f / float(T(1.0f + float(ex))));
                        \\    const float sig = float(lg < T(0.0f) ? rc : T(1.0f - float(rc)));
                    ;
                    const gate_new =
                        \\const float lg = sushi_fc_ld(gate, row, T_DT);
                        \\    const float ex = sushi_fc_round(metal::precise::exp(metal::abs(lg)), T_DT);
                        \\    const float rc = sushi_fc_round(1.0f / sushi_fc_round(1.0f + ex, T_DT), T_DT);
                        \\    const float sig = (lg < 0.0f) ? rc : sushi_fc_round(1.0f - rc, T_DT);
                    ;
                    s = try common.replaceOnceAlloc(a, s, gate_old, gate_new);
                    const gate2_old =
                        \\const T lg = gate[row];
                        \\  const T ex = T(metal::precise::exp(float(metal::abs(lg))));
                        \\  const T rc = T(1.0f / float(T(1.0f + float(ex))));
                        \\  const float sig = float(lg < T(0.0f) ? rc : T(1.0f - float(rc)));
                    ;
                    const gate2_new =
                        \\const float lg = sushi_fc_ld(gate, row, T_DT);
                        \\  const float ex = sushi_fc_round(metal::precise::exp(metal::abs(lg)), T_DT);
                        \\  const float rc = sushi_fc_round(1.0f / sushi_fc_round(1.0f + ex, T_DT), T_DT);
                        \\  const float sig = (lg < 0.0f) ? rc : sushi_fc_round(1.0f - rc, T_DT);
                    ;
                    s = try common.replaceOnceAlloc(a, s, gate2_old, gate2_new);
                    if (kind == .gated_shared) {
                        s = try common.replaceOnceAlloc(
                            a,
                            s,
                            "y[yb + c] = T(float(T(a)) + float(T(sig * float(shared[yb + c]))));",
                            "if (T_DT == SUSHI_DT_F32) ((device float *)y)[yb + c] = a + sig * ((const device float *)shared)[yb + c]; else sushi_fc_st(y, yb + c, sushi_fc_round(a, T_DT) + sushi_fc_round(sig * sushi_fc_ld(shared, yb + c, T_DT), T_DT), T_DT);",
                        );
                        s = try common.replaceOnceAlloc(a, s,
                            \\  y[yb + lane] = T(float(T(a0)) + float(T(sig * float(shared[yb + lane]))));
                            \\  y[yb + lane + 32u] = T(float(T(a1)) + float(T(sig * float(shared[yb + lane + 32u]))));
                            \\  y[yb + lane + 64u] = T(float(T(a2)) + float(T(sig * float(shared[yb + lane + 64u]))));
                            \\  y[yb + lane + 96u] = T(float(T(a3)) + float(T(sig * float(shared[yb + lane + 96u]))));
                        ,
                            \\  if (T_DT == SUSHI_DT_F32) {
                            \\    ((device float *)y)[yb + lane] = a0 + sig * ((const device float *)shared)[yb + lane];
                            \\    ((device float *)y)[yb + lane + 32u] = a1 + sig * ((const device float *)shared)[yb + lane + 32u];
                            \\    ((device float *)y)[yb + lane + 64u] = a2 + sig * ((const device float *)shared)[yb + lane + 64u];
                            \\    ((device float *)y)[yb + lane + 96u] = a3 + sig * ((const device float *)shared)[yb + lane + 96u];
                            \\  } else {
                            \\    sushi_fc_st(y, yb + lane, sushi_fc_round(a0, T_DT) + sushi_fc_round(sig * sushi_fc_ld(shared, yb + lane, T_DT), T_DT), T_DT);
                            \\    sushi_fc_st(y, yb + lane + 32u, sushi_fc_round(a1, T_DT) + sushi_fc_round(sig * sushi_fc_ld(shared, yb + lane + 32u, T_DT), T_DT), T_DT);
                            \\    sushi_fc_st(y, yb + lane + 64u, sushi_fc_round(a2, T_DT) + sushi_fc_round(sig * sushi_fc_ld(shared, yb + lane + 64u, T_DT), T_DT), T_DT);
                            \\    sushi_fc_st(y, yb + lane + 96u, sushi_fc_round(a3, T_DT) + sushi_fc_round(sig * sushi_fc_ld(shared, yb + lane + 96u, T_DT), T_DT), T_DT);
                            \\  }
                        );
                    } else {
                        s = try common.replaceOnceAlloc(a, s, "threadgroup T shv[128];", "threadgroup float shv[128];");
                        s = try common.replaceOnceAlloc(a, s,
                            \\  shv[lane] = T(sv.x * psc * float(ssvh[base + lane]));
                            \\  shv[lane + 32u] = T(sv.y * psc * float(ssvh[base + lane + 32u]));
                            \\  shv[lane + 64u] = T(sv.z * psc * float(ssvh[base + lane + 64u]));
                            \\  shv[lane + 96u] = T(sv.w * psc * float(ssvh[base + lane + 96u]));
                        ,
                            \\  shv[lane] = sushi_fc_round(sv.x * psc * float(ssvh[base + lane]), T_DT);
                            \\  shv[lane + 32u] = sushi_fc_round(sv.y * psc * float(ssvh[base + lane + 32u]), T_DT);
                            \\  shv[lane + 64u] = sushi_fc_round(sv.z * psc * float(ssvh[base + lane + 64u]), T_DT);
                            \\  shv[lane + 96u] = sushi_fc_round(sv.w * psc * float(ssvh[base + lane + 96u]), T_DT);
                        );
                        s = try common.replaceOnceAlloc(
                            a,
                            s,
                            "y[yb + c] = T(float(T(a)) + float(T(sig * float(shv[c]))));",
                            "if (T_DT == SUSHI_DT_F32) ((device float *)y)[yb + c] = a + sig * shv[c]; else sushi_fc_st(y, yb + c, sushi_fc_round(a, T_DT) + sushi_fc_round(sig * shv[c], T_DT), T_DT);",
                        );
                        s = try common.replaceOnceAlloc(a, s,
                            \\  y[yb + lane] = T(float(T(a0)) + float(T(sig * float(shv[lane]))));
                            \\  y[yb + lane + 32u] = T(float(T(a1)) + float(T(sig * float(shv[lane + 32u]))));
                            \\  y[yb + lane + 64u] = T(float(T(a2)) + float(T(sig * float(shv[lane + 64u]))));
                            \\  y[yb + lane + 96u] = T(float(T(a3)) + float(T(sig * float(shv[lane + 96u]))));
                        ,
                            \\  if (T_DT == SUSHI_DT_F32) {
                            \\    ((device float *)y)[yb + lane] = a0 + sig * shv[lane];
                            \\    ((device float *)y)[yb + lane + 32u] = a1 + sig * shv[lane + 32u];
                            \\    ((device float *)y)[yb + lane + 64u] = a2 + sig * shv[lane + 64u];
                            \\    ((device float *)y)[yb + lane + 96u] = a3 + sig * shv[lane + 96u];
                            \\  } else {
                            \\    sushi_fc_st(y, yb + lane, sushi_fc_round(a0, T_DT) + sushi_fc_round(sig * shv[lane], T_DT), T_DT);
                            \\    sushi_fc_st(y, yb + lane + 32u, sushi_fc_round(a1, T_DT) + sushi_fc_round(sig * shv[lane + 32u], T_DT), T_DT);
                            \\    sushi_fc_st(y, yb + lane + 64u, sushi_fc_round(a2, T_DT) + sushi_fc_round(sig * shv[lane + 64u], T_DT), T_DT);
                            \\    sushi_fc_st(y, yb + lane + 96u, sushi_fc_round(a3, T_DT) + sushi_fc_round(sig * shv[lane + 96u], T_DT), T_DT);
                            \\  }
                        );
                    }
                },
                .fused_shared => {
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "v += float4(float(s_inner[xbs]), float(s_inner[xbs + 1u]), float(s_inner[xbs + 2u]), float(s_inner[xbs + 3u]));",
                        "v += (SI_DT == SUSHI_DT_F32) ? *(const device float4 *)(((const device float *)s_inner) + xbs) : float4(*(const device half4 *)(((const device half *)s_inner) + xbs));",
                    );
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "y[(size_t)row * uint(ODIM) + base + col] = OutT(float(T(routed)) + float(ST(shared)));",
                        "sushi_fc_st(y, (size_t)row * uint(ODIM) + base + col, sushi_fc_round(routed, T_DT) + float(ST(shared)), OutT_DT);",
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\  y[yb + lane] = OutT(float(T(a0)) + float(ST(b0)));
                        \\  y[yb + lane + 32u] = OutT(float(T(a1)) + float(ST(b1)));
                        \\  y[yb + lane + 64u] = OutT(float(T(a2)) + float(ST(b2)));
                        \\  y[yb + lane + 96u] = OutT(float(T(a3)) + float(ST(b3)));
                    ,
                        \\  sushi_fc_st(y, yb + lane, sushi_fc_round(a0, T_DT) + float(ST(b0)), OutT_DT);
                        \\  sushi_fc_st(y, yb + lane + 32u, sushi_fc_round(a1, T_DT) + float(ST(b1)), OutT_DT);
                        \\  sushi_fc_st(y, yb + lane + 64u, sushi_fc_round(a2, T_DT) + float(ST(b2)), OutT_DT);
                        \\  sushi_fc_st(y, yb + lane + 96u, sushi_fc_round(a3, T_DT) + float(ST(b3)), OutT_DT);
                    );
                },
                .fused_redo => {
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "v += float4(float(s_inner[xbs + lane]), float(s_inner[xbs + lane + 32u]), float(s_inner[xbs + lane + 64u]), float(s_inner[xbs + lane + 96u]));",
                        "v += float4(sushi_fc_ld(s_inner, xbs + lane, SI_DT), sushi_fc_ld(s_inner, xbs + lane + 32u, SI_DT), sushi_fc_ld(s_inner, xbs + lane + 64u, SI_DT), sushi_fc_ld(s_inner, xbs + lane + 96u, SI_DT));",
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\  y[yb + lane] = OutT(float(T(a0)) + float(ST(b0)));
                        \\  y[yb + lane + 32u] = OutT(float(T(a1)) + float(ST(b1)));
                        \\  y[yb + lane + 64u] = OutT(float(T(a2)) + float(ST(b2)));
                        \\  y[yb + lane + 96u] = OutT(float(T(a3)) + float(ST(b3)));
                    ,
                        \\  sushi_fc_st(y, yb + lane, sushi_fc_round(a0, T_DT) + float(ST(b0)), OutT_DT);
                        \\  sushi_fc_st(y, yb + lane + 32u, sushi_fc_round(a1, T_DT) + float(ST(b1)), OutT_DT);
                        \\  sushi_fc_st(y, yb + lane + 64u, sushi_fc_round(a2, T_DT) + float(ST(b2)), OutT_DT);
                        \\  sushi_fc_st(y, yb + lane + 96u, sushi_fc_round(a3, T_DT) + float(ST(b3)), OutT_DT);
                    );
                },
                .fused_expand => {
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "v += float4(float(s_inner[xbs]), float(s_inner[xbs + 1u]), float(s_inner[xbs + 2u]), float(s_inner[xbs + 3u]));",
                        "v += sushi_fc_ld4(s_inner, xbs, SI_DT);",
                    );
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "float(XT(T(float(T(a[i])) + float(ST(b[i])))))",
                        "sushi_fc_round(sushi_fc_round(sushi_fc_round(a[i], T_DT) + float(ST(b[i])), T_DT), XT_DT)",
                    );
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "float4(*(const device vec<XT, 4> *)(x1 + xo + j * uint(ODIM)))",
                        "sushi_fc_ld4(x1, xo + j * uint(ODIM), XT_DT)",
                    );
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "*(device vec<XT, 4> *)(y + xo + k * uint(ODIM)) = vec<XT, 4>(pv[k] * yv + mix);",
                        "sushi_fc_st4(y, xo + k * uint(ODIM), pv[k] * yv + mix, XT_DT);",
                    );
                },
                .fused_shared_lora => {
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "y[(size_t)row * uint(ODIM) + base + col] = OutT(float(T(routed)) + float(ST(shared)));",
                        "sushi_fc_st(y, (size_t)row * uint(ODIM) + base + col, float(T(routed)) + float(ST(shared)), OutT_DT);",
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\  y[yb + lane] = OutT(float(T(a0)) + float(ST(b0)));
                        \\  y[yb + lane + 32u] = OutT(float(T(a1)) + float(ST(b1)));
                        \\  y[yb + lane + 64u] = OutT(float(T(a2)) + float(ST(b2)));
                        \\  y[yb + lane + 96u] = OutT(float(T(a3)) + float(ST(b3)));
                    ,
                        \\  sushi_fc_st(y, yb + lane, float(T(a0)) + float(ST(b0)), OutT_DT);
                        \\  sushi_fc_st(y, yb + lane + 32u, float(T(a1)) + float(ST(b1)), OutT_DT);
                        \\  sushi_fc_st(y, yb + lane + 64u, float(T(a2)) + float(ST(b2)), OutT_DT);
                        \\  sushi_fc_st(y, yb + lane + 96u, float(T(a3)) + float(ST(b3)), OutT_DT);
                    );
                },
                .fused_expand_lora => {
                    s = try common.replaceOnceAlloc(a, s, "float(x1[pxo + j * uint(ODIM) + lane + 32u * u])", "sushi_fc_ld(x1, pxo + j * uint(ODIM) + lane + 32u * u, XT_DT)");
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "const float yv[4] = {float(XT(T(float(T(a0)) + float(ST(b0))))), float(XT(T(float(T(a1)) + float(ST(b1))))), float(XT(T(float(T(a2)) + float(ST(b2))))), float(XT(T(float(T(a3)) + float(ST(b3)))))};",
                        "const float yv[4] = {sushi_fc_round(float(T(float(T(a0)) + float(ST(b0)))), XT_DT), sushi_fc_round(float(T(float(T(a1)) + float(ST(b1)))), XT_DT), sushi_fc_round(float(T(float(T(a2)) + float(ST(b2)))), XT_DT), sushi_fc_round(float(T(float(T(a3)) + float(ST(b3)))), XT_DT)};",
                    );
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "y[xo + k * uint(ODIM) + lane + 32u * u] = XT(ppost[k] * yv[u] + ((p[0] + p[1]) + (p[2] + p[3])));",
                        "sushi_fc_st(y, xo + k * uint(ODIM) + lane + 32u * u, ppost[k] * yv[u] + ((p[0] + p[1]) + (p[2] + p[3])), XT_DT);",
                    );
                },
            }
            return s;
        }
    }.f;
}

fn srcCombine(a: std.mem.Allocator, chained: usize) ![]const u8 {
    return rg_kernels.combineSource(a, rg_kernels.COMBINE_PLANES, chained != 0);
}

fn srcFzPrefillPrepWith(a: std.mem.Allocator, body_a: []const u8, body_b: []const u8, outs_a: []const [*:0]const u8, outs_b: []const [*:0]const u8) ![]const u8 {
    const a_part: fuse.SourcePart = .{
        .ints = &.{ .{ .name = "IDIM", .value = 0 }, .{ .name = "TOPK", .value = 0 } },
        .body = body_a,
        .ins = &.{ "x", "suhg", "suhu", "slots", "order" },
        .outs = outs_a,
    };
    const b_part: fuse.SourcePart = .{
        .ints = &.{ .{ .name = "IDIM", .value = 0 }, .{ .name = "TOPK", .value = 0 } },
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
    var body = try srcFzPrefillPrepWith(a, rg_kernels.PREFILL_PAIR_PREP_I8_SOURCE, rg_kernels.SHARED_PREFILL_PREP_I8_SOURCE, &.{ "yg", "yg_s", "yu", "yu_s" }, &.{ "yg", "yg_s", "yu", "yu_s" });
    body = try rg_kernels.wrapFzPrefillPrepI8Tg(a, body);
    body = try foldPrepI8Max(a, body, "", "ga");
    body = try foldPrepI8Max(a, body, "g", "ga");
    return foldPrepI8Max(a, body, "u", "ua");
}

fn srcFzPrefillPrepSharedI8(a: std.mem.Allocator, _: usize) ![]const u8 {
    const body = try srcFzPrefillPrepWith(a, rg_kernels.PREFILL_PAIR_PREP_SOURCE, rg_kernels.SHARED_PREFILL_PREP_I8_SOURCE, &.{ "yg", "yu" }, &.{ "yg", "yg_s", "yu", "yu_s" });
    return rg_kernels.wrapFzPrefillPrepI8Tg(a, body);
}

fn srcFzPrefillMidWith(a: std.mem.Allocator, raw_a: []const u8, raw_b: []const u8, outs_a: []const [*:0]const u8, outs_b: []const [*:0]const u8) ![]const u8 {
    const a_body = try common.fcCleanSource(a, raw_a);
    const b_body = try common.fcCleanSource(a, raw_b);
    const a_part: fuse.SourcePart = .{
        .ints = &.{ .{ .name = "ODIM", .value = 0 }, .{ .name = "CLAMP_LIMIT", .value = 0 } },
        .body = a_body,
        .ins = &rg_kernels.MID_PLANES_INS,
        .outs = outs_a,
    };
    const b_part: fuse.SourcePart = .{
        .ints = &.{ .{ .name = "ODIM", .value = 0 }, .{ .name = "CLAMP_LIMIT", .value = 0 } },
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
    // Clamped middle down allows IDIM up to `tg_caps.clamped_mid_prepared` (`expert_trellis_kernels.zig`).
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
        .name = "sushi_trellis_prepare_h128",
        .source_fn = srcXLoadFc(src_f16.PREPARE_SOURCE, "xb"),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suh", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{common.outSlot("y", common.fix(.float16))},
        .params = &.{ .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM") },
    },
    .{
        .name = "sushi_trellis_prepare_h128_i8",
        .source_fn = custom.codegenFn(srcPrepareH128I8),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suh", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{ common.outSlot("y", common.fix(.int8)), common.outSlot("scales", common.fix(.float32)) },
        .params = &.{ .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM") },
    },
    .{
        .name = "sushi_trellis_finish_h128",
        .source_fn = custom.codegenFn(srcFinishH128Fc),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats }, common.fcInt("ODIM") },
    },
    // 2. SwiGLU mid + decode mid + rg_mid + down_lane_prepare
    .{
        .name = "sushi_trellis_mid_swiglu",
        .source_fn = common.srcClean(src_f16.foldResidentMid(src_f16.MID_MULTI_SOURCE)),
        .inputs = &.{ common.inSlot("ig", common.fix(.float16)), common.inSlot("iu", common.fix(.float16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{common.outSlot("yd", common.fix(.float16))},
        .params = &.{ common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT"), common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) },
    },
    .{
        .name = "sushi_trellis_mid_swiglu_i8",
        .source_fn = common.srcClean(src_f16.foldResidentMid(src_i8.MID_MULTI_I8_SOURCE)),
        .inputs = &.{ common.inSlot("ig", common.fix(.float16)), common.inSlot("iu", common.fix(.float16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{ common.outSlot("yd", common.fix(.int8)), common.outSlot("yd_s", common.fix(.float32)) },
        .params = &.{ common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT"), common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) },
    },
    .{
        .name = "sushi_trellis_decode_mid",
        .source_fn = common.srcClean(src_fused.DECODE_MID_SOURCE),
        .inputs = &.{ common.inSlot("ig", common.fix(.float32)), common.inSlot("iu", common.fix(.float32)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{common.outSlot("prepared", common.fix(.float16))},
        .params = &.{ common.fcInt("IDIM"), common.fcInt("NSPLIT") },
    },
    .{
        .name = "sushi_trellis_rg_mid",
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
        .name = "sushi_trellis_down_reduce",
        .source_fn = srcReduceFc(src_f16.REDUCE_SOURCE, .plain),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_trellis_down_reduce_shared",
        .source_fn = srcReduceFc(src_f16.REDUCE_SHARED_SOURCE, .shared),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")), common.inSlot("shared", common.par("SH")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.floats }, .{ .name = "SH", .kind = .fc_io_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_trellis_down_reduce_shared_redo",
        .source_fn = srcReduceFc(src_f16.REDUCE_SHARED_REDO_SOURCE, .shared),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("part", common.fix(.float16)), common.inSlot("redo", common.fix(.int32)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")), common.inSlot("shared", common.par("SH")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.floats }, .{ .name = "SH", .kind = .fc_io_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_trellis_down_reduce_shared_lead",
        .source_fn = srcReduceFc(src_f16.REDUCE_SHARED_SOURCE, .shared),
        .inputs = &.{ common.inSlot("shared", common.par("SH")), common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.floats }, .{ .name = "SH", .kind = .fc_io_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_trellis_down_reduce_shared_expand",
        .source_fn = srcReduceFc(src_f16.REDUCE_SHARED_EXPAND_SOURCE, .shared_expand),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.fix(.float32)), common.inSlot("shared", common.par("SH")), common.inSlot("x1", common.par("XT")), common.inSlot("post", common.fix(.float32)), common.inSlot("comb", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "XT", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SH", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_trellis_down_reduce_shared_expand_fp32",
        .source_fn = srcReduceFc(src_f16.REDUCE_SHARED_EXPAND_FP32_SOURCE, .shared_expand),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.fix(.float32)), common.inSlot("shared", common.par("SH")), common.inSlot("x1", common.par("XT")), common.inSlot("post", common.fix(.float32)), common.inSlot("comb", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "XT", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SH", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_trellis_down_reduce_gated_shared",
        .source_fn = srcReduceFc(src_f16.REDUCE_GATED_SHARED_SOURCE, .gated_shared),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")), common.inSlot("shared", common.par("T")), common.inSlot("gate", common.par("T")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_trellis_sorted_inverse_reduce",
        .source_fn = srcReduceFc(sorted_windows.SORTED_INVERSE_SOURCE, .plain),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("inverse", common.fix(.uint32)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_trellis_sorted_inverse_reduce_shared",
        .source_fn = srcReduceFc(sorted_windows.SORTED_INVERSE_SHARED_SOURCE, .shared),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("inverse", common.fix(.uint32)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.par("SC")), common.inSlot("shared", common.par("SH")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.floats }, .{ .name = "SH", .kind = .fc_io_dtype, .dtypes = &common.floats }, .{ .name = "SC", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_trellis_sorted_inverse_reduce_shared_expand",
        .source_fn = srcReduceFc(sorted_windows.SORTED_INVERSE_SHARED_EXPAND_SOURCE, .shared_expand),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("inverse", common.fix(.uint32)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.fix(.float32)), common.inSlot("shared", common.par("SH")), common.inSlot("x1", common.par("XT")), common.inSlot("post", common.fix(.float32)), common.inSlot("comb", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "XT", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SH", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_trellis_sorted_inverse_reduce_shared_expand_fp32",
        .source_fn = srcReduceFc(sorted_windows.SORTED_INVERSE_SHARED_EXPAND_FP32_SOURCE, .shared_expand),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("inverse", common.fix(.uint32)), common.inSlot("svh", common.fix(.float16)), common.idxSlot("slots"), common.inSlot("sc", common.fix(.float32)), common.inSlot("shared", common.par("SH")), common.inSlot("x1", common.par("XT")), common.inSlot("post", common.fix(.float32)), common.inSlot("comb", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "XT", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SH", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_trellis_down_reduce_shared_trellis",
        .header = project_rows.ROWS_HELPERS,
        .source_fn = srcReduceFc(shared_trellis.REDUCE_SOURCE, .shared_trellis),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("sc", common.par("SC")), common.inSlot("spart", common.fix(.float32)), common.inSlot("ssvh", common.fix(.float16)), common.inSlot("gate", common.par("T")) },
        .outputs = &.{common.outSlot("y", common.par("T"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SC", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("TOPK"), common.fcInt("SNSPLIT") },
        .fc_filter = common.capTopk,
    },
    .{
        .name = "sushi_trellis_down_reduce_fused_shared",
        .source_fn = srcReduceFc(rg_kernels.REDUCE_FUSED_SOURCE, .fused_shared),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("sc", common.fix(.float32)), common.inSlot("s_inner", common.par("SI")), common.inSlot("s_svh", common.fix(.float16)), common.inSlot("unit", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.floats }, .{ .name = "ST", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats }, .{ .name = "SI", .kind = .fc_io_dtype, .dtypes = &.{ .float16, .float32 } }, common.fcInt("ODIM"), common.fcInt("TOPK"), common.fcInt("S_DOWN_NSPLIT") },
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_trellis_down_reduce_fused_shared_redo",
        .source_fn = srcReduceFc(rg_kernels.REDUCE_FUSED_REDO_SOURCE, .fused_redo),
        .inputs = &.{ common.inSlot("inner", common.fix(.float16)), common.inSlot("part", common.fix(.float16)), common.inSlot("redo", common.fix(.int32)), common.inSlot("svh", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)), common.inSlot("sc", common.fix(.float32)), common.inSlot("s_inner", common.par("SI")), common.inSlot("s_svh", common.fix(.float16)), common.inSlot("unit", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "T", .kind = .fc_dtype, .dtypes = &common.floats }, .{ .name = "ST", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats }, .{ .name = "SI", .kind = .fc_io_dtype, .dtypes = &.{ .float16, .float32 } }, common.fcInt("ODIM"), common.fcInt("TOPK"), common.fcInt("S_DOWN_NSPLIT") },
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_trellis_down_reduce_fused_expand",
        .source_fn = srcReduceFc(rg_kernels.REDUCE_EXPAND_SOURCE, .fused_expand),
        .inputs = &expand_inputs,
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &expand_params,
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_trellis_down_reduce_fused_expand_fp32",
        .source_fn = srcReduceFc(rg_kernels.REDUCE_EXPAND_FP32_SOURCE, .fused_expand),
        .inputs = &expand_inputs,
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &expand_params,
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_trellis_down_reduce_fused_expand_redo",
        .source_fn = srcReduceFc(rg_kernels.expandRedo(rg_kernels.REDUCE_EXPAND_SOURCE), .fused_expand),
        .inputs = &expand_redo_inputs,
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &expand_params,
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_trellis_down_reduce_fused_expand_redo_fp32",
        .source_fn = srcReduceFc(rg_kernels.expandRedo(rg_kernels.REDUCE_EXPAND_FP32_SOURCE), .fused_expand),
        .inputs = &expand_redo_inputs,
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &expand_params,
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_trellis_down_reduce_fused_shared_lora",
        .source_fn = srcReduceFc(rg_kernels.REDUCE_FUSED_LORA_SOURCE, .fused_shared_lora),
        .inputs = &.{
            common.inSlot("inner", common.fix(.float16)), common.inSlot("svh", common.fix(.float16)),                         common.inSlot("slots", common.fix(.uint32)),                         common.inSlot("sc", common.fix(.float32)),
            common.inSlot("s_inner", common.par("SI")),   common.inSlot("s_svh", common.fix(.float16)),                       common.inSlot("unit", common.fix(.float32)),                         common.inSlot("mid_d", common.fix(.float32)),
            common.inSlot("b_d", common.par("WT")),       .{ .name = "scale_d", .ty = common.fix(.float32), .scalar = true }, .{ .name = "lora_flags", .ty = common.fix(.int32), .scalar = true }, .{ .name = "rd", .ty = common.fix(.int32), .scalar = true },
        },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.float32} }, .{ .name = "ST", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SI", .kind = .fc_io_dtype, .dtypes = &.{ .float16, .float32 } }, .{ .name = "WT", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("TOPK"), common.fcInt("S_DOWN_NSPLIT") },
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_trellis_down_reduce_fused_expand_lora",
        .source_fn = srcReduceFc(rg_kernels.REDUCE_EXPAND_LORA_SOURCE, .fused_expand_lora),
        .inputs = &.{
            common.inSlot("inner", common.fix(.float16)),                       common.inSlot("svh", common.fix(.float16)),                          common.inSlot("slots", common.fix(.uint32)),                 common.inSlot("sc", common.fix(.float32)),
            common.inSlot("s_inner", common.par("SI")),                         common.inSlot("s_svh", common.fix(.float16)),                        common.inSlot("unit", common.fix(.float32)),                 common.inSlot("x1", common.par("XT")),
            common.inSlot("post", common.fix(.float32)),                        common.inSlot("comb", common.fix(.float32)),                         common.inSlot("mid_d", common.fix(.float32)),                common.inSlot("b_d", common.par("WT")),
            .{ .name = "scale_d", .ty = common.fix(.float32), .scalar = true }, .{ .name = "lora_flags", .ty = common.fix(.int32), .scalar = true }, .{ .name = "rd", .ty = common.fix(.int32), .scalar = true },
        },
        .outputs = &.{common.outSlot("y", common.par("XT"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.float32} }, .{ .name = "ST", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "XT", .kind = .fc_dtype, .dtypes = &common.bf_f32 }, .{ .name = "SI", .kind = .fc_io_dtype, .dtypes = &.{ .float16, .float32 } }, .{ .name = "WT", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("TOPK"), common.fcInt("S_DOWN_NSPLIT") },
        .fc_filter = common.capTopkFused,
    },
    .{
        .name = "sushi_trellis_prefill_reduce_fused_shared_planes",
        .source_fn = common.srcClean(rg_kernels.PREFILL_REDUCE_PLANES_SOURCE),
        .inputs = &prefill_reduce_ins,
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "T", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "ST", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("TOPK") },
        .fc_filter = common.capTopkFused,
    },
    // 4. Token / Pair / Lane prepare & scatter
    .{
        .name = "sushi_trellis_token_pair_prepare",
        .source_fn = srcXLoadVec4Fc(src_f16.TOKEN_PAIR_PREPARE_MULTI_SOURCE),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots"), common.idxSlot("order") },
        .outputs = &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) },
        .params = &.{ .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    .{
        .name = "sushi_trellis_token_pair_unsorted",
        .source_fn = custom.codegenFn(srcTokenPairUnsorted),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) },
        .params = &.{ .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    .{
        .name = "sushi_trellis_token_pair_prepare_i8",
        .source_fn = srcI8PrepVec4Fc(src_i8.TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots"), common.idxSlot("order") },
        .outputs = &.{ common.outSlot("yg", common.fix(.int8)), common.outSlot("yg_s", common.fix(.float32)), common.outSlot("yu", common.fix(.int8)), common.outSlot("yu_s", common.fix(.float32)) },
        .params = &.{ .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    .{
        .name = "sushi_trellis_token_pair_unsorted_i8",
        .source_fn = custom.codegenFn(srcTokenPairUnsortedI8),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{ common.outSlot("yg", common.fix(.int8)), common.outSlot("yg_s", common.fix(.float32)), common.outSlot("yu", common.fix(.int8)), common.outSlot("yu_s", common.fix(.float32)) },
        .params = &.{ .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    .{
        .name = "sushi_trellis_token_scatter",
        .source_fn = custom.codegenFn(srcTokenScatterFc),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.idxSlot("order") },
        .outputs = &.{common.outSlot("y", common.par("X"))},
        .params = &.{ .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("DIM") },
    },
    .{
        .name = "sushi_trellis_pair_prepare",
        .source_fn = srcXLoadFc(src_fused.PAIR_PREP_SOURCE, "xr"),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{common.outSlot("prep", common.fix(.float16))},
        .params = &.{ .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    .{
        .name = "sushi_lane_prepare",
        .source_fn = srcXLoadFc(src_fused.LANE_PREP_SOURCE, "xb"),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots"), common.idxSlot("order") },
        .outputs = &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) },
        .params = &.{ .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    .{
        .name = "sushi_lane_unsorted",
        .source_fn = srcXLoadFc(src_fused.LANE_PREP_UNSORTED_SOURCE, "xb"),
        .inputs = &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.idxSlot("slots") },
        .outputs = &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) },
        .params = &.{ .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcInt("IDIM"), common.fcInt("TOPK") },
    },
    // 5. Window tables & combine & fused prefill stages
    .{
        .name = "sushi_trellis_gpu_windows",
        .source_fn = common.srcClean(sorted_windows.GPU_WINDOW_SOURCE),
        .inputs = &.{ common.inSlot("eids", common.fix(.uint32)), common.idxSlot("order"), common.inSlot("count", common.fix(.uint32)) },
        .outputs = &.{ common.outSlot("starts", common.fix(.uint32)), common.outSlot("nlives", common.fix(.uint32)), common.outSlot("inverse", common.fix(.uint32)) },
        .params = &.{ common.fcInt("WIN"), common.fcInt("EXPERTS") },
        .fc_filter = common.capExperts,
    },
    .{
        .name = "sushi_trellis_rg_windows",
        .source = rg_kernels.GROUP_WINDOW_SOURCE,
        .inputs = &.{ common.inSlot("eids", common.fix(.uint32)), common.idxSlot("order"), common.inSlot("count", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)) },
        .outputs = &.{ common.outSlot("starts", common.fix(.uint32)), common.outSlot("nlives", common.fix(.uint32)), common.outSlot("inverse", common.fix(.uint32)), common.outSlot("local", common.fix(.uint32)) },
        .params = &.{ common.fcInt("WIN"), .{ .name = "MAX_EXPERTS", .kind = .ct_int, .ints = &.{512} } },
    },
    .{
        .name = "sushi_trellis_rg_sort_hist",
        .source = rg_kernels.SORT_HIST_SOURCE,
        .inputs = &.{ common.inSlot("slots", common.fix(.uint32)), common.inSlot("params", common.fix(.uint32)) },
        .outputs = &.{common.outSlot("hist", common.fix(.uint32))},
        .params = &.{},
    },
    .{
        .name = "sushi_trellis_rg_sort_scan",
        .source = rg_kernels.SORT_SCAN_SOURCE,
        .inputs = &.{ common.inSlot("hist", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)), common.inSlot("params", common.fix(.uint32)) },
        .outputs = &.{ common.outSlot("offsets", common.fix(.uint32)), common.outSlot("starts", common.fix(.uint32)), common.outSlot("nlives", common.fix(.uint32)) },
        .params = &.{},
    },
    .{
        .name = "sushi_trellis_rg_sort_scatter",
        .source = rg_kernels.SORT_SCATTER_SOURCE,
        .inputs = &.{ common.inSlot("slots", common.fix(.uint32)), common.inSlot("offsets", common.fix(.uint32)), common.inSlot("meta", common.fix(.uint32)), common.inSlot("params", common.fix(.uint32)) },
        .outputs = &.{ common.outSlot("sorted", common.fix(.uint32)), common.outSlot("order", common.fix(.int32)), common.outSlot("inverse", common.fix(.uint32)), common.outSlot("local", common.fix(.uint32)) },
        .params = &.{},
    },
    .{
        .name = "sushi_trellis_rg_combine",
        .source_fn = custom.codegenFn(srcCombine),
        .source_arg = 0,
        .inputs = &combine_ins_plain,
        .outputs = &.{common.outSlot("y", common.fix(.float16))},
        .params = &.{ common.fcInt("DIM"), common.fcInt("FIRST") },
    },
    .{
        .name = "sushi_trellis_rg_combine_chained",
        .source_fn = custom.codegenFn(srcCombine),
        .source_arg = 1,
        .inputs = &combine_ins_chained,
        .outputs = &.{common.outSlot("y", common.fix(.float16))},
        .params = &.{ common.fcInt("DIM"), common.fcInt("FIRST") },
    },
    .{
        .name = "sushi_trellis_fz_prefill_prep",
        .source_fn = custom.codegenFn(srcFzPrefillPrep),
        .inputs = &.{
            common.inSlot("x", common.fix(.bfloat16)),   common.inSlot("suhg", common.fix(.float16)),   common.inSlot("suhu", common.fix(.float16)),   common.inSlot("slots", common.fix(.uint32)),   common.inSlot("order", common.fix(.int32)),
            common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_suhg", common.fix(.float16)), common.inSlot("s_suhu", common.fix(.float16)), common.inSlot("s_slots", common.fix(.uint32)), common.inSlot("fz_grid", common.fix(.uint32)),
        },
        .outputs = &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)), common.outSlot("s_yg", common.fix(.float16)), common.outSlot("s_yu", common.fix(.float16)) },
        .params = &.{ common.fcInt("IDIM"), common.fcInt("TOPK"), common.fcInt("S_IDIM"), common.fcInt("S_TOPK") },
    },
    .{
        .name = "sushi_trellis_fz_prefill_mid",
        .source_fn = custom.codegenFn(srcFzPrefillMid),
        .inputs = &prefill_mid_ins,
        .outputs = &.{ common.outSlot("yd", common.fix(.float16)), common.outSlot("s_yd", common.fix(.float16)) },
        .params = &.{ common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT"), common.fcInt("S_ODIM"), common.fcInt("S_CLAMP_LIMIT") },
    },
    .{
        .name = "sushi_trellis_fz_prefill_prep_i8",
        .source_fn = custom.codegenFn(srcFzPrefillPrepI8),
        .inputs = &.{
            common.inSlot("x", common.fix(.bfloat16)),   common.inSlot("suhg", common.fix(.float16)),   common.inSlot("suhu", common.fix(.float16)),   common.inSlot("slots", common.fix(.uint32)),   common.inSlot("order", common.fix(.int32)),
            common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_suhg", common.fix(.float16)), common.inSlot("s_suhu", common.fix(.float16)), common.inSlot("s_slots", common.fix(.uint32)), common.inSlot("fz_grid", common.fix(.uint32)),
        },
        .outputs = &.{ common.outSlot("yg", common.fix(.int8)), common.outSlot("yg_s", common.fix(.float32)), common.outSlot("yu", common.fix(.int8)), common.outSlot("yu_s", common.fix(.float32)), common.outSlot("s_yg", common.fix(.int8)), common.outSlot("s_yg_s", common.fix(.float32)), common.outSlot("s_yu", common.fix(.int8)), common.outSlot("s_yu_s", common.fix(.float32)) },
        .params = &.{ common.fcInt("IDIM"), common.fcInt("TOPK"), common.fcInt("S_IDIM"), common.fcInt("S_TOPK") },
    },
    .{
        .name = "sushi_trellis_fz_prefill_mid_i8",
        .source_fn = custom.codegenFn(srcFzPrefillMidI8),
        .inputs = &prefill_mid_ins,
        .outputs = &.{ common.outSlot("yd", common.fix(.int8)), common.outSlot("yd_s", common.fix(.float32)), common.outSlot("s_yd", common.fix(.int8)), common.outSlot("s_yd_s", common.fix(.float32)) },
        .params = &.{ common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT"), common.fcInt("S_ODIM"), common.fcInt("S_CLAMP_LIMIT") },
    },
    .{
        .name = "sushi_trellis_fz_prefill_prep_shared_i8",
        .source_fn = custom.codegenFn(srcFzPrefillPrepSharedI8),
        .inputs = &.{
            common.inSlot("x", common.fix(.bfloat16)),   common.inSlot("suhg", common.fix(.float16)),   common.inSlot("suhu", common.fix(.float16)),   common.inSlot("slots", common.fix(.uint32)),   common.inSlot("order", common.fix(.int32)),
            common.inSlot("s_x", common.fix(.bfloat16)), common.inSlot("s_suhg", common.fix(.float16)), common.inSlot("s_suhu", common.fix(.float16)), common.inSlot("s_slots", common.fix(.uint32)), common.inSlot("fz_grid", common.fix(.uint32)),
        },
        .outputs = &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)), common.outSlot("s_yg", common.fix(.int8)), common.outSlot("s_yg_s", common.fix(.float32)), common.outSlot("s_yu", common.fix(.int8)), common.outSlot("s_yu_s", common.fix(.float32)) },
        .params = &.{ common.fcInt("IDIM"), common.fcInt("TOPK"), common.fcInt("S_IDIM"), common.fcInt("S_TOPK") },
    },
    .{
        .name = "sushi_trellis_fz_prefill_mid_shared_i8",
        .source_fn = custom.codegenFn(srcFzPrefillMidSharedI8),
        .inputs = &prefill_mid_ins,
        .outputs = &.{ common.outSlot("yd", common.fix(.float16)), common.outSlot("s_yd", common.fix(.int8)), common.outSlot("s_yd_s", common.fix(.float32)) },
        .params = &.{ common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT"), common.fcInt("S_ODIM"), common.fcInt("S_CLAMP_LIMIT") },
    },
};

const gemm_smat_p = common.nhwParams(&.{ .{ .name = "WIN", .kind = .ct_int, .ints = &.{ 16, 32, 64 } }, common.fcInt("IDIM"), common.fcInt("ODIM") });

const gemv_idx_p = common.nhwParams(&.{ common.fcInt("IDIM"), common.fcInt("ODIM") });

const down_fused_p = common.nhwParams(&.{ common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("FUNNEL") });

const pair_gemv_p = common.nhwParams(&.{ .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.floats }, common.fcIntIn("OTPT", &.{ 1, 2 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("TOPK"), common.fcInt("FUNNEL") });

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
            common.ign("NSLOTS"),
        };
    }
    return .{
        common.fcInt("NHW"),
        .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.bf_f16 },
        .{ .name = "GROUP", .kind = .ct_int, .ints = &.{g} },
        common.fcIntIn("OTPT", otpts),
        common.fcInt("IDIM"),
        common.fcInt("ODIM"),
        common.fcInt("NSPLIT"),
        common.fcInt("TOPK"),
        common.fcInt("FUNNEL"),
        common.ign("NSLOTS"),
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
        common.ign("NSLOTS"),
    };
}

const pg_g2_p = pairGroupedParams(2, &.{ 1, 2 }, false);

const ppg_g2_p = pairGroupedParams(2, &.{ 1, 2 }, true);

const dpg_g2_p = downGroupedParams(2, &.{ 1, 2 });

const clamped_md_p = common.nhwParams(&.{ common.fcIntIn("OTPT", &.{ 1, 4, 8 }), common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("CLAMP_LIMIT") });

const coop_t1_p = common.nhwParams(&.{ .{ .name = "TILES", .kind = .ct_int, .ints = &.{1} }, common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSLOTS"), common.fcInt("SERIAL_REDUCTION") });

const coop_t2_p = common.nhwParams(&.{ .{ .name = "TILES", .kind = .ct_int, .ints = &.{2} }, common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("NSLOTS"), common.fcInt("SERIAL_REDUCTION") });

fn srcGroupedClean(comptime gen: fn (std.mem.Allocator, u32) anyerror![:0]u8, comptime g: u32, comptime x_fc: bool) custom.SourceFn {
    return struct {
        fn build(a: std.mem.Allocator, _: usize) ![]const u8 {
            const raw = try gen(a, g);
            const clean = try common.fcCleanSource(a, raw);
            const body = if (x_fc) try transformXLoadFc(a, clean, "xr") else clean;
            return common.fcSingleRateNhw(a, body);
        }
    }.build;
}

pub const single_simd_specs =
    common.codecSpec("sushi_trellis_k4_gemm_sorted", false, common.hdr_codec, common.srcSingleClean(src_f16.GEMM_SORTED_SOURCE), &common.gemm_ins, &common.gemm_outs, &common.gemm_sorted_p) ++
    common.codecSpec("sushi_trellis_k4_gemm_sorted_tm", false, common.hdr_codec, common.srcSingleClean(src_f16.GEMM_SORTED_TM_SOURCE), &common.gemm_ins, &common.gemm_outs, &common.gemm_sorted_p) ++
    common.codecSpec("sushi_trellis_k4_gemm_simdmat", false, common.hdr_codec_smat, common.srcSingleClean(src_f16.GEMM_SIMDMAT_SOURCE), &common.gemm_ins, &common.gemm_outs, &gemm_smat_p) ++
    common.codecSpec("sushi_trellis_k4_gemm_simdmat_tm", false, common.hdr_codec_smat, common.srcSingleClean(src_f16.GEMM_SIMDMAT_TM_SOURCE), &common.gemm_ins, &common.gemm_outs, &gemm_smat_p) ++
    common.codecSpec("sushi_trellis_k4_mul1_gemv_indexed", false, common.hdr_codec, common.srcSingleClean(src_fused.INDEXED_COOP_SOURCE), &.{ common.inSlot("x", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &gemv_idx_p) ++
    common.codecSpec("sushi_trellis_indexed_pair_coop", false, common.hdr_codec, common.srcSingleClean(src_fused.INDEXED_PAIR_COOP_SOURCE), &.{ common.inSlot("xg", common.fix(.float16)), common.inSlot("xu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.idxSlot("slots") }, &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) }, &gemv_idx_p) ++
    common.codecSpecFiltered("sushi_trellis_k4_down_fused", false, common.hdr_codec, common.srcSingleClean(src_fused.DOWN_FUSED_SOURCE), &.{ common.inSlot("ig", common.fix(.float32)), common.inSlot("iu", common.fix(.float32)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.inSlot("slots", common.fix(.uint32)) }, &.{common.outSlot("y", common.fix(.float16))}, &down_fused_p, common.capDownPrepared) ++
    common.codecSpecFiltered("sushi_trellis_pair_gemv", false, common.hdr_codec, srcSingleCleanXFc(src_fused.PAIR_GEMV_SOURCE), &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)) }, &pair_gemv_p, common.capPairPrepared) ++
    common.codecSpecFiltered("sushi_trellis_pair_gemv_prepared", false, common.hdr_codec, common.srcSingleClean(src_fused.PAIR_GEMV_PREPARED_SOURCE), &.{ common.inSlot("prep", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)) }, &pair_prep_gemv_p, common.capPairPrepared) ++
    common.codecSpecFiltered("sushi_trellis_down_prepared", false, common.hdr_codec, common.srcSingleClean(src_fused.DOWN_PREPARED_SOURCE), &.{ common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{common.outSlot("y", common.fix(.float16))}, &down_prep_p, common.capDownPrepared) ++
    common.codecSpec("sushi_trellis_pair_gemv_grouped_g2", false, common.hdr_codec, if (custom.is_codegen) srcGroupedClean(src_fused.pairGroupedSourceAlloc, 2, true) else null, &.{ common.inSlot("x", common.par("X")), common.inSlot("suhg", common.fix(.float16)), common.inSlot("suhu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)) }, &pg_g2_p) ++
    common.codecSpec("sushi_trellis_pair_gemv_prepared_grouped_g2", false, common.hdr_codec, if (custom.is_codegen) srcGroupedClean(src_fused.pairPreparedGroupedSourceAlloc, 2, false) else null, &.{ common.inSlot("prep", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)) }, &ppg_g2_p) ++
    common.codecSpec("sushi_trellis_pair_gemv_prepared_grouped_g2_lr", false, common.hdr_codec, if (custom.is_codegen) srcGroupedClean(src_fused.pairPreparedGroupedLowRegSourceAlloc, 2, false) else null, &.{ common.inSlot("prep", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{ common.outSlot("yg", common.fix(.float32)), common.outSlot("yu", common.fix(.float32)) }, &ppg_g2_p) ++
    common.codecSpec("sushi_trellis_down_prepared_grouped_g2", false, common.hdr_codec, if (custom.is_codegen) srcGroupedClean(src_fused.downGroupedSourceAlloc, 2, false) else null, &.{ common.inSlot("middle", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("slots", common.fix(.uint32)) }, &.{common.outSlot("y", common.fix(.float16))}, &dpg_g2_p) ++
    common.codecSpec("sushi_lane_pair", false, common.hdr_codec, common.srcSingleClean(src_fused.LANE_PAIR_SOURCE), &.{ common.inSlot("xg", common.fix(.float16)), common.inSlot("xu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.idxSlot("slots") }, &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) }, &gemv_idx_p) ++
    common.codecSpec("sushi_lane_pair_one", false, common.hdr_codec, common.srcSingleClean(src_fused.ONE_ROW_PAIR_SOURCE), &.{ common.inSlot("xg", common.fix(.float16)), common.inSlot("xu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.idxSlot("slots") }, &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) }, &gemv_idx_p) ++
    common.codecSpec("sushi_down_lane_coop", false, common.hdr_codec, common.srcSingleClean(src_fused.DOWN_LANE_COOP_SOURCE), &.{ common.inSlot("x", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &gemv_idx_p) ++
    common.codecSpec("sushi_down_one", false, common.hdr_codec, common.srcSingleClean(src_fused.ONE_ROW_COOP_SOURCE), &.{ common.inSlot("x", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &gemv_idx_p) ++
    common.codecSpecFiltered("sushi_trellis_clamped_middle_down", false, common.hdr_codec, custom.codegenFn(srcClampedMidDown), &.{ common.inSlot("ig", common.fix(.float16)), common.inSlot("iu", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.inSlot("svhg", common.fix(.float16)), common.inSlot("svhu", common.fix(.float16)), common.inSlot("suhd", common.fix(.float16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &clamped_md_p, common.capClampedMidDown) ++
    common.codecSpec("sushi_trellis_group2", false, common.hdr_codec, common.srcSingleClean(coop_rows2.SOURCE), &.{ common.inSlot("x", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &coop_t1_p) ++
    common.codecSpec("sushi_trellis_group2_tile2_lane", false, common.hdr_codec, common.srcSingleClean(coop_rows2.LANE_TILED_SOURCE), &.{ common.inSlot("x", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &coop_t2_p) ++
    common.codecSpec("sushi_trellis_group3_tile2_lane", false, common.hdr_codec, common.srcSingleClean(coop_rows2.LANE_THREE_SOURCE), &.{ common.inSlot("x", common.fix(.float16)), common.inSlot("trellis", common.fix(.uint16)), common.idxSlot("slots") }, &.{common.outSlot("y", common.fix(.float16))}, &coop_t2_p) ++
    common.codecSpec("sushi_trellis_pair_group2", false, common.hdr_codec, common.srcSingleClean(coop_rows2.PAIR_SOURCE), &.{ common.inSlot("xg", common.fix(.float16)), common.inSlot("xu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.idxSlot("slots") }, &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) }, &coop_t1_p) ++
    common.codecSpec("sushi_trellis_pair_group2_tile2_lane", false, common.hdr_codec, common.srcSingleClean(coop_rows2.LANE_TILED_PAIR_SOURCE), &.{ common.inSlot("xg", common.fix(.float16)), common.inSlot("xu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.idxSlot("slots") }, &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) }, &coop_t2_p) ++
    common.codecSpec("sushi_trellis_pair_group3_tile2_lane", false, common.hdr_codec, common.srcSingleClean(coop_rows2.LANE_THREE_PAIR_SOURCE), &.{ common.inSlot("xg", common.fix(.float16)), common.inSlot("xu", common.fix(.float16)), common.inSlot("tg", common.fix(.uint16)), common.inSlot("tu", common.fix(.uint16)), common.idxSlot("slots") }, &.{ common.outSlot("yg", common.fix(.float16)), common.outSlot("yu", common.fix(.float16)) }, &coop_t2_p);

pub const static_simd_specs = common.foldResidentFusedSpecs(&static_simd_specs_base, true);
