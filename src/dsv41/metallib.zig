//! DSv41 precompiled custom kernels catalog (`sushi.metallib`).
//! Covers every DSv41 custom kernel across `src/dsv41/{dsv41_qat,dsv41_kernels,ubench}.zig` plus DSv41-only HC/index kernels.
//! Single source of truth for `gen-metallib`, runtime `kernel.zig` resolution, and `stock.zig` completeness test.

const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");
const metal_def = @import("../metal_def.zig");
const hck = @import("../hc_kernels.zig");
const sparse = @import("../sparse_select.zig");
const qat = @import("dsv41_qat.zig");
const k = @import("dsv41_kernels.zig");
const mj = @import("dsv41_mla_joined.zig");
const moe = @import("dsv41_moe.zig");
const ub = @import("ubench.zig");

const KernelSpec = custom.KernelSpec;
const InputSlot = custom.InputSlot;
const OutputSlot = custom.OutputSlot;
const CtVal = custom.CtVal;
const Dtype = custom.Dtype;

const bf_f32 = [_]Dtype{ .bfloat16, .float32 };
const bf_f16_f32 = [_]Dtype{ .bfloat16, .float16, .float32 };

const DSV41_FC_HELPERS: [:0]const u8 =
    \\static inline int dsv41_fc_elem_bytes(int dt) { return dt == SUSHI_DT_F32 ? 4 : 2; }
    \\static inline float dsv41_fc_mul(float a, float b, int dt) {
    \\  if (dt == SUSHI_DT_BF16) return float(bfloat16_t(a) * bfloat16_t(b));
    \\  if (dt == SUSHI_DT_F16) return float(float16_t(a) * float16_t(b));
    \\  return a * b;
    \\}
    \\static inline void dsv41_fc_st2(device uint8_t* p, size_t elem_idx, float v0, float v1, int dt) {
    \\  if (dt == SUSHI_DT_BF16) {
    \\    *reinterpret_cast<device metal::vec<bfloat16_t, 2>*>(reinterpret_cast<device bfloat16_t*>(p) + elem_idx) = metal::vec<bfloat16_t, 2>(bfloat16_t(v0), bfloat16_t(v1));
    \\  } else if (dt == SUSHI_DT_F16) {
    \\    *reinterpret_cast<device metal::vec<float16_t, 2>*>(reinterpret_cast<device float16_t*>(p) + elem_idx) = metal::vec<float16_t, 2>(float16_t(v0), float16_t(v1));
    \\  } else {
    \\    *reinterpret_cast<device float2*>(reinterpret_cast<device float*>(p) + elem_idx) = float2(v0, v1);
    \\  }
    \\}
    \\
;

const DSV41_EXPERT_FC_HEADER: [:0]const u8 = k.EXPERT_HEADER ++ "\n" ++
    \\template <int R, int NB, bool FP4>
    \\inline void dsv41_dots_fc(const device uint32_t* w0, const device uint8_t* s0, const device uint32_t* w1, const device uint8_t* s1,
    \\                          thread const size_t* rows, const device uint8_t* x, size_t x_off, int x_dt, int K, uint lane, thread float* acc) {
    \\  constexpr int VPW = FP4 ? 8 : 4;
    \\  const int KP = K / VPW, KG = K / 32, KW = K / VPW;
    \\  for (int i = 0; i < NB * R; ++i) acc[i] = 0.0f;
    \\  for (int pk = int(lane); pk < KP; pk += 32) {
    \\    const int kb = pk * VPW, gi = kb / 32;
    \\    float xp[VPW];
    \\    for (int i = 0; i < VPW; ++i) xp[i] = sushi_fc_ld(x, x_off + size_t(kb + i), x_dt);
    \\    for (int b = 0; b < NB; ++b) {
    \\      const device uint32_t* w = b == 0 ? w0 : w1;
    \\      const device uint8_t* sc = b == 0 ? s0 : s1;
    \\      for (int r = 0; r < R; ++r) {
    \\        const uint32_t q = w[rows[r] * KW + pk];
    \\        float d = 0.0f;
    \\        for (int i = 0; i < VPW; ++i) d += xp[i] * (FP4 ? dsv41_e2m1((q >> (4 * i)) & 15u) : dsv41_e4m3((q >> (8 * i)) & 255u));
    \\        acc[b * R + r] += dsv41_e8m0(uint(sc[rows[r] * KG + gi])) * d;
    \\      }
    \\    }
    \\  }
    \\  for (int i = 0; i < NB * R; ++i) acc[i] = metal::simd_sum(acc[i]);
    \\}
    \\
;

const DSV41_HEADS_FC_HEADER: [:0]const u8 = k.HEADS_HEADER ++ "\n" ++ DSV41_FC_HELPERS ++
    \\template <typename P>
    \\inline float dsv41_unrope_fc(float v, int d, int pos, P freqs, int RD, int D, int ot_dt) {
    \\  #pragma clang fp contract(off)
    \\  const float pv = metal::simd_shuffle_xor(v, ushort(1));
    \\  if (RD == 0 || d < D - RD) return v;
    \\  const bool even = (d - (D - RD)) % 2 == 0;
    \\  const float x1 = even ? v : pv, x2 = even ? pv : v;
    \\  const float theta = float(pos) * freqs[(d - (D - RD)) / 2];
    \\  const float cs = metal::precise::cos(theta), sn = -metal::precise::sin(theta);
    \\  return sushi_fc_round(even ? x1 * cs - x2 * sn : x1 * sn + x2 * cs, ot_dt);
    \\}
    \\inline float dsv41_fp8_store_fc(float v, int ot_dt) {
    \\  #pragma clang fp contract(off)
    \\  #pragma clang fp reassociate(off)
    \\  const float s = qat_scale<0>(metal::simd_max(metal::fabs(v)));
    \\  return sushi_fc_round(qat_round<0>(v, s), ot_dt);
    \\}
    \\
;

const DSV41_ROPE_PAIR_FC_SNIPPET: [:0]const u8 =
    \\inline void dsv41_rope_pair_fc(thread float& a, thread float& b, int pos, float freq, int ot_dt) {
    \\  #pragma clang fp contract(off)
    \\  const float theta = float(pos) * freq;
    \\  const float cs = metal::precise::cos(theta), sn = -metal::precise::sin(theta);
    \\  const float x1 = a, x2 = b;
    \\  a = sushi_fc_round(x1 * cs - x2 * sn, ot_dt);
    \\  b = sushi_fc_round(x1 * sn + x2 * cs, ot_dt);
    \\}
    \\
;

const DSV41_ATTN_EPI_FC_HEADER: [:0]const u8 = k.ATTN_EPI_HEADER ++ "\n" ++ DSV41_ROPE_PAIR_FC_SNIPPET;
const DSV41_ATTN_DEC_NAX_EPI_FC_HEADER: [:0]const u8 = k.ATTN_DEC_NAX_EPI_HEADER ++ "\n" ++ DSV41_ROPE_PAIR_FC_SNIPPET;

const DSV41_IDX_NAX_FC_HEADER: [:0]const u8 = k.ATTN_NAX_HEADER ++ k.IDX_NAX_HEADER ++ "\n" ++
    \\template <typename Q, typename C, typename S, typename WS>
    \\inline float dsv41_idx_scalar_fc(Q qf, C codes, S scales, const device uint8_t* w, WS wsc, int l, int key, int w_dt) {
    \\  const auto qr = qf + size_t(l) * 32 * 128;
    \\  const auto kc = codes + size_t(key) * 64;
    \\  const auto ks = scales + size_t(key) * 4;
    \\  float dots[32];
    \\  for (int h = 0; h < 32; ++h) dots[h] = 0.0f;
    \\  for (int j = 0; j < 128; j += 4) {
    \\    const float k0 = dsv41_fp4_at(kc, ks, j, 32, 1), k1 = dsv41_fp4_at(kc, ks, j + 1, 32, 1), k2 = dsv41_fp4_at(kc, ks, j + 2, 32, 1), k3 = dsv41_fp4_at(kc, ks, j + 3, 32, 1);
    \\    for (int h = 0; h < 32; ++h) {
    \\      const auto qp = qr + h * 128 + j;
    \\      const float4 qv = float4(qp[0], qp[1], qp[2], qp[3]);
    \\      dots[h] += qv.x * k0;
    \\      dots[h] += qv.y * k1;
    \\      dots[h] += qv.z * k2;
    \\      dots[h] += qv.w * k3;
    \\    }
    \\  }
    \\  float s = 0.0f;
    \\  for (int h = 0; h < 32; ++h) s += (sushi_fc_ld(w, size_t(l) * 32 + h, w_dt) * wsc[0]) * metal::max(dots[h], 0.0f);
    \\  return s;
    \\}
    \\
;

fn repExact(a: std.mem.Allocator, src: []const u8, needle: []const u8, repl: []const u8) ![]u8 {
    const idx = std.mem.indexOf(u8, src, needle) orelse std.debug.panic("dsv41/metallib: needle not found: {s}", .{needle});
    if (std.mem.indexOfPos(u8, src, idx + needle.len, needle) != null) std.debug.panic("dsv41/metallib: needle matched >1 time: {s}", .{needle});
    return std.mem.concat(a, u8, &.{ src[0..idx], repl, src[idx + needle.len ..] });
}

fn repAll(a: std.mem.Allocator, src: []const u8, needle: []const u8, repl: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, src, needle) == null) std.debug.panic("dsv41/metallib: needle not found: {s}", .{needle});
    return std.mem.replaceOwned(u8, a, src, needle, repl);
}

fn srcQat(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, qat.QAT_SOURCE, "amax = max(amax, fabs(float(x[base + k])));", "amax = max(amax, fabs(sushi_fc_ld(x, base + k, T_DT)));");
    s = try repExact(a, s, "y[base + k] = static_cast<T>(qat_round_m(float(x[base + k]), s, MODE));", "sushi_fc_st(y, base + k, qat_round_m(sushi_fc_ld(x, base + k, T_DT), s, MODE), T_DT);");
    return s;
}

fn srcPackFp4(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repAll(a, qat.PACK_SOURCE, "float(x[base + k])", "sushi_fc_ld(x, base + k, X_DT)");
    s = try repExact(a, s, "float(x[base + k + 1u])", "sushi_fc_ld(x, base + k + 1u, X_DT)");
    return s;
}

fn srcUnpackFp4(a: std.mem.Allocator, _: usize) ![]const u8 {
    return repExact(a, qat.UNPACK_SOURCE, "y[i] = static_cast<T>((code & 8u) ? -v : v);", "sushi_fc_st(y, i, (code & 8u) ? -v : v, T_DT);");
}

fn srcUnpackPicks(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, qat.UNPACK_PICKS_SOURCE, "device T* yp = y + r * w + c0;", "const size_t y_base = size_t(r) * w + c0;");
    s = try repExact(a, s, "yp[2u * j] = static_cast<T>((byte & 8u) ? -lo : lo);", "sushi_fc_st(y, y_base + 2u * j, (byte & 8u) ? -lo : lo, T_DT);");
    s = try repExact(a, s, "yp[2u * j + 1u] = static_cast<T>((byte & 128u) ? -hi : hi);", "sushi_fc_st(y, y_base + 2u * j + 1u, (byte & 128u) ? -hi : hi, T_DT);");
    return s;
}

fn srcUnpackPicksUnique(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, mj.UNPACK_PICKS_UNIQUE_SOURCE,
        \\    device T* yp = y + (i - r * per_row) * 8u;
        \\    for (uint j = 0; j < 8u; ++j) yp[j] = static_cast<T>(0.0f);
    ,
        \\    const size_t y_z = size_t(i - r * per_row) * 8u;
        \\    for (uint j = 0; j < 8u; ++j) sushi_fc_st(y, y_z + j, 0.0f, T_DT);
    );
    s = try repExact(a, s, "device T* yp = y + r * w + c0;", "const size_t y_base = size_t(r) * w + c0;");
    s = try repExact(a, s, "yp[2u * j] = static_cast<T>((byte & 8u) ? -lo : lo);", "sushi_fc_st(y, y_base + 2u * j, (byte & 8u) ? -lo : lo, T_DT);");
    s = try repExact(a, s, "yp[2u * j + 1u] = static_cast<T>((byte & 128u) ? -hi : hi);", "sushi_fc_st(y, y_base + 2u * j + 1u, (byte & 128u) ? -hi : hi, T_DT);");
    return s;
}

fn srcMoeGu(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, k.MOE_GU_SOURCE, "dsv41_dots<RPS, 2, true>(gw, gs, uw, us, rows, x, K, lane, a);", "dsv41_dots_fc<RPS, 2, true>(gw, gs, uw, us, rows, x, 0, T_DT, K, lane, a);");
    s = try repExact(a, s, "dsv41_dots<RPS, 2, false>(sgw, sgs, suw, sus, rows, x, K, lane, a);", "dsv41_dots_fc<RPS, 2, false>(sgw, sgs, suw, sus, rows, x, 0, T_DT, K, lane, a);");
    s = try repExact(a, s, "float g = float(T(a[r])), u = float(T(a[RPS + r]));", "float g = sushi_fc_round(a[r], T_DT), u = sushi_fc_round(a[RPS + r], T_DT);");
    s = try repExact(a, s, "out[size_t(e) * N + n0 + r] = T((g * (g < 0.0f ? y : 1.0f - y)) * u * wt);", "sushi_fc_st(out, size_t(e) * N + n0 + r, (g * (g < 0.0f ? y : 1.0f - y)) * u * wt, T_DT);");
    return s;
}

fn srcMoeDn(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, k.MOE_DN_SOURCE, "dsv41_dots<RPS, 1, true>(dw, ds, dw, ds, rows, x + size_t(e) * K, K, lane, a);", "dsv41_dots_fc<RPS, 1, true>(dw, ds, dw, ds, rows, x, size_t(e) * K, T_DT, K, lane, a);");
    s = try repExact(a, s, "tot[r] += float(T(a[r]));", "tot[r] += sushi_fc_round(a[r], T_DT);");
    s = try repExact(a, s, "dsv41_dots<RPS, 1, false>(sdw, sds, sdw, sds, rows, x + size_t(TOPK) * K, K, lane, a);", "dsv41_dots_fc<RPS, 1, false>(sdw, sds, sdw, sds, rows, x, size_t(TOPK) * K, T_DT, K, lane, a);");
    s = try repExact(a, s, "const float y = float(T(tot[r] + float(T(a[r]))));", "const float y = sushi_fc_round(tot[r] + sushi_fc_round(a[r], T_DT), T_DT);");
    s = try repExact(a, s, "float(res[j * N + d])", "sushi_fc_ld(res, size_t(j) * N + d, T_DT)");
    s = try repExact(a, s, "out[i * N + d] = T(metal::fma(post[i], y, acc));", "sushi_fc_st(out, size_t(i) * N + d, metal::fma(post[i], y, acc), T_DT);");
    return s;
}

fn srcMoeAct(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, k.MOE_ACT_SOURCE, "float gv = float(g[i]), uv = float(u[i]);", "float gv = sushi_fc_ld(g, i, T_DT), uv = sushi_fc_ld(u, i, T_DT);");
    s = try repExact(a, s, "out[i] = T(gv * (gv < 0.0f ? s : 1.0f - s) * uv * wts[row]);", "sushi_fc_st(out, i, gv * (gv < 0.0f ? s : 1.0f - s) * uv * wts[row], T_DT);");
    return s;
}

fn srcMoeCombine(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, k.MOE_COMBINE_SOURCE, "float(dn[size_t(inv[row * K + j]) * D + c])", "sushi_fc_ld(dn, size_t(inv[row * K + j]) * D + c, T_DT)");
    s = try repExact(a, s, "out[i] = T(acc + float(sh[i]));", "sushi_fc_st(out, i, acc + sushi_fc_ld(sh, i, T_DT), T_DT);");
    return s;
}

fn srcGate(a: std.mem.Allocator, _: usize) ![]const u8 {
    return repExact(a, k.GATE_SOURCE,
        \\using XElem = metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(x[0])>>>;
        \\using WElem = metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(w[0])>>>;
        \\const device WElem* wr = w + size_t(e) * D;
        \\if (nr == 1) {
        \\  const device XElem* xr = x + size_t(l0) * D;
        \\  float acc = 0.0f;
        \\  for (int k = int(lane) * 8; k < D; k += 256) {
        \\    const metal::vec<XElem, 4> x0 = *(const device metal::vec<XElem, 4>*)(xr + k);
        \\    const metal::vec<XElem, 4> x1 = *(const device metal::vec<XElem, 4>*)(xr + k + 4);
        \\    const metal::vec<WElem, 4> w0 = *(const device metal::vec<WElem, 4>*)(wr + k);
        \\    const metal::vec<WElem, 4> w1 = *(const device metal::vec<WElem, 4>*)(wr + k + 4);
        \\    acc += float(x0.x) * float(w0.x);
        \\    acc += float(x0.y) * float(w0.y);
        \\    acc += float(x0.z) * float(w0.z);
        \\    acc += float(x0.w) * float(w0.w);
        \\    acc += float(x1.x) * float(w1.x);
        \\    acc += float(x1.y) * float(w1.y);
        \\    acc += float(x1.z) * float(w1.z);
        \\    acc += float(x1.w) * float(w1.w);
        \\  }
        \\  acc = metal::simd_sum(acc);
        \\  if (lane == 0u) logits[size_t(l0) * E + e] = acc;
        \\  return;
        \\}
        \\float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        \\for (int k = int(lane) * 8; k < D; k += 256) {
        \\  const metal::vec<WElem, 4> w0 = *(const device metal::vec<WElem, 4>*)(wr + k);
        \\  const metal::vec<WElem, 4> w1 = *(const device metal::vec<WElem, 4>*)(wr + k + 4);
        \\  const float fw0x = float(w0.x), fw0y = float(w0.y), fw0z = float(w0.z), fw0w = float(w0.w);
        \\  const float fw1x = float(w1.x), fw1y = float(w1.y), fw1z = float(w1.z), fw1w = float(w1.w);
        \\  for (int r = 0; r < nr; ++r) {
        \\    const device XElem* xr = x + size_t(l0 + r) * D;
        \\    const metal::vec<XElem, 4> x0 = *(const device metal::vec<XElem, 4>*)(xr + k);
        \\    const metal::vec<XElem, 4> x1 = *(const device metal::vec<XElem, 4>*)(xr + k + 4);
        \\    acc[r] += float(x0.x) * fw0x;
        \\    acc[r] += float(x0.y) * fw0y;
        \\    acc[r] += float(x0.z) * fw0z;
        \\    acc[r] += float(x0.w) * fw0w;
        \\    acc[r] += float(x1.x) * fw1x;
        \\    acc[r] += float(x1.y) * fw1y;
        \\    acc[r] += float(x1.z) * fw1z;
        \\    acc[r] += float(x1.w) * fw1w;
        \\  }
        \\}
    ,
        \\const size_t w_row = size_t(e) * D;
        \\if (nr == 1) {
        \\  const size_t x_row = size_t(l0) * D;
        \\  float acc = 0.0f;
        \\  for (int k = int(lane) * 8; k < D; k += 256) {
        \\    const float4 x0 = sushi_fc_ld4(x, x_row + k, XT_DT);
        \\    const float4 x1 = sushi_fc_ld4(x, x_row + k + 4, XT_DT);
        \\    const float4 w0 = sushi_fc_ld4(w, w_row + k, WT_DT);
        \\    const float4 w1 = sushi_fc_ld4(w, w_row + k + 4, WT_DT);
        \\    acc += x0.x * w0.x;
        \\    acc += x0.y * w0.y;
        \\    acc += x0.z * w0.z;
        \\    acc += x0.w * w0.w;
        \\    acc += x1.x * w1.x;
        \\    acc += x1.y * w1.y;
        \\    acc += x1.z * w1.z;
        \\    acc += x1.w * w1.w;
        \\  }
        \\  acc = metal::simd_sum(acc);
        \\  if (lane == 0u) logits[size_t(l0) * E + e] = acc;
        \\  return;
        \\}
        \\float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        \\for (int k = int(lane) * 8; k < D; k += 256) {
        \\  const float4 w0 = sushi_fc_ld4(w, w_row + k, WT_DT);
        \\  const float4 w1 = sushi_fc_ld4(w, w_row + k + 4, WT_DT);
        \\  for (int r = 0; r < nr; ++r) {
        \\    const size_t x_row = size_t(l0 + r) * D;
        \\    const float4 x0 = sushi_fc_ld4(x, x_row + k, XT_DT);
        \\    const float4 x1 = sushi_fc_ld4(x, x_row + k + 4, XT_DT);
        \\    acc[r] += x0.x * w0.x;
        \\    acc[r] += x0.y * w0.y;
        \\    acc[r] += x0.z * w0.z;
        \\    acc[r] += x0.w * w0.w;
        \\    acc[r] += x1.x * w1.x;
        \\    acc[r] += x1.y * w1.y;
        \\    acc[r] += x1.z * w1.z;
        \\    acc[r] += x1.w * w1.w;
        \\  }
        \\}
    );
}

fn srcDenseF32x(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repAll(a, k.DENSE_F32X_SOURCE, "const auto xv = dsv41_ld4(x + x_off + k);", "const float4 xv = sushi_fc_ld4(x, x_off + k, OT_DT);");
    s = try repExact(a, s, "const auto wv = dsv41_ld4(w + w_off + k);", "const float4 wv = sushi_fc_ld4(w, w_off + k, W_DT);");
    s = try repExact(a, s, "const auto wv = dsv41_ld4(w + size_t(n0 + r) * K + k);", "const float4 wv = sushi_fc_ld4(w, size_t(n0 + r) * K + k, W_DT);");
    s = try repExact(a, s, "if (lane == 0u) out[size_t(l) * N + n0] = OT(v);", "if (lane == 0u) sushi_fc_st(out, size_t(l) * N + n0, v, OT_DT);");
    s = try repExact(a, s, "if (lane == 0u && n0 + r < N) out[size_t(l) * N + n0 + r] = OT(v);", "if (lane == 0u && n0 + r < N) sushi_fc_st(out, size_t(l) * N + n0 + r, v, OT_DT);");
    return s;
}

fn transformRopeTailBody(a: std.mem.Allocator, src: []const u8) ![]u8 {
    var s = try repExact(a, src, "float r = float(x[i]);", "float r = sushi_fc_ld(x, i, T_DT);");
    s = try repExact(a, s, "const float x1 = float(x[b]), x2 = float(x[b + 1]);", "const float x1 = sushi_fc_ld(x, b, T_DT), x2 = sushi_fc_ld(x, b + 1, T_DT);");
    s = try repExact(a, s, "r = float(T((c - head) % 2 == 0 ? x1 * cs - x2 * sn : x1 * sn + x2 * cs));", "r = sushi_fc_round((c - head) % 2 == 0 ? x1 * cs - x2 * sn : x1 * sn + x2 * cs, T_DT);");
    s = try repExact(a, s, "out[i] = OT(T(r));", "sushi_fc_st(out, i, sushi_fc_round(r, T_DT), OT_DT);");
    return s;
}

fn transformKvRowBody(a: std.mem.Allocator, src: []const u8, ring_out: bool) ![]u8 {
    var s = try repExact(a, src, "xs[i] = idx < D ? float(x[base + idx]) : 0.0f;", "xs[i] = idx < D ? sushi_fc_ld(x, base + idx, T_DT) : 0.0f;");
    s = try repExact(a, s, "r[i] = idx < D ? float(w[idx] * T(xs[i] * inv)) : 0.0f;", "r[i] = idx < D ? dsv41_fc_mul(sushi_fc_ld(w, idx, T_DT), sushi_fc_round(xs[i] * inv, T_DT), T_DT) : 0.0f;");
    s = try repExact(a, s, "r[i] = float(T(x1 * cs - x2 * sn));", "r[i] = sushi_fc_round(x1 * cs - x2 * sn, T_DT);");
    s = try repExact(a, s, "r[i + 1] = float(T(x1 * sn + x2 * cs));", "r[i + 1] = sushi_fc_round(x1 * sn + x2 * cs, T_DT);");
    if (ring_out) {
        s = try repExact(a, s, "for (int i = 0; i < 4; ++i) if (int(t) * 4 + i < D) out[base + int(t) * 4 + i] = T(r[i]);", "const size_t out_row = size_t(int(pos[l]) % cap) * D;\nfor (int i = 0; i < 4; ++i) if (int(t) * 4 + i < D) sushi_fc_st(out, out_row + int(t) * 4 + i, r[i], T_DT);");
    } else {
        s = try repExact(a, s, "for (int i = 0; i < 4; ++i) if (int(t) * 4 + i < D) out[base + int(t) * 4 + i] = T(r[i]);", "for (int i = 0; i < 4; ++i) if (int(t) * 4 + i < D) sushi_fc_st(out, base + int(t) * 4 + i, r[i], T_DT);");
    }
    return s;
}

fn transformRopeTailIpBody(a: std.mem.Allocator, src: []const u8) ![]u8 {
    var s = try repExact(a, src, "const float x1 = float(qout[off]), x2 = float(qout[off + 1]);", "const float x1 = sushi_fc_ld(qout, off, T_DT), x2 = sushi_fc_ld(qout, off + 1, T_DT);");
    s = try repExact(a, s, "qout[off]     = T(x1 * cs - x2 * sn);", "sushi_fc_st(qout, off, x1 * cs - x2 * sn, T_DT);");
    s = try repExact(a, s, "qout[off + 1] = T(x1 * sn + x2 * cs);", "sushi_fc_st(qout, off + 1, x1 * sn + x2 * cs, T_DT);");
    return s;
}

fn srcRopeTail(a: std.mem.Allocator, _: usize) ![]const u8 {
    return transformRopeTailBody(a, k.ROPE_TAIL_SOURCE);
}

fn srcKvRow(a: std.mem.Allocator, _: usize) ![]const u8 {
    return transformKvRowBody(a, k.KV_ROW_SOURCE, false);
}

fn srcRopeKv(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repAll(a, k.ROPE_KV_SOURCE, "const device T* x =", "const device uint8_t* x =");
    s = try repAll(a, s, "device T* out =", "device uint8_t* out =");
    s = try transformKvRowBody(a, s, false);
    s = try transformRopeTailBody(a, s);
    return s;
}

fn srcRopeKvRing(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repAll(a, k.ROPE_KV_RING_SOURCE, "const device T* x =", "const device uint8_t* x =");
    s = try repExact(a, s, "device T* out = rout + ptrdiff_t(int(pos[l]) % cap - l) * D;", "device uint8_t* out = rout;");
    s = try repExact(a, s, "device T* out = qout;", "device uint8_t* out = qout;");
    s = try repExact(a, s, "const int U = D * sizeof(T) / 16;", "const int U = D * dsv41_fc_elem_bytes(T_DT) / 16;");
    s = try transformKvRowBody(a, s, true);
    s = try transformRopeTailBody(a, s);
    return s;
}

fn srcRopeTailIp(a: std.mem.Allocator, _: usize) ![]const u8 {
    return transformRopeTailIpBody(a, k.ROPE_TAIL_IP_SOURCE);
}

fn srcKvRowRingIp(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, k.KV_ROW_RING_IP_SOURCE, "const device T* x = kx;", "const device uint8_t* x = kx;");
    s = try repExact(a, s, "device T* out = rout + ptrdiff_t(int(pos[l]) % cap - l) * D;", "device uint8_t* out = rout;");
    return transformKvRowBody(a, s, true);
}

fn srcRopeKvRingIp(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, k.ROPE_KV_RING_IP_SOURCE, "const device T* x = kx;", "const device uint8_t* x = kx;");
    s = try repExact(a, s, "device T* out = rout + ptrdiff_t(int(pos[l]) % cap - l) * D;", "device uint8_t* out = rout;");
    s = try transformKvRowBody(a, s, true);
    return transformRopeTailIpBody(a, s);
}

fn srcKvRowRingIpBatch(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, mj.KV_ROW_RING_IP_BATCH_SOURCE, "const device T* x = kx;", "const device uint8_t* x = kx;");
    s = try repExact(a, s, "device T* rout = r0;", "device uint8_t* rout = r0;");
    s = try repExact(a, s, "device T* out = rout + ptrdiff_t(int(pos[l]) % cap - l) * D;", "device uint8_t* out = rout;");
    return transformKvRowBody(a, s, true);
}

fn transformAttnDecBody(a: std.mem.Allocator, raw: []const u8, packed_comp: bool, is_dec: bool, is_span: bool) ![]u8 {
    var s = try repExact(a, raw, "qv[v] = float(q[(size_t(i) * H + h) * D + lane * V + v]);", "qv[v] = sushi_fc_ld(q, (size_t(i) * H + h) * D + lane * V + v, QT_DT);");
    if (packed_comp) {
        s = try repExact(a, s,
            \\    const device KT* rp = ring + size_t((lo + t) % cap) * D + lane * V;
            \\    if (V % 4 == 0) {
            \\      #pragma clang loop unroll(full)
            \\      for (int v = 0; v + 4 <= V_CAP; v += 4) {
            \\        if (v + 4 > V) break;
            \\        const metal::vec<KT, 4> u = *(const device metal::vec<KT, 4>*)(rp + v);
            \\        kv[v] = float(u.x); kv[v + 1] = float(u.y); kv[v + 2] = float(u.z); kv[v + 3] = float(u.w);
            \\      }
            \\    } else {
            \\      #pragma clang loop unroll(full)
            \\      for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; kv[v] = float(rp[v]); }
            \\    }
        ,
            \\    const size_t rp_off = size_t((lo + t) % cap) * D + lane * V;
            \\    if (V % 4 == 0) {
            \\      #pragma clang loop unroll(full)
            \\      for (int v = 0; v + 4 <= V_CAP; v += 4) {
            \\        if (v + 4 > V) break;
            \\        const float4 u = sushi_fc_ld4(ring, rp_off + v, KT_DT);
            \\        kv[v] = u.x; kv[v + 1] = u.y; kv[v + 2] = u.z; kv[v + 3] = u.w;
            \\      }
            \\    } else {
            \\      #pragma clang loop unroll(full)
            \\      for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; kv[v] = sushi_fc_ld(ring, rp_off + v, KT_DT); }
            \\    }
        );
        s = try repExact(a, s, "kv[2 * bi] = float(KT((byte & 8u) ? -lv : lv));", "kv[2 * bi] = sushi_fc_round((byte & 8u) ? -lv : lv, KT_DT);");
        s = try repExact(a, s, "kv[2 * bi + 1] = float(KT((byte & 128u) ? -hv : hv));", "kv[2 * bi + 1] = sushi_fc_round((byte & 128u) ? -hv : hv, KT_DT);");
        s = try repExact(a, s, "kv[2 * b] = float(KT((byte & 8u) ? -lv : lv));", "kv[2 * b] = sushi_fc_round((byte & 8u) ? -lv : lv, KT_DT);");
        s = try repExact(a, s, "kv[2 * b + 1] = float(KT((byte & 128u) ? -hv : hv));", "kv[2 * b + 1] = sushi_fc_round((byte & 128u) ? -hv : hv, KT_DT);");
    } else {
        s = try repExact(a, s,
            \\  const device KT* row;
            \\  if (t < nw) row = ring + size_t((lo + t) % cap) * D;
            \\  else {
            \\    const int c = topk[i * K + t - nw];
            \\    if (c < 0 || c >= nc) continue;
            \\    row = comp + size_t(c) * D;
            \\  }
            \\  const device KT* rp = row + lane * V;
            \\  if (V % 4 == 0) {
            \\    #pragma clang loop unroll(full)
            \\    for (int v = 0; v + 4 <= V_CAP; v += 4) {
            \\      if (v + 4 > V) break;
            \\      const metal::vec<KT, 4> u = *(const device metal::vec<KT, 4>*)(rp + v);
            \\      kv[v] = float(u.x); kv[v + 1] = float(u.y); kv[v + 2] = float(u.z); kv[v + 3] = float(u.w);
            \\    }
            \\  } else {
            \\    #pragma clang loop unroll(full)
            \\    for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; kv[v] = float(rp[v]); }
            \\  }
        ,
            \\  const device uint8_t* row_buf = (t < nw) ? ring : comp;
            \\  size_t row_off;
            \\  if (t < nw) row_off = size_t((lo + t) % cap) * D;
            \\  else {
            \\    const int c = topk[i * K + t - nw];
            \\    if (c < 0 || c >= nc) continue;
            \\    row_off = size_t(c) * D;
            \\  }
            \\  const size_t rp_off = row_off + lane * V;
            \\  if (V % 4 == 0) {
            \\    #pragma clang loop unroll(full)
            \\    for (int v = 0; v + 4 <= V_CAP; v += 4) {
            \\      if (v + 4 > V) break;
            \\      const float4 u = sushi_fc_ld4(row_buf, rp_off + v, KT_DT);
            \\      kv[v] = u.x; kv[v + 1] = u.y; kv[v + 2] = u.z; kv[v + 3] = u.w;
            \\    }
            \\  } else {
            \\    #pragma clang loop unroll(full)
            \\    for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; kv[v] = sushi_fc_ld(row_buf, rp_off + v, KT_DT); }
            \\  }
        );
    }
    if (is_dec) {
        s = try repExact(a, s, "float M = sink[h];", "float M = sushi_fc_ld(sink, h, ST_DT);");
        s = try repExact(a, s, "float total = metal::precise::exp(sink[h] - M);", "float total = metal::precise::exp(sushi_fc_ld(sink, h, ST_DT) - M);");
        s = try repExact(a, s, "OT ov = dsv41_unrope<OT>(OT(o / total), d, p0 + i, freqs, RD, D);", "float ov = dsv41_unrope_fc(sushi_fc_round(o / total, OT_DT), d, p0 + i, freqs, RD, D, OT_DT);");
        s = try repExact(a, s, "if (QAT != 0) ov = dsv41_fp8_store<OT>(ov);", "if (QAT != 0) ov = dsv41_fp8_store_fc(ov, OT_DT);");
        if (is_span) {
            s = try repExact(a, s, "out[dsv41_head_at(meta[7] + i, h, H, meta[1], OG) * D + d] = ov;", "sushi_fc_st(out, dsv41_head_at(meta[7] + i, h, H, meta[1], OG) * D + d, ov, OT_DT);");
        } else {
            s = try repExact(a, s, "out[dsv41_head_at(i, h, H, meta[1], OG) * D + d] = ov;", "sushi_fc_st(out, dsv41_head_at(i, h, H, meta[1], OG) * D + d, ov, OT_DT);");
        }
    }
    return s;
}

fn srcAttnDec(a: std.mem.Allocator, arg: usize) ![]const u8 {
    return switch (arg) {
        0 => transformAttnDecBody(a, k.ATTN_DEC_SOURCE, false, true, false),
        1 => transformAttnDecBody(a, k.ATTN_DEC_RIDE_SOURCE, false, true, false),
        2 => transformAttnDecBody(a, k.ATTN_SPLIT_SOURCE, false, false, false),
        3 => transformAttnDecBody(a, k.ATTN_SPLIT_RIDE_SOURCE, false, false, false),
        4 => transformAttnDecBody(a, k.ATTN_DEC_PACKED_SOURCE, true, true, false),
        5 => transformAttnDecBody(a, k.ATTN_DEC_PACKED_RIDE_SOURCE, true, true, false),
        6 => transformAttnDecBody(a, k.ATTN_SPLIT_PACKED_SOURCE, true, false, false),
        7 => transformAttnDecBody(a, k.ATTN_SPLIT_PACKED_RIDE_SOURCE, true, false, false),
        8 => transformAttnDecBody(a, mj.ATTN_DEC_SPAN_SOURCE, false, true, true),
        9 => transformAttnDecBody(a, mj.ATTN_DEC_PACKED_SPAN_SOURCE, true, true, true),
        else => unreachable,
    };
}

fn srcAttnMerge(a: std.mem.Allocator, arg: usize) ![]const u8 {
    const is_span = arg == 1;
    var s = try repExact(a, if (is_span) mj.ATTN_MERGE_SPAN_SOURCE else k.ATTN_MERGE_SOURCE, "const float sk = float(sink[h]);", "const float sk = sushi_fc_ld(sink, h, ST_DT);");
    s = try repExact(a, s, "float v0 = float(OT(o2.x / total));", "float v0 = sushi_fc_round(o2.x / total, OT_DT);");
    s = try repExact(a, s, "float v1 = float(OT(o2.y / total));", "float v1 = sushi_fc_round(o2.y / total, OT_DT);");
    s = try repExact(a, s, "v0 = float(OT(x1 * cs - x2 * sn));", "v0 = sushi_fc_round(x1 * cs - x2 * sn, OT_DT);");
    s = try repExact(a, s, "v1 = float(OT(x1 * sn + x2 * cs));", "v1 = sushi_fc_round(x1 * sn + x2 * cs, OT_DT);");
    s = try repExact(a, s, "v0 = float(static_cast<OT>(qat_round<0>(v0, s)));", "v0 = sushi_fc_round(qat_round<0>(v0, s), OT_DT);");
    s = try repExact(a, s, "v1 = float(static_cast<OT>(qat_round<0>(v1, s)));", "v1 = sushi_fc_round(qat_round<0>(v1, s), OT_DT);");
    if (is_span) {
        s = try repExact(a, s, "*(device metal::vec<OT, 2>*)(out + dsv41_head_at(meta[7] + i, h, H, meta[1], OG) * D + c0) = metal::vec<OT, 2>(OT(v0), OT(v1));", "dsv41_fc_st2(out, dsv41_head_at(meta[7] + i, h, H, meta[1], OG) * D + c0, v0, v1, OT_DT);");
    } else {
        s = try repExact(a, s, "*(device metal::vec<OT, 2>*)(out + dsv41_head_at(i, h, H, meta[1], OG) * D + c0) = metal::vec<OT, 2>(OT(v0), OT(v1));", "dsv41_fc_st2(out, dsv41_head_at(i, h, H, meta[1], OG) * D + c0, v0, v1, OT_DT);");
    }
    return s;
}

fn srcAttnSoftmax(a: std.mem.Allocator, _: usize) ![]const u8 {
    return repExact(a, k.ATTN_SOFTMAX_SOURCE, "const float sk = sink[h];", "const float sk = sushi_fc_ld(sink, h, ST_DT);");
}

fn srcAttnFused(a: std.mem.Allocator, arg: usize) ![]const u8 {
    var s = try repExact(a, if (arg == 0) k.ATTN_FUSED_SOURCE else k.ATTN_FUSED_FP4_SOURCE, "float m = sink[h0 + hh], lsum = 1.0f;", "float m = sushi_fc_ld(sink, h0 + hh, ST_DT), lsum = 1.0f;");
    s = try repExact(a, s, "v[d][0] = float(OT(e[0] * inv));", "v[d][0] = sushi_fc_round(e[0] * inv, OT_DT);");
    s = try repExact(a, s, "v[d][1] = float(OT(e[1] * inv));", "v[d][1] = sushi_fc_round(e[1] * inv, OT_DT);");
    s = try repExact(a, s, "dsv41_rope_pair<OT>(v[d][0], v[d][1], meta[4] + l, freqs[(c - (D - RD)) / 2]);", "dsv41_rope_pair_fc(v[d][0], v[d][1], meta[4] + l, freqs[(c - (D - RD)) / 2], OT_DT);");
    s = try repExact(a, s, "v[d][0] = float(static_cast<OT>(qat_round<0>(v[d][0], sc)));", "v[d][0] = sushi_fc_round(qat_round<0>(v[d][0], sc), OT_DT);");
    s = try repExact(a, s, "v[d][1] = float(static_cast<OT>(qat_round<0>(v[d][1], sc)));", "v[d][1] = sushi_fc_round(qat_round<0>(v[d][1], sc), OT_DT);");
    s = try repExact(a, s,
        \\      device OT* dst = out + (size_t(flat / GIN) * meta[5] + meta[6] + l) * GIN + flat % GIN;
        \\      dst[0] = OT(v[d][0]);
        \\      dst[1] = OT(v[d][1]);
    ,
        \\      const size_t dst_off = (size_t(flat / GIN) * meta[5] + meta[6] + l) * GIN + flat % GIN;
        \\      sushi_fc_st(out, dst_off, v[d][0], OT_DT);
        \\      sushi_fc_st(out, dst_off + 1, v[d][1], OT_DT);
    );
    s = try repExact(a, s,
        \\    device OT* dst = out + (size_t(l) * H + head) * D + d0 + fn;
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT_CAP; ++d) {
        \\      if (d >= DT) break;
        \\      const auto e = o[r][d].thread_elements();
        \\      dst[d * 8] = OT(e[0] * inv);
        \\      dst[d * 8 + 1] = OT(e[1] * inv);
        \\    }
    ,
        \\    const size_t dst_off = (size_t(l) * H + head) * D + d0 + fn;
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT_CAP; ++d) {
        \\      if (d >= DT) break;
        \\      const auto e = o[r][d].thread_elements();
        \\      sushi_fc_st(out, dst_off + d * 8, e[0] * inv, OT_DT);
        \\      sushi_fc_st(out, dst_off + d * 8 + 1, e[1] * inv, OT_DT);
        \\    }
    );
    return s;
}

fn srcAttnNax(a: std.mem.Allocator, arg: usize) ![]const u8 {
    var s = try repExact(a, if (arg == 0) k.ATTN_NAX_SOURCE else k.ATTN_NAX_FP4_SOURCE, "float m = float(sink[h0 + hh]) * LOG2E, lsum = 1.0f;", "float m = sushi_fc_ld(sink, h0 + hh, ST_DT) * LOG2E, lsum = 1.0f;");
    s = try repExact(a, s, "for (int j = 0; j < 4; ++j) v[f][j] = float(OT(o[hb][f * 8 + hs * 4 + j] * inv));", "for (int j = 0; j < 4; ++j) v[f][j] = sushi_fc_round(o[hb][f * 8 + hs * 4 + j] * inv, OT_DT);");
    s = try repExact(a, s, "dsv41_rope_pair<OT>(v[f][p * 2], v[f][p * 2 + 1], meta[4] + l, freqs[(c - (D - RD)) / 2]);", "dsv41_rope_pair_fc(v[f][p * 2], v[f][p * 2 + 1], meta[4] + l, freqs[(c - (D - RD)) / 2], OT_DT);");
    s = try repExact(a, s, "for (int j = 0; j < 4; ++j) v[f][j] = float(static_cast<OT>(qat_round<0>(v[f][j], sc)));", "for (int j = 0; j < 4; ++j) v[f][j] = sushi_fc_round(qat_round<0>(v[f][j], sc), OT_DT);");
    s = try repExact(a, s,
        \\        device OT* dst = out + (size_t(flat / GIN) * meta[5] + meta[6] + l) * GIN + flat % GIN;
        \\        *(device metal::vec<OT, 4>*)dst = metal::vec<OT, 4>(OT(v[f][0]), OT(v[f][1]), OT(v[f][2]), OT(v[f][3]));
    ,
        \\        const size_t dst_off = (size_t(flat / GIN) * meta[5] + meta[6] + l) * GIN + flat % GIN;
        \\        sushi_fc_st4(out, dst_off, float4(v[f][0], v[f][1], v[f][2], v[f][3]), OT_DT);
    );
    s = try repExact(a, s,
        \\      device OT* dst = out + (size_t(l) * H + head) * D + d0 + cc0;
        \\      #pragma clang loop unroll(full)
        \\      for (int f = 0; f < OF_CAP; ++f) {
        \\        if (f >= OF) break;
        \\        *(device metal::vec<OT, 4>*)(dst + f * 16) = metal::vec<OT, 4>(
        \\          OT(o[hb][f * 8 + hs * 4 + 0] * inv), OT(o[hb][f * 8 + hs * 4 + 1] * inv),
        \\          OT(o[hb][f * 8 + hs * 4 + 2] * inv), OT(o[hb][f * 8 + hs * 4 + 3] * inv));
        \\      }
    ,
        \\      const size_t dst_off = (size_t(l) * H + head) * D + d0 + cc0;
        \\      #pragma clang loop unroll(full)
        \\      for (int f = 0; f < OF_CAP; ++f) {
        \\        if (f >= OF) break;
        \\        sushi_fc_st4(out, dst_off + f * 16, float4(
        \\          o[hb][f * 8 + hs * 4 + 0] * inv, o[hb][f * 8 + hs * 4 + 1] * inv,
        \\          o[hb][f * 8 + hs * 4 + 2] * inv, o[hb][f * 8 + hs * 4 + 3] * inv), OT_DT);
        \\      }
    );
    return s;
}

fn srcAttnDecNax(a: std.mem.Allocator, arg: usize) ![]const u8 {
    const raw: []const u8 = switch (arg) {
        0 => k.ATTN_DEC_NAX_SOURCE,
        1 => k.ATTN_DEC_NAX_RIDE_SOURCE,
        2 => k.ATTN_DEC_NAX_PACKED_SOURCE,
        3 => k.ATTN_DEC_NAX_PACKED_RIDE_SOURCE,
        4 => mj.ATTN_DEC_NAX_SPAN_SOURCE,
        5 => mj.ATTN_DEC_NAX_PACKED_SPAN_SOURCE,
        else => unreachable,
    };
    const is_span = arg >= 4;
    var s = try repExact(a, raw, "float m = float(sink[h0 + hh]) * LOG2E, lsum = 1.0f;", "float m = sushi_fc_ld(sink, h0 + hh, ST_DT) * LOG2E, lsum = 1.0f;");
    s = try repExact(a, s, "for (int j = 0; j < 4; ++j) v[f][j] = float(OT(o[f * 8 + hs * 4 + j] * inv));", "for (int j = 0; j < 4; ++j) v[f][j] = sushi_fc_round(o[f * 8 + hs * 4 + j] * inv, OT_DT);");
    s = try repExact(a, s, "dsv41_rope_pair<OT>(v[f][p * 2], v[f][p * 2 + 1], pos, freqs[(c - (D - RD)) / 2]);", "dsv41_rope_pair_fc(v[f][p * 2], v[f][p * 2 + 1], pos, freqs[(c - (D - RD)) / 2], OT_DT);");
    s = try repExact(a, s, "for (int j = 0; j < 4; ++j) v[f][j] = float(static_cast<OT>(qat_round<0>(v[f][j], sc)));", "for (int j = 0; j < 4; ++j) v[f][j] = sushi_fc_round(qat_round<0>(v[f][j], sc), OT_DT);");
    if (is_span) {
        s = try repExact(a, s,
            \\  device OT* dst_head = out + dsv41_head_at(meta[7] + l, head, H, meta[1], OG) * D + d0 + cc0;
            \\  #pragma clang loop unroll(full)
            \\  for (int f = 0; f < OF_CAP; ++f) {
            \\    if (f >= OF) break;
            \\    *(device metal::vec<OT, 4>*)(dst_head + f * 16) = metal::vec<OT, 4>(OT(v[f][0]), OT(v[f][1]), OT(v[f][2]), OT(v[f][3]));
            \\  }
        ,
            \\  const size_t dst_off = dsv41_head_at(meta[7] + l, head, H, meta[1], OG) * D + d0 + cc0;
            \\  #pragma clang loop unroll(full)
            \\  for (int f = 0; f < OF_CAP; ++f) {
            \\    if (f >= OF) break;
            \\    sushi_fc_st4(out, dst_off + f * 16, float4(v[f][0], v[f][1], v[f][2], v[f][3]), OT_DT);
            \\  }
        );
    } else {
        s = try repExact(a, s,
            \\  device OT* dst_head = out + dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + cc0;
            \\  #pragma clang loop unroll(full)
            \\  for (int f = 0; f < OF_CAP; ++f) {
            \\    if (f >= OF) break;
            \\    *(device metal::vec<OT, 4>*)(dst_head + f * 16) = metal::vec<OT, 4>(OT(v[f][0]), OT(v[f][1]), OT(v[f][2]), OT(v[f][3]));
            \\  }
        ,
            \\  const size_t dst_off = dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + cc0;
            \\  #pragma clang loop unroll(full)
            \\  for (int f = 0; f < OF_CAP; ++f) {
            \\    if (f >= OF) break;
            \\    sushi_fc_st4(out, dst_off + f * 16, float4(v[f][0], v[f][1], v[f][2], v[f][3]), OT_DT);
            \\  }
        );
    }
    return s;
}

fn srcAttnDecNaxMq(a: std.mem.Allocator, arg: usize) ![]const u8 {
    const raw: []const u8 = if (arg == 0) mj.ATTN_DEC_NAX_SPAN_MQ_SOURCE else mj.ATTN_DEC_NAX_PACKED_SPAN_MQ_SOURCE;
    var s = try repExact(a, raw, "const float sink_val = float(sink[h0 + hh]) * LOG2E;", "const float sink_val = sushi_fc_ld(sink, h0 + hh, ST_DT) * LOG2E;");
    s = try repExact(a, s, "for (int j = 0; j < 4; ++j) v[f][j] = float(OT(o[qi][f * 8 + hs * 4 + j] * inv));", "for (int j = 0; j < 4; ++j) v[f][j] = sushi_fc_round(o[qi][f * 8 + hs * 4 + j] * inv, OT_DT);");
    s = try repExact(a, s, "dsv41_rope_pair<OT>(v[f][p * 2], v[f][p * 2 + 1], q_pos, freqs[(c - (D - RD)) / 2]);", "dsv41_rope_pair_fc(v[f][p * 2], v[f][p * 2 + 1], q_pos, freqs[(c - (D - RD)) / 2], OT_DT);");
    s = try repExact(a, s, "for (int j = 0; j < 4; ++j) v[f][j] = float(static_cast<OT>(qat_round<0>(v[f][j], sc)));", "for (int j = 0; j < 4; ++j) v[f][j] = sushi_fc_round(qat_round<0>(v[f][j], sc), OT_DT);");
    s = try repExact(a, s,
        \\    device OT* dst_head = out + dsv41_head_at(meta[7] + ql, head, H, meta[1], OG) * D + d0 + cc0;
        \\    #pragma clang loop unroll(full)
        \\    for (int f = 0; f < 2; ++f) {
        \\      *(device metal::vec<OT, 4>*)(dst_head + f * 16) = metal::vec<OT, 4>(OT(v[f][0]), OT(v[f][1]), OT(v[f][2]), OT(v[f][3]));
        \\    }
    ,
        \\    const size_t dst_off = dsv41_head_at(meta[7] + ql, head, H, meta[1], OG) * D + d0 + cc0;
        \\    #pragma clang loop unroll(full)
        \\    for (int f = 0; f < 2; ++f) {
        \\      sushi_fc_st4(out, dst_off + f * 16, float4(v[f][0], v[f][1], v[f][2], v[f][3]), OT_DT);
        \\    }
    );
    return s;
}

fn srcAttnDsparkNax(a: std.mem.Allocator, arg: usize) ![]const u8 {
    return repExact(a, if (arg == 0) k.ATTN_DSPARK_NAX_SOURCE else k.ATTN_DSPARK_NAX_RIDE_SOURCE, "float m = float(sink[h0 + hh]) * LOG2E, lsum = 1.0f;", "float m = sushi_fc_ld(sink, h0 + hh, ST_DT) * LOG2E, lsum = 1.0f;");
}

fn srcIdxPacked(a: std.mem.Allocator, arg: usize) ![]const u8 {
    return repExact(a, if (arg == 0) k.IDX_SCORE_PACKED_SOURCE else k.IDX_GATHER_SOURCE, "float(w[l * IH + h])", "sushi_fc_ld(w, size_t(l) * IH + h, W_DT)");
}

fn srcIdxQprep(a: std.mem.Allocator, _: usize) ![]const u8 {
    return repExact(a, k.IDX_NAX_PREP_SOURCE, "float(w[size_t(l) * 32 + t])", "sushi_fc_ld(w, size_t(l) * 32 + t, W_DT)");
}

fn srcIdxNax(a: std.mem.Allocator, arg: usize) ![]const u8 {
    var s = try repExact(a, if (arg == 0) k.IDX_NAX_SOURCE else k.IDX_NAX_GATHER_SOURCE, "float(w[size_t(l) * 32 + lane])", "sushi_fc_ld(w, size_t(l) * 32 + lane, W_DT)");
    s = try repExact(a, s, "dsv41_idx_scalar(qf, codes, scales, w, wsc, l, mykey)", "dsv41_idx_scalar_fc(qf, codes, scales, w, wsc, l, mykey, W_DT)");
    return s;
}

fn srcIdxTile(a: std.mem.Allocator, _: usize) ![]const u8 {
    return repExact(a, sparse.IDX_TILE_SOURCE, "float(w[size_t(l) * IH + tid])", "sushi_fc_ld(w, size_t(l) * IH + tid, WDT_DT)");
}

fn srcIdxTileNax(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, sparse.IDX_TILE_NAX_SOURCE, "w0 = float(w[wb + r0]) * sc;", "w0 = sushi_fc_ld(w, wb + r0, WDT_DT) * sc;");
    s = try repExact(a, s, "w1 = float(w[wb + r0 + 8]) * sc;", "w1 = sushi_fc_ld(w, wb + r0 + 8, WDT_DT) * sc;");
    s = try repExact(a, s, "w2 = float(w[wb + r0 + 16]) * sc;", "w2 = sushi_fc_ld(w, wb + r0 + 16, WDT_DT) * sc;");
    s = try repExact(a, s, "w3 = float(w[wb + r0 + 24]) * sc;", "w3 = sushi_fc_ld(w, wb + r0 + 24, WDT_DT) * sc;");
    return s;
}

fn srcMarkovRow(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, k.MARKOV_ROW_SOURCE, "const device T* me = embed + size_t(prev[0]) * R;", "const size_t me_off = size_t(prev[0]) * R;");
    s = try repExact(a, s, "t_me[j] = float(me[j]);", "t_me[j] = sushi_fc_ld(embed, me_off + j, T_DT);");
    s = try repExact(a, s, "const device T* w = head + size_t(v) * R;", "const size_t w_off = size_t(v) * R;");
    s = try repExact(a, s,
        \\        const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(w + j);
        \\        const float4 mv = *(const threadgroup float4*)(t_me + j);
        \\        s = metal::fma(float4(float(wv.x), float(wv.y), float(wv.z), float(wv.w)), mv, s);
    ,
        \\        const float4 wv = sushi_fc_ld4(head, w_off + j, T_DT);
        \\        const float4 mv = *(const threadgroup float4*)(t_me + j);
        \\        s = metal::fma(wv, mv, s);
    );
    s = try repExact(a, s,
        \\      for (; j + 4 <= R; j += 4) s = metal::fma(float4(float(w[j]), float(w[j + 1]), float(w[j + 2]), float(w[j + 3])), *(const threadgroup float4*)(t_me + j), s);
        \\      for (; j < R; ++j) s.x = metal::fma(float(w[j]), t_me[j], s.x);
    ,
        \\      for (; j + 4 <= R; j += 4) s = metal::fma(float4(sushi_fc_ld(head, w_off + j, T_DT), sushi_fc_ld(head, w_off + j + 1, T_DT), sushi_fc_ld(head, w_off + j + 2, T_DT), sushi_fc_ld(head, w_off + j + 3, T_DT)), *(const threadgroup float4*)(t_me + j), s);
        \\      for (; j < R; ++j) s.x = metal::fma(sushi_fc_ld(head, w_off + j, T_DT), t_me[j], s.x);
    );
    s = try repExact(a, s,
        \\        const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(w + j);
        \\        const metal::vec<T, 4> mv = *(const device metal::vec<T, 4>*)(me + j);
        \\        s = metal::fma(float4(float(wv.x), float(wv.y), float(wv.z), float(wv.w)), float4(float(mv.x), float(mv.y), float(mv.z), float(mv.w)), s);
    ,
        \\        const float4 wv = sushi_fc_ld4(head, w_off + j, T_DT);
        \\        const float4 mv = sushi_fc_ld4(embed, me_off + j, T_DT);
        \\        s = metal::fma(wv, mv, s);
    );
    s = try repExact(a, s,
        \\      for (; j + 4 <= R; j += 4) s = metal::fma(float4(float(w[j]), float(w[j + 1]), float(w[j + 2]), float(w[j + 3])), float4(float(me[j]), float(me[j + 1]), float(me[j + 2]), float(me[j + 3])), s);
        \\      for (; j < R; ++j) s.x = metal::fma(float(w[j]), float(me[j]), s.x);
    ,
        \\      for (; j + 4 <= R; j += 4) s = metal::fma(float4(sushi_fc_ld(head, w_off + j, T_DT), sushi_fc_ld(head, w_off + j + 1, T_DT), sushi_fc_ld(head, w_off + j + 2, T_DT), sushi_fc_ld(head, w_off + j + 3, T_DT)), float4(sushi_fc_ld(embed, me_off + j, T_DT), sushi_fc_ld(embed, me_off + j + 1, T_DT), sushi_fc_ld(embed, me_off + j + 2, T_DT), sushi_fc_ld(embed, me_off + j + 3, T_DT)), s);
        \\      for (; j < R; ++j) s.x = metal::fma(sushi_fc_ld(head, w_off + j, T_DT), sushi_fc_ld(embed, me_off + j, T_DT), s.x);
    );
    s = try repExact(a, s, "const float xv = i < D ? float(hout[size_t(k) * D + i]) : (R <= 512 ? t_me[i - D] : float(me[i - D]));", "const float xv = i < D ? sushi_fc_ld(hout, size_t(k) * D + i, HT_DT) : (R <= 512 ? t_me[i - D] : sushi_fc_ld(embed, me_off + (i - D), T_DT));");
    return s;
}

fn srcMarkovRowBatch(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, k.MARKOV_ROW_BATCH_SOURCE,
        \\  const device T* me = embed + size_t(prevs[r]) * R;
        \\  for (int j = int(tid); j < R; j += TG) t_me[r * 256 + j] = float(me[j]);
    ,
        \\  const size_t me_off = size_t(prevs[r]) * R;
        \\  for (int j = int(tid); j < R; j += TG) t_me[r * 256 + j] = sushi_fc_ld(embed, me_off + j, T_DT);
    );
    s = try repExact(a, s, "const device T* w = head + size_t(v) * R;", "const size_t w_off = size_t(v) * R;");
    s = try repExact(a, s,
        \\      const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(w + j);
        \\      const float4 wf = float4(float(wv.x), float(wv.y), float(wv.z), float(wv.w));
    ,
        \\      const float4 wf = sushi_fc_ld4(head, w_off + j, T_DT);
    );
    s = try repExact(a, s, "const float4 wf = float4(float(w[j]), float(w[j + 1]), float(w[j + 2]), float(w[j + 3]));", "const float4 wf = float4(sushi_fc_ld(head, w_off + j, T_DT), sushi_fc_ld(head, w_off + j + 1, T_DT), sushi_fc_ld(head, w_off + j + 2, T_DT), sushi_fc_ld(head, w_off + j + 3, T_DT));");
    s = try repExact(a, s, "const float wf = float(w[j]);", "const float wf = sushi_fc_ld(head, w_off + j, T_DT);");
    s = try repExact(a, s, "const float xv = i < D ? float(hout[size_t(rk) * D + i]) : t_me[r * 256 + (i - D)];", "const float xv = i < D ? sushi_fc_ld(hout, size_t(rk) * D + i, HT_DT) : t_me[r * 256 + (i - D)];");
    return s;
}

fn srcHcStageFast(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, k.HC_STAGE_FAST_SOURCE, "const device T* xr = x + size_t(l) * 4 * D;", "const size_t x_off = size_t(l) * 4 * D;");
    s = try repExact(a, s, "T hv[8][4];", "float hv[8][4];");
    s = try repExact(a, s,
        \\      const metal::vec<T, 4> x0 = *(const device metal::vec<T, 4>*)(xr + d);
        \\      const metal::vec<T, 4> x1 = *(const device metal::vec<T, 4>*)(xr + D + d);
        \\      const metal::vec<T, 4> x2 = *(const device metal::vec<T, 4>*)(xr + 2 * D + d);
        \\      const metal::vec<T, 4> x3 = *(const device metal::vec<T, 4>*)(xr + 3 * D + d);
        \\      #pragma clang loop unroll(full)
        \\      for (int k = 0; k < 4; ++k) {
        \\        const float v0 = float(x0[k]), v1 = float(x1[k]), v2 = float(x2[k]), v3 = float(x3[k]);
        \\        if (RBLK != 1) {
        \\          sq0 = metal::fma(v0, v0, sq0);
        \\          sq1 = metal::fma(v1, v1, sq1);
        \\          sq2 = metal::fma(v2, v2, sq2);
        \\          sq3 = metal::fma(v3, v3, sq3);
        \\        }
        \\        const T h = T(cp[0] * v0 + cp[1] * v1 + cp[2] * v2 + cp[3] * v3);
        \\        hv[c][k] = h;
        \\        ss += float(h) * float(h);
        \\      }
    ,
        \\      const float4 x0 = sushi_fc_ld4(x, x_off + d, T_DT);
        \\      const float4 x1 = sushi_fc_ld4(x, x_off + D + d, T_DT);
        \\      const float4 x2 = sushi_fc_ld4(x, x_off + 2 * D + d, T_DT);
        \\      const float4 x3 = sushi_fc_ld4(x, x_off + 3 * D + d, T_DT);
        \\      #pragma clang loop unroll(full)
        \\      for (int k = 0; k < 4; ++k) {
        \\        const float v0 = x0[k], v1 = x1[k], v2 = x2[k], v3 = x3[k];
        \\        if (RBLK != 1) {
        \\          sq0 = metal::fma(v0, v0, sq0);
        \\          sq1 = metal::fma(v1, v1, sq1);
        \\          sq2 = metal::fma(v2, v2, sq2);
        \\          sq3 = metal::fma(v3, v3, sq3);
        \\        }
        \\        const float h = sushi_fc_round(cp[0] * v0 + cp[1] * v1 + cp[2] * v2 + cp[3] * v3, T_DT);
        \\        hv[c][k] = h;
        \\        ss += h * h;
        \\      }
    );
    s = try repExact(a, s,
        \\      const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(w + d);
        \\      metal::vec<T, 4> ov;
        \\      #pragma clang loop unroll(full)
        \\      for (int k = 0; k < 4; ++k) ov[k] = wv[k] * T(float(hv[c][k]) * inv);
        \\      *(device metal::vec<T, 4>*)(h_out + size_t(l) * D + d) = ov;
    ,
        \\      const float4 wv = sushi_fc_ld4(w, d, T_DT);
        \\      float4 ov;
        \\      #pragma clang loop unroll(full)
        \\      for (int k = 0; k < 4; ++k) ov[k] = dsv41_fc_mul(wv[k], sushi_fc_round(hv[c][k] * inv, T_DT), T_DT);
        \\      sushi_fc_st4(h_out, size_t(l) * D + d, ov, T_DT);
    );
    s = try repExact(a, s,
        \\  const device T* xr = x + (size_t(l0) * 4 + i) * D;
        \\  float dd = 0.0f, sq = 0.0f;
        \\  for (int d = int(tid) * 4; d < D; d += 1024) {
        \\    const float4 fv = *(const device float4*)(fr + d);
        \\    const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(xr + d);
        \\    const float x0 = float(xv[0]), x1 = float(xv[1]), x2 = float(xv[2]), x3 = float(xv[3]);
    ,
        \\  const size_t x_off = (size_t(l0) * 4 + i) * D;
        \\  float dd = 0.0f, sq = 0.0f;
        \\  for (int d = int(tid) * 4; d < D; d += 1024) {
        \\    const float4 fv = *(const device float4*)(fr + d);
        \\    const float4 xv = sushi_fc_ld4(x, x_off + d, T_DT);
        \\    const float x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
    );
    s = try repExact(a, s,
        \\      const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(x + (size_t(l0 + r) * 4 + i) * D + d);
        \\      const float x0 = float(xv[0]), x1 = float(xv[1]), x2 = float(xv[2]), x3 = float(xv[3]);
    ,
        \\      const float4 xv = sushi_fc_ld4(x, (size_t(l0 + r) * 4 + i) * D + d, T_DT);
        \\      const float x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
    );
    return s;
}

fn srcHcStageFastEx(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, k.HC_STAGE_FAST_EX_SOURCE,
        \\  const device T* xr = x + size_t(l) * 4 * D;
        \\  const device T* yr = y + size_t(l) * D;
        \\  device T* x1r = x1_out + size_t(l) * 4 * D;
    ,
        \\  const size_t x_off = size_t(l) * 4 * D;
        \\  const size_t y_off = size_t(l) * D;
    );
    s = try repExact(a, s, "T hv[8][4];", "float hv[8][4];");
    s = try repExact(a, s,
        \\      const metal::vec<T, 4> x0 = *(const device metal::vec<T, 4>*)(xr + d);
        \\      const metal::vec<T, 4> x1 = *(const device metal::vec<T, 4>*)(xr + D + d);
        \\      const metal::vec<T, 4> x2 = *(const device metal::vec<T, 4>*)(xr + 2 * D + d);
        \\      const metal::vec<T, 4> x3 = *(const device metal::vec<T, 4>*)(xr + 3 * D + d);
        \\      const metal::vec<T, 4> yv = *(const device metal::vec<T, 4>*)(yr + d);
        \\      metal::vec<T, 4> n0, n1, n2, n3;
        \\      #pragma clang loop unroll(full)
        \\      for (int k = 0; k < 4; ++k) {
        \\        const float u0 = float(x0[k]), u1 = float(x1[k]), u2 = float(x2[k]), u3 = float(x3[k]), yf = float(yv[k]);
        \\        const T e0 = T(po[0] * yf + ((cb[0][0] * u0 + cb[1][0] * u1) + (cb[2][0] * u2 + cb[3][0] * u3)));
        \\        const T e1 = T(po[1] * yf + ((cb[0][1] * u0 + cb[1][1] * u1) + (cb[2][1] * u2 + cb[3][1] * u3)));
        \\        const T e2 = T(po[2] * yf + ((cb[0][2] * u0 + cb[1][2] * u1) + (cb[2][2] * u2 + cb[3][2] * u3)));
        \\        const T e3 = T(po[3] * yf + ((cb[0][3] * u0 + cb[1][3] * u1) + (cb[2][3] * u2 + cb[3][3] * u3)));
        \\        n0[k] = e0; n1[k] = e1; n2[k] = e2; n3[k] = e3;
        \\        const float v0 = float(e0), v1 = float(e1), v2 = float(e2), v3 = float(e3);
        \\        sq0 = metal::fma(v0, v0, sq0);
        \\        sq1 = metal::fma(v1, v1, sq1);
        \\        sq2 = metal::fma(v2, v2, sq2);
        \\        sq3 = metal::fma(v3, v3, sq3);
        \\        const T h = T(cp[0] * v0 + cp[1] * v1 + cp[2] * v2 + cp[3] * v3);
        \\        hv[c][k] = h;
        \\        ss += float(h) * float(h);
        \\      }
        \\      *(device metal::vec<T, 4>*)(x1r + d) = n0;
        \\      *(device metal::vec<T, 4>*)(x1r + D + d) = n1;
        \\      *(device metal::vec<T, 4>*)(x1r + 2 * D + d) = n2;
        \\      *(device metal::vec<T, 4>*)(x1r + 3 * D + d) = n3;
    ,
        \\      const float4 x0 = sushi_fc_ld4(x, x_off + d, T_DT);
        \\      const float4 x1 = sushi_fc_ld4(x, x_off + D + d, T_DT);
        \\      const float4 x2 = sushi_fc_ld4(x, x_off + 2 * D + d, T_DT);
        \\      const float4 x3 = sushi_fc_ld4(x, x_off + 3 * D + d, T_DT);
        \\      const float4 yv = sushi_fc_ld4(y, y_off + d, T_DT);
        \\      float4 n0, n1, n2, n3;
        \\      #pragma clang loop unroll(full)
        \\      for (int k = 0; k < 4; ++k) {
        \\        const float u0 = x0[k], u1 = x1[k], u2 = x2[k], u3 = x3[k], yf = yv[k];
        \\        const float v0 = sushi_fc_round(po[0] * yf + ((cb[0][0] * u0 + cb[1][0] * u1) + (cb[2][0] * u2 + cb[3][0] * u3)), T_DT);
        \\        const float v1 = sushi_fc_round(po[1] * yf + ((cb[0][1] * u0 + cb[1][1] * u1) + (cb[2][1] * u2 + cb[3][1] * u3)), T_DT);
        \\        const float v2 = sushi_fc_round(po[2] * yf + ((cb[0][2] * u0 + cb[1][2] * u1) + (cb[2][2] * u2 + cb[3][2] * u3)), T_DT);
        \\        const float v3 = sushi_fc_round(po[3] * yf + ((cb[0][3] * u0 + cb[1][3] * u1) + (cb[2][3] * u2 + cb[3][3] * u3)), T_DT);
        \\        n0[k] = v0; n1[k] = v1; n2[k] = v2; n3[k] = v3;
        \\        sq0 = metal::fma(v0, v0, sq0);
        \\        sq1 = metal::fma(v1, v1, sq1);
        \\        sq2 = metal::fma(v2, v2, sq2);
        \\        sq3 = metal::fma(v3, v3, sq3);
        \\        const float h = sushi_fc_round(cp[0] * v0 + cp[1] * v1 + cp[2] * v2 + cp[3] * v3, T_DT);
        \\        hv[c][k] = h;
        \\        ss += h * h;
        \\      }
        \\      sushi_fc_st4(x1_out, x_off + d, n0, T_DT);
        \\      sushi_fc_st4(x1_out, x_off + D + d, n1, T_DT);
        \\      sushi_fc_st4(x1_out, x_off + 2 * D + d, n2, T_DT);
        \\      sushi_fc_st4(x1_out, x_off + 3 * D + d, n3, T_DT);
    );
    s = try repExact(a, s,
        \\      const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(w + d);
        \\      metal::vec<T, 4> ov;
        \\      #pragma clang loop unroll(full)
        \\      for (int k = 0; k < 4; ++k) ov[k] = wv[k] * T(float(hv[c][k]) * inv);
        \\      *(device metal::vec<T, 4>*)(h_out + size_t(l) * D + d) = ov;
    ,
        \\      const float4 wv = sushi_fc_ld4(w, d, T_DT);
        \\      float4 ov;
        \\      #pragma clang loop unroll(full)
        \\      for (int k = 0; k < 4; ++k) ov[k] = dsv41_fc_mul(wv[k], sushi_fc_round(hv[c][k] * inv, T_DT), T_DT);
        \\      sushi_fc_st4(h_out, size_t(l) * D + d, ov, T_DT);
    );
    s = try repExact(a, s,
        \\  const device T* xr = x + size_t(l0) * 4 * D;
        \\  const device T* yr = y + size_t(l0) * D;
        \\  const float po_i = post[l0 * 4 + i];
        \\  const float cb0 = comb[l0 * 16 + 0 * 4 + i], cb1 = comb[l0 * 16 + 1 * 4 + i], cb2 = comb[l0 * 16 + 2 * 4 + i], cb3 = comb[l0 * 16 + 3 * 4 + i];
        \\  float dd0 = 0.0f, dd1 = 0.0f;
        \\  for (int d = int(tid) * 4; d < D; d += 1024) {
        \\    const float4 fv0 = *(const device float4*)(fr0 + d);
        \\    const float4 fv1 = *(const device float4*)(fr1 + d);
        \\    const metal::vec<T, 4> x0 = *(const device metal::vec<T, 4>*)(xr + d);
        \\    const metal::vec<T, 4> x1 = *(const device metal::vec<T, 4>*)(xr + D + d);
        \\    const metal::vec<T, 4> x2 = *(const device metal::vec<T, 4>*)(xr + 2 * D + d);
        \\    const metal::vec<T, 4> x3 = *(const device metal::vec<T, 4>*)(xr + 3 * D + d);
        \\    const metal::vec<T, 4> yv = *(const device metal::vec<T, 4>*)(yr + d);
        \\    #pragma clang loop unroll(full)
        \\    for (int k = 0; k < 4; ++k) {
        \\      const float nx = float(T(po_i * float(yv[k]) + ((cb0 * float(x0[k]) + cb1 * float(x1[k])) + (cb2 * float(x2[k]) + cb3 * float(x3[k])))));
    ,
        \\  const size_t x_off = size_t(l0) * 4 * D;
        \\  const size_t y_off = size_t(l0) * D;
        \\  const float po_i = post[l0 * 4 + i];
        \\  const float cb0 = comb[l0 * 16 + 0 * 4 + i], cb1 = comb[l0 * 16 + 1 * 4 + i], cb2 = comb[l0 * 16 + 2 * 4 + i], cb3 = comb[l0 * 16 + 3 * 4 + i];
        \\  float dd0 = 0.0f, dd1 = 0.0f;
        \\  for (int d = int(tid) * 4; d < D; d += 1024) {
        \\    const float4 fv0 = *(const device float4*)(fr0 + d);
        \\    const float4 fv1 = *(const device float4*)(fr1 + d);
        \\    const float4 x0 = sushi_fc_ld4(x, x_off + d, T_DT);
        \\    const float4 x1 = sushi_fc_ld4(x, x_off + D + d, T_DT);
        \\    const float4 x2 = sushi_fc_ld4(x, x_off + 2 * D + d, T_DT);
        \\    const float4 x3 = sushi_fc_ld4(x, x_off + 3 * D + d, T_DT);
        \\    const float4 yv = sushi_fc_ld4(y, y_off + d, T_DT);
        \\    #pragma clang loop unroll(full)
        \\    for (int k = 0; k < 4; ++k) {
        \\      const float nx = sushi_fc_round(po_i * yv[k] + ((cb0 * x0[k] + cb1 * x1[k]) + (cb2 * x2[k] + cb3 * x3[k])), T_DT);
    );
    s = try repExact(a, s,
        \\      const device T* xr = x + size_t(l0 + r) * 4 * D + d;
        \\      const metal::vec<T, 4> x0 = *(const device metal::vec<T, 4>*)(xr);
        \\      const metal::vec<T, 4> x1 = *(const device metal::vec<T, 4>*)(xr + D);
        \\      const metal::vec<T, 4> x2 = *(const device metal::vec<T, 4>*)(xr + 2 * D);
        \\      const metal::vec<T, 4> x3 = *(const device metal::vec<T, 4>*)(xr + 3 * D);
        \\      const metal::vec<T, 4> yv = *(const device metal::vec<T, 4>*)(y + size_t(l0 + r) * D + d);
        \\      #pragma clang loop unroll(full)
        \\      for (int k = 0; k < 4; ++k) {
        \\        const float nx = float(T(po_r[r] * float(yv[k]) + ((cb0_r[r] * float(x0[k]) + cb1_r[r] * float(x1[k])) + (cb2_r[r] * float(x2[k]) + cb3_r[r] * float(x3[k])))));
    ,
        \\      const size_t x_off = size_t(l0 + r) * 4 * D + d;
        \\      const float4 x0 = sushi_fc_ld4(x, x_off, T_DT);
        \\      const float4 x1 = sushi_fc_ld4(x, x_off + D, T_DT);
        \\      const float4 x2 = sushi_fc_ld4(x, x_off + 2 * D, T_DT);
        \\      const float4 x3 = sushi_fc_ld4(x, x_off + 3 * D, T_DT);
        \\      const float4 yv = sushi_fc_ld4(y, size_t(l0 + r) * D + d, T_DT);
        \\      #pragma clang loop unroll(full)
        \\      for (int k = 0; k < 4; ++k) {
        \\        const float nx = sushi_fc_round(po_r[r] * yv[k] + ((cb0_r[r] * x0[k] + cb1_r[r] * x1[k]) + (cb2_r[r] * x2[k] + cb3_r[r] * x3[k])), T_DT);
    );
    return s;
}

fn srcHcExpandV4(a: std.mem.Allocator, arg: usize) ![]const u8 {
    if (arg == 0) {
        var s = try repExact(a, k.HC_EXPAND_V4_SOURCE,
            \\const auto x0 = dsv41_ld4(x + xo);
            \\const auto x1 = dsv41_ld4(x + xo + D);
            \\const auto x2 = dsv41_ld4(x + xo + 2 * D);
            \\const auto x3 = dsv41_ld4(x + xo + 3 * D);
            \\const auto yv = dsv41_ld4(y + size_t(l) * D + d0);
        ,
            \\const float4 x0 = sushi_fc_ld4(x, xo, T_DT);
            \\const float4 x1 = sushi_fc_ld4(x, xo + D, T_DT);
            \\const float4 x2 = sushi_fc_ld4(x, xo + 2 * D, T_DT);
            \\const float4 x3 = sushi_fc_ld4(x, xo + 3 * D, T_DT);
            \\const float4 yv = sushi_fc_ld4(y, size_t(l) * D + d0, T_DT);
        );
        s = try repExact(a, s, "*(device metal::vec<T, 4>*)(out + xo + size_t(k) * D) = metal::vec<T, 4>(T(res.x), T(res.y), T(res.z), T(res.w));", "sushi_fc_st4(out, xo + size_t(k) * D, res, T_DT);");
        return s;
    }
    var s = try repExact(a, k.HC_EXPAND_V4_FP32_SOURCE, "if (sizeof(T) == 2 && d0 + 8 <= D) {", "if (T_DT == SUSHI_DT_BF16 && d0 + 8 <= D) {");
    s = try repExact(a, s,
        \\  const uint4 r0 = *(const device uint4*)(x + xo);
        \\  const uint4 r1 = *(const device uint4*)(x + xo + D);
        \\  const uint4 r2 = *(const device uint4*)(x + xo + 2 * D);
        \\  const uint4 r3 = *(const device uint4*)(x + xo + 3 * D);
        \\  const uint4 ry = *(const device uint4*)(y + size_t(l) * D + d0);
    ,
        \\  const uint4 r0 = *(const device uint4*)((const device ushort*)x + xo);
        \\  const uint4 r1 = *(const device uint4*)((const device ushort*)x + xo + D);
        \\  const uint4 r2 = *(const device uint4*)((const device ushort*)x + xo + 2 * D);
        \\  const uint4 r3 = *(const device uint4*)((const device ushort*)x + xo + 3 * D);
        \\  const uint4 ry = *(const device uint4*)((const device ushort*)y + size_t(l) * D + d0);
    );
    s = try repExact(a, s, "*(device uint4*)(out + xo + size_t(k) * D) = uint4(oq[k][0], oq[k][1], oq[k][2], oq[k][3]);", "*(device uint4*)((device ushort*)out + xo + size_t(k) * D) = uint4(oq[k][0], oq[k][1], oq[k][2], oq[k][3]);");
    s = try repExact(a, s,
        \\    const auto x0 = dsv41_ld4(x + xo);
        \\    const auto x1 = dsv41_ld4(x + xo + D);
        \\    const auto x2 = dsv41_ld4(x + xo + 2 * D);
        \\    const auto x3 = dsv41_ld4(x + xo + 3 * D);
        \\    const auto yv = dsv41_ld4(y + size_t(l) * D + dc);
    ,
        \\    const float4 x0 = sushi_fc_ld4(x, xo, T_DT);
        \\    const float4 x1 = sushi_fc_ld4(x, xo + D, T_DT);
        \\    const float4 x2 = sushi_fc_ld4(x, xo + 2 * D, T_DT);
        \\    const float4 x3 = sushi_fc_ld4(x, xo + 3 * D, T_DT);
        \\    const float4 yv = sushi_fc_ld4(y, size_t(l) * D + dc, T_DT);
    );
    s = try repExact(a, s, "*(device metal::vec<T, 4>*)(out + xo + size_t(k) * D) = metal::vec<T, 4>(T(res.x), T(res.y), T(res.z), T(res.w));", "sushi_fc_st4(out, xo + size_t(k) * D, res, T_DT);");
    return s;
}

fn srcEngram(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, k.ENGRAM_SOURCE, "using KElem = metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(kv[0])>>>;\n", "");
    s = try repExact(a, s, "const metal::vec<OT, 4> xv = dsv41_ld4(x + xo + c0);", "const float4 xv = sushi_fc_ld4(x, xo + c0, OT_DT);");
    s = try repExact(a, s, "const metal::vec<KElem, 4> kv4 = dsv41_ld4(kv + ko + c0);", "const float4 kv4 = sushi_fc_ld4(kv, ko + c0, KT_DT);");
    s = try repExact(a, s, "const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);", "const float hv = sushi_fc_ld(x, xo + c0 + i, OT_DT), kk = sushi_fc_ld(kv, ko + c0 + i, KT_DT);");
    s = try repExact(a, s,
        \\      const metal::vec<KElem, 4> vv = dsv41_ld4(kv + vo + c0);
        \\      metal::vec<OT, 4> ov;
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 4; ++i) ov[i] = OT(h_buf[b * 4 + i] + g * float(vv[i]));
        \\      *(device metal::vec<OT, 4>*)(out + xo + c0) = ov;
    ,
        \\      const float4 vv = sushi_fc_ld4(kv, vo + c0, KT_DT);
        \\      const float4 ov = float4(h_buf[b * 4 + 0] + g * vv.x, h_buf[b * 4 + 1] + g * vv.y, h_buf[b * 4 + 2] + g * vv.z, h_buf[b * 4 + 3] + g * vv.w);
        \\      sushi_fc_st4(out, xo + c0, ov, OT_DT);
    );
    s = try repExact(a, s,
        \\        const float gv = g * float(kv[vo + c0 + i]);
        \\        out[xo + c0 + i] = OT(h_buf[b * 4 + i] + gv);
    ,
        \\        const float gv = g * sushi_fc_ld(kv, vo + c0 + i, KT_DT);
        \\        sushi_fc_st(out, xo + c0 + i, h_buf[b * 4 + i] + gv, OT_DT);
    );
    s = try repExact(a, s, "const float gv = g * float(kv[vo + c]);", "const float gv = g * sushi_fc_ld(kv, vo + c, KT_DT);");
    s = try repExact(a, s, "out[xo + c] = OT(float(x[xo + c]) + gv);", "sushi_fc_st(out, xo + c, sushi_fc_ld(x, xo + c, OT_DT) + gv, OT_DT);");
    return s;
}

fn srcSushiHcStage(a: std.mem.Allocator, arg: usize) ![]const u8 {
    const raw: []const u8 = switch (arg) {
        0 => hck.HC_STAGE_SOURCE,
        1 => hck.HC_STAGE_X_SOURCE,
        2 => hck.HC_STAGE_Z_SOURCE,
        else => unreachable,
    };
    var s = try repExact(a, raw, "const device auto* xr = x + size_t(l) * HC * D;", "const size_t x_row = size_t(l) * HC * D;");
    if (arg == 0) {
        s = try repExact(a, s, "v[i][c] = float(xr[i * D + d]);", "v[i][c] = sushi_fc_ld(x, x_row + size_t(i) * D + d, T_DT);");
    } else {
        s = try repExact(a, s, "sv[j] = float(xr[j * D + d]);", "sv[j] = sushi_fc_ld(x, x_row + size_t(j) * D + d, T_DT);");
        s = try repExact(a, s, "const float yv = float(y[size_t(l) * D + d]);", "const float yv = sushi_fc_ld(y, size_t(l) * D + d, T_DT);");
        s = try repExact(a, s,
            \\      const T o = T(metal::fma(HC_POST(i), yv, acc));
            \\      v[i][c] = float(o);
            \\      if (role == 0) x1[(size_t(l) * HC + i) * D + d] = o;
        ,
            \\      const float o = sushi_fc_round(metal::fma(HC_POST(i), yv, acc), T_DT);
            \\      v[i][c] = o;
            \\      if (role == 0) sushi_fc_st(x1, (size_t(l) * HC + i) * D + d, o, T_DT);
        );
    }
    s = try repExact(a, s,
        \\  T hv[ND_CAP];
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < ND_CAP; ++c) {
        \\    if (c >= ND) break;
        \\    float h = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < HC_CAP; ++j) { if (j >= HC) break; h += cp[j] * v[j][c]; }
        \\    hv[c] = T(h);
        \\    ss += float(hv[c]) * float(hv[c]);
        \\  }
    ,
        \\  float hv[ND_CAP];
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < ND_CAP; ++c) {
        \\    if (c >= ND) break;
        \\    float h = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < HC_CAP; ++j) { if (j >= HC) break; h += cp[j] * v[j][c]; }
        \\    hv[c] = sushi_fc_round(h, T_DT);
        \\    ss += hv[c] * hv[c];
        \\  }
    );
    s = try repExact(a, s, "if (d < D) h_out[size_t(l) * D + d] = w[d] * T(float(hv[c]) * inv);", "if (d < D) sushi_fc_st(h_out, size_t(l) * D + d, dsv41_fc_mul(sushi_fc_ld(w, d, T_DT), sushi_fc_round(hv[c] * inv, T_DT), T_DT), T_DT);");
    return s;
}

fn srcSushiHcNorm(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, hck.HC_NORM_SOURCE, "h += cp[j] * float(x[(size_t(l) * HC + j) * D + d]);", "h += cp[j] * sushi_fc_ld(x, (size_t(l) * HC + j) * D + d, T_DT);");
    s = try repExact(a, s,
        \\  const T hb = T(h);
        \\  h_out[size_t(l) * D + d] = hb;
        \\  ss += float(hb) * float(hb);
    ,
        \\  const float hb = sushi_fc_round(h, T_DT);
        \\  sushi_fc_st(h_out, size_t(l) * D + d, hb, T_DT);
        \\  ss += hb * hb;
    );
    s = try repExact(a, s, "h_out[o] = w[d] * T(float(h_out[o]) * inv);", "sushi_fc_st(h_out, o, dsv41_fc_mul(sushi_fc_ld(w, d, T_DT), sushi_fc_round(sushi_fc_ld(h_out, o, T_DT) * inv, T_DT), T_DT), T_DT);");
    return s;
}

fn srcSushiHcExpand(a: std.mem.Allocator, _: usize) ![]const u8 {
    var s = try repExact(a, hck.HC_EXPAND_SOURCE, "float(x[xo + size_t(j) * D])", "sushi_fc_ld(x, xo + size_t(j) * D, T_DT)");
    s = try repExact(a, s, "const float yv = float(y[size_t(l) * D + d]);", "const float yv = sushi_fc_ld(y, size_t(l) * D + d, T_DT);");
    s = try repExact(a, s, "out[xo + size_t(k) * D] = T(post[l * HC + k] * yv + ((p[0] + p[1]) + (p[2] + p[3])));", "sushi_fc_st(out, xo + size_t(k) * D, post[l * HC + k] * yv + ((p[0] + p[1]) + (p[2] + p[3])), T_DT);");
    return s;
}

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
    return (d == 256 or d == 512) and (g == 8 or g == 16 or (g >= 32 and @rem(g, 32) == 0)) and @rem(d, g) == 0 and (mode == 1 or mode == 2);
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
        .source_fn = custom.codegenFn(srcQat),
        .inputs = &.{.{ .name = "x", .ty = par("T") }},
        .outputs = &.{.{ .name = "y", .ty = par("T") }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &bf_f32 },
            .{ .name = "G", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
    },
    .{
        .name = "dsv41_pack_fp4",
        .header = if (custom.is_codegen) qat.PACK_HEADER else "",
        .source_fn = custom.codegenFn(srcPackFp4),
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
        .source_fn = custom.codegenFn(srcUnpackFp4),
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
        .source_fn = custom.codegenFn(srcUnpackPicks),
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
        .source_fn = custom.codegenFn(srcMoeGu),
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
        .source_fn = custom.codegenFn(srcMoeDn),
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
        .source_fn = custom.codegenFn(srcMoeAct),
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
        .source_fn = custom.codegenFn(srcMoeCombine),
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
        .source_fn = custom.codegenFn(srcGate),
        .inputs = &.{
            .{ .name = "x", .ty = par("XT") },
            .{ .name = "w", .ty = par("WT") },
        },
        .outputs = &.{.{ .name = "logits", .ty = fix(.float32) }},
        .params = &.{
            .{ .name = "XT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "WT", .kind = .fc_io_dtype, .dtypes = &bf_f32 },
            .{ .name = "SGS", .kind = .fc_int },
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
        .source_fn = custom.codegenFn(srcDenseF32x),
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
        .source_fn = custom.codegenFn(srcRopeTail),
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
        .source_fn = custom.codegenFn(srcKvRow),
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
        .source_fn = custom.codegenFn(srcRopeKv),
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
        .source_fn = custom.codegenFn(srcRopeKvRing),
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
        .source_fn = custom.codegenFn(srcRopeTailIp),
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
        .source_fn = custom.codegenFn(srcKvRowRingIp),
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
        .source_fn = custom.codegenFn(srcRopeKvRingIp),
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
        .source_fn = custom.codegenFn(srcAttnDec),
        .source_arg = 0,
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
        .source_fn = custom.codegenFn(srcAttnDec),
        .source_arg = 1,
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
        .source_fn = custom.codegenFn(srcAttnDec),
        .source_arg = 2,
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
        .source_fn = custom.codegenFn(srcAttnDec),
        .source_arg = 3,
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
        .source_fn = custom.codegenFn(srcAttnDec),
        .source_arg = 4,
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
        .source_fn = custom.codegenFn(srcAttnDec),
        .source_arg = 5,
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
        .source_fn = custom.codegenFn(srcAttnDec),
        .source_arg = 6,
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
        .source_fn = custom.codegenFn(srcAttnDec),
        .source_arg = 7,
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
        .source_fn = custom.codegenFn(srcAttnMerge),
        .source_arg = 0,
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
        .source_fn = custom.codegenFn(srcAttnSoftmax),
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
        .source_fn = custom.codegenFn(srcAttnFused),
        .source_arg = 0,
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
        .name = "dsv41_attn_fused_fp4",
        .header = if (custom.is_codegen) DSV41_ATTN_EPI_FC_HEADER ++ qat.PACK_HEADER else "",
        .source_fn = custom.codegenFn(srcAttnFused),
        .source_arg = 1,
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
        .source_fn = custom.codegenFn(srcAttnNax),
        .source_arg = 0,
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
        .source_fn = custom.codegenFn(srcAttnNax),
        .source_arg = 1,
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
        .source_fn = custom.codegenFn(srcAttnDecNax),
        .source_arg = 0,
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
        .source_fn = custom.codegenFn(srcAttnDecNax),
        .source_arg = 1,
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
        .name = "dsv41_attn_split_nax",
        .nax = true,
        .header = if (custom.is_codegen) k.ATTN_NAX_HEADER else "",
        .source = if (custom.is_codegen) k.ATTN_SPLIT_NAX_SOURCE else "",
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
        .source_fn = custom.codegenFn(srcAttnDecNax),
        .source_arg = 2,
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
        .source_fn = custom.codegenFn(srcAttnDecNax),
        .source_arg = 3,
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

    // ── dsv41_kernels.zig: indexer (4 SIMD + 2 NAX) ──
    .{
        .name = "dsv41_index_scores_fp4",
        .header = if (custom.is_codegen) k.IDX_PACKED_HEADER else "",
        .source_fn = custom.codegenFn(srcIdxPacked),
        .source_arg = 0,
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
        .source_fn = custom.codegenFn(srcIdxPacked),
        .source_arg = 1,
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
        .source_fn = custom.codegenFn(srcIdxQprep),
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
        .source_fn = custom.codegenFn(srcIdxNax),
        .source_arg = 0,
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
        .source_fn = custom.codegenFn(srcIdxNax),
        .source_arg = 1,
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
        .source_fn = custom.codegenFn(srcAttnDsparkNax),
        .source_arg = 0,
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
        .source_fn = custom.codegenFn(srcAttnDsparkNax),
        .source_arg = 1,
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
        .source_fn = custom.codegenFn(srcMarkovRow),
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
        .name = "dsv41_markov_row_batch",
        .source_fn = custom.codegenFn(srcMarkovRowBatch),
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
        .name = "dsv41_markov_global_pick",
        .source = k.MARKOV_GLOBAL_PICK_SOURCE,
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
        .source_fn = custom.codegenFn(srcHcStageFast),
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
        .source_fn = custom.codegenFn(srcHcStageFastEx),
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
        .source_fn = custom.codegenFn(srcHcExpandV4),
        .source_arg = 0,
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
        .source_fn = custom.codegenFn(srcHcExpandV4),
        .source_arg = 1,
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
        .name = "dsv41_engram",
        .header = if (custom.is_codegen) k.VEC_LOAD_HEADER else "",
        .source_fn = custom.codegenFn(srcEngram),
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
        .name = "dsv41_gate_logits_nax",
        .nax = true,
        .header = if (custom.is_codegen) metal_def.NAX_HEADER ++ "\n" ++ k.VEC_LOAD_HEADER else "",
        .source = if (custom.is_codegen) k.GATE_LOGITS_NAX_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = fix(.bfloat16) },
            .{ .name = "w", .ty = fix(.bfloat16) },
        },
        .outputs = &.{.{ .name = "logits", .ty = fix(.float32) }},
        .params = &.{},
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
        .source_fn = custom.codegenFn(srcSushiHcStage),
        .source_arg = 0,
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
        .source_fn = custom.codegenFn(srcSushiHcStage),
        .source_arg = 1,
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
        .source_fn = custom.codegenFn(srcSushiHcStage),
        .source_arg = 2,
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
        .source_fn = custom.codegenFn(srcSushiHcNorm),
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
        .source_fn = custom.codegenFn(srcSushiHcExpand),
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
        .source_fn = custom.codegenFn(srcIdxTile),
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
        .source_fn = custom.codegenFn(srcIdxTileNax),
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
        .source_fn = custom.codegenFn(srcKvRowRingIpBatch),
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
        .source_fn = custom.codegenFn(srcAttnDec),
        .source_arg = 8,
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
        .source_fn = custom.codegenFn(srcAttnDec),
        .source_arg = 9,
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
        .name = "dsv41_attn_merge_span",
        .header = if (custom.is_codegen) DSV41_HEADS_FC_HEADER else "",
        .source_fn = custom.codegenFn(srcAttnMerge),
        .source_arg = 1,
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
        .name = "dsv41_attn_dec_nax_span",
        .nax = true,
        .header = if (custom.is_codegen) DSV41_ATTN_DEC_NAX_EPI_FC_HEADER else "",
        .source_fn = custom.codegenFn(srcAttnDecNax),
        .source_arg = 4,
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
        .source_fn = custom.codegenFn(srcAttnDecNax),
        .source_arg = 5,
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
        .source_fn = custom.codegenFn(srcAttnDecNaxMq),
        .source_arg = 0,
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
        .source_fn = custom.codegenFn(srcAttnDecNaxMq),
        .source_arg = 1,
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
        .source_fn = custom.codegenFn(srcUnpackPicksUnique),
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
