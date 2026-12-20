//! Production Metal 4 `FAST8` (`I8-H128-B128H` `G=128` and `FAST8-B64` `G=64`) dense linear engine.
//!
//! Wire contract:
//! - Weights `w`: `int8`, row-major `[N, K]` (or grouped `[groups, N_g, K]`), values in `[-127, 127]`,
//!   `K % 128 == 0`, pre-rotated along `K` by `sm64_fwht128_v1`.
//! - Scales `sc`: `float16`, group-major `[K / G, N]` (or grouped `[groups, K / G, N_g]`, contiguous in `N`),
//!   `G in {128, 64}` deduced from `K / sc.shape[0]` (or `K / sc.shape[1]` for 3D).
//! - Routing:
//!   - `M <= 4` (or non-NAX fallback): FP16/BF16/FP32 `H128` rotation (`rotateA16Rows`) + coalesced
//!     W8A16 GEMV (`sushi_fast8_gemv_w8a16`, 0 B TG, 0 barriers, native `bf16`/`f16`/`f32` out without `astype`).
//!   - NAX uses H128 + A128 activation quantization and FP32 scale folds. Narrow M=5..8 projections
//!     reduce split-K locally in 16x16 tiles. Other grids use 16x32 verify or 32x32 prefill tiles.
//! - Also provides:
//!   - `matmulRope`: fused projection and interleaved per-head tail rotation for up to 16 rows.
//!   - `matmulShared` (`linearShared`): 1× `H128`/quantization across 2–3 sibling projections.
//!   - `matmulGrouped` / `matmulGroupedOut`: single-dispatch grouped projections (`[groups, M, K] x [groups, N_g, K]`).
//!   - `quantizeRowsG1`: fused `H128` + per-row `int8` + `f32` scale helper (1-pass for `K <= 5120`, shared with `FAST-PAC` NAX).
//!   - `metallib_specs`: precompiled `sushi.metallib` catalog entries using postfix `[[function_constant(k)]]` slots.

const std = @import("std");
const custom = @import("tensor/metallib_custom.zig");
const mlx = @import("mlx.zig");
const nax_gate = @import("nax_gate.zig");
const test_support = @import("test_support.zig");
const testing = std.testing;

pub const QuantizedActivation = struct {
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    rows: c_int,
    rpad: c_int,
    k: c_int,
    batch: c_int,

    pub fn deinit(self: QuantizedActivation) void {
        _ = mlx.mlx_array_free(self.xq);
        _ = mlx.mlx_array_free(self.xs);
    }
};

pub fn isFast8(w: mlx.mlx_array) bool {
    return w.ctx != null and mlx.mlx_array_dtype(w) == .int8;
}

pub fn outDim(w: mlx.mlx_array) usize {
    const sh = mlx.getShape(w);
    return @intCast(if (sh.len == 3) sh[1] else sh[0]);
}

// ── Shared Metal Headers & Kernel Sources ──

// Four signs per lane. Pack the common K range into 1 KiB to avoid four
// 64-bit SplitMix hashes per lane on every row. Wider inputs keep the wire hash.
const sign_bits = blk: {
    @setEvalBranchQuota(500000);
    var words: [256 * 12]u8 = undefined;
    for (0..256) |i| {
        var bits: u32 = 0;
        for (0..32) |j| {
            if (cpuSm64Sign(i * 32 + j) < 0) bits |= @as(u32, 1) << @intCast(j);
        }
        _ = std.fmt.bufPrint(words[i * 12 ..][0..12], "0x{x:0>8}u,", .{bits}) catch unreachable;
    }
    break :blk words;
};

pub const HAD128_HEADER: [:0]const u8 = "constant uint fast8_signs[] = {" ++ sign_bits ++ "};\n" ++
    \\static inline float sm64_sign_f32(uint k) {
    \\  if (k < 8192u) return ((fast8_signs[k >> 5] >> (k & 31u)) & 1u) ? -1.0f : 1.0f;
    \\  ulong z = ulong(k) + 0x9E3779B97F4A7C15ul;
    \\  z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    \\  z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    \\  z ^= (z >> 31u);
    \\  return (z & 1ul) ? -1.0f : 1.0f;
    \\}
    \\
    \\static inline float4 fwht128_f32(float4 x, ushort l) {
    \\  const float a = x.x + x.y;
    \\  const float b = x.x - x.y;
    \\  const float c = x.z + x.w;
    \\  const float d = x.z - x.w;
    \\  x = float4(a + c, b + d, a - c, b - d);
    \\  #pragma clang loop unroll(full)
    \\  for (ushort stride = 1u; stride <= 16u; stride *= 2u) {
    \\    const float4 p = simd_shuffle_xor(x, stride);
    \\    x = (l & stride) ? (p - x) : (x + p);
    \\  }
    \\  return x * 0.08838834764831845f;
    \\}
;

pub const ROTATE_A16_SOURCE: [:0]const u8 =
    \\const int K = x_shape[1];
    \\const int row = int(thread_position_in_grid.y);
    \\if (row >= x_shape[0]) return;
    \\const ushort l = ushort(thread_index_in_simdgroup);
    \\if constexpr (sizeof(T) == 2) {
    \\  const int col = int(thread_position_in_grid.x) * 8;
    \\  if (col >= K) return;
    \\  const int64_t off = int64_t(row) * K + col;
    \\  vec<T, 4> r0, r1;
    \\  if ((reinterpret_cast<size_t>(x) & 15u) == 0u) {
    \\    const uint4 raw = *(const device uint4*)(x + off);
    \\    r0 = as_type<vec<T, 4>>(raw.xy);
    \\    r1 = as_type<vec<T, 4>>(raw.zw);
    \\  } else {
    \\    r0 = *(const device vec<T, 4>*)(x + off);
    \\    r1 = *(const device vec<T, 4>*)(x + off + 4);
    \\  }
    \\  float4 v0 = float4(r0);
    \\  float4 v1 = float4(r1);
    \\  if (col < 8192) {
    \\    const uint bits = fast8_signs[col >> 5] >> (col & 31);
    \\    v0 = as_type<float4>(as_type<uint4>(v0) ^ ((uint4(bits) << uint4(31, 30, 29, 28)) & 0x80000000u));
    \\    v1 = as_type<float4>(as_type<uint4>(v1) ^ ((uint4(bits) << uint4(27, 26, 25, 24)) & 0x80000000u));
    \\  } else {
    \\    for (int i = 0; i < 4; ++i) {
    \\      v0[i] *= sm64_sign_f32(uint(col + i));
    \\      v1[i] *= sm64_sign_f32(uint(col + 4 + i));
    \\    }
    \\  }
    \\  // 16 lanes per 128-element FWHT block (8 elements/lane), matching fwht128_f32 butterfly order bit-for-bit.
    \\  const float a0 = v0.x + v0.y, b0 = v0.x - v0.y, c0 = v0.z + v0.w, d0 = v0.z - v0.w;
    \\  const float a1 = v1.x + v1.y, b1 = v1.x - v1.y, c1 = v1.z + v1.w, d1 = v1.z - v1.w;
    \\  const float4 h0 = float4(a0 + c0, b0 + d0, a0 - c0, b0 - d0);
    \\  const float4 h1 = float4(a1 + c1, b1 + d1, a1 - c1, b1 - d1);
    \\  float4 s0 = h0 + h1;
    \\  float4 s1 = h0 - h1;
    \\  #pragma clang loop unroll(full)
    \\  for (ushort stride = 1u; stride <= 8u; stride *= 2u) {
    \\    const float4 p0 = simd_shuffle_xor(s0, stride);
    \\    const float4 p1 = simd_shuffle_xor(s1, stride);
    \\    if (l & stride) {
    \\      s0 = p0 - s0;
    \\      s1 = p1 - s1;
    \\    } else {
    \\      s0 = s0 + p0;
    \\      s1 = s1 + p1;
    \\    }
    \\  }
    \\  s0 *= 0.08838834764831845f;
    \\  s1 *= 0.08838834764831845f;
    \\  const vec<T, 4> o0 = vec<T, 4>(static_cast<T>(s0.x), static_cast<T>(s0.y), static_cast<T>(s0.z), static_cast<T>(s0.w));
    \\  const vec<T, 4> o1 = vec<T, 4>(static_cast<T>(s1.x), static_cast<T>(s1.y), static_cast<T>(s1.z), static_cast<T>(s1.w));
    \\  if ((reinterpret_cast<size_t>(y) & 15u) == 0u) {
    \\    *(device uint4*)(y + off) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    \\  } else {
    \\    *(device vec<T, 4>*)(y + off) = o0;
    \\    *(device vec<T, 4>*)(y + off + 4) = o1;
    \\  }
    \\} else {
    \\  const int col = int(thread_position_in_grid.x) * 4;
    \\  if (col >= K) return;
    \\  const int64_t off = int64_t(row) * K + col;
    \\  const vec<T, 4> raw = *(const device vec<T, 4>*)(x + off);
    \\  float4 v = float4(raw);
    \\  if (col < 8192) {
    \\    const uint bits = fast8_signs[col >> 5] >> (col & 31);
    \\    v = as_type<float4>(as_type<uint4>(v) ^ ((uint4(bits) << uint4(31, 30, 29, 28)) & 0x80000000u));
    \\  } else {
    \\    for (int i = 0; i < 4; ++i) v[i] *= sm64_sign_f32(uint(col + i));
    \\  }
    \\  v = fwht128_f32(v, l);
    \\  *(device vec<T, 4>*)(y + off) = vec<T, 4>(
    \\      static_cast<T>(v.x),
    \\      static_cast<T>(v.y),
    \\      static_cast<T>(v.z),
    \\      static_cast<T>(v.w));
    \\}
;

pub const QUANT_A8_SOURCE: [:0]const u8 =
    \\const int M = x_shape[1];
    \\const int K = x_shape[2];
    \\const int RPAD = int(threads_per_grid.y);
    \\const int KG = K >> 7;
    \\const int col4 = int(thread_position_in_grid.x);
    \\const int row = int(thread_position_in_grid.y);
    \\const int b = int(thread_position_in_grid.z);
    \\const int col = col4 * 4;
    \\if (col >= K) return;
    \\const ushort l = ushort(thread_index_in_simdgroup);
    \\const int64_t out_row = int64_t(b) * RPAD + row;
    \\if (row >= M) {
    \\  *(device char4*)(xq + out_row * K + col) = char4(0);
    \\  if (l == 0u) {
    \\    xs[out_row * KG + (col >> 7)] = 0.0f;
    \\  }
    \\  return;
    \\}
    \\const int64_t in_off = (int64_t(b) * M + row) * K + col;
    \\const vec<T, 4> raw = *(const device vec<T, 4>*)(x + in_off);
    \\float4 v = float4(raw);
    \\if (col < 8192) {
    \\  const uint bits = fast8_signs[col >> 5] >> (col & 31);
    \\  v = as_type<float4>(as_type<uint4>(v) ^ ((uint4(bits) << uint4(31, 30, 29, 28)) & 0x80000000u));
    \\} else {
    \\  for (int i = 0; i < 4; ++i) v[i] *= sm64_sign_f32(uint(col + i));
    \\}
    \\const float4 rot = fwht128_f32(v, l);
    \\const float4 ab = abs(rot);
    \\const float local_max = max(max(ab.x, ab.y), max(ab.z, ab.w));
    \\const float amax = simd_max(local_max);
    \\const float scale = (amax > 0.0f) ? max(amax / 127.0f, 1e-20f) : 0.0f;
    \\const char4 q = (amax > 0.0f) ? char4(clamp(rint(rot / scale), -127.0f, 127.0f)) : char4(0);
    \\*(device char4*)(xq + out_row * K + col) = q;
    \\if (l == 0u) {
    \\  xs[out_row * KG + (col >> 7)] = scale;
    \\}
;

/// Fused `H128` rotation + per-row `A_G1` INT8 quantization (1 FP32 scale per row, 32 B TG).
/// 1-pass in registers for `K <= 5120` (`G <= 40`, covering hidden=5120); 2-pass for `K > 5120`.
pub const QUANT_A8_G1_SOURCE: [:0]const u8 =
    \\const int M = M_size;
    \\const int RPAD = RPAD_size;
    \\const int K = x_shape[2];
    \\const int G = K >> 7;
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int b = int(threadgroup_position_in_grid.z);
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const ushort l = ushort(thread_index_in_simdgroup);
    \\const uint tid = thread_index_in_threadgroup;
    \\const int64_t out_row = int64_t(b) * RPAD + row;
    \\
    \\if (row >= M) {
    \\  for (int g = int(sg); g < G; g += 8) {
    \\    *(device char4*)(xq + out_row * K + g * 128 + int(l) * 4) = char4(0);
    \\  }
    \\  if (tid == 0u) xs[out_row] = 0.0f;
    \\  return;
    \\}
    \\
    \\threadgroup float sg_max_tg[8];
    \\const device T* x_ptr = x + (int64_t(b) * M + row) * K;
    \\device int8_t* xq_ptr = xq + out_row * K;
    \\
    \\if (G <= 40) {
    \\  float4 rot_buf[5];
    \\  float local_max = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (short i = 0; i < 5; i++) {
    \\    const int g = int(sg) + int(i) * 8;
    \\    if (g < G) {
    \\      const int col = g * 128 + int(l) * 4;
    \\      const vec<T, 4> xv = *(const device vec<T, 4>*)(x_ptr + col);
    \\      const float4 v = float4(
    \\          float(xv[0]) * sm64_sign_f32(uint(col + 0)),
    \\          float(xv[1]) * sm64_sign_f32(uint(col + 1)),
    \\          float(xv[2]) * sm64_sign_f32(uint(col + 2)),
    \\          float(xv[3]) * sm64_sign_f32(uint(col + 3)));
    \\      const float4 rot = fwht128_f32(v, l);
    \\      rot_buf[i] = rot;
    \\      const float4 ab = abs(rot);
    \\      local_max = max(local_max, max(max(ab.x, ab.y), max(ab.z, ab.w)));
    \\    }
    \\  }
    \\  const float sm = simd_max(local_max);
    \\  if (l == 0u) sg_max_tg[sg] = sm;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float row_amax = max(
    \\      max(max(sg_max_tg[0], sg_max_tg[1]), max(sg_max_tg[2], sg_max_tg[3])),
    \\      max(max(sg_max_tg[4], sg_max_tg[5]), max(sg_max_tg[6], sg_max_tg[7])));
    \\  const float scale = (row_amax > 0.0f) ? max(row_amax / 127.0f, 1e-20f) : 0.0f;
    \\  const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (short i = 0; i < 5; i++) {
    \\    const int g = int(sg) + int(i) * 8;
    \\    if (g < G) {
    \\      const int col = g * 128 + int(l) * 4;
    \\      const char4 q = (scale > 0.0f) ? char4(clamp(rint(rot_buf[i] * inv_s), -127.0f, 127.0f)) : char4(0);
    \\      *(device char4*)(xq_ptr + col) = q;
    \\    }
    \\  }
    \\  if (tid == 0u) xs[out_row] = scale;
    \\} else {
    \\  float local_max = 0.0f;
    \\  for (int g = int(sg); g < G; g += 8) {
    \\    const int col = g * 128 + int(l) * 4;
    \\    const vec<T, 4> xv = *(const device vec<T, 4>*)(x_ptr + col);
    \\    const float4 v = float4(
    \\        float(xv[0]) * sm64_sign_f32(uint(col + 0)),
    \\        float(xv[1]) * sm64_sign_f32(uint(col + 1)),
    \\        float(xv[2]) * sm64_sign_f32(uint(col + 2)),
    \\        float(xv[3]) * sm64_sign_f32(uint(col + 3)));
    \\    const float4 rot = fwht128_f32(v, l);
    \\    const float4 ab = abs(rot);
    \\    local_max = max(local_max, max(max(ab.x, ab.y), max(ab.z, ab.w)));
    \\  }
    \\  const float sm = simd_max(local_max);
    \\  if (l == 0u) sg_max_tg[sg] = sm;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float row_amax = max(
    \\      max(max(sg_max_tg[0], sg_max_tg[1]), max(sg_max_tg[2], sg_max_tg[3])),
    \\      max(max(sg_max_tg[4], sg_max_tg[5]), max(sg_max_tg[6], sg_max_tg[7])));
    \\  const float scale = (row_amax > 0.0f) ? max(row_amax / 127.0f, 1e-20f) : 0.0f;
    \\  const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    \\  for (int g = int(sg); g < G; g += 8) {
    \\    const int col = g * 128 + int(l) * 4;
    \\    const vec<T, 4> xv = *(const device vec<T, 4>*)(x_ptr + col);
    \\    const float4 v = float4(
    \\        float(xv[0]) * sm64_sign_f32(uint(col + 0)),
    \\        float(xv[1]) * sm64_sign_f32(uint(col + 1)),
    \\        float(xv[2]) * sm64_sign_f32(uint(col + 2)),
    \\        float(xv[3]) * sm64_sign_f32(uint(col + 3)));
    \\    const float4 rot = fwht128_f32(v, l);
    \\    const char4 q = (scale > 0.0f) ? char4(clamp(rint(rot * inv_s), -127.0f, 127.0f)) : char4(0);
    \\    *(device char4*)(xq_ptr + col) = q;
    \\  }
    \\  if (tid == 0u) xs[out_row] = scale;
    \\}
;

pub const SWIGLU_QUANT_A8_SOURCE: [:0]const u8 =
    \\const int M = gate_shape[1];
    \\const int K = gate_shape[2];
    \\const int RPAD = int(threads_per_grid.y);
    \\const int KG = K >> 7;
    \\const int col4 = int(thread_position_in_grid.x);
    \\const int row = int(thread_position_in_grid.y);
    \\const int b = int(thread_position_in_grid.z);
    \\const int col = col4 * 4;
    \\if (col >= K) return;
    \\const ushort l = ushort(thread_index_in_simdgroup);
    \\const int64_t out_row = int64_t(b) * RPAD + row;
    \\if (row >= M) {
    \\  *(device char4*)(xq + out_row * K + col) = char4(0);
    \\  if (l == 0u) {
    \\    xs[out_row * KG + (col >> 7)] = 0.0f;
    \\  }
    \\  return;
    \\}
    \\const int64_t in_off = (int64_t(b) * M + row) * K + col;
    \\const vec<T, 4> gv = *(const device vec<T, 4>*)(gate + in_off);
    \\const vec<T, 4> uv = *(const device vec<T, 4>*)(up + in_off);
    \\const float lim = clamp_limit;
    \\float4 v;
    \\#pragma clang loop unroll(full)
    \\for (short j = 0; j < 4; j++) {
    \\  float g = float(gv[j]);
    \\  float u = float(uv[j]);
    \\  if (lim > 0.0f) {
    \\    g = metal::min(g, lim);
    \\    u = metal::clamp(u, -lim, lim);
    \\  }
    \\  const float sig = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    \\  const float silu_g = (metal::isinf(g) && g < 0.0f) ? -0.0f : (g * ((g < 0.0f) ? sig : (1.0f - sig)));
    \\  const float s = silu_g * u;
    \\  v[j] = float(static_cast<T>(s)) * sm64_sign_f32(uint(col + j));
    \\}
    \\const float4 rot = fwht128_f32(v, l);
    \\const float4 ab = abs(rot);
    \\const float local_max = max(max(ab.x, ab.y), max(ab.z, ab.w));
    \\const float amax = simd_max(local_max);
    \\const float scale = (amax > 0.0f) ? max(amax / 127.0f, 1e-20f) : 0.0f;
    \\const char4 q = (amax > 0.0f) ? char4(clamp(rint(rot / scale), -127.0f, 127.0f)) : char4(0);
    \\*(device char4*)(xq + out_row * K + col) = q;
    \\if (l == 0u) {
    \\  xs[out_row * KG + (col >> 7)] = scale;
    \\}
;

const four_dot =
    \\  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\  const device T* xr = x_g + int64_t(row_base) * K;
    \\  const device int8_t* w0 = w_base;
    \\  const device int8_t* w1 = w_base + int64_t(K);
    \\  const device int8_t* w2 = w_base + int64_t(K) * 2;
    \\  const device int8_t* w3 = w_base + int64_t(K) * 3;
    \\  if ((K & 511) == 0) {
    \\    #pragma clang loop unroll_count(2)
    \\    for (int j = int(l) * 16; j < K; j += 512) {
    \\      float4 x0, x1, x2, x3;
    \\      if constexpr (sizeof(T) == 2) {
    \\        const uint4 xa = *(const device uint4*)(xr + j);
    \\        const uint4 xb = *(const device uint4*)(xr + j + 8);
    \\        const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\        const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\        const vec<T, 4> a2 = as_type<vec<T, 4>>(xb.xy);
    \\        const vec<T, 4> a3 = as_type<vec<T, 4>>(xb.zw);
    \\        x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\        x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\        x2 = float4(float(a2[0]), float(a2[1]), float(a2[2]), float(a2[3]));
    \\        x3 = float4(float(a3[0]), float(a3[1]), float(a3[2]), float(a3[3]));
    \\      } else {
    \\        const device float4* xp = (const device float4*)(xr + j);
    \\        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
    \\      }
    \\      const float4 sv = float4(*(const device half4*)(sc_g + int64_t(j >> g_shift) * N + n_base));
    \\      {
    \\        const uint4 z = *(const device uint4*)(w0 + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y))) +
    \\                        dot(x2, float4(as_type<char4>(z.z))) + dot(x3, float4(as_type<char4>(z.w)));
    \\        acc0 = fma(d, sv.x, acc0);
    \\      }
    \\      {
    \\        const uint4 z = *(const device uint4*)(w1 + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y))) +
    \\                        dot(x2, float4(as_type<char4>(z.z))) + dot(x3, float4(as_type<char4>(z.w)));
    \\        acc1 = fma(d, sv.y, acc1);
    \\      }
    \\      {
    \\        const uint4 z = *(const device uint4*)(w2 + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y))) +
    \\                        dot(x2, float4(as_type<char4>(z.z))) + dot(x3, float4(as_type<char4>(z.w)));
    \\        acc2 = fma(d, sv.z, acc2);
    \\      }
    \\      {
    \\        const uint4 z = *(const device uint4*)(w3 + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y))) +
    \\                        dot(x2, float4(as_type<char4>(z.z))) + dot(x3, float4(as_type<char4>(z.w)));
    \\        acc3 = fma(d, sv.w, acc3);
    \\      }
    \\    }
    \\  } else {
    \\    #pragma clang loop unroll_count(2)
    \\    for (int j = int(l) * 8; j < K; j += 256) {
    \\      float4 x0, x1;
    \\      if constexpr (sizeof(T) == 2) {
    \\        const uint4 xa = *(const device uint4*)(xr + j);
    \\        const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\        const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\        x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\        x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\      } else {
    \\        const device float4* xp = (const device float4*)(xr + j);
    \\        x0 = xp[0]; x1 = xp[1];
    \\      }
    \\      const float4 sv = float4(*(const device half4*)(sc_g + int64_t(j >> g_shift) * N + n_base));
    \\      {
    \\        const uint2 z = *(const device uint2*)(w0 + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y)));
    \\        acc0 = fma(d, sv.x, acc0);
    \\      }
    \\      {
    \\        const uint2 z = *(const device uint2*)(w1 + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y)));
    \\        acc1 = fma(d, sv.y, acc1);
    \\      }
    \\      {
    \\        const uint2 z = *(const device uint2*)(w2 + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y)));
    \\        acc2 = fma(d, sv.z, acc2);
    \\      }
    \\      {
    \\        const uint2 z = *(const device uint2*)(w3 + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y)));
    \\        acc3 = fma(d, sv.w, acc3);
    \\      }
    \\    }
    \\  }
    \\  const float y0 = simd_sum(acc0);
    \\  const float y1 = simd_sum(acc1);
    \\  const float y2 = simd_sum(acc2);
    \\  const float y3 = simd_sum(acc3);
;

// Map IEEE bits to ascending unsigned keys, folding signed zero and NaNs
// before comparison so fast-math cannot discard the NaN check.
pub const greedy_tile =
    \\threadgroup uint2 local[4];
    \\if (thread_index_in_simdgroup == 0) {
    \\  uint2 best = uint2(0u, UINT_MAX);
    \\  for (uint i = 0; i < NR; ++i) {
    \\    uint b = as_type<uint>(scores[i]);
    \\    uint mag = b & 0x7fffffffu;
    \\    if (mag > 0x7f800000u || (suppress_shape[0] > 1 && suppress[first + i])) b = 0xff800000u;
    \\    else if (!mag) b = 0;
    \\    uint key = b ^ ((b >> 31) ? UINT_MAX : 0x80000000u);
    \\    if (key > best.x) best = uint2(key, first + i);
    \\  }
    \\  local[sg] = best;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (thread_index_in_threadgroup == 0) {
    \\  uint2 winner = local[0];
    \\  for (uint i = 1; i < 4; ++i)
    \\    if (local[i].x > winner.x) winner = local[i];
    \\  ((device uint2*)pairs)[row_base * (N / (4 * NR)) + threadgroup_position_in_grid.x] = winner;
    \\}
;

const greedy_pick =
    \\const uint count = pairs_shape[1];
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const device uint2* src = (const device uint2*)pairs + row * count;
    \\uint2 best = uint2(0u, UINT_MAX);
    \\for (uint i = thread_index_in_threadgroup; i < count; i += 256) {
    \\  uint2 p = src[i];
    \\  if (p.x > best.x) best = p;
    \\}
    \\threadgroup uint2 partial[8];
    \\uint high = simd_max(best.x);
    \\uint id = simd_min(best.x == high ? best.y : UINT_MAX);
    \\if (!lane) partial[sg] = uint2(high, id);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (!sg) {
    \\  best = lane < 8 ? partial[lane] : uint2(0u, UINT_MAX);
    \\  high = simd_max(best.x);
    \\  id = simd_min(best.x == high ? best.y : UINT_MAX);
    \\  if (!lane) ids[row] = id;
    \\}
;

const greedy_source =
    \\using T = bfloat;
    \\constexpr uint NR = 4;
    \\const int K = x_shape[1], N = w_shape[0];
    \\const int g_shift = sc_shape[0] * 64 == K ? 6 : 7;
    \\const uint sg = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup;
    \\const int n_base = (threadgroup_position_in_grid.x * 4 + sg) * NR;
    \\const int row_base = threadgroup_position_in_grid.y;
    \\const device T* x_g = x;
    \\const device int8_t* w_base = w + int64_t(n_base) * K;
    \\const device half* sc_g = sc;
++ "\n" ++ four_dot ++ "\n" ++
    \\const float4 scores = float4(y0, y1, y2, y3);
    \\const uint first = n_base;
++ "\n" ++ greedy_tile;

const greedy_rows_nr2 =
    \\  float acc0[BM_V] = {}, acc1[BM_V] = {};
    \\  if ((K & 511) == 0) {
    \\    #pragma clang loop unroll_count(BM_V <= 2 ? 2 : 1)
    \\    for (int j = int(l) * 16; j < K; j += 512) {
    \\      const uint4 z0 = *(const device uint4*)(w0 + j);
    \\      const uint4 z1 = *(const device uint4*)(w1 + j);
    \\      const float2 sv = float2(*(const device half2*)(sc + int64_t(j >> g_shift) * N + n_base));
    \\      #pragma clang loop unroll(full)
    \\      for (short r = 0; r < BM_V; r++) {
    \\        const device T* xr = x + int64_t(r) * K + j;
    \\        const uint4 xa = *(const device uint4*)(xr);
    \\        const uint4 xb = *(const device uint4*)(xr + 8);
    \\        const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\        const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\        const vec<T, 4> a2 = as_type<vec<T, 4>>(xb.xy);
    \\        const vec<T, 4> a3 = as_type<vec<T, 4>>(xb.zw);
    \\        const float4 x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\        const float4 x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\        const float4 x2 = float4(float(a2[0]), float(a2[1]), float(a2[2]), float(a2[3]));
    \\        const float4 x3 = float4(float(a3[0]), float(a3[1]), float(a3[2]), float(a3[3]));
    \\        acc0[r] = fma(dot(x0, float4(as_type<char4>(z0.x))) + dot(x1, float4(as_type<char4>(z0.y))) +
    \\                      dot(x2, float4(as_type<char4>(z0.z))) + dot(x3, float4(as_type<char4>(z0.w))), sv.x, acc0[r]);
    \\        acc1[r] = fma(dot(x0, float4(as_type<char4>(z1.x))) + dot(x1, float4(as_type<char4>(z1.y))) +
    \\                      dot(x2, float4(as_type<char4>(z1.z))) + dot(x3, float4(as_type<char4>(z1.w))), sv.y, acc1[r]);
    \\      }
    \\    }
    \\  } else {
    \\    #pragma clang loop unroll_count(BM_V <= 2 ? 2 : 1)
    \\    for (int j = int(l) * 8; j < K; j += 256) {
    \\      const uint2 z0 = *(const device uint2*)(w0 + j);
    \\      const uint2 z1 = *(const device uint2*)(w1 + j);
    \\      const float2 sv = float2(*(const device half2*)(sc + int64_t(j >> g_shift) * N + n_base));
    \\      #pragma clang loop unroll(full)
    \\      for (short r = 0; r < BM_V; r++) {
    \\        const device T* xr = x + int64_t(r) * K + j;
    \\        const uint4 xa = *(const device uint4*)(xr);
    \\        const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\        const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\        const float4 x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\        const float4 x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\        acc0[r] = fma(dot(x0, float4(as_type<char4>(z0.x))) + dot(x1, float4(as_type<char4>(z0.y))), sv.x, acc0[r]);
    \\        acc1[r] = fma(dot(x0, float4(as_type<char4>(z1.x))) + dot(x1, float4(as_type<char4>(z1.y))), sv.y, acc1[r]);
    \\      }
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (short r = 0; r < BM_V; r++) {
    \\    const float2 scores = float2(simd_sum(acc0[r]), simd_sum(acc1[r]));
    \\    if (l == 0u) {
    \\      uint2 best = uint2(0u, UINT_MAX);
    \\      for (uint i = 0; i < 2u; ++i) {
    \\        uint b = as_type<uint>(scores[i]);
    \\        uint mag = b & 0x7fffffffu;
    \\        if (mag > 0x7f800000u || (suppress_shape[0] > 1 && suppress[uint(n_base) + i])) b = 0xff800000u;
    \\        else if (!mag) b = 0;
    \\        uint key = b ^ ((b >> 31) ? UINT_MAX : 0x80000000u);
    \\        if (key > best.x) best = uint2(key, uint(n_base) + i);
    \\      }
    \\      local[r][sg] = best;
    \\    }
    \\  }
;

/// Single-pass multi-row W8A16 fused greedy tile (`BM_V in 2..8`, `NR in {2, 4}`).
/// Reads the entire vocabulary weight matrix ONCE across all `BM_V` rows with the exact same
/// per-row K traversal and IEEE tie-breaking as `sushi_fast8_greedy`.
const greedy_rows_source =
    \\using T = bfloat;
    \\const int K = x_shape[1], N = w_shape[0];
    \\const int g_shift = sc_shape[0] * 64 == K ? 6 : 7;
    \\const uint sg = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup;
    \\const int n_base = (int(threadgroup_position_in_grid.x) * 4 + int(sg)) * NR;
    \\const device int8_t* w0 = w + int64_t(n_base) * K;
    \\const device int8_t* w1 = w0 + int64_t(K);
    \\threadgroup uint2 local[BM_V][4];
    \\if constexpr (BM_V <= 2) {
    \\  if (NR == 4) {
    \\    const device int8_t* w2 = w0 + int64_t(K) * 2;
    \\    const device int8_t* w3 = w0 + int64_t(K) * 3;
    \\    float acc0[BM_V] = {}, acc1[BM_V] = {}, acc2[BM_V] = {}, acc3[BM_V] = {};
    \\    if ((K & 511) == 0) {
    \\      #pragma clang loop unroll_count(2)
    \\      for (int j = int(l) * 16; j < K; j += 512) {
    \\        const uint4 z0 = *(const device uint4*)(w0 + j);
    \\        const uint4 z1 = *(const device uint4*)(w1 + j);
    \\        const uint4 z2 = *(const device uint4*)(w2 + j);
    \\        const uint4 z3 = *(const device uint4*)(w3 + j);
    \\        const float4 sv = float4(*(const device half4*)(sc + int64_t(j >> g_shift) * N + n_base));
    \\        #pragma clang loop unroll(full)
    \\        for (short r = 0; r < BM_V; r++) {
    \\          const device T* xr = x + int64_t(r) * K + j;
    \\          const uint4 xa = *(const device uint4*)(xr);
    \\          const uint4 xb = *(const device uint4*)(xr + 8);
    \\          const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\          const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\          const vec<T, 4> a2 = as_type<vec<T, 4>>(xb.xy);
    \\          const vec<T, 4> a3 = as_type<vec<T, 4>>(xb.zw);
    \\          const float4 x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\          const float4 x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\          const float4 x2 = float4(float(a2[0]), float(a2[1]), float(a2[2]), float(a2[3]));
    \\          const float4 x3 = float4(float(a3[0]), float(a3[1]), float(a3[2]), float(a3[3]));
    \\          acc0[r] = fma(dot(x0, float4(as_type<char4>(z0.x))) + dot(x1, float4(as_type<char4>(z0.y))) +
    \\                        dot(x2, float4(as_type<char4>(z0.z))) + dot(x3, float4(as_type<char4>(z0.w))), sv.x, acc0[r]);
    \\          acc1[r] = fma(dot(x0, float4(as_type<char4>(z1.x))) + dot(x1, float4(as_type<char4>(z1.y))) +
    \\                        dot(x2, float4(as_type<char4>(z1.z))) + dot(x3, float4(as_type<char4>(z1.w))), sv.y, acc1[r]);
    \\          acc2[r] = fma(dot(x0, float4(as_type<char4>(z2.x))) + dot(x1, float4(as_type<char4>(z2.y))) +
    \\                        dot(x2, float4(as_type<char4>(z2.z))) + dot(x3, float4(as_type<char4>(z2.w))), sv.z, acc2[r]);
    \\          acc3[r] = fma(dot(x0, float4(as_type<char4>(z3.x))) + dot(x1, float4(as_type<char4>(z3.y))) +
    \\                        dot(x2, float4(as_type<char4>(z3.z))) + dot(x3, float4(as_type<char4>(z3.w))), sv.w, acc3[r]);
    \\        }
    \\      }
    \\    } else {
    \\      #pragma clang loop unroll_count(2)
    \\      for (int j = int(l) * 8; j < K; j += 256) {
    \\        const uint2 z0 = *(const device uint2*)(w0 + j);
    \\        const uint2 z1 = *(const device uint2*)(w1 + j);
    \\        const uint2 z2 = *(const device uint2*)(w2 + j);
    \\        const uint2 z3 = *(const device uint2*)(w3 + j);
    \\        const float4 sv = float4(*(const device half4*)(sc + int64_t(j >> g_shift) * N + n_base));
    \\        #pragma clang loop unroll(full)
    \\        for (short r = 0; r < BM_V; r++) {
    \\          const device T* xr = x + int64_t(r) * K + j;
    \\          const uint4 xa = *(const device uint4*)(xr);
    \\          const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\          const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\          const float4 x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\          const float4 x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\          acc0[r] = fma(dot(x0, float4(as_type<char4>(z0.x))) + dot(x1, float4(as_type<char4>(z0.y))), sv.x, acc0[r]);
    \\          acc1[r] = fma(dot(x0, float4(as_type<char4>(z1.x))) + dot(x1, float4(as_type<char4>(z1.y))), sv.y, acc1[r]);
    \\          acc2[r] = fma(dot(x0, float4(as_type<char4>(z2.x))) + dot(x1, float4(as_type<char4>(z2.y))), sv.z, acc2[r]);
    \\          acc3[r] = fma(dot(x0, float4(as_type<char4>(z3.x))) + dot(x1, float4(as_type<char4>(z3.y))), sv.w, acc3[r]);
    \\        }
    \\      }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (short r = 0; r < BM_V; r++) {
    \\      const float4 scores = float4(simd_sum(acc0[r]), simd_sum(acc1[r]), simd_sum(acc2[r]), simd_sum(acc3[r]));
    \\      if (l == 0u) {
    \\        uint2 best = uint2(0u, UINT_MAX);
    \\        for (uint i = 0; i < 4u; ++i) {
    \\          uint b = as_type<uint>(scores[i]);
    \\          uint mag = b & 0x7fffffffu;
    \\          if (mag > 0x7f800000u || (suppress_shape[0] > 1 && suppress[uint(n_base) + i])) b = 0xff800000u;
    \\          else if (!mag) b = 0;
    \\          uint key = b ^ ((b >> 31) ? UINT_MAX : 0x80000000u);
    \\          if (key > best.x) best = uint2(key, uint(n_base) + i);
    \\        }
    \\        local[r][sg] = best;
    \\      }
    \\    }
    \\  } else {
++ "\n" ++ greedy_rows_nr2 ++ "\n" ++
    \\  }
    \\} else {
++ "\n" ++ greedy_rows_nr2 ++ "\n" ++
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint tid = thread_index_in_threadgroup;
    \\if (tid < uint(BM_V)) {
    \\  uint2 winner = local[tid][0];
    \\  for (uint i = 1; i < 4; ++i)
    \\    if (local[tid][i].x > winner.x) winner = local[tid][i];
    \\  ((device uint2*)pairs)[tid * uint(N / (4 * NR)) + threadgroup_position_in_grid.x] = winner;
    \\}
;

/// Wide W8A16 GEMV (`M = 1..8`, 4 SGs/TG, `NR in {1, 2, 4}` rows/SG, 0 B TG, 0 barriers).
/// Supports native `OT` (`T` or `float`) for zero-`astype` `applyF32Out`, `G in {64, 128}` FC,
/// `GROUPED` FC for single-dispatch 3D grouped projections (`[groups, M, K] x [groups, N_g, K]`),
/// and `NR` FC for multi-row coalesced `half4`/`half2` scales + `x` reuse (requires `N % NR == 0`).
const GEMV_FOUR: [:0]const u8 =
    \\const int M = GROUPED ? x_shape[1] : x_shape[0];
    \\const int K = GROUPED ? x_shape[2] : x_shape[1];
    \\const int N = GROUPED ? w_shape[1] : w_shape[0];
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint l = thread_index_in_simdgroup;
    \\const int n_base = (int(threadgroup_position_in_grid.x) * 4 + int(sg)) * NR;
    \\if (n_base >= N) return;
    \\const int row_base = int(threadgroup_position_in_grid.y) * BM_V;
    \\if (row_base >= M) return;
    \\const int g_idx = GROUPED ? int(threadgroup_position_in_grid.z) : 0;
    \\const int g_shift = (G == 64) ? 6 : 7;
    \\const device T* x_g = GROUPED ? (x + int64_t(g_idx) * M * K) : x;
    \\const device int8_t* w_base = w + (GROUPED ? (int64_t(g_idx) * N + n_base) : int64_t(n_base)) * K;
    \\const device half* sc_g = GROUPED ? (sc + int64_t(g_idx) * (K >> g_shift) * N) : sc;
    \\device OT* y_g = GROUPED ? (y + int64_t(g_idx) * M * N) : y;
    \\
    \\if (BM_V == 1 && NR == 4) {
++ "\n" ++ four_dot ++ "\n" ++
    \\  if (l == 0u) {
    \\    device OT* yd = y_g + int64_t(row_base) * N + n_base;
;

const GEMV_LOAD_X16 =
    \\float4 x0, x1, x2, x3;
    \\if constexpr (sizeof(T) == 2) {
    \\  const uint4 xa = *(const device uint4*)(xr);
    \\  const uint4 xb = *(const device uint4*)(xr + 8);
    \\  const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\  const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\  const vec<T, 4> a2 = as_type<vec<T, 4>>(xb.xy);
    \\  const vec<T, 4> a3 = as_type<vec<T, 4>>(xb.zw);
    \\  x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\  x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\  x2 = float4(float(a2[0]), float(a2[1]), float(a2[2]), float(a2[3]));
    \\  x3 = float4(float(a3[0]), float(a3[1]), float(a3[2]), float(a3[3]));
    \\} else {
    \\  const device float4* xp = (const device float4*)(xr);
    \\  x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
    \\}
;

const GEMV_LOAD_X8 =
    \\float4 x0, x1;
    \\if constexpr (sizeof(T) == 2) {
    \\  const uint4 xa = *(const device uint4*)(xr);
    \\  const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\  const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\  x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\  x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\} else {
    \\  const device float4* xp = (const device float4*)(xr);
    \\  x0 = xp[0]; x1 = xp[1];
    \\}
;

const GEMV_FULL_ROWS =
    \\  if ((K & 511) == 0) {
    \\    #pragma clang loop unroll_count(BM_V <= 2 ? 4 : 1)
    \\    for (int j = int(l) * 16; j < K; j += 512) {
    \\      const uint4 z = *(const device uint4*)(w_row + j);
    \\      const float4 w0 = float4(as_type<char4>(z.x));
    \\      const float4 w1 = float4(as_type<char4>(z.y));
    \\      const float4 w2 = float4(as_type<char4>(z.z));
    \\      const float4 w3 = float4(as_type<char4>(z.w));
    \\      const float s = float(sc_pair[int64_t(j >> g_shift) * N + n_base]);
    \\      #pragma clang loop unroll(full)
    \\      for (short r = 0; r < BM_V; r++) {
    \\        const device T* xr = x_g + int64_t(row_base + int(r)) * K + j;
++ "\n" ++ GEMV_LOAD_X16 ++ "\n" ++
    \\        const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
    \\        acc[r] = fma(d, s, acc[r]);
    \\      }
    \\    }
    \\  } else {
    \\    #pragma clang loop unroll_count(BM_V <= 2 ? 4 : 1)
    \\    for (int j = int(l) * 8; j < K; j += 256) {
    \\      const uint2 z = *(const device uint2*)(w_row + j);
    \\      const float4 w0 = float4(as_type<char4>(z.x));
    \\      const float4 w1 = float4(as_type<char4>(z.y));
    \\      const float s = float(sc_pair[int64_t(j >> g_shift) * N + n_base]);
    \\      #pragma clang loop unroll(full)
    \\      for (short r = 0; r < BM_V; r++) {
    \\        const device T* xr = x_g + int64_t(row_base + int(r)) * K + j;
++ "\n" ++ GEMV_LOAD_X8 ++ "\n" ++
    \\        const float d = dot(x0, w0) + dot(x1, w1);
    \\        acc[r] = fma(d, s, acc[r]);
    \\      }
    \\    }
    \\  }
;

pub const GEMV_W8A16_SOURCE: [:0]const u8 = GEMV_FOUR ++
    \\    yd[0] = static_cast<OT>(y0);
    \\    yd[1] = static_cast<OT>(y1);
    \\    yd[2] = static_cast<OT>(y2);
    \\    yd[3] = static_cast<OT>(y3);
    \\  }
    \\  return;
    \\}
    \\
    \\if (BM_V == 1 && NR == 2) {
    \\  float acc0 = 0.0f, acc1 = 0.0f;
    \\  const device T* xr = x_g + int64_t(row_base) * K;
    \\  const device int8_t* w0 = w_base;
    \\  const device int8_t* w1 = w_base + int64_t(K);
    \\  if ((K & 511) == 0) {
    \\    #pragma clang loop unroll_count(2)
    \\    for (int j = int(l) * 16; j < K; j += 512) {
    \\      float4 x0, x1, x2, x3;
    \\      if constexpr (sizeof(T) == 2) {
    \\        const uint4 xa = *(const device uint4*)(xr + j);
    \\        const uint4 xb = *(const device uint4*)(xr + j + 8);
    \\        const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\        const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\        const vec<T, 4> a2 = as_type<vec<T, 4>>(xb.xy);
    \\        const vec<T, 4> a3 = as_type<vec<T, 4>>(xb.zw);
    \\        x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\        x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\        x2 = float4(float(a2[0]), float(a2[1]), float(a2[2]), float(a2[3]));
    \\        x3 = float4(float(a3[0]), float(a3[1]), float(a3[2]), float(a3[3]));
    \\      } else {
    \\        const device float4* xp = (const device float4*)(xr + j);
    \\        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
    \\      }
    \\      const float2 sv = float2(*(const device half2*)(sc_g + int64_t(j >> g_shift) * N + n_base));
    \\      {
    \\        const uint4 z = *(const device uint4*)(w0 + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y))) +
    \\                        dot(x2, float4(as_type<char4>(z.z))) + dot(x3, float4(as_type<char4>(z.w)));
    \\        acc0 = fma(d, sv.x, acc0);
    \\      }
    \\      {
    \\        const uint4 z = *(const device uint4*)(w1 + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y))) +
    \\                        dot(x2, float4(as_type<char4>(z.z))) + dot(x3, float4(as_type<char4>(z.w)));
    \\        acc1 = fma(d, sv.y, acc1);
    \\      }
    \\    }
    \\  } else {
    \\    #pragma clang loop unroll_count(2)
    \\    for (int j = int(l) * 8; j < K; j += 256) {
    \\      float4 x0, x1;
    \\      if constexpr (sizeof(T) == 2) {
    \\        const uint4 xa = *(const device uint4*)(xr + j);
    \\        const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\        const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\        x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\        x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\      } else {
    \\        const device float4* xp = (const device float4*)(xr + j);
    \\        x0 = xp[0]; x1 = xp[1];
    \\      }
    \\      const float2 sv = float2(*(const device half2*)(sc_g + int64_t(j >> g_shift) * N + n_base));
    \\      {
    \\        const uint2 z = *(const device uint2*)(w0 + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y)));
    \\        acc0 = fma(d, sv.x, acc0);
    \\      }
    \\      {
    \\        const uint2 z = *(const device uint2*)(w1 + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y)));
    \\        acc1 = fma(d, sv.y, acc1);
    \\      }
    \\    }
    \\  }
    \\  const float y0 = simd_sum(acc0);
    \\  const float y1 = simd_sum(acc1);
    \\  if (l == 0u) {
    \\    device OT* yd = y_g + int64_t(row_base) * N + n_base;
    \\    yd[0] = static_cast<OT>(y0);
    \\    yd[1] = static_cast<OT>(y1);
    \\  }
    \\  return;
    \\}
    \\
    \\if constexpr (BM_V <= 2) {
    \\  if (NR == 4) {
    \\    const device int8_t* w0 = w_base;
    \\    const device int8_t* w1 = w_base + int64_t(K);
    \\    const device int8_t* w2 = w_base + int64_t(K) * 2;
    \\    const device int8_t* w3 = w_base + int64_t(K) * 3;
    \\    float acc0[BM_V] = {}, acc1[BM_V] = {}, acc2[BM_V] = {}, acc3[BM_V] = {};
    \\    if (row_base + BM_V <= M) {
    \\      if ((K & 511) == 0) {
    \\        #pragma clang loop unroll_count(2)
    \\        for (int j = int(l) * 16; j < K; j += 512) {
    \\          const uint4 z0 = *(const device uint4*)(w0 + j);
    \\          const uint4 z1 = *(const device uint4*)(w1 + j);
    \\          const uint4 z2 = *(const device uint4*)(w2 + j);
    \\          const uint4 z3 = *(const device uint4*)(w3 + j);
    \\          const float4 sv = float4(*(const device half4*)(sc_g + int64_t(j >> g_shift) * N + n_base));
    \\          #pragma clang loop unroll(full)
    \\          for (short r = 0; r < BM_V; r++) {
    \\            const device T* xr = x_g + int64_t(row_base + int(r)) * K + j;
++ "\n" ++ GEMV_LOAD_X16 ++ "\n" ++
    \\            acc0[r] = fma(dot(x0, float4(as_type<char4>(z0.x))) + dot(x1, float4(as_type<char4>(z0.y))) +
    \\                          dot(x2, float4(as_type<char4>(z0.z))) + dot(x3, float4(as_type<char4>(z0.w))), sv.x, acc0[r]);
    \\            acc1[r] = fma(dot(x0, float4(as_type<char4>(z1.x))) + dot(x1, float4(as_type<char4>(z1.y))) +
    \\                          dot(x2, float4(as_type<char4>(z1.z))) + dot(x3, float4(as_type<char4>(z1.w))), sv.y, acc1[r]);
    \\            acc2[r] = fma(dot(x0, float4(as_type<char4>(z2.x))) + dot(x1, float4(as_type<char4>(z2.y))) +
    \\                          dot(x2, float4(as_type<char4>(z2.z))) + dot(x3, float4(as_type<char4>(z2.w))), sv.z, acc2[r]);
    \\            acc3[r] = fma(dot(x0, float4(as_type<char4>(z3.x))) + dot(x1, float4(as_type<char4>(z3.y))) +
    \\                          dot(x2, float4(as_type<char4>(z3.z))) + dot(x3, float4(as_type<char4>(z3.w))), sv.w, acc3[r]);
    \\          }
    \\        }
    \\      } else {
    \\        #pragma clang loop unroll_count(2)
    \\        for (int j = int(l) * 8; j < K; j += 256) {
    \\          const uint2 z0 = *(const device uint2*)(w0 + j);
    \\          const uint2 z1 = *(const device uint2*)(w1 + j);
    \\          const uint2 z2 = *(const device uint2*)(w2 + j);
    \\          const uint2 z3 = *(const device uint2*)(w3 + j);
    \\          const float4 sv = float4(*(const device half4*)(sc_g + int64_t(j >> g_shift) * N + n_base));
    \\          #pragma clang loop unroll(full)
    \\          for (short r = 0; r < BM_V; r++) {
    \\            const device T* xr = x_g + int64_t(row_base + int(r)) * K + j;
++ "\n" ++ GEMV_LOAD_X8 ++ "\n" ++
    \\            acc0[r] = fma(dot(x0, float4(as_type<char4>(z0.x))) + dot(x1, float4(as_type<char4>(z0.y))), sv.x, acc0[r]);
    \\            acc1[r] = fma(dot(x0, float4(as_type<char4>(z1.x))) + dot(x1, float4(as_type<char4>(z1.y))), sv.y, acc1[r]);
    \\            acc2[r] = fma(dot(x0, float4(as_type<char4>(z2.x))) + dot(x1, float4(as_type<char4>(z2.y))), sv.z, acc2[r]);
    \\            acc3[r] = fma(dot(x0, float4(as_type<char4>(z3.x))) + dot(x1, float4(as_type<char4>(z3.y))), sv.w, acc3[r]);
    \\          }
    \\        }
    \\      }
    \\    } else {
    \\      if ((K & 511) == 0) {
    \\        #pragma clang loop unroll(disable)
    \\        for (int j = int(l) * 16; j < K; j += 512) {
    \\          const uint4 z0 = *(const device uint4*)(w0 + j);
    \\          const uint4 z1 = *(const device uint4*)(w1 + j);
    \\          const uint4 z2 = *(const device uint4*)(w2 + j);
    \\          const uint4 z3 = *(const device uint4*)(w3 + j);
    \\          const float4 sv = float4(*(const device half4*)(sc_g + int64_t(j >> g_shift) * N + n_base));
    \\          #pragma clang loop unroll(full)
    \\          for (short r = 0; r < BM_V; r++) {
    \\            const int row = row_base + int(r);
    \\            if (row < M) {
    \\              const device T* xr = x_g + int64_t(row) * K + j;
++ "\n" ++ GEMV_LOAD_X16 ++ "\n" ++
    \\              acc0[r] = fma(dot(x0, float4(as_type<char4>(z0.x))) + dot(x1, float4(as_type<char4>(z0.y))) +
    \\                            dot(x2, float4(as_type<char4>(z0.z))) + dot(x3, float4(as_type<char4>(z0.w))), sv.x, acc0[r]);
    \\              acc1[r] = fma(dot(x0, float4(as_type<char4>(z1.x))) + dot(x1, float4(as_type<char4>(z1.y))) +
    \\                            dot(x2, float4(as_type<char4>(z1.z))) + dot(x3, float4(as_type<char4>(z1.w))), sv.y, acc1[r]);
    \\              acc2[r] = fma(dot(x0, float4(as_type<char4>(z2.x))) + dot(x1, float4(as_type<char4>(z2.y))) +
    \\                            dot(x2, float4(as_type<char4>(z2.z))) + dot(x3, float4(as_type<char4>(z2.w))), sv.z, acc2[r]);
    \\              acc3[r] = fma(dot(x0, float4(as_type<char4>(z3.x))) + dot(x1, float4(as_type<char4>(z3.y))) +
    \\                            dot(x2, float4(as_type<char4>(z3.z))) + dot(x3, float4(as_type<char4>(z3.w))), sv.w, acc3[r]);
    \\            }
    \\          }
    \\        }
    \\      } else {
    \\        #pragma clang loop unroll(disable)
    \\        for (int j = int(l) * 8; j < K; j += 256) {
    \\          const uint2 z0 = *(const device uint2*)(w0 + j);
    \\          const uint2 z1 = *(const device uint2*)(w1 + j);
    \\          const uint2 z2 = *(const device uint2*)(w2 + j);
    \\          const uint2 z3 = *(const device uint2*)(w3 + j);
    \\          const float4 sv = float4(*(const device half4*)(sc_g + int64_t(j >> g_shift) * N + n_base));
    \\          #pragma clang loop unroll(full)
    \\          for (short r = 0; r < BM_V; r++) {
    \\            const int row = row_base + int(r);
    \\            if (row < M) {
    \\              const device T* xr = x_g + int64_t(row) * K + j;
++ "\n" ++ GEMV_LOAD_X8 ++ "\n" ++
    \\              acc0[r] = fma(dot(x0, float4(as_type<char4>(z0.x))) + dot(x1, float4(as_type<char4>(z0.y))), sv.x, acc0[r]);
    \\              acc1[r] = fma(dot(x0, float4(as_type<char4>(z1.x))) + dot(x1, float4(as_type<char4>(z1.y))), sv.y, acc1[r]);
    \\              acc2[r] = fma(dot(x0, float4(as_type<char4>(z2.x))) + dot(x1, float4(as_type<char4>(z2.y))), sv.z, acc2[r]);
    \\              acc3[r] = fma(dot(x0, float4(as_type<char4>(z3.x))) + dot(x1, float4(as_type<char4>(z3.y))), sv.w, acc3[r]);
    \\            }
    \\          }
    \\        }
    \\      }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (short r = 0; r < BM_V; r++) {
    \\      const float y0 = simd_sum(acc0[r]);
    \\      const float y1 = simd_sum(acc1[r]);
    \\      const float y2 = simd_sum(acc2[r]);
    \\      const float y3 = simd_sum(acc3[r]);
    \\      const int row = row_base + int(r);
    \\      if (l == 0u && row < M) {
    \\        device OT* yd = y_g + int64_t(row) * N + n_base;
    \\        yd[0] = static_cast<OT>(y0);
    \\        yd[1] = static_cast<OT>(y1);
    \\        yd[2] = static_cast<OT>(y2);
    \\        yd[3] = static_cast<OT>(y3);
    \\      }
    \\    }
    \\    return;
    \\  }
    \\}
    \\
    \\if (NR == 2) {
    \\  const device int8_t* w0 = w_base;
    \\  const device int8_t* w1 = w_base + int64_t(K);
    \\  float acc0[BM_V] = {}, acc1[BM_V] = {};
    \\  if (row_base + BM_V <= M) {
    \\    if ((K & 511) == 0) {
    \\      #pragma clang loop unroll_count(BM_V <= 2 ? 2 : 1)
    \\      for (int j = int(l) * 16; j < K; j += 512) {
    \\        const uint4 z0 = *(const device uint4*)(w0 + j);
    \\        const uint4 z1 = *(const device uint4*)(w1 + j);
    \\        const float2 sv = float2(*(const device half2*)(sc_g + int64_t(j >> g_shift) * N + n_base));
    \\        #pragma clang loop unroll(full)
    \\        for (short r = 0; r < BM_V; r++) {
    \\          const device T* xr = x_g + int64_t(row_base + int(r)) * K + j;
++ "\n" ++ GEMV_LOAD_X16 ++ "\n" ++
    \\          acc0[r] = fma(dot(x0, float4(as_type<char4>(z0.x))) + dot(x1, float4(as_type<char4>(z0.y))) +
    \\                        dot(x2, float4(as_type<char4>(z0.z))) + dot(x3, float4(as_type<char4>(z0.w))), sv.x, acc0[r]);
    \\          acc1[r] = fma(dot(x0, float4(as_type<char4>(z1.x))) + dot(x1, float4(as_type<char4>(z1.y))) +
    \\                        dot(x2, float4(as_type<char4>(z1.z))) + dot(x3, float4(as_type<char4>(z1.w))), sv.y, acc1[r]);
    \\        }
    \\      }
    \\    } else {
    \\      #pragma clang loop unroll_count(BM_V <= 2 ? 2 : 1)
    \\      for (int j = int(l) * 8; j < K; j += 256) {
    \\        const uint2 z0 = *(const device uint2*)(w0 + j);
    \\        const uint2 z1 = *(const device uint2*)(w1 + j);
    \\        const float2 sv = float2(*(const device half2*)(sc_g + int64_t(j >> g_shift) * N + n_base));
    \\        #pragma clang loop unroll(full)
    \\        for (short r = 0; r < BM_V; r++) {
    \\          const device T* xr = x_g + int64_t(row_base + int(r)) * K + j;
++ "\n" ++ GEMV_LOAD_X8 ++ "\n" ++
    \\          acc0[r] = fma(dot(x0, float4(as_type<char4>(z0.x))) + dot(x1, float4(as_type<char4>(z0.y))), sv.x, acc0[r]);
    \\          acc1[r] = fma(dot(x0, float4(as_type<char4>(z1.x))) + dot(x1, float4(as_type<char4>(z1.y))), sv.y, acc1[r]);
    \\        }
    \\      }
    \\    }
    \\  } else {
    \\    if ((K & 511) == 0) {
    \\      #pragma clang loop unroll(disable)
    \\      for (int j = int(l) * 16; j < K; j += 512) {
    \\        const uint4 z0 = *(const device uint4*)(w0 + j);
    \\        const uint4 z1 = *(const device uint4*)(w1 + j);
    \\        const float2 sv = float2(*(const device half2*)(sc_g + int64_t(j >> g_shift) * N + n_base));
    \\        #pragma clang loop unroll(full)
    \\        for (short r = 0; r < BM_V; r++) {
    \\          const int row = row_base + int(r);
    \\          if (row < M) {
    \\            const device T* xr = x_g + int64_t(row) * K + j;
++ "\n" ++ GEMV_LOAD_X16 ++ "\n" ++
    \\            acc0[r] = fma(dot(x0, float4(as_type<char4>(z0.x))) + dot(x1, float4(as_type<char4>(z0.y))) +
    \\                          dot(x2, float4(as_type<char4>(z0.z))) + dot(x3, float4(as_type<char4>(z0.w))), sv.x, acc0[r]);
    \\            acc1[r] = fma(dot(x0, float4(as_type<char4>(z1.x))) + dot(x1, float4(as_type<char4>(z1.y))) +
    \\                          dot(x2, float4(as_type<char4>(z1.z))) + dot(x3, float4(as_type<char4>(z1.w))), sv.y, acc1[r]);
    \\          }
    \\        }
    \\      }
    \\    } else {
    \\      #pragma clang loop unroll(disable)
    \\      for (int j = int(l) * 8; j < K; j += 256) {
    \\        const uint2 z0 = *(const device uint2*)(w0 + j);
    \\        const uint2 z1 = *(const device uint2*)(w1 + j);
    \\        const float2 sv = float2(*(const device half2*)(sc_g + int64_t(j >> g_shift) * N + n_base));
    \\        #pragma clang loop unroll(full)
    \\        for (short r = 0; r < BM_V; r++) {
    \\          const int row = row_base + int(r);
    \\          if (row < M) {
    \\            const device T* xr = x_g + int64_t(row) * K + j;
++ "\n" ++ GEMV_LOAD_X8 ++ "\n" ++
    \\            acc0[r] = fma(dot(x0, float4(as_type<char4>(z0.x))) + dot(x1, float4(as_type<char4>(z0.y))), sv.x, acc0[r]);
    \\            acc1[r] = fma(dot(x0, float4(as_type<char4>(z1.x))) + dot(x1, float4(as_type<char4>(z1.y))), sv.y, acc1[r]);
    \\          }
    \\        }
    \\      }
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (short r = 0; r < BM_V; r++) {
    \\    const float y0 = simd_sum(acc0[r]);
    \\    const float y1 = simd_sum(acc1[r]);
    \\    const int row = row_base + int(r);
    \\    if (l == 0u && row < M) {
    \\      device OT* yd = y_g + int64_t(row) * N + n_base;
    \\      yd[0] = static_cast<OT>(y0);
    \\      yd[1] = static_cast<OT>(y1);
    \\    }
    \\  }
    \\  return;
    \\}
    \\
    \\const device int8_t* w_row = w_base;
    \\float acc[BM_V];
    \\#pragma clang loop unroll(full)
    \\for (short r = 0; r < BM_V; r++) {
    \\  acc[r] = 0.0f;
    \\}
    \\if (row_base + BM_V <= M) {
    \\  const device half* sc_pair = sc_g;
++ "\n" ++ GEMV_FULL_ROWS ++ "\n" ++
    \\} else {
    \\  if ((K & 511) == 0) {
    \\    #pragma clang loop unroll(disable)
    \\    for (int j = int(l) * 16; j < K; j += 512) {
    \\      const uint4 z = *(const device uint4*)(w_row + j);
    \\      const float4 w0 = float4(as_type<char4>(z.x));
    \\      const float4 w1 = float4(as_type<char4>(z.y));
    \\      const float4 w2 = float4(as_type<char4>(z.z));
    \\      const float4 w3 = float4(as_type<char4>(z.w));
    \\      const float s = float(sc_g[int64_t(j >> g_shift) * N + n_base]);
    \\      #pragma clang loop unroll(full)
    \\      for (short r = 0; r < BM_V; r++) {
    \\        const int row = row_base + int(r);
    \\        if (row < M) {
    \\          const device T* xr = x_g + int64_t(row) * K + j;
++ "\n" ++ GEMV_LOAD_X16 ++ "\n" ++
    \\          const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
    \\          acc[r] = fma(d, s, acc[r]);
    \\        }
    \\      }
    \\    }
    \\  } else {
    \\    #pragma clang loop unroll(disable)
    \\    for (int j = int(l) * 8; j < K; j += 256) {
    \\      const uint2 z = *(const device uint2*)(w_row + j);
    \\      const float4 w0 = float4(as_type<char4>(z.x));
    \\      const float4 w1 = float4(as_type<char4>(z.y));
    \\      const float s = float(sc_g[int64_t(j >> g_shift) * N + n_base]);
    \\      #pragma clang loop unroll(full)
    \\      for (short r = 0; r < BM_V; r++) {
    \\        const int row = row_base + int(r);
    \\        if (row < M) {
    \\          const device T* xr = x_g + int64_t(row) * K + j;
++ "\n" ++ GEMV_LOAD_X8 ++ "\n" ++
    \\          const float d = dot(x0, w0) + dot(x1, w1);
    \\          acc[r] = fma(d, s, acc[r]);
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (short r = 0; r < BM_V; r++) {
    \\  const float ans = simd_sum(acc[r]);
    \\  const int row = row_base + int(r);
    \\  if (l == 0u && row < M) {
    \\    y_g[int64_t(row) * N + n_base] = static_cast<OT>(ans);
    \\  }
    \\}
;

// Round through the projection dtype before rotating adjacent channels.
const ROPE_HEADER =
    \\template <typename T>
    \\static inline vec<T, 2> fast8_rope(float a, float b, int row, int col,
    \\    const device float* freqs, const device int* pos, int hd, int rd) {
    \\  #pragma clang fp contract(off)
    \\  const vec<T, 2> v = vec<T, 2>(T(a), T(b));
    \\  const int j = col % hd - (hd - rd);
    \\  if (j < 0) return v;
    \\  const float t = float(pos[row]) * freqs[j >> 1];
    \\  const float cs = metal::precise::cos(t), sn = metal::precise::sin(t);
    \\  const float x = float(v.x), y = float(v.y);
    \\  return vec<T, 2>(T(x * cs - y * sn), T(x * sn + y * cs));
    \\}
;

// For multi-row GEMV keep both columns in one SIMD group, preserving the
// original per-column K traversal and SIMD reduction.
const GEMV_ROPE_SOURCE = GEMV_FOUR ++
    \\    *(device vec<OT, 2>*)yd = fast8_rope<OT>(y0, y1, row_base, n_base, freqs, pos, HD, RD);
    \\    *(device vec<OT, 2>*)(yd + 2) = fast8_rope<OT>(y2, y3, row_base, n_base + 2, freqs, pos, HD, RD);
    \\  }
    \\  return;
    \\}
    \\float2 pairs[BM_V];
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 2; ++i) {
    \\  const device int8_t* w_row = w_base + int64_t(i) * K;
    \\  const device half* sc_pair = sc_g + i;
    \\  float acc[BM_V] = {};
++ "\n" ++ GEMV_FULL_ROWS ++ "\n" ++
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < BM_V; ++r) pairs[r][i] = simd_sum(acc[r]);
    \\}
    \\if (l == 0u) {
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < BM_V; ++r) {
    \\    *(device vec<OT, 2>*)(y_g + int64_t(row_base + r) * N + n_base) =
    \\        fast8_rope<OT>(pairs[r].x, pairs[r].y, row_base + r, n_base, freqs, pos, HD, RD);
    \\  }
    \\}
;

pub const DEQUANT_ROWS_SOURCE: [:0]const u8 =
    \\const int N = w_shape[0];
    \\const int K = w_shape[1];
    \\const int n_rows = int(threads_per_grid.y);
    \\const int col4 = int(thread_position_in_grid.x);
    \\const int row = int(thread_position_in_grid.y);
    \\const int col = col4 * 4;
    \\if (col >= K || row >= n_rows) return;
    \\const int n = r0 + row;
    \\if (n >= N) return;
    \\const ushort l = ushort(thread_index_in_simdgroup);
    \\const int g_shift = (G == 64) ? 6 : 7;
++ DEQUANT_BLOCK;

const GATHER_DEQUANT_SOURCE: [:0]const u8 =
    \\const int N = w_shape[0];
    \\const int K = w_shape[1];
    \\const int col = int(thread_position_in_grid.x) * 4;
    \\const int row = int(thread_position_in_grid.y);
    \\const uint n = ids[row];
    \\if (n >= uint(N)) {
    \\    *(device vec<bfloat, 4>*)(y + int64_t(row) * K + col) = vec<bfloat, 4>(0);
    \\    return;
    \\}
    \\const ushort l = ushort(thread_index_in_simdgroup);
    \\constexpr int g_shift = 7;
++ DEQUANT_BLOCK;

const DEQUANT_BLOCK =
    \\const char4 q = *(const device char4*)(w + int64_t(n) * K + col);
    \\const float s = float(sc[int64_t(col >> g_shift) * N + n]);
    \\float4 v = float4(q) * s;
    \\v = fwht128_f32(v, l);
    \\v *= float4(
    \\    sm64_sign_f32(uint(col + 0)),
    \\    sm64_sign_f32(uint(col + 1)),
    \\    sm64_sign_f32(uint(col + 2)),
    \\    sm64_sign_f32(uint(col + 3)));
    \\*(device vec<bfloat, 4>*)(y + int64_t(row) * K + col) = vec<bfloat, 4>(
    \\    static_cast<bfloat>(v.x),
    \\    static_cast<bfloat>(v.y),
    \\    static_cast<bfloat>(v.z),
    \\    static_cast<bfloat>(v.w));
;

pub const SCORE_SHORTLIST_SOURCE: [:0]const u8 =
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int S = ids_shape[0];
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint l = thread_index_in_simdgroup;
    \\const int idx = int(threadgroup_position_in_grid.x) * 4 + int(sg);
    \\if (idx >= S) return;
    \\const int64_t n = int64_t(ids[idx]);
    \\if (n < 0 || n >= int64_t(N)) {
    \\  if (l == 0u) {
    \\    y[idx] = static_cast<T>(0.0f);
    \\  }
    \\  return;
    \\}
    \\const device int8_t* w_row = w + n * K;
    \\const int g_shift = (G == 64) ? 6 : 7;
    \\float acc = 0.0f;
    \\#pragma clang loop unroll_count(4)
    \\for (int j = int(l) * 16; j < K; j += 512) {
    \\  const uint4 z = *(const device uint4*)(w_row + j);
    \\  const float4 w0 = float4(as_type<char4>(z.x));
    \\  const float4 w1 = float4(as_type<char4>(z.y));
    \\  const float4 w2 = float4(as_type<char4>(z.z));
    \\  const float4 w3 = float4(as_type<char4>(z.w));
    \\  const float s = float(sc[int64_t(j >> g_shift) * N + n]);
    \\  const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + j);
    \\  const vec<T, 4> a0 = xp[0];
    \\  const vec<T, 4> a1 = xp[1];
    \\  const vec<T, 4> a2 = xp[2];
    \\  const vec<T, 4> a3 = xp[3];
    \\  const float d =
    \\      dot(float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3])), w0) +
    \\      dot(float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3])), w1) +
    \\      dot(float4(float(a2[0]), float(a2[1]), float(a2[2]), float(a2[3])), w2) +
    \\      dot(float4(float(a3[0]), float(a3[1]), float(a3[2]), float(a3[3])), w3);
    \\  acc = fma(d, s, acc);
    \\}
    \\const float ans = simd_sum(acc);
    \\if (l == 0u) {
    \\  y[idx] = static_cast<T>(ans);
    \\}
;

pub const W8A8_FALLBACK_SOURCE: [:0]const u8 =
    \\const int M = M_size;
    \\const int RPAD = xq_shape[1];
    \\const int K = xq_shape[2];
    \\const int N = GROUPED ? w_shape[1] : w_shape[0];
    \\const int KG128 = K >> 7;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint l = thread_index_in_simdgroup;
    \\const int n = int(threadgroup_position_in_grid.x) * 4 + int(sg);
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int b = int(threadgroup_position_in_grid.z);
    \\if (n >= N || row >= M) return;
    \\const int64_t x_row = int64_t(b) * RPAD + row;
    \\const device int8_t* x_ptr = xq + x_row * K;
    \\const device float* xs_ptr = xs + x_row * KG128;
    \\const int g_shift = (G == 64) ? 6 : 7;
    \\const device int8_t* w_ptr = w + (GROUPED ? (int64_t(b) * N + n) : int64_t(n)) * K;
    \\const device half* sc_b = GROUPED ? (sc + int64_t(b) * (K >> g_shift) * N) : sc;
    \\float acc = 0.0f;
    \\for (int j = int(l) * 8; j < K; j += 256) {
    \\  const uint2 wz = *(const device uint2*)(w_ptr + j);
    \\  const uint2 xz = *(const device uint2*)(x_ptr + j);
    \\  const char4 w0 = as_type<char4>(wz.x);
    \\  const char4 w1 = as_type<char4>(wz.y);
    \\  const char4 x0 = as_type<char4>(xz.x);
    \\  const char4 x1 = as_type<char4>(xz.y);
    \\  const int dot8 =
    \\      int(w0.x) * int(x0.x) + int(w0.y) * int(x0.y) +
    \\      int(w0.z) * int(x0.z) + int(w0.w) * int(x0.w) +
    \\      int(w1.x) * int(x1.x) + int(w1.y) * int(x1.y) +
    \\      int(w1.z) * int(x1.z) + int(w1.w) * int(x1.w);
    \\  const float ws_val = float(sc_b[int64_t(j >> g_shift) * N + n]);
    \\  const float xs_val = xs_ptr[j >> 7];
    \\  acc = fma(float(dot8), ws_val * xs_val, acc);
    \\}
    \\const float ans = simd_sum(acc);
    \\if (l == 0u) {
    \\  y[(int64_t(b) * M + row) * N + n] = static_cast<T>(ans);
    \\}
;

pub const NAX_HEADER: [:0]const u8 =
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\
    \\static inline float4 fast8_load_half4_safe(const device half* sc_g, int c, int cols) {
    \\  return float4(
    \\      (c + 0 < cols) ? float(sc_g[c + 0]) : 0.0f,
    \\      (c + 1 < cols) ? float(sc_g[c + 1]) : 0.0f,
    \\      (c + 2 < cols) ? float(sc_g[c + 2]) : 0.0f,
    \\      (c + 3 < cols) ? float(sc_g[c + 3]) : 0.0f);
    \\}
    \\
    \\template <typename CT>
    \\static inline void fast8_fold_32x32(
    \\    thread float4& a0, thread float4& a1, thread float4& a2, thread float4& a3,
    \\    thread float4& a4, thread float4& a5, thread float4& a6, thread float4& a7,
    \\    const thread CT& ct_c,
    \\    const device half* sc_g,
    \\    short fn,
    \\    int cols,
    \\    bool full_n,
    \\    float x0,
    \\    float x1,
    \\    float x2,
    \\    float x3) {
    \\  {
    \\    const float4 sw0 = full_n ? float4(*(const device half4*)(sc_g + fn)) : fast8_load_half4_safe(sc_g, int(fn), cols);
    \\    a0 = fma(float4(ct_c[0],  ct_c[1],  ct_c[2],  ct_c[3]),  sw0 * x0, a0);
    \\    a1 = fma(float4(ct_c[4],  ct_c[5],  ct_c[6],  ct_c[7]),  sw0 * x1, a1);
    \\    a4 = fma(float4(ct_c[16], ct_c[17], ct_c[18], ct_c[19]), sw0 * x2, a4);
    \\    a5 = fma(float4(ct_c[20], ct_c[21], ct_c[22], ct_c[23]), sw0 * x3, a5);
    \\  }
    \\  {
    \\    const float4 sw1 = full_n ? float4(*(const device half4*)(sc_g + fn + 16)) : fast8_load_half4_safe(sc_g, int(fn) + 16, cols);
    \\    a2 = fma(float4(ct_c[8],  ct_c[9],  ct_c[10], ct_c[11]), sw1 * x0, a2);
    \\    a3 = fma(float4(ct_c[12], ct_c[13], ct_c[14], ct_c[15]), sw1 * x1, a3);
    \\    a6 = fma(float4(ct_c[24], ct_c[25], ct_c[26], ct_c[27]), sw1 * x2, a6);
    \\    a7 = fma(float4(ct_c[28], ct_c[29], ct_c[30], ct_c[31]), sw1 * x3, a7);
    \\  }
    \\}
    \\
    \\template <typename T>
    \\static inline void fast8_store4_row(device T* dst, float4 v, int c0, int cols, bool fast_col) {
    \\  if (fast_col) {
    \\    *(device vec<T, 4>*)(dst + c0) = vec<T, 4>(
    \\        static_cast<T>(v.x), static_cast<T>(v.y), static_cast<T>(v.z), static_cast<T>(v.w));
    \\  } else {
    \\    if (c0 + 0 < cols) dst[c0 + 0] = static_cast<T>(v.x);
    \\    if (c0 + 1 < cols) dst[c0 + 1] = static_cast<T>(v.y);
    \\    if (c0 + 2 < cols) dst[c0 + 2] = static_cast<T>(v.z);
    \\    if (c0 + 3 < cols) dst[c0 + 3] = static_cast<T>(v.w);
    \\  }
    \\}
;

/// One SIMD group per K partition, preserving the eight-way FP32 reduction order.
const NAX_SMALL_SOURCE: [:0]const u8 =
    \\const int K = xq_shape[2];
    \\const int N = w_shape[0];
    \\const int n = int(threadgroup_position_in_grid.x) * 16;
    \\const int lane = int(thread_index_in_simdgroup);
    \\const int sg = int(simdgroup_index_in_threadgroup);
    \\const int dx = 4 * (((lane >> 2) & 2) | (lane & 1));
    \\const int dy = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    \\using namespace mpp::tensor_ops;
    \\constexpr auto mul = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto mac = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<mul, metal::execution_simdgroup> start;
    \\matmul2d<mac, metal::execution_simdgroup> add;
    \\using dims = metal::extents<int, 32, 16>;
    \\using tile = metal::tensor<device int8_t, dims, metal::tensor_inline>;
    \\auto c = start.template get_destination_cooperative_tensor<tile, tile, int>();
    \\float4 acc = 0;
    \\const int groups = K / 128;
    \\const int count = groups / 8;
    \\for (int g = sg * count; g < (sg + 1) * count; ++g) {
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 4; ++i) {
    \\    int k = g * 128 + i * 32;
    \\    tile a((device int8_t*)(xq + k), dims(), metal::array<int, 2>{1, K});
    \\    tile b((device int8_t*)(w + n * K + k), dims(), metal::array<int, 2>{1, K});
    \\    if (i == 0) start.run(a, b, c);
    \\    else add.run(a, b, c);
    \\  }
    \\  float4 sw = float4(*(const device half4*)(sc + g * N + n + dx));
    \\  acc = fma(float4(c[0], c[1], c[2], c[3]), sw * xs[dy * groups + g], acc);
    \\}
    \\threadgroup float4 partial[8][32];
    \\partial[sg][lane] = acc;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0 && dy < M_size) {
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 1; i < 8; ++i) acc += partial[i][lane];
    \\  *(device vec<T, 4>*)(y + dy * N + n + dx) = vec<T, 4>(acc);
    \\}
;

/// Fast direct-device NAX verify kernel (`BM=16, BN in {32, 64, 128}`, `BN/32` SGs x `16x32`, 0 B TG, 0 barriers).
/// Requires `N % 32 == 0` and `rpad >= ((M + 15) / 16) * 16`. Supports `G in {64, 128}`, `BN`, `GROUPED`, and `SPLIT_K` FCs.
const NAX_VERIFY_ACC: [:0]const u8 =
    \\const int M = M_size;
    \\const int RPAD = xq_shape[1];
    \\const int K = xq_shape[2];
    \\const int N = GROUPED ? w_shape[1] : w_shape[0];
    \\const int KG128 = K >> 7;
    \\const uint simd_gid = simdgroup_index_in_threadgroup;
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int b = int(threadgroup_position_in_grid.z);
    \\const int y_row = int(threadgroup_position_in_grid.y) * 16;
    \\const int n_col = int(threadgroup_position_in_grid.x) * BN + int(simd_gid) * 32;
    \\if (n_col >= N || y_row >= M) return;
    \\const int rows = min(16, M - y_row);
    \\const int64_t b_x_off = SPLIT_K ? 0 : int64_t(b) * RPAD;
    \\const device int8_t* xq_base = xq + (b_x_off + y_row) * K;
    \\const device int8_t* w_base = w + (GROUPED ? (int64_t(b) * N + n_col) : int64_t(n_col)) * K;
    \\const short dx = 4 * (((short(simd_lid) >> 2) & 2) | (short(simd_lid) & 1));
    \\const short dy = ((short(simd_lid) >> 2) & 4) | ((short(simd_lid) >> 1) & 3);
    \\const device float* xs0_ptr = xs + (b_x_off + y_row + dy) * KG128;
    \\const device float* xs1_ptr = xs + (b_x_off + y_row + dy + 8) * KG128;
    \\
    \\constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
    \\    16, 32, 32, false, true, false,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
    \\    16, 32, 32, false, true, false,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<desc_mul, metal::execution_simdgroup> gemm_op_mul;
    \\mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> gemm_op_acc;
    \\using a_extents = metal::extents<int, 32, 16>;
    \\using a_tensor = metal::tensor<device int8_t, a_extents, metal::tensor_inline>;
    \\using b_extents = metal::extents<int, 32, 32>;
    \\using b_tensor = metal::tensor<device int8_t, b_extents, metal::tensor_inline>;
    \\auto ct_c = gemm_op_mul.template get_destination_cooperative_tensor<a_tensor, b_tensor, int>();
    \\
    \\float4 acc0 = float4(0.0f);
    \\float4 acc1 = float4(0.0f);
    \\float4 acc2 = float4(0.0f);
    \\float4 acc3 = float4(0.0f);
    \\const int n_groups = (G == 64) ? (K >> 6) : KG128;
    \\const int sk_n = SPLIT_K ? int(threadgroups_per_grid.z) : 1;
    \\const int g_per = SPLIT_K ? ((n_groups + sk_n - 1) / sk_n) : n_groups;
    \\const int g_beg = SPLIT_K ? (b * g_per) : 0;
    \\const int g_end = SPLIT_K ? min(n_groups, g_beg + g_per) : n_groups;
    \\const device half* sc_base = GROUPED ? (sc + int64_t(b) * n_groups * N) : sc;
    \\#pragma clang loop unroll(disable)
    \\for (int g = g_beg; g < g_end; g++) {
    \\  const int k_base = g * G;
    \\  if (G == 64) {
    \\    {
    \\      a_tensor tA((device int8_t*)(xq_base + k_base), a_extents(), metal::array<int, 2>{1, K});
    \\      b_tensor tB((device int8_t*)(w_base + k_base), b_extents(), metal::array<int, 2>{1, K});
    \\      gemm_op_mul.run(tA, tB, ct_c);
    \\    }
    \\    {
    \\      a_tensor tA((device int8_t*)(xq_base + k_base + 32), a_extents(), metal::array<int, 2>{1, K});
    \\      b_tensor tB((device int8_t*)(w_base + k_base + 32), b_extents(), metal::array<int, 2>{1, K});
    \\      gemm_op_acc.run(tA, tB, ct_c);
    \\    }
    \\  } else {
    \\    #pragma clang loop unroll(full)
    \\    for (short s = 0; s < 4; s++) {
    \\      a_tensor tA((device int8_t*)(xq_base + k_base + 32 * int(s)), a_extents(), metal::array<int, 2>{1, K});
    \\      b_tensor tB((device int8_t*)(w_base + k_base + 32 * int(s)), b_extents(), metal::array<int, 2>{1, K});
    \\      if (s == 0) {
    \\        gemm_op_mul.run(tA, tB, ct_c);
    \\      } else {
    \\        gemm_op_acc.run(tA, tB, ct_c);
    \\      }
    \\    }
    \\  }
    \\  const int g128 = (G == 64) ? (g >> 1) : g;
    \\  const float x0 = xs0_ptr[g128];
    \\  const float x1 = xs1_ptr[g128];
    \\  const device half* sc_g = sc_base + int64_t(g) * N + n_col + dx;
    \\  const float4 sw0 = float4(*(const device half4*)(sc_g));
    \\  const float4 sw1 = float4(*(const device half4*)(sc_g + 16));
    \\  acc0 = fma(float4(ct_c[0],  ct_c[1],  ct_c[2],  ct_c[3]),  sw0 * x0, acc0);
    \\  acc1 = fma(float4(ct_c[4],  ct_c[5],  ct_c[6],  ct_c[7]),  sw0 * x1, acc1);
    \\  acc2 = fma(float4(ct_c[8],  ct_c[9],  ct_c[10], ct_c[11]), sw1 * x0, acc2);
    \\  acc3 = fma(float4(ct_c[12], ct_c[13], ct_c[14], ct_c[15]), sw1 * x1, acc3);
    \\}
;

const NAX_ROPE_SOURCE = NAX_VERIFY_ACC ++ "\n" ++
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 4; ++i) {
    \\  const int row = dy + (i & 1) * 8;
    \\  const int col = n_col + dx + (i >> 1) * 16;
    \\  if (row < rows) {
    \\    const float4 v = i == 0 ? acc0 : i == 1 ? acc1 : i == 2 ? acc2 : acc3;
    \\    device T* dst = y + int64_t(row) * N + col;
    \\    *(device vec<T, 2>*)dst = fast8_rope<T>(v.x, v.y, row, col, freqs, pos, HD, RD);
    \\    *(device vec<T, 2>*)(dst + 2) = fast8_rope<T>(v.z, v.w, row, col + 2, freqs, pos, HD, RD);
    \\  }
    \\}
;

pub const NAX_VERIFY_SOURCE: [:0]const u8 = NAX_VERIFY_ACC ++ "\n" ++
    \\device T* y_base = y + (int64_t(b) * M + y_row) * N + n_col + dx;
    \\if (dy < rows) {
    \\  *(device vec<T, 4>*)(y_base + int64_t(dy) * N) = vec<T, 4>(
    \\      static_cast<T>(acc0.x), static_cast<T>(acc0.y), static_cast<T>(acc0.z), static_cast<T>(acc0.w));
    \\  *(device vec<T, 4>*)(y_base + int64_t(dy) * N + 16) = vec<T, 4>(
    \\      static_cast<T>(acc2.x), static_cast<T>(acc2.y), static_cast<T>(acc2.z), static_cast<T>(acc2.w));
    \\}
    \\if (dy + 8 < rows) {
    \\  *(device vec<T, 4>*)(y_base + int64_t(dy + 8) * N) = vec<T, 4>(
    \\      static_cast<T>(acc1.x), static_cast<T>(acc1.y), static_cast<T>(acc1.z), static_cast<T>(acc1.w));
    \\  *(device vec<T, 4>*)(y_base + int64_t(dy + 8) * N + 16) = vec<T, 4>(
    \\      static_cast<T>(acc3.x), static_cast<T>(acc3.y), static_cast<T>(acc3.z), static_cast<T>(acc3.w));
    \\}
;

/// High-throughput zero-TG NAX prefill kernel (`BM in {32, 64, 128}, BN in {32, 64, 128}`,
/// `(BM/32) x (BN/32)` SGs of `32x32`, 0 B TG, 0 barriers, `4 x BK=32` INT32 accumulation
/// with 1 FP32 scale fold per `G` K). Supports `G in {64, 128}`, `BN`, `ALIGNED_MN`,
/// `GROUPED`, and `SPLIT_K` FCs.
pub const NAX_PREFILL_SOURCE: [:0]const u8 =
    \\const uint simd_gid = simdgroup_index_in_threadgroup;
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int b = int(threadgroup_position_in_grid.z);
    \\const int M = M_size;
    \\const int RPAD = xq_shape[1];
    \\const int K = xq_shape[2];
    \\const int N = GROUPED ? w_shape[1] : w_shape[0];
    \\const int KG128 = K >> 7;
    \\const int raw_x = int(threadgroup_position_in_grid.x);
    \\const int raw_y = int(threadgroup_position_in_grid.y);
    \\const int n_tiles = int(threadgroups_per_grid.x);
    \\const int m_tiles = int(threadgroups_per_grid.y);
    \\// Strip swizzle along M (SWZ=64 => 4096-row strips: pure N-major W reuse for M<=4096, SLC-bounded for M>4096).
    \\constexpr int SWZ = 64;
    \\const int strip = raw_y / SWZ;
    \\const int strip_h = min(SWZ, m_tiles - strip * SWZ);
    \\const int local_id = (raw_y - strip * SWZ) * n_tiles + raw_x;
    \\const int tile_n = local_id / strip_h;
    \\const int tile_m = strip * SWZ + (local_id - tile_n * strip_h);
    \\const int y_row = tile_m * BM;
    \\const int y_col = tile_n * BN;
    \\const uint wn = uint(BN >> 5);
    \\const int sg_m = int(simd_gid / wn) * 32;
    \\const int sg_n = int(simd_gid & (wn - 1u)) * 32;
    \\const int rows = min(32, M - y_row - sg_m);
    \\const int col_base = y_col + sg_n;
    \\if (rows <= 0 || col_base >= N) return;
    \\const int cols = (HEAD || ALIGNED_MN) ? 32 : min(32, N - col_base);
    \\if (cols <= 0) return;
    \\
    \\const short qid = short(simd_lid) >> 2;
    \\const short fm = (qid & 4) | ((short(simd_lid) >> 1) & 3);
    \\const short fn = ((qid & 2) | (short(simd_lid) & 1)) * 4;
    \\const int64_t b_x_off = SPLIT_K ? 0 : int64_t(b) * RPAD;
    \\const int row_base = y_row + sg_m;
    \\const bool full_m = ALIGNED_MN || (row_base + 32 <= RPAD);
    \\const bool full_n = ALIGNED_MN || (cols == 32);
    \\const bool aligned_sc = HEAD || ALIGNED_MN || (cols == 32 && (N & 3) == 0);
    \\const int r_lim = min(32, RPAD - row_base);
    \\
    \\const int n_groups = (G == 64) ? (K >> 6) : KG128;
    \\const int sk_n = SPLIT_K ? int(threadgroups_per_grid.z) : 1;
    \\const int g_per = SPLIT_K ? ((n_groups + sk_n - 1) / sk_n) : n_groups;
    \\const int g_beg = SPLIT_K ? (b * g_per) : 0;
    \\const int g_end = SPLIT_K ? min(n_groups, g_beg + g_per) : n_groups;
    \\const int k_beg = g_beg * G;
    \\const device int8_t* xq_ptr = xq + (b_x_off + row_base) * K + k_beg;
    \\const device int8_t* w_ptr = w + (GROUPED ? (int64_t(b) * N + col_base) : int64_t(col_base)) * K + k_beg;
    \\const int r0 = min(row_base + int(fm), RPAD - 1);
    \\const int r1 = min(row_base + int(fm) + 8, RPAD - 1);
    \\const int r2 = min(row_base + int(fm) + 16, RPAD - 1);
    \\const int r3 = min(row_base + int(fm) + 24, RPAD - 1);
    \\const device float* xs0 = xs + (b_x_off + r0) * KG128;
    \\const device float* xs1 = xs + (b_x_off + r1) * KG128;
    \\const device float* xs2 = xs + (b_x_off + r2) * KG128;
    \\const device float* xs3 = xs + (b_x_off + r3) * KG128;
    \\const device half* sc_ptr = sc + (GROUPED ? int64_t(b) * n_groups * N : 0) + int64_t(g_beg) * N + col_base;
    \\
    \\constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
    \\    32, 32, 32, false, true, true,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
    \\    32, 32, 32, false, true, true,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<desc_mul, metal::execution_simdgroup> gemm_mul;
    \\mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> gemm_acc;
    \\using ext_t = metal::extents<int, 32, 32>;
    \\using dev_t = metal::tensor<device int8_t, ext_t, metal::tensor_inline>;
    \\using dyn_ext_t = metal::extents<int, 32, metal::dynamic_extent>;
    \\using dyn_dev_t = metal::tensor<device int8_t, dyn_ext_t, metal::tensor_inline>;
    \\auto ct_c = gemm_mul.template get_destination_cooperative_tensor<dev_t, dev_t, int>();
    \\
    \\float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    \\float4 a4 = float4(0.0f), a5 = float4(0.0f), a6 = float4(0.0f), a7 = float4(0.0f);
    \\
    \\if (HEAD || (full_m && full_n)) {
    \\  #pragma clang loop unroll(disable)
    \\  for (int g = g_beg; g < g_end; g++) {
    \\    if (HEAD) {
    \\      // Keep a single K slice live alongside the 32x32 FP32 accumulator.
    \\      #pragma clang loop unroll(disable)
    \\      for (short s = 0; s < 4; s++) {
    \\        dev_t tA((device int8_t*)(xq_ptr + 32 * int(s)), ext_t(), metal::array<int, 2>{1, K});
    \\        dev_t tB((device int8_t*)(w_ptr  + 32 * int(s)), ext_t(), metal::array<int, 2>{1, K});
    \\        if (s == 0) gemm_mul.run(tA, tB, ct_c);
    \\        else gemm_acc.run(tA, tB, ct_c);
    \\      }
    \\    } else if (G == 64) {
    \\      #pragma clang loop unroll(full)
    \\      for (short s = 0; s < 2; s++) {
    \\        dev_t tA((device int8_t*)(xq_ptr + 32 * int(s)), ext_t(), metal::array<int, 2>{1, K});
    \\        dev_t tB((device int8_t*)(w_ptr  + 32 * int(s)), ext_t(), metal::array<int, 2>{1, K});
    \\        if (s == 0) {
    \\          gemm_mul.run(tA, tB, ct_c);
    \\        } else {
    \\          gemm_acc.run(tA, tB, ct_c);
    \\        }
    \\      }
    \\    } else {
    \\      #pragma clang loop unroll(full)
    \\      for (short s = 0; s < 4; s++) {
    \\        dev_t tA((device int8_t*)(xq_ptr + 32 * int(s)), ext_t(), metal::array<int, 2>{1, K});
    \\        dev_t tB((device int8_t*)(w_ptr  + 32 * int(s)), ext_t(), metal::array<int, 2>{1, K});
    \\        if (s == 0) {
    \\          gemm_mul.run(tA, tB, ct_c);
    \\        } else {
    \\          gemm_acc.run(tA, tB, ct_c);
    \\        }
    \\      }
    \\    }
    \\    const int g128 = (G == 64) ? (g >> 1) : g;
    \\    const float x0 = xs0[g128], x1 = xs1[g128], x2 = xs2[g128], x3 = xs3[g128];
    \\    fast8_fold_32x32(a0, a1, a2, a3, a4, a5, a6, a7, ct_c, sc_ptr, fn, 32, aligned_sc, x0, x1, x2, x3);
    \\    xq_ptr += G;
    \\    w_ptr += G;
    \\    sc_ptr += N;
    \\  }
    \\} else {
    \\  #pragma clang loop unroll(disable)
    \\  for (int g = g_beg; g < g_end; g++) {
    \\    if (G == 64) {
    \\      #pragma clang loop unroll(full)
    \\      for (short s = 0; s < 2; s++) {
    \\        dyn_dev_t tA((device int8_t*)(xq_ptr + 32 * int(s)), dyn_ext_t(r_lim), metal::array<int, 2>{1, K});
    \\        dyn_dev_t tB((device int8_t*)(w_ptr  + 32 * int(s)), dyn_ext_t(cols),  metal::array<int, 2>{1, K});
    \\        if (s == 0) {
    \\          gemm_mul.run(tA, tB, ct_c);
    \\        } else {
    \\          gemm_acc.run(tA, tB, ct_c);
    \\        }
    \\      }
    \\    } else {
    \\      #pragma clang loop unroll(full)
    \\      for (short s = 0; s < 4; s++) {
    \\        dyn_dev_t tA((device int8_t*)(xq_ptr + 32 * int(s)), dyn_ext_t(r_lim), metal::array<int, 2>{1, K});
    \\        dyn_dev_t tB((device int8_t*)(w_ptr  + 32 * int(s)), dyn_ext_t(cols),  metal::array<int, 2>{1, K});
    \\        if (s == 0) {
    \\          gemm_mul.run(tA, tB, ct_c);
    \\        } else {
    \\          gemm_acc.run(tA, tB, ct_c);
    \\        }
    \\      }
    \\    }
    \\    const int g128 = (G == 64) ? (g >> 1) : g;
    \\    const float x0 = xs0[g128], x1 = xs1[g128], x2 = xs2[g128], x3 = xs3[g128];
    \\    fast8_fold_32x32(a0, a1, a2, a3, a4, a5, a6, a7, ct_c, sc_ptr, fn, cols, aligned_sc, x0, x1, x2, x3);
    \\    xq_ptr += G;
    \\    w_ptr += G;
    \\    sc_ptr += N;
    \\  }
    \\}
    \\
    \\device T* y_out = y + (int64_t(b) * M + row_base) * N + col_base;
    \\const bool fast_col = aligned_sc;
    \\if (ALIGNED_MN || (rows == 32 && fast_col)) {
    \\  *(device vec<T, 4>*)(y_out + int64_t(fm + 0)  * N + fn)      = vec<T, 4>(static_cast<T>(a0.x), static_cast<T>(a0.y), static_cast<T>(a0.z), static_cast<T>(a0.w));
    \\  *(device vec<T, 4>*)(y_out + int64_t(fm + 0)  * N + fn + 16) = vec<T, 4>(static_cast<T>(a2.x), static_cast<T>(a2.y), static_cast<T>(a2.z), static_cast<T>(a2.w));
    \\  *(device vec<T, 4>*)(y_out + int64_t(fm + 8)  * N + fn)      = vec<T, 4>(static_cast<T>(a1.x), static_cast<T>(a1.y), static_cast<T>(a1.z), static_cast<T>(a1.w));
    \\  *(device vec<T, 4>*)(y_out + int64_t(fm + 8)  * N + fn + 16) = vec<T, 4>(static_cast<T>(a3.x), static_cast<T>(a3.y), static_cast<T>(a3.z), static_cast<T>(a3.w));
    \\  *(device vec<T, 4>*)(y_out + int64_t(fm + 16) * N + fn)      = vec<T, 4>(static_cast<T>(a4.x), static_cast<T>(a4.y), static_cast<T>(a4.z), static_cast<T>(a4.w));
    \\  *(device vec<T, 4>*)(y_out + int64_t(fm + 16) * N + fn + 16) = vec<T, 4>(static_cast<T>(a6.x), static_cast<T>(a6.y), static_cast<T>(a6.z), static_cast<T>(a6.w));
    \\  *(device vec<T, 4>*)(y_out + int64_t(fm + 24) * N + fn)      = vec<T, 4>(static_cast<T>(a5.x), static_cast<T>(a5.y), static_cast<T>(a5.z), static_cast<T>(a5.w));
    \\  *(device vec<T, 4>*)(y_out + int64_t(fm + 24) * N + fn + 16) = vec<T, 4>(static_cast<T>(a7.x), static_cast<T>(a7.y), static_cast<T>(a7.z), static_cast<T>(a7.w));
    \\} else {
    \\  if (fm + 0 < rows) {
    \\    fast8_store4_row<T>(y_out + int64_t(fm + 0) * N, a0, int(fn),      cols, fast_col);
    \\    fast8_store4_row<T>(y_out + int64_t(fm + 0) * N, a2, int(fn) + 16, cols, fast_col);
    \\  }
    \\  if (fm + 8 < rows) {
    \\    fast8_store4_row<T>(y_out + int64_t(fm + 8) * N, a1, int(fn),      cols, fast_col);
    \\    fast8_store4_row<T>(y_out + int64_t(fm + 8) * N, a3, int(fn) + 16, cols, fast_col);
    \\  }
    \\  if (fm + 16 < rows) {
    \\    fast8_store4_row<T>(y_out + int64_t(fm + 16) * N, a4, int(fn),      cols, fast_col);
    \\    fast8_store4_row<T>(y_out + int64_t(fm + 16) * N, a6, int(fn) + 16, cols, fast_col);
    \\  }
    \\  if (fm + 24 < rows) {
    \\    fast8_store4_row<T>(y_out + int64_t(fm + 24) * N, a5, int(fn),      cols, fast_col);
    \\    fast8_store4_row<T>(y_out + int64_t(fm + 24) * N, a7, int(fn) + 16, cols, fast_col);
    \\  }
    \\}
;

/// Zero-TG deterministic Split-K reduction: sums `[SK, M, N]` FP32 partials into `[M, N]` in `T`.
pub const SPLITK_REDUCE_SOURCE: [:0]const u8 =
    \\const int64_t stride = int64_t(partials_shape[1]) * int64_t(partials_shape[2]);
    \\const int64_t idx4 = int64_t(thread_position_in_grid.x) * 4;
    \\if (idx4 >= stride) return;
    \\if (idx4 + 4 <= stride && (stride & 3) == 0) {
    \\  float4 acc = *(const device float4*)(partials + idx4);
    \\  #pragma clang loop unroll(full)
    \\  for (int k = 1; k < SK; k++) {
    \\    acc += *(const device float4*)(partials + int64_t(k) * stride + idx4);
    \\  }
    \\  *(device vec<T, 4>*)(y + idx4) = vec<T, 4>(
    \\      static_cast<T>(acc.x), static_cast<T>(acc.y), static_cast<T>(acc.z), static_cast<T>(acc.w));
    \\} else {
    \\  for (int i = 0; i < 4; i++) {
    \\    const int64_t pos = idx4 + i;
    \\    if (pos < stride) {
    \\      float acc = partials[pos];
    \\      #pragma clang loop unroll(full)
    \\      for (int k = 1; k < SK; k++) {
    \\        acc += partials[int64_t(k) * stride + pos];
    \\      }
    \\      y[pos] = static_cast<T>(acc);
    \\    }
    \\  }
    \\}
;

/// M1-safe non-NAX tiled `simdgroup_half8x8 -> simdgroup_float8x8` W8A16 prefill kernel
/// (`BM=64, BN=64, BK=32`, 256 threads / 8 SGs arranged 4x2, `10,368 B` TG, `G=128`).
pub const SMAT_W8A16_SOURCE: [:0]const u8 =
    \\using Y = metal::remove_addrspace_t<metal::remove_reference_t<decltype(y[0])>>;
    \\const int M = x_shape[0];
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int G = K >> 7;
    \\constexpr int BM = 64;
    \\constexpr int BN = 64;
    \\constexpr int BK = 32;
    \\constexpr int X_STRIDE = 40;
    \\constexpr int W_STRIDE = 40;
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg_m = sg >> 1u;
    \\const uint sg_n = sg & 1u;
    \\const int tg_m = int(threadgroup_position_in_grid.y) * BM;
    \\const int tg_n = int(threadgroup_position_in_grid.x) * BN;
    \\if (tg_m >= M || tg_n >= N) return;
    \\
    \\threadgroup union {
    \\  struct {
    \\    half X[BM][X_STRIDE];
    \\    half W[BN][W_STRIDE];
    \\  } s;
    \\  float out[8][8][36];
    \\} tg;
    \\threadgroup half sc_tg[BN];
    \\
    \\// Apple Metal simdgroup_matrix<float, 8, 8> lane -> (row, col) mapping.
    \\const uint row_i = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    \\const uint col_j = ((lane >> 1u) & 4u) + 2u * (lane & 1u);
    \\
    \\float2 acc[2][4];
    \\#pragma clang loop unroll(full)
    \\for (short im = 0; im < 2; im++) {
    \\  #pragma clang loop unroll(full)
    \\  for (short in = 0; in < 4; in++) {
    \\    acc[im][in] = float2(0.0f);
    \\  }
    \\}
    \\
    \\const uint x_r = tid >> 2u;
    \\const uint x_c = (tid & 3u) * 8u;
    \\const int gm = tg_m + int(x_r);
    \\const bool valid_m = gm < M;
    \\
    \\const uint w_r = tid >> 1u;
    \\const uint w_sub = tid & 1u;
    \\const int wn = tg_n + int(w_r);
    \\const bool valid_n = (tid < 128u) && (wn < N);
    \\
    \\for (int g = 0; g < G; g++) {
    \\  if (tid < 64u) {
    \\    const int sn = tg_n + int(tid);
    \\    sc_tg[tid] = (sn < N) ? sc[int64_t(g) * N + sn] : 0.0h;
    \\  }
    \\
    \\  simdgroup_float8x8 gacc[2][4];
    \\  #pragma clang loop unroll(full)
    \\  for (short im = 0; im < 2; im++) {
    \\    #pragma clang loop unroll(full)
    \\    for (short in = 0; in < 4; in++) {
    \\      gacc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    }
    \\  }
    \\
    \\  #pragma clang loop unroll(disable)
    \\  for (int sub = 0; sub < 4; sub++) {
    \\    const int k_base = g * 128 + sub * BK;
    \\
    \\    // Cooperative load of X[64][32] across all 256 threads (8 elements per thread).
    \\    threadgroup half4* x_dst = (threadgroup half4*)(&tg.s.X[x_r][x_c]);
    \\    if (valid_m) {
    \\      const device T* xp = x + int64_t(gm) * K + k_base + int(x_c);
    \\      if constexpr (sizeof(T) == 2) {
    \\        const uint4 pair = *(const device uint4*)xp;
    \\        const vec<T, 4> a0 = as_type<vec<T, 4>>(pair.xy);
    \\        const vec<T, 4> a1 = as_type<vec<T, 4>>(pair.zw);
    \\        x_dst[0] = half4(clamp(float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3])), float4(-65504.0f), float4(65504.0f)));
    \\        x_dst[1] = half4(clamp(float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3])), float4(-65504.0f), float4(65504.0f)));
    \\      } else {
    \\        const float4 a0 = ((const device float4*)xp)[0];
    \\        const float4 a1 = ((const device float4*)xp)[1];
    \\        x_dst[0] = half4(clamp(a0, float4(-65504.0f), float4(65504.0f)));
    \\        x_dst[1] = half4(clamp(a1, float4(-65504.0f), float4(65504.0f)));
    \\      }
    \\    } else {
    \\      x_dst[0] = half4(0.0h);
    \\      x_dst[1] = half4(0.0h);
    \\    }
    \\
    \\    // Cooperative load of W[64][32] across 128 threads (16 int8 weights per thread via one uint4 load).
    \\    if (tid < 128u) {
    \\      threadgroup half4* w_dst = (threadgroup half4*)(&tg.s.W[w_r][w_sub * 16u]);
    \\      if (valid_n) {
    \\        const uint4 z = *(const device uint4*)(w + int64_t(wn) * K + k_base + int(w_sub * 16u));
    \\        w_dst[0] = half4(as_type<char4>(z.x));
    \\        w_dst[1] = half4(as_type<char4>(z.y));
    \\        w_dst[2] = half4(as_type<char4>(z.z));
    \\        w_dst[3] = half4(as_type<char4>(z.w));
    \\      } else {
    \\        w_dst[0] = half4(0.0h);
    \\        w_dst[1] = half4(0.0h);
    \\        w_dst[2] = half4(0.0h);
    \\        w_dst[3] = half4(0.0h);
    \\      }
    \\    }
    \\
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (int kk = 0; kk < BK; kk += 8) {
    \\      simdgroup_half8x8 a0, a1;
    \\      simdgroup_load(a0, &tg.s.X[sg_m * 16u][kk], X_STRIDE);
    \\      simdgroup_load(a1, &tg.s.X[sg_m * 16u + 8u][kk], X_STRIDE);
    \\      #pragma clang loop unroll(full)
    \\      for (short in = 0; in < 4; in++) {
    \\        simdgroup_half8x8 b;
    \\        simdgroup_load(b, &tg.s.W[sg_n * 32u + uint(in) * 8u][kk], W_STRIDE, ulong2(0, 0), true);
    \\        simdgroup_multiply_accumulate(gacc[0][in], a0, b, gacc[0][in]);
    \\        simdgroup_multiply_accumulate(gacc[1][in], a1, b, gacc[1][in]);
    \\      }
    \\    }
    \\
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  // Fold per-group FP16 weight scales in FP32 with zero underflow.
    \\  #pragma clang loop unroll(full)
    \\  for (short in = 0; in < 4; in++) {
    \\    const uint c = sg_n * 32u + uint(in) * 8u + col_j;
    \\    const float2 sv = float2(float(sc_tg[c]), float(sc_tg[c + 1u]));
    \\    acc[0][in] = fma(float2(gacc[0][in].thread_elements()[0], gacc[0][in].thread_elements()[1]), sv, acc[0][in]);
    \\    acc[1][in] = fma(float2(gacc[1][in].thread_elements()[0], gacc[1][in].thread_elements()[1]), sv, acc[1][in]);
    \\  }
    \\  if (g + 1 < G) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Epilogue: reuse tg.out[sg] for coalesced global stores.
    \\#pragma clang loop unroll(full)
    \\for (short im = 0; im < 2; im++) {
    \\  #pragma clang loop unroll(full)
    \\  for (short in = 0; in < 4; in++) {
    \\    const uint c0 = uint(in) * 8u + col_j;
    \\    tg.out[sg][row_i][c0] = acc[im][in].x;
    \\    tg.out[sg][row_i][c0 + 1u] = acc[im][in].y;
    \\  }
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  const int col = tg_n + int(sg_n) * 32 + int(lane);
    \\  if (col < N) {
    \\    const int row0 = tg_m + int(sg_m) * 16 + int(im) * 8;
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < 8; r++) {
    \\      const int row = row0 + r;
    \\      if (row < M) {
    \\        y[int64_t(row) * N + col] = static_cast<Y>(tg.out[sg][r][lane]);
    \\      }
    \\    }
    \\  }
    \\  if (im == 0) simdgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

const fast8_floats = [_]custom.Dtype{ .bfloat16, .float16, .float32 };
const fast8_i32_u32 = [_]custom.Dtype{ .int32, .uint32 };

fn gemvOutFilter(vals: []const custom.CtVal) bool {
    // vals: [T, OT, BM_V] — allow OT == T or OT == float32 (zero-astype applyF32Out).
    const t = vals[0].dtype;
    const ot = vals[1].dtype;
    return ot == t or ot == .float32;
}

fn gemvRopeFilter(vals: []const custom.CtVal) bool {
    return vals[0].dtype == vals[1].dtype;
}

pub const metallib_specs_array = [_]custom.KernelSpec{
    .{
        .name = "sushi_fast8_greedy",
        .source = if (custom.is_codegen) greedy_source else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "suppress", .ty = .{ .fixed = .bool_ } },
        },
        .outputs = &.{.{ .name = "pairs", .ty = .{ .fixed = .uint32 } }},
    },
    .{
        .name = "sushi_fast8_greedy_rows",
        .source = if (custom.is_codegen) greedy_rows_source else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "suppress", .ty = .{ .fixed = .bool_ } },
        },
        .outputs = &.{.{ .name = "pairs", .ty = .{ .fixed = .uint32 } }},
        .params = &.{
            .{ .name = "BM_V", .kind = .ct_int, .ints = &.{ 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "NR", .kind = .fc_int, .ints = &.{ 2, 4 } },
        },
    },
    .{
        .name = "sushi_dense_pick",
        .source = if (custom.is_codegen) greedy_pick else "",
        .inputs = &.{.{ .name = "pairs", .ty = .{ .fixed = .uint32 } }},
        .outputs = &.{.{ .name = "ids", .ty = .{ .fixed = .uint32 } }},
    },
    .{
        .name = "sushi_fast8_rotate_a16",
        .header = if (custom.is_codegen) HAD128_HEADER else "",
        .source = if (custom.is_codegen) ROTATE_A16_SOURCE else "",
        .inputs = &.{.{ .name = "x", .ty = .{ .param = "T" } }},
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
        },
    },
    .{
        .name = "sushi_fast8_quant_a8",
        .header = if (custom.is_codegen) HAD128_HEADER else "",
        .source = if (custom.is_codegen) QUANT_A8_SOURCE else "",
        .inputs = &.{.{ .name = "x", .ty = .{ .param = "T" } }},
        .outputs = &.{
            .{ .name = "xq", .ty = .{ .fixed = .int8 } },
            .{ .name = "xs", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
        },
    },
    .{
        .name = "sushi_fast8_quant_a8_g1",
        .header = if (custom.is_codegen) HAD128_HEADER else "",
        .source = if (custom.is_codegen) QUANT_A8_G1_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "M_size", .ty = .{ .fixed = .int32 }, .scalar = true },
            .{ .name = "RPAD_size", .ty = .{ .fixed = .int32 }, .scalar = true },
        },
        .outputs = &.{
            .{ .name = "xq", .ty = .{ .fixed = .int8 } },
            .{ .name = "xs", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
        },
    },
    .{
        .name = "sushi_fast8_swiglu_quant_a8",
        .header = if (custom.is_codegen) HAD128_HEADER else "",
        .source = if (custom.is_codegen) SWIGLU_QUANT_A8_SOURCE else "",
        .inputs = &.{
            .{ .name = "gate", .ty = .{ .param = "T" } },
            .{ .name = "up", .ty = .{ .param = "T" } },
            .{ .name = "clamp_limit", .ty = .{ .fixed = .float32 }, .scalar = true },
        },
        .outputs = &.{
            .{ .name = "xq", .ty = .{ .fixed = .int8 } },
            .{ .name = "xs", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
        },
    },
    .{
        .name = "sushi_fast8_gemv_w8a16",
        .source = if (custom.is_codegen) GEMV_W8A16_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &fast8_floats },
            .{ .name = "G", .kind = .fc_int, .ints = &.{ 64, 128 } },
            .{ .name = "NR", .kind = .fc_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "BM_V", .kind = .ct_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
            .{ .name = "GROUPED", .kind = .fc_bool },
        },
        .filter = gemvOutFilter,
    },
    .{
        .name = "sushi_fast8_gemv_rope",
        .header = if (custom.is_codegen) ROPE_HEADER else "",
        .source = if (custom.is_codegen) GEMV_ROPE_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "freqs", .ty = .{ .fixed = .float32 } },
            .{ .name = "pos", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
            .{ .name = "OT", .kind = .ct_dtype, .dtypes = &fast8_floats },
            .{ .name = "G", .kind = .fc_int, .ints = &.{ 64, 128 } },
            .{ .name = "NR", .kind = .fc_int, .ints = &.{ 2, 4 } },
            .{ .name = "BM_V", .kind = .ct_int, .ints = &.{ 1, 2, 3, 4 } },
            .{ .name = "GROUPED", .kind = .fc_bool },
            .{ .name = "HD", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
        },
        .filter = gemvRopeFilter,
    },
    .{
        .name = "sushi_fast8_smat_w8a16",
        .source = if (custom.is_codegen) SMAT_W8A16_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "Y" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &fast8_floats },
        },
        .filter = gemvOutFilter,
    },
    .{
        .name = "sushi_fast8_w8a8_fallback",
        .source = if (custom.is_codegen) W8A8_FALLBACK_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = .{ .fixed = .int8 } },
            .{ .name = "xs", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "M_size", .ty = .{ .fixed = .int32 }, .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
            .{ .name = "G", .kind = .fc_int, .ints = &.{ 64, 128 } },
            .{ .name = "GROUPED", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_fast8_nax_small",
        .nax = true,
        .header = if (custom.is_codegen) NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_SMALL_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = .{ .fixed = .int8 } },
            .{ .name = "xs", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "M_size", .ty = .{ .fixed = .int32 }, .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
        },
    },
    .{
        .name = "sushi_fast8_nax_verify",
        .nax = true,
        .header = if (custom.is_codegen) NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_VERIFY_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = .{ .fixed = .int8 } },
            .{ .name = "xs", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "M_size", .ty = .{ .fixed = .int32 }, .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
            .{ .name = "G", .kind = .fc_int, .ints = &.{ 64, 128 } },
            .{ .name = "BN", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
            .{ .name = "GROUPED", .kind = .fc_bool },
            .{ .name = "SPLIT_K", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_fast8_nax_rope",
        .nax = true,
        .header = if (custom.is_codegen) NAX_HEADER ++ "\n" ++ ROPE_HEADER else "",
        .source = if (custom.is_codegen) NAX_ROPE_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = .{ .fixed = .int8 } },
            .{ .name = "xs", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "M_size", .ty = .{ .fixed = .int32 }, .scalar = true },
            .{ .name = "freqs", .ty = .{ .fixed = .float32 } },
            .{ .name = "pos", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
            .{ .name = "G", .kind = .fc_int, .ints = &.{ 64, 128 } },
            .{ .name = "BN", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
            .{ .name = "GROUPED", .kind = .fc_bool },
            .{ .name = "SPLIT_K", .kind = .fc_bool },
            .{ .name = "HD", .kind = .fc_int },
            .{ .name = "RD", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_fast8_nax_prefill",
        .nax = true,
        .header = if (custom.is_codegen) NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_PREFILL_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = .{ .fixed = .int8 } },
            .{ .name = "xs", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "M_size", .ty = .{ .fixed = .int32 }, .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
            .{ .name = "G", .kind = .fc_int, .ints = &.{ 64, 128 } },
            .{ .name = "BN", .kind = .fc_int, .ints = &.{ 32, 64, 128 } },
            .{ .name = "BM", .kind = .ct_int, .ints = &.{ 32, 64, 128 } },
            .{ .name = "ALIGNED_MN", .kind = .fc_bool },
            .{ .name = "GROUPED", .kind = .fc_bool },
            .{ .name = "SPLIT_K", .kind = .fc_bool },
            .{ .name = "HEAD", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_fast8_splitk_reduce",
        .source = if (custom.is_codegen) SPLITK_REDUCE_SOURCE else "",
        .inputs = &.{.{ .name = "partials", .ty = .{ .fixed = .float32 } }},
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
            .{ .name = "SK", .kind = .fc_int, .ints = &.{ 2, 4, 8 } },
        },
    },
    .{
        .name = "sushi_fast8_gather_dequant",
        .header = if (custom.is_codegen) HAD128_HEADER else "",
        .source = if (custom.is_codegen) GATHER_DEQUANT_SOURCE else "",
        .inputs = &.{
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "ids", .ty = .{ .fixed = .uint32 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .fixed = .bfloat16 } }},
    },
    .{
        .name = "sushi_fast8_dequant_rows",
        .header = if (custom.is_codegen) HAD128_HEADER else "",
        .source = if (custom.is_codegen) DEQUANT_ROWS_SOURCE else "",
        .inputs = &.{
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "r0", .ty = .{ .fixed = .int32 }, .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .fixed = .bfloat16 } }},
        .params = &.{
            .{ .name = "G", .kind = .fc_int, .ints = &.{ 64, 128 } },
        },
    },
    .{
        .name = "sushi_fast8_score_shortlist",
        .source = if (custom.is_codegen) SCORE_SHORTLIST_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w", .ty = .{ .fixed = .int8 } },
            .{ .name = "sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "ids", .ty = .{ .param = "IT" } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &fast8_floats },
            .{ .name = "IT", .kind = .ct_dtype, .dtypes = &fast8_i32_u32 },
            .{ .name = "G", .kind = .fc_int, .ints = &.{ 64, 128 } },
        },
    },
};

pub const metallib_specs: []const custom.KernelSpec = &metallib_specs_array;

// ── Cached MLX Metal Kernels ──

var rotate_a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var quant_a8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var quant_a8_g1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var swiglu_quant_a8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gemv_rope_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gemv_w8a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var smat_w8a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var w8a8_fallback_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_small_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_rope_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_verify_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_prefill_kernel: ?mlx.mlx_fast_metal_kernel = null;
var splitk_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gather_dequant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dequant_rows_kernel: ?mlx.mlx_fast_metal_kernel = null;
var score_shortlist_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn makeKernel(
    slot: *?mlx.mlx_fast_metal_kernel,
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    source: [*:0]const u8,
    header: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

fn applyKernel(
    k: mlx.mlx_fast_metal_kernel,
    cfg: mlx.mlx_fast_metal_kernel_config,
    ins: []const mlx.mlx_array,
    outs: []mlx.mlx_array,
    s: mlx.mlx_stream,
) !void {
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    for (outs, 0..) |*o, i| {
        mlx.check(mlx.mlx_vector_array_get(o, ov, i)) catch |e| {
            for (outs[0..i]) |prev| _ = mlx.mlx_array_free(prev);
            return e;
        };
    }
}

fn isSupportedActDtype(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

fn readShape(arr: mlx.mlx_array, buf: *[8]c_int) ![]const c_int {
    const sh = mlx.getShape(arr);
    if (sh.len > 8) return error.InvalidShape;
    @memcpy(buf[0..sh.len], sh);
    return buf[0..sh.len];
}

const WeightInfo = struct {
    n: c_int,
    k: c_int,
    g: c_int,
    groups: c_int = 1,
    grouped: bool = false,
};

fn validateWeight(w: mlx.mlx_array, sc: mlx.mlx_array, expected_k: c_int) !WeightInfo {
    if (!isFast8(w) or sc.ctx == null) return error.InvalidFast8Weight;
    if (mlx.mlx_array_dtype(sc) != .float16) return error.InvalidFast8ScaleDtype;
    var wb: [8]c_int = undefined;
    var sb: [8]c_int = undefined;
    const wsh = try readShape(w, &wb);
    const ssh = try readShape(sc, &sb);
    if (wsh.len != 2 or ssh.len != 2) return error.InvalidFast8Shape;
    const n = wsh[0];
    const k = wsh[1];
    if (n <= 0 or k <= 0 or @mod(k, 128) != 0) return error.InvalidFast8Shape;
    if (expected_k > 0 and k != expected_k) return error.Fast8KDimMismatch;
    if (ssh[1] != n or ssh[0] <= 0) return error.InvalidFast8ScaleShape;
    const g: c_int = if (ssh[0] * 128 == k)
        128
    else if (ssh[0] * 64 == k)
        64
    else
        return error.InvalidFast8GroupSize;
    return .{ .n = n, .k = k, .g = g, .groups = 1, .grouped = false };
}

fn validateGroupedWeight(w: mlx.mlx_array, sc: mlx.mlx_array, groups: u32, expected_k: c_int) !struct { wi: WeightInfo, flat_2d: bool } {
    if (groups == 0) return error.InvalidFast8Shape;
    if (groups == 1) {
        const wi = try validateWeight(w, sc, expected_k);
        return .{ .wi = wi, .flat_2d = false };
    }
    if (!isFast8(w) or sc.ctx == null) return error.InvalidFast8Weight;
    if (mlx.mlx_array_dtype(sc) != .float16) return error.InvalidFast8ScaleDtype;
    var wb: [8]c_int = undefined;
    var sb: [8]c_int = undefined;
    const wsh = try readShape(w, &wb);
    const ssh = try readShape(sc, &sb);
    const grp_i: c_int = std.math.cast(c_int, groups) orelse return error.ShapeOverflow;
    if (wsh.len == 3 and ssh.len == 3) {
        if (wsh[0] != grp_i or ssh[0] != grp_i) return error.InvalidFast8Shape;
        const n = wsh[1];
        const k = wsh[2];
        if (n <= 0 or k <= 0 or @mod(k, 128) != 0) return error.InvalidFast8Shape;
        if (expected_k > 0 and k != expected_k) return error.Fast8KDimMismatch;
        if (ssh[2] != n or ssh[1] <= 0) return error.InvalidFast8ScaleShape;
        const g: c_int = if (ssh[1] * 128 == k)
            128
        else if (ssh[1] * 64 == k)
            64
        else
            return error.InvalidFast8GroupSize;
        return .{ .wi = .{ .n = n, .k = k, .g = g, .groups = grp_i, .grouped = true }, .flat_2d = false };
    }
    // Also accept 2D flat `[groups * N_g, K]` + `[K / G, groups * N_g]` (reshaped to 3D on the fly).
    if (wsh.len == 2 and ssh.len == 2) {
        const total_n = wsh[0];
        const k = wsh[1];
        if (total_n <= 0 or @mod(total_n, grp_i) != 0 or k <= 0 or @mod(k, 128) != 0) return error.InvalidFast8Shape;
        if (expected_k > 0 and k != expected_k) return error.Fast8KDimMismatch;
        if (ssh[1] != total_n or ssh[0] <= 0) return error.InvalidFast8ScaleShape;
        const g: c_int = if (ssh[0] * 128 == k)
            128
        else if (ssh[0] * 64 == k)
            64
        else
            return error.InvalidFast8GroupSize;
        return .{ .wi = .{ .n = @divExact(total_n, grp_i), .k = k, .g = g, .groups = grp_i, .grouped = true }, .flat_2d = true };
    }
    return error.InvalidFast8Shape;
}

pub fn canPreQuant(w: mlx.mlx_array, sc: mlx.mlx_array, expected_k: c_int) bool {
    _ = validateWeight(w, sc, expected_k) catch return false;
    return true;
}

fn ensureContiguous(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, a, false, s));
    return out;
}

fn prepareGroupedWeights(
    s: mlx.mlx_stream,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    wi: WeightInfo,
    flat_2d: bool,
) !struct { wc: mlx.mlx_array, scc: mlx.mlx_array } {
    if (!flat_2d) {
        const wc = try ensureContiguous(s, w);
        errdefer _ = mlx.mlx_array_free(wc);
        const scc = try ensureContiguous(s, sc);
        return .{ .wc = wc, .scc = scc };
    }
    const w0 = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(w0);
    var wc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(wc);
    try mlx.check(mlx.mlx_reshape(&wc, w0, &[_]c_int{ wi.groups, wi.n, wi.k }, 3, s));

    const kg = @divExact(wi.k, wi.g);
    const sc0 = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(sc0);
    var sc3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc3);
    try mlx.check(mlx.mlx_reshape(&sc3, sc0, &[_]c_int{ kg, wi.groups, wi.n }, 3, s));
    var sct = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sct);
    try mlx.check(mlx.mlx_transpose_axes(&sct, sc3, &[_]c_int{ 1, 0, 2 }, 3, s));
    const scc = try ensureContiguous(s, sct);
    return .{ .wc = wc, .scc = scc };
}

// ── Public API ──

/// FP16/BF16/FP32 `sm64_fwht128_v1` rotation along `K` for small-M W8A16 GEMV
/// (zero activation quantization error). Preserves exact shape and dtype of `x`.
pub fn rotateA16Rows(s: mlx.mlx_stream, x: mlx.mlx_array) !mlx.mlx_array {
    if (x.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt)) return error.UnsupportedDtype;
    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len < 2) return error.InvalidShape;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or @mod(k, 128) != 0) return error.InvalidShape;
    const rows_usize = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows_usize == 0) return error.InvalidShape;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return error.ShapeOverflow;

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, xc, &[_]c_int{ rows, k }, 2, s));

    const elems_per_thread: c_int = if (dt == .float32) 4 else 8;
    const gx: c_int = @divExact(k, elems_per_thread);
    const tg_x: c_int = @min(gx, if (rows <= 8) (if (elems_per_thread == 8) @as(c_int, 64) else 128) else 256);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, k }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));

    const mk = try makeKernel(&rotate_a16_kernel, "sushi_fast8_rotate_a16", &.{"x"}, &.{"y"}, ROTATE_A16_SOURCE, HAD128_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{x2}, &outs, s);
    const y2 = outs[0];
    if (xsh.len == 2) return y2;
    defer _ = mlx.mlx_array_free(y2);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_reshape(&y, y2, xsh.ptr, xsh.len, s));
    return y;
}

/// Dynamic `H128 + A128` activation quantization.
/// Handles 2D `[M, K]` or 3D `[B, M, K]` (and arbitrary `[..., M, K]` flattened to `[1, total_rows, K]`),
/// BF16/FP16/FP32 input. Pads `M` to a multiple of 64 (or 128 when `M >= 128`, plus 16 rows when `grouped_pad`)
/// with zero-padded tail rows for NAX safety.
pub fn quantizeRows(s: mlx.mlx_stream, x: mlx.mlx_array, grouped_pad: bool) !QuantizedActivation {
    if (x.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt)) return error.UnsupportedDtype;
    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len < 2) return error.InvalidShape;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or @mod(k, 128) != 0) return error.InvalidShape;

    const batch: c_int = if (xsh.len == 3) xsh[0] else 1;
    const rows: c_int = if (xsh.len == 3)
        xsh[1]
    else blk: {
        const total = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
        break :blk std.math.cast(c_int, total) orelse return error.ShapeOverflow;
    };
    if (batch <= 0 or rows <= 0) return error.InvalidShape;

    const extra: i64 = if (grouped_pad) 16 else 0;
    const pad_align: i64 = if (grouped_pad)
        (if (rows >= 128) @as(i64, 128) else 64)
    else if (rows <= 16)
        16
    else if (rows <= 32)
        32
    else if (rows < 128)
        64
    else
        128;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + extra + pad_align - 1, pad_align) * pad_align) orelse return error.ShapeOverflow;
    const kg: c_int = @divExact(k, 128);

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x3);
    try mlx.check(mlx.mlx_reshape(&x3, xc, &[_]c_int{ batch, rows, k }, 3, s));

    const gx: c_int = @divExact(k, 4);
    // Spread short verify batches across more cores. One SIMD group owns a full FWHT.
    const short = rows <= 16 and !grouped_pad and batch == 1;
    const tg_x: c_int = @min(gx, if (short) @as(c_int, 64) else 256);
    const tg_y: c_int = if (short)
        1
    else if (tg_x <= 128 and @mod(rpad, 4) == 0 and @as(i64, tg_x) * 4 <= 512)
        4
    else if (tg_x <= 128 and @mod(rpad, 2) == 0)
        2
    else
        1;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, rpad, k }, 3, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, rpad, kg }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, rpad, batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, tg_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));

    const mk = try makeKernel(&quant_a8_kernel, "sushi_fast8_quant_a8", &.{"x"}, &.{ "xq", "xs" }, QUANT_A8_SOURCE, HAD128_HEADER);
    var outs = [_]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{x3}, &outs, s);
    return .{
        .xq = outs[0],
        .xs = outs[1],
        .rows = rows,
        .rpad = rpad,
        .k = k,
        .batch = batch,
    };
}

/// Fused `H128` rotation + per-row `A_G1` INT8 quantization (1 FP32 scale per entire row, 0 inner-K folds).
/// Shared helper for `G1` NAX kernels (e.g. `FAST-PAC`).
/// Accepts `[M, K]`, `[B, M, K]`, or `[..., M, K]` in `bfloat16`/`float16`/`float32`, `K % 128 == 0`.
/// Returns `xq: int8 [batch, rpad, K]` and `xs: float32 [batch, rpad]` with zero-padded tail rows.
pub fn quantizeRowsG1(s: mlx.mlx_stream, x: mlx.mlx_array) !QuantizedActivation {
    if (x.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt)) return error.UnsupportedDtype;
    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len < 2) return error.InvalidShape;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or @mod(k, 128) != 0) return error.InvalidShape;

    const batch: c_int = if (xsh.len == 3) xsh[0] else 1;
    const rows: c_int = if (xsh.len == 3)
        xsh[1]
    else blk: {
        const total = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
        break :blk std.math.cast(c_int, total) orelse return error.ShapeOverflow;
    };
    if (batch <= 0 or rows <= 0) return error.InvalidShape;

    // Pad rows to 128 when rows >= 128 (tgnax128), 64 when rows > 64 (tgnax64), else 32 (regnax32).
    const pad_unit: i64 = if (rows >= 128) 128 else if (rows > 64) 64 else 32;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + pad_unit - 1, pad_unit) * pad_unit) orelse return error.ShapeOverflow;

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x3);
    try mlx.check(mlx.mlx_reshape(&x3, xc, &[_]c_int{ batch, rows, k }, 3, s));

    const m_arr = try mlx.newInt(rows);
    defer _ = mlx.mlx_array_free(m_arr);
    const rpad_arr = try mlx.newInt(rpad);
    defer _ = mlx.mlx_array_free(rpad_arr);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, rpad, k }, 3, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, rpad }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, rpad, batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));

    const mk = try makeKernel(&quant_a8_g1_kernel, "sushi_fast8_quant_a8_g1", &.{ "x", "M_size", "RPAD_size" }, &.{ "xq", "xs" }, QUANT_A8_G1_SOURCE, HAD128_HEADER);
    var outs = [_]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{ x3, m_arr, rpad_arr }, &outs, s);
    return .{
        .xq = outs[0],
        .xs = outs[1],
        .rows = rows,
        .rpad = rpad,
        .k = k,
        .batch = batch,
    };
}

/// Fused `(clamped) SwiGLU(gate, up) -> H128 + A128` activation quantization for `FAST8` `down` projections.
/// Supports optional positive `clamp_limit` (matches `min(g, lim) * sigmoid(...) * clamp(u, -lim, lim)`).
pub fn quantizeSwigluRows(
    s: mlx.mlx_stream,
    gate: mlx.mlx_array,
    up: mlx.mlx_array,
    grouped_pad: bool,
    clamp_limit: ?f32,
) !?QuantizedActivation {
    if (gate.ctx == null or up.ctx == null) return null;
    const dt = mlx.mlx_array_dtype(gate);
    if (!isSupportedActDtype(dt) or mlx.mlx_array_dtype(up) != dt) return null;
    var gb: [8]c_int = undefined;
    var ub: [8]c_int = undefined;
    const gsh = readShape(gate, &gb) catch return null;
    const ush = readShape(up, &ub) catch return null;
    if (gsh.len < 2 or gsh.len != ush.len) return null;
    for (gsh, ush) |a, b| if (a != b) return null;
    const k = gsh[gsh.len - 1];
    if (k <= 0 or @mod(k, 128) != 0) return null;

    const batch: c_int = if (gsh.len == 3) gsh[0] else 1;
    const rows: c_int = if (gsh.len == 3)
        gsh[1]
    else blk: {
        const total = mlx.mlx_array_size(gate) / @as(usize, @intCast(k));
        break :blk std.math.cast(c_int, total) orelse return null;
    };
    if (batch <= 0 or rows <= 0) return null;

    const extra: i64 = if (grouped_pad) 16 else 0;
    const pad_align: i64 = if (grouped_pad)
        (if (rows >= 128) @as(i64, 128) else 64)
    else if (rows <= 16)
        16
    else if (rows <= 32)
        32
    else if (rows < 128)
        64
    else
        128;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + extra + pad_align - 1, pad_align) * pad_align) orelse return null;
    const kg: c_int = @divExact(k, 128);

    const gc = try ensureContiguous(s, gate);
    defer _ = mlx.mlx_array_free(gc);
    const uc = try ensureContiguous(s, up);
    defer _ = mlx.mlx_array_free(uc);
    var gate3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate3);
    var up3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up3);
    try mlx.check(mlx.mlx_reshape(&gate3, gc, &[_]c_int{ batch, rows, k }, 3, s));
    try mlx.check(mlx.mlx_reshape(&up3, uc, &[_]c_int{ batch, rows, k }, 3, s));

    const lim_arr = try mlx.newFloat(clamp_limit orelse 0.0);
    defer _ = mlx.mlx_array_free(lim_arr);

    const gx: c_int = @divExact(k, 4);
    const tg_x: c_int = @min(gx, 256);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, rpad, k }, 3, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, rpad, kg }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, rpad, batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));

    const mk = try makeKernel(&swiglu_quant_a8_kernel, "sushi_fast8_swiglu_quant_a8", &.{ "gate", "up", "clamp_limit" }, &.{ "xq", "xs" }, SWIGLU_QUANT_A8_SOURCE, HAD128_HEADER);
    var outs = [_]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{ gate3, up3, lim_arr }, &outs, s);
    return .{
        .xq = outs[0],
        .xs = outs[1],
        .rows = rows,
        .rpad = rpad,
        .k = k,
        .batch = batch,
    };
}

var greedy_kernel: ?mlx.mlx_fast_metal_kernel = null;
var greedy_rows_kernel: ?mlx.mlx_fast_metal_kernel = null;
var pick_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn greedyArgmax(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, suppress: ?mlx.mlx_array) !mlx.mlx_array {
    const wi = try validateWeight(w, sc, try greedyWidth(x));
    if (wi.n != 262144) return error.InvalidShape;
    return greedyArgmaxForN(s, x, w, sc, suppress, wi.n);
}

pub const greedyArgmaxRows = greedyArgmax;

fn greedyArgmaxForN(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, suppress: ?mlx.mlx_array, n: c_int) !mlx.mlx_array {
    const rows = mlx.getShape(x)[0];
    if (rows == 1) {
        if (@mod(n, 16) != 0) return error.InvalidShape;
        const mk = try makeKernel(&greedy_kernel, "sushi_fast8_greedy", &.{ "x", "w", "sc", "suppress" }, &.{"pairs"}, greedy_source, "");
        return greedyRows(s, mk, x, w, sc, suppress, @divExact(n, 16));
    }
    const nr: c_int = if (rows == 2 and @mod(n, 16) == 0) 4 else 2;
    const rows_per_tg: c_int = 4 * nr;
    if (@mod(n, rows_per_tg) != 0) return error.InvalidShape;
    const tiles = @divExact(n, rows_per_tg);
    const rotated = try rotateA16Rows(s, x);
    defer _ = mlx.mlx_array_free(rotated);
    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);
    const mask = if (suppress) |m| blk: {
        const shape = mlx.getShape(m);
        if (mlx.mlx_array_dtype(m) != .bool_ or shape.len != 1 or shape[0] != n) return error.InvalidShape;
        break :blk try ensureContiguous(s, m);
    } else try mlx.newData(&[_]bool{false}, &.{1}, .bool_);
    defer _ = mlx.mlx_array_free(mask);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, tiles, 2 }, 3, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tiles * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_V", rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NR", nr));
    const mk = try makeKernel(&greedy_rows_kernel, "sushi_fast8_greedy_rows", &.{ "x", "w", "sc", "suppress" }, &.{"pairs"}, greedy_rows_source, "");
    var pairs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ rotated, wc, scc, mask }, &pairs, s);
    defer _ = mlx.mlx_array_free(pairs[0]);

    const pick = try makeKernel(&pick_kernel, "sushi_dense_pick", &.{"pairs"}, &.{"ids"}, greedy_pick, "");
    const reduce = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(reduce);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(reduce, &[_]c_int{rows}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(reduce, 256, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(reduce, 256, 1, 1));
    var ids = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(pick, reduce, &pairs, &ids, s);
    return ids[0];
}

/// Pre-warms `sushi_fast8_greedy`, `sushi_fast8_greedy_rows` (`BM_V = 2..8`), and `sushi_dense_pick`
/// on a tiny dummy weight so greedy decode and verify rounds incur zero late PSO compilations.
pub fn warmGreedyHead(s: mlx.mlx_stream) !void {
    const z_w: [16 * 128]i8 = @splat(0);
    const z_sc: [16]u16 = @splat(0);
    const z_x: [8 * 128]u16 = @splat(0);
    const dw = try mlx.newData(&z_w, &.{ 16, 128 }, .int8);
    defer _ = mlx.mlx_array_free(dw);
    const dsc = try mlx.newData(&z_sc, &.{ 1, 16 }, .float16);
    defer _ = mlx.mlx_array_free(dsc);
    for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |t| {
        const x = try mlx.newData(&z_x, &.{ t, 128 }, .bfloat16);
        defer _ = mlx.mlx_array_free(x);
        const ids = try greedyArgmaxForN(s, x, dw, dsc, null, 16);
        defer _ = mlx.mlx_array_free(ids);
        try mlx.check(mlx.mlx_array_eval(ids));
    }
}

pub fn greedyWidth(x: mlx.mlx_array) !c_int {
    if (x.ctx == null or mlx.mlx_array_dtype(x) != .bfloat16) return error.UnsupportedDtype;
    var buf: [8]c_int = undefined;
    const sh = try readShape(x, &buf);
    if (sh.len != 2 or sh[0] < 1 or sh[0] > 8 or sh[1] <= 0) return error.InvalidShape;
    return sh[1];
}

/// Each row follows the single-token A16 accumulation order, including on NAX.
pub fn greedyRows(s: mlx.mlx_stream, mk: mlx.mlx_fast_metal_kernel, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, suppress: ?mlx.mlx_array, tiles: c_int) !mlx.mlx_array {
    const rotated = try rotateA16Rows(s, x);
    defer _ = mlx.mlx_array_free(rotated);
    const rows = mlx.getShape(rotated)[0];
    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, tiles, 2 }, 3, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tiles * 128, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    var pairs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    const mask = if (suppress) |m| blk: {
        const shape = mlx.getShape(m);
        if (mlx.mlx_array_dtype(m) != .bool_ or shape.len != 1 or shape[0] != mlx.getShape(w)[0]) return error.InvalidShape;
        break :blk try ensureContiguous(s, m);
    } else try mlx.newData(&[_]bool{false}, &.{1}, .bool_);
    defer _ = mlx.mlx_array_free(mask);
    try applyKernel(mk, cfg, &.{ rotated, wc, scc, mask }, &pairs, s);
    defer _ = mlx.mlx_array_free(pairs[0]);

    const pick = try makeKernel(&pick_kernel, "sushi_dense_pick", &.{"pairs"}, &.{"ids"}, greedy_pick, "");
    const reduce = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(reduce);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(reduce, &[_]c_int{rows}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(reduce, 256, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(reduce, 256, 1, 1));
    var ids = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(pick, reduce, &pairs, &ids, s);
    return ids[0];
}

fn gemvW8A16(
    s: mlx.mlx_stream,
    x_rot: mlx.mlx_array,
    wc: mlx.mlx_array,
    scc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    in_dtype: mlx.mlx_dtype,
    out_dtype: mlx.mlx_dtype,
    rope: ?Rope,
) !mlx.mlx_array {
    // Paired GEMV has no masked loads. Use a single row per tile for a
    // non-NAX tail that would otherwise leave the last tile incomplete.
    const bm_v: c_int = if (rope != null)
        (if (rows > 4 and @mod(rows, 4) != 0) 1 else @min(rows, 4))
    else
        @min(rows, 8);
    // Use NR=4 (16 rows/TG, coalesced half4 scales + 4x x-reuse) on wide N for BM_V <= 2;
    // NR=2 (8 rows/TG, coalesced half2 scales + 2x x-reuse) on mid/wide N for BM_V = 1..8; NR=1 otherwise.
    const nr: c_int = if (rope != null)
        (if (rows == 1 and wi.n >= 1280) @as(c_int, 4) else 2)
    else if (bm_v <= 2 and @mod(wi.n, 4) == 0 and @as(i64, wi.n) * @as(i64, wi.groups) >= 2560)
        4
    else if (@mod(wi.n, 2) == 0 and @as(i64, wi.n) * @as(i64, wi.groups) >= 1280)
        2
    else
        1;
    const rows_per_tg: i64 = @as(i64, 4) * @as(i64, nr);
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + rows_per_tg - 1, rows_per_tg) * 128) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + @as(i64, bm_v) - 1, @as(i64, bm_v))) orelse return error.ShapeOverflow;
    const grid_z: c_int = if (wi.grouped) wi.groups else 1;

    var out_shape_buf = [_]c_int{ wi.groups, rows, wi.n };
    const out_shape: []const c_int = if (wi.grouped) out_shape_buf[0..3] else out_shape_buf[1..3];

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, grid_z));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", in_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", wi.g));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NR", nr));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_V", bm_v));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "GROUPED", wi.grouped));

    if (rope) |rp| {
        try rp.configure(cfg);
        const mk = try makeKernel(&gemv_rope_kernel, "sushi_fast8_gemv_rope", &.{ "x", "w", "sc", "freqs", "pos" }, &.{"y"}, GEMV_ROPE_SOURCE, ROPE_HEADER);
        var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
        try applyKernel(mk, cfg, &.{ x_rot, wc, scc, rp.freqs, rp.pos }, &outs, s);
        return outs[0];
    }
    const mk = try makeKernel(&gemv_w8a16_kernel, "sushi_fast8_gemv_w8a16", &.{ "x", "w", "sc" }, &.{"y"}, GEMV_W8A16_SOURCE, "");
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_rot, wc, scc }, &outs, s);
    return outs[0];
}

fn smatW8A16(
    s: mlx.mlx_stream,
    x_rot: mlx.mlx_array,
    wc: mlx.mlx_array,
    scc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    in_dtype: mlx.mlx_dtype,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const threads: c_int = 256;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * threads) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + 63, 64)) orelse return error.ShapeOverflow;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, wi.n }, 2, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", in_dtype));

    const mk = try makeKernel(&smat_w8a16_kernel, "sushi_fast8_smat_w8a16", &.{ "x", "w", "sc" }, &.{"y"}, SMAT_W8A16_SOURCE, "");
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_rot, wc, scc }, &outs, s);
    return outs[0];
}

fn reduceSplitK(
    s: mlx.mlx_stream,
    partials: mlx.mlx_array,
    rows: c_int,
    n: c_int,
    sk: c_int,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const total: i64 = @as(i64, rows) * @as(i64, n);
    const gx: c_int = std.math.cast(c_int, @divTrunc(total + 3, 4)) orelse return error.ShapeOverflow;
    const tg_x: c_int = @min(gx, 256);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, n }, 2, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SK", sk));

    const mk = try makeKernel(&splitk_reduce_kernel, "sushi_fast8_splitk_reduce", &.{"partials"}, &.{"y"}, SPLITK_REDUCE_SOURCE, "");
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{partials}, &outs, s);
    return outs[0];
}

fn selectSplitK(wi: WeightInfo, rows: c_int, batch: c_int, base_tgs: i64) c_int {
    if (wi.grouped or batch != 1 or rows > 64) return 1;
    const n_groups: i64 = @divExact(wi.k, wi.g);
    if (n_groups < 16 or base_tgs >= 160) return 1;
    if (base_tgs <= 40 and n_groups >= 32) return 8;
    if (base_tgs <= 80 and n_groups >= 16) return 4;
    return 2;
}

fn dispatchPreQuantCore(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    wc: mlx.mlx_array,
    scc: mlx.mlx_array,
    wi: WeightInfo,
    out_dtype: mlx.mlx_dtype,
    rope: ?Rope,
) !mlx.mlx_array {
    const m_arr = try mlx.newInt(qa.rows);
    defer _ = mlx.mlx_array_free(m_arr);

    var out_shape_buf: [3]c_int = .{ qa.batch, qa.rows, wi.n };
    const out_shape: []const c_int = if (qa.batch == 1 and !wi.grouped) out_shape_buf[1..3] else out_shape_buf[0..3];

    if (!nax_gate.verifyQmmNaxAvailable()) {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));
        const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 3, 4) * 128) orelse return error.ShapeOverflow;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, qa.rows, qa.batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", wi.g));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "GROUPED", wi.grouped));

        const mk = try makeKernel(&w8a8_fallback_kernel, "sushi_fast8_w8a8_fallback", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, W8A8_FALLBACK_SOURCE, "");
        var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
        try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
        return outs[0];
    }

    // The 16-row NAX load needs padding. Only the first eight rows participate in the reduction.
    if (rope == null and !wi.grouped and qa.batch == 1 and qa.rows >= 5 and qa.rows <= 8 and qa.rpad >= 16 and
        wi.g == 128 and wi.k == 5120 and wi.n <= 1280 and @mod(wi.n, 32) == 0)
    {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(wi.n, 16) * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));
        const mk = try makeKernel(&nax_small_kernel, "sushi_fast8_nax_small", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, NAX_SMALL_SOURCE, NAX_HEADER);
        var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
        try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
        return outs[0];
    }

    // A padded 32-row tile avoids reading the entire wide head twice for M=17..31.
    const narrow = !wi.grouped and wi.n <= 512;
    const head = !wi.grouped and wi.n >= 65536 and @mod(wi.n, 32) == 0 and wi.g == 128 and
        qa.rows > 16 and qa.rows <= 32 and qa.rpad >= 32 and out_dtype == .float32;
    const verify = qa.rows <= 16 or
        (qa.rows <= 32 and narrow) or
        (qa.rows < 32 and !wi.grouped and wi.n >= 65536 and !head) or
        (narrow and qa.rows > 64 and qa.rows <= 256);
    const verify_tiles = @divTrunc(qa.rows - 1, 16) + 1;
    if (verify and @mod(wi.n, 32) == 0 and @divTrunc(qa.rpad, 16) >= verify_tiles) {
        const t128: i64 = @divTrunc(@as(i64, wi.n) + 127, 128) * @as(i64, qa.batch);
        const t64: i64 = @divTrunc(@as(i64, wi.n) + 63, 64) * @as(i64, qa.batch);
        const bn_v: c_int = if (t128 >= 160) 128 else if (t64 >= 20 or wi.grouped) 64 else 32;
        const base_tgs: i64 = @divTrunc(@as(i64, wi.n) + bn_v - 1, bn_v) * @as(i64, qa.batch);
        const sk: c_int = if (rope != null) 1 else selectSplitK(wi, qa.rows, qa.batch, base_tgs);
        const split_k = sk > 1;
        const tg_threads: c_int = bn_v;
        const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + bn_v - 1, bn_v) * @as(i64, tg_threads)) orelse return error.ShapeOverflow;
        const grid_z: c_int = if (split_k) sk else qa.batch;
        const k_dtype: mlx.mlx_dtype = if (split_k) .float32 else out_dtype;

        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        if (split_k) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ sk, qa.rows, wi.n }, 3, .float32));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, verify_tiles, grid_z));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", k_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", wi.g));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BN", bn_v));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "GROUPED", wi.grouped));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "SPLIT_K", split_k));

        if (rope) |rp| {
            try rp.configure(cfg);
            const mk = try makeKernel(&nax_rope_kernel, "sushi_fast8_nax_rope", &.{ "xq", "xs", "w", "sc", "M_size", "freqs", "pos" }, &.{"y"}, NAX_ROPE_SOURCE, NAX_HEADER ++ "\n" ++ ROPE_HEADER);
            var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
            try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr, rp.freqs, rp.pos }, &outs, s);
            return outs[0];
        }
        const mk = try makeKernel(&nax_verify_kernel, "sushi_fast8_nax_verify", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, NAX_VERIFY_SOURCE, NAX_HEADER);
        var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
        try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
        if (!split_k) return outs[0];
        defer _ = mlx.mlx_array_free(outs[0]);
        return reduceSplitK(s, outs[0], qa.rows, wi.n, sk, out_dtype);
    }

    // Use smaller threadgroups for narrow prefill grids without Split-K.
    const small_n = !wi.grouped and wi.n <= 1280;
    const bm: c_int = if (qa.rows <= 32)
        32
    else if (qa.rows >= 65 and small_n)
        32
    else
        64;
    const m_tiles: i64 = @divTrunc(@as(i64, qa.rows) + @as(i64, bm) - 1, @as(i64, bm));
    const bn: c_int = if (bm == 32 and qa.rows >= 65 and small_n)
        32
    else if (qa.rows <= 64 and !wi.grouped and wi.n <= 512 and bm == 64)
        32
    else
        64;
    const n_tiles: i64 = @divTrunc(@as(i64, wi.n) + @as(i64, bn) - 1, @as(i64, bn));
    const base_tgs: i64 = n_tiles * m_tiles * @as(i64, qa.batch);
    const sk: c_int = selectSplitK(wi, qa.rows, qa.batch, base_tgs);
    const split_k = sk > 1;
    const tg_threads: c_int = @divExact(bm, 32) * @divExact(bn, 32) * 32;
    const grid_x: c_int = std.math.cast(c_int, n_tiles * @as(i64, tg_threads)) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, m_tiles) orelse return error.ShapeOverflow;
    const grid_z: c_int = if (split_k) sk else qa.batch;
    const aligned_mn = @mod(wi.n, 32) == 0 and @mod(qa.rows, 32) == 0;
    const k_dtype: mlx.mlx_dtype = if (split_k) .float32 else out_dtype;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    if (split_k) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ sk, qa.rows, wi.n }, 3, .float32));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, grid_z));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", k_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", wi.g));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BN", bn));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGNED_MN", aligned_mn));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "HEAD", head));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "GROUPED", wi.grouped));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "SPLIT_K", split_k));

    const mk = try makeKernel(&nax_prefill_kernel, "sushi_fast8_nax_prefill", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, NAX_PREFILL_SOURCE, NAX_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
    if (!split_k) return outs[0];
    defer _ = mlx.mlx_array_free(outs[0]);
    return reduceSplitK(s, outs[0], qa.rows, wi.n, sk, out_dtype);
}

/// W8A8 projection on an already-quantized `QuantizedActivation` (`xq`, `xs`).
/// Returns `[rows, N]` when `qa.batch == 1` or `[batch, rows, N]` when `qa.batch > 1`, in `out_dtype`.
pub fn linearPreQuant(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    if (!isSupportedActDtype(out_dtype)) return error.UnsupportedDtype;
    if (qa.batch <= 0 or qa.rows <= 0 or qa.rpad < qa.rows or qa.k <= 0 or @mod(qa.k, 128) != 0) {
        return error.InvalidQuantizedActivation;
    }
    const wi = try validateWeight(w, sc, qa.k);
    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);
    return dispatchPreQuantCore(s, qa, wc, scc, wi, out_dtype, null);
}

/// W8A8 projection on an already-quantized `QuantizedActivation` reshaped to `x_shape[..-1] ++ [N]`.
pub fn linearPreQuantShape(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    x_shape: []const c_int,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const wi = try validateWeight(w, sc, qa.k);
    const y = try linearPreQuant(s, qa, w, sc, out_dtype);
    if (x_shape.len == 2 and qa.batch == 1) return y;
    if (x_shape.len == 3 and qa.batch > 1 and qa.batch == x_shape[0] and qa.rows == x_shape[1]) return y;
    return try reshapeToLeading(s, y, x_shape, wi.n);
}

fn reshapeToLeading(s: mlx.mlx_stream, y2d: mlx.mlx_array, xsh: []const c_int, n: c_int) !mlx.mlx_array {
    if (xsh.len == 2) return y2d;
    defer _ = mlx.mlx_array_free(y2d);
    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0 .. xsh.len - 1], xsh[0 .. xsh.len - 1]);
    out_shape[xsh.len - 1] = n;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y2d, out_shape[0..xsh.len].ptr, xsh.len, s));
    return out;
}

/// Dense FAST8 linear projection returning explicit `out_dtype` (`x`'s dtype or `.float32`)
/// without casting `x` first (zero `astype` dispatch on both W8A16 GEMV and W8A8 NAX).
pub fn linearOut(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    return project(s, x, w, sc, out_dtype, null);
}

pub fn linearF32Out(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array) !mlx.mlx_array {
    return linearOut(s, x, w, sc, .float32);
}

pub const Rope = struct {
    freqs: mlx.mlx_array,
    pos: mlx.mlx_array,
    hd: c_int,
    rd: c_int,

    fn configure(self: Rope, cfg: mlx.mlx_fast_metal_kernel_config) !void {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HD", self.hd));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", self.rd));
    }
};

/// Project up to 16 flattened rows, applying interleaved RoPE to the last rd
/// channels of each hd-wide head. Positions are i32 per row, frequencies f32 per pair.
pub fn matmulRope(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, rp: Rope) !mlx.mlx_array {
    if (x.ctx == null or rp.freqs.ctx == null or rp.pos.ctx == null) return error.InvalidInput;
    if (mlx.mlx_array_dtype(rp.freqs) != .float32 or mlx.mlx_array_dtype(rp.pos) != .int32) return error.UnsupportedDtype;
    const freqs = try ensureContiguous(s, rp.freqs);
    defer _ = mlx.mlx_array_free(freqs);
    const pos = try ensureContiguous(s, rp.pos);
    defer _ = mlx.mlx_array_free(pos);
    return project(s, x, w, sc, mlx.mlx_array_dtype(x), .{ .freqs = freqs, .pos = pos, .hd = rp.hd, .rd = rp.rd });
}

fn project(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    out_dtype: mlx.mlx_dtype,
    rope: ?Rope,
) !mlx.mlx_array {
    if (x.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt) or !isSupportedActDtype(out_dtype)) return error.UnsupportedDtype;
    if (out_dtype != dt and out_dtype != .float32) return error.UnsupportedDtype;
    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len < 2) return error.InvalidShape;
    const k = xsh[xsh.len - 1];
    if (k <= 0) return error.InvalidShape;
    const wi = try validateWeight(w, sc, k);

    const rows_usize = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows_usize == 0) return error.InvalidShape;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return error.ShapeOverflow;

    if (rope) |rp| {
        if (mlx.mlx_array_ndim(rp.freqs) == 0 or mlx.mlx_array_ndim(rp.pos) == 0) return error.InvalidShape;
        if (rows > 16 or rp.hd <= 0 or @mod(rp.hd, 32) != 0 or @mod(wi.n, rp.hd) != 0 or
            rp.rd <= 0 or rp.rd > rp.hd or @mod(rp.rd, 2) != 0 or
            mlx.mlx_array_size(rp.pos) != rows_usize or mlx.mlx_array_size(rp.freqs) != @as(usize, @intCast(@divExact(rp.rd, 2)))) return error.InvalidShape;
    }
    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, xc, &[_]c_int{ rows, k }, 2, s));

    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);
    if (rows <= 4 or !nax_gate.verifyQmmNaxAvailable()) {
        const x_rot = try rotateA16Rows(s, x2);
        defer _ = mlx.mlx_array_free(x_rot);
        const y2 = if (rope == null and rows > 8 and wi.g == 128 and dt != .float32 and !nax_gate.verifyQmmNaxAvailable())
            try smatW8A16(s, x_rot, wc, scc, wi, rows, dt, out_dtype)
        else
            try gemvW8A16(s, x_rot, wc, scc, wi, rows, dt, out_dtype, rope);
        return try reshapeToLeading(s, y2, xsh, wi.n);
    }

    const qa = try quantizeRows(s, x2, false);
    defer qa.deinit();
    const y2 = try dispatchPreQuantCore(s, qa, wc, scc, wi, out_dtype, rope);
    return try reshapeToLeading(s, y2, xsh, wi.n);
}

/// Dense FAST8 linear projection: accepts arbitrary leading dims `[..., M, K]`,
/// returns `[..., M, N]` in `x`'s dtype.
pub fn linear(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array) !mlx.mlx_array {
    if (x.ctx == null) return error.InvalidInput;
    return linearOut(s, x, w, sc, mlx.mlx_array_dtype(x));
}

/// Shared-input FAST8 projections returning explicit `out_dtype` (`x`'s dtype or `.float32`):
/// rotates (`M <= 4` or non-NAX) or quantizes (`M >= 5` and NAX) `x` ONCE and dispatches all siblings `(ws[i], scs[i])`.
pub fn matmulSharedOut(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    ws: []const mlx.mlx_array,
    scs: []const mlx.mlx_array,
    outs: []mlx.mlx_array,
    out_dtype: mlx.mlx_dtype,
) !void {
    if (ws.len != scs.len or outs.len < ws.len) return error.InvalidSharedArgs;
    if (ws.len == 0) return;
    if (x.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt) or !isSupportedActDtype(out_dtype)) return error.UnsupportedDtype;
    if (out_dtype != dt and out_dtype != .float32) return error.UnsupportedDtype;
    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len < 2) return error.InvalidShape;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or @mod(k, 128) != 0) return error.InvalidShape;

    for (ws, scs) |w, sc| {
        _ = try validateWeight(w, sc, k);
    }

    const rows_usize = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows_usize == 0) return error.InvalidShape;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return error.ShapeOverflow;

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, xc, &[_]c_int{ rows, k }, 2, s));

    @memset(outs[0..ws.len], .{});
    errdefer for (outs[0..ws.len]) |*a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    };

    if (rows <= 4 or !nax_gate.verifyQmmNaxAvailable()) {
        const x_rot = try rotateA16Rows(s, x2);
        defer _ = mlx.mlx_array_free(x_rot);
        for (ws, scs, 0..) |w, sc, i| {
            const wi = try validateWeight(w, sc, k);
            const wc = try ensureContiguous(s, w);
            defer _ = mlx.mlx_array_free(wc);
            const scc = try ensureContiguous(s, sc);
            defer _ = mlx.mlx_array_free(scc);
            const y2 = if (rows > 8 and wi.g == 128 and dt != .float32 and !nax_gate.verifyQmmNaxAvailable())
                try smatW8A16(s, x_rot, wc, scc, wi, rows, dt, out_dtype)
            else
                try gemvW8A16(s, x_rot, wc, scc, wi, rows, dt, out_dtype, null);
            outs[i] = try reshapeToLeading(s, y2, xsh, wi.n);
        }
        return;
    }

    const qa = try quantizeRows(s, x2, false);
    defer qa.deinit();
    for (ws, scs, 0..) |w, sc, i| {
        const wi = try validateWeight(w, sc, k);
        const y2 = try linearPreQuant(s, qa, w, sc, out_dtype);
        outs[i] = try reshapeToLeading(s, y2, xsh, wi.n);
    }
}

/// Shared-input FAST8 projections (`x`'s dtype): rotates or quantizes `x` ONCE and projects all siblings.
pub fn matmulShared(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    ws: []const mlx.mlx_array,
    scs: []const mlx.mlx_array,
    outs: []mlx.mlx_array,
) !void {
    if (x.ctx == null) return error.InvalidInput;
    return matmulSharedOut(s, x, ws, scs, outs, mlx.mlx_array_dtype(x));
}

pub const linearShared = matmulShared;

/// Grouped FAST8 linear projection with explicit `out_dtype` (`x`'s dtype or `.float32`).
/// Expects `x`: `[groups, M, K]`, `w`: `[groups, N_g, K]` (or flat `[groups * N_g, K]`),
/// `scales`: `[groups, K / G, N_g]` (or flat `[K / G, groups * N_g]`).
/// Executes all `groups` in a single Metal dispatch (W8A16 GEMV for `M <= 4`, NAX verify for `5 <= M <= 64`,
/// zero-TG NAX prefill for `M >= 65`). Returns `[groups, M, N_g]` in `out_dtype`.
pub fn matmulGroupedOut(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    groups: u32,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    if (groups == 1) return linearOut(s, x, w, scales, out_dtype);
    if (x.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt) or !isSupportedActDtype(out_dtype)) return error.UnsupportedDtype;
    if (out_dtype != dt and out_dtype != .float32) return error.UnsupportedDtype;

    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len != 3) return error.InvalidShape;
    const grp_i: c_int = std.math.cast(c_int, groups) orelse return error.ShapeOverflow;
    if (xsh[0] != grp_i or xsh[1] <= 0) return error.InvalidShape;
    const rows = xsh[1];
    const k = xsh[2];

    const vw = try validateGroupedWeight(w, scales, groups, k);
    const wi = vw.wi;
    const prep = try prepareGroupedWeights(s, w, scales, wi, vw.flat_2d);
    defer _ = mlx.mlx_array_free(prep.wc);
    defer _ = mlx.mlx_array_free(prep.scc);

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);

    if (rows <= 4 or !nax_gate.verifyQmmNaxAvailable()) {
        const x_rot = try rotateA16Rows(s, xc);
        defer _ = mlx.mlx_array_free(x_rot);
        return gemvW8A16(s, x_rot, prep.wc, prep.scc, wi, rows, dt, out_dtype, null);
    }

    const qa = try quantizeRows(s, xc, false);
    defer qa.deinit();
    return dispatchPreQuantCore(s, qa, prep.wc, prep.scc, wi, out_dtype, null);
}

/// Grouped FAST8 linear projection (`[groups, M, K] -> [groups, M, N_g]` in `x`'s dtype).
pub fn matmulGrouped(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    groups: u32,
) !mlx.mlx_array {
    if (x.ctx == null) return error.InvalidInput;
    return matmulGroupedOut(s, x, w, scales, groups, mlx.mlx_array_dtype(x));
}

/// Dequantizes rows `[r0, r1)` of a 2D `FAST8` weight (`w: int8 [N, K]`, `sc: float16 [K/G, N]`)
/// via `H128^-1(codes * scales)` into contiguous `bfloat16 [r1 - r0, K]`.
pub fn dequantizeChunk(
    s: mlx.mlx_stream,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    r0: c_int,
    r1: c_int,
) !mlx.mlx_array {
    const wi = try validateWeight(w, sc, 0);
    if (r0 < 0 or r1 <= r0 or r1 > wi.n) return error.InvalidRowRange;
    const n_rows = r1 - r0;

    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);

    const r0_arr = try mlx.newInt(r0);
    defer _ = mlx.mlx_array_free(r0_arr);

    const gx: c_int = @divExact(wi.k, 4);
    const tg_x: c_int = @min(gx, 256);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ n_rows, wi.k }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, n_rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", wi.g));

    const mk = try makeKernel(&dequant_rows_kernel, "sushi_fast8_dequant_rows", &.{ "w", "sc", "r0" }, &.{"y"}, DEQUANT_ROWS_SOURCE, HAD128_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ wc, scc, r0_arr }, &outs, s);
    return outs[0];
}

/// Gather [T] token IDs directly into [T, K] BF16 embeddings. Each SIMD group
/// inverts one signed H128 block. Out-of-range IDs yield a zero row.
pub fn gatherDequantRows(s: mlx.mlx_stream, w: mlx.mlx_array, sc: mlx.mlx_array, ids: mlx.mlx_array) !mlx.mlx_array {
    const wi = try validateWeight(w, sc, 0);
    if (wi.g != 128) return error.InvalidFast8GroupSize;
    if (ids.ctx == null or mlx.mlx_array_dtype(ids) != .uint32) return error.InvalidIdsDtype;
    var buf: [8]c_int = undefined;
    const shape = try readShape(ids, &buf);
    if (shape.len != 1 or shape[0] <= 0) return error.InvalidShape;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ shape[0], wi.k }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(wi.k, 4), shape[0], 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    const mk = try makeKernel(&gather_dequant_kernel, "sushi_fast8_gather_dequant", &.{ "w", "sc", "ids" }, &.{"y"}, GATHER_DEQUANT_SOURCE, HAD128_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ w, sc, ids }, &outs, s);
    return outs[0];
}

/// Exact W8A16 `FAST8` shortlist rescoring for `S` candidate vocab rows (`ids`).
/// Accepts `x` (`[1, K]` or `[1, 1, K]`, BF16/FP16/FP32) and `ids` (`[S]` or `[1, S]`, uint32/int32).
pub fn scoreShortlist(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    ids: mlx.mlx_array,
) !mlx.mlx_array {
    if (x.ctx == null or ids.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt)) return error.UnsupportedDtype;
    const id_dt = mlx.mlx_array_dtype(ids);
    if (id_dt != .uint32 and id_dt != .int32) return error.UnsupportedIdsDtype;

    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len < 2) return error.InvalidShape;
    const k = xsh[xsh.len - 1];
    const wi = try validateWeight(w, sc, k);
    const total_rows = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (total_rows != 1) return error.InvalidShape;

    const s_usize = mlx.mlx_array_size(ids);
    if (s_usize == 0) return error.InvalidShape;
    const s_len: c_int = std.math.cast(c_int, s_usize) orelse return error.ShapeOverflow;

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, xc, &[_]c_int{ 1, k }, 2, s));

    const x_rot = try rotateA16Rows(s, x2);
    defer _ = mlx.mlx_array_free(x_rot);

    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);
    const idsc = try ensureContiguous(s, ids);
    defer _ = mlx.mlx_array_free(idsc);
    var ids1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids1);
    try mlx.check(mlx.mlx_reshape(&ids1, idsc, &[_]c_int{s_len}, 1, s));

    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, s_len) + 3, 4) * 128) orelse return error.ShapeOverflow;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{s_len}, 1, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "IT", id_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", wi.g));

    const mk = try makeKernel(&score_shortlist_kernel, "sushi_fast8_score_shortlist", &.{ "x", "w", "sc", "ids" }, &.{"y"}, SCORE_SHORTLIST_SOURCE, "");
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_rot, wc, scc, ids1 }, &outs, s);
    const y1d = outs[0];
    defer _ = mlx.mlx_array_free(y1d);

    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0 .. xsh.len - 1], xsh[0 .. xsh.len - 1]);
    out_shape[xsh.len - 1] = s_len;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y1d, out_shape[0..xsh.len].ptr, xsh.len, s));
    return out;
}

// ── Unit Tests & CPU Reference Oracle ──

fn cpuSm64Sign(k: usize) f32 {
    var z: u64 = @as(u64, k) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z ^= z >> 31;
    return if ((z & 1) != 0) -1.0 else 1.0;
}

fn cpuFwht128Inplace(buf: []f32) void {
    std.debug.assert(buf.len == 128);
    var stride: usize = 1;
    while (stride < 128) : (stride <<= 1) {
        var j: usize = 0;
        while (j < 128) : (j += stride << 1) {
            for (0..stride) |i| {
                const a = buf[j + i];
                const b = buf[j + i + stride];
                buf[j + i] = a + b;
                buf[j + i + stride] = a - b;
            }
        }
    }
    const norm: f32 = 0.08838834764831845;
    for (buf) |*v| v.* *= norm;
}

fn cpuRotateRow(src: []const f32, dst: []f32) void {
    std.debug.assert(src.len == dst.len and src.len % 128 == 0);
    for (0..src.len) |k| {
        dst[k] = src[k] * cpuSm64Sign(k);
    }
    var blk: usize = 0;
    while (blk < src.len) : (blk += 128) {
        cpuFwht128Inplace(dst[blk .. blk + 128]);
    }
}

fn cpuRint(x: f32) f32 {
    return @round(x - @rem(x, 2.0)) + blk: {
        const rem2 = @rem(x, 2.0);
        if (rem2 == 0.5 or rem2 == -0.5) break :blk 0.0;
        if (rem2 == 1.5) break :blk 2.0;
        if (rem2 == -1.5) break :blk -2.0;
        break :blk @round(rem2);
    };
}

fn cpuQuantizeRow(rot: []const f32, xq: []i8, xs: []f32) void {
    const k = rot.len;
    const kg = k / 128;
    for (0..kg) |g| {
        const slice = rot[g * 128 .. (g + 1) * 128];
        var amax: f32 = 0.0;
        for (slice) |v| {
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        const scale: f32 = if (amax > 0.0) @max(amax / 127.0, 1e-20) else 0.0;
        xs[g] = scale;
        for (0..128) |i| {
            if (amax > 0.0) {
                const qf = std.math.clamp(cpuRint(slice[i] / scale), -127.0, 127.0);
                xq[g * 128 + i] = @intFromFloat(qf);
            } else {
                xq[g * 128 + i] = 0;
            }
        }
    }
}

fn cpuQuantizeRowG1(rot: []const f32, xq: []i8) f32 {
    var amax: f32 = 0.0;
    for (rot) |v| {
        const av = @abs(v);
        if (av > amax) amax = av;
    }
    const scale: f32 = if (amax > 0.0) @max(amax / 127.0, 1e-20) else 0.0;
    const inv_s: f32 = if (scale > 0.0) 1.0 / scale else 0.0;
    for (rot, 0..) |v, i| {
        if (scale > 0.0) {
            const qf = std.math.clamp(cpuRint(v * inv_s), -127.0, 127.0);
            xq[i] = @intFromFloat(qf);
        } else {
            xq[i] = 0;
        }
    }
    return scale;
}

fn cpuRelL2(got: []const f32, ref: []const f32) f64 {
    std.debug.assert(got.len == ref.len);
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (got, ref) |g, r| {
        const d: f64 = @as(f64, g) - @as(f64, r);
        num += d * d;
        den += @as(f64, r) * @as(f64, r);
    }
    return if (den > 0.0) @sqrt(num / den) else @sqrt(num);
}

fn roundToDtypeF32(v: f32, dt: mlx.mlx_dtype) f32 {
    return switch (dt) {
        .float16 => @floatCast(@as(f16, @floatCast(v))),
        .bfloat16 => blk: {
            const bits: u32 = @bitCast(v);
            const bf: u16 = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
            break :blk @bitCast(@as(u32, bf) << 16);
        },
        else => v,
    };
}

const SyntheticCase = struct {
    w_arr: mlx.mlx_array,
    sc_arr: mlx.mlx_array,
    w_host: []i8,
    sc_host: []f16,

    fn deinit(self: SyntheticCase, al: std.mem.Allocator) void {
        _ = mlx.mlx_array_free(self.w_arr);
        _ = mlx.mlx_array_free(self.sc_arr);
        al.free(self.w_host);
        al.free(self.sc_host);
    }
};

fn fillSyntheticI8(dst: []i8, rnd: std.Random) void {
    const pat_len: usize = 65521; // prime to avoid row aliasing across common power-of-two K
    var pat: [pat_len]i8 = undefined;
    const init_len = @min(dst.len, pat_len);
    for (pat[0..init_len]) |*v| {
        const r: i32 = @intCast(rnd.uintLessThan(u32, 255));
        v.* = @intCast(r - 127);
    }
    if (dst.len <= pat_len) {
        @memcpy(dst, pat[0..dst.len]);
        return;
    }
    var pos: usize = 0;
    var row: usize = 0;
    while (pos < dst.len) {
        const rem = dst.len - pos;
        const off = (row *% 131 + 17) % pat_len;
        const take = @min(rem, pat_len - off);
        @memcpy(dst[pos .. pos + take], pat[off .. off + take]);
        pos += take;
        row += 1;
    }
}

fn makeSyntheticFast8Weight(al: std.mem.Allocator, n: usize, k: usize, g: usize, seed: u64) !SyntheticCase {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();

    const w_host = try al.alloc(i8, n * k);
    errdefer al.free(w_host);
    fillSyntheticI8(w_host, rnd);

    const kg = k / g;
    const sc_host = try al.alloc(f16, kg * n);
    errdefer al.free(sc_host);
    for (sc_host) |*v| {
        const sf: f32 = 0.002 + rnd.float(f32) * 0.02;
        v.* = @floatCast(sf);
    }

    const w_arr = try mlx.newData(w_host.ptr, &[_]c_int{ @intCast(n), @intCast(k) }, .int8);
    errdefer _ = mlx.mlx_array_free(w_arr);
    const sc_arr = try mlx.newData(sc_host.ptr, &[_]c_int{ @intCast(kg), @intCast(n) }, .float16);
    errdefer _ = mlx.mlx_array_free(sc_arr);
    try mlx.check(mlx.mlx_array_eval(w_arr));
    try mlx.check(mlx.mlx_array_eval(sc_arr));

    return .{ .w_arr = w_arr, .sc_arr = sc_arr, .w_host = w_host, .sc_host = sc_host };
}

fn makeSyntheticGroupedWeight(al: std.mem.Allocator, groups: usize, n_g: usize, k: usize, g: usize, seed: u64) !SyntheticCase {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();

    const w_host = try al.alloc(i8, groups * n_g * k);
    errdefer al.free(w_host);
    fillSyntheticI8(w_host, rnd);

    const kg = k / g;
    const sc_host = try al.alloc(f16, groups * kg * n_g);
    errdefer al.free(sc_host);
    for (sc_host) |*v| {
        const sf: f32 = 0.002 + rnd.float(f32) * 0.02;
        v.* = @floatCast(sf);
    }

    const w_arr = try mlx.newData(w_host.ptr, &[_]c_int{ @intCast(groups), @intCast(n_g), @intCast(k) }, .int8);
    errdefer _ = mlx.mlx_array_free(w_arr);
    const sc_arr = try mlx.newData(sc_host.ptr, &[_]c_int{ @intCast(groups), @intCast(kg), @intCast(n_g) }, .float16);
    errdefer _ = mlx.mlx_array_free(sc_arr);
    try mlx.check(mlx.mlx_array_eval(w_arr));
    try mlx.check(mlx.mlx_array_eval(sc_arr));

    return .{ .w_arr = w_arr, .sc_arr = sc_arr, .w_host = w_host, .sc_host = sc_host };
}

fn makeSyntheticInput(al: std.mem.Allocator, s: mlx.mlx_stream, shape: []const c_int, dt: mlx.mlx_dtype, seed: u64) !struct { arr: mlx.mlx_array, f32_host: []f32 } {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var count: usize = 1;
    for (shape) |d| count *= @intCast(d);
    const f32_host = try al.alloc(f32, count);
    errdefer al.free(f32_host);
    for (f32_host) |*v| {
        const raw = (rnd.float(f32) * 2.0 - 1.0) * 1.5;
        v.* = roundToDtypeF32(raw, dt);
    }
    const f32_arr = try mlx.newData(f32_host.ptr, shape, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f32_arr, dt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return .{ .arr = out, .f32_host = f32_host };
}

fn cpuRefW8A16(
    al: std.mem.Allocator,
    x_f32: []const f32,
    w_host: []const i8,
    sc_host: []const f16,
    m: usize,
    n: usize,
    k: usize,
    g: usize,
    dt: mlx.mlx_dtype,
) ![]f32 {
    const out = try al.alloc(f32, m * n);
    errdefer al.free(out);
    const rot = try al.alloc(f32, k);
    defer al.free(rot);
    for (0..m) |row| {
        cpuRotateRow(x_f32[row * k .. (row + 1) * k], rot);
        for (rot) |*v| v.* = roundToDtypeF32(v.*, dt);
        for (0..n) |col| {
            var acc: f64 = 0.0;
            var j: usize = 0;
            while (j < k) : (j += g) {
                const grp = j / g;
                const scale: f64 = @floatCast(sc_host[grp * n + col]);
                var partial: f64 = 0.0;
                for (0..g) |i| {
                    partial += @as(f64, rot[j + i]) * @as(f64, @floatFromInt(w_host[col * k + j + i]));
                }
                acc += partial * scale;
            }
            out[row * n + col] = @floatCast(acc);
        }
    }
    return out;
}

fn cpuRefW8A8Exact(
    al: std.mem.Allocator,
    x_f32: []const f32,
    w_host: []const i8,
    sc_host: []const f16,
    m: usize,
    n: usize,
    k: usize,
    g: usize,
) ![]f32 {
    const out = try al.alloc(f32, m * n);
    errdefer al.free(out);
    const rot = try al.alloc(f32, k);
    defer al.free(rot);
    const xq = try al.alloc(i8, k);
    defer al.free(xq);
    const xs = try al.alloc(f32, k / 128);
    defer al.free(xs);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * k .. (row + 1) * k], rot);
        cpuQuantizeRow(rot, xq, xs);
        for (0..n) |col| {
            var acc: f64 = 0.0;
            var j: usize = 0;
            while (j < k) : (j += g) {
                const grp = j / g;
                const g128 = j / 128;
                const w_scale: f64 = @floatCast(sc_host[grp * n + col]);
                const x_scale: f64 = xs[g128];
                var idot: i32 = 0;
                for (0..g) |i| {
                    idot += @as(i32, xq[j + i]) * @as(i32, w_host[col * k + j + i]);
                }
                acc += @as(f64, @floatFromInt(idot)) * (w_scale * x_scale);
            }
            out[row * n + col] = @floatCast(acc);
        }
    }
    return out;
}

/// Exact CPU FP64 reference over sampled output columns `cols` across all `M` rows.
/// Avoids MLX's `float32` NAX `reduced_precision=true` (~7e-4) while verifying head, middle, and tail tiles
/// on giant shapes (e.g. `32768x1280`, `129280x5120`) in milliseconds.
fn cpuRefSampledCols(
    al: std.mem.Allocator,
    x_f32: []const f32,
    w_host: []const i8,
    sc_host: []const f16,
    m: usize,
    n: usize,
    k: usize,
    g: usize,
    dt: mlx.mlx_dtype,
    w8a16: bool,
    cols: []const usize,
) ![]f32 {
    const out = try al.alloc(f32, m * cols.len);
    errdefer al.free(out);
    const rot = try al.alloc(f32, k);
    defer al.free(rot);
    const xq = try al.alloc(i8, k);
    defer al.free(xq);
    const xs = try al.alloc(f32, k / 128);
    defer al.free(xs);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * k .. (row + 1) * k], rot);
        if (w8a16) {
            for (rot) |*v| v.* = roundToDtypeF32(v.*, dt);
        } else {
            cpuQuantizeRow(rot, xq, xs);
        }
        for (cols, 0..) |col, ci| {
            var acc: f64 = 0.0;
            var j: usize = 0;
            while (j < k) : (j += g) {
                const grp = j / g;
                const w_scale: f64 = @floatCast(sc_host[grp * n + col]);
                if (w8a16) {
                    var partial: f64 = 0.0;
                    for (0..g) |i| {
                        partial += @as(f64, rot[j + i]) * @as(f64, @floatFromInt(w_host[col * k + j + i]));
                    }
                    acc += partial * w_scale;
                } else {
                    const x_scale: f64 = xs[j / 128];
                    var idot: i32 = 0;
                    for (0..g) |i| {
                        idot += @as(i32, xq[j + i]) * @as(i32, w_host[col * k + j + i]);
                    }
                    acc += @as(f64, @floatFromInt(idot)) * (w_scale * x_scale);
                }
            }
            out[row * cols.len + ci] = @floatCast(acc);
        }
    }
    return out;
}

fn gatherSampledCols(al: std.mem.Allocator, full: []const f32, m: usize, n: usize, cols: []const usize) ![]f32 {
    const out = try al.alloc(f32, m * cols.len);
    for (0..m) |r| {
        for (cols, 0..) |c, ci| {
            out[r * cols.len + ci] = full[r * n + c];
        }
    }
    return out;
}

fn buildSampledCols(n: usize, buf: *[72]usize) []const usize {
    var k: usize = 0;
    const addRange = struct {
        fn run(dst: *[72]usize, len: *usize, start: usize, end: usize) void {
            for (start..end) |c| {
                var dup = false;
                for (dst[0..len.*]) |prev| {
                    if (prev == c) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    dst[len.*] = c;
                    len.* += 1;
                }
            }
        }
    }.run;
    if (n <= 64) {
        addRange(buf, &k, 0, n);
        return buf[0..k];
    }
    if (n < 128) {
        addRange(buf, &k, 0, 64);
        addRange(buf, &k, n - 8, n);
        return buf[0..k];
    }
    // 8x8 layout spanning head [0..7], all 8 16-col sub-tiles of BN=128 (and all 64 residues mod 64), and tail [n-8..n-1].
    const mid128 = (n / 2) & ~@as(usize, 127);
    addRange(buf, &k, 0, 8);
    addRange(buf, &k, mid128 + 16, mid128 + 24);
    addRange(buf, &k, mid128 + 32, mid128 + 40);
    addRange(buf, &k, mid128 + 48, mid128 + 56);
    addRange(buf, &k, mid128 + 72, mid128 + 80);
    addRange(buf, &k, mid128 + 88, mid128 + 96);
    addRange(buf, &k, mid128 + 104, mid128 + 112);
    if ((n - 8) % 128 < 112) {
        addRange(buf, &k, mid128 + 120, mid128 + 128);
    }
    addRange(buf, &k, n - 8, n);
    return buf[0..k];
}

test "fast8_dense: W8A16 GEMV parity M=1..4 across bf16/f16/f32 out and G=128/64" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const Case = struct { m: usize, n: usize, k: usize, g: usize };
    const cases = [_]Case{
        .{ .m = 1, .n = 384, .k = 512, .g = 128 },
        .{ .m = 2, .n = 512, .k = 512, .g = 64 },
        .{ .m = 3, .n = 387, .k = 512, .g = 128 },
        .{ .m = 4, .n = 1280, .k = 512, .g = 128 },
        .{ .m = 1, .n = 512, .k = 1280, .g = 128 }, // K % 512 == 256
    };

    for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
        for (cases, 0..) |c, ci| {
            const wt = try makeSyntheticFast8Weight(al, c.n, c.k, c.g, 0xF801 + ci * 17);
            defer wt.deinit(al);
            try testing.expect(isFast8(wt.w_arr));
            try testing.expectEqual(c.n, outDim(wt.w_arr));

            const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, @intCast(c.m), @intCast(c.k) }, dt, 0xA100 + ci * 31);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }

            // Native output dtype parity.
            const y = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
            defer _ = mlx.mlx_array_free(y);
            try testing.expectEqualSlices(c_int, &[_]c_int{ 1, @intCast(c.m), @intCast(c.n) }, mlx.getShape(y));
            try testing.expectEqual(dt, mlx.mlx_array_dtype(y));

            const got = try test_support.evalToF32(al, y, c.m * c.n, s);
            defer al.free(got);
            const ref = try cpuRefW8A16(al, inp.f32_host, wt.w_host, wt.sc_host, c.m, c.n, c.k, c.g, dt);
            defer al.free(ref);

            // Also verify zero-astype linearOut(..., .float32) matches unrounded FP32 ref tightly.
            if (dt != .float32) {
                const y_f32 = try linearOut(s, inp.arr, wt.w_arr, wt.sc_arr, .float32);
                defer _ = mlx.mlx_array_free(y_f32);
                try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y_f32));
                const got_f32 = try test_support.evalToF32(al, y_f32, c.m * c.n, s);
                defer al.free(got_f32);
                try testing.expect(cpuRelL2(got_f32, ref) < 1.0e-4);
            }

            for (ref) |*v| v.* = roundToDtypeF32(v.*, dt);
            try testing.expect(cpuRelL2(got, ref) < 2.0e-4);
        }
    }
}

test "fast8_dense: production trunk shapes across M=1, 8, 64, 256 and bf16/f16/f32 out" {
    try @import("tensor/api.zig").requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const Shape = struct { name: []const u8, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .name = "wkv", .n = 512, .k = 5120 },
        .{ .name = "wq_a", .n = 1280, .k = 5120 },
        .{ .name = "wq_b", .n = 32768, .k = 1280 },
        .{ .name = "wo_b", .n = 5120, .k = 8192 },
        .{ .name = "shared_w1_w3", .n = 2304, .k = 5120 },
        .{ .name = "shared_w2", .n = 5120, .k = 2304 },
    };

    for (shapes, 0..) |sh, si| {
        const wt = try makeSyntheticFast8Weight(al, sh.n, sh.k, 128, 0xD500 + si * 97);
        defer wt.deinit(al);

        for ([_]usize{ 1, 8, 64, 256 }) |m| {
            for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
                const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), @intCast(sh.k) }, dt, 0xD600 + si * 31 + m);
                defer {
                    _ = mlx.mlx_array_free(inp.arr);
                    al.free(inp.f32_host);
                }

                // 1) Native dtype output (`bf16` / `f16`).
                const y = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
                defer _ = mlx.mlx_array_free(y);
                try testing.expectEqualSlices(c_int, &[_]c_int{ @intCast(m), @intCast(sh.n) }, mlx.getShape(y));
                try testing.expectEqual(dt, mlx.mlx_array_dtype(y));
                var y_cast = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(y_cast);
                try mlx.check(mlx.mlx_astype(&y_cast, y, .float32, s));

                // 2) Exact `.float32` output via zero-astype `linearOut`.
                const y_f32 = try linearOut(s, inp.arr, wt.w_arr, wt.sc_arr, .float32);
                defer _ = mlx.mlx_array_free(y_f32);
                try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y_f32));

                // Batch both outputs into one GPU sync per `(sh, m, dt)`.
                const ev_arrs = [_]mlx.mlx_array{ y_cast, y_f32 };
                const ev_vec = mlx.mlx_vector_array_new_data(&ev_arrs, ev_arrs.len);
                defer _ = mlx.mlx_vector_array_free(ev_vec);
                try mlx.check(mlx.mlx_eval(ev_vec));

                const total = m * sh.n;
                const d_got = mlx.mlx_array_data_float32(y_cast) orelse return error.InvalidDtype;
                const got = try al.alloc(f32, total);
                defer al.free(got);
                @memcpy(got, d_got[0..total]);

                const d_f32 = mlx.mlx_array_data_float32(y_f32) orelse return error.InvalidDtype;
                const got_f32 = try al.alloc(f32, total);
                defer al.free(got_f32);
                @memcpy(got_f32, d_f32[0..total]);

                var col_buf: [72]usize = undefined;
                const cols = buildSampledCols(sh.n, &col_buf);
                const ref_sub = try cpuRefSampledCols(al, inp.f32_host, wt.w_host, wt.sc_host, m, sh.n, sh.k, 128, dt, m <= 4, cols);
                defer al.free(ref_sub);
                const got_f32_sub = try gatherSampledCols(al, got_f32, m, sh.n, cols);
                defer al.free(got_f32_sub);
                try testing.expect(cpuRelL2(got_f32_sub, ref_sub) < 1.0e-5);

                // Bit-exact parity between native `dt` output and `roundToDtypeF32(linearOut(.float32))` across 100% of M*N.
                for (got_f32) |*v| v.* = roundToDtypeF32(v.*, dt);
                try testing.expectEqual(@as(f64, 0.0), cpuRelL2(got, got_f32));
            }
        }
    }
}

test "fast8_dense: wide vocab head 129280x5120 across M=1, 8, 24, 32, 64, 256 (bf16/f32 out)" {
    try @import("tensor/api.zig").requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const n: usize = 129280;
    const k: usize = 5120;
    const wt = try makeSyntheticFast8Weight(al, n, k, 128, 0xD700);
    defer wt.deinit(al);

    for ([_]usize{ 1, 8, 24, 32, 64, 256 }) |m| {
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), @intCast(k) }, .bfloat16, 0xD710 + m);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }

        const y_bf = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(y_bf);
        const y_f32 = try linearF32Out(s, inp.arr, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(y_f32);

        const got_f32 = try test_support.evalToF32(al, y_f32, m * n, s);
        defer al.free(got_f32);
        var col_buf: [72]usize = undefined;
        const cols = buildSampledCols(n, &col_buf);
        const ref_sub = try cpuRefSampledCols(al, inp.f32_host, wt.w_host, wt.sc_host, m, n, k, 128, .bfloat16, m <= 4, cols);
        defer al.free(ref_sub);
        const got_f32_sub = try gatherSampledCols(al, got_f32, m, n, cols);
        defer al.free(got_f32_sub);
        try testing.expect(cpuRelL2(got_f32_sub, ref_sub) < 1.0e-5);

        const got_bf = try test_support.evalToF32(al, y_bf, m * n, s);
        defer al.free(got_bf);
        for (got_f32) |*v| v.* = roundToDtypeF32(v.*, .bfloat16);
        try testing.expectEqual(@as(f64, 0.0), cpuRelL2(got_bf, got_f32));
    }
}

test "fast8_dense: grouped wo_a [8, 1024, 512] across M=1, 4, 8, 64, 256 (3D + flat 2D, bf16/f16/f32 out)" {
    try @import("tensor/api.zig").requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const groups: usize = 8;
    const n_g: usize = 1024;
    const k: usize = 512;
    const wt = try makeSyntheticGroupedWeight(al, groups, n_g, k, 128, 0xD800);
    defer wt.deinit(al);
    try testing.expectEqual(n_g, outDim(wt.w_arr));

    for ([_]usize{ 1, 4, 8, 64, 256 }) |m| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
            const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(groups), @intCast(m), @intCast(k) }, dt, 0xD810 + m);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }

            const y = try matmulGrouped(s, inp.arr, wt.w_arr, wt.sc_arr, @intCast(groups));
            defer _ = mlx.mlx_array_free(y);
            try testing.expectEqualSlices(c_int, &[_]c_int{ @intCast(groups), @intCast(m), @intCast(n_g) }, mlx.getShape(y));
            try testing.expectEqual(dt, mlx.mlx_array_dtype(y));

            const y_f32 = try matmulGroupedOut(s, inp.arr, wt.w_arr, wt.sc_arr, @intCast(groups), .float32);
            defer _ = mlx.mlx_array_free(y_f32);
            try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y_f32));

            const got = try test_support.evalToF32(al, y, groups * m * n_g, s);
            defer al.free(got);
            const got_f32 = try test_support.evalToF32(al, y_f32, groups * m * n_g, s);
            defer al.free(got_f32);

            // Compare each group slice against independent CPU oracle (sampled head/mid/tail cols for M>=64).
            const kg = k / 128;
            var col_buf: [72]usize = undefined;
            const cols = buildSampledCols(n_g, &col_buf);
            for (0..groups) |grp| {
                const x_g = inp.f32_host[grp * m * k .. (grp + 1) * m * k];
                const w_g = wt.w_host[grp * n_g * k .. (grp + 1) * n_g * k];
                const sc_g = wt.sc_host[grp * kg * n_g .. (grp + 1) * kg * n_g];
                const got_f32_g = got_f32[grp * m * n_g .. (grp + 1) * m * n_g];
                const got_g = got[grp * m * n_g .. (grp + 1) * m * n_g];

                if (m >= 64) {
                    const ref_sub = try cpuRefSampledCols(al, x_g, w_g, sc_g, m, n_g, k, 128, dt, false, cols);
                    defer al.free(ref_sub);
                    const got_f32_sub = try gatherSampledCols(al, got_f32_g, m, n_g, cols);
                    defer al.free(got_f32_sub);
                    try testing.expect(cpuRelL2(got_f32_sub, ref_sub) < 1.0e-4);

                    for (got_f32_g) |*v| {
                        try testing.expect(std.math.isFinite(v.*));
                        v.* = roundToDtypeF32(v.*, dt);
                    }
                    try testing.expect(cpuRelL2(got_g, got_f32_g) < 2.0e-4);
                } else {
                    const ref_g = if (m <= 4)
                        try cpuRefW8A16(al, x_g, w_g, sc_g, m, n_g, k, 128, dt)
                    else
                        try cpuRefW8A8Exact(al, x_g, w_g, sc_g, m, n_g, k, 128);
                    defer al.free(ref_g);

                    try testing.expect(cpuRelL2(got_f32_g, ref_g) < 1.0e-4);

                    for (ref_g) |*v| v.* = roundToDtypeF32(v.*, dt);
                    try testing.expect(cpuRelL2(got_g, ref_g) < 2.0e-4);
                }
            }
        }
    }

    // Verify flat 2D `[groups * N_g, K]` + `[K/G, groups * N_g]` layout matches 3D bit-for-bit.
    var w_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_flat);
    try mlx.check(mlx.mlx_reshape(&w_flat, wt.w_arr, &[_]c_int{ @intCast(groups * n_g), @intCast(k) }, 2, s));
    var sc_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_t);
    try mlx.check(mlx.mlx_transpose_axes(&sc_t, wt.sc_arr, &[_]c_int{ 1, 0, 2 }, 3, s));
    var sc_tc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_tc);
    try mlx.check(mlx.mlx_contiguous(&sc_tc, sc_t, false, s));
    var sc_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_flat);
    try mlx.check(mlx.mlx_reshape(&sc_flat, sc_tc, &[_]c_int{ @intCast(k / 128), @intCast(groups * n_g) }, 2, s));

    const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(groups), 16, @intCast(k) }, .bfloat16, 0xD899);
    defer {
        _ = mlx.mlx_array_free(inp.arr);
        al.free(inp.f32_host);
    }
    const y3 = try matmulGrouped(s, inp.arr, wt.w_arr, wt.sc_arr, @intCast(groups));
    defer _ = mlx.mlx_array_free(y3);
    const y2 = try matmulGrouped(s, inp.arr, w_flat, sc_flat, @intCast(groups));
    defer _ = mlx.mlx_array_free(y2);
    const g3 = try test_support.evalToF32(al, y3, groups * 16 * n_g, s);
    defer al.free(g3);
    const g2 = try test_support.evalToF32(al, y2, groups * 16 * n_g, s);
    defer al.free(g2);
    try testing.expectEqual(@as(f64, 0.0), cpuRelL2(g3, g2));
}

test "fast8_dense: matmulShared exact parity on wq_a+wkv and shared w1+w3 across M=1, 8, 64, 256" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const k: usize = 5120;
    const ns = [_]usize{ 1280, 512, 2304 };
    var wts: [3]SyntheticCase = undefined;
    for (ns, 0..) |n, i| {
        wts[i] = try makeSyntheticFast8Weight(al, n, k, if (i == 1) 64 else 128, 0xD900 + i * 41);
    }
    defer for (wts) |wt| wt.deinit(al);

    const ws = [_]mlx.mlx_array{ wts[0].w_arr, wts[1].w_arr, wts[2].w_arr };
    const scs = [_]mlx.mlx_array{ wts[0].sc_arr, wts[1].sc_arr, wts[2].sc_arr };

    for ([_]usize{ 1, 8, 64, 256 }) |m| {
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), @intCast(k) }, .bfloat16, 0xD950 + m);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }

        var shared_outs: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        defer for (shared_outs) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        try matmulShared(s, inp.arr, &ws, &scs, &shared_outs);

        for (0..3) |i| {
            const single = try linear(s, inp.arr, ws[i], scs[i]);
            defer _ = mlx.mlx_array_free(single);
            try testing.expectEqualSlices(c_int, mlx.getShape(single), mlx.getShape(shared_outs[i]));
            const g_sh = try test_support.evalToF32(al, shared_outs[i], m * ns[i], s);
            defer al.free(g_sh);
            const g_si = try test_support.evalToF32(al, single, m * ns[i], s);
            defer al.free(g_si);
            try testing.expectEqual(@as(f64, 0.0), cpuRelL2(g_sh, g_si));
        }
    }
}

test "fast8_dense: quantizeRowsG1 parity across K=512, 2304, 5120 (1-pass), 8192 (2-pass) and M=1, 8, 64, 133" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const ks = [_]usize{ 512, 2304, 5120, 8192 };
    const ms = [_]usize{ 1, 8, 64, 133 };

    for (ks, 0..) |k, ki| {
        for (ms, 0..) |m, mi| {
            for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
                const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), @intCast(k) }, dt, 0xDA00 + ki * 131 + mi * 17);
                defer {
                    _ = mlx.mlx_array_free(inp.arr);
                    al.free(inp.f32_host);
                }

                const qa = try quantizeRowsG1(s, inp.arr);
                defer qa.deinit();

                const pad_unit: usize = if (m >= 128) 128 else if (m > 64) 64 else 32;
                const want_rpad: usize = ((m + pad_unit - 1) / pad_unit) * pad_unit;
                try testing.expectEqual(@as(c_int, 1), qa.batch);
                try testing.expectEqual(@as(c_int, @intCast(m)), qa.rows);
                try testing.expectEqual(@as(c_int, @intCast(want_rpad)), qa.rpad);
                try testing.expectEqual(@as(c_int, @intCast(k)), qa.k);
                try testing.expectEqualSlices(c_int, &[_]c_int{ 1, @intCast(want_rpad), @intCast(k) }, mlx.getShape(qa.xq));
                try testing.expectEqualSlices(c_int, &[_]c_int{ 1, @intCast(want_rpad) }, mlx.getShape(qa.xs));

                const got_xq = try test_support.evalToF32(al, qa.xq, want_rpad * k, s);
                defer al.free(got_xq);
                const got_xs = try test_support.evalToF32(al, qa.xs, want_rpad, s);
                defer al.free(got_xs);

                const rot = try al.alloc(f32, k);
                defer al.free(rot);
                const ref_xq = try al.alloc(i8, k);
                defer al.free(ref_xq);

                for (0..m) |r| {
                    cpuRotateRow(inp.f32_host[r * k .. (r + 1) * k], rot);
                    const ref_s = cpuQuantizeRowG1(rot, ref_xq);
                    const s_err = @abs(got_xs[r] - ref_s) / @max(ref_s, 1e-12);
                    try testing.expect(s_err < 1.0e-5);
                    for (0..k) |j| {
                        const diff = @abs(got_xq[r * k + j] - @as(f32, @floatFromInt(ref_xq[j])));
                        try testing.expect(diff <= 1.0);
                    }
                }
                // Verify tail padding rows are exact zeros.
                for (m..want_rpad) |r| {
                    try testing.expectEqual(@as(f32, 0.0), got_xs[r]);
                    try testing.expectEqual(@as(f32, 0.0), got_xq[r * k]);
                    try testing.expectEqual(@as(f32, 0.0), got_xq[r * k + k - 1]);
                }
            }
        }
    }
}

test "fast8_dense: unaligned N and G=64 NAX verify/prefill + non-NAX fallback parity" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;
    const device = @import("sushi_device");

    const Case = struct { m: usize, n: usize, k: usize, g: usize };
    const cases = [_]Case{
        .{ .m = 8, .n = 387, .k = 512, .g = 64 },
        .{ .m = 65, .n = 387, .k = 512, .g = 128 },
        .{ .m = 133, .n = 387, .k = 640, .g = 64 },
    };

    if (nax_gate.verifyQmmNaxAvailable()) {
        for (cases, 0..) |c, ci| {
            const wt = try makeSyntheticFast8Weight(al, c.n, c.k, c.g, 0xDB00 + ci * 23);
            defer wt.deinit(al);
            const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(c.m), @intCast(c.k) }, .bfloat16, 0xDB40 + ci * 29);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }

            const y_f32 = try linearOut(s, inp.arr, wt.w_arr, wt.sc_arr, .float32);
            defer _ = mlx.mlx_array_free(y_f32);
            const got = try test_support.evalToF32(al, y_f32, c.m * c.n, s);
            defer al.free(got);
            const ref = try cpuRefW8A8Exact(al, inp.f32_host, wt.w_host, wt.sc_host, c.m, c.n, c.k, c.g);
            defer al.free(ref);
            try testing.expect(cpuRelL2(got, ref) < 1.0e-4);
        }
    }

    // Exercise non-NAX fallback for both ungrouped and grouped paths.
    const scope = device.withProfile(.from("applegpu_g16s", device.Os.parse("26.4"), false));
    defer scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    const wt = try makeSyntheticGroupedWeight(al, 4, 256, 512, 64, 0xDC00);
    defer wt.deinit(al);
    const inp = try makeSyntheticInput(al, s, &[_]c_int{ 4, 12, 512 }, .float16, 0xDC10);
    defer {
        _ = mlx.mlx_array_free(inp.arr);
        al.free(inp.f32_host);
    }
    const y_fb = try matmulGroupedOut(s, inp.arr, wt.w_arr, wt.sc_arr, 4, .float32);
    defer _ = mlx.mlx_array_free(y_fb);
    const got_fb = try test_support.evalToF32(al, y_fb, 4 * 12 * 256, s);
    defer al.free(got_fb);
    for (0..4) |grp| {
        const ref_g = try cpuRefW8A16(
            al,
            inp.f32_host[grp * 12 * 512 .. (grp + 1) * 12 * 512],
            wt.w_host[grp * 256 * 512 .. (grp + 1) * 256 * 512],
            wt.sc_host[grp * 8 * 256 .. (grp + 1) * 8 * 256],
            12,
            256,
            512,
            64,
            .float16,
        );
        defer al.free(ref_g);
        try testing.expect(cpuRelL2(got_fb[grp * 12 * 256 .. (grp + 1) * 12 * 256], ref_g) < 1.0e-4);
    }
}

test "fast8_dense: dequantizeChunk, scoreShortlist, and quantizeSwigluRows (clamped) parity" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const n: usize = 512;
    const k: usize = 512;
    const wt = try makeSyntheticFast8Weight(al, n, k, 128, 0xDD00);
    defer wt.deinit(al);

    // dequantizeChunk
    const chunk = try dequantizeChunk(s, wt.w_arr, wt.sc_arr, 128, 384);
    defer _ = mlx.mlx_array_free(chunk);
    const deq_f32 = try test_support.evalToF32(al, chunk, 256 * k, s);
    defer al.free(deq_f32);
    const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, @intCast(k) }, .bfloat16, 0xDD10);
    defer {
        _ = mlx.mlx_array_free(inp.arr);
        al.free(inp.f32_host);
    }
    const full_y = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
    defer _ = mlx.mlx_array_free(full_y);
    const full_f32 = try test_support.evalToF32(al, full_y, n, s);
    defer al.free(full_f32);

    const dot_deq = try al.alloc(f32, 256);
    defer al.free(dot_deq);
    for (0..256) |row| {
        var acc: f64 = 0.0;
        for (0..k) |j| acc += @as(f64, inp.f32_host[j]) * @as(f64, deq_f32[row * k + j]);
        dot_deq[row] = @floatCast(acc);
    }
    try testing.expect(cpuRelL2(dot_deq, full_f32[128..384]) < 6.0e-3);

    // scoreShortlist
    const ids_host = [_]u32{ 0, 17, 128, 255, 384, 511 };
    const ids_arr = try mlx.newData(&ids_host, &[_]c_int{6}, .uint32);
    defer _ = mlx.mlx_array_free(ids_arr);
    const sc_y = try scoreShortlist(s, inp.arr, wt.w_arr, wt.sc_arr, ids_arr);
    defer _ = mlx.mlx_array_free(sc_y);
    const got_sc = try test_support.evalToF32(al, sc_y, 6, s);
    defer al.free(got_sc);
    var ref_sc: [6]f32 = undefined;
    for (ids_host, 0..) |id, i| ref_sc[i] = full_f32[id];
    try testing.expectEqual(@as(f64, 0.0), cpuRelL2(got_sc, &ref_sc));

    // quantizeSwigluRows with positive clamp_limit=10.0
    const g_in = try makeSyntheticInput(al, s, &[_]c_int{ 8, @intCast(k) }, .bfloat16, 0xDD20);
    defer {
        _ = mlx.mlx_array_free(g_in.arr);
        al.free(g_in.f32_host);
    }
    const u_in = try makeSyntheticInput(al, s, &[_]c_int{ 8, @intCast(k) }, .bfloat16, 0xDD30);
    defer {
        _ = mlx.mlx_array_free(u_in.arr);
        al.free(u_in.f32_host);
    }
    const qa_sw = (try quantizeSwigluRows(s, g_in.arr, u_in.arr, false, 10.0)).?;
    defer qa_sw.deinit();
    const y_sw = try linearPreQuant(s, qa_sw, wt.w_arr, wt.sc_arr, .float32);
    defer _ = mlx.mlx_array_free(y_sw);
    const got_sw = try test_support.evalToF32(al, y_sw, 8 * n, s);
    defer al.free(got_sw);

    const sw_host = try al.alloc(f32, 8 * k);
    defer al.free(sw_host);
    for (0..8 * k) |idx| {
        const g_v = @min(g_in.f32_host[idx], 10.0);
        const u_v = std.math.clamp(u_in.f32_host[idx], -10.0, 10.0);
        const s_v = (g_v / (1.0 + @exp(-g_v))) * u_v;
        sw_host[idx] = roundToDtypeF32(s_v, .bfloat16);
    }
    const ref_sw = try cpuRefW8A8Exact(al, sw_host, wt.w_host, wt.sc_host, 8, n, k, 128);
    defer al.free(ref_sw);
    try testing.expect(cpuRelL2(got_sw, ref_sw) < 1.0e-4);
}

test "fast8_dense: Cooler engine zero-fallback metallib resolution, extreme SwiGLU -inf safety, and tight-rpad guard" {
    try @import("tensor/api.zig").requireGpu();
    const al = testing.allocator;

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    // 1) All dense/grouped/shared/dequant/shortlist/quantG1 kernels resolve strictly from sushi.metallib (zero JIT).
    const wt = try makeSyntheticFast8Weight(al, 387, 512, 128, 0xDF01);
    defer wt.deinit(al);
    const wt_a = try makeSyntheticFast8Weight(al, 256, 512, 64, 0xDF02);
    defer wt_a.deinit(al);
    const wt_grp = try makeSyntheticGroupedWeight(al, 4, 128, 512, 128, 0xDF03);
    defer wt_grp.deinit(al);

    for ([_]usize{ 1, 8, 65 }) |m| {
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), 512 }, .bfloat16, 0xDF10 + m);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        // Unaligned N=387 (exercises safe scalar half loads in NAX prefill & GEMV).
        const y_u = try linearF32Out(s, inp.arr, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(y_u);
        const got_u = try test_support.evalToF32(al, y_u, m * 387, s);
        defer al.free(got_u);
        const use_w8a16_u = m <= 4 or !nax_gate.verifyQmmNaxAvailable();
        const is_smat_u = m > 8 and !nax_gate.verifyQmmNaxAvailable();
        const ref_u = if (use_w8a16_u)
            try cpuRefW8A16(al, inp.f32_host, wt.w_host, wt.sc_host, m, 387, 512, 128, .bfloat16)
        else
            try cpuRefW8A8Exact(al, inp.f32_host, wt.w_host, wt.sc_host, m, 387, 512, 128);
        defer al.free(ref_u);
        try testing.expect(cpuRelL2(got_u, ref_u) < (if (is_smat_u) @as(f64, 5.0e-3) else 2.0e-4));

        // Aligned N=256 G=64 (exercises NAX verify at m=8 and NAX prefill at m=65).
        const y_a = try linear(s, inp.arr, wt_a.w_arr, wt_a.sc_arr);
        defer _ = mlx.mlx_array_free(y_a);
        try mlx.check(mlx.mlx_array_eval(y_a));
    }

    // Exercise both the local eight-way reduction and the single-tile head from sushi.metallib.
    if (nax_gate.verifyQmmNaxAvailable()) {
        const wt_small = try makeSyntheticFast8Weight(al, 32, 5120, 128, 0xDF06);
        defer wt_small.deinit(al);
        for ([_]usize{ 5, 6, 7, 8 }) |m| {
            const inp = try makeSyntheticInput(al, s, &.{ @intCast(m), 5120 }, .bfloat16, 0xDF07);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }
            const y = try linearOut(s, inp.arr, wt_small.w_arr, wt_small.sc_arr, .float32);
            defer _ = mlx.mlx_array_free(y);
            const got = try test_support.evalToF32(al, y, m * 32, s);
            defer al.free(got);
            const ref = try cpuRefW8A8Exact(al, inp.f32_host, wt_small.w_host, wt_small.sc_host, m, 32, 5120, 128);
            defer al.free(ref);
            try testing.expect(cpuRelL2(got, ref) < 1.0e-5);
        }

        const n = 129280;
        const wt_head = try makeSyntheticFast8Weight(al, n, 128, 128, 0xDF08);
        defer wt_head.deinit(al);
        const x = try makeSyntheticInput(al, s, &.{ 32, 128 }, .bfloat16, 0xDF09);
        defer al.free(x.f32_host);
        defer _ = mlx.mlx_array_free(x.arr);
        const head = try linearOut(s, x.arr, wt_head.w_arr, wt_head.sc_arr, .float32);
        defer _ = mlx.mlx_array_free(head);
        const vals = try test_support.evalToF32(al, head, 32 * n, s);
        defer al.free(vals);
        var col_buf: [72]usize = undefined;
        const cols = buildSampledCols(n, &col_buf);
        const sample = try gatherSampledCols(al, vals, 32, n, cols);
        defer al.free(sample);
        const expected = try cpuRefSampledCols(al, x.f32_host, wt_head.w_host, wt_head.sc_host, 32, n, 128, 128, .bfloat16, false, cols);
        defer al.free(expected);
        try testing.expect(cpuRelL2(sample, expected) < 1e-5);
    }

    // Exercise Split-K (SK=8/4) + BM=32 + NR=4/2 GEMV paths on Cooler (zero JIT fallback).
    {
        const wt_sk = try makeSyntheticFast8Weight(al, 512, 2048, 128, 0xDF04);
        defer wt_sk.deinit(al);
        const wt_wide = try makeSyntheticFast8Weight(al, 2560, 1280, 128, 0xDF05);
        defer wt_wide.deinit(al);
        for ([_]usize{ 1, 8, 32, 64 }) |m| {
            const inp_sk = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), 2048 }, .bfloat16, 0xDF30 + m);
            defer {
                _ = mlx.mlx_array_free(inp_sk.arr);
                al.free(inp_sk.f32_host);
            }
            const y_sk = try linearOut(s, inp_sk.arr, wt_sk.w_arr, wt_sk.sc_arr, .float32);
            defer _ = mlx.mlx_array_free(y_sk);
            const got_sk = try test_support.evalToF32(al, y_sk, m * 512, s);
            defer al.free(got_sk);
            const y_sk_bf = try linear(s, inp_sk.arr, wt_sk.w_arr, wt_sk.sc_arr);
            defer _ = mlx.mlx_array_free(y_sk_bf);
            const got_sk_bf = try test_support.evalToF32(al, y_sk_bf, m * 512, s);
            defer al.free(got_sk_bf);
            var col_buf: [72]usize = undefined;
            const cols = buildSampledCols(512, &col_buf);
            const use_w8a16 = m <= 4 or !nax_gate.verifyQmmNaxAvailable();
            const is_smat = m > 8 and !nax_gate.verifyQmmNaxAvailable();
            const ref_sk = try cpuRefSampledCols(al, inp_sk.f32_host, wt_sk.w_host, wt_sk.sc_host, m, 512, 2048, 128, .bfloat16, use_w8a16, cols);
            defer al.free(ref_sk);
            const got_sk_sub = try gatherSampledCols(al, got_sk, m, 512, cols);
            defer al.free(got_sk_sub);
            try testing.expect(cpuRelL2(got_sk_sub, ref_sk) < (if (is_smat) @as(f64, 5.0e-3) else 1.0e-5));
            for (got_sk) |*v| v.* = roundToDtypeF32(v.*, .bfloat16);
            try testing.expectEqual(@as(f64, 0.0), cpuRelL2(got_sk_bf, got_sk));
        }
        // NR=4 GEMV with K % 512 == 256 (wq_b stride-256 uint2 path) on Cooler.
        const inp_w = try makeSyntheticInput(al, s, &[_]c_int{ 1, 1280 }, .bfloat16, 0xDF40);
        defer {
            _ = mlx.mlx_array_free(inp_w.arr);
            al.free(inp_w.f32_host);
        }
        const y_w = try linearOut(s, inp_w.arr, wt_wide.w_arr, wt_wide.sc_arr, .float32);
        defer _ = mlx.mlx_array_free(y_w);
        const got_w = try test_support.evalToF32(al, y_w, 2560, s);
        defer al.free(got_w);
        var col_buf: [72]usize = undefined;
        const cols = buildSampledCols(2560, &col_buf);
        const ref_w = try cpuRefSampledCols(al, inp_w.f32_host, wt_wide.w_host, wt_wide.sc_host, 1, 2560, 1280, 128, .bfloat16, true, cols);
        defer al.free(ref_w);
        const got_w_sub = try gatherSampledCols(al, got_w, 1, 2560, cols);
        defer al.free(got_w_sub);
        try testing.expect(cpuRelL2(got_w_sub, ref_w) < 1.0e-5);
    }

    // Grouped + quantizeRowsG1 + dequantizeChunk + scoreShortlist on Cooler.
    {
        const inp_g = try makeSyntheticInput(al, s, &[_]c_int{ 4, 8, 512 }, .bfloat16, 0xDF20);
        defer {
            _ = mlx.mlx_array_free(inp_g.arr);
            al.free(inp_g.f32_host);
        }
        const yg = try matmulGrouped(s, inp_g.arr, wt_grp.w_arr, wt_grp.sc_arr, 4);
        defer _ = mlx.mlx_array_free(yg);
        try mlx.check(mlx.mlx_array_eval(yg));

        const inp1 = try makeSyntheticInput(al, s, &[_]c_int{ 1, 512 }, .bfloat16, 0xDF21);
        defer {
            _ = mlx.mlx_array_free(inp1.arr);
            al.free(inp1.f32_host);
        }
        const qa1 = try quantizeRowsG1(s, inp1.arr);
        defer qa1.deinit();
        try mlx.check(mlx.mlx_array_eval(qa1.xq));
        try mlx.check(mlx.mlx_array_eval(qa1.xs));

        const dq = try dequantizeChunk(s, wt_a.w_arr, wt_a.sc_arr, 0, 64);
        defer _ = mlx.mlx_array_free(dq);
        try mlx.check(mlx.mlx_array_eval(dq));

        const ids_h = [_]u32{ 0, 15, 64, 255 };
        const ids_a = try mlx.newData(&ids_h, &[_]c_int{4}, .uint32);
        defer _ = mlx.mlx_array_free(ids_a);
        const sc_y = try scoreShortlist(s, inp1.arr, wt_a.w_arr, wt_a.sc_arr, ids_a);
        defer _ = mlx.mlx_array_free(sc_y);
        try mlx.check(mlx.mlx_array_eval(sc_y));
    }

    // 2) Extreme SwiGLU (-inf, -100, +100) must stay finite (zero NaN) in quantizeSwigluRows.
    {
        const g_host = try al.alloc(f32, 2 * 128);
        defer al.free(g_host);
        const u_host = try al.alloc(f32, 2 * 128);
        defer al.free(u_host);
        for (0..2 * 128) |i| {
            g_host[i] = switch (i % 4) {
                0 => -std.math.inf(f32),
                1 => -100.0,
                2 => 100.0,
                else => 0.5,
            };
            u_host[i] = if ((i & 1) == 0) 50.0 else -50.0;
        }
        const ga = try mlx.newData(g_host.ptr, &[_]c_int{ 2, 128 }, .float32);
        defer _ = mlx.mlx_array_free(ga);
        const ua = try mlx.newData(u_host.ptr, &[_]c_int{ 2, 128 }, .float32);
        defer _ = mlx.mlx_array_free(ua);
        const qa = (try quantizeSwigluRows(s, ga, ua, false, 10.0)).?;
        defer qa.deinit();
        const xs_got = try test_support.evalToF32(al, qa.xs, @intCast(qa.rpad), s);
        defer al.free(xs_got);
        for (xs_got[0..2]) |v| try testing.expect(std.math.isFinite(v) and v > 0.0);
    }

    // 3) Tight-rpad QuantizedActivation (rows=10, rpad=10 < 16) safely avoids NAX_VERIFY OOB.
    {
        const xq_h = try al.alloc(i8, 10 * 512);
        defer al.free(xq_h);
        @memset(xq_h, 3);
        const xs_h = try al.alloc(f32, 10 * 4);
        defer al.free(xs_h);
        @memset(xs_h, 0.01);
        const xq_a = try mlx.newData(xq_h.ptr, &[_]c_int{ 1, 10, 512 }, .int8);
        defer _ = mlx.mlx_array_free(xq_a);
        const xs_a = try mlx.newData(xs_h.ptr, &[_]c_int{ 1, 10, 4 }, .float32);
        defer _ = mlx.mlx_array_free(xs_a);
        const qa_tight: QuantizedActivation = .{ .xq = xq_a, .xs = xs_a, .rows = 10, .rpad = 10, .k = 512, .batch = 1 };
        const yt = try linearPreQuant(s, qa_tight, wt_a.w_arr, wt_a.sc_arr, .float32);
        defer _ = mlx.mlx_array_free(yt);
        const gt = try test_support.evalToF32(al, yt, 10 * 256, s);
        defer al.free(gt);
        for (gt) |v| try testing.expect(std.math.isFinite(v));
    }
}

test "fast8_dense: Cooler fused projection rotates only interleaved head tails" {
    try @import("tensor/api.zig").requireGpu();
    const al = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const n = 32768;
    const wt = try makeSyntheticFast8Weight(al, n, 1280, 128, 0xAB01);
    defer wt.deinit(al);
    var freq: [32]f32 = undefined;
    for (&freq, 0..) |*v, i| v.* = 1.0 / @as(f32, @floatFromInt(i + 1));
    const freqs = try mlx.newData(&freq, &.{32}, .float32);
    defer _ = mlx.mlx_array_free(freqs);
    const positions = [_]i32{ 13, 0, 2, 97, 1, 31, 19, 3, 83, 49, 99, 28, 65, 46, 52, 7 };
    for ([_]usize{ 1, 4, 6, 8, 16 }) |m| {
        if (m > 8 and !nax_gate.verifyQmmNaxAvailable()) continue;
        const pos = try mlx.newData(&positions, &.{@intCast(m)}, .int32);
        defer _ = mlx.mlx_array_free(pos);
        const inp = try makeSyntheticInput(al, s, &.{ @intCast(m), 1280 }, .bfloat16, 0xAB10 + m);
        defer al.free(inp.f32_host);
        defer _ = mlx.mlx_array_free(inp.arr);
        const plain = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(plain);
        const fused = try matmulRope(s, inp.arr, wt.w_arr, wt.sc_arr, .{ .freqs = freqs, .pos = pos, .hd = 512, .rd = 64 });
        defer _ = mlx.mlx_array_free(fused);
        const ref = try test_support.evalToF32(al, plain, m * n, s);
        defer al.free(ref);
        const got = try test_support.evalToF32(al, fused, m * n, s);
        defer al.free(got);
        for (0..m * (n / 512)) |h| {
            const base = h * 512;
            try testing.expectEqualSlices(f32, ref[base..][0..448], got[base..][0..448]);
            for (freq, 0..) |f, i| {
                const t = @as(f32, @floatFromInt(positions[base / n])) * f;
                const j = base + 448 + i * 2;
                const a = ref[j];
                const b = ref[j + 1];
                const pair = [2]f32{ a * @cos(t) - b * @sin(t), a * @sin(t) + b * @cos(t) };
                // CPU and Metal trig can straddle a BF16 rounding midpoint.
                const eps = 1e-6 * (@abs(a) + @abs(b));
                for (pair, 0..) |v, channel| {
                    const actual = got[j + channel];
                    try testing.expect(actual >= roundToDtypeF32(v - eps, .bfloat16) and
                        actual <= roundToDtypeF32(v + eps, .bfloat16));
                }
            }
        }
    }
}

test "fast8_dense: gather dequant reorders signed H128 blocks on Cooler" {
    try @import("tensor/api.zig").requireGpu();
    const al = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const wt = try makeSyntheticFast8Weight(al, 3, 256, 128, 0xAB09);
    defer wt.deinit(al);
    const ids = try mlx.newData(&[_]u32{ 2, 0, 2, 3 }, &.{4}, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const gathered = try gatherDequantRows(s, wt.w_arr, wt.sc_arr, ids);
    defer _ = mlx.mlx_array_free(gathered);
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(gathered));
    try testing.expectEqualSlices(c_int, &.{ 4, 256 }, mlx.getShape(gathered));
    const got = try test_support.evalToF32(al, gathered, 4 * 256, s);
    defer al.free(got);
    const chunk = try dequantizeChunk(s, wt.w_arr, wt.sc_arr, 0, 3);
    defer _ = mlx.mlx_array_free(chunk);
    const rows = try test_support.evalToF32(al, chunk, 3 * 256, s);
    defer al.free(rows);
    for ([_]usize{ 2, 0, 2 }, 0..) |id, i| {
        try testing.expectEqualSlices(f32, rows[id * 256 ..][0..256], got[i * 256 ..][0..256]);
    }
    for (got[3 * 256 ..]) |v| try testing.expectEqual(@as(f32, 0), v);
}

test "fast8_dense greedy head CPU bindings" {
    var out: custom.Resolved = undefined;
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast8_greedy", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .int8 },
        .{ .name = "sc", .dtype = .float16 },
        .{ .name = "suppress", .dtype = .bool_ },
    }, &.{.uint32}, &.{}, &out));
    for ([_]i32{ 2, 3, 4, 5, 6, 7, 8 }) |bm_v| {
        const nr: i32 = if (bm_v == 2) 4 else 2;
        try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast8_greedy_rows", &.{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "w", .dtype = .int8 },
            .{ .name = "sc", .dtype = .float16 },
            .{ .name = "suppress", .dtype = .bool_ },
        }, &.{.uint32}, &.{
            .{ .name = "BM_V", .value = .{ .int = bm_v } },
            .{ .name = "NR", .value = .{ .int = nr } },
        }, &out));
    }
    for ([_]i32{ 5, 6, 7, 8 }) |bm_v| {
        try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast8_gemv_w8a16", &.{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "w", .dtype = .int8 },
            .{ .name = "sc", .dtype = .float16 },
        }, &.{.float32}, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .float32 } },
            .{ .name = "G", .value = .{ .int = 128 } },
            .{ .name = "NR", .value = .{ .int = 2 } },
            .{ .name = "BM_V", .value = .{ .int = bm_v } },
            .{ .name = "GROUPED", .value = .{ .boolean = false } },
        }, &out));
    }
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_dense_pick", &.{.{ .name = "pairs", .dtype = .uint32 }}, &.{.uint32}, &.{}, &out));
}

// Model the per-thread scan and cross-lane merge separately. A tie can
// reach lane zero after the earlier index has gone to a different lane.
test "fast8_dense greedy head CPU ordered pairs across FAST6 and FAST8 tiles" {
    const Pair = struct {
        key: u32 = 0,
        id: u32 = std.math.maxInt(u32),

        fn offer(best: *@This(), score: f32, id: u32, suppressed: bool) void {
            var bits: u32 = @bitCast(if (suppressed) -std.math.inf(f32) else score);
            const mag = bits & 0x7fffffff;
            if (mag > 0x7f800000) bits = 0xff800000;
            if (mag == 0) bits = 0;
            const key = bits ^ @as(u32, if (bits >> 31 != 0) 0xffffffff else 0x80000000);
            if (key > best.key) best.* = .{ .key = key, .id = id };
        }
    };
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    var masked: Pair = .{};
    masked.offer(inf, 0, true);
    try testing.expectEqual(0, masked.id);
    masked.offer(nan, 1, false);
    try testing.expectEqual(0, masked.id);
    for ([_]u32{ 8, 16 }) |width| {
        for ([_][3]f32{ .{ nan, -inf, -nan }, .{ nan, -3, -3 }, .{ -inf, -0.0, 0.0 }, .{ 3, inf, inf }, .{ -2, -1, 4 } }, [_]u32{ 0, 1, 1, 1, 2 }) |scores, expected| {
            var lanes: [256]Pair = @splat(.{});
            lanes[0].offer(inf, 0, true);
            lanes[255].offer(inf, width * 255, true);
            const ids = [_]u32{ 1, width * 255 + 1, width * 256 };
            for (ids, scores) |id, score| lanes[@divTrunc(id, width) % 256].offer(score, id, false);
            var winner: Pair = .{};
            for (lanes) |p| {
                if (p.key > winner.key or (p.key == winner.key and p.id < winner.id)) winner = p;
            }
            try testing.expectEqual(if (expected == 0) @as(u32, 0) else ids[expected], winner.id);
        }
    }
}

test "fast8_dense: non-NAX smat_w8a16 parity across aligned/unaligned M, N, K and shared out" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;
    const device = @import("sushi_device");

    const scope = device.withProfile(.from("applegpu_g16s", device.Os.parse("26.4"), false));
    defer scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    const Case = struct { m: usize, n: usize, k: usize };
    const cases = [_]Case{
        .{ .m = 9, .n = 129, .k = 512 },
        .{ .m = 32, .n = 256, .k = 512 },
        .{ .m = 33, .n = 387, .k = 1024 },
        .{ .m = 64, .n = 512, .k = 1280 },
        .{ .m = 133, .n = 387, .k = 512 },
    };

    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        for (cases, 0..) |c, ci| {
            const wt = try makeSyntheticFast8Weight(al, c.n, c.k, 128, 0xE800 + ci * 19);
            defer wt.deinit(al);
            const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(c.m), @intCast(c.k) }, dt, 0xE840 + ci * 31);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }

            const ref_f32 = try cpuRefW8A16(al, inp.f32_host, wt.w_host, wt.sc_host, c.m, c.n, c.k, 128, dt);
            defer al.free(ref_f32);

            // Native output dtype via smatW8A16.
            const y = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
            defer _ = mlx.mlx_array_free(y);
            try testing.expectEqual(dt, mlx.mlx_array_dtype(y));
            const got = try test_support.evalToF32(al, y, c.m * c.n, s);
            defer al.free(got);

            // Explicit float32 output via linearOut -> smatW8A16.
            const y_f32 = try linearOut(s, inp.arr, wt.w_arr, wt.sc_arr, .float32);
            defer _ = mlx.mlx_array_free(y_f32);
            try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y_f32));
            const got_f32 = try test_support.evalToF32(al, y_f32, c.m * c.n, s);
            defer al.free(got_f32);

            // Half-precision tensor cores have ~5e-4 rounding error vs FP32 reference.
            try testing.expect(cpuRelL2(got_f32, ref_f32) < 5.0e-3);
            for (ref_f32) |*v| v.* = roundToDtypeF32(v.*, dt);
            try testing.expect(cpuRelL2(got, ref_f32) < 6.0e-3);
        }
    }

    // Shared-input dispatch (matmulSharedOut) with 2 siblings on non-NAX rows > 8.
    const w0 = try makeSyntheticFast8Weight(al, 256, 512, 128, 0xE901);
    defer w0.deinit(al);
    const w1 = try makeSyntheticFast8Weight(al, 387, 512, 128, 0xE902);
    defer w1.deinit(al);
    const inp_s = try makeSyntheticInput(al, s, &[_]c_int{ 33, 512 }, .bfloat16, 0xE910);
    defer {
        _ = mlx.mlx_array_free(inp_s.arr);
        al.free(inp_s.f32_host);
    }
    var outs = [_]mlx.mlx_array{ .{}, .{} };
    defer for (outs) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    try matmulSharedOut(s, inp_s.arr, &.{ w0.w_arr, w1.w_arr }, &.{ w0.sc_arr, w1.sc_arr }, &outs, .float32);
    inline for (.{ .{ outs[0], w0, @as(usize, 256) }, .{ outs[1], w1, @as(usize, 387) } }) |pair| {
        const y_arr = pair[0];
        const wt = pair[1];
        const n_out = pair[2];
        const got_s = try test_support.evalToF32(al, y_arr, 33 * n_out, s);
        defer al.free(got_s);
        const ref_s = try cpuRefW8A16(al, inp_s.f32_host, wt.w_host, wt.sc_host, 33, n_out, 512, 128, .bfloat16);
        defer al.free(ref_s);
        try testing.expect(cpuRelL2(got_s, ref_s) < 5.0e-3);
    }
}

test "fast8_dense: non-NAX R=1..8 multi-row GEMV (NR=1/2/4) and fused greedyArgmaxRows parity on Cooler" {
    try @import("tensor/api.zig").requireGpu();
    const al = testing.allocator;
    const device = @import("sushi_device");

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const eng_scope = mlx.engine.enter(s);
    defer eng_scope.end();

    const dev_scope = device.withProfile(device.simdOnly());
    defer dev_scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    // 1. Multi-row GEMV across BM_V=1..8 and NR=4 (N=2560, BM_V<=2), NR=2 (N=1280/2560), NR=1 (N=387),
    // plus tail rows (M=11 with G=64 so gemvW8A16 runs grid_y=2 with partial second tile).
    const GemvCase = struct { n: usize, k: usize, g: usize, rows: []const usize };
    const gemv_cases = [_]GemvCase{
        .{ .n = 2560, .k = 512, .g = 128, .rows = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
        .{ .n = 1280, .k = 768, .g = 128, .rows = &.{ 1, 2, 5, 8 } },
        .{ .n = 387, .k = 512, .g = 128, .rows = &.{ 2, 5, 8 } },
        .{ .n = 2560, .k = 512, .g = 64, .rows = &.{11} },
    };
    for (gemv_cases, 0..) |c, ci| {
        const wt = try makeSyntheticFast8Weight(al, c.n, c.k, c.g, 0xF100 + ci * 17);
        defer wt.deinit(al);
        for (c.rows) |m| {
            const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), @intCast(c.k) }, .bfloat16, 0xF200 + ci * 31 + m);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }
            const y_f32 = try linearF32Out(s, inp.arr, wt.w_arr, wt.sc_arr);
            defer _ = mlx.mlx_array_free(y_f32);
            const got = try test_support.evalToF32(al, y_f32, m * c.n, s);
            defer al.free(got);
            const y_bf = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
            defer _ = mlx.mlx_array_free(y_bf);
            const got_bf = try test_support.evalToF32(al, y_bf, m * c.n, s);
            defer al.free(got_bf);

            var col_buf: [48]usize = undefined;
            const cols = buildSampledCols(c.n, &col_buf);
            const got_sub = try gatherSampledCols(al, got, m, c.n, cols);
            defer al.free(got_sub);
            const ref_sub = try cpuRefSampledCols(al, inp.f32_host, wt.w_host, wt.sc_host, m, c.n, c.k, c.g, .bfloat16, true, cols);
            defer al.free(ref_sub);
            try testing.expect(cpuRelL2(got_sub, ref_sub) < 1.0e-5);
            for (got) |*v| v.* = roundToDtypeF32(v.*, .bfloat16);
            try testing.expectEqual(@as(f64, 0.0), cpuRelL2(got_bf, got));
        }
    }

    // 1b. Bit-exact M=1 vs M=2..8 row parity for Nano-95B K=768, N=3072 (`uint2` K%512!=0 path).
    {
        const k_up: usize = 768;
        const n_up: usize = 3072;
        const wt_up = try makeSyntheticFast8Weight(al, n_up, k_up, 128, 0xF380);
        defer wt_up.deinit(al);
        const inp8 = try makeSyntheticInput(al, s, &[_]c_int{ 8, @intCast(k_up) }, .bfloat16, 0xF390);
        defer {
            _ = mlx.mlx_array_free(inp8.arr);
            al.free(inp8.f32_host);
        }
        const ref_rows = try al.alloc(f32, 8 * n_up);
        defer al.free(ref_rows);
        for (0..8) |r| {
            var row_a = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row_a);
            try mlx.check(mlx.mlx_slice(&row_a, inp8.arr, &[_]c_int{ @intCast(r), 0 }, 2, &[_]c_int{ @intCast(r + 1), @intCast(k_up) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const y1 = try linearF32Out(s, row_a, wt_up.w_arr, wt_up.sc_arr);
            defer _ = mlx.mlx_array_free(y1);
            const got1 = try test_support.evalToF32(al, y1, n_up, s);
            defer al.free(got1);
            @memcpy(ref_rows[r * n_up ..][0..n_up], got1);
        }
        for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |m| {
            var x_sub = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_sub);
            try mlx.check(mlx.mlx_slice(&x_sub, inp8.arr, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(m), @intCast(k_up) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const ym = try linearF32Out(s, x_sub, wt_up.w_arr, wt_up.sc_arr);
            defer _ = mlx.mlx_array_free(ym);
            const gotm = try test_support.evalToF32(al, ym, m * n_up, s);
            defer al.free(gotm);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_rows[0 .. m * n_up]), std.mem.sliceAsBytes(gotm));
        }
    }

    // 2. Single-pass multi-row greedyArgmaxForN (R=1..8, K=512 and K=768, unmasked & suppressed)
    // matches row-by-row single-token greedyArgmaxForN and linearF32Out argmax bit-for-bit.
    try warmGreedyHead(s);
    for ([_]usize{ 512, 768 }) |k| {
        const n: usize = 2560;
        const wt = try makeSyntheticFast8Weight(al, n, k, 128, 0xF400 + k);
        defer wt.deinit(al);
        const inp8 = try makeSyntheticInput(al, s, &[_]c_int{ 8, @intCast(k) }, .bfloat16, 0xF500 + k);
        defer {
            _ = mlx.mlx_array_free(inp8.arr);
            al.free(inp8.f32_host);
        }
        var solo_unmasked: [8]u32 = undefined;
        var suppress_host: [n]bool = @splat(false);
        for (0..8) |r| {
            var row_a = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row_a);
            try mlx.check(mlx.mlx_slice(&row_a, inp8.arr, &[_]c_int{ @intCast(r), 0 }, 2, &[_]c_int{ @intCast(r + 1), @intCast(k) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const p = try greedyArgmaxForN(s, row_a, wt.w_arr, wt.sc_arr, null, @intCast(n));
            defer _ = mlx.mlx_array_free(p);
            solo_unmasked[r] = (try mlx.hostResult(u32, p, n))[0];
            suppress_host[solo_unmasked[r]] = true;
        }
        const suppress_arr = try mlx.newData(&suppress_host, &[_]c_int{@intCast(n)}, .bool_);
        defer _ = mlx.mlx_array_free(suppress_arr);
        var solo_masked: [8]u32 = undefined;
        for (0..8) |r| {
            var row_a = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row_a);
            try mlx.check(mlx.mlx_slice(&row_a, inp8.arr, &[_]c_int{ @intCast(r), 0 }, 2, &[_]c_int{ @intCast(r + 1), @intCast(k) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const p = try greedyArgmaxForN(s, row_a, wt.w_arr, wt.sc_arr, suppress_arr, @intCast(n));
            defer _ = mlx.mlx_array_free(p);
            solo_masked[r] = (try mlx.hostResult(u32, p, n))[0];
            try testing.expect(solo_masked[r] != solo_unmasked[r]);
        }

        for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |m| {
            var x_sub = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_sub);
            try mlx.check(mlx.mlx_slice(&x_sub, inp8.arr, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(m), @intCast(k) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const p_u = try greedyArgmaxForN(s, x_sub, wt.w_arr, wt.sc_arr, null, @intCast(n));
            defer _ = mlx.mlx_array_free(p_u);
            try testing.expectEqualSlices(u32, solo_unmasked[0..m], try mlx.hostResult(u32, p_u, n));

            const p_m = try greedyArgmaxForN(s, x_sub, wt.w_arr, wt.sc_arr, suppress_arr, @intCast(n));
            defer _ = mlx.mlx_array_free(p_m);
            try testing.expectEqualSlices(u32, solo_masked[0..m], try mlx.hostResult(u32, p_m, n));
        }
    }
}
