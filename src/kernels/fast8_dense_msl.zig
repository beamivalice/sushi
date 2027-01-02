//! Pure MSL kernel sources and metallib_specs for `src/fast8_dense.zig`.
//! Imports ONLY `std` and `../tensor/metallib_custom.zig` — ZERO runtime MLX/Metal imports.
const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");

pub fn cpuSm64Sign(k: usize) f32 {
    var z: u64 = @as(u64, k) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z ^= z >> 31;
    return if ((z & 1) != 0) -1.0 else 1.0;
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
    \\static inline float4 sm64_signs4_f32(float4 v, uint gcol) {
    \\  if (gcol < 8192u) {
    \\    const uint bits = fast8_signs[gcol >> 5] >> (gcol & 31u);
    \\    return as_type<float4>(as_type<uint4>(v) ^ ((uint4(bits) << uint4(31, 30, 29, 28)) & 0x80000000u));
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint i = 0u; i < 4u; ++i) v[i] *= sm64_sign_f32(gcol + i);
    \\  return v;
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
    \\const uint k_base = uint(K_OFFSET) << 7;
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
    \\  const uint gcol = uint(col) + k_base;
    \\  if (gcol < 8192u) {
    \\    const uint bits = fast8_signs[gcol >> 5] >> (gcol & 31u);
    \\    v0 = as_type<float4>(as_type<uint4>(v0) ^ ((uint4(bits) << uint4(31, 30, 29, 28)) & 0x80000000u));
    \\    v1 = as_type<float4>(as_type<uint4>(v1) ^ ((uint4(bits) << uint4(27, 26, 25, 24)) & 0x80000000u));
    \\  } else {
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\      v0[i] *= sm64_sign_f32(gcol + i);
    \\      v1[i] *= sm64_sign_f32(gcol + 4u + i);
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
    \\  float4 v = sm64_signs4_f32(float4(raw), uint(col) + k_base);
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
    \\const float4 v = sm64_signs4_f32(float4(raw), uint(col) + (uint(K_OFFSET) << 7));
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
    \\const uint k_base = uint(K_OFFSET) << 7;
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
    \\      const float4 v = sm64_signs4_f32(float4(xv), uint(col) + k_base);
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
    \\    const float4 v = sm64_signs4_f32(float4(xv), uint(col) + k_base);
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
    \\    const float4 v = sm64_signs4_f32(float4(xv), uint(col) + k_base);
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
    \\  v[j] = float(static_cast<T>(s));
    \\}
    \\v = sm64_signs4_f32(v, uint(col) + (uint(K_OFFSET) << 7));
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
    \\    if (first + i >= uint(N)) break;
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
    \\  ((device uint2*)pairs)[row_base * threadgroups_per_grid.x + threadgroup_position_in_grid.x] = winner;
    \\}
;

pub const greedy_pick =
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

pub const greedy_source =
    \\using T = bfloat;
    \\constexpr uint NR = 4;
    \\const int K = x_shape[1], N = w_shape[0];
    \\const int g_shift = sc_shape[0] * 64 == K ? 6 : 7;
    \\const uint sg = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup;
    \\const int n_base = int((threadgroup_position_in_grid.x * 4 + sg) * NR);
    \\const int row_base = int(threadgroup_position_in_grid.y);
    \\const device T* x_g = x;
    \\float4 scores = float4(-INFINITY);
    \\if ((N & (int(NR) - 1)) == 0 && n_base + int(NR) <= N) {
    \\  const device int8_t* w_base = w + int64_t(n_base) * K;
    \\  const device half* sc_g = sc;
++ "\n" ++ four_dot ++ "\n" ++
    \\  scores = float4(y0, y1, y2, y3);
    \\} else if (n_base < N) {
    \\  const device int8_t* w_base = w + int64_t(n_base) * K;
    \\  for (int i = 0; i < int(NR); ++i) {
    \\    if (n_base + i >= N) break;
    \\    const device int8_t* wr = w_base + int64_t(i) * K;
    \\    float acc = 0.0f;
    \\    if ((K & 511) == 0) {
    \\      for (int j = int(l) * 16; j < K; j += 512) {
    \\        const uint4 xa = *(const device uint4*)(x_g + j);
    \\        const uint4 xb = *(const device uint4*)(x_g + j + 8);
    \\        const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\        const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\        const vec<T, 4> a2 = as_type<vec<T, 4>>(xb.xy);
    \\        const vec<T, 4> a3 = as_type<vec<T, 4>>(xb.zw);
    \\        const float4 x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\        const float4 x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\        const float4 x2 = float4(float(a2[0]), float(a2[1]), float(a2[2]), float(a2[3]));
    \\        const float4 x3 = float4(float(a3[0]), float(a3[1]), float(a3[2]), float(a3[3]));
    \\        const uint4 z = *(const device uint4*)(wr + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y))) +
    \\                        dot(x2, float4(as_type<char4>(z.z))) + dot(x3, float4(as_type<char4>(z.w)));
    \\        acc = fma(d, float(sc[int64_t(j >> g_shift) * N + n_base + i]), acc);
    \\      }
    \\    } else {
    \\      for (int j = int(l) * 8; j < K; j += 256) {
    \\        const uint4 xa = *(const device uint4*)(x_g + j);
    \\        const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\        const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\        const float4 x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\        const float4 x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\        const uint2 z = *(const device uint2*)(wr + j);
    \\        const float d = dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y)));
    \\        acc = fma(d, float(sc[int64_t(j >> g_shift) * N + n_base + i]), acc);
    \\      }
    \\    }
    \\    scores[i] = simd_sum(acc);
    \\  }
    \\}
    \\const uint first = uint(n_base);
++ "\n" ++ greedy_tile;

pub const greedy_rows_nr2 =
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
pub const greedy_rows_source =
    \\using T = bfloat;
    \\const int K = x_shape[1], N = w_shape[0];
    \\const int g_shift = sc_shape[0] * 64 == K ? 6 : 7;
    \\const uint sg = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup;
    \\const int n_base = (int(threadgroup_position_in_grid.x) * 4 + int(sg)) * NR;
    \\threadgroup uint2 local[BM_V][4];
    \\if ((N & (NR - 1)) == 0 && n_base + NR <= N) {
    \\  const device int8_t* w0 = w + int64_t(n_base) * K;
    \\  const device int8_t* w1 = w0 + int64_t(K);
    \\  if constexpr (BM_V <= 2) {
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
    \\  }
    \\} else {
    \\  #pragma clang loop unroll(full)
    \\  for (short r = 0; r < BM_V; r++) {
    \\    if (l == 0u) local[r][sg] = uint2(0u, UINT_MAX);
    \\  }
    \\  if (n_base < N) {
    \\    for (int i = 0; i < NR; ++i) {
    \\      if (n_base + i >= N) break;
    \\      const device int8_t* wr = w + int64_t(n_base + i) * K;
    \\      float acc[BM_V] = {};
    \\      if ((K & 511) == 0) {
    \\        for (int j = int(l) * 16; j < K; j += 512) {
    \\          const uint4 z = *(const device uint4*)(wr + j);
    \\          const float s = float(sc[int64_t(j >> g_shift) * N + n_base + i]);
    \\          #pragma clang loop unroll(full)
    \\          for (short r = 0; r < BM_V; r++) {
    \\            const device T* xr = x + int64_t(r) * K + j;
    \\            const uint4 xa = *(const device uint4*)(xr);
    \\            const uint4 xb = *(const device uint4*)(xr + 8);
    \\            const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\            const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\            const vec<T, 4> a2 = as_type<vec<T, 4>>(xb.xy);
    \\            const vec<T, 4> a3 = as_type<vec<T, 4>>(xb.zw);
    \\            const float4 x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\            const float4 x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\            const float4 x2 = float4(float(a2[0]), float(a2[1]), float(a2[2]), float(a2[3]));
    \\            const float4 x3 = float4(float(a3[0]), float(a3[1]), float(a3[2]), float(a3[3]));
    \\            acc[r] = fma(dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y))) +
    \\                         dot(x2, float4(as_type<char4>(z.z))) + dot(x3, float4(as_type<char4>(z.w))), s, acc[r]);
    \\          }
    \\        }
    \\      } else {
    \\        for (int j = int(l) * 8; j < K; j += 256) {
    \\          const uint2 z = *(const device uint2*)(wr + j);
    \\          const float s = float(sc[int64_t(j >> g_shift) * N + n_base + i]);
    \\          #pragma clang loop unroll(full)
    \\          for (short r = 0; r < BM_V; r++) {
    \\            const device T* xr = x + int64_t(r) * K + j;
    \\            const uint4 xa = *(const device uint4*)(xr);
    \\            const vec<T, 4> a0 = as_type<vec<T, 4>>(xa.xy);
    \\            const vec<T, 4> a1 = as_type<vec<T, 4>>(xa.zw);
    \\            const float4 x0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
    \\            const float4 x1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    \\            acc[r] = fma(dot(x0, float4(as_type<char4>(z.x))) + dot(x1, float4(as_type<char4>(z.y))), s, acc[r]);
    \\          }
    \\        }
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (short r = 0; r < BM_V; r++) {
    \\        const float score = simd_sum(acc[r]);
    \\        if (l == 0u) {
    \\          uint b = as_type<uint>(score);
    \\          uint mag = b & 0x7fffffffu;
    \\          if (mag > 0x7f800000u || (suppress_shape[0] > 1 && suppress[uint(n_base + i)])) b = 0xff800000u;
    \\          else if (!mag) b = 0;
    \\          uint key = b ^ ((b >> 31) ? UINT_MAX : 0x80000000u);
    \\          if (key > local[r][sg].x) local[r][sg] = uint2(key, uint(n_base + i));
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint tid = thread_index_in_threadgroup;
    \\if (tid < uint(BM_V)) {
    \\  uint2 winner = local[tid][0];
    \\  for (uint i = 1; i < 4; ++i)
    \\    if (local[tid][i].x > winner.x) winner = local[tid][i];
    \\  ((device uint2*)pairs)[tid * threadgroups_per_grid.x + threadgroup_position_in_grid.x] = winner;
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
pub const ROPE_HEADER =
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
pub const GEMV_ROPE_SOURCE = GEMV_FOUR ++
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

pub const GATHER_DEQUANT_SOURCE: [:0]const u8 =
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
pub const NAX_SMALL_SOURCE: [:0]const u8 =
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

pub const NAX_ROPE_SOURCE = NAX_VERIFY_ACC ++ "\n" ++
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
            .{ .name = "K_OFFSET", .kind = .fc_int, .default_int = 0 },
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
            .{ .name = "K_OFFSET", .kind = .fc_int, .default_int = 0 },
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
            .{ .name = "K_OFFSET", .kind = .fc_int, .default_int = 0 },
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
            .{ .name = "K_OFFSET", .kind = .fc_int, .default_int = 0 },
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
