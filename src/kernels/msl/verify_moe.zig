//! Speculative verification MoE MSL kernel sources (src/verify_moe.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

pub const VERIFY_EXPERT_REUSE_SOURCE =
    \\auto lane = thread_index_in_simdgroup;
    \\auto sg = simdgroup_index_in_threadgroup;
    \\auto tg = threadgroup_position_in_grid;
    \\uint row = tg.z;
    \\uint eid = ids[row];
    \\uint first = row;
    \\while (first > 0 && ids[first - 1] == eid) --first;
    \\if ((row - first) % 2 != 0) return;
    \\bool pair = row + 1 < uint(ids_shape[0]) && ids[row + 1] == eid;
    \\uint out_row = tg.y * 8 + sg * 4;
    \\float2 result[4] = {float2(0), float2(0), float2(0), float2(0)};
    \\constexpr uint VPT = 8;
    \\for (uint k = 0; k < K; k += VPT * 32) {
    \\  uint offset = k + lane * VPT;
    \\  if (offset >= K) continue;
    \\  float2 xt[VPT];
    \\  float2 sum = float2(0);
    \\  for (uint i = 0; i < VPT; i += 4) {
    \\    size_t p = size_t(row) * K + offset + i;
    \\    T a0 = x[p], a1 = x[p+1], a2 = x[p+2], a3 = x[p+3];
    \\    T b0 = T(0), b1 = T(0), b2 = T(0), b3 = T(0);
    \\    if (pair) { b0 = x[p+K]; b1 = x[p+K+1]; b2 = x[p+K+2]; b3 = x[p+K+3]; }
    \\    sum.x += a0 + a1 + a2 + a3;
    \\    sum.y += b0 + b1 + b2 + b3;
    \\    xt[i] = float2(float(a0), float(b0));
    \\    xt[i+1] = float2(float(a1), float(b1)) / 16.0f;
    \\    xt[i+2] = float2(float(a2), float(b2)) / 256.0f;
    \\    xt[i+3] = float2(float(a3), float(b3)) / 4096.0f;
    \\  }
    \\  for (uint r = 0; r < 4; ++r) {
    \\    size_t wr = size_t(eid) * N + out_row + r;
    \\    uint packed[VPT/8];
    \\    for (uint i = 0; i < VPT/8; ++i) packed[i] = w[wr * (K/8) + offset/8 + i];
    \\    float scale = float(sc[wr * (K/64) + offset/64]);
    \\    float bias = float(bi[wr * (K/64) + offset/64]);
    \\    float2 accum = float2(0);
    \\    for (uint i = 0; i < VPT/4; ++i) {
    \\      uint ws = (packed[i/2] >> (16*(i%2))) & 65535;
    \\      accum += (xt[4*i] * float(ws & 0x000f) + xt[4*i+1] * float(ws & 0x00f0) + xt[4*i+2] * float(ws & 0x0f00) + xt[4*i+3] * float(ws & 0xf000));
    \\    }
    \\    result[r] += scale * accum + sum * bias;
    \\  }
    \\}
    \\for (uint r = 0; r < 4; ++r) {
    \\  float a = simd_sum(result[r].x);
    \\  float b = simd_sum(result[r].y);
    \\  if (lane == 0) {
    \\    y[size_t(row) * N + out_row + r] = T(a);
    \\    if (pair) y[size_t(row+1) * N + out_row + r] = T(b);
    \\  }
    \\}
;
pub const VERIFY_EXPERT_REDUCE_SOURCE =
    \\uint p = thread_position_in_grid.x;
    \\uint row = p / 2560;
    \\uint col = p % 2560;
    \\T partial[8];
    \\#pragma unroll
    \\for (uint i = 0; i < 8; ++i) partial[i] = T(0);
    \\#pragma unroll
    \\for (uint e = 0; e < 10; ++e) {
    \\  uint at = row * 10 + e;
    \\  T product = down[size_t(inverse[at]) * 2560 + col] * scores[at];
    \\  partial[e % 8] = product + partial[e % 8];
    \\}
    \\T total = partial[0];
    \\#pragma unroll
    \\for (uint i = 1; i < 8; ++i) total = partial[i] + total;
    \\y[p] = total;
;
pub const MTP_COARSE_PAIRS_SOURCE =
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg = simdgroup_index_in_threadgroup;
    \\auto tg = threadgroup_position_in_grid;
    \\int K = int(K_size), N = int(N_size);
    \\uint nrows = uint(x_shape[0]);
    \\uint out_row = tg.y * 8 + sg * 4;
    \\const device uint8_t* w8 = (const device uint8_t*)w;
    \\const bool x_aligned = (ulong(x) & 7u) == 0u;
    \\if (RPT == 2) {
    \\  uint row = tg.z * 2;
    \\  bool v1 = row + 1 < nrows;
    \\  float2 result[4] = {float2(0), float2(0), float2(0), float2(0)};
    \\  for (int k = 0; k < K; k += 512) {
    \\    float2 xt[16];
    \\    float2 sum = float2(0);
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0; i < 16; i += 8) {
    \\      size_t at = size_t(row) * size_t(K) + k + lane * 16 + i;
    \\      const device T* p0 = x + at;
    \\      const device T* p1 = p0 + (v1 ? size_t(K) : 0);
    \\      const vec<T, 4> a0 = x_aligned ? *(const device vec<T, 4>*)(p0) : vec<T, 4>(p0[0], p0[1], p0[2], p0[3]);
    \\      const vec<T, 4> a1 = x_aligned ? *(const device vec<T, 4>*)(p0 + 4) : vec<T, 4>(p0[4], p0[5], p0[6], p0[7]);
    \\      const vec<T, 4> b0 = x_aligned ? *(const device vec<T, 4>*)(p1) : vec<T, 4>(p1[0], p1[1], p1[2], p1[3]);
    \\      const vec<T, 4> b1 = x_aligned ? *(const device vec<T, 4>*)(p1 + 4) : vec<T, 4>(p1[4], p1[5], p1[6], p1[7]);
    \\      sum.x += a0[0] + a0[1] + a0[2] + a0[3] + a1[0] + a1[1] + a1[2] + a1[3];
    \\      sum.y += b0[0] + b0[1] + b0[2] + b0[3] + b1[0] + b1[1] + b1[2] + b1[3];
    \\      xt[i]     = float2(float(a0[0]), float(b0[0]));
    \\      xt[i + 1] = float2(float(a0[1]), float(b0[1])) / 8.0f;
    \\      xt[i + 2] = float2(float(a0[2]), float(b0[2])) / 64.0f;
    \\      xt[i + 3] = float2(float(a0[3]), float(b0[3])) / 2.0f;
    \\      xt[i + 4] = float2(float(a1[0]), float(b1[0])) / 16.0f;
    \\      xt[i + 5] = float2(float(a1[1]), float(b1[1])) / 128.0f;
    \\      xt[i + 6] = float2(float(a1[2]), float(b1[2])) / 4.0f;
    \\      xt[i + 7] = float2(float(a1[3]), float(b1[3])) / 32.0f;
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint r = 0; r < 4; ++r) {
    \\      const device uint16_t* w16p = (const device uint16_t*)(w8 + size_t(out_row + r) * size_t((K / 8) * 3) + (k / 8) * 3 + lane * 6);
    \\      const uint w0 = w16p[0], w1 = w16p[1], w2 = w16p[2];
    \\      const uint wb[6] = { w0 & 0xffu, w0 >> 8, w1 & 0xffu, w1 >> 8, w2 & 0xffu, w2 >> 8 };
    \\      float scale = float(sc[size_t(out_row + r) * size_t(K / 64) + k / 64 + lane / 4]);
    \\      float bias = float(bi[size_t(out_row + r) * size_t(K / 64) + k / 64 + lane / 4]);
    \\      float2 accum = float2(0);
    \\      #pragma clang loop unroll(full)
    \\      for (uint i = 0; i < 2; ++i) {
    \\        uint a = wb[3 * i], b = wb[3 * i + 1], c = wb[3 * i + 2];
    \\        accum += float(a & 0x07u) * xt[8 * i];
    \\        accum += float(a & 0x38u) * xt[8 * i + 1];
    \\        accum += float(a & 0xc0u) * xt[8 * i + 2];
    \\        accum += float(b & 0x01u) * (xt[8 * i + 2] * 256.0f);
    \\        accum += float(b & 0x0eu) * xt[8 * i + 3];
    \\        accum += float(b & 0x70u) * xt[8 * i + 4];
    \\        accum += float(b & 0x80u) * xt[8 * i + 5];
    \\        accum += float(c & 0x03u) * (xt[8 * i + 5] * 256.0f);
    \\        accum += float(c & 0x1cu) * xt[8 * i + 6];
    \\        accum += float(c & 0xe0u) * xt[8 * i + 7];
    \\      }
    \\      result[r] += scale * accum + sum * bias;
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint r = 0; r < 4; ++r) {
    \\    float a = simd_sum(result[r].x);
    \\    float b = simd_sum(result[r].y);
    \\    if (lane == 0) {
    \\      y[size_t(row) * size_t(N) + out_row + r] = T(a);
    \\      if (v1) y[size_t(row + 1) * size_t(N) + out_row + r] = T(b);
    \\    }
    \\  }
    \\} else {
    \\  uint row = tg.z * 4;
    \\  bool v1 = row + 1 < nrows;
    \\  bool v2 = row + 2 < nrows;
    \\  bool v3 = row + 3 < nrows;
    \\  float4 result[4] = {float4(0), float4(0), float4(0), float4(0)};
    \\  for (int k = 0; k < K; k += 512) {
    \\    vec<T, 4> x_raw[4][4];
    \\    float4 sum = float4(0);
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0; i < 2; ++i) {
    \\      size_t at = size_t(row) * size_t(K) + k + lane * 16 + i * 8;
    \\      const device T* p0 = x + at;
    \\      const device T* p1 = p0 + (v1 ? size_t(K) : 0);
    \\      const device T* p2 = p0 + (v2 ? size_t(2) * size_t(K) : 0);
    \\      const device T* p3 = p0 + (v3 ? size_t(3) * size_t(K) : 0);
    \\      const vec<T, 4> a0 = x_aligned ? *(const device vec<T, 4>*)(p0) : vec<T, 4>(p0[0], p0[1], p0[2], p0[3]);
    \\      const vec<T, 4> a1 = x_aligned ? *(const device vec<T, 4>*)(p0 + 4) : vec<T, 4>(p0[4], p0[5], p0[6], p0[7]);
    \\      const vec<T, 4> b0 = x_aligned ? *(const device vec<T, 4>*)(p1) : vec<T, 4>(p1[0], p1[1], p1[2], p1[3]);
    \\      const vec<T, 4> b1 = x_aligned ? *(const device vec<T, 4>*)(p1 + 4) : vec<T, 4>(p1[4], p1[5], p1[6], p1[7]);
    \\      const vec<T, 4> c0 = x_aligned ? *(const device vec<T, 4>*)(p2) : vec<T, 4>(p2[0], p2[1], p2[2], p2[3]);
    \\      const vec<T, 4> c1 = x_aligned ? *(const device vec<T, 4>*)(p2 + 4) : vec<T, 4>(p2[4], p2[5], p2[6], p2[7]);
    \\      const vec<T, 4> d0 = x_aligned ? *(const device vec<T, 4>*)(p3) : vec<T, 4>(p3[0], p3[1], p3[2], p3[3]);
    \\      const vec<T, 4> d1 = x_aligned ? *(const device vec<T, 4>*)(p3 + 4) : vec<T, 4>(p3[4], p3[5], p3[6], p3[7]);
    \\      sum.x += a0[0] + a0[1] + a0[2] + a0[3] + a1[0] + a1[1] + a1[2] + a1[3];
    \\      sum.y += b0[0] + b0[1] + b0[2] + b0[3] + b1[0] + b1[1] + b1[2] + b1[3];
    \\      sum.z += c0[0] + c0[1] + c0[2] + c0[3] + c1[0] + c1[1] + c1[2] + c1[3];
    \\      sum.w += d0[0] + d0[1] + d0[2] + d0[3] + d1[0] + d1[1] + d1[2] + d1[3];
    \\      x_raw[0][2 * i] = a0; x_raw[0][2 * i + 1] = a1;
    \\      x_raw[1][2 * i] = b0; x_raw[1][2 * i + 1] = b1;
    \\      x_raw[2][2 * i] = c0; x_raw[2][2 * i + 1] = c1;
    \\      x_raw[3][2 * i] = d0; x_raw[3][2 * i + 1] = d1;
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint r = 0; r < 4; ++r) {
    \\      const device uint16_t* w16p = (const device uint16_t*)(w8 + size_t(out_row + r) * size_t((K / 8) * 3) + (k / 8) * 3 + lane * 6);
    \\      const uint w0 = w16p[0], w1 = w16p[1], w2 = w16p[2];
    \\      const uint wb[6] = { w0 & 0xffu, w0 >> 8, w1 & 0xffu, w1 >> 8, w2 & 0xffu, w2 >> 8 };
    \\      float scale = float(sc[size_t(out_row + r) * size_t(K / 64) + k / 64 + lane / 4]);
    \\      float bias = float(bi[size_t(out_row + r) * size_t(K / 64) + k / 64 + lane / 4]);
    \\      float4 accum = float4(0);
    \\      #pragma clang loop unroll(full)
    \\      for (uint i = 0; i < 2; ++i) {
    \\        const uint a = wb[3 * i], b = wb[3 * i + 1], c = wb[3 * i + 2];
    \\        const vec<T, 4> a0 = x_raw[0][2 * i], a1 = x_raw[0][2 * i + 1];
    \\        const vec<T, 4> b0 = x_raw[1][2 * i], b1 = x_raw[1][2 * i + 1];
    \\        const vec<T, 4> c0 = x_raw[2][2 * i], c1 = x_raw[2][2 * i + 1];
    \\        const vec<T, 4> d0 = x_raw[3][2 * i], d1 = x_raw[3][2 * i + 1];
    \\        const float4 t2 = float4(float(a0[2]), float(b0[2]), float(c0[2]), float(d0[2])) / 64.0f;
    \\        const float4 t5 = float4(float(a1[1]), float(b1[1]), float(c1[1]), float(d1[1])) / 128.0f;
    \\        accum += float(a & 0x07u) * float4(float(a0[0]), float(b0[0]), float(c0[0]), float(d0[0]));
    \\        accum += float(a & 0x38u) * (float4(float(a0[1]), float(b0[1]), float(c0[1]), float(d0[1])) / 8.0f);
    \\        accum += float(a & 0xc0u) * t2;
    \\        accum += float(b & 0x01u) * (t2 * 256.0f);
    \\        accum += float(b & 0x0eu) * (float4(float(a0[3]), float(b0[3]), float(c0[3]), float(d0[3])) / 2.0f);
    \\        accum += float(b & 0x70u) * (float4(float(a1[0]), float(b1[0]), float(c1[0]), float(d1[0])) / 16.0f);
    \\        accum += float(b & 0x80u) * t5;
    \\        accum += float(c & 0x03u) * (t5 * 256.0f);
    \\        accum += float(c & 0x1cu) * (float4(float(a1[2]), float(b1[2]), float(c1[2]), float(d1[2])) / 4.0f);
    \\        accum += float(c & 0xe0u) * (float4(float(a1[3]), float(b1[3]), float(c1[3]), float(d1[3])) / 32.0f);
    \\      }
    \\      result[r] += scale * accum + sum * bias;
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint r = 0; r < 4; ++r) {
    \\    float a = simd_sum(result[r].x);
    \\    float b = simd_sum(result[r].y);
    \\    float c = simd_sum(result[r].z);
    \\    float d = simd_sum(result[r].w);
    \\    if (lane == 0) {
    \\      y[size_t(row) * size_t(N) + out_row + r] = T(a);
    \\      if (v1) y[size_t(row + 1) * size_t(N) + out_row + r] = T(b);
    \\      if (v2) y[size_t(row + 2) * size_t(N) + out_row + r] = T(c);
    \\      if (v3) y[size_t(row + 3) * size_t(N) + out_row + r] = T(d);
    \\    }
    \\  }
    \\}
;
pub const VERIFY_ROUTE_PACK_SOURCE =
    \\threadgroup uint values[320];
    \\const uint n = uint(ids_shape[0]);
    \\const uint lane = thread_index_in_threadgroup;
    \\for (uint i = lane; i < n; i += 128) values[i] = ids[i];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint i = lane; i < n; i += 128) {
    \\  const uint key = values[i];
    \\  uint rank = 0;
    \\  for (uint j = 0; j < n; ++j) {
    \\    const uint other = values[j];
    \\    rank += uint(other < key || (other == key && j < i));
    \\  }
    \\  inverse[i] = rank;
    \\  sorted[rank] = key;
    \\  lhs[rank] = i / 10;
    \\}
;
