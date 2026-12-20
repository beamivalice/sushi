//! MTP dense rows router/gate MSL kernel sources (src/mtp_dense_rows.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

pub const ROUTER_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint rows = uint(x_shape[0]);
    \\const int K = x_shape[1];
    \\const int N = w_shape[1];
    \\const uint row0 = threadgroup_position_in_grid.y * 4u;
    \\const uint nr = min(4u, rows - row0);
    \\const uint out_row = threadgroup_position_in_grid.x * 16u + sg * 4u;
    \\const int nblocks = K / 128;
    \\const size_t x_s0 = size_t(x_strides[0]);
    \\const size_t x_s1 = size_t(x_strides[1]);
    \\const bool x_unit = (x_s1 == 1u) && ((x_s0 & 3u) == 0u) && ((ulong(x) & 7u) == 0u);
    \\int bn = int(lane) * 4;
    \\if (nr == 1u) {
    \\  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    \\  const device bfloat* xr0 = x + size_t(row0) * x_s0;
    \\  const device bfloat* wr0 = w + size_t(out_row + 0u) * size_t(K);
    \\  const device bfloat* wr1 = w + size_t(out_row + 1u) * size_t(K);
    \\  const device bfloat* wr2 = w + size_t(out_row + 2u) * size_t(K);
    \\  const device bfloat* wr3 = w + size_t(out_row + 3u) * size_t(K);
    \\  for (int block = 0; block < nblocks; ++block) {
    \\    float4 v;
    \\    if (x_unit) {
    \\      const vec<bfloat, 4> x4 = *((const device vec<bfloat, 4>*)(xr0 + bn));
    \\      v = float4(float(x4.x), float(x4.y), float(x4.z), float(x4.w));
    \\    } else {
    \\      v = float4(float(xr0[size_t(bn + 0) * x_s1]), float(xr0[size_t(bn + 1) * x_s1]),
    \\                 float(xr0[size_t(bn + 2) * x_s1]), float(xr0[size_t(bn + 3) * x_s1]));
    \\    }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr0 + bn));
    \\      a0 += float(w4.x) * v.x; a0 += float(w4.y) * v.y; a0 += float(w4.z) * v.z; a0 += float(w4.w) * v.w; }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr1 + bn));
    \\      a1 += float(w4.x) * v.x; a1 += float(w4.y) * v.y; a1 += float(w4.z) * v.z; a1 += float(w4.w) * v.w; }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr2 + bn));
    \\      a2 += float(w4.x) * v.x; a2 += float(w4.y) * v.y; a2 += float(w4.z) * v.z; a2 += float(w4.w) * v.w; }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr3 + bn));
    \\      a3 += float(w4.x) * v.x; a3 += float(w4.y) * v.y; a3 += float(w4.z) * v.z; a3 += float(w4.w) * v.w; }
    \\    bn += 128;
    \\  }
    \\  for (ushort offset = 16; offset >= 1; offset >>= 1) {
    \\    a0 += simd_shuffle_down(a0, offset);
    \\    a1 += simd_shuffle_down(a1, offset);
    \\    a2 += simd_shuffle_down(a2, offset);
    \\    a3 += simd_shuffle_down(a3, offset);
    \\  }
    \\  if (lane == 0) {
    \\    device bfloat* y0 = y + size_t(row0) * size_t(N) + size_t(out_row);
    \\    y0[0] = bfloat(a0); y0[1] = bfloat(a1); y0[2] = bfloat(a2); y0[3] = bfloat(a3);
    \\  }
    \\} else {
    \\  const uint rr0 = row0;
    \\  const uint rr1 = min(row0 + 1u, rows - 1u);
    \\  const uint rr2 = min(row0 + 2u, rows - 1u);
    \\  const uint rr3 = min(row0 + 3u, rows - 1u);
    \\  const device bfloat* xr0 = x + size_t(rr0) * x_s0;
    \\  const device bfloat* xr1 = x + size_t(rr1) * x_s0;
    \\  const device bfloat* xr2 = x + size_t(rr2) * x_s0;
    \\  const device bfloat* xr3 = x + size_t(rr3) * x_s0;
    \\  const device bfloat* wr0 = w + size_t(out_row + 0u) * size_t(K);
    \\  const device bfloat* wr1 = w + size_t(out_row + 1u) * size_t(K);
    \\  const device bfloat* wr2 = w + size_t(out_row + 2u) * size_t(K);
    \\  const device bfloat* wr3 = w + size_t(out_row + 3u) * size_t(K);
    \\  float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\  for (int block = 0; block < nblocks; ++block) {
    \\    float4 v0, v1, v2, v3;
    \\    if (x_unit) {
    \\      const vec<bfloat, 4> x0 = *((const device vec<bfloat, 4>*)(xr0 + bn));
    \\      const vec<bfloat, 4> x1 = *((const device vec<bfloat, 4>*)(xr1 + bn));
    \\      const vec<bfloat, 4> x2 = *((const device vec<bfloat, 4>*)(xr2 + bn));
    \\      const vec<bfloat, 4> x3 = *((const device vec<bfloat, 4>*)(xr3 + bn));
    \\      v0 = float4(float(x0.x), float(x0.y), float(x0.z), float(x0.w));
    \\      v1 = float4(float(x1.x), float(x1.y), float(x1.z), float(x1.w));
    \\      v2 = float4(float(x2.x), float(x2.y), float(x2.z), float(x2.w));
    \\      v3 = float4(float(x3.x), float(x3.y), float(x3.z), float(x3.w));
    \\    } else {
    \\      v0 = float4(float(xr0[size_t(bn+0)*x_s1]), float(xr0[size_t(bn+1)*x_s1]), float(xr0[size_t(bn+2)*x_s1]), float(xr0[size_t(bn+3)*x_s1]));
    \\      v1 = float4(float(xr1[size_t(bn+0)*x_s1]), float(xr1[size_t(bn+1)*x_s1]), float(xr1[size_t(bn+2)*x_s1]), float(xr1[size_t(bn+3)*x_s1]));
    \\      v2 = float4(float(xr2[size_t(bn+0)*x_s1]), float(xr2[size_t(bn+1)*x_s1]), float(xr2[size_t(bn+2)*x_s1]), float(xr2[size_t(bn+3)*x_s1]));
    \\      v3 = float4(float(xr3[size_t(bn+0)*x_s1]), float(xr3[size_t(bn+1)*x_s1]), float(xr3[size_t(bn+2)*x_s1]), float(xr3[size_t(bn+3)*x_s1]));
    \\    }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr0 + bn));
    \\      const float wx = float(w4.x), wy = float(w4.y), wz = float(w4.z), ww = float(w4.w);
    \\      acc0.x += wx * v0.x; acc0.x += wy * v0.y; acc0.x += wz * v0.z; acc0.x += ww * v0.w;
    \\      acc1.x += wx * v1.x; acc1.x += wy * v1.y; acc1.x += wz * v1.z; acc1.x += ww * v1.w;
    \\      acc2.x += wx * v2.x; acc2.x += wy * v2.y; acc2.x += wz * v2.z; acc2.x += ww * v2.w;
    \\      acc3.x += wx * v3.x; acc3.x += wy * v3.y; acc3.x += wz * v3.z; acc3.x += ww * v3.w; }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr1 + bn));
    \\      const float wx = float(w4.x), wy = float(w4.y), wz = float(w4.z), ww = float(w4.w);
    \\      acc0.y += wx * v0.x; acc0.y += wy * v0.y; acc0.y += wz * v0.z; acc0.y += ww * v0.w;
    \\      acc1.y += wx * v1.x; acc1.y += wy * v1.y; acc1.y += wz * v1.z; acc1.y += ww * v1.w;
    \\      acc2.y += wx * v2.x; acc2.y += wy * v2.y; acc2.y += wz * v2.z; acc2.y += ww * v2.w;
    \\      acc3.y += wx * v3.x; acc3.y += wy * v3.y; acc3.y += wz * v3.z; acc3.y += ww * v3.w; }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr2 + bn));
    \\      const float wx = float(w4.x), wy = float(w4.y), wz = float(w4.z), ww = float(w4.w);
    \\      acc0.z += wx * v0.x; acc0.z += wy * v0.y; acc0.z += wz * v0.z; acc0.z += ww * v0.w;
    \\      acc1.z += wx * v1.x; acc1.z += wy * v1.y; acc1.z += wz * v1.z; acc1.z += ww * v1.w;
    \\      acc2.z += wx * v2.x; acc2.z += wy * v2.y; acc2.z += wz * v2.z; acc2.z += ww * v2.w;
    \\      acc3.z += wx * v3.x; acc3.z += wy * v3.y; acc3.z += wz * v3.z; acc3.z += ww * v3.w; }
    \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr3 + bn));
    \\      const float wx = float(w4.x), wy = float(w4.y), wz = float(w4.z), ww = float(w4.w);
    \\      acc0.w += wx * v0.x; acc0.w += wy * v0.y; acc0.w += wz * v0.z; acc0.w += ww * v0.w;
    \\      acc1.w += wx * v1.x; acc1.w += wy * v1.y; acc1.w += wz * v1.z; acc1.w += ww * v1.w;
    \\      acc2.w += wx * v2.x; acc2.w += wy * v2.y; acc2.w += wz * v2.z; acc2.w += ww * v2.w;
    \\      acc3.w += wx * v3.x; acc3.w += wy * v3.y; acc3.w += wz * v3.z; acc3.w += ww * v3.w; }
    \\    bn += 128;
    \\  }
    \\  for (ushort offset = 16; offset >= 1; offset >>= 1) {
    \\    acc0 += simd_shuffle_down(acc0, offset);
    \\    acc1 += simd_shuffle_down(acc1, offset);
    \\    acc2 += simd_shuffle_down(acc2, offset);
    \\    acc3 += simd_shuffle_down(acc3, offset);
    \\  }
    \\  if (lane == 0) {
    \\    device bfloat* y0 = y + size_t(row0 + 0u) * size_t(N) + size_t(out_row);
    \\    y0[0] = bfloat(acc0.x); y0[1] = bfloat(acc0.y); y0[2] = bfloat(acc0.z); y0[3] = bfloat(acc0.w);
    \\    if (nr > 1u) {
    \\      device bfloat* y1 = y + size_t(row0 + 1u) * size_t(N) + size_t(out_row);
    \\      y1[0] = bfloat(acc1.x); y1[1] = bfloat(acc1.y); y1[2] = bfloat(acc1.z); y1[3] = bfloat(acc1.w);
    \\    }
    \\    if (nr > 2u) {
    \\      device bfloat* y2 = y + size_t(row0 + 2u) * size_t(N) + size_t(out_row);
    \\      y2[0] = bfloat(acc2.x); y2[1] = bfloat(acc2.y); y2[2] = bfloat(acc2.z); y2[3] = bfloat(acc2.w);
    \\    }
    \\    if (nr > 3u) {
    \\      device bfloat* y3 = y + size_t(row0 + 3u) * size_t(N) + size_t(out_row);
    \\      y3[0] = bfloat(acc3.x); y3[1] = bfloat(acc3.y); y3[2] = bfloat(acc3.z); y3[3] = bfloat(acc3.w);
    \\    }
    \\  }
    \\}
;
pub const GATE_SOURCE =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const int K = x_shape[1];
    \\const int start = int(sg * 32) * 32 + int(lane) * 8;
    \\float4 c = 0.0f;
    \\for (int i = 0; i < 32; i += 8) {
    \\  const int idx = start + i * 32;
    \\  if (idx + 8 <= K) {
    \\    for (int j = 0; j < 8; j += 4) {
    \\      float4 a, b;
    \\      for (int t = 0; t < 4; ++t) {
    \\        a[t] = float(x[row * x_strides[0] + (idx + j + t) * x_strides[1]]);
    \\        b[t] = float(w[idx + j + t]);
    \\      }
    \\      c += a * b;
    \\    }
    \\  }
    \\}
    \\threadgroup float smem[16];
    \\float value = c[0] + c[1] + c[2] + c[3];
    \\value = simd_sum(value);
    \\if (lane == 0) smem[sg] = value;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (tid < 16) {
    \\  value = simd_sum(smem[tid]);
    \\  if (tid == 0) y[row] = bfloat(value);
    \\}
;
