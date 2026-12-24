//! Four 32x32 simdgroups share a split BF16 activation panel. Weights stay in their
//! stored orientation and each simdgroup streams its own columns directly from kv_b.
pub const header: [:0]const u8 =
    \\#include <metal_tensor>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
;
pub const gated_header = header ++ "\n" ++ @import("msl.zig").absorb.sigmoid_header;

const query =
    \\#pragma clang fp contract(off)
    \\constexpr bool transpose_w = false;
    \\const int R = q_shape[1], K = NOPE, N = LAT;
    \\const auto xs = q_strides;
    \\const auto x = q;
    \\
;
const value =
    \\#pragma clang fp contract(off)
    \\constexpr bool transpose_w = true;
    \\const int R = u_shape[1], K = LAT, N = VDIM;
    \\const auto xs = u_strides;
    \\const auto x = u;
    \\
;

const setup =
    \\using B = bfloat16_t;
    \\using B4 = metal::vec<B, 4>;
    \\constexpr int M = 32, BN = 128, BK = 32;
    \\const int sg = int(simdgroup_index_in_threadgroup);
    \\const int tid = int(thread_index_in_threadgroup);
    \\const int h = int(threadgroup_position_in_grid.z);
    \\const int m0 = int(threadgroup_position_in_grid.y) * M;
    \\const int n0 = int(threadgroup_position_in_grid.x) * BN;
    \\const int n = n0 + sg * 32;
    \\const auto w = (device B*)(kvb + size_t(h) * ROWS * LAT +
    \\    (transpose_w ? size_t(NOPE + n) * LAT : size_t(n)));
    \\constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    \\    M, 32, BK, false, transpose_w, false,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    \\
;

const product =
    \\alignas(16) threadgroup B panel[M * panel_width];
    \\auto hi = metal::tensor(panel, metal::extents<int, BK, M>{});
    \\auto lo = metal::tensor(panel + M * BK, metal::extents<int, BK, M>{});
    \\using DT = metal::tensor<device B, metal::extents<int, 32, 32>, metal::tensor_inline>;
    \\auto acc = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(hi)>, DT, float>();
    \\#pragma clang loop unroll(full)
    \\for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.f;
    \\const int col = (tid & 7) * 4;
    \\for (int k = 0; k < K; k += BK) {
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 2; ++j) {
    \\    const int r = (tid >> 3) + j * 16;
    \\    float4 a(0.f);
    \\    if (m0 + r < R) {
    \\      const auto p = x + h * xs[0] + (m0 + r) * xs[1] + (k + col) * xs[2];
    \\      if (xs[2] == 1 && (reinterpret_cast<size_t>(p) & 15u) == 0)
    \\        a = *(const device float4*)p;
    \\      else a = float4(p[0], p[xs[2]], p[2 * xs[2]], p[3 * xs[2]]);
    \\    }
    \\    const B4 b = B4(a);
    \\    threadgroup B4* dst = (threadgroup B4*)(panel + r * BK + col);
    \\    dst[0] = b;
    \\    dst[M * BK / 4] = B4(a - float4(b));
    \\  }
    \\  auto weights = metal::tensor(w + (transpose_w ? k : k * LAT),
    \\      metal::extents<int, 32, 32>{}, metal::array<int, 2>{1, LAT});
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  op.run(lo, weights, acc);
    \\  op.run(hi, weights, acc);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\
;

const plain =
    \\auto y = out + (size_t(h) * R + m0) * N + n;
    \\if (m0 + M <= R) {
    \\  auto tile = metal::tensor(y, metal::extents<int, 32, M>{}, metal::array<int, 2>{1, N});
    \\  acc.store(tile);
    \\} else {
    \\  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    \\    const auto c = acc.get_multidimensional_index(i);
    \\    if (m0 + c[1] < R) y[c[1] * N + c[0]] = acc[i];
    \\  }
    \\}
;

const gate =
    \\const size_t hv = size_t(HEADS) * VDIM;
    \\const size_t base = size_t(h) * VDIM + n0;
    \\for (ushort i = 0; i < acc.get_capacity(); ++i) {
    \\  const auto c = acc.get_multidimensional_index(i);
    \\  const int row = m0 + c[1];
    \\  if (row >= R) continue;
    \\  const size_t channel = base + sg * 32 + c[0];
    \\  const float g = sushi_fc_ld(gate, row * gate_strides[0] + channel * gate_strides[1], TG_DT);
    \\  const float v = acc[i] * hy4_sigmoid(g);
    \\
;

const gated_store =
    \\  sushi_fc_st(out, size_t(row0[0] + row) * hv + channel, v, OT_DT);
    \\}
;

// Round before changing ownership from 32-column tiles to full Hadamard rows.
const prepare =
    \\  rounded[c[1] * BN + sg * 32 + c[0]] = B(v);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const uint lane = thread_index_in_simdgroup;
    \\const size_t b = base + lane;
    \\const float4 scale(suh[b], suh[b + 32], suh[b + 64], suh[b + 96]);
    \\for (int r = sg; r < M && m0 + r < R; r += 4) {
    \\  const auto p = rounded + r * BN + lane;
    \\  float4 v = float4(p[0], p[32], p[64], p[96]) * scale;
    \\  for (ushort bit = 1; bit <= 16; bit <<= 1) {
    \\    const float4 peer = simd_shuffle_xor(v, bit);
    \\    v = (lane & bit) == 0 ? v + peer : peer - v;
    \\  }
    \\  const float s0 = v.x + v.y, s1 = v.x - v.y;
    \\  const float s2 = v.z + v.w, s3 = v.z - v.w;
    \\  const size_t y = size_t(row0[0] + m0 + r) * hv + b;
    \\  constexpr float sc = 0.08838834764831845f;
    \\  out[y] = half((s0 + s2) * sc);
    \\  out[y + 32] = half((s1 + s3) * sc);
    \\  out[y + 64] = half((s0 - s2) * sc);
    \\  out[y + 96] = half((s1 - s3) * sc);
    \\}
;

const small = setup ++ "constexpr int panel_width = 2 * BK;\n" ++ product;
pub const q: [:0]const u8 = query ++ small ++ plain;
pub const v: [:0]const u8 = value ++ small ++ plain;
pub const gated: [:0]const u8 = value ++ small ++ gate ++ gated_store;
// The final K barrier retires all panel reads before the FWHT reuses the same storage.
pub const prepared: [:0]const u8 = value ++ setup ++ "constexpr int panel_width = BN;\n" ++ product ++ "auto rounded = panel;\n" ++ gate ++ prepare;
