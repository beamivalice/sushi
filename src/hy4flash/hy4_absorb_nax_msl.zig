//! Four simdgroups share a BF16 activation panel. Weights stay in their
//! stored orientation and each simdgroup streams its own columns directly from kv_b.
pub const tile_rows = 64;
pub const gated_rows = 32;

pub const header: [:0]const u8 =
    \\#include <metal_tensor>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
;
pub const gated_header = header ++ "\n" ++ @import("msl.zig").absorb.sigmoid_header;

const query =
    \\#pragma clang fp contract(off)
    \\constexpr bool transpose_w = false;
    \\const int R = q_shape[1], K = NOPE, N = LAT;
    \\const bool row_major = threadgroups_per_grid.z == 1 && q_shape[0] > 1;
    \\const int heads = q_shape[0];
    \\const auto xs = q_strides;
    \\const auto x = q;
    \\
;
const value =
    \\#pragma clang fp contract(off)
    \\constexpr bool transpose_w = true;
    \\const int R = u_shape[1], K = LAT, N = VDIM;
    \\constexpr bool row_major = false;
    \\constexpr int heads = 1;
    \\const auto xs = u_strides;
    \\const auto x = u;
    \\
;

const setup =
    \\constexpr int BN = 128, BK = 32;
    \\using B = bfloat16_t;
    \\using B4 = metal::vec<B, 4>;
    \\const int sg = int(simdgroup_index_in_threadgroup);
    \\const int tid = int(thread_index_in_threadgroup);
    \\const int y_group = int(threadgroup_position_in_grid.y);
    \\const int h = row_major ? y_group % heads : int(threadgroup_position_in_grid.z);
    \\const int m0 = (row_major ? y_group / heads : y_group) * M;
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
    \\using Panel = decltype(metal::tensor(panel, metal::extents<int, BK, M>{}));
    \\using DT = metal::tensor<device B, metal::extents<int, 32, 32>, metal::tensor_inline>;
    \\auto acc = op.get_destination_cooperative_tensor<Panel, DT, float>();
    \\#pragma clang loop unroll(full)
    \\for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.f;
    \\const int col = (tid & 7) * 4;
    \\const auto first = x + h * xs[0] + m0 * xs[1];
    \\const bool full_vectors = m0 + M <= R && xs[2] == 1 && (xs[1] & 3) == 0 &&
    \\    (reinterpret_cast<size_t>(first) & 15u) == 0;
    \\for (int k = 0; k < K; k += BK) {
    \\  auto stage = panel + ((k / BK) & 1) * M * BK;
    \\  auto activations = metal::tensor(stage, metal::extents<int, BK, M>{});
    \\  if (full_vectors) {
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < M / 16; ++j) {
    \\      const int r = (tid >> 3) + j * 16;
    \\      const float4 a = *(const device float4*)(first + r * xs[1] + k + col);
    \\      *(threadgroup B4*)(stage + r * BK + col) = B4(a);
    \\    }
    \\  } else {
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < M / 16; ++j) {
    \\      const int r = (tid >> 3) + j * 16;
    \\      float4 a(0.f);
    \\      if (m0 + r < R) {
    \\        const auto p = first + r * xs[1] + (k + col) * xs[2];
    \\        if (xs[2] == 1 && (reinterpret_cast<size_t>(p) & 15u) == 0)
    \\          a = *(const device float4*)p;
    \\        else a = float4(p[0], p[xs[2]], p[2 * xs[2]], p[3 * xs[2]]);
    \\      }
    \\      *(threadgroup B4*)(stage + r * BK + col) = B4(a);
    \\    }
    \\  }
    \\  auto weights = metal::tensor(w + (transpose_w ? k : k * LAT),
    \\      metal::extents<int, 32, 32>{}, metal::array<int, 2>{1, LAT});
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  op.run(activations, weights, acc);
    \\}
    \\
;

const plain =
    \\const int stride = row_major ? heads * N : N;
    \\auto y = out + size_t(h) * (row_major ? 1 : R) * N + size_t(m0) * stride + n;
    \\if (m0 + M <= R) {
    \\  auto tile = metal::tensor(y, metal::extents<int, 32, M>{}, metal::array<int, 2>{1, stride});
    \\  acc.store(tile);
    \\} else {
    \\  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    \\    const auto c = acc.get_multidimensional_index(i);
    \\    if (m0 + c[1] < R) y[c[1] * stride + c[0]] = acc[i];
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

// Materialize FP32 before regrouping by channel. MPP does not promise
// consecutive accumulator indices correspond to adjacent columns.
const gated_store =
    \\auto scratch = reinterpret_cast<threadgroup float*>(panel) + sg * M * 32;
    \\auto tile = metal::tensor(scratch, metal::extents<int, 32, M>{});
    \\acc.store(tile);
    \\simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const size_t hv = size_t(HEADS) * VDIM;
    \\const int col4 = (tid & 7) * 4;
    \\const size_t channel = size_t(h) * VDIM + n + col4;
    \\const bool packed = gate_strides[1] == 1 && (gate_strides[0] & 3) == 0 &&
    \\    (reinterpret_cast<size_t>(gate) & 15u) == 0 && (reinterpret_cast<size_t>(out) & 15u) == 0;
    \\for (int r = (tid & 31) >> 3; r < M && m0 + r < R; r += 4) {
    \\  const size_t gi = (m0 + r) * gate_strides[0] + channel * gate_strides[1];
    \\  const size_t yi = size_t(row0[0] + m0 + r) * hv + channel;
    \\  const float4 a = *(threadgroup float4*)(scratch + r * 32 + col4);
    \\  if (packed) {
    \\    const float4 g = sushi_fc_ld4(gate, gi, TG_DT);
    \\    float4 v;
    \\    for (int j = 0; j < 4; ++j) v[j] = a[j] * hy4_sigmoid(g[j]);
    \\    sushi_fc_st4(out, yi, v, OT_DT);
    \\  } else {
    \\    for (int j = 0; j < 4; ++j) {
    \\      const float g = sushi_fc_ld(gate, gi + j * gate_strides[1], TG_DT);
    \\      sushi_fc_st(out, yi + j, a[j] * hy4_sigmoid(g), OT_DT);
    \\    }
    \\  }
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

// Alternating panels let each publish barrier retire the previous panel.
// Only epilogues that reuse panel storage need a final read barrier.
fn tiled(comptime rows: usize, comptime width: []const u8) []const u8 {
    return @import("std").fmt.comptimePrint("constexpr int M = {d};\n", .{rows}) ++ setup ++
        "constexpr int panel_width = " ++ width ++ ";\n" ++ product;
}

const small = tiled(tile_rows, "2 * BK");
const retire = "threadgroup_barrier(metal::mem_flags::mem_threadgroup);\n";
pub const q: [:0]const u8 = query ++ small ++ plain;
pub const v: [:0]const u8 = value ++ small ++ plain;
pub const gated: [:0]const u8 = value ++ tiled(gated_rows, "2 * BN") ++ retire ++ gated_store;
pub const prepared: [:0]const u8 = value ++ tiled(tile_rows, "BN") ++ retire ++ "auto rounded = panel;\n" ++ gate ++ prepare;
