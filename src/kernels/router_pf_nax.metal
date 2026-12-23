// Unified Metal 4 NAX prefill router:
//   logits[L, E] (float32) = x[L, D] (T) * w[E, D]^T (T), T in {bfloat, half}, D % 8 == 0.
// 4 simdgroups (128 threads) tile BM=64 x BN=64 outputs (32x32 per SG) over BK=64 K-steps via
// matmul2d(32, 32, 64, false, true, false, multiply_accumulate) (exact T*T -> FP32 accumulation).
// Path 1 streams both x and w directly from device tensors (zero TG staging, zero K barriers).
// Path 2 stages only zero-padded x in 8 KiB TG and streams w directly, preserving identical BK=64
// K-reduction order so every row is bit-exact across chunk widths.
// Path 3 handles expert tails (E % 64), K tails (D % 64), or unaligned w via KT=32 dual 64x32 TG panels.
constexpr int BM = 64, BN = 64, BK = 64;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int e0 = int(threadgroup_position_in_grid.x) * BN;
const int l0 = int(threadgroup_position_in_grid.y) * BM;
const int L = x_shape[0], D = x_shape[1], E = w_shape[0];
const int sg_m = int(sg >> 1), sg_n = int(sg & 1);
const bool x_aligned16 = ((reinterpret_cast<size_t>(x) & 15u) == 0u);
const bool w_aligned16 = ((reinterpret_cast<size_t>(w) & 15u) == 0u);
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, BK, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
if (l0 <= L - BM && e0 <= E - BN && (E & 3) == 0 && (D & (BK - 1)) == 0 && x_aligned16 && w_aligned16) {
  auto dev_x = (device T*)(x + size_t(l0 + sg_m * 32) * D);
  auto dev_w = (device T*)(w + size_t(e0 + sg_n * 32) * D);
  using DT = metal::tensor<device T, metal::extents<int, BK, 32>, metal::tensor_inline>;
  auto acc = op.template get_destination_cooperative_tensor<DT, DT, float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  for (uint k = 0; k < uint(D); k += BK) {
    auto sa = metal::tensor(dev_x + k, metal::extents<int, BK, 32>{}, metal::array<int, 2>{1, D});
    auto sb = metal::tensor(dev_w + k, metal::extents<int, BK, 32>{}, metal::array<int, 2>{1, D});
    op.run(sa, sb, acc);
  }
  auto dev_out = metal::tensor(
      logits + size_t(l0 + sg_m * 32) * E + e0 + sg_n * 32,
      metal::extents<int, 32, 32>{}, metal::array<int, 2>{1, E});
  acc.store(dev_out);
  return;
}
auto store_edge = [](thread auto& tile, device float* out, int row, int col, int rows, int cols) {
  for (ushort i = 0; i < tile.get_capacity(); ++i) {
    if (!tile.is_valid_element(i)) continue;
    const auto c = tile.get_multidimensional_index(i);
    const int r = row + c[1], e = col + c[0];
    if (r < rows && e < cols) out[size_t(r) * cols + e] = tile[i];
  }
};
alignas(16) threadgroup T ta[BM * BK];
if (e0 <= E - BN && (D & (BK - 1)) == 0 && w_aligned16) {
  auto sa = metal::tensor(ta + sg_m * 32 * BK, metal::extents<int, BK, 32>{});
  auto dev_w = (device T*)(w + size_t(e0 + sg_n * 32) * D);
  using DT = metal::tensor<device T, metal::extents<int, BK, 32>, metal::tensor_inline>;
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sa)>, DT, float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  const int col = int(tid & 7) * 8;
  for (uint k = 0; k < uint(D); k += BK) {
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < 4; ++rr) {
      const int r = int(tid >> 3) + rr * 16;
      const size_t xo = size_t(l0 + r) * D + k + col;
      *(threadgroup uint4*)(ta + r * BK + col) =
          (l0 + r < L) ? (x_aligned16 ? rpf_ld_u4_aligned(x + xo) : rpf_ld_u4_scalar(x + xo)) : uint4(0u);
    }
    auto sb = metal::tensor(dev_w + k, metal::extents<int, BK, 32>{}, metal::array<int, 2>{1, D});
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    op.run(sa, sb, acc);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
  store_edge(acc, logits, l0 + sg_m * 32, e0 + sg_n * 32, L, E);
  return;
}
constexpr int KT = 32;
constexpr auto edge_desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, KT, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<edge_desc, metal::execution_simdgroup> edge;
threadgroup T* tb = ta + BM * KT;
auto sa = metal::tensor(ta + sg_m * 32 * KT, metal::extents<int, KT, 32>{});
auto sb = metal::tensor(tb + sg_n * 32 * KT, metal::extents<int, KT, 32>{});
auto acc = edge.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sa)>, metal::remove_addrspace_t<decltype(sb)>, float>();
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
const int row_l = int(tid >> 2);
const int col_v = int(tid & 3) * 8;
for (uint k = 0; k < uint(D); k += KT) {
  const uint gc = k + uint(col_v);
  #pragma clang loop unroll(full)
  for (int rr = 0; rr < 2; ++rr) {
    const int r = row_l + rr * 32;
    const int gr = l0 + r, ge = e0 + r;
    const size_t xo = size_t(gr) * D + gc;
    const size_t wo = size_t(ge) * D + gc;
    *(threadgroup uint4*)(ta + r * KT + col_v) =
        (gr < L && gc < uint(D)) ? (x_aligned16 ? rpf_ld_u4_aligned(x + xo) : rpf_ld_u4_scalar(x + xo)) : uint4(0u);
    *(threadgroup uint4*)(tb + r * KT + col_v) =
        (ge < E && gc < uint(D)) ? (w_aligned16 ? rpf_ld_u4_aligned(w + wo) : rpf_ld_u4_scalar(w + wo)) : uint4(0u);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  edge.run(sa, sb, acc);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
store_edge(acc, logits, l0 + sg_m * 32, e0 + sg_n * 32, L, E);
