// 2-barrier, zero-scale-shuffle 8-SG sym_i8 unpack_f16 NAX prefill attention (KT=32, HB=16).
// Separate buffers: ccodes [nc, D] u8 (two's-complement int8), cscales [nc, D/G] half.
// Channel permutation fcol=2*nc0 places every lane's 8 contiguous int8 bytes in ONE single G>=8 group:
//   half4(char4) * half_sc -> half x half K=32 (1-pass half PV, shared K==V registers, 0 t_sc TG, 0 scale shuffles).
// Total TG SRAM: 18,560 B (identical to dsv41_attn_nax_kt32).
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int l = int(threadgroup_position_in_grid.y), h0 = int(threadgroup_position_in_grid.x) * HB;
const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
const int H = q_shape[1];
const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1), nw = c1 - c0 + 1;
constexpr int NT = NSG * 32, TPH = NT / HB, NJ = KT / TPH;
const int DS = D / NSG, QS = DS / 32;
#ifdef SUSHI_METALLIB
constexpr int QS_CAP = 2;
#else
constexpr int QS_CAP = QS;
#endif
const int NG = D / G;
const int d0 = int(sg) * DS;

auto sw = [](int r) { return (r & 1) << 4; };
threadgroup float sp[NSG * HB * KT]; // 16,384 B
threadgroup float pf[HB * KT];       //  2,048 B
threadgroup float cr[HB], rl[HB];    //    128 B

const int hh = int(tid) / TPH, sub = int(tid) % TPH;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float V_SHIFT = 128.0f;
const float sink_val = float(sink[h0 + hh]) * LOG2E;
const bool sink_fin = metal::isfinite(sink_val);
float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
const float scale = scal[0] * LOG2E;

const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
const short fcol = short(nc0 * 2);
const int kd0 = d0 + int(fcol), kd1 = d0 + 32 + int(fcol);

// Load Q once as bfloat (for BF16 sliding window); cast to half for sym_i8 Phase 2.
T qb0[16], qb1[16];
{
  const device T* qp0 = q + (size_t(l) * H + h0 + int(nr0)) * D + kd0;
  const device T* qp1 = q + (size_t(l) * H + h0 + int(nr0) + 8) * D + kd0;
  const auto a00 = *(const device metal::vec<T, 8>*)(qp0);
  const auto a01 = *(const device metal::vec<T, 8>*)(qp1);
  #pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    qb0[j] = a00[j]; qb0[4 + j] = a01[j]; qb0[8 + j] = a00[4 + j]; qb0[12 + j] = a01[4 + j];
  }
  if (QS > 1) {
    const auto a10 = *(const device metal::vec<T, 8>*)(qp0 + 32);
    const auto a11 = *(const device metal::vec<T, 8>*)(qp1 + 32);
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      qb1[j] = a10[j]; qb1[4 + j] = a11[j]; qb1[8 + j] = a10[4 + j]; qb1[12 + j] = a11[4 + j];
    }
  } else {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) qb1[j] = T(0);
  }
}

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, false, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

auto pv_ha_ty = pv_op.template get_left_input_cooperative_tensor<half, half, float>();
auto pv_hb_ty = pv_op.template get_right_input_cooperative_tensor<half, half, float>();
auto of0 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pv_ha_ty)>,
    metal::remove_addrspace_t<decltype(pv_hb_ty)>, float>();
auto of1 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pv_ha_ty)>,
    metal::remove_addrspace_t<decltype(pv_hb_ty)>, float>();
#pragma clang loop unroll(full)
for (int i = 0; i < 16; ++i) { of0[i] = 0.0f; of1[i] = 0.0f; }

// Phase 1: contiguous sliding window [c0, c0 + nw) in native T (BF16)
if (nw > 0) {
  auto qa0 = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
  auto qa1 = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
  auto kb  = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
  auto pa  = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
  auto vb  = pv_op.template get_right_input_cooperative_tensor<half, T, float>();
  auto of_w0 = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa)>,
      metal::remove_addrspace_t<decltype(vb)>, float>();
  auto of_w1 = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa)>,
      metal::remove_addrspace_t<decltype(vb)>, float>();
  #pragma clang loop unroll(full)
  for (int i = 0; i < 16; ++i) { of_w0[i] = 0.0f; of_w1[i] = 0.0f; qa0[i] = qb0[i]; qa1[i] = qb1[i]; }
  const auto z8 = metal::vec<T, 8>(T(0));
  for (int t0 = 0; t0 < nw; t0 += KT) {
    const int rem = nw - t0;
    const uint valid_mask = rem >= KT ? 0xffffffffu : ((1u << uint(rem)) - 1u);
    const int k0 = t0 + int(nr0), k1 = k0 + 8, k2 = k0 + 16, k3 = k0 + 24;
    const auto u00 = k0 < nw ? dsv41_ld8(keys + size_t(c0 + k0) * D + kd0) : z8;
    const auto u01 = k1 < nw ? dsv41_ld8(keys + size_t(c0 + k1) * D + kd0) : z8;
    const auto u02 = k2 < nw ? dsv41_ld8(keys + size_t(c0 + k2) * D + kd0) : z8;
    const auto u03 = k3 < nw ? dsv41_ld8(keys + size_t(c0 + k3) * D + kd0) : z8;
    const auto u10 = (QS > 1 && k0 < nw) ? dsv41_ld8(keys + size_t(c0 + k0) * D + kd1) : z8;
    const auto u11 = (QS > 1 && k1 < nw) ? dsv41_ld8(keys + size_t(c0 + k1) * D + kd1) : z8;
    const auto u12 = (QS > 1 && k2 < nw) ? dsv41_ld8(keys + size_t(c0 + k2) * D + kd1) : z8;
    const auto u13 = (QS > 1 && k3 < nw) ? dsv41_ld8(keys + size_t(c0 + k3) * D + kd1) : z8;
    auto s_ct = qk_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qa0)>,
        metal::remove_addrspace_t<decltype(kb)>, float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) s_ct[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      kb[j] = u00[j]; kb[4 + j] = u01[j]; kb[8 + j] = u02[j]; kb[12 + j] = u03[j];
      kb[16 + j] = u00[4 + j]; kb[20 + j] = u01[4 + j]; kb[24 + j] = u02[4 + j]; kb[28 + j] = u03[4 + j];
    }
    qk_op.run(qa0, kb, s_ct);
    if (QS > 1) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        kb[j] = u10[j]; kb[4 + j] = u11[j]; kb[8 + j] = u12[j]; kb[12 + j] = u13[j];
        kb[16 + j] = u10[4 + j]; kb[20 + j] = u11[4 + j]; kb[24 + j] = u12[4 + j]; kb[28 + j] = u13[4 + j];
      }
      qk_op.run(qa1, kb, s_ct);
    }
    *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0)) * KT + (int(nc0) ^ sw(int(nr0)))) = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]);
    *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0) + 8) * KT + (int(nc0) ^ sw(int(nr0)))) = float4(s_ct[4], s_ct[5], s_ct[6], s_ct[7]);
    *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0)) * KT + ((16 + int(nc0)) ^ sw(int(nr0)))) = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]);
    *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0) + 8) * KT + ((16 + int(nc0)) ^ sw(int(nr0)))) = float4(s_ct[12], s_ct[13], s_ct[14], s_ct[15]);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float sv[NJ], tmax = -INFINITY;
    #pragma clang loop unroll(full)
    for (int jj = 0; jj < NJ; ++jj) {
      const int j = sub + jj * TPH;
      float v = -INFINITY;
      if (((valid_mask >> j) & 1u) != 0u) {
        float a_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int g = 0; g < NSG; ++g) a_sum += sp[(g * HB + hh) * KT + (j ^ sw(hh))];
        v = a_sum * scale;
        if (!metal::isfinite(v)) v = -INFINITY;
      }
      sv[jj] = v; tmax = metal::max(tmax, v);
    }
    for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
    const float mn = metal::max(m, tmax);
    const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
    float psum = 0.0f;
    #pragma clang loop unroll(full)
    for (int jj = 0; jj < NJ; ++jj) {
      const int j = sub + jj * TPH;
      const float p = (sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
      psum += p;
      pf[hh * KT + (j ^ sw(hh))] = p;
    }
    for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
    lsum = lsum * corr + psum; m = mn;
    if (sub == 0) cr[hh] = corr;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8];
    if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
      #pragma clang loop unroll(full)
      for (int h = 0; h < 2; ++h)
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          of_w0[8 * h + j] *= cr0; of_w0[8 * h + 4 + j] *= cr1;
          if (QS > 1) { of_w1[8 * h + j] *= cr0; of_w1[8 * h + 4 + j] *= cr1; }
        }
    }
    const float4 p00 = *(const threadgroup float4*)(pf + int(nr0) * KT + (int(nc0) ^ sw(int(nr0))));
    const float4 p01 = *(const threadgroup float4*)(pf + (int(nr0) + 8) * KT + (int(nc0) ^ sw(int(nr0))));
    const float4 p10 = *(const threadgroup float4*)(pf + int(nr0) * KT + ((16 + int(nc0)) ^ sw(int(nr0))));
    const float4 p11 = *(const threadgroup float4*)(pf + (int(nr0) + 8) * KT + ((16 + int(nc0)) ^ sw(int(nr0))));
    const half4 h00 = half4(p00 * V_SHIFT), h01 = half4(p01 * V_SHIFT), h10 = half4(p10 * V_SHIFT), h11 = half4(p11 * V_SHIFT);
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) { pa[j] = h00[j]; pa[4 + j] = h01[j]; pa[8 + j] = h10[j]; pa[12 + j] = h11[j]; }
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      vb[0 + j] = u00[j]; vb[8 + j] = u00[4 + j]; vb[4 + j] = u01[j]; vb[12 + j] = u01[4 + j];
      vb[16 + j] = u02[j]; vb[24 + j] = u02[4 + j]; vb[20 + j] = u03[j]; vb[28 + j] = u03[4 + j];
    }
    pv_op.run(pa, vb, of_w0);
    if (QS > 1) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        vb[0 + j] = u10[j]; vb[8 + j] = u10[4 + j]; vb[4 + j] = u11[j]; vb[12 + j] = u11[4 + j];
        vb[16 + j] = u12[j]; vb[24 + j] = u12[4 + j]; vb[20 + j] = u13[j]; vb[28 + j] = u13[4 + j];
      }
      pv_op.run(pa, vb, of_w1);
    }
  }
  #pragma clang loop unroll(full)
  for (int i = 0; i < 16; ++i) { of0[i] = of_w0[i]; of1[i] = of_w1[i]; }
}

// Phase 2: selected compressed sym_i8 rows [0, K) via unpack_f16 (ZERO t_sc, ZERO scale shuffles!)
if (K > 0 && nc > 0) {
  auto qa0 = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
  auto qa1 = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
  auto kb  = qk_op.template get_right_input_cooperative_tensor<half, half, float>();
  auto pa  = pv_op.template get_left_input_cooperative_tensor<half, half, float>();
  auto vb  = pv_op.template get_right_input_cooperative_tensor<half, half, float>();
  // QSAFE: compute per-head max across all D (4 lanes/row x NSG simdgroups) in sp[0..NSG*HB-1]
  // before casting BF16 queries to half, folding qscale back into Phase-2 logits only.
  float qmax0 = 0.0f, qmax1 = 0.0f;
  #pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    const float v0a = float(qb0[j]), v0b = float(qb0[8 + j]);
    const float v1a = float(qb0[4 + j]), v1b = float(qb0[12 + j]);
    if (metal::isfinite(v0a)) qmax0 = metal::max(qmax0, metal::fabs(v0a));
    if (metal::isfinite(v0b)) qmax0 = metal::max(qmax0, metal::fabs(v0b));
    if (metal::isfinite(v1a)) qmax1 = metal::max(qmax1, metal::fabs(v1a));
    if (metal::isfinite(v1b)) qmax1 = metal::max(qmax1, metal::fabs(v1b));
    if (QS > 1) {
      const float w0a = float(qb1[j]), w0b = float(qb1[8 + j]);
      const float w1a = float(qb1[4 + j]), w1b = float(qb1[12 + j]);
      if (metal::isfinite(w0a)) qmax0 = metal::max(qmax0, metal::fabs(w0a));
      if (metal::isfinite(w0b)) qmax0 = metal::max(qmax0, metal::fabs(w0b));
      if (metal::isfinite(w1a)) qmax1 = metal::max(qmax1, metal::fabs(w1a));
      if (metal::isfinite(w1b)) qmax1 = metal::max(qmax1, metal::fabs(w1b));
    }
  }
  qmax0 = metal::max(qmax0, metal::simd_shuffle_xor(qmax0, ushort(1)));
  qmax0 = metal::max(qmax0, metal::simd_shuffle_xor(qmax0, ushort(8)));
  qmax1 = metal::max(qmax1, metal::simd_shuffle_xor(qmax1, ushort(1)));
  qmax1 = metal::max(qmax1, metal::simd_shuffle_xor(qmax1, ushort(8)));
  if (nc0 == 0) {
    sp[int(sg) * HB + int(nr0)] = qmax0;
    sp[int(sg) * HB + int(nr0) + 8] = qmax1;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float mh0 = 0.0f, mh1 = 0.0f, mhh = 0.0f;
  #pragma clang loop unroll(full)
  for (int g = 0; g < NSG; ++g) {
    mh0 = metal::max(mh0, sp[g * HB + int(nr0)]);
    mh1 = metal::max(mh1, sp[g * HB + int(nr0) + 8]);
    mhh = metal::max(mhh, sp[g * HB + hh]);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const float inv_qs0 = 1.0f / metal::max(1.0f, mh0 * (1.0f / 16384.0f));
  const float inv_qs1 = 1.0f / metal::max(1.0f, mh1 * (1.0f / 16384.0f));
  const float scale_p2 = scale * metal::max(1.0f, mhh * (1.0f / 16384.0f));
  #pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    qa0[j] = half(float(qb0[j]) * inv_qs0);
    qa0[4 + j] = half(float(qb0[4 + j]) * inv_qs1);
    qa0[8 + j] = half(float(qb0[8 + j]) * inv_qs0);
    qa0[12 + j] = half(float(qb0[12 + j]) * inv_qs1);
    qa1[j] = half(float(qb1[j]) * inv_qs0);
    qa1[4 + j] = half(float(qb1[4 + j]) * inv_qs1);
    qa1[8 + j] = half(float(qb1[8 + j]) * inv_qs0);
    qa1[12 + j] = half(float(qb1[12 + j]) * inv_qs1);
  }
  const int g0 = kd0 / G;
  const int g1 = kd1 / G;
  const device int* id_row = topk + size_t(l) * K;
  const auto z8h = metal::vec<half, 8>(half(0));
  for (int t0 = 0; t0 < K; t0 += KT) {
    const int tk_idx = t0 + int(lane);
    int cid = -1;
    if (tk_idx < K) {
      const int c = id_row[tk_idx];
      if (c >= 0 && c < nc) cid = c;
    }
    const uint valid_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(cid >= 0)));
    if (valid_mask == 0u) continue;
    const int r0 = metal::simd_shuffle(cid, ushort(nr0));
    const int r1 = metal::simd_shuffle(cid, ushort(nr0 + 8));
    const int r2 = metal::simd_shuffle(cid, ushort(nr0 + 16));
    const int r3 = metal::simd_shuffle(cid, ushort(nr0 + 24));
    auto ld_h = [&](int r, int kd, int g) -> metal::vec<half, 8> {
      if (r < 0) return z8h;
      const half sc = cscales[size_t(r) * NG + g];
      const uint2 raw = *reinterpret_cast<const device uint2*>(ccodes + size_t(r) * D + kd);
      const half4 x0 = half4(as_type<char4>(raw.x)) * sc;
      const half4 x1 = half4(as_type<char4>(raw.y)) * sc;
      return metal::vec<half, 8>(x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]);
    };
    const auto u00 = ld_h(r0, kd0, g0), u01 = ld_h(r1, kd0, g0), u02 = ld_h(r2, kd0, g0), u03 = ld_h(r3, kd0, g0);
    const auto u10 = (QS > 1) ? ld_h(r0, kd1, g1) : z8h;
    const auto u11 = (QS > 1) ? ld_h(r1, kd1, g1) : z8h;
    const auto u12 = (QS > 1) ? ld_h(r2, kd1, g1) : z8h;
    const auto u13 = (QS > 1) ? ld_h(r3, kd1, g1) : z8h;

    auto s_ct = qk_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qa0)>,
        metal::remove_addrspace_t<decltype(kb)>, float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) s_ct[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      kb[j] = u00[j]; kb[4 + j] = u01[j]; kb[8 + j] = u02[j]; kb[12 + j] = u03[j];
      kb[16 + j] = u00[4 + j]; kb[20 + j] = u01[4 + j]; kb[24 + j] = u02[4 + j]; kb[28 + j] = u03[4 + j];
    }
    qk_op.run(qa0, kb, s_ct);
    if (QS > 1) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        kb[j] = u10[j]; kb[4 + j] = u11[j]; kb[8 + j] = u12[j]; kb[12 + j] = u13[j];
        kb[16 + j] = u10[4 + j]; kb[20 + j] = u11[4 + j]; kb[24 + j] = u12[4 + j]; kb[28 + j] = u13[4 + j];
      }
      qk_op.run(qa1, kb, s_ct);
    }
    *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0)) * KT + (int(nc0) ^ sw(int(nr0)))) = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]);
    *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0) + 8) * KT + (int(nc0) ^ sw(int(nr0)))) = float4(s_ct[4], s_ct[5], s_ct[6], s_ct[7]);
    *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0)) * KT + ((16 + int(nc0)) ^ sw(int(nr0)))) = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]);
    *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0) + 8) * KT + ((16 + int(nc0)) ^ sw(int(nr0)))) = float4(s_ct[12], s_ct[13], s_ct[14], s_ct[15]);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float sv[NJ], tmax = -INFINITY;
    #pragma clang loop unroll(full)
    for (int jj = 0; jj < NJ; ++jj) {
      const int j = sub + jj * TPH;
      float v = -INFINITY;
      if (((valid_mask >> j) & 1u) != 0u) {
        float a_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int g = 0; g < NSG; ++g) a_sum += sp[(g * HB + hh) * KT + (j ^ sw(hh))];
        v = a_sum * scale_p2;
        if (!metal::isfinite(v)) v = -INFINITY;
      }
      sv[jj] = v; tmax = metal::max(tmax, v);
    }
    for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
    const float mn = metal::max(m, tmax);
    const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
    float psum = 0.0f;
    #pragma clang loop unroll(full)
    for (int jj = 0; jj < NJ; ++jj) {
      const int j = sub + jj * TPH;
      const float p = (sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
      psum += p;
      pf[hh * KT + (j ^ sw(hh))] = p;
    }
    for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
    lsum = lsum * corr + psum; m = mn;
    if (sub == 0) cr[hh] = corr;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8];
    if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
      #pragma clang loop unroll(full)
      for (int h = 0; h < 2; ++h)
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          of0[8 * h + j] *= cr0; of0[8 * h + 4 + j] *= cr1;
          if (QS > 1) { of1[8 * h + j] *= cr0; of1[8 * h + 4 + j] *= cr1; }
        }
    }
    const float4 p00 = *(const threadgroup float4*)(pf + int(nr0) * KT + (int(nc0) ^ sw(int(nr0))));
    const float4 p01 = *(const threadgroup float4*)(pf + (int(nr0) + 8) * KT + (int(nc0) ^ sw(int(nr0))));
    const float4 p10 = *(const threadgroup float4*)(pf + int(nr0) * KT + ((16 + int(nc0)) ^ sw(int(nr0))));
    const float4 p11 = *(const threadgroup float4*)(pf + (int(nr0) + 8) * KT + ((16 + int(nc0)) ^ sw(int(nr0))));
    const half4 h00 = half4(p00 * V_SHIFT), h01 = half4(p01 * V_SHIFT), h10 = half4(p10 * V_SHIFT), h11 = half4(p11 * V_SHIFT);
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) { pa[j] = h00[j]; pa[4 + j] = h01[j]; pa[8 + j] = h10[j]; pa[12 + j] = h11[j]; }
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      vb[0 + j] = u00[j]; vb[8 + j] = u00[4 + j]; vb[4 + j] = u01[j]; vb[12 + j] = u01[4 + j];
      vb[16 + j] = u02[j]; vb[24 + j] = u02[4 + j]; vb[20 + j] = u03[j]; vb[28 + j] = u03[4 + j];
    }
    pv_op.run(pa, vb, of0);
    if (QS > 1) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        vb[0 + j] = u10[j]; vb[8 + j] = u10[4 + j]; vb[4 + j] = u11[j]; vb[12 + j] = u11[4 + j];
        vb[16 + j] = u12[j]; vb[24 + j] = u12[4 + j]; vb[20 + j] = u13[j]; vb[28 + j] = u13[4 + j];
      }
      pv_op.run(pa, vb, of1);
    }
  }
}

if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / (lsum * V_SHIFT)) : 0.0f;
if (EPI && RD > 0 && int(tid) < RD / 2) {
  #pragma clang fp contract(off)
  const float theta = float(meta[4] + l) * freqs[tid];
  sp[tid] = metal::precise::cos(theta);
  sp[256 + tid] = -metal::precise::sin(theta);
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (EPI) {
  const bool sg_rope = (RD > 0) && (d0 + DS > D - RD);
  const int out_stride = meta[5], out_off = meta[6] + l;
  auto emit_epi = [&](int ks, const thread auto& acc) {
    #pragma clang loop unroll(full)
    for (int hs = 0; hs < 2; ++hs) {
      const int row = int(nr0) + hs * 8;
      const float inv = rl[row];
      const int head = h0 + row;
      float v[8];
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        v[j] = float(OT(acc[hs * 4 + j] * inv));
        v[4 + j] = float(OT(acc[8 + hs * 4 + j] * inv));
      }
      if (sg_rope) {
        #pragma clang fp contract(off)
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
          const int c = d0 + ks * 32 + int(fcol) + p * 2;
          if (c >= D - RD) {
            const float x1 = v[p * 2], x2 = v[p * 2 + 1];
            const int rp = (c - (D - RD)) / 2;
            const float cs = sp[rp], sn = sp[256 + rp];
            v[p * 2] = float(OT(x1 * cs - x2 * sn));
            v[p * 2 + 1] = float(OT(x1 * sn + x2 * cs));
          }
        }
      }
      metal::vec<OT, 4> b0, b1;
      if (QAT) {
        float amax = 0.0f;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) amax = metal::max(amax, metal::abs(v[j]));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
        float sc, inv_sc;
        dsv41_qat_scale0_pair(amax, sc, inv_sc);
        b0 = dsv41_qat_round0_vec4<OT>(float4(v[0], v[1], v[2], v[3]), sc, inv_sc);
        b1 = dsv41_qat_round0_vec4<OT>(float4(v[4], v[5], v[6], v[7]), sc, inv_sc);
      } else {
        b0 = metal::vec<OT, 4>(OT(v[0]), OT(v[1]), OT(v[2]), OT(v[3]));
        b1 = metal::vec<OT, 4>(OT(v[4]), OT(v[5]), OT(v[6]), OT(v[7]));
      }
      const int flat = head * D + d0 + ks * 32 + int(fcol);
      const int rem = flat % GIN;
      if ((GIN & 7) == 0 && (rem & 7) == 0 && rem + 8 <= GIN) {
        device OT* dst = out + (size_t(flat / GIN) * out_stride + out_off) * GIN + rem;
        *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>(b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]);
      } else {
        const int flat1 = flat + 4;
        device OT* dst0 = out + (size_t(flat / GIN) * out_stride + out_off) * GIN + rem;
        device OT* dst1 = out + (size_t(flat1 / GIN) * out_stride + out_off) * GIN + flat1 % GIN;
        *(device metal::vec<OT, 4>*)dst0 = b0;
        *(device metal::vec<OT, 4>*)dst1 = b1;
      }
    }
  };
  emit_epi(0, of0);
  if (QS > 1) emit_epi(1, of1);
} else {
  auto emit_plain = [&](int ks, const thread auto& acc) {
    #pragma clang loop unroll(full)
    for (int hs = 0; hs < 2; ++hs) {
      const int row = int(nr0) + hs * 8;
      const float inv = rl[row];
      const int head = h0 + row;
      device OT* dst = out + (size_t(l) * H + head) * D + d0 + ks * 32 + int(fcol);
      *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>(
        OT(acc[hs * 4 + 0] * inv), OT(acc[hs * 4 + 1] * inv),
        OT(acc[hs * 4 + 2] * inv), OT(acc[hs * 4 + 3] * inv),
        OT(acc[8 + hs * 4 + 0] * inv), OT(acc[8 + hs * 4 + 1] * inv),
        OT(acc[8 + hs * 4 + 2] * inv), OT(acc[8 + hs * 4 + 3] * inv));
    }
  };
  emit_plain(0, of0);
  if (QS > 1) emit_plain(1, of1);
}
