// NVFP4 (MODE == 2: E2M1 x E4M3 -> half bit-exact) 1-pass half x half NAX prefill attention (HB=16, NSG=8, KT=32).
// - 4-slice symmetric 2-phase `sp` reduction (`SP_STRIDE=36`, 9,216 B) + `pf_h` (`PF_STRIDE=40`, 1,280 B) + `cr` (64 B):
//   total TG SRAM = 10,560 B (<= 10.7 KiB -> 3 TG / 32 KiB slice on Apple10, down from 17,472 B 1 TG/slice cliff).
// - Zero bank conflicts (`MaxWay = 1w`): `SP_STRIDE=36` gives optimal 4-way 16B `float4` stores/RMW and 1-way 32-lane
//   softmax reads; `PF_STRIDE=40` gives optimal 2-way 8B `half4` loads; no `sv_sp` 16-way scratch accesses.
// - Full-warp 32-lane softmax (2 heads per SG using hardware `simd_max`/`simd_sum`) cuts in-loop shuffles 20 -> 4.
// - Split window-loop loads (`u00..u03` / `u10..u13` not held live across QK/softmax/PV) cut peak EstRegs ~129 -> ~91.
if (MODE == 2) {
#define DSV41_U16_UNROLL _Pragma("clang loop unroll(full)")
#define DSV41_U16_SOFTMAX_STEP(H_IDX, M_VAR, LSUM_VAR, SCALE_VAR, VALID_BIT) do { \
  float v = -INFINITY; \
  if (VALID_BIT) { \
    float a_sum = 0.0f; \
    DSV41_U16_UNROLL \
    for (int g = 0; g < NSG / 2; ++g) a_sum += sp[(g * HB + (H_IDX)) * SP_STRIDE + int(lane)]; \
    v = a_sum * (SCALE_VAR); \
    if (!metal::isfinite(v)) v = -INFINITY; \
  } \
  const float tmax = metal::simd_max(v); \
  const float mn = metal::max((M_VAR), tmax); \
  const float corr = ((M_VAR) > -INFINITY) ? metal::exp2((M_VAR) - mn) : 0.0f; \
  const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f; \
  pf_h[(H_IDX) * PF_STRIDE + int(lane)] = half(p * DSV41_V_SHIFT); \
  const float psum = metal::simd_sum(p); \
  (LSUM_VAR) = (LSUM_VAR) * corr + psum; \
  (M_VAR) = mn; \
  if (lane == 0u) cr[(H_IDX)] = corr; \
} while (0)
#define DSV41_U16_SOFTMAX(S_CT, VALID_MASK) do { \
  { \
    const int s_half = int(sg) & 3; \
    const int upper = int(sg) >> 2; \
    threadgroup float* sp_p0 = sp + (s_half * HB + upper * 8 + int(nr0)) * SP_STRIDE + int(nc0); \
    threadgroup float* sp_p1 = sp + (s_half * HB + (1 - upper) * 8 + int(nr0)) * SP_STRIDE + int(nc0); \
    *(threadgroup float4*)(sp_p0) = \
      upper ? float4((S_CT)[4], (S_CT)[5], (S_CT)[6], (S_CT)[7]) : float4((S_CT)[0], (S_CT)[1], (S_CT)[2], (S_CT)[3]); \
    *(threadgroup float4*)(sp_p0 + 16) = \
      upper ? float4((S_CT)[12], (S_CT)[13], (S_CT)[14], (S_CT)[15]) : float4((S_CT)[8], (S_CT)[9], (S_CT)[10], (S_CT)[11]); \
    threadgroup_barrier(metal::mem_flags::mem_threadgroup); \
    *(threadgroup float4*)(sp_p1) += \
      upper ? float4((S_CT)[0], (S_CT)[1], (S_CT)[2], (S_CT)[3]) : float4((S_CT)[4], (S_CT)[5], (S_CT)[6], (S_CT)[7]); \
    *(threadgroup float4*)(sp_p1 + 16) += \
      upper ? float4((S_CT)[8], (S_CT)[9], (S_CT)[10], (S_CT)[11]) : float4((S_CT)[12], (S_CT)[13], (S_CT)[14], (S_CT)[15]); \
  } \
  threadgroup_barrier(metal::mem_flags::mem_threadgroup); \
  const bool vbit = (((VALID_MASK) >> int(lane)) & 1u) != 0u; \
  DSV41_U16_SOFTMAX_STEP(h0_sg, m0, lsum0, scale_h0, vbit); \
  DSV41_U16_SOFTMAX_STEP(h1_sg, m1, lsum1, scale_h1, vbit); \
  threadgroup_barrier(metal::mem_flags::mem_threadgroup); \
  const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8]; \
  if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) { \
    DSV41_U16_UNROLL \
    for (int h = 0; h < 2; ++h) { \
      DSV41_U16_UNROLL \
      for (int j = 0; j < 4; ++j) { \
        of0[8 * h + j] *= cr0; of0[8 * h + 4 + j] *= cr1; \
        if (QS > 1) { of1[8 * h + j] *= cr0; of1[8 * h + 4 + j] *= cr1; } \
      } \
    } \
  } \
  const half4 h00 = *(const threadgroup half4*)(pf_h + int(nr0) * PF_STRIDE + int(nc0)); \
  const half4 h01 = *(const threadgroup half4*)(pf_h + (int(nr0) + 8) * PF_STRIDE + int(nc0)); \
  const half4 h10 = *(const threadgroup half4*)(pf_h + int(nr0) * PF_STRIDE + 16 + int(nc0)); \
  const half4 h11 = *(const threadgroup half4*)(pf_h + (int(nr0) + 8) * PF_STRIDE + 16 + int(nc0)); \
  DSV41_U16_UNROLL \
  for (int j = 0; j < 4; ++j) { \
    pa[j] = h00[j]; pa[4 + j] = h01[j]; pa[8 + j] = h10[j]; pa[12 + j] = h11[j]; \
  } \
} while (0)
  const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
  const ushort lane = thread_index_in_simdgroup;
  const int l = int(threadgroup_position_in_grid.y), h0 = int(threadgroup_position_in_grid.x) * HB;
  const int H = q_shape[1];
  const int DS = D / NSG, QS = DS / 32;
  const int d0 = int(sg) * DS;
  const int h0_sg = int(sg) * 2, h1_sg = h0_sg + 1;
  const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
  const short fcol = short(nc0 * 2);
  constexpr int SP_STRIDE = 36;
  constexpr int PF_STRIDE = 40;
  static_assert(NSG == 8 && HB == 16 && KT == 32, "unexpected FP4 KT32 tile");
  alignas(16) threadgroup float sp[(NSG / 2) * HB * SP_STRIDE];
  threadgroup float cr[HB];
  alignas(8) threadgroup half pf_h[HB * PF_STRIDE];
  constexpr float LOG2E = 1.4426950408889634f;
  constexpr float DSV41_V_SHIFT = 128.0f;
  const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
  const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1);
  const int nw = (window > 0 && c1 >= c0) ? (c1 - c0 + 1) : 0;
  const int pos = meta[4] + l;
  const float sv0 = float(sink[h0 + h0_sg]) * LOG2E;
  const bool sf0 = metal::isfinite(sv0);
  float m0 = sf0 ? sv0 : -INFINITY, lsum0 = sf0 ? 1.0f : 0.0f;
  const float sv1 = float(sink[h0 + h1_sg]) * LOG2E;
  const bool sf1 = metal::isfinite(sv1);
  float m1 = sf1 ? sv1 : -INFINITY, lsum1 = sf1 ? 1.0f : 0.0f;
  float scale_h0 = scal[0] * LOG2E;
  float scale_h1 = scale_h0;
  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
  auto qa0 = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
  auto qa1 = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
  auto kb = qk_op.template get_right_input_cooperative_tensor<half, half, float>();
  using qa_t = metal::remove_addrspace_t<decltype(qa0)>;
  using kb_t = metal::remove_addrspace_t<decltype(kb)>;
  {
    const auto zq8 = metal::vec<T, 8>(T(0));
    const device T* qp0 = q + (size_t(l) * H + h0 + int(nr0)) * D + d0 + int(fcol);
    const device T* qp1 = q + (size_t(l) * H + h0 + int(nr0) + 8) * D + d0 + int(fcol);
    const auto a00 = dsv41_ld8(qp0), a01 = dsv41_ld8(qp1);
    const auto a10 = (QS > 1) ? dsv41_ld8(qp0 + 32) : zq8;
    const auto a11 = (QS > 1) ? dsv41_ld8(qp1 + 32) : zq8;
    float qm0 = 0.0f, qm1 = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
      qm0 = metal::max(qm0, metal::abs(float(a00[j])));
      qm1 = metal::max(qm1, metal::abs(float(a01[j])));
      if (QS > 1) {
        qm0 = metal::max(qm0, metal::abs(float(a10[j])));
        qm1 = metal::max(qm1, metal::abs(float(a11[j])));
      }
    }
    qm0 = metal::max(qm0, metal::simd_shuffle_xor(qm0, ushort(1)));
    qm0 = metal::max(qm0, metal::simd_shuffle_xor(qm0, ushort(8)));
    qm1 = metal::max(qm1, metal::simd_shuffle_xor(qm1, ushort(1)));
    qm1 = metal::max(qm1, metal::simd_shuffle_xor(qm1, ushort(8)));
    if (nc0 == 0) {
      sp[int(sg) * 16 + int(nr0)] = qm0;
      sp[int(sg) * 16 + int(nr0) + 8] = qm1;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid < 16u) {
      float mx = 0.0f;
      #pragma clang loop unroll(full)
      for (int g = 0; g < NSG; ++g) mx = metal::max(mx, sp[g * 16 + int(tid)]);
      const bool ov = (mx > 16384.0f) && metal::isfinite(mx);
      sp[128 + int(tid)] = ov ? (16384.0f / mx) : 1.0f;
      sp[144 + int(tid)] = ov ? (mx / 16384.0f) : 1.0f;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const float qs0 = sp[128 + int(nr0)], qs1 = sp[128 + int(nr0) + 8];
    const float base_sc = scal[0] * LOG2E;
    scale_h0 = base_sc * sp[144 + h0_sg];
    scale_h1 = base_sc * sp[144 + h1_sg];
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      qa0[j] = half(float(a00[j]) * qs0); qa0[4 + j] = half(float(a01[j]) * qs1);
      qa0[8 + j] = half(float(a00[4 + j]) * qs0); qa0[12 + j] = half(float(a01[4 + j]) * qs1);
      if (QS > 1) {
        qa1[j] = half(float(a10[j]) * qs0); qa1[4 + j] = half(float(a11[j]) * qs1);
        qa1[8 + j] = half(float(a10[4 + j]) * qs0); qa1[12 + j] = half(float(a11[4 + j]) * qs1);
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
  auto pa = pv_op.template get_left_input_cooperative_tensor<half, half, float>();
  auto vb = pv_op.template get_right_input_cooperative_tensor<half, half, float>();
  auto of0 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
  auto of1 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
  #pragma clang loop unroll(full)
  for (int i = 0; i < 16; ++i) { of0[i] = 0.0f; if (QS > 1) of1[i] = 0.0f; }
  const int kd0 = d0 + int(fcol), kd1 = d0 + 32 + int(fcol);
  const uint g0 = uint(kd0) / uint(G);
  if (nw > 0) {
    const auto z8 = metal::vec<T, 8>(T(0));
    for (int t0 = 0; t0 < nw; t0 += 32) {
      const int rem = nw - t0;
      const uint valid_mask = rem >= 32 ? 0xffffffffu : ((1u << uint(rem)) - 1u);
      const int k0 = t0 + int(nr0), k1 = k0 + 8, k2 = k0 + 16, k3 = k0 + 24;
      const size_t ro0 = (k0 < nw) ? size_t(c0 + k0) * D : 0u;
      const size_t ro1 = (k1 < nw) ? size_t(c0 + k1) * D : 0u;
      const size_t ro2 = (k2 < nw) ? size_t(c0 + k2) * D : 0u;
      const size_t ro3 = (k3 < nw) ? size_t(c0 + k3) * D : 0u;
      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      #pragma clang loop unroll(full)
      for (int i = 0; i < 16; ++i) s_ct[i] = 0.0f;
      float ks0 = 1.0f, inv_ks0 = 1.0f;
      bool k_ov0 = false;
      {
        const auto u00 = k0 < nw ? dsv41_ld8(keys + ro0 + kd0) : z8;
        const auto u01 = k1 < nw ? dsv41_ld8(keys + ro1 + kd0) : z8;
        const auto u02 = k2 < nw ? dsv41_ld8(keys + ro2 + kd0) : z8;
        const auto u03 = k3 < nw ? dsv41_ld8(keys + ro3 + kd0) : z8;
        float lm0 = 0.0f;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
          const float v0 = float(u00[j]), v1 = float(u01[j]), v2 = float(u02[j]), v3 = float(u03[j]);
          if (metal::isfinite(v0)) lm0 = metal::max(lm0, metal::abs(v0));
          if (metal::isfinite(v1)) lm0 = metal::max(lm0, metal::abs(v1));
          if (metal::isfinite(v2)) lm0 = metal::max(lm0, metal::abs(v2));
          if (metal::isfinite(v3)) lm0 = metal::max(lm0, metal::abs(v3));
        }
        lm0 = metal::simd_max(lm0);
        k_ov0 = (lm0 > 32768.0f) && metal::isfinite(lm0);
        if (k_ov0) {
          const float e0 = metal::floor(14.0f - metal::log2(lm0));
          ks0 = metal::exp2(e0);
          inv_ks0 = metal::exp2(-e0);
        }
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          kb[j] = half(float(u00[j]) * ks0); kb[4 + j] = half(float(u01[j]) * ks0);
          kb[8 + j] = half(float(u02[j]) * ks0); kb[12 + j] = half(float(u03[j]) * ks0);
          kb[16 + j] = half(float(u00[4 + j]) * ks0); kb[20 + j] = half(float(u01[4 + j]) * ks0);
          kb[24 + j] = half(float(u02[4 + j]) * ks0); kb[28 + j] = half(float(u03[4 + j]) * ks0);
        }
        qk_op.run(qa0, kb, s_ct);
        if (k_ov0) {
          #pragma clang loop unroll(full)
          for (int i = 0; i < 16; ++i) s_ct[i] *= inv_ks0;
        }
      }
      float ks1 = 1.0f, inv_ks1 = 1.0f;
      bool k_ov1 = false;
      if (QS > 1) {
        const auto u10 = k0 < nw ? dsv41_ld8(keys + ro0 + kd1) : z8;
        const auto u11 = k1 < nw ? dsv41_ld8(keys + ro1 + kd1) : z8;
        const auto u12 = k2 < nw ? dsv41_ld8(keys + ro2 + kd1) : z8;
        const auto u13 = k3 < nw ? dsv41_ld8(keys + ro3 + kd1) : z8;
        float lm1 = 0.0f;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
          const float w0 = float(u10[j]), w1 = float(u11[j]), w2 = float(u12[j]), w3 = float(u13[j]);
          if (metal::isfinite(w0)) lm1 = metal::max(lm1, metal::abs(w0));
          if (metal::isfinite(w1)) lm1 = metal::max(lm1, metal::abs(w1));
          if (metal::isfinite(w2)) lm1 = metal::max(lm1, metal::abs(w2));
          if (metal::isfinite(w3)) lm1 = metal::max(lm1, metal::abs(w3));
        }
        lm1 = metal::simd_max(lm1);
        k_ov1 = (lm1 > 32768.0f) && metal::isfinite(lm1);
        if (k_ov1) {
          const float e1 = metal::floor(14.0f - metal::log2(lm1));
          ks1 = metal::exp2(e1);
          inv_ks1 = metal::exp2(-e1);
        }
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          kb[j] = half(float(u10[j]) * ks1); kb[4 + j] = half(float(u11[j]) * ks1);
          kb[8 + j] = half(float(u12[j]) * ks1); kb[12 + j] = half(float(u13[j]) * ks1);
          kb[16 + j] = half(float(u10[4 + j]) * ks1); kb[20 + j] = half(float(u11[4 + j]) * ks1);
          kb[24 + j] = half(float(u12[4 + j]) * ks1); kb[28 + j] = half(float(u13[4 + j]) * ks1);
        }
        if (k_ov1) {
          #pragma clang loop unroll(full)
          for (int i = 0; i < 16; ++i) s_ct[i] *= ks1;
          qk_op.run(qa1, kb, s_ct);
          #pragma clang loop unroll(full)
          for (int i = 0; i < 16; ++i) s_ct[i] *= inv_ks1;
        } else {
          qk_op.run(qa1, kb, s_ct);
        }
      }
      DSV41_U16_SOFTMAX(s_ct, valid_mask);
      {
        const auto u00 = k0 < nw ? dsv41_ld8(keys + ro0 + kd0) : z8;
        const auto u01 = k1 < nw ? dsv41_ld8(keys + ro1 + kd0) : z8;
        const auto u02 = k2 < nw ? dsv41_ld8(keys + ro2 + kd0) : z8;
        const auto u03 = k3 < nw ? dsv41_ld8(keys + ro3 + kd0) : z8;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          vb[0 + j]  = half(float(u00[j]) * ks0); vb[8 + j]  = half(float(u00[4 + j]) * ks0);
          vb[4 + j]  = half(float(u01[j]) * ks0); vb[12 + j] = half(float(u01[4 + j]) * ks0);
          vb[16 + j] = half(float(u02[j]) * ks0); vb[24 + j] = half(float(u02[4 + j]) * ks0);
          vb[20 + j] = half(float(u03[j]) * ks0); vb[28 + j] = half(float(u03[4 + j]) * ks0);
        }
        if (k_ov0) {
          #pragma clang loop unroll(full)
          for (int i = 0; i < 16; ++i) of0[i] *= ks0;
          pv_op.run(pa, vb, of0);
          #pragma clang loop unroll(full)
          for (int i = 0; i < 16; ++i) of0[i] *= inv_ks0;
        } else {
          pv_op.run(pa, vb, of0);
        }
      }
      if (QS > 1) {
        const auto u10 = k0 < nw ? dsv41_ld8(keys + ro0 + kd1) : z8;
        const auto u11 = k1 < nw ? dsv41_ld8(keys + ro1 + kd1) : z8;
        const auto u12 = k2 < nw ? dsv41_ld8(keys + ro2 + kd1) : z8;
        const auto u13 = k3 < nw ? dsv41_ld8(keys + ro3 + kd1) : z8;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          vb[0 + j]  = half(float(u10[j]) * ks1); vb[8 + j]  = half(float(u10[4 + j]) * ks1);
          vb[4 + j]  = half(float(u11[j]) * ks1); vb[12 + j] = half(float(u11[4 + j]) * ks1);
          vb[16 + j] = half(float(u12[j]) * ks1); vb[24 + j] = half(float(u12[4 + j]) * ks1);
          vb[20 + j] = half(float(u13[j]) * ks1); vb[28 + j] = half(float(u13[4 + j]) * ks1);
        }
        if (k_ov1) {
          #pragma clang loop unroll(full)
          for (int i = 0; i < 16; ++i) of1[i] *= ks1;
          pv_op.run(pa, vb, of1);
          #pragma clang loop unroll(full)
          for (int i = 0; i < 16; ++i) of1[i] *= inv_ks1;
        } else {
          pv_op.run(pa, vb, of1);
        }
      }
    }
  }
  const device int* id_row = topk + size_t(l) * K;
  const device uchar* cc_base = ccodes + (kd0 >> 1);
  const device uchar* cs_base = cscales + g0;
  const uint cs_d1 = (G < 64) ? (32u / uint(G)) : 0u;
  for (int t0 = 0; t0 < K; t0 += 32) {
    const int tk_idx = t0 + int(lane);
    int cid = -1;
    if (tk_idx < K) {
      const int c = id_row[tk_idx];
      if (c >= 0 && c < nc) cid = c;
    }
    const uint valid_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(cid >= 0)));
    if (valid_mask == 0u) continue;
    const int r_id[4] = {
      metal::simd_shuffle(cid, ushort(nr0)),
      metal::simd_shuffle(cid, ushort(nr0 + 8)),
      metal::simd_shuffle(cid, ushort(nr0 + 16)),
      metal::simd_shuffle(cid, ushort(nr0 + 24))
    };
    uint pk0[4], pk1[4];
    half sc0[4], sc1[4];
    #pragma clang loop unroll(full)
    for (int rk = 0; rk < 4; ++rk) {
      if (r_id[rk] >= 0) {
        const size_t row = size_t(r_id[rk]);
        const device uchar* cp = cc_base + row * (D / 2);
        const device uchar* sp_sc = cs_base + row * (D / G);
        pk0[rk] = dsv41_ld_u32(cp);
        sc0[rk] = DSV41_E4M3_LUT[sp_sc[0] & 127u];
        if (QS > 1) {
          pk1[rk] = dsv41_ld_u32(cp + 16);
          sc1[rk] = (G >= 64) ? sc0[rk] : DSV41_E4M3_LUT[sp_sc[cs_d1] & 127u];
        }
      } else { pk0[rk] = 0u; sc0[rk] = 0.0h; if (QS > 1) { pk1[rk] = 0u; sc1[rk] = 0.0h; } }
    }
    auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) s_ct[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (int rk = 0; rk < 4; ++rk) {
      const uchar4 b = as_type<uchar4>(pk0[rk]);
      const half4 x0 = half4(DSV41_E2M1_PAIR_LUT[b.x], DSV41_E2M1_PAIR_LUT[b.y]) * sc0[rk];
      const half4 x1 = half4(DSV41_E2M1_PAIR_LUT[b.z], DSV41_E2M1_PAIR_LUT[b.w]) * sc0[rk];
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) { kb[rk * 4 + j] = x0[j]; kb[16 + rk * 4 + j] = x1[j]; }
    }
    qk_op.run(qa0, kb, s_ct);
    if (QS > 1) {
      #pragma clang loop unroll(full)
      for (int rk = 0; rk < 4; ++rk) {
        const uchar4 b = as_type<uchar4>(pk1[rk]);
        const half4 x0 = half4(DSV41_E2M1_PAIR_LUT[b.x], DSV41_E2M1_PAIR_LUT[b.y]) * sc1[rk];
        const half4 x1 = half4(DSV41_E2M1_PAIR_LUT[b.z], DSV41_E2M1_PAIR_LUT[b.w]) * sc1[rk];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) { kb[rk * 4 + j] = x0[j]; kb[16 + rk * 4 + j] = x1[j]; }
      }
      qk_op.run(qa1, kb, s_ct);
    }
    DSV41_U16_SOFTMAX(s_ct, valid_mask);
    #pragma clang loop unroll(full)
    for (int rk = 0; rk < 4; ++rk) {
      const uchar4 b = as_type<uchar4>(pk0[rk]);
      const half4 x0 = half4(DSV41_E2M1_PAIR_LUT[b.x], DSV41_E2M1_PAIR_LUT[b.y]) * sc0[rk];
      const half4 x1 = half4(DSV41_E2M1_PAIR_LUT[b.z], DSV41_E2M1_PAIR_LUT[b.w]) * sc0[rk];
      const int bv = (rk >> 1) * 16 + (rk & 1) * 4;
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) { vb[bv + j] = x0[j]; vb[bv + 8 + j] = x1[j]; }
    }
    pv_op.run(pa, vb, of0);
    if (QS > 1) {
      #pragma clang loop unroll(full)
      for (int rk = 0; rk < 4; ++rk) {
        const uchar4 b = as_type<uchar4>(pk1[rk]);
        const half4 x0 = half4(DSV41_E2M1_PAIR_LUT[b.x], DSV41_E2M1_PAIR_LUT[b.y]) * sc1[rk];
        const half4 x1 = half4(DSV41_E2M1_PAIR_LUT[b.z], DSV41_E2M1_PAIR_LUT[b.w]) * sc1[rk];
        const int bv = (rk >> 1) * 16 + (rk & 1) * 4;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) { vb[bv + j] = x0[j]; vb[bv + 8 + j] = x1[j]; }
      }
      pv_op.run(pa, vb, of1);
    }
  }
#undef DSV41_U16_SOFTMAX
#undef DSV41_U16_SOFTMAX_STEP
#undef DSV41_U16_UNROLL
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  threadgroup float* norm = sp + 512;
  if (lane == 0u) {
    norm[h0_sg] = (lsum0 > 0.0f) ? (1.0f / (lsum0 * DSV41_V_SHIFT)) : 0.0f;
    norm[h1_sg] = (lsum1 > 0.0f) ? (1.0f / (lsum1 * DSV41_V_SHIFT)) : 0.0f;
  }
  if (EPI && RD > 0 && int(tid) < RD / 2) {
    #pragma clang fp contract(off)
    const float theta = float(pos) * freqs[tid];
    sp[tid] = metal::precise::cos(theta);
    sp[256 + tid] = -metal::precise::sin(theta);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const bool sg_rope = (RD > 0) && (d0 + DS > D - RD);
  const int out_stride = meta[5], out_off = meta[6] + l;
#define DSV41_U16_EMIT_UNROLL _Pragma("clang loop unroll(full)")
#define DSV41_U16_EMIT_CONTRACT_OFF _Pragma("clang fp contract(off)")
#define DSV41_U16_EMIT(KS, ACC) do { \
  const int ks = (KS); \
  DSV41_U16_EMIT_UNROLL \
  for (int hs = 0; hs < 2; ++hs) { \
    const int row = int(nr0) + hs * 8; \
    const float inv = norm[row]; \
    const int head = h0 + row; \
    if (EPI) { \
      float v[8]; \
      DSV41_U16_EMIT_UNROLL \
      for (int j = 0; j < 4; ++j) { \
        { const float x = (ACC)[hs * 4 + j] * inv; v[j] = float(OT(x)); } \
        { const float x = (ACC)[8 + hs * 4 + j] * inv; v[4 + j] = float(OT(x)); } \
      } \
      if (sg_rope) { \
        DSV41_U16_EMIT_CONTRACT_OFF \
        DSV41_U16_EMIT_UNROLL \
        for (int p = 0; p < 4; ++p) { \
          const int c = d0 + ks * 32 + int(fcol) + p * 2; \
          if (c >= D - RD) { \
            const float x1 = v[p * 2], x2 = v[p * 2 + 1]; \
            const int rp = (c - (D - RD)) / 2; \
            const float cs = sp[rp], sn = sp[256 + rp]; \
            { const float x = x1 * cs - x2 * sn; v[p * 2] = float(OT(x)); } \
            { const float x = x1 * sn + x2 * cs; v[p * 2 + 1] = float(OT(x)); } \
          } \
        } \
      } \
      float4 b0, b1; \
      if (QAT) { \
        float amax = 0.0f; \
        DSV41_U16_EMIT_UNROLL \
        for (int j = 0; j < 8; ++j) amax = metal::max(amax, metal::abs(v[j])); \
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1))); \
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8))); \
        float sc, inv_sc; \
        dsv41_qat_scale0_pair(amax, sc, inv_sc); \
        b0 = dsv41_qat_round0_f4(float4(v[0], v[1], v[2], v[3]), sc, inv_sc); \
        b1 = dsv41_qat_round0_f4(float4(v[4], v[5], v[6], v[7]), sc, inv_sc); \
      } else { \
        b0 = float4(v[0], v[1], v[2], v[3]); \
        b1 = float4(v[4], v[5], v[6], v[7]); \
      } \
      const int flat = head * D + d0 + ks * 32 + int(fcol); \
      const int rem = flat % GIN; \
      if ((GIN & 7) == 0 && (rem & 7) == 0 && rem + 8 <= GIN) { \
        device OT* dst = out + (size_t(flat / GIN) * out_stride + out_off) * GIN + rem; \
        *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>(OT(b0[0]), OT(b0[1]), OT(b0[2]), OT(b0[3]), OT(b1[0]), OT(b1[1]), OT(b1[2]), OT(b1[3])); \
      } else { \
        const int flat1 = flat + 4; \
        device OT* dst0 = out + (size_t(flat / GIN) * out_stride + out_off) * GIN + rem; \
        device OT* dst1 = out + (size_t(flat1 / GIN) * out_stride + out_off) * GIN + flat1 % GIN; \
        *(device metal::vec<OT, 4>*)dst0 = metal::vec<OT, 4>(OT(b0[0]), OT(b0[1]), OT(b0[2]), OT(b0[3])); \
        *(device metal::vec<OT, 4>*)dst1 = metal::vec<OT, 4>(OT(b1[0]), OT(b1[1]), OT(b1[2]), OT(b1[3])); \
      } \
    } else { \
      device OT* dst = out + (size_t(l) * H + head) * D + d0 + ks * 32 + int(fcol); \
      *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>( \
        OT((ACC)[hs * 4 + 0] * inv), OT((ACC)[hs * 4 + 1] * inv), \
        OT((ACC)[hs * 4 + 2] * inv), OT((ACC)[hs * 4 + 3] * inv), \
        OT((ACC)[8 + hs * 4 + 0] * inv), OT((ACC)[8 + hs * 4 + 1] * inv), \
        OT((ACC)[8 + hs * 4 + 2] * inv), OT((ACC)[8 + hs * 4 + 3] * inv)); \
    } \
  } \
} while (0)
  DSV41_U16_EMIT(0, of0);
  if (QS > 1) DSV41_U16_EMIT(1, of1);
#undef DSV41_U16_EMIT
#undef DSV41_U16_EMIT_UNROLL
#undef DSV41_U16_EMIT_CONTRACT_OFF
  return;
}
