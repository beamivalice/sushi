//! Pure leaf containing Step-5 MSL kernel source constants.
//! Imports ONLY `../metal_keys.zig` and `../kernels/msl/{metal_def,sparse}.zig`.
const metal_keys = @import("../metal_keys.zig");
const metal_def = @import("../kernels/msl/metal_def.zig");
const sparse = @import("../kernels/msl/sparse.zig");

// ── src/step5/step5_attn.zig ──
pub const step5_attn = struct {
    pub const nax_header: [:0]const u8 = metal_def.NAX_HEADER ++
        \\inline short s5_nax_r(ushort lane, int i) { return sushi_nax_r(lane, i); }
        \\inline short s5_nax_c(ushort lane, int i) { return sushi_nax_c(lane, i); }
        \\template <int N, int KK, typename AT, typename BT>
        \\inline void s5_nax_mma(thread float* c, thread const AT* a, thread const BT* b) { sushi_nax_mma<N, KK>(c, a, b); }
        \\
    ;
    pub const nax_quant_header: [:0]const u8 = nax_header ++
        \\inline metal::vec<bfloat16_t, 4> s5_deq4_bf16(
        \\    const device uint32_t* q_row,
        \\    int col0,
        \\    bfloat16_t scale,
        \\    bfloat16_t bias,
        \\    int bits) {
        \\  uint q0, q1, q2, q3;
        \\  if (bits == 8) {
        \\    const uint w = q_row[col0 >> 2];
        \\    q0 = w & 0xFFu;
        \\    q1 = (w >> 8) & 0xFFu;
        \\    q2 = (w >> 16) & 0xFFu;
        \\    q3 = (w >> 24) & 0xFFu;
        \\  } else if (bits == 6) {
        \\    const device uint8_t* bp = reinterpret_cast<const device uint8_t*>(q_row) + size_t(col0 >> 2) * 3u;
        \\    const uint p = uint(bp[0]) | (uint(bp[1]) << 8) | (uint(bp[2]) << 16);
        \\    q0 = p & 0x3Fu;
        \\    q1 = (p >> 6) & 0x3Fu;
        \\    q2 = (p >> 12) & 0x3Fu;
        \\    q3 = (p >> 18) & 0x3Fu;
        \\  } else {
        \\    const uint w = q_row[col0 >> 3] >> ((col0 & 4) * 4);
        \\    q0 = w & 0xFu;
        \\    q1 = (w >> 4) & 0xFu;
        \\    q2 = (w >> 8) & 0xFu;
        \\    q3 = (w >> 12) & 0xFu;
        \\  }
        \\  return metal::vec<bfloat16_t, 4>(
        \\      scale * uint8_t(q0) + bias,
        \\      scale * uint8_t(q1) + bias,
        \\      scale * uint8_t(q2) + bias,
        \\      scale * uint8_t(q3) + bias);
        \\}
        \\
    ;
    pub const nax_sym_i8_header: [:0]const u8 = nax_header ++
        \\inline metal::vec<bfloat16_t, 4> s5_deq4_sym_i8_bf16(
        \\    const device uint32_t* q_row,
        \\    int col0,
        \\    float scale) {
        \\  const uint w = q_row[col0 >> 2];
        \\  return metal::vec<bfloat16_t, 4>(
        \\      bfloat16_t(float(int8_t(w & 0xFFu)) * scale),
        \\      bfloat16_t(float(int8_t((w >> 8) & 0xFFu)) * scale),
        \\      bfloat16_t(float(int8_t((w >> 16) & 0xFFu)) * scale),
        \\      bfloat16_t(float(int8_t((w >> 24) & 0xFFu)) * scale));
        \\}
        \\
    ;
    pub const simd_header: [:0]const u8 =
        \\#include <metal_simdgroup_matrix>
        \\inline short2 s5_simd_coord(ushort lane) {
        \\  const short qid = short(lane / 4u);
        \\  const short fm = (qid & 4) + ((short(lane) / 2) % 4);
        \\  const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
        \\  return short2(fn, fm);
        \\}
        \\inline float2 s5_bf16_u1_f2(uint w) {
        \\  return float2(as_type<float>((w & 0xffffu) << 16u), as_type<float>(w & 0xffff0000u));
        \\}
        \\inline void s5_simd_mma(thread float2 &d, float2 a, float2 b) {
        \\  metal::simdgroup_float8x8 D, A, B, C;
        \\  A.thread_elements()[0] = a.x;
        \\  A.thread_elements()[1] = a.y;
        \\  B.thread_elements()[0] = b.x;
        \\  B.thread_elements()[1] = b.y;
        \\  C.thread_elements()[0] = d.x;
        \\  C.thread_elements()[1] = d.y;
        \\  simdgroup_multiply_accumulate(D, A, B, C);
        \\  d.x = D.thread_elements()[0];
        \\  d.y = D.thread_elements()[1];
        \\}
        \\
    ;
    pub const simd_quant_header: [:0]const u8 = simd_header ++
        \\inline float s5_deq1_f32(
        \\    const device uint32_t* q_row,
        \\    int col,
        \\    bfloat16_t scale,
        \\    bfloat16_t bias,
        \\    int bits) {
        \\  uint qv;
        \\  if (bits == 8) {
        \\    qv = reinterpret_cast<const device uint8_t*>(q_row)[col];
        \\  } else if (bits == 6) {
        \\    const device uint8_t* bp = reinterpret_cast<const device uint8_t*>(q_row) + size_t(col >> 2) * 3u;
        \\    const uint p = uint(bp[0]) | (uint(bp[1]) << 8) | (uint(bp[2]) << 16);
        \\    qv = (p >> ((col & 3) * 6)) & 0x3Fu;
        \\  } else {
        \\    const uint8_t byte = reinterpret_cast<const device uint8_t*>(q_row)[col >> 1];
        \\    qv = (byte >> ((col & 1) * 4)) & 0xFu;
        \\  }
        \\  return float(scale * uint8_t(qv) + bias);
        \\}
        \\inline float2 s5_deq2_f32(
        \\    const device uint32_t* q_row,
        \\    int col_even,
        \\    bfloat16_t scale,
        \\    bfloat16_t bias,
        \\    int bits) {
        \\  uint q0, q1;
        \\  if (bits == 8) {
        \\    const device uint8_t* bp = reinterpret_cast<const device uint8_t*>(q_row) + size_t(col_even);
        \\    q0 = bp[0];
        \\    q1 = bp[1];
        \\  } else if (bits == 6) {
        \\    const device uint8_t* bp = reinterpret_cast<const device uint8_t*>(q_row) + size_t(col_even >> 2) * 3u;
        \\    const uint p = uint(bp[0]) | (uint(bp[1]) << 8) | (uint(bp[2]) << 16);
        \\    const uint sh = uint((col_even & 2) * 6);
        \\    q0 = (p >> sh) & 0x3Fu;
        \\    q1 = (p >> (sh + 6u)) & 0x3Fu;
        \\  } else {
        \\    const uint8_t byte = reinterpret_cast<const device uint8_t*>(q_row)[col_even >> 1];
        \\    q0 = byte & 0xFu;
        \\    q1 = (byte >> 4) & 0xFu;
        \\  }
        \\  return float2(float(scale * uint8_t(q0) + bias), float(scale * uint8_t(q1) + bias));
        \\}
        \\
    ;
    pub const simd_sym_i8_header: [:0]const u8 = simd_header ++
        \\inline float s5_deq1_sym_i8_f32(
        \\    const device uint32_t* q_row,
        \\    int col,
        \\    float scale) {
        \\  return float(bfloat16_t(float(reinterpret_cast<const device int8_t*>(q_row)[col]) * scale));
        \\}
        \\inline float2 s5_deq2_sym_i8_f32(
        \\    const device uint32_t* q_row,
        \\    int col_even,
        \\    float scale) {
        \\  const device int8_t* bp = reinterpret_cast<const device int8_t*>(q_row) + size_t(col_even);
        \\  return float2(float(bfloat16_t(float(bp[0]) * scale)), float(bfloat16_t(float(bp[1]) * scale)));
        \\}
        \\
    ;
    pub const nax_source: [:0]const u8 =
        \\constexpr int HB = 16;
        \\constexpr int KT = 16;
        \\constexpr int SP_STRIDE = HB + 2;
        \\constexpr int PF_STR = KT + 4;
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\constexpr float LN2 = 0.6931471805599453f;
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int g = int(threadgroup_position_in_grid.x);
        \\const int l = int(threadgroup_position_in_grid.y);
        \\const int sp_idx = int(threadgroup_position_in_grid.z);
        \\const int T = q_shape[0];
        \\const int H = q_shape[1];
        \\const int D = NSG * 32;
        \\const int p0 = meta[0], window = meta[1], N_kv = meta[2], rsize = meta[3];
        \\const float scale2 = as_type<float>(meta[4]) * LOG2E;
        \\const int slots_per_split = meta[5], topk_stride = meta[6];
        \\const int h0 = g * HPG;
        \\const int d0 = int(sg) * 32;
        \\alignas(8) threadgroup float sp[NSG * KT * SP_STRIDE];
        \\alignas(8) threadgroup bfloat16_t ph[HB * PF_STR], pl[HB * PF_STR];
        \\threadgroup float cr[HB], rl[HB];
        \\threadgroup int rsrc[KT];
        \\// 64-thread softmax (16 heads x 4 lanes/head, 4 keys/lane): works for any NSG >= 2.
        \\const int hh = int(tid) >> 2, sub = int(tid) & 3;
        \\const bool soft = int(tid) < HB * 4;
        \\float m = -INFINITY, lsum = 0.0f;
        \\// Load Q [16 heads x 32 channels] BF16 into NAX right-operand fragment.
        \\bfloat16_t qf[16];
        \\{
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 16; ++i) {
        \\    const int ch = (i / 8) * 16 + s5_nax_r(lane, i % 8);
        \\    const int lh = s5_nax_c(lane, i % 8);
        \\    bfloat16_t v = bfloat16_t(0.0f);
        \\    if (lh < HPG) {
        \\      v = q[(size_t(l) * size_t(H) + size_t(h0 + lh)) * size_t(D) + size_t(d0 + ch)];
        \\    }
        \\    qf[i] = v;
        \\  }
        \\}
        \\float o[16];
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < 16; ++i) o[i] = 0.0f;
        \\const short r0 = s5_nax_r(lane, 0), c0f = s5_nax_c(lane, 0);
        \\const size_t kv_row_stride = size_t(G) * size_t(D);
        \\#ifdef S5_SLAB
        \\const uint S5_PG = uint(meta[10]);
        \\const uint S5_KO = uint(meta[11]);
        \\const uint S5_VO = uint(meta[12]);
        \\#define S5_KP(t) ((const device bfloat16_t*)(slab + size_t((t) >> 3) * size_t(S5_PG) + size_t(S5_KO)) + size_t((t) & 7) * kv_row_stride + size_t(g) * size_t(D) + size_t(d0))
        \\#define S5_VP(t) ((const device bfloat16_t*)(slab + size_t((t) >> 3) * size_t(S5_PG) + size_t(S5_VO)) + size_t((t) & 7) * kv_row_stride + size_t(g) * size_t(D) + size_t(d0))
        \\#else
        \\const device bfloat16_t* k_base = k + size_t(g) * size_t(D) + size_t(d0);
        \\const device bfloat16_t* v_base = v + size_t(g) * size_t(D) + size_t(d0);
        \\#define S5_KP(t) (k_base + size_t(t) * kv_row_stride)
        \\#define S5_VP(t) (v_base + size_t(t) * kv_row_stride)
        \\#endif
        \\int iter_begin = 0, iter_end = 0, iter_step = KT;
        \\int range_c0 = 0;
        \\const int meta_row = g * T + l;
        \\if (SPARSE) {
        \\  const int reg_count = counts[meta_row];
        \\  iter_begin = sp_idx * slots_per_split;
        \\  iter_end = metal::min(reg_count, iter_begin + slots_per_split);
        \\  iter_step = KT / rsize;
        \\} else {
        \\  const int pos = p0 + l;
        \\  const int c0 = (window < 0) ? 0 : (window > 0 ? metal::max(0, pos - window + 1) : 0);
        \\  const int c1 = (window < 0) ? (N_kv - 1) : metal::min(pos, N_kv - 1);
        \\  const int full_total = (c1 >= c0) ? (c1 - c0 + 1) : 0;
        \\  range_c0 = c0;
        \\  iter_begin = sp_idx * slots_per_split;
        \\  iter_end = metal::min(full_total, iter_begin + slots_per_split);
        \\  iter_step = KT;
        \\}
        \\for (int it = iter_begin; it < iter_end; it += iter_step) {
        \\  if (tid < uint(KT)) {
        \\    int tok = -1;
        \\    if (SPARSE) {
        \\      const int slot = it + int(tid) / rsize;
        \\      const int off = int(tid) % rsize;
        \\      if (slot < iter_end) {
        \\        const int entry = packed[size_t(meta_row) * size_t(topk_stride) + size_t(slot)];
        \\        const int phys = entry & 0xFFFFFF;
        \\        const int valid = entry >> 24;
        \\        const int cand = phys * rsize + off;
        \\#ifdef S5_SLAB
        \\        if (entry >= 0 && off < valid && phys < N_kv) tok = cand;
        \\#else
        \\        if (entry >= 0 && off < valid && cand < N_kv) tok = cand;
        \\#endif
        \\      }
        \\    } else {
        \\      const int idx = it + int(tid);
        \\      if (idx < iter_end) tok = range_c0 + idx;
        \\    }
        \\    rsrc[tid] = tok;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  // Score MMA: K[16, 32] @ Q[32, 16] -> s[16, 16]
        \\  const int ra = rsrc[r0], rb = rsrc[r0 + 8];
        \\  bfloat16_t kf[16];
        \\  #pragma clang loop unroll(full)
        \\  for (int fg = 0; fg < 4; ++fg) {
        \\    const int src = (fg & 1) ? rb : ra;
        \\    const int ch0 = (fg >> 1) * 16 + int(c0f);
        \\    metal::vec<bfloat16_t, 4> bv = metal::vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        \\    if (src >= 0) bv = *(const device metal::vec<bfloat16_t, 4>*)(S5_KP(src) + size_t(ch0));
        \\    kf[fg * 4 + 0] = bv[0]; kf[fg * 4 + 1] = bv[1]; kf[fg * 4 + 2] = bv[2]; kf[fg * 4 + 3] = bv[3];
        \\  }
        \\  float s[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        \\  s5_nax_mma<16, 32>(s, kf, qf);
        \\  threadgroup float* sp0 = sp + (int(sg) * KT + int(r0)) * SP_STRIDE + int(c0f);
        \\  threadgroup float* sp1 = sp0 + 8 * SP_STRIDE;
        \\  *(threadgroup float2*)(sp0 + 0) = float2(s[0], s[1]);
        \\  *(threadgroup float2*)(sp0 + 2) = float2(s[2], s[3]);
        \\  *(threadgroup float2*)(sp1 + 0) = float2(s[4], s[5]);
        \\  *(threadgroup float2*)(sp1 + 2) = float2(s[6], s[7]);
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  // Online softmax over KT=16 keys across 4 lanes per head.
        \\  if (soft) {
        \\    float sv[4], tmax = -INFINITY;
        \\    constexpr int SP_STEP = KT * SP_STRIDE;
        \\    #pragma clang loop unroll(full)
        \\    for (int jj = 0; jj < 4; ++jj) {
        \\      const int j = sub + jj * 4;
        \\      float v_sc = -INFINITY;
        \\      if (rsrc[j] >= 0) {
        \\        const threadgroup float* spp = sp + j * SP_STRIDE + hh;
        \\        float a = 0.0f;
        \\        #pragma clang loop unroll(full)
        \\        for (int sgi = 0; sgi < NSG; ++sgi) a += spp[sgi * SP_STEP];
        \\        v_sc = a * scale2;
        \\      }
        \\      sv[jj] = v_sc;
        \\      tmax = metal::max(tmax, v_sc);
        \\    }
        \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
        \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));
        \\    const float mn = metal::max(m, tmax);
        \\    const bool empty_all = (mn == -INFINITY);
        \\    const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
        \\    float psum = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int jj = 0; jj < 4; ++jj) {
        \\      const int j = sub + jj * 4;
        \\      const float p = (!empty_all && sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
        \\      const bfloat16_t hi = bfloat16_t(p);
        \\      psum += p;
        \\      ph[hh * PF_STR + j] = hi;
        \\      pl[hh * PF_STR + j] = bfloat16_t(p - float(hi));
        \\    }
        \\    psum += metal::simd_shuffle_xor(psum, ushort(2));
        \\    psum += metal::simd_shuffle_xor(psum, ushort(1));
        \\    lsum = lsum * corr + psum;
        \\    m = mn;
        \\    if (sub == 0) cr[hh] = corr;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  // Rescale O and run PV MMA: P[16, 16] @ V[16, 32] -> o[16, 32]
        \\  const float cr0 = cr[int(r0)], cr1 = cr[int(r0) + 8];
        \\  if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
        \\    #pragma clang loop unroll(full)
        \\    for (int f = 0; f < 2; ++f) {
        \\      o[f * 8 + 0] *= cr0; o[f * 8 + 1] *= cr0; o[f * 8 + 2] *= cr0; o[f * 8 + 3] *= cr0;
        \\      o[f * 8 + 4] *= cr1; o[f * 8 + 5] *= cr1; o[f * 8 + 6] *= cr1; o[f * 8 + 7] *= cr1;
        \\    }
        \\  }
        \\  bfloat16_t vf[16];
        \\  #pragma clang loop unroll(full)
        \\  for (int fg = 0; fg < 4; ++fg) {
        \\    const int src = (fg & 1) ? rb : ra;
        \\    const int ch0 = (fg >> 1) * 16 + int(c0f);
        \\    metal::vec<bfloat16_t, 4> bv = metal::vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        \\    if (src >= 0) bv = *(const device metal::vec<bfloat16_t, 4>*)(S5_VP(src) + size_t(ch0));
        \\    vf[fg * 4 + 0] = bv[0]; vf[fg * 4 + 1] = bv[1]; vf[fg * 4 + 2] = bv[2]; vf[fg * 4 + 3] = bv[3];
        \\  }
        \\  const metal::vec<bfloat16_t, 4> ah0 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(ph + int(r0) * PF_STR + int(c0f));
        \\  const metal::vec<bfloat16_t, 4> ah1 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(ph + (int(r0) + 8) * PF_STR + int(c0f));
        \\  const metal::vec<bfloat16_t, 4> al0 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(pl + int(r0) * PF_STR + int(c0f));
        \\  const metal::vec<bfloat16_t, 4> al1 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(pl + (int(r0) + 8) * PF_STR + int(c0f));
        \\  const bfloat16_t ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
        \\  const bfloat16_t al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
        \\  s5_nax_mma<32, 16>(o, al, vf);
        \\  s5_nax_mma<32, 16>(o, ah, vf);
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\if (soft && sub == 0) {
        \\  rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        \\  if (SPLIT && hh < HPG) {
        \\    lse[(size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + hh)] =
        \\        (lsum > 0.0f) ? (m * LN2 + metal::log(lsum)) : -INFINITY;
        \\  }
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\#pragma clang loop unroll(full)
        \\for (int hs = 0; hs < 2; ++hs) {
        \\  const int lh = int(r0) + hs * 8;
        \\  if (lh < HPG) {
        \\    const float inv = rl[lh];
        \\    const size_t head_off = ((size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + lh)) * size_t(D) + size_t(d0 + int(c0f));
        \\#ifdef SUSHI_METALLIB
        \\    #pragma clang loop unroll(full)
        \\    for (int f = 0; f < 2; ++f) {
        \\      sushi_fc_st(out, head_off + size_t(f * 16 + 0), o[f * 8 + hs * 4 + 0] * inv, OT_DT);
        \\      sushi_fc_st(out, head_off + size_t(f * 16 + 1), o[f * 8 + hs * 4 + 1] * inv, OT_DT);
        \\      sushi_fc_st(out, head_off + size_t(f * 16 + 2), o[f * 8 + hs * 4 + 2] * inv, OT_DT);
        \\      sushi_fc_st(out, head_off + size_t(f * 16 + 3), o[f * 8 + hs * 4 + 3] * inv, OT_DT);
        \\    }
        \\#else
        \\    device OT* dst = out + head_off;
        \\    #pragma clang loop unroll(full)
        \\    for (int f = 0; f < 2; ++f) {
        \\      dst[f * 16 + 0] = static_cast<OT>(o[f * 8 + hs * 4 + 0] * inv);
        \\      dst[f * 16 + 1] = static_cast<OT>(o[f * 8 + hs * 4 + 1] * inv);
        \\      dst[f * 16 + 2] = static_cast<OT>(o[f * 8 + hs * 4 + 2] * inv);
        \\      dst[f * 16 + 3] = static_cast<OT>(o[f * 8 + hs * 4 + 3] * inv);
        \\    }
        \\#endif
        \\  }
        \\}
        \\#undef S5_KP
        \\#undef S5_VP
        \\#undef S5_SLAB
    ;
    pub const simd_source: [:0]const u8 =
        \\constexpr int HB = 16;
        \\constexpr int KT = 16;
        \\constexpr int RT = 2, KC = 2, DT = 4;
        \\constexpr int KT_PAD = KT + 1;
        \\constexpr int PF_STR = KT + 2;
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\constexpr float LN2 = 0.6931471805599453f;
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int g = int(threadgroup_position_in_grid.x);
        \\const int l = int(threadgroup_position_in_grid.y);
        \\const int sp_idx = int(threadgroup_position_in_grid.z);
        \\const int T = q_shape[0];
        \\const int H = q_shape[1];
        \\const int D = NSG * 32;
        \\const int p0 = meta[0], window = meta[1], N_kv = meta[2], rsize = meta[3];
        \\const float scale2 = as_type<float>(meta[4]) * LOG2E;
        \\const int slots_per_split = meta[5], topk_stride = meta[6];
        \\const int h0 = g * HPG;
        \\const int d0 = int(sg) * 32;
        \\const short2 rc = s5_simd_coord(lane);
        \\const int fn = int(rc.x), fm = int(rc.y);
        \\threadgroup float sp[NSG * HB * KT_PAD];
        \\threadgroup float pf[HB * PF_STR];
        \\threadgroup float cr[HB], rl[HB];
        \\threadgroup int rsrc[KT];
        \\const int hh = int(tid) >> 2, sub = int(tid) & 3;
        \\const bool soft = int(tid) < HB * 4;
        \\float m = -INFINITY, lsum = 0.0f;
        \\// Load Q [RT=2 x 8 heads, DT=4 x 8 channels] into FP32 fragments (transposed for A=Q[8,8] @ B=K^T[8,8]).
        \\// In s5_simd_mma(D, A, B): A holds (row=fm, col=fn..fn+1), B holds (row=fm, col=fn..fn+1).
        \\// For scores S[8 heads, 8 keys] = Q[8 heads, 8 ch] @ K^T[8 ch, 8 keys]:
        \\//   A = Q: row = head (r*8 + fm), col = ch (d*8 + fn, d*8 + fn + 1).
        \\float2 qf[RT][DT];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < RT; ++r) {
        \\  const int lh = r * 8 + fm;
        \\  const size_t qrow = (size_t(l) * size_t(H) + size_t(h0 + (lh < HPG ? lh : 0))) * size_t(D) + size_t(d0);
        \\  #pragma clang loop unroll(full)
        \\  for (int d = 0; d < DT; ++d) {
        \\    const int ch = d * 8 + fn;
        \\    if (lh < HPG) {
        \\      const uint packed2 = *(const device uint*)(q + qrow + size_t(ch));
        \\      qf[r][d] = s5_bf16_u1_f2(packed2);
        \\    } else {
        \\      qf[r][d] = float2(0.0f);
        \\    }
        \\  }
        \\}
        \\float2 o[RT][DT];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < RT; ++r)
        \\  #pragma clang loop unroll(full)
        \\  for (int d = 0; d < DT; ++d) o[r][d] = float2(0.0f);
        \\const size_t kv_row_stride = size_t(G) * size_t(D);
        \\#ifdef S5_SLAB
        \\const uint S5_PG = uint(meta[10]);
        \\const uint S5_KO = uint(meta[11]);
        \\const uint S5_VO = uint(meta[12]);
        \\#define S5_KP(t) ((const device bfloat16_t*)(slab + size_t((t) >> 3) * size_t(S5_PG) + size_t(S5_KO)) + size_t((t) & 7) * kv_row_stride + size_t(g) * size_t(D) + size_t(d0))
        \\#define S5_VP(t) ((const device bfloat16_t*)(slab + size_t((t) >> 3) * size_t(S5_PG) + size_t(S5_VO)) + size_t((t) & 7) * kv_row_stride + size_t(g) * size_t(D) + size_t(d0))
        \\#else
        \\const device bfloat16_t* k_base = k + size_t(g) * size_t(D) + size_t(d0);
        \\const device bfloat16_t* v_base = v + size_t(g) * size_t(D) + size_t(d0);
        \\#define S5_KP(t) (k_base + size_t(t) * kv_row_stride)
        \\#define S5_VP(t) (v_base + size_t(t) * kv_row_stride)
        \\#endif
        \\int iter_begin = 0, iter_end = 0, iter_step = KT;
        \\int range_c0 = 0;
        \\const int meta_row = g * T + l;
        \\if (SPARSE) {
        \\  const int reg_count = counts[meta_row];
        \\  iter_begin = sp_idx * slots_per_split;
        \\  iter_end = metal::min(reg_count, iter_begin + slots_per_split);
        \\  iter_step = KT / rsize;
        \\} else {
        \\  const int pos = p0 + l;
        \\  const int c0 = (window < 0) ? 0 : (window > 0 ? metal::max(0, pos - window + 1) : 0);
        \\  const int c1 = (window < 0) ? (N_kv - 1) : metal::min(pos, N_kv - 1);
        \\  const int full_total = (c1 >= c0) ? (c1 - c0 + 1) : 0;
        \\  range_c0 = c0;
        \\  iter_begin = sp_idx * slots_per_split;
        \\  iter_end = metal::min(full_total, iter_begin + slots_per_split);
        \\  iter_step = KT;
        \\}
        \\for (int it = iter_begin; it < iter_end; it += iter_step) {
        \\  if (tid < uint(KT)) {
        \\    int tok = -1;
        \\    if (SPARSE) {
        \\      const int slot = it + int(tid) / rsize;
        \\      const int off = int(tid) % rsize;
        \\      if (slot < iter_end) {
        \\        const int entry = packed[size_t(meta_row) * size_t(topk_stride) + size_t(slot)];
        \\        const int phys = entry & 0xFFFFFF;
        \\        const int valid = entry >> 24;
        \\        const int cand = phys * rsize + off;
        \\#ifdef S5_SLAB
        \\        if (entry >= 0 && off < valid && phys < N_kv) tok = cand;
        \\#else
        \\        if (entry >= 0 && off < valid && cand < N_kv) tok = cand;
        \\#endif
        \\      }
        \\    } else {
        \\      const int idx = it + int(tid);
        \\      if (idx < iter_end) tok = range_c0 + idx;
        \\    }
        \\    rsrc[tid] = tok;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  // Scores S[r, c] = sum_d Q[r, d] @ K^T[d, c] where B = K^T has row = ch (d*8 + fm), col = key (c*8 + fn, fn+1).
        \\  float2 sc[RT][KC];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < RT; ++r)
        \\    #pragma clang loop unroll(full)
        \\    for (int c = 0; c < KC; ++c) sc[r][c] = float2(0.0f);
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < KC; ++c) {
        \\    const int k0 = rsrc[c * 8 + fn], k1 = rsrc[c * 8 + fn + 1];
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) {
        \\      const int ch = d * 8 + fm;
        \\      const float kv0 = (k0 >= 0) ? float(S5_KP(k0)[size_t(ch)]) : 0.0f;
        \\      const float kv1 = (k1 >= 0) ? float(S5_KP(k1)[size_t(ch)]) : 0.0f;
        \\      const float2 kt = float2(kv0, kv1);
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < RT; ++r) s5_simd_mma(sc[r][c], qf[r][d], kt);
        \\    }
        \\  }
        \\  threadgroup float* sp_sg = sp + int(sg) * HB * KT_PAD;
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < RT; ++r)
        \\    #pragma clang loop unroll(full)
        \\    for (int c = 0; c < KC; ++c) {
        \\      const int hr = r * 8 + fm;
        \\      const int kc = c * 8 + fn;
        \\      sp_sg[hr * KT_PAD + kc + 0] = sc[r][c].x;
        \\      sp_sg[hr * KT_PAD + kc + 1] = sc[r][c].y;
        \\    }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (soft) {
        \\    float sv[4], tmax = -INFINITY;
        \\    constexpr int SP_STEP = HB * KT_PAD;
        \\    #pragma clang loop unroll(full)
        \\    for (int jj = 0; jj < 4; ++jj) {
        \\      const int j = sub + jj * 4;
        \\      float v_sc = -INFINITY;
        \\      if (rsrc[j] >= 0) {
        \\        const threadgroup float* spp = sp + hh * KT_PAD + j;
        \\        float a = 0.0f;
        \\        #pragma clang loop unroll(full)
        \\        for (int sgi = 0; sgi < NSG; ++sgi) a += spp[sgi * SP_STEP];
        \\        v_sc = a * scale2;
        \\      }
        \\      sv[jj] = v_sc;
        \\      tmax = metal::max(tmax, v_sc);
        \\    }
        \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
        \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));
        \\    const float mn = metal::max(m, tmax);
        \\    const bool empty_all = (mn == -INFINITY);
        \\    const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
        \\    float psum = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int jj = 0; jj < 4; ++jj) {
        \\      const int j = sub + jj * 4;
        \\      const float p = (!empty_all && sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
        \\      psum += p;
        \\      pf[hh * PF_STR + j] = p;
        \\    }
        \\    psum += metal::simd_shuffle_xor(psum, ushort(2));
        \\    psum += metal::simd_shuffle_xor(psum, ushort(1));
        \\    lsum = lsum * corr + psum;
        \\    m = mn;
        \\    if (sub == 0) cr[hh] = corr;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  // Rescale O and run PV MMA: O[r, d] += sum_c P[r, c] @ V[c, d]
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < RT; ++r) {
        \\    const float crr = cr[r * 8 + fm];
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) o[r][d] *= crr;
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < KC; ++c) {
        \\    const int kv_row = rsrc[c * 8 + fm];
        \\    float2 pa[RT];
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < RT; ++r) {
        \\      const int hr = r * 8 + fm;
        \\      pa[r] = float2(pf[hr * PF_STR + c * 8 + fn], pf[hr * PF_STR + c * 8 + fn + 1]);
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) {
        \\      const int ch = d * 8 + fn;
        \\      float2 vf = float2(0.0f);
        \\      if (kv_row >= 0) {
        \\        const uint packed2 = *(const device uint*)(S5_VP(kv_row) + size_t(ch));
        \\        vf = s5_bf16_u1_f2(packed2);
        \\      }
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < RT; ++r) s5_simd_mma(o[r][d], pa[r], vf);
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\if (soft && sub == 0) {
        \\  rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        \\  if (SPLIT && hh < HPG) {
        \\    lse[(size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + hh)] =
        \\        (lsum > 0.0f) ? (m * LN2 + metal::log(lsum)) : -INFINITY;
        \\  }
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < RT; ++r) {
        \\  const int lh = r * 8 + fm;
        \\  if (lh < HPG) {
        \\    const float inv = rl[lh];
        \\    const size_t head_off = ((size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + lh)) * size_t(D) + size_t(d0);
        \\#ifdef SUSHI_METALLIB
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) {
        \\      const int ch = d * 8 + fn;
        \\      sushi_fc_st(out, head_off + size_t(ch + 0), o[r][d].x * inv, OT_DT);
        \\      sushi_fc_st(out, head_off + size_t(ch + 1), o[r][d].y * inv, OT_DT);
        \\    }
        \\#else
        \\    device OT* dst = out + head_off;
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) {
        \\      const int ch = d * 8 + fn;
        \\      dst[ch + 0] = static_cast<OT>(o[r][d].x * inv);
        \\      dst[ch + 1] = static_cast<OT>(o[r][d].y * inv);
        \\    }
        \\#endif
        \\  }
        \\}
        \\#undef S5_KP
        \\#undef S5_VP
        \\#undef S5_SLAB
    ;
    pub const nax_quant_source: [:0]const u8 =
        \\constexpr int HB = 16;
        \\constexpr int KT = 16;
        \\constexpr int SP_STRIDE = HB + 2;
        \\constexpr int PF_STR = KT + 4;
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\constexpr float LN2 = 0.6931471805599453f;
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int g = int(threadgroup_position_in_grid.x);
        \\const int l = int(threadgroup_position_in_grid.y);
        \\const int sp_idx = int(threadgroup_position_in_grid.z);
        \\const int T = q_shape[0];
        \\const int H = q_shape[1];
        \\const int D = NSG * 32;
        \\const int p0 = meta[0], window = meta[1], N_kv = meta[2], rsize = meta[3];
        \\const float scale2 = as_type<float>(meta[4]) * LOG2E;
        \\const int slots_per_split = meta[5], topk_stride = meta[6];
        \\const int start_slot = meta[8], ring_len = meta[9];
        \\const int h0 = g * HPG;
        \\const int d0 = int(sg) * 32;
        \\alignas(8) threadgroup float sp[NSG * KT * SP_STRIDE];
        \\alignas(8) threadgroup bfloat16_t ph[HB * PF_STR], pl[HB * PF_STR];
        \\threadgroup float cr[HB], rl[HB];
        \\threadgroup int rsrc[KT];
        \\const int hh = int(tid) >> 2, sub = int(tid) & 3;
        \\const bool soft = int(tid) < HB * 4;
        \\float m = -INFINITY, lsum = 0.0f;
        \\bfloat16_t qf[16];
        \\{
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 16; ++i) {
        \\    const int ch = (i / 8) * 16 + s5_nax_r(lane, i % 8);
        \\    const int lh = s5_nax_c(lane, i % 8);
        \\    bfloat16_t v = bfloat16_t(0.0f);
        \\    if (lh < HPG) {
        \\      v = q[(size_t(l) * size_t(H) + size_t(h0 + lh)) * size_t(D) + size_t(d0 + ch)];
        \\    }
        \\    qf[i] = v;
        \\  }
        \\}
        \\float o[16];
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < 16; ++i) o[i] = 0.0f;
        \\const short r0 = s5_nax_r(lane, 0), c0f = s5_nax_c(lane, 0);
        \\const int col_base = g * D + d0;
        \\#ifdef S5_SYM_I8
        \\const int grp0 = g * (D / 16) + int(sg) * 2;
        \\const size_t kv_grp_stride = size_t(G) * size_t(D / 16);
        \\const size_t kv_word_stride = (size_t(G) * size_t(D)) >> 2;
        \\#define S5_KS_AT(t, gi) float(k_s[size_t(t) * kv_grp_stride + size_t(gi)])
        \\#define S5_VS_AT(t, gi) float(v_s[size_t(t) * kv_grp_stride + size_t(gi)])
        \\#define S5_KQ_ROW(t) (k_q + size_t(t) * kv_word_stride)
        \\#define S5_VQ_ROW(t) (v_q + size_t(t) * kv_word_stride)
        \\#define S5_KQ_DFLT k_q
        \\#define S5_VQ_DFLT v_q
        \\#else
        \\const int grp_idx = g * (D / 64) + (int(sg) >> 1);
        \\const size_t kv_grp_stride = size_t(G) * size_t(D / 64);
        \\const size_t kv_word_stride = (size_t(G) * size_t(D) * size_t(BITS)) >> 5;
        \\#ifdef S5_SLAB
        \\const uint S5_PG = uint(meta[10]);
        \\const uint S5_KQ = uint(meta[11]), S5_KS = uint(meta[12]), S5_KB = uint(meta[13]);
        \\const uint S5_VQ = uint(meta[14]), S5_VS = uint(meta[15]), S5_VB = uint(meta[16]);
        \\#define S5_PAGE(t, off) (slab + size_t((t) >> 3) * size_t(S5_PG) + size_t(off))
        \\#define S5_QP(t, off) ((const device uint32_t*)S5_PAGE(t, off) + size_t((t) & 7) * kv_word_stride)
        \\#define S5_SP(t, off) ((const device bfloat16_t*)S5_PAGE(t, off) + size_t((t) & 7) * kv_grp_stride)
        \\#define S5_KS_AT(t) S5_SP(t, S5_KS)[size_t(grp_idx)]
        \\#define S5_KB_AT(t) S5_SP(t, S5_KB)[size_t(grp_idx)]
        \\#define S5_VS_AT(t) S5_SP(t, S5_VS)[size_t(grp_idx)]
        \\#define S5_VB_AT(t) S5_SP(t, S5_VB)[size_t(grp_idx)]
        \\#define S5_KQ_ROW(t) S5_QP(t, S5_KQ)
        \\#define S5_VQ_ROW(t) S5_QP(t, S5_VQ)
        \\#define S5_KQ_DFLT S5_QP(0, S5_KQ)
        \\#define S5_VQ_DFLT S5_QP(0, S5_VQ)
        \\#else
        \\#define S5_KS_AT(t) k_s[size_t(t) * kv_grp_stride + size_t(grp_idx)]
        \\#define S5_KB_AT(t) k_b[size_t(t) * kv_grp_stride + size_t(grp_idx)]
        \\#define S5_VS_AT(t) v_s[size_t(t) * kv_grp_stride + size_t(grp_idx)]
        \\#define S5_VB_AT(t) v_b[size_t(t) * kv_grp_stride + size_t(grp_idx)]
        \\#define S5_KQ_ROW(t) (k_q + size_t(t) * kv_word_stride)
        \\#define S5_VQ_ROW(t) (v_q + size_t(t) * kv_word_stride)
        \\#define S5_KQ_DFLT k_q
        \\#define S5_VQ_DFLT v_q
        \\#endif
        \\#endif
        \\int iter_begin = 0, iter_end = 0, iter_step = KT;
        \\int range_c0 = 0;
        \\const int meta_row = g * T + l;
        \\if (SPARSE) {
        \\  const int reg_count = counts[meta_row];
        \\  iter_begin = sp_idx * slots_per_split;
        \\  iter_end = metal::min(reg_count, iter_begin + slots_per_split);
        \\  iter_step = KT / rsize;
        \\} else {
        \\  const int pos = p0 + l;
        \\  const int c0 = (window < 0) ? 0 : (window > 0 ? metal::max(0, pos - window + 1) : 0);
        \\  const int c1 = (window < 0) ? (N_kv - 1) : metal::min(pos, N_kv - 1);
        \\  const int full_total = (c1 >= c0) ? (c1 - c0 + 1) : 0;
        \\  range_c0 = c0;
        \\  iter_begin = sp_idx * slots_per_split;
        \\  iter_end = metal::min(full_total, iter_begin + slots_per_split);
        \\  iter_step = KT;
        \\}
        \\for (int it = iter_begin; it < iter_end; it += iter_step) {
        \\  if (tid < uint(KT)) {
        \\    int tok = -1;
        \\    if (SPARSE) {
        \\      const int slot = it + int(tid) / rsize;
        \\      const int off = int(tid) % rsize;
        \\      if (slot < iter_end) {
        \\        const int entry = packed[size_t(meta_row) * size_t(topk_stride) + size_t(slot)];
        \\        const int phys = entry & 0xFFFFFF;
        \\        const int valid = entry >> 24;
        \\        const int cand = phys * rsize + off;
        \\#ifdef S5_SLAB
        \\        if (entry >= 0 && off < valid && phys < N_kv) tok = cand;
        \\#else
        \\        if (entry >= 0 && off < valid && cand < N_kv) tok = cand;
        \\#endif
        \\      }
        \\    } else {
        \\      const int idx = it + int(tid);
        \\      if (idx < iter_end) {
        \\        const int logical = range_c0 + idx;
        \\        tok = (ring_len > 0) ? ((start_slot + logical) % ring_len) : logical;
        \\      }
        \\    }
        \\    rsrc[tid] = tok;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  const int ra = rsrc[r0], rb = rsrc[r0 + 8];
        \\#ifdef S5_SYM_I8
        \\  const float ksa0 = (ra >= 0) ? S5_KS_AT(ra, grp0) : 0.0f;
        \\  const float ksa1 = (ra >= 0) ? S5_KS_AT(ra, grp0 + 1) : 0.0f;
        \\  const float ksb0 = (rb >= 0) ? S5_KS_AT(rb, grp0) : 0.0f;
        \\  const float ksb1 = (rb >= 0) ? S5_KS_AT(rb, grp0 + 1) : 0.0f;
        \\  const device uint32_t* kqa = (ra >= 0) ? S5_KQ_ROW(ra) : S5_KQ_DFLT;
        \\  const device uint32_t* kqb = (rb >= 0) ? S5_KQ_ROW(rb) : S5_KQ_DFLT;
        \\  bfloat16_t kf[16];
        \\  #pragma clang loop unroll(full)
        \\  for (int fg = 0; fg < 4; ++fg) {
        \\    const int src = (fg & 1) ? rb : ra;
        \\    const int col0 = col_base + (fg >> 1) * 16 + int(c0f);
        \\    const float sc = (fg & 1) ? ((fg >= 2) ? ksb1 : ksb0) : ((fg >= 2) ? ksa1 : ksa0);
        \\    metal::vec<bfloat16_t, 4> bv = metal::vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        \\    if (src >= 0) bv = s5_deq4_sym_i8_bf16((fg & 1) ? kqb : kqa, col0, sc);
        \\    kf[fg * 4 + 0] = bv[0]; kf[fg * 4 + 1] = bv[1]; kf[fg * 4 + 2] = bv[2]; kf[fg * 4 + 3] = bv[3];
        \\  }
        \\#else
        \\  const bfloat16_t ksa = (ra >= 0) ? S5_KS_AT(ra) : bfloat16_t(0.0f);
        \\  const bfloat16_t kba = (ra >= 0) ? S5_KB_AT(ra) : bfloat16_t(0.0f);
        \\  const bfloat16_t ksb = (rb >= 0) ? S5_KS_AT(rb) : bfloat16_t(0.0f);
        \\  const bfloat16_t kbb = (rb >= 0) ? S5_KB_AT(rb) : bfloat16_t(0.0f);
        \\  const device uint32_t* kqa = (ra >= 0) ? S5_KQ_ROW(ra) : S5_KQ_DFLT;
        \\  const device uint32_t* kqb = (rb >= 0) ? S5_KQ_ROW(rb) : S5_KQ_DFLT;
        \\  bfloat16_t kf[16];
        \\  #pragma clang loop unroll(full)
        \\  for (int fg = 0; fg < 4; ++fg) {
        \\    const int src = (fg & 1) ? rb : ra;
        \\    const int col0 = col_base + (fg >> 1) * 16 + int(c0f);
        \\    metal::vec<bfloat16_t, 4> bv = metal::vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        \\    if (src >= 0) bv = s5_deq4_bf16((fg & 1) ? kqb : kqa, col0, (fg & 1) ? ksb : ksa, (fg & 1) ? kbb : kba, BITS);
        \\    kf[fg * 4 + 0] = bv[0]; kf[fg * 4 + 1] = bv[1]; kf[fg * 4 + 2] = bv[2]; kf[fg * 4 + 3] = bv[3];
        \\  }
        \\#endif
        \\  float s[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        \\  s5_nax_mma<16, 32>(s, kf, qf);
        \\  threadgroup float* sp0 = sp + (int(sg) * KT + int(r0)) * SP_STRIDE + int(c0f);
        \\  threadgroup float* sp1 = sp0 + 8 * SP_STRIDE;
        \\  *(threadgroup float2*)(sp0 + 0) = float2(s[0], s[1]);
        \\  *(threadgroup float2*)(sp0 + 2) = float2(s[2], s[3]);
        \\  *(threadgroup float2*)(sp1 + 0) = float2(s[4], s[5]);
        \\  *(threadgroup float2*)(sp1 + 2) = float2(s[6], s[7]);
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (soft) {
        \\    float sv[4], tmax = -INFINITY;
        \\    constexpr int SP_STEP = KT * SP_STRIDE;
        \\    #pragma clang loop unroll(full)
        \\    for (int jj = 0; jj < 4; ++jj) {
        \\      const int j = sub + jj * 4;
        \\      float v_sc = -INFINITY;
        \\      if (rsrc[j] >= 0) {
        \\        const threadgroup float* spp = sp + j * SP_STRIDE + hh;
        \\        float a = 0.0f;
        \\        #pragma clang loop unroll(full)
        \\        for (int sgi = 0; sgi < NSG; ++sgi) a += spp[sgi * SP_STEP];
        \\        v_sc = a * scale2;
        \\      }
        \\      sv[jj] = v_sc;
        \\      tmax = metal::max(tmax, v_sc);
        \\    }
        \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
        \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));
        \\    const float mn = metal::max(m, tmax);
        \\    const bool empty_all = (mn == -INFINITY);
        \\    const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
        \\    float psum = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int jj = 0; jj < 4; ++jj) {
        \\      const int j = sub + jj * 4;
        \\      const float p = (!empty_all && sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
        \\      const bfloat16_t hi = bfloat16_t(p);
        \\      psum += p;
        \\      ph[hh * PF_STR + j] = hi;
        \\      pl[hh * PF_STR + j] = bfloat16_t(p - float(hi));
        \\    }
        \\    psum += metal::simd_shuffle_xor(psum, ushort(2));
        \\    psum += metal::simd_shuffle_xor(psum, ushort(1));
        \\    lsum = lsum * corr + psum;
        \\    m = mn;
        \\    if (sub == 0) cr[hh] = corr;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  const float cr0 = cr[int(r0)], cr1 = cr[int(r0) + 8];
        \\  if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
        \\    #pragma clang loop unroll(full)
        \\    for (int f = 0; f < 2; ++f) {
        \\      o[f * 8 + 0] *= cr0; o[f * 8 + 1] *= cr0; o[f * 8 + 2] *= cr0; o[f * 8 + 3] *= cr0;
        \\      o[f * 8 + 4] *= cr1; o[f * 8 + 5] *= cr1; o[f * 8 + 6] *= cr1; o[f * 8 + 7] *= cr1;
        \\    }
        \\  }
        \\#ifdef S5_SYM_I8
        \\  const float vsa0 = (ra >= 0) ? S5_VS_AT(ra, grp0) : 0.0f;
        \\  const float vsa1 = (ra >= 0) ? S5_VS_AT(ra, grp0 + 1) : 0.0f;
        \\  const float vsb0 = (rb >= 0) ? S5_VS_AT(rb, grp0) : 0.0f;
        \\  const float vsb1 = (rb >= 0) ? S5_VS_AT(rb, grp0 + 1) : 0.0f;
        \\  const device uint32_t* vqa = (ra >= 0) ? S5_VQ_ROW(ra) : S5_VQ_DFLT;
        \\  const device uint32_t* vqb = (rb >= 0) ? S5_VQ_ROW(rb) : S5_VQ_DFLT;
        \\  bfloat16_t vf[16];
        \\  #pragma clang loop unroll(full)
        \\  for (int fg = 0; fg < 4; ++fg) {
        \\    const int src = (fg & 1) ? rb : ra;
        \\    const int col0 = col_base + (fg >> 1) * 16 + int(c0f);
        \\    const float sc = (fg & 1) ? ((fg >= 2) ? vsb1 : vsb0) : ((fg >= 2) ? vsa1 : vsa0);
        \\    metal::vec<bfloat16_t, 4> bv = metal::vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        \\    if (src >= 0) bv = s5_deq4_sym_i8_bf16((fg & 1) ? vqb : vqa, col0, sc);
        \\    vf[fg * 4 + 0] = bv[0]; vf[fg * 4 + 1] = bv[1]; vf[fg * 4 + 2] = bv[2]; vf[fg * 4 + 3] = bv[3];
        \\  }
        \\#else
        \\  const bfloat16_t vsa = (ra >= 0) ? S5_VS_AT(ra) : bfloat16_t(0.0f);
        \\  const bfloat16_t vba = (ra >= 0) ? S5_VB_AT(ra) : bfloat16_t(0.0f);
        \\  const bfloat16_t vsb = (rb >= 0) ? S5_VS_AT(rb) : bfloat16_t(0.0f);
        \\  const bfloat16_t vbb = (rb >= 0) ? S5_VB_AT(rb) : bfloat16_t(0.0f);
        \\  const device uint32_t* vqa = (ra >= 0) ? S5_VQ_ROW(ra) : S5_VQ_DFLT;
        \\  const device uint32_t* vqb = (rb >= 0) ? S5_VQ_ROW(rb) : S5_VQ_DFLT;
        \\  bfloat16_t vf[16];
        \\  #pragma clang loop unroll(full)
        \\  for (int fg = 0; fg < 4; ++fg) {
        \\    const int src = (fg & 1) ? rb : ra;
        \\    const int col0 = col_base + (fg >> 1) * 16 + int(c0f);
        \\    metal::vec<bfloat16_t, 4> bv = metal::vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        \\    if (src >= 0) bv = s5_deq4_bf16((fg & 1) ? vqb : vqa, col0, (fg & 1) ? vsb : vsa, (fg & 1) ? vbb : vba, BITS);
        \\    vf[fg * 4 + 0] = bv[0]; vf[fg * 4 + 1] = bv[1]; vf[fg * 4 + 2] = bv[2]; vf[fg * 4 + 3] = bv[3];
        \\  }
        \\#endif
        \\  const metal::vec<bfloat16_t, 4> ah0 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(ph + int(r0) * PF_STR + int(c0f));
        \\  const metal::vec<bfloat16_t, 4> ah1 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(ph + (int(r0) + 8) * PF_STR + int(c0f));
        \\  const metal::vec<bfloat16_t, 4> al0 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(pl + int(r0) * PF_STR + int(c0f));
        \\  const metal::vec<bfloat16_t, 4> al1 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(pl + (int(r0) + 8) * PF_STR + int(c0f));
        \\  const bfloat16_t ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
        \\  const bfloat16_t al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
        \\  s5_nax_mma<32, 16>(o, al, vf);
        \\  s5_nax_mma<32, 16>(o, ah, vf);
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\if (soft && sub == 0) {
        \\  rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        \\  if (SPLIT && hh < HPG) {
        \\    lse[(size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + hh)] =
        \\        (lsum > 0.0f) ? (m * LN2 + metal::log(lsum)) : -INFINITY;
        \\  }
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\#pragma clang loop unroll(full)
        \\for (int hs = 0; hs < 2; ++hs) {
        \\  const int lh = int(r0) + hs * 8;
        \\  if (lh < HPG) {
        \\    const float inv = rl[lh];
        \\    const size_t head_off = ((size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + lh)) * size_t(D) + size_t(d0 + int(c0f));
        \\#ifdef SUSHI_METALLIB
        \\    #pragma clang loop unroll(full)
        \\    for (int f = 0; f < 2; ++f) {
        \\      sushi_fc_st(out, head_off + size_t(f * 16 + 0), o[f * 8 + hs * 4 + 0] * inv, OT_DT);
        \\      sushi_fc_st(out, head_off + size_t(f * 16 + 1), o[f * 8 + hs * 4 + 1] * inv, OT_DT);
        \\      sushi_fc_st(out, head_off + size_t(f * 16 + 2), o[f * 8 + hs * 4 + 2] * inv, OT_DT);
        \\      sushi_fc_st(out, head_off + size_t(f * 16 + 3), o[f * 8 + hs * 4 + 3] * inv, OT_DT);
        \\    }
        \\#else
        \\    device OT* dst = out + head_off;
        \\    #pragma clang loop unroll(full)
        \\    for (int f = 0; f < 2; ++f) {
        \\      dst[f * 16 + 0] = static_cast<OT>(o[f * 8 + hs * 4 + 0] * inv);
        \\      dst[f * 16 + 1] = static_cast<OT>(o[f * 8 + hs * 4 + 1] * inv);
        \\      dst[f * 16 + 2] = static_cast<OT>(o[f * 8 + hs * 4 + 2] * inv);
        \\      dst[f * 16 + 3] = static_cast<OT>(o[f * 8 + hs * 4 + 3] * inv);
        \\    }
        \\#endif
        \\  }
        \\}
        \\#ifdef S5_SYM_I8
        \\#undef S5_KS_AT
        \\#undef S5_VS_AT
        \\#undef S5_KQ_ROW
        \\#undef S5_VQ_ROW
        \\#undef S5_KQ_DFLT
        \\#undef S5_VQ_DFLT
        \\#undef S5_SYM_I8
        \\#else
        \\#undef S5_KS_AT
        \\#undef S5_KB_AT
        \\#undef S5_VS_AT
        \\#undef S5_VB_AT
        \\#undef S5_KQ_ROW
        \\#undef S5_VQ_ROW
        \\#undef S5_KQ_DFLT
        \\#undef S5_VQ_DFLT
        \\#ifdef S5_SLAB
        \\#undef S5_PAGE
        \\#undef S5_QP
        \\#undef S5_SP
        \\#undef S5_SLAB
        \\#endif
        \\#endif
    ;
    pub const simd_quant_source: [:0]const u8 =
        \\constexpr int HB = 16;
        \\constexpr int KT = 16;
        \\constexpr int RT = 2, KC = 2, DT = 4;
        \\constexpr int KT_PAD = KT + 1;
        \\constexpr int PF_STR = KT + 2;
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\constexpr float LN2 = 0.6931471805599453f;
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int g = int(threadgroup_position_in_grid.x);
        \\const int l = int(threadgroup_position_in_grid.y);
        \\const int sp_idx = int(threadgroup_position_in_grid.z);
        \\const int T = q_shape[0];
        \\const int H = q_shape[1];
        \\const int D = NSG * 32;
        \\const int p0 = meta[0], window = meta[1], N_kv = meta[2], rsize = meta[3];
        \\const float scale2 = as_type<float>(meta[4]) * LOG2E;
        \\const int slots_per_split = meta[5], topk_stride = meta[6];
        \\const int start_slot = meta[8], ring_len = meta[9];
        \\const int h0 = g * HPG;
        \\const int d0 = int(sg) * 32;
        \\const short2 rc = s5_simd_coord(lane);
        \\const int fn = int(rc.x), fm = int(rc.y);
        \\threadgroup float sp[NSG * HB * KT_PAD];
        \\threadgroup float pf[HB * PF_STR];
        \\threadgroup float cr[HB], rl[HB];
        \\threadgroup int rsrc[KT];
        \\const int hh = int(tid) >> 2, sub = int(tid) & 3;
        \\const bool soft = int(tid) < HB * 4;
        \\float m = -INFINITY, lsum = 0.0f;
        \\float2 qf[RT][DT];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < RT; ++r) {
        \\  const int lh = r * 8 + fm;
        \\  const size_t qrow = (size_t(l) * size_t(H) + size_t(h0 + (lh < HPG ? lh : 0))) * size_t(D) + size_t(d0);
        \\  #pragma clang loop unroll(full)
        \\  for (int d = 0; d < DT; ++d) {
        \\    const int ch = d * 8 + fn;
        \\    if (lh < HPG) {
        \\      const uint packed2 = *(const device uint*)(q + qrow + size_t(ch));
        \\      qf[r][d] = s5_bf16_u1_f2(packed2);
        \\    } else {
        \\      qf[r][d] = float2(0.0f);
        \\    }
        \\  }
        \\}
        \\float2 o[RT][DT];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < RT; ++r)
        \\  #pragma clang loop unroll(full)
        \\  for (int d = 0; d < DT; ++d) o[r][d] = float2(0.0f);
        \\const int col_base = g * D + d0;
        \\#ifdef S5_SYM_I8
        \\const int grp0 = g * (D / 16) + int(sg) * 2;
        \\const size_t kv_grp_stride = size_t(G) * size_t(D / 16);
        \\const size_t kv_word_stride = (size_t(G) * size_t(D)) >> 2;
        \\#define S5_KS_AT(t, gi) float(k_s[size_t(t) * kv_grp_stride + size_t(gi)])
        \\#define S5_VS_AT(t, gi) float(v_s[size_t(t) * kv_grp_stride + size_t(gi)])
        \\#define S5_KQ_ROW(t) (k_q + size_t(t) * kv_word_stride)
        \\#define S5_VQ_ROW(t) (v_q + size_t(t) * kv_word_stride)
        \\#define S5_KQ_DFLT k_q
        \\#define S5_VQ_DFLT v_q
        \\#else
        \\const int grp_idx = g * (D / 64) + (int(sg) >> 1);
        \\const size_t kv_grp_stride = size_t(G) * size_t(D / 64);
        \\const size_t kv_word_stride = (size_t(G) * size_t(D) * size_t(BITS)) >> 5;
        \\#ifdef S5_SLAB
        \\const uint S5_PG = uint(meta[10]);
        \\const uint S5_KQ = uint(meta[11]), S5_KS = uint(meta[12]), S5_KB = uint(meta[13]);
        \\const uint S5_VQ = uint(meta[14]), S5_VS = uint(meta[15]), S5_VB = uint(meta[16]);
        \\#define S5_PAGE(t, off) (slab + size_t((t) >> 3) * size_t(S5_PG) + size_t(off))
        \\#define S5_QP(t, off) ((const device uint32_t*)S5_PAGE(t, off) + size_t((t) & 7) * kv_word_stride)
        \\#define S5_SP(t, off) ((const device bfloat16_t*)S5_PAGE(t, off) + size_t((t) & 7) * kv_grp_stride)
        \\#define S5_KS_AT(t) S5_SP(t, S5_KS)[size_t(grp_idx)]
        \\#define S5_KB_AT(t) S5_SP(t, S5_KB)[size_t(grp_idx)]
        \\#define S5_VS_AT(t) S5_SP(t, S5_VS)[size_t(grp_idx)]
        \\#define S5_VB_AT(t) S5_SP(t, S5_VB)[size_t(grp_idx)]
        \\#define S5_KQ_ROW(t) S5_QP(t, S5_KQ)
        \\#define S5_VQ_ROW(t) S5_QP(t, S5_VQ)
        \\#define S5_KQ_DFLT S5_QP(0, S5_KQ)
        \\#define S5_VQ_DFLT S5_QP(0, S5_VQ)
        \\#else
        \\#define S5_KS_AT(t) k_s[size_t(t) * kv_grp_stride + size_t(grp_idx)]
        \\#define S5_KB_AT(t) k_b[size_t(t) * kv_grp_stride + size_t(grp_idx)]
        \\#define S5_VS_AT(t) v_s[size_t(t) * kv_grp_stride + size_t(grp_idx)]
        \\#define S5_VB_AT(t) v_b[size_t(t) * kv_grp_stride + size_t(grp_idx)]
        \\#define S5_KQ_ROW(t) (k_q + size_t(t) * kv_word_stride)
        \\#define S5_VQ_ROW(t) (v_q + size_t(t) * kv_word_stride)
        \\#define S5_KQ_DFLT k_q
        \\#define S5_VQ_DFLT v_q
        \\#endif
        \\#endif
        \\int iter_begin = 0, iter_end = 0, iter_step = KT;
        \\int range_c0 = 0;
        \\const int meta_row = g * T + l;
        \\if (SPARSE) {
        \\  const int reg_count = counts[meta_row];
        \\  iter_begin = sp_idx * slots_per_split;
        \\  iter_end = metal::min(reg_count, iter_begin + slots_per_split);
        \\  iter_step = KT / rsize;
        \\} else {
        \\  const int pos = p0 + l;
        \\  const int c0 = (window < 0) ? 0 : (window > 0 ? metal::max(0, pos - window + 1) : 0);
        \\  const int c1 = (window < 0) ? (N_kv - 1) : metal::min(pos, N_kv - 1);
        \\  const int full_total = (c1 >= c0) ? (c1 - c0 + 1) : 0;
        \\  range_c0 = c0;
        \\  iter_begin = sp_idx * slots_per_split;
        \\  iter_end = metal::min(full_total, iter_begin + slots_per_split);
        \\  iter_step = KT;
        \\}
        \\for (int it = iter_begin; it < iter_end; it += iter_step) {
        \\  if (tid < uint(KT)) {
        \\    int tok = -1;
        \\    if (SPARSE) {
        \\      const int slot = it + int(tid) / rsize;
        \\      const int off = int(tid) % rsize;
        \\      if (slot < iter_end) {
        \\        const int entry = packed[size_t(meta_row) * size_t(topk_stride) + size_t(slot)];
        \\        const int phys = entry & 0xFFFFFF;
        \\        const int valid = entry >> 24;
        \\        const int cand = phys * rsize + off;
        \\#ifdef S5_SLAB
        \\        if (entry >= 0 && off < valid && phys < N_kv) tok = cand;
        \\#else
        \\        if (entry >= 0 && off < valid && cand < N_kv) tok = cand;
        \\#endif
        \\      }
        \\    } else {
        \\      const int idx = it + int(tid);
        \\      if (idx < iter_end) {
        \\        const int logical = range_c0 + idx;
        \\        tok = (ring_len > 0) ? ((start_slot + logical) % ring_len) : logical;
        \\      }
        \\    }
        \\    rsrc[tid] = tok;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float2 sc[RT][KC];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < RT; ++r)
        \\    #pragma clang loop unroll(full)
        \\    for (int c = 0; c < KC; ++c) sc[r][c] = float2(0.0f);
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < KC; ++c) {
        \\    const int k0 = rsrc[c * 8 + fn], k1 = rsrc[c * 8 + fn + 1];
        \\#ifdef S5_SYM_I8
        \\    const float ks0_0 = (k0 >= 0) ? S5_KS_AT(k0, grp0) : 0.0f;
        \\    const float ks0_1 = (k0 >= 0) ? S5_KS_AT(k0, grp0 + 1) : 0.0f;
        \\    const float ks1_0 = (k1 >= 0) ? S5_KS_AT(k1, grp0) : 0.0f;
        \\    const float ks1_1 = (k1 >= 0) ? S5_KS_AT(k1, grp0 + 1) : 0.0f;
        \\    const device uint32_t* kq0 = (k0 >= 0) ? S5_KQ_ROW(k0) : S5_KQ_DFLT;
        \\    const device uint32_t* kq1 = (k1 >= 0) ? S5_KQ_ROW(k1) : S5_KQ_DFLT;
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) {
        \\      const int col = col_base + d * 8 + fm;
        \\      const float kv0 = (k0 >= 0) ? s5_deq1_sym_i8_f32(kq0, col, (d < 2) ? ks0_0 : ks0_1) : 0.0f;
        \\      const float kv1 = (k1 >= 0) ? s5_deq1_sym_i8_f32(kq1, col, (d < 2) ? ks1_0 : ks1_1) : 0.0f;
        \\      const float2 kt = float2(kv0, kv1);
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < RT; ++r) s5_simd_mma(sc[r][c], qf[r][d], kt);
        \\    }
        \\#else
        \\    const bfloat16_t ks0 = (k0 >= 0) ? S5_KS_AT(k0) : bfloat16_t(0.0f);
        \\    const bfloat16_t kb0 = (k0 >= 0) ? S5_KB_AT(k0) : bfloat16_t(0.0f);
        \\    const bfloat16_t ks1 = (k1 >= 0) ? S5_KS_AT(k1) : bfloat16_t(0.0f);
        \\    const bfloat16_t kb1 = (k1 >= 0) ? S5_KB_AT(k1) : bfloat16_t(0.0f);
        \\    const device uint32_t* kq0 = (k0 >= 0) ? S5_KQ_ROW(k0) : S5_KQ_DFLT;
        \\    const device uint32_t* kq1 = (k1 >= 0) ? S5_KQ_ROW(k1) : S5_KQ_DFLT;
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) {
        \\      const int col = col_base + d * 8 + fm;
        \\      const float kv0 = (k0 >= 0) ? s5_deq1_f32(kq0, col, ks0, kb0, BITS) : 0.0f;
        \\      const float kv1 = (k1 >= 0) ? s5_deq1_f32(kq1, col, ks1, kb1, BITS) : 0.0f;
        \\      const float2 kt = float2(kv0, kv1);
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < RT; ++r) s5_simd_mma(sc[r][c], qf[r][d], kt);
        \\    }
        \\#endif
        \\  }
        \\  threadgroup float* sp_sg = sp + int(sg) * HB * KT_PAD;
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < RT; ++r)
        \\    #pragma clang loop unroll(full)
        \\    for (int c = 0; c < KC; ++c) {
        \\      const int hr = r * 8 + fm;
        \\      const int kc = c * 8 + fn;
        \\      sp_sg[hr * KT_PAD + kc + 0] = sc[r][c].x;
        \\      sp_sg[hr * KT_PAD + kc + 1] = sc[r][c].y;
        \\    }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (soft) {
        \\    float sv[4], tmax = -INFINITY;
        \\    constexpr int SP_STEP = HB * KT_PAD;
        \\    #pragma clang loop unroll(full)
        \\    for (int jj = 0; jj < 4; ++jj) {
        \\      const int j = sub + jj * 4;
        \\      float v_sc = -INFINITY;
        \\      if (rsrc[j] >= 0) {
        \\        const threadgroup float* spp = sp + hh * KT_PAD + j;
        \\        float a = 0.0f;
        \\        #pragma clang loop unroll(full)
        \\        for (int sgi = 0; sgi < NSG; ++sgi) a += spp[sgi * SP_STEP];
        \\        v_sc = a * scale2;
        \\      }
        \\      sv[jj] = v_sc;
        \\      tmax = metal::max(tmax, v_sc);
        \\    }
        \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
        \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));
        \\    const float mn = metal::max(m, tmax);
        \\    const bool empty_all = (mn == -INFINITY);
        \\    const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
        \\    float psum = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int jj = 0; jj < 4; ++jj) {
        \\      const int j = sub + jj * 4;
        \\      const float p = (!empty_all && sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
        \\      psum += p;
        \\      pf[hh * PF_STR + j] = p;
        \\    }
        \\    psum += metal::simd_shuffle_xor(psum, ushort(2));
        \\    psum += metal::simd_shuffle_xor(psum, ushort(1));
        \\    lsum = lsum * corr + psum;
        \\    m = mn;
        \\    if (sub == 0) cr[hh] = corr;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < RT; ++r) {
        \\    const float crr = cr[r * 8 + fm];
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) o[r][d] *= crr;
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < KC; ++c) {
        \\    const int kv_row = rsrc[c * 8 + fm];
        \\#ifdef S5_SYM_I8
        \\    const float vs0 = (kv_row >= 0) ? S5_VS_AT(kv_row, grp0) : 0.0f;
        \\    const float vs1 = (kv_row >= 0) ? S5_VS_AT(kv_row, grp0 + 1) : 0.0f;
        \\    const device uint32_t* vq = (kv_row >= 0) ? S5_VQ_ROW(kv_row) : S5_VQ_DFLT;
        \\    float2 pa[RT];
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < RT; ++r) {
        \\      const int hr = r * 8 + fm;
        \\      pa[r] = float2(pf[hr * PF_STR + c * 8 + fn], pf[hr * PF_STR + c * 8 + fn + 1]);
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) {
        \\      const int col = col_base + d * 8 + fn;
        \\      const float2 vf = (kv_row >= 0) ? s5_deq2_sym_i8_f32(vq, col, (d < 2) ? vs0 : vs1) : float2(0.0f);
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < RT; ++r) s5_simd_mma(o[r][d], pa[r], vf);
        \\    }
        \\#else
        \\    const bfloat16_t vs = (kv_row >= 0) ? S5_VS_AT(kv_row) : bfloat16_t(0.0f);
        \\    const bfloat16_t vb = (kv_row >= 0) ? S5_VB_AT(kv_row) : bfloat16_t(0.0f);
        \\    const device uint32_t* vq = (kv_row >= 0) ? S5_VQ_ROW(kv_row) : S5_VQ_DFLT;
        \\    float2 pa[RT];
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < RT; ++r) {
        \\      const int hr = r * 8 + fm;
        \\      pa[r] = float2(pf[hr * PF_STR + c * 8 + fn], pf[hr * PF_STR + c * 8 + fn + 1]);
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) {
        \\      const int col = col_base + d * 8 + fn;
        \\      const float2 vf = (kv_row >= 0) ? s5_deq2_f32(vq, col, vs, vb, BITS) : float2(0.0f);
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < RT; ++r) s5_simd_mma(o[r][d], pa[r], vf);
        \\    }
        \\#endif
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\if (soft && sub == 0) {
        \\  rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        \\  if (SPLIT && hh < HPG) {
        \\    lse[(size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + hh)] =
        \\        (lsum > 0.0f) ? (m * LN2 + metal::log(lsum)) : -INFINITY;
        \\  }
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < RT; ++r) {
        \\  const int lh = r * 8 + fm;
        \\  if (lh < HPG) {
        \\    const float inv = rl[lh];
        \\    const size_t head_off = ((size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + lh)) * size_t(D) + size_t(d0);
        \\#ifdef SUSHI_METALLIB
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) {
        \\      const int ch = d * 8 + fn;
        \\      sushi_fc_st(out, head_off + size_t(ch + 0), o[r][d].x * inv, OT_DT);
        \\      sushi_fc_st(out, head_off + size_t(ch + 1), o[r][d].y * inv, OT_DT);
        \\    }
        \\#else
        \\    device OT* dst = out + head_off;
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) {
        \\      const int ch = d * 8 + fn;
        \\      dst[ch + 0] = static_cast<OT>(o[r][d].x * inv);
        \\      dst[ch + 1] = static_cast<OT>(o[r][d].y * inv);
        \\    }
        \\#endif
        \\  }
        \\}
        \\#ifdef S5_SYM_I8
        \\#undef S5_KS_AT
        \\#undef S5_VS_AT
        \\#undef S5_KQ_ROW
        \\#undef S5_VQ_ROW
        \\#undef S5_KQ_DFLT
        \\#undef S5_VQ_DFLT
        \\#undef S5_SYM_I8
        \\#else
        \\#undef S5_KS_AT
        \\#undef S5_KB_AT
        \\#undef S5_VS_AT
        \\#undef S5_VB_AT
        \\#undef S5_KQ_ROW
        \\#undef S5_VQ_ROW
        \\#undef S5_KQ_DFLT
        \\#undef S5_VQ_DFLT
        \\#ifdef S5_SLAB
        \\#undef S5_PAGE
        \\#undef S5_QP
        \\#undef S5_SP
        \\#undef S5_SLAB
        \\#endif
        \\#endif
    ;
    pub const merge_source: [:0]const u8 =
        \\constexpr uint TG = 64u;
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint h = threadgroup_position_in_grid.y;
        \\const uint t = threadgroup_position_in_grid.z;
        \\const uint S = uint(partial_lse_shape[0]);
        \\const uint T = uint(partial_lse_shape[1]);
        \\const uint H = uint(partial_lse_shape[2]);
        \\threadgroup float w_s[64];
        \\threadgroup float inv_tot[1];
        \\if (tid == 0u) {
        \\  float peak = -INFINITY;
        \\  for (uint s = 0u; s < S; ++s) {
        \\    const float lv = partial_lse[(size_t(s) * size_t(T) + size_t(t)) * size_t(H) + size_t(h)];
        \\    if (metal::isfinite(lv)) peak = metal::max(peak, lv);
        \\  }
        \\  const bool peak_fin = metal::isfinite(peak);
        \\  float tot = 0.0f;
        \\  for (uint s = 0u; s < S; ++s) {
        \\    const float lv = partial_lse[(size_t(s) * size_t(T) + size_t(t)) * size_t(H) + size_t(h)];
        \\    const float w = (peak_fin && metal::isfinite(lv)) ? metal::precise::exp(lv - peak) : 0.0f;
        \\    w_s[s] = w;
        \\    tot += w;
        \\  }
        \\  inv_tot[0] = (tot > 0.0f) ? (1.0f / metal::max(tot, 1e-20f)) : 0.0f;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float inv = inv_tot[0];
        \\device bfloat16_t* dst = out + (size_t(t) * size_t(H) + size_t(h)) * size_t(D);
        \\for (uint d = tid; d < uint(D); d += TG) {
        \\  float acc = 0.0f;
        \\  for (uint s = 0u; s < S; ++s) {
        \\    if (w_s[s] > 0.0f) {
        \\      const size_t off = ((size_t(s) * size_t(T) + size_t(t)) * size_t(H) + size_t(h)) * size_t(D) + size_t(d);
        \\      acc += partial_out[off] * w_s[s];
        \\    }
        \\  }
        \\  dst[d] = static_cast<bfloat16_t>(acc * inv);
        \\}
    ;
    pub const nax_slab_source: [:0]const u8 = "#define S5_SLAB\n" ++ nax_source;
    pub const simd_slab_source: [:0]const u8 = "#define S5_SLAB\n" ++ simd_source;
    pub const nax_quant_slab_source: [:0]const u8 = "#define S5_SLAB\n" ++ nax_quant_source;
    pub const simd_quant_slab_source: [:0]const u8 = "#define S5_SLAB\n" ++ simd_quant_source;
    pub const nax_sym_i8_source: [:0]const u8 = "#define S5_SYM_I8\n" ++ nax_quant_source;
    pub const simd_sym_i8_source: [:0]const u8 = "#define S5_SYM_I8\n" ++ simd_quant_source;
    pub const slab_append_bf16_source: [:0]const u8 =
        \\const uint col = thread_position_in_grid.x;
        \\const uint r = thread_position_in_grid.y;
        \\if (col >= uint(COLS)) return;
        \\const uint p = uint(meta[0]) + r;
        \\const uint page_rel = (p >> 3) - uint(meta[1]);
        \\const size_t base = size_t(uint(tail[page_rel])) * size_t(uint(meta[2])) + size_t((p & 7u)) * size_t(COLS) * 2u + size_t(col) * 2u;
        \\const size_t s_off = size_t(r) * size_t(COLS) + size_t(col);
        \\*(device bfloat16_t*)(slab + base + size_t(uint(meta[3]))) = k_src[s_off];
        \\*(device bfloat16_t*)(slab + base + size_t(uint(meta[4]))) = v_src[s_off];
    ;
    pub const slab_append_q_source: [:0]const u8 =
        \\const uint x = thread_position_in_grid.x;
        \\const uint r = thread_position_in_grid.y;
        \\const uint p = uint(meta[0]) + r;
        \\const uint page_rel = (p >> 3) - uint(meta[1]);
        \\const size_t page = size_t(uint(tail[page_rel])) * size_t(uint(meta[2]));
        \\const size_t row = size_t(p & 7u);
        \\if (x < uint(WORDS)) {
        \\  const size_t q_off = size_t(r) * size_t(WORDS) + size_t(x);
        \\  *(device uint32_t*)(slab + page + size_t(uint(meta[3])) + (row * size_t(WORDS) + size_t(x)) * 4u) = k_q[q_off];
        \\  *(device uint32_t*)(slab + page + size_t(uint(meta[6])) + (row * size_t(WORDS) + size_t(x)) * 4u) = v_q[q_off];
        \\}
        \\if (x < uint(GROUPS)) {
        \\  const size_t g_off = size_t(r) * size_t(GROUPS) + size_t(x);
        \\  const size_t sb = (row * size_t(GROUPS) + size_t(x)) * 2u;
        \\  *(device bfloat16_t*)(slab + page + size_t(uint(meta[4])) + sb) = k_s[g_off];
        \\  *(device bfloat16_t*)(slab + page + size_t(uint(meta[5])) + sb) = k_b[g_off];
        \\  *(device bfloat16_t*)(slab + page + size_t(uint(meta[7])) + sb) = v_s[g_off];
        \\  *(device bfloat16_t*)(slab + page + size_t(uint(meta[8])) + sb) = v_b[g_off];
        \\}
    ;
};

// ── src/step5/step5_expert_mv.zig ──
pub const step5_expert_mv = struct {
    pub const vectors: usize = 4;
    pub const mv_source: [:0]const u8 =
        \\constexpr int TM = 4;
        \\constexpr int TN = 4;
        \\constexpr int BLOCK = 32 * TN;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint g = threadgroup_position_in_grid.x;
        \\const uint row0 = (threadgroup_position_in_grid.y * 4u + sg) * uint(TM);
        \\if (row0 >= uint(NDIM)) return;
        \\const uint expert = groups[g * 3u];
        \\const uint start = groups[g * 3u + 1u];
        \\const uint count = groups[g * 3u + 2u];
        \\if (count == 0u) return;
        \\const device bfloat16_t* mat = bank + ((size_t)expert * (size_t)NDIM + (size_t)row0) * (size_t)KDIM;
        \\int r_off[TM];
        \\#pragma clang loop unroll(full)
        \\for (int tm = 0; tm < TM; ++tm) r_off[tm] = (int(row0) + tm < NDIM) ? (tm * KDIM) : 0;
        \\#ifdef SUSHI_METALLIB
        \\size_t vec_off[NV];
        \\#pragma clang loop unroll(full)
        \\for (int v = 0; v < NV; ++v) {
        \\  const uint pick = start + (uint(v) < count ? uint(v) : 0u);
        \\  vec_off[v] = (size_t)picks[pick * 2u] * (size_t)KDIM;
        \\}
        \\#else
        \\const device T* vec[NV];
        \\#pragma clang loop unroll(full)
        \\for (int v = 0; v < NV; ++v) {
        \\  const uint pick = start + (uint(v) < count ? uint(v) : 0u);
        \\  vec[v] = rows + (size_t)picks[pick * 2u] * (size_t)KDIM;
        \\}
        \\#endif
        \\float result[NV][TM];
        \\#pragma clang loop unroll(full)
        \\for (int v = 0; v < NV; ++v)
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) result[v][tm] = 0.0f;
        \\const int n_iter = KDIM / BLOCK;
        \\int bn = int(lane) * TN;
        \\for (int i = 0; i < n_iter; ++i) {
        \\  float inter[TM][TN];
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm)
        \\    #pragma clang loop unroll(full)
        \\    for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = static_cast<float>(mat[r_off[tm] + bn + tn]);
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < NV; ++v) {
        \\    float coeff[TN];
        \\    #pragma clang loop unroll(full)
        \\#ifdef SUSHI_METALLIB
        \\    for (int tn = 0; tn < TN; ++tn) coeff[tn] = sushi_fc_ld(rows, vec_off[v] + size_t(bn + tn), T_DT);
        \\#else
        \\    for (int tn = 0; tn < TN; ++tn) coeff[tn] = static_cast<float>(vec[v][bn + tn]);
        \\#endif
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm)
        \\      #pragma clang loop unroll(full)
        \\      for (int tn = 0; tn < TN; ++tn) result[v][tm] += inter[tm][tn] * coeff[tn];
        \\  }
        \\  bn += BLOCK;
        \\}
        \\if (KDIM - n_iter * BLOCK > 0) {
        \\  float inter[TM][TN];
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm)
        \\    #pragma clang loop unroll(full)
        \\    for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = (bn + tn < KDIM) ? static_cast<float>(mat[r_off[tm] + bn + tn]) : 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < NV; ++v) {
        \\    float coeff[TN];
        \\    #pragma clang loop unroll(full)
        \\#ifdef SUSHI_METALLIB
        \\    for (int tn = 0; tn < TN; ++tn) coeff[tn] = (bn + tn < KDIM) ? sushi_fc_ld(rows, vec_off[v] + size_t(bn + tn), T_DT) : 0.0f;
        \\#else
        \\    for (int tn = 0; tn < TN; ++tn) coeff[tn] = (bn + tn < KDIM) ? static_cast<float>(vec[v][bn + tn]) : 0.0f;
        \\#endif
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm)
        \\      #pragma clang loop unroll(full)
        \\      for (int tn = 0; tn < TN; ++tn) result[v][tm] += inter[tm][tn] * coeff[tn];
        \\  }
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int v = 0; v < NV; ++v)
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) {
        \\    #pragma clang loop unroll(full)
        \\    for (ushort sn = 16; sn >= 1; sn >>= 1) result[v][tm] += metal::simd_shuffle_down(result[v][tm], sn);
        \\  }
        \\if (lane == 0u) {
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < NV; ++v) if (uint(v) < count) {
        \\#ifdef SUSHI_METALLIB
        \\    const size_t o_off = (size_t)picks[(start + uint(v)) * 2u + 1u] * (size_t)NDIM + (size_t)row0;
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      if (int(row0) + tm < NDIM) sushi_fc_st(out, o_off + size_t(tm), result[v][tm], OT_DT);
        \\    }
        \\#else
        \\    device OT* o = out + (size_t)picks[(start + uint(v)) * 2u + 1u] * (size_t)NDIM + (size_t)row0;
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      if (int(row0) + tm < NDIM) o[tm] = static_cast<OT>(result[v][tm]);
        \\    }
        \\#endif
        \\  }
        \\}
    ;
    pub const gate_up_source: [:0]const u8 =
        \\constexpr int TM = 4;
        \\constexpr int TN = 4;
        \\constexpr int BLOCK = 32 * TN;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint g = threadgroup_position_in_grid.x;
        \\const uint row0 = (threadgroup_position_in_grid.y * 4u + sg) * uint(TM);
        \\if (row0 >= uint(NDIM)) return;
        \\const uint expert = groups[g * 3u];
        \\const uint start = groups[g * 3u + 1u];
        \\const uint count = groups[g * 3u + 2u];
        \\if (count == 0u) return;
        \\const size_t mat_off = ((size_t)expert * (size_t)NDIM + (size_t)row0) * (size_t)KDIM;
        \\const device bfloat16_t* gmat = gate_bank + mat_off;
        \\const device bfloat16_t* umat = up_bank + mat_off;
        \\int r_off[TM];
        \\#pragma clang loop unroll(full)
        \\for (int tm = 0; tm < TM; ++tm) r_off[tm] = (int(row0) + tm < NDIM) ? (tm * KDIM) : 0;
        \\#ifdef SUSHI_METALLIB
        \\size_t vec_off[NV];
        \\#pragma clang loop unroll(full)
        \\for (int v = 0; v < NV; ++v) {
        \\  const uint pick = start + (uint(v) < count ? uint(v) : 0u);
        \\  vec_off[v] = (size_t)picks[pick * 2u] * (size_t)KDIM;
        \\}
        \\#else
        \\const device T* vec[NV];
        \\#pragma clang loop unroll(full)
        \\for (int v = 0; v < NV; ++v) {
        \\  const uint pick = start + (uint(v) < count ? uint(v) : 0u);
        \\  vec[v] = rows + (size_t)picks[pick * 2u] * (size_t)KDIM;
        \\}
        \\#endif
        \\float g_res[NV][TM];
        \\float u_res[NV][TM];
        \\#pragma clang loop unroll(full)
        \\for (int v = 0; v < NV; ++v)
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) { g_res[v][tm] = 0.0f; u_res[v][tm] = 0.0f; }
        \\const int n_iter = KDIM / BLOCK;
        \\int bn = int(lane) * TN;
        \\for (int i = 0; i < n_iter; ++i) {
        \\  float coeff[NV][TN];
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < NV; ++v)
        \\    #pragma clang loop unroll(full)
        \\#ifdef SUSHI_METALLIB
        \\    for (int tn = 0; tn < TN; ++tn) coeff[v][tn] = sushi_fc_ld(rows, vec_off[v] + size_t(bn + tn), T_DT);
        \\#else
        \\    for (int tn = 0; tn < TN; ++tn) coeff[v][tn] = static_cast<float>(vec[v][bn + tn]);
        \\#endif
        \\  {
        \\    float inter[TM][TN];
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm)
        \\      #pragma clang loop unroll(full)
        \\      for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = static_cast<float>(gmat[r_off[tm] + bn + tn]);
        \\    #pragma clang loop unroll(full)
        \\    for (int v = 0; v < NV; ++v)
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; ++tm)
        \\        #pragma clang loop unroll(full)
        \\        for (int tn = 0; tn < TN; ++tn) g_res[v][tm] += inter[tm][tn] * coeff[v][tn];
        \\  }
        \\  {
        \\    float inter[TM][TN];
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm)
        \\      #pragma clang loop unroll(full)
        \\      for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = static_cast<float>(umat[r_off[tm] + bn + tn]);
        \\    #pragma clang loop unroll(full)
        \\    for (int v = 0; v < NV; ++v)
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; ++tm)
        \\        #pragma clang loop unroll(full)
        \\        for (int tn = 0; tn < TN; ++tn) u_res[v][tm] += inter[tm][tn] * coeff[v][tn];
        \\  }
        \\  bn += BLOCK;
        \\}
        \\if (KDIM - n_iter * BLOCK > 0) {
        \\  float coeff[NV][TN];
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < NV; ++v)
        \\    #pragma clang loop unroll(full)
        \\#ifdef SUSHI_METALLIB
        \\    for (int tn = 0; tn < TN; ++tn) coeff[v][tn] = (bn + tn < KDIM) ? sushi_fc_ld(rows, vec_off[v] + size_t(bn + tn), T_DT) : 0.0f;
        \\#else
        \\    for (int tn = 0; tn < TN; ++tn) coeff[v][tn] = (bn + tn < KDIM) ? static_cast<float>(vec[v][bn + tn]) : 0.0f;
        \\#endif
        \\  {
        \\    float inter[TM][TN];
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm)
        \\      #pragma clang loop unroll(full)
        \\      for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = (bn + tn < KDIM) ? static_cast<float>(gmat[r_off[tm] + bn + tn]) : 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int v = 0; v < NV; ++v)
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; ++tm)
        \\        #pragma clang loop unroll(full)
        \\        for (int tn = 0; tn < TN; ++tn) g_res[v][tm] += inter[tm][tn] * coeff[v][tn];
        \\  }
        \\  {
        \\    float inter[TM][TN];
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm)
        \\      #pragma clang loop unroll(full)
        \\      for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = (bn + tn < KDIM) ? static_cast<float>(umat[r_off[tm] + bn + tn]) : 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int v = 0; v < NV; ++v)
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; ++tm)
        \\        #pragma clang loop unroll(full)
        \\        for (int tn = 0; tn < TN; ++tn) u_res[v][tm] += inter[tm][tn] * coeff[v][tn];
        \\  }
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int v = 0; v < NV; ++v)
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) {
        \\    #pragma clang loop unroll(full)
        \\    for (ushort sn = 16; sn >= 1; sn >>= 1) {
        \\      g_res[v][tm] += metal::simd_shuffle_down(g_res[v][tm], sn);
        \\      u_res[v][tm] += metal::simd_shuffle_down(u_res[v][tm], sn);
        \\    }
        \\  }
        \\const float lim = as_type<float>(LIMIT_BITS);
        \\if (lane == 0u) {
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < NV; ++v) if (uint(v) < count) {
        \\    device bfloat16_t* o = out + (size_t)picks[(start + uint(v)) * 2u + 1u] * (size_t)NDIM + (size_t)row0;
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      if (int(row0) + tm < NDIM) {
        \\        // Exact BF16 intermediate barrier matching PyTorch Step5MoE gate_proj/up_proj -> clamped_swiglu.
        \\        const float gf = static_cast<float>(static_cast<bfloat16_t>(g_res[v][tm]));
        \\        const float uf = static_cast<float>(static_cast<bfloat16_t>(u_res[v][tm]));
        \\        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gf)));
        \\        const float sig = (gf < 0.0f) ? y : (1.0f - y);
        \\        float s = gf * sig;
        \\        float u = uf;
        \\        if (lim > 0.0f) {
        \\          s = metal::min(s, lim);
        \\          u = metal::clamp(u, -lim, lim);
        \\        }
        \\        o[tm] = static_cast<bfloat16_t>(s * u);
        \\      }
        \\    }
        \\  }
        \\}
    ;
    pub const gather_source: [:0]const u8 =
        \\const uint col = thread_position_in_grid.x;
        \\const uint row = thread_position_in_grid.y;
        \\if (col >= uint(H)) return;
        \\float acc = 0.0f;
        \\const size_t base_off = (size_t)row * (size_t)TOP_K * (size_t)H + (size_t)col;
        \\const size_t w_off = (size_t)row * (size_t)TOP_K;
        \\for (int s = 0; s < TOP_K; ++s) {
        \\#ifdef SUSHI_METALLIB
        \\acc += sushi_fc_ld(slot_out, base_off + (size_t)s * (size_t)H, T_DT) * weights[w_off + (size_t)s];
        \\#else
        \\acc += static_cast<float>(slot_out[base_off + (size_t)s * (size_t)H]) * weights[w_off + (size_t)s];
        \\#endif
        \\}
        \\#ifdef SUSHI_METALLIB
        \\sushi_fc_st(out, (size_t)row * (size_t)H + (size_t)col, acc, OT_DT);
        \\#else
        \\out[(size_t)row * (size_t)H + (size_t)col] = static_cast<OT>(acc);
        \\#endif
    ;
};

// ── src/step5/step5_index.zig ──
pub const step5_index = struct {
    pub const E4M3_HEADER: [:0]const u8 =
        \\inline uint8_t step5_f32_to_e4m3(float f) {
        \\  uint32_t f_bits = as_type<uint32_t>(f);
        \\  const uint32_t sign = f_bits & 0x80000000u;
        \\  f_bits ^= sign;
        \\  if (f_bits > 0x7F800000u) return static_cast<uint8_t>(0x7Fu | (sign >> 24));
        \\  constexpr uint32_t fp8_max = 543u << 21;
        \\  constexpr uint32_t denorm_mask = 141u << 23;
        \\  uint8_t bits;
        \\  if (f_bits >= fp8_max) {
        \\    bits = 0x7Eu;
        \\  } else if (f_bits < (121u << 23)) {
        \\    const uint32_t tmp = as_type<uint32_t>(as_type<float>(f_bits) + as_type<float>(denorm_mask));
        \\    bits = static_cast<uint8_t>(tmp - denorm_mask);
        \\  } else {
        \\    const uint32_t mant_odd = (f_bits >> 20) & 1u;
        \\    f_bits += (static_cast<uint32_t>(7 - 127) << 23) + 0x7FFFFu + mant_odd;
        \\    bits = static_cast<uint8_t>(f_bits >> 20);
        \\  }
        \\  return static_cast<uint8_t>(bits | (sign >> 24));
        \\}
        \\inline float step5_e4m3_to_f32(uint8_t bits) {
        \\  const uint16_t v = uint16_t(bits & 127u);
        \\  const uint16_t sign_bit = uint16_t((bits >> 7) & 1u) << 15;
        \\  const uint16_t u = uint16_t((v << 7) | (((v + 1u) >> 7) << 14) | sign_bit);
        \\  return static_cast<float>(as_type<half>(u) * half(256.0f));
        \\}
        \\inline float4 step5_e4m3_decode4(uint w) {
        \\  return float4(
        \\    step5_e4m3_to_f32(uint8_t(w & 0xFFu)),
        \\    step5_e4m3_to_f32(uint8_t((w >> 8) & 0xFFu)),
        \\    step5_e4m3_to_f32(uint8_t((w >> 16) & 0xFFu)),
        \\    step5_e4m3_to_f32(uint8_t((w >> 24) & 0xFFu)));
        \\}
        \\inline float step5_round_e4m3_f32(bfloat16_t v) {
        \\  return step5_e4m3_to_f32(step5_f32_to_e4m3(static_cast<float>(v)));
        \\}
    ;
    pub const idx_norm_rope_source: [:0]const u8 =
        \\constexpr uint TG = 64u;
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint h = threadgroup_position_in_grid.x;
        \\const uint t = threadgroup_position_in_grid.y;
        \\const size_t off = (size_t(t) * size_t(NH) + size_t(h)) * size_t(D);
        \\const device bfloat16_t* src = x + off;
        \\device bfloat16_t* dst = out + off;
        \\threadgroup float sg_sum[2], sg_sq[2];
        \\threadgroup bfloat16_t norm_buf[256];
        \\float lsum = 0.0f, lsq = 0.0f;
        \\for (uint c = tid; c < uint(D); c += TG) {
        \\  const float v = static_cast<float>(src[c]);
        \\  lsum += v;
        \\  lsq += v * v;
        \\}
        \\lsum = metal::simd_sum(lsum);
        \\lsq = metal::simd_sum(lsq);
        \\if (thread_index_in_simdgroup == 0u) {
        \\  sg_sum[simdgroup_index_in_threadgroup] = lsum;
        \\  sg_sq[simdgroup_index_in_threadgroup] = lsq;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float inv_d = 1.0f / static_cast<float>(D);
        \\const float mean = SUBTRACT_MEAN ? ((sg_sum[0] + sg_sum[1]) * inv_d) : 0.0f;
        \\const float raw_var = (sg_sq[0] + sg_sq[1]) * inv_d - (SUBTRACT_MEAN ? (mean * mean) : 0.0f);
        \\const float rstd = metal::precise::rsqrt(metal::max(raw_var, 0.0f) + as_type<float>(EPS));
        \\const float wb = as_type<float>(W_BIAS);
        \\for (uint c = tid; c < uint(D); c += TG) {
        \\  const float v = static_cast<float>(src[c]);
        \\#ifdef SUSHI_METALLIB
        \\  const float wc = sushi_fc_round(sushi_fc_ld(w, size_t(c), TW_DT), SUSHI_DT_BF16);
        \\#else
        \\  const float wc = static_cast<float>(static_cast<bfloat16_t>(w[c]));
        \\#endif
        \\  float y = (v - mean) * rstd * (wc + wb);
        \\#ifdef SUSHI_METALLIB
        \\  if (HAS_BIAS) y += sushi_fc_round(sushi_fc_ld(b, size_t(c), TB_DT), SUSHI_DT_BF16);
        \\#else
        \\  if (HAS_BIAS) y += static_cast<float>(static_cast<bfloat16_t>(b[c]));
        \\#endif
        \\  norm_buf[c] = static_cast<bfloat16_t>(y);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float p = static_cast<float>(PER_ROW ? pos[t] : (pos[0] + int(t)));
        \\for (uint i = tid; i < uint(HALF); i += TG) {
        \\  const float angle = p * inv_freq[i];
        \\  const float cos_v = static_cast<float>(static_cast<bfloat16_t>(metal::precise::cos(angle)));
        \\  const float sin_v = static_cast<float>(static_cast<bfloat16_t>(metal::precise::sin(angle)));
        \\  const float v0 = static_cast<float>(norm_buf[i]);
        \\  const float v1 = static_cast<float>(norm_buf[i + uint(HALF)]);
        \\  dst[i] = static_cast<bfloat16_t>(v0 * cos_v - v1 * sin_v);
        \\  dst[i + uint(HALF)] = static_cast<bfloat16_t>(v0 * sin_v + v1 * cos_v);
        \\}
        \\for (uint c = 2u * uint(HALF) + tid; c < uint(D); c += TG) {
        \\  dst[c] = norm_buf[c];
        \\}
    ;
    pub const csa_compress_source: [:0]const u8 =
        \\constexpr uint TG = 64u;
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint r = threadgroup_position_in_grid.y;
        \\const size_t base = size_t(r) * size_t(RSIZE) * size_t(D);
        \\threadgroup float sg_max[2];
        \\float lmax = -INFINITY;
        \\for (uint c = tid; c < uint(D); c += TG) {
        \\  for (int t = 0; t < RSIZE; ++t) {
        \\    lmax = metal::max(lmax, static_cast<float>(z[base + size_t(t) * size_t(D) + size_t(c)]));
        \\  }
        \\}
        \\lmax = metal::simd_max(lmax);
        \\if (thread_index_in_simdgroup == 0u) sg_max[simdgroup_index_in_threadgroup] = lmax;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float shift = metal::max(sg_max[0], sg_max[1]);
        \\device uint8_t* dst = out + size_t(r) * size_t(D);
        \\for (uint c = tid; c < uint(D); c += TG) {
        \\  float denom = 0.0f;
        \\  float num = 0.0f;
        \\  for (int t = 0; t < RSIZE; ++t) {
        \\    const size_t idx = base + size_t(t) * size_t(D) + size_t(c);
        \\    const float w = metal::precise::exp(static_cast<float>(z[idx]) - shift);
        \\    denom += w;
        \\    num += w * static_cast<float>(k[idx]);
        \\  }
        \\  const float val = (denom > 0.0f) ? (num / metal::max(denom, 1e-20f)) : 0.0f;
        \\  dst[c] = step5_f32_to_e4m3(static_cast<float>(static_cast<bfloat16_t>(val)));
        \\}
    ;
    pub const idx_score_source: [:0]const u8 =
        \\constexpr uint TG = 128u;
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint t = threadgroup_position_in_grid.y;
        \\const uint g = threadgroup_position_in_grid.z;
        \\const uint R_total = uint(summary_shape[0]);
        \\const uint T_total = uint(q_shape[0]);
        \\const uint rpt = TG / uint(HPG);
        \\const uint r0 = threadgroup_position_in_grid.x * rpt;
        \\const uint rr = tid / uint(HPG);
        \\const uint h = tid % uint(HPG);
        \\const uint r = r0 + rr;
        \\const int q_pos = PER_ROW ? pos[t] : (pos[0] + int(t));
        \\const uint visible = uint(metal::max(q_pos / RSIZE, 0));
        \\const size_t out_row = (size_t(g) * size_t(T_total) + size_t(t)) * size_t(R_total);
        \\if (r0 >= visible) {
        \\  if (h == 0u && r < R_total) scores[out_row + size_t(r)] = -INFINITY;
        \\  return;
        \\}
        \\#ifdef SUSHI_METALLIB
        \\threadgroup float qs[8 * 256];
        \\#else
        \\threadgroup float qs[HPG * D];
        \\#endif
        \\const size_t q_base = (size_t(t) * size_t(G) + size_t(g)) * size_t(HPG) * size_t(D);
        \\for (uint idx = tid; idx < uint(HPG * D); idx += TG) {
        \\  qs[idx] = step5_round_e4m3_f32(q[q_base + size_t(idx)]);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\float dot = 0.0f;
        \\if (r < visible && r < R_total) {
        \\  const uint d4 = uint(D) >> 2;
        \\  const device uint* kr4 = reinterpret_cast<const device uint*>(summary + size_t(r) * size_t(D));
        \\  const threadgroup float4* qh4 = reinterpret_cast<const threadgroup float4*>(qs + size_t(h) * size_t(D));
        \\  for (uint j = 0u; j < d4; ++j) {
        \\    const float4 kv = step5_e4m3_decode4(kr4[j]);
        \\    const float4 qv = qh4[j];
        \\    dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        \\  }
        \\}
        \\const float wv = w[(size_t(t) * size_t(G) + size_t(g)) * size_t(HPG) + size_t(h)];
        \\const float term = metal::max(dot, 0.0f) * wv;
        \\const uint first = lane - h;
        \\float total = 0.0f;
        \\#pragma clang loop unroll(full)
        \\for (int hh = 0; hh < 8; ++hh) {
        \\  if (hh >= HPG) break;
        \\  total += metal::simd_shuffle(term, ushort(first + uint(hh)));
        \\}
        \\if (h == 0u && r < R_total) {
        \\  scores[out_row + size_t(r)] = (r < visible) ? total : -INFINITY;
        \\}
    ;
    pub const idx_select_source: [:0]const u8 = "#pragma clang fp contract(off)\n" ++ sparse.TOPK_PRE ++
        \\const int row = int(threadgroup_position_in_grid.y);
        \\const int T_total = meta[0];
        \\const int RSIZE = meta[1];
        \\const int R_total = meta[2];
        \\const int topk = kk[0];
        \\const int stride_out = topk + 1;
        \\const int t = row % T_total;
        \\const int q_pos = PER_ROW ? qpos[t] : (qpos[0] + t);
        \\const int curr_reg = metal::max(q_pos / RSIZE, 0);
        \\const int visible = metal::min(curr_reg, R_total);
        \\const int valid_curr = metal::clamp(q_pos + 1 - curr_reg * RSIZE, 0, RSIZE);
        \\device int* dst = packed + size_t(row) * size_t(stride_out);
        \\if (visible <= topk) {
        \\  for (int i = int(tid); i < stride_out; i += TG) {
        \\    if (i < visible) dst[i] = i | (RSIZE << 24);
        \\    else if (i == visible) dst[i] = curr_reg | (valid_curr << 24);
        \\    else dst[i] = -1;
        \\  }
        \\  if (tid == 0u) counts[row] = visible + 1;
        \\  return;
        \\}
        \\const int n = visible;
        \\const auto xr = x + size_t(row) * size_t(x_shape[1]);
        \\#define ELEM(i) sushi_key(xr[i])
        \\#define EMIT(p, i) dst[(p)] = int(i) | (RSIZE << 24)
        \\
    ++ sparse.TOPK_BODY ++
        \\if (tid == 0u) {
        \\  dst[topk] = curr_reg | (valid_curr << 24);
        \\  counts[row] = topk + 1;
        \\}
    ;
    pub const idx_select_chunk_source: [:0]const u8 = "#pragma clang fp contract(off)\n" ++ sparse.TOPK_PRE ++
        \\const int row = int(threadgroup_position_in_grid.y);
        \\const int sp = int(threadgroup_position_in_grid.x);
        \\const int S = kk[1];
        \\const int T_total = meta[0];
        \\const int RSIZE = meta[1];
        \\const int R_total = meta[2];
        \\const int t = row % T_total;
        \\const int q_pos = PER_ROW ? qpos[t] : (qpos[0] + t);
        \\const int curr_reg = metal::max(q_pos / RSIZE, 0);
        \\const int visible = metal::min(curr_reg, R_total);
        \\const size_t c0 = size_t(visible) * size_t(sp) / size_t(S);
        \\const int n = int(size_t(visible) * size_t(sp + 1) / size_t(S) - c0);
        \\const auto xr = x + size_t(row) * size_t(x_shape[1]) + c0;
        \\#define ELEM(i) sushi_key(xr[i])
        \\#define EMIT(p, i) cand[(size_t(row) * size_t(S) + size_t(sp)) * size_t(kk[0]) + (p)] = int(c0) + (i)
        \\
    ++ sparse.TOPK_BODY;
    pub const idx_select_merge_source: [:0]const u8 = "#pragma clang fp contract(off)\n" ++ sparse.TOPK_PRE ++
        \\const int row = int(threadgroup_position_in_grid.y);
        \\const int T_total = meta[0];
        \\const int RSIZE = meta[1];
        \\const int topk = kk[0];
        \\const int stride_out = topk + 1;
        \\const int t = row % T_total;
        \\const int q_pos = PER_ROW ? qpos[t] : (qpos[0] + t);
        \\const int curr_reg = metal::max(q_pos / RSIZE, 0);
        \\const int valid_curr = metal::clamp(q_pos + 1 - curr_reg * RSIZE, 0, RSIZE);
        \\device int* dst = packed + size_t(row) * size_t(stride_out);
        \\const int n = ids_shape[1];
        \\const auto xr = x + size_t(row) * size_t(x_shape[1]);
        \\const auto ir = ids + size_t(row) * size_t(n);
        \\#define ELEM(i) sushi_key(xr[ir[i]])
        \\#define EMIT(p, i) dst[(p)] = ir[i] | (RSIZE << 24)
        \\
    ++ sparse.TOPK_BODY ++
        \\if (tid == 0u) {
        \\  dst[topk] = curr_reg | (valid_curr << 24);
        \\  counts[row] = topk + 1;
        \\}
    ;
};

// ── src/step5/step5_kv.zig ──
pub const step5_kv = struct {
    pub const ring_write_source: [:0]const u8 =
        \\const uint col = thread_position_in_grid.x;
        \\const uint r = thread_position_in_grid.y;
        \\const uint start = uint(meta[0]);
        \\const uint ring = uint(meta[1]);
        \\const uint dst_row = ring > 0u ? ((start + r) % ring) : (start + r);
        \\const size_t s_off = size_t(r) * size_t(COLS) + size_t(col);
        \\const size_t d_off = size_t(dst_row) * size_t(COLS) + size_t(col);
        \\k_dst[d_off] = k_src[s_off];
        \\v_dst[d_off] = v_src[s_off];
    ;
    pub const kv_append_q8_source: [:0]const u8 =
        \\constexpr float eps = 1e-7f;
        \\constexpr float n_bins = 255.0f;
        \\const uint tid = thread_position_in_grid.x;
        \\const uint row = thread_position_in_grid.y;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint g_all = tid >> 5;
        \\const bool is_v = g_all >= uint(GROUPS);
        \\const uint g = is_v ? (g_all - uint(GROUPS)) : g_all;
        \\const uint start_row = uint(meta[0]);
        \\const uint ring_len = uint(meta[1]);
        \\const uint dst_row = ring_len > 0u ? ((start_row + row) % ring_len) : (start_row + row);
        \\const device bfloat16_t* src = is_v ? v_src : k_src;
        \\const size_t in_idx = (size_t(row) * size_t(GROUPS) + size_t(g)) * 64u + size_t(lane) * 2u;
        \\const float w0 = float(src[in_idx]);
        \\const float w1 = float(src[in_idx + 1u]);
        \\float w_min = metal::min(metal::min(metal::numeric_limits<float>::infinity(), w0), w1);
        \\float w_max = metal::max(metal::max(0.0f, w0), w1);
        \\w_min = metal::simd_min(w_min);
        \\w_max = metal::simd_max(w_max);
        \\float scale = metal::max((w_max - w_min) / n_bins, eps);
        \\const bool side = metal::abs(w_min) > metal::abs(w_max);
        \\scale = side ? scale : -scale;
        \\const float edge = side ? w_min : w_max;
        \\const float q0 = metal::round(edge / scale);
        \\const bool at_zero = q0 == 0.0f;
        \\scale = at_zero ? scale : (edge / q0);
        \\const float bias = at_zero ? 0.0f : edge;
        \\device uint32_t* q_dst = is_v ? vq_dst : kq_dst;
        \\device bfloat16_t* s_dst = is_v ? vs_dst : ks_dst;
        \\device bfloat16_t* b_dst = is_v ? vb_dst : kb_dst;
        \\if (lane == 0u) {
        \\  const size_t g_out = size_t(dst_row) * size_t(GROUPS) + size_t(g);
        \\  s_dst[g_out] = static_cast<bfloat16_t>(scale);
        \\  b_dst[g_out] = static_cast<bfloat16_t>(bias);
        \\}
        \\const uint8_t u0 = uint8_t(metal::min(metal::round((w0 - bias) / scale), n_bins));
        \\const uint8_t u1 = uint8_t(metal::min(metal::round((w1 - bias) / scale), n_bins));
        \\const uint32_t lo = uint32_t(u0) | (uint32_t(u1) << 8);
        \\const uint32_t hi = metal::simd_shuffle_down(lo, 1);
        \\if ((lane & 1u) == 0u) {
        \\  q_dst[size_t(dst_row) * size_t(GROUPS * 16) + size_t(g * 16u + (lane >> 1))] = lo | (hi << 16);
        \\}
    ;
    pub const kv_dequant_q8_source: [:0]const u8 =
        \\const uint col_w = thread_position_in_grid.x;
        \\const uint out_row = thread_position_in_grid.y;
        \\const uint start_row = uint(meta[0]);
        \\const uint ring_len = uint(meta[1]);
        \\const uint src_row = ring_len > 0u ? ((start_row + out_row) % ring_len) : (start_row + out_row);
        \\const uint32_t word = q[size_t(src_row) * size_t(WORDS) + size_t(col_w)];
        \\const uint g = col_w >> 4;
        \\const bfloat16_t scale = scales[size_t(src_row) * size_t(GROUPS) + size_t(g)];
        \\const bfloat16_t bias = biases[size_t(src_row) * size_t(GROUPS) + size_t(g)];
        \\device bfloat16_t* dst = out + (size_t(out_row) * size_t(WORDS) + size_t(col_w)) * 4u;
        \\dst[0] = scale * uint8_t(word & 0xffu) + bias;
        \\dst[1] = scale * uint8_t((word >> 8) & 0xffu) + bias;
        \\dst[2] = scale * uint8_t((word >> 16) & 0xffu) + bias;
        \\dst[3] = scale * uint8_t((word >> 24) & 0xffu) + bias;
    ;
};

// ── src/step5/step5_norm.zig ──
pub const step5_norm = struct {
    pub const rms_source: [:0]const u8 =
        \\constexpr int N_READS = 4;
        \\constexpr int SIMD_SIZE = 32;
        \\const uint gid = threadgroup_position_in_grid.x;
        \\const uint lid = thread_position_in_threadgroup.x;
        \\const uint simd_lane_id = thread_index_in_simdgroup;
        \\const uint simd_group_id = simdgroup_index_in_threadgroup;
        \\const uint axis_size = uint(D);
        \\threadgroup float local_inv_rms[1];
        \\threadgroup float local_sums[SIMD_SIZE];
        \\float acc = 0.0f;
        \\float thread_x[N_READS];
        \\const size_t x_row = size_t(gid) * size_t(x_strides[0]);
        \\#ifndef SUSHI_METALLIB
        \\const device T* xr = x + x_row;
        \\#endif
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < N_READS; ++i) {
        \\  const uint c = lid * N_READS + uint(i);
        \\  float v = 0.0f;
        \\  if (c < axis_size) {
        \\#ifdef SUSHI_METALLIB
        \\    v = sushi_fc_ld(x, x_row + size_t(c) * size_t(x_strides[1]), T_DT);
        \\    if (NARROW_IN) v = sushi_fc_round(v, SUSHI_DT_BF16);
        \\#else
        \\    v = static_cast<float>(xr[size_t(c) * size_t(x_strides[1])]);
        \\    if (NARROW_IN) v = static_cast<float>(static_cast<bfloat16_t>(v));
        \\#endif
        \\  }
        \\  thread_x[i] = v;
        \\  acc += v * v;
        \\}
        \\acc = metal::simd_sum(acc);
        \\if (simd_group_id == 0u) local_sums[simd_lane_id] = 0.0f;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (simd_lane_id == 0u) local_sums[simd_group_id] = acc;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (simd_group_id == 0u) {
        \\  acc = metal::simd_sum(local_sums[simd_lane_id]);
        \\  if (simd_lane_id == 0u) {
        \\    local_inv_rms[0] = metal::precise::rsqrt(acc / static_cast<float>(axis_size) + as_type<float>(EPS));
        \\  }
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float inv_rms = local_inv_rms[0];
        \\const float w_bias = as_type<float>(W_BIAS);
        \\const size_t out_base = size_t(gid) * size_t(axis_size);
        \\#ifndef SUSHI_METALLIB
        \\device OT* o = out + out_base;
        \\#endif
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < N_READS; ++i) {
        \\  const uint c = lid * N_READS + uint(i);
        \\  if (c < axis_size) {
        \\    const float normed = thread_x[i] * inv_rms;
        \\#ifdef SUSHI_METALLIB
        \\    sushi_fc_st(out, out_base + size_t(c), normed * (sushi_fc_ld(w, size_t(c), TW_DT) + w_bias), OT_DT);
        \\#else
        \\    o[c] = static_cast<OT>(normed * (static_cast<float>(w[c]) + w_bias));
        \\#endif
        \\  }
        \\}
    ;
    pub const add_rms_source: [:0]const u8 =
        \\constexpr int N_READS = 4;
        \\constexpr int SIMD_SIZE = 32;
        \\const uint gid = threadgroup_position_in_grid.x;
        \\const uint lid = thread_position_in_threadgroup.x;
        \\const uint simd_lane_id = thread_index_in_simdgroup;
        \\const uint simd_group_id = simdgroup_index_in_threadgroup;
        \\const uint axis_size = uint(D);
        \\threadgroup float local_inv_rms[1];
        \\threadgroup float local_sums[SIMD_SIZE];
        \\float acc = 0.0f;
        \\float thread_x[N_READS];
        \\const size_t base = size_t(gid) * size_t(axis_size);
        \\const device float* rr = res + base;
        \\#ifndef SUSHI_METALLIB
        \\const device TA* ar = a + base;
        \\const device TB* br = b + base;
        \\#endif
        \\device float* ro = res_out + base;
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < N_READS; ++i) {
        \\  const uint c = lid * N_READS + uint(i);
        \\  float v = 0.0f;
        \\  if (c < axis_size) {
        \\#ifdef SUSHI_METALLIB
        \\    const float delta = HAS_B ? (sushi_fc_ld(a, base + size_t(c), TA_DT) + sushi_fc_ld(b, base + size_t(c), TB_DT)) : sushi_fc_ld(a, base + size_t(c), TA_DT);
        \\#else
        \\    const float delta = HAS_B ? (static_cast<float>(ar[c]) + static_cast<float>(br[c])) : static_cast<float>(ar[c]);
        \\#endif
        \\    const float r_new = rr[c] + delta;
        \\    ro[c] = r_new;
        \\#ifdef SUSHI_METALLIB
        \\    v = NARROW_IN ? sushi_fc_round(r_new, SUSHI_DT_BF16) : r_new;
        \\#else
        \\    v = NARROW_IN ? static_cast<float>(static_cast<bfloat16_t>(r_new)) : r_new;
        \\#endif
        \\  }
        \\  thread_x[i] = v;
        \\  acc += v * v;
        \\}
        \\acc = metal::simd_sum(acc);
        \\if (simd_group_id == 0u) local_sums[simd_lane_id] = 0.0f;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (simd_lane_id == 0u) local_sums[simd_group_id] = acc;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (simd_group_id == 0u) {
        \\  acc = metal::simd_sum(local_sums[simd_lane_id]);
        \\  if (simd_lane_id == 0u) {
        \\    local_inv_rms[0] = metal::precise::rsqrt(acc / static_cast<float>(axis_size) + as_type<float>(EPS));
        \\  }
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float inv_rms = local_inv_rms[0];
        \\const float w_bias = as_type<float>(W_BIAS);
        \\#ifndef SUSHI_METALLIB
        \\device OT* no = norm_out + base;
        \\#endif
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < N_READS; ++i) {
        \\  const uint c = lid * N_READS + uint(i);
        \\  if (c < axis_size) {
        \\    const float normed = thread_x[i] * inv_rms;
        \\#ifdef SUSHI_METALLIB
        \\    sushi_fc_st(norm_out, base + size_t(c), normed * (sushi_fc_ld(w, size_t(c), TW_DT) + w_bias), OT_DT);
        \\#else
        \\    no[c] = static_cast<OT>(normed * (static_cast<float>(w[c]) + w_bias));
        \\#endif
        \\  }
        \\}
    ;
    pub const clamped_swiglu_source: [:0]const u8 =
        \\const uint col0 = thread_position_in_grid.x * 4u;
        \\const uint row = thread_position_in_grid.y;
        \\const size_t row_base = size_t(row) * size_t(COLS);
        \\const float lim = as_type<float>(LIMIT);
        \\#pragma clang loop unroll(full)
        \\for (uint i = 0; i < 4u; ++i) {
        \\  const uint c = col0 + i;
        \\  if (c < uint(COLS)) {
        \\    const size_t idx = row_base + size_t(c);
        \\#ifdef SUSHI_METALLIB
        \\    const float g = sushi_fc_ld(gate, idx, T_DT);
        \\    const float u = sushi_fc_ld(up, idx, T_DT);
        \\#else
        \\    const float g = static_cast<float>(gate[idx]);
        \\    const float u = static_cast<float>(up[idx]);
        \\#endif
        \\    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
        \\    const float sig = (g < 0.0f) ? y : (1.0f - y);
        \\    const float act = metal::min(g * sig, lim);
        \\    const float bnd = metal::clamp(u, -lim, lim);
        \\#ifdef SUSHI_METALLIB
        \\    sushi_fc_st(out, idx, act * bnd, OT_DT);
        \\#else
        \\    out[idx] = static_cast<OT>(act * bnd);
        \\#endif
        \\  }
        \\}
    ;
    pub const head_gate_source: [:0]const u8 =
        \\const uint d = thread_position_in_grid.x;
        \\const uint h = thread_position_in_grid.y;
        \\const uint t = thread_position_in_grid.z;
        \\#ifdef SUSHI_METALLIB
        \\const float gv = sushi_fc_ld(g, size_t(t) * size_t(H) + size_t(h), TG_DT);
        \\#else
        \\const float gv = static_cast<float>(g[size_t(t) * size_t(H) + size_t(h)]);
        \\#endif
        \\const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
        \\const float sig = (gv < 0.0f) ? y : (1.0f - y);
        \\const float gate_bf = static_cast<float>(static_cast<bfloat16_t>(sig));
        \\const size_t idx = (size_t(t) * size_t(H) + size_t(h)) * size_t(D) + size_t(d);
        \\out[idx] = static_cast<bfloat16_t>(static_cast<float>(attn[idx]) * gate_bf);
    ;
};

// ── src/step5/step5_rope.zig ──
pub const step5_rope = struct {
    pub const qknorm_rope_source: [:0]const u8 =
        \\constexpr uint TG = 64u;
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint ph = threadgroup_position_in_grid.x;
        \\const uint t = threadgroup_position_in_grid.y;
        \\const uint total_heads = uint(HQ) + 2u * uint(HKV);
        \\const device bfloat16_t* src = qkv + (size_t(t) * size_t(total_heads) + size_t(ph)) * size_t(D);
        \\if (ph >= uint(HQ + HKV)) {
        \\  const uint vh = ph - uint(HQ + HKV);
        \\  device bfloat16_t* dst = v_out + (size_t(t) * size_t(HKV) + size_t(vh)) * size_t(D);
        \\  for (uint c = tid; c < uint(D); c += TG) dst[c] = src[c];
        \\  return;
        \\}
        \\const bool is_q = ph < uint(HQ);
        \\const device float* nw = is_q ? q_w : k_w;
        \\device bfloat16_t* dst = is_q
        \\    ? (q_out + (size_t(t) * size_t(HQ) + size_t(ph)) * size_t(D))
        \\    : (k_out + (size_t(t) * size_t(HKV) + size_t(ph - uint(HQ))) * size_t(D));
        \\threadgroup float sg_sum[2];
        \\threadgroup bfloat16_t norm_buf[256];
        \\float acc = 0.0f;
        \\for (uint c = tid; c < uint(D); c += TG) {
        \\  const float v = static_cast<float>(src[c]);
        \\  acc += v * v;
        \\}
        \\acc = metal::simd_sum(acc);
        \\if (thread_index_in_simdgroup == 0u) sg_sum[simdgroup_index_in_threadgroup] = acc;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float total_sq = sg_sum[0] + sg_sum[1];
        \\const float inv_rms = metal::precise::rsqrt(total_sq / static_cast<float>(D) + as_type<float>(EPS));
        \\for (uint c = tid; c < uint(D); c += TG) {
        \\  const float v = static_cast<float>(src[c]);
        \\  norm_buf[c] = static_cast<bfloat16_t>((v * inv_rms) * (nw[c] + 1.0f));
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float p = static_cast<float>(PER_ROW ? pos[t] : (pos[0] + int(t)));
        \\for (uint i = tid; i < uint(HALF); i += TG) {
        \\  const float angle = p * inv_freq[i];
        \\  const float cos_v = static_cast<float>(static_cast<bfloat16_t>(metal::precise::cos(angle)));
        \\  const float sin_v = static_cast<float>(static_cast<bfloat16_t>(metal::precise::sin(angle)));
        \\  const float v0 = static_cast<float>(norm_buf[i]);
        \\  const float v1 = static_cast<float>(norm_buf[i + uint(HALF)]);
        \\  dst[i] = static_cast<bfloat16_t>(v0 * cos_v - v1 * sin_v);
        \\  dst[i + uint(HALF)] = static_cast<bfloat16_t>(v0 * sin_v + v1 * cos_v);
        \\}
        \\for (uint c = 2u * uint(HALF) + tid; c < uint(D); c += TG) {
        \\  dst[c] = norm_buf[c];
        \\}
    ;
    pub const head_norm_rope_source: [:0]const u8 =
        \\constexpr uint TG = 64u;
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint h = threadgroup_position_in_grid.x;
        \\const uint t = threadgroup_position_in_grid.y;
        \\const size_t off = (size_t(t) * size_t(NH) + size_t(h)) * size_t(D);
        \\const device bfloat16_t* src = x + off;
        \\device bfloat16_t* dst = out + off;
        \\threadgroup float sg_sum[2];
        \\threadgroup bfloat16_t norm_buf[256];
        \\float acc = 0.0f;
        \\for (uint c = tid; c < uint(D); c += TG) {
        \\  const float v = static_cast<float>(src[c]);
        \\  acc += v * v;
        \\}
        \\acc = metal::simd_sum(acc);
        \\if (thread_index_in_simdgroup == 0u) sg_sum[simdgroup_index_in_threadgroup] = acc;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float inv_rms = metal::precise::rsqrt((sg_sum[0] + sg_sum[1]) / static_cast<float>(D) + as_type<float>(EPS));
        \\for (uint c = tid; c < uint(D); c += TG) {
        \\  const float v = static_cast<float>(src[c]);
        \\  norm_buf[c] = static_cast<bfloat16_t>((v * inv_rms) * (nw[c] + 1.0f));
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float p = static_cast<float>(PER_ROW ? pos[t] : (pos[0] + int(t)));
        \\for (uint i = tid; i < uint(HALF); i += TG) {
        \\  const float angle = p * inv_freq[i];
        \\  const float cos_v = static_cast<float>(static_cast<bfloat16_t>(metal::precise::cos(angle)));
        \\  const float sin_v = static_cast<float>(static_cast<bfloat16_t>(metal::precise::sin(angle)));
        \\  const float v0 = static_cast<float>(norm_buf[i]);
        \\  const float v1 = static_cast<float>(norm_buf[i + uint(HALF)]);
        \\  dst[i] = static_cast<bfloat16_t>(v0 * cos_v - v1 * sin_v);
        \\  dst[i + uint(HALF)] = static_cast<bfloat16_t>(v0 * sin_v + v1 * cos_v);
        \\}
        \\for (uint c = 2u * uint(HALF) + tid; c < uint(D); c += TG) {
        \\  dst[c] = norm_buf[c];
        \\}
    ;
};

// ── src/step5/step5_route.zig ──
pub const step5_route = struct {
    pub const bar = "threadgroup_barrier(metal::mem_flags::mem_threadgroup);\n";
    pub const header: [:0]const u8 = metal_keys.HEADER ++
        \\inline ulong step5_sg_shuffle(ulong v, ushort l) {
        \\  return (ulong(metal::simd_shuffle(uint(v >> 32), l)) << 32) | ulong(metal::simd_shuffle(uint(v), l));
        \\}
        \\inline ulong step5_sg_xor(ulong v, ushort j) {
        \\  return (ulong(metal::simd_shuffle_xor(uint(v >> 32), j)) << 32) | ulong(metal::simd_shuffle_xor(uint(v), j));
        \\}
        \\inline ulong step5_sg_sort32(ulong key, uint lane) {
        \\  #pragma clang loop unroll(full)
        \\  for (uint k = 2; k <= 32; k <<= 1) {
        \\    #pragma clang loop unroll(full)
        \\    for (uint j = k >> 1; j > 0; j >>= 1) {
        \\      ulong other = step5_sg_xor(key, ushort(j));
        \\      key = (((lane & j) == 0) == ((lane & k) == 0)) ? metal::min(key, other) : metal::max(key, other);
        \\    }
        \\  }
        \\  return key;
        \\}
        \\inline ulong step5_sg_merge32(ulong key, uint lane) {
        \\  #pragma clang loop unroll(full)
        \\  for (uint j = 16; j > 0; j >>= 1) {
        \\    ulong other = step5_sg_xor(key, ushort(j));
        \\    key = ((lane & j) == 0) ? metal::min(key, other) : metal::max(key, other);
        \\  }
        \\  return key;
        \\}
        \\inline ulong step5_sg_best16_of4(threadgroup const ulong* lists, uint lane) {
        \\  ulong a = step5_sg_merge32(lane < 16 ? lists[lane] : lists[16 + (31 - lane)], lane);
        \\  ulong b = step5_sg_merge32(lane < 16 ? lists[32 + lane] : lists[48 + (31 - lane)], lane);
        \\  ulong b_rev = step5_sg_shuffle(b, ushort(31 - lane));
        \\  return step5_sg_merge32(lane < 16 ? a : b_rev, lane);
        \\}
    ;
    pub const head =
        \\#pragma clang fp contract(off)
        \\const uint i = thread_position_in_threadgroup.x;
        \\const uint row = threadgroup_position_in_grid.y;
        \\const uint lane = i & 31u;
        \\#ifdef SUSHI_METALLIB
        \\threadgroup float sc[1024];
        \\threadgroup ulong keys[1024];
        \\threadgroup ulong cand[256];
        \\threadgroup ulong cand2[64];
        \\threadgroup uint picked_id[32];
        \\#else
        \\threadgroup float sc[E];
        \\threadgroup ulong keys[(N > 32 && !FAST) ? N : 1];
        \\threadgroup ulong cand[FAST ? 256 : 1];
        \\threadgroup ulong cand2[FAST ? 64 : 1];
        \\threadgroup uint picked_id[FAST ? 1 : K];
        \\#endif
        \\threadgroup float total[1];
        \\ulong key = ~0ul;
        \\if (i < uint(E)) {
        \\  const float x = logits[size_t(row) * size_t(E) + size_t(i)];
        \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
        \\  const float s = (x < 0.0f) ? y : (1.0f - y);
        \\#ifdef SUSHI_METALLIB
        \\  const float b = sushi_fc_ld(bias, i, TB_DT);
        \\#else
        \\  const float b = static_cast<float>(bias[i]);
        \\#endif
        \\  const float biased = s + b;
        \\  // Match `model.py:2027`: `weights = top_scores - router_bias[expert_ids]`.
        \\  sc[i] = biased - b;
        \\  const uint hi = sushi_float_key_nan_high(-biased);
        \\  key = (ulong(hi) << 32) | ulong(i);
        \\}
        \\if (FAST) {
        \\
    ;
    pub const fast_body =
        \\key = step5_sg_sort32(key, lane);
        \\if (lane < 16u) cand[(i >> 5) * 16u + lane] = key;
        \\
    ++ bar ++
        \\if ((i >> 5) < 4u) {
        \\  ulong best = step5_sg_best16_of4(cand + (i >> 5) * 64u, lane);
        \\  if (lane < 16u) cand2[(i >> 5) * 16u + lane] = best;
        \\}
        \\
    ++ bar ++
        \\if ((i >> 5) == 0u) {
        \\  const uint e = uint(step5_sg_best16_of4(cand2, lane));
        \\  float t = 0.0f;
        \\  for (int r = 0; r < K; ++r) t = t + sc[metal::simd_shuffle(e, ushort(r))];
        \\  const float denom = NORM ? (t + 1e-20f) : 1.0f;
        \\  if (lane < uint(K)) {
        \\    const size_t out_i = size_t(row) * size_t(K) + size_t(lane);
        \\    picks[out_i] = e;
        \\    weights[out_i] = (sc[e] / denom) * as_type<float>(SCALE);
        \\    if (MAP) slots[out_i] = static_cast<uint>(map[e]);
        \\  }
        \\}
        \\
    ;
    pub const full_sort =
        \\} else {
        \\for (uint k = 2u; k <= uint(N); k <<= 1) {
        \\  for (uint j = k >> 1; j > 0u; j >>= 1) {
        \\    ulong other;
        \\    if (j < 32u) {
        \\      other = step5_sg_xor(key, ushort(j));
        \\    } else {
        \\      keys[i] = key;
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      other = keys[i ^ j];
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    }
        \\    const bool low = (i & j) == 0u;
        \\    const bool up = (i & k) == 0u;
        \\    key = (low == up) ? metal::min(key, other) : metal::max(key, other);
        \\  }
        \\}
        \\if (i < uint(K)) picked_id[i] = uint(key);
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (i == 0u) {
        \\  float t = 0.0f;
        \\  for (int r = 0; r < K; ++r) t = t + sc[picked_id[r]];
        \\  total[0] = NORM ? (t + 1e-20f) : 1.0f;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (i < uint(K)) {
        \\  const uint e = picked_id[i];
        \\  const size_t out_i = size_t(row) * size_t(K) + size_t(i);
        \\  picks[out_i] = e;
        \\  weights[out_i] = (sc[e] / total[0]) * as_type<float>(SCALE);
        \\  if (MAP) slots[out_i] = static_cast<uint>(map[e]);
        \\}
        \\}
    ;
    pub const source: [:0]const u8 = head ++ fast_body ++ full_sort;
};

// ── src/step5/step5_vision.zig ──
pub const step5_vision = struct {
    pub const rope2d_source: [:0]const u8 =
        \\const uint B = uint(meta[0]);
        \\const uint N = uint(meta[1]);
        \\const uint GRID_W = uint(meta[2]);
        \\const uint x_idx = thread_position_in_grid.x;
        \\const uint tok_g = thread_position_in_grid.y;
        \\const uint half_hd = uint(HD >> 1);
        \\const uint total_pairs = uint(H) * half_hd;
        \\if (x_idx >= total_pairs || tok_g >= B * N) return;
        \\const uint h = x_idx / half_hd;
        \\const uint pair = x_idx - h * half_hd;
        \\const uint b = tok_g / N;
        \\const uint tok = tok_g - b * N;
        \\const uint D = uint(H) * uint(HD);
        \\const uint d0 = pair * 2u;
        \\const uint d1 = d0 + 1u;
        \\const size_t row_off = (size_t)tok_g * (size_t)(3u * D);
        \\const size_t hd_off = (size_t)h * (size_t)HD;
        \\#ifdef SUSHI_METALLIB
        \\const float q0 = sushi_fc_ld(qkv, row_off + hd_off + d0, T_DT);
        \\const float q1 = sushi_fc_ld(qkv, row_off + hd_off + d1, T_DT);
        \\const float k0 = sushi_fc_ld(qkv, row_off + (size_t)D + hd_off + d0, T_DT);
        \\const float k1 = sushi_fc_ld(qkv, row_off + (size_t)D + hd_off + d1, T_DT);
        \\const float v0 = sushi_fc_ld(qkv, row_off + (size_t)(2u * D) + hd_off + d0, T_DT);
        \\const float v1 = sushi_fc_ld(qkv, row_off + (size_t)(2u * D) + hd_off + d1, T_DT);
        \\float oq0 = sushi_fc_round(q0, T_DT);
        \\float oq1 = sushi_fc_round(q1, T_DT);
        \\float ok0 = sushi_fc_round(k0, T_DT);
        \\float ok1 = sushi_fc_round(k1, T_DT);
        \\#else
        \\const device T* row = qkv + row_off;
        \\const float q0 = static_cast<float>(row[hd_off + d0]);
        \\const float q1 = static_cast<float>(row[hd_off + d1]);
        \\const float k0 = static_cast<float>(row[(size_t)D + hd_off + d0]);
        \\const float k1 = static_cast<float>(row[(size_t)D + hd_off + d1]);
        \\const T v0 = row[(size_t)(2u * D) + hd_off + d0];
        \\const T v1 = row[(size_t)(2u * D) + hd_off + d1];
        \\T oq0 = static_cast<T>(q0);
        \\T oq1 = static_cast<T>(q1);
        \\T ok0 = static_cast<T>(k0);
        \\T ok1 = static_cast<T>(k1);
        \\#endif
        \\if (USE_ROPE && (!USE_CLS || tok > 0u)) {
        \\  const uint pos_idx = USE_CLS ? (tok - 1u) : tok;
        \\  const uint r = pos_idx / GRID_W + (USE_CLS ? 1u : 0u);
        \\  const uint c = pos_idx - (pos_idx / GRID_W) * GRID_W + (USE_CLS ? 1u : 0u);
        \\  const uint quarter = half_hd >> 1;
        \\  const float coord = (pair < quarter) ? static_cast<float>(c) : static_cast<float>(r);
        \\  const uint fi = (pair < quarter) ? pair : (pair - quarter);
        \\#ifdef SUSHI_METALLIB
        \\  const float angle = sushi_fc_round(coord * inv_freq[fi], T_DT);
        \\  const float cf = sushi_fc_round(metal::cos(angle), T_DT);
        \\  const float sf = sushi_fc_round(metal::sin(angle), T_DT);
        \\  oq0 = sushi_fc_round(sushi_fc_round(q0 * cf, T_DT) + sushi_fc_round(-q1 * sf, T_DT), T_DT);
        \\  oq1 = sushi_fc_round(sushi_fc_round(q1 * cf, T_DT) + sushi_fc_round(q0 * sf, T_DT), T_DT);
        \\  ok0 = sushi_fc_round(sushi_fc_round(k0 * cf, T_DT) + sushi_fc_round(-k1 * sf, T_DT), T_DT);
        \\  ok1 = sushi_fc_round(sushi_fc_round(k1 * cf, T_DT) + sushi_fc_round(k0 * sf, T_DT), T_DT);
        \\#else
        \\  const float angle = static_cast<float>(static_cast<T>(coord * inv_freq[fi]));
        \\  const float cf = static_cast<float>(static_cast<T>(metal::cos(angle)));
        \\  const float sf = static_cast<float>(static_cast<T>(metal::sin(angle)));
        \\  oq0 = static_cast<T>(static_cast<float>(static_cast<T>(q0 * cf)) + static_cast<float>(static_cast<T>(-q1 * sf)));
        \\  oq1 = static_cast<T>(static_cast<float>(static_cast<T>(q1 * cf)) + static_cast<float>(static_cast<T>(q0 * sf)));
        \\  ok0 = static_cast<T>(static_cast<float>(static_cast<T>(k0 * cf)) + static_cast<float>(static_cast<T>(-k1 * sf)));
        \\  ok1 = static_cast<T>(static_cast<float>(static_cast<T>(k1 * cf)) + static_cast<float>(static_cast<T>(k0 * sf)));
        \\#endif
        \\}
        \\const size_t out_off = (((size_t)b * (size_t)H + (size_t)h) * (size_t)N + (size_t)tok) * (size_t)HD;
        \\#ifdef SUSHI_METALLIB
        \\sushi_fc_st(q_out, out_off + d0, oq0, T_DT);
        \\sushi_fc_st(q_out, out_off + d1, oq1, T_DT);
        \\sushi_fc_st(k_out, out_off + d0, ok0, T_DT);
        \\sushi_fc_st(k_out, out_off + d1, ok1, T_DT);
        \\sushi_fc_st(v_out, out_off + d0, v0, T_DT);
        \\sushi_fc_st(v_out, out_off + d1, v1, T_DT);
        \\#else
        \\q_out[out_off + d0] = oq0;
        \\q_out[out_off + d1] = oq1;
        \\k_out[out_off + d0] = ok0;
        \\k_out[out_off + d1] = ok1;
        \\v_out[out_off + d0] = v0;
        \\v_out[out_off + d1] = v1;
        \\#endif
    ;
    pub const quick_gelu_source: [:0]const u8 =
        \\const uint idx = thread_position_in_grid.x;
        \\if (idx >= uint(meta[0])) return;
        \\#ifdef SUSHI_METALLIB
        \\const float xf = sushi_fc_ld(x, idx, T_DT);
        \\const float sx = sushi_fc_round(1.702f * xf, T_DT);
        \\const float sg = sushi_fc_round(1.0f / (1.0f + metal::precise::exp(-sx)), T_DT);
        \\sushi_fc_st(out, idx, xf * sg, T_DT);
        \\#else
        \\const float xf = static_cast<float>(x[idx]);
        \\const float sx = static_cast<float>(static_cast<T>(1.702f * xf));
        \\const float sg = static_cast<float>(static_cast<T>(1.0f / (1.0f + metal::precise::exp(-sx))));
        \\out[idx] = static_cast<T>(xf * sg);
        \\#endif
    ;
    pub const im2col_source: [:0]const u8 =
        \\const int B = meta[0];
        \\const int H_IN = meta[1];
        \\const int W_IN = meta[2];
        \\const uint col = thread_position_in_grid.x;
        \\const uint row = thread_position_in_grid.y;
        \\const uint h_out = uint((H_IN + 1) >> 1);
        \\const uint w_out = uint((W_IN + 1) >> 1);
        \\const uint total_rows = uint(B) * h_out * w_out;
        \\const uint total_cols = uint(C) * 9u;
        \\if (col >= total_cols || row >= total_rows) return;
        \\const uint hw_out = h_out * w_out;
        \\const uint b = row / hw_out;
        \\const uint rem = row - b * hw_out;
        \\const uint oh = rem / w_out;
        \\const uint ow = rem - oh * w_out;
        \\const uint c = col / 9u;
        \\const uint k = col - c * 9u;
        \\const int kh = int(k / 3u);
        \\const int kw = int(k - uint(kh) * 3u);
        \\const int ih = int(oh) * 2 + kh - 1;
        \\const int iw = int(ow) * 2 + kw - 1;
        \\#ifdef SUSHI_METALLIB
        \\float val = 0.0f;
        \\if (ih >= 0 && ih < H_IN && iw >= 0 && iw < W_IN) {
        \\  val = sushi_fc_ld(x, (((size_t)b * (size_t)H_IN + (size_t)ih) * (size_t)W_IN + (size_t)iw) * (size_t)C + (size_t)c, T_DT);
        \\}
        \\sushi_fc_st(out, (size_t)row * (size_t)total_cols + (size_t)col, val, T_DT);
        \\#else
        \\T val = static_cast<T>(0.0f);
        \\if (ih >= 0 && ih < H_IN && iw >= 0 && iw < W_IN) {
        \\  val = x[(((size_t)b * (size_t)H_IN + (size_t)ih) * (size_t)W_IN + (size_t)iw) * (size_t)C + (size_t)c];
        \\}
        \\out[(size_t)row * (size_t)total_cols + (size_t)col] = val;
        \\#endif
    ;
};

