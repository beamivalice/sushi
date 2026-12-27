//! Pure leaf containing Qwen4 MSL kernel source constants.
//! Imports ONLY `std`, `../kernels/msl/{affine_int8,fp8_int8,attn}.zig`, and `../tensor/metallib_custom.zig`.
const std = @import("std");
const metal_abi_mod = @import("../metal_abi.zig");
const custom = @import("../tensor/metallib_custom.zig");
const affine_int8 = @import("../kernels/msl/affine_int8.zig");
const fp8_int8 = @import("../kernels/msl/fp8_int8.zig");
const trunk_mod = @import("../kernels/msl/attn.zig");

// ── src/qwen4/gdn_decode.zig ──
pub const gdn_dec = struct {
    pub const K1_SOURCE =
        \\constexpr int NSG = NT / 32;
        \\constexpr int RB = DV / SPLIT;       // dv rows per threadgroup
        \\constexpr int R = RB / NSG;          // dv rows per simdgroup
        \\const int GRP = HV / HK;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint hv = threadgroup_position_in_grid.x / SPLIT;
        \\uint part = threadgroup_position_in_grid.x % SPLIT;
        \\uint hk = hv / GRP;
        \\uint batch_idx = threadgroup_position_in_grid.y;
        \\const device T* qkv_b = qkv + size_t(batch_idx) * C;
        \\const device T* cs_b = conv_state + size_t(batch_idx) * 3 * C;
        \\device T* co_b = conv_out + size_t(batch_idx) * 3 * C;
        \\const device StT* si_b = state_in + size_t(batch_idx) * HV * DV * DK;
        \\device StT* so_b = state_out + size_t(batch_idx) * HV * DV * DK;
        \\device T* y_b = y + size_t(batch_idx) * HV * DV;
        \\threadgroup float qs[DK], ks[DK], vs[DV];
        \\threadgroup float gb[2];
        \\uint row0 = part * RB + sg * R;
        \\float st[R][4];
        \\for (int j = 0; j < R; ++j) {
        \\  uint base = (hv * DV + row0 + j) * DK + lane * 4;
        \\  for (int i = 0; i < 4; ++i) st[j][i] = float(si_b[base + i]);
        \\}
        \\if (sg < 3) {
        \\  uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
        \\  T act[4];
        \\  float sumsq = 0.0f;
        \\  for (int i = 0; i < 4; ++i) {
        \\    uint ch = cb + lane * 4 + i;
        \\    float acc = 0.0f;
        \\    for (int tap = 0; tap < 3; ++tap) acc += float(cs_b[tap * C + ch]) * float(conv_w[ch * 4 + tap]);
        \\    acc += float(qkv_b[ch]) * float(conv_w[ch * 4 + 3]);
        \\    const T conv = T(acc);
        \\    T sy = T(1) / (T(1) + metal::exp(metal::abs(conv))); T sig = conv < T(0) ? sy : T(1) - sy;
        \\    act[i] = conv * sig;
        \\    float v = float(act[i]);
        \\    sumsq += v * v;
        \\  }
        \\  if (sg < 2) {
        \\    sumsq = simd_sum(sumsq);
        \\    float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
        \\    const T scale = sg == 0 ? q_scale : k_scale;
        \\    threadgroup float* dst = sg == 0 ? qs : ks;
        \\    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = float(scale * T(1) * T(float(act[i]) * inv));
        \\  } else {
        \\    for (int i = 0; i < 4; ++i) vs[lane * 4 + i] = float(act[i]);
        \\  }
        \\  if (part == 0 && (sg == 2 || hv % GRP == 0)) {
        \\    for (int i = 0; i < 4; ++i) {
        \\      uint ch = cb + lane * 4 + i;
        \\      co_b[ch] = cs_b[C + ch];
        \\      co_b[C + ch] = cs_b[2 * C + ch];
        \\      co_b[2 * C + ch] = qkv_b[ch];
        \\    }
        \\  }
        \\}
        \\if (sg == (NSG > 3 ? 3 : 0) && lane == 31) {
        \\  const bool ab_packed = (a_in_shape[2] == 2 * HV);
        \\  const size_t ab_off = size_t(batch_idx) * uint(a_in_shape[2]);
        \\  const T bv = ab_packed ? a_in[ab_off + HV + hv] : b_in[ab_off + hv];
        \\  T by = T(1) / (T(1) + metal::exp(metal::abs(bv))); T bsig = bv < T(0) ? by : T(1) - by;
        \\  gb[1] = float(bsig);
        \\  const float apd_raw = float(a_in[ab_off + hv]) + float(dt_bias[hv]);
        \\  const float apd = GATE_F32 ? apd_raw : float(T(apd_raw));
        \\  float sp = sushi_log1p(metal::precise::exp(apd));
        \\  float ea = metal::precise::exp(float(A_log[hv]));
        \\  const float g_raw = metal::precise::exp(-(ea * sp));
        \\  gb[0] = GATE_F32 ? g_raw : float(T(g_raw));
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float kk[4], qq[4];
        \\for (int i = 0; i < 4; ++i) { kk[i] = ks[lane * 4 + i]; qq[i] = qs[lane * 4 + i]; }
        \\const float g = gb[0], beta = gb[1];
        \\for (int j = 0; j < R; ++j) {
        \\  uint dv = row0 + j;
        \\  float kv_mem = 0.0f;
        \\  for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] * g; kv_mem += st[j][i] * kk[i]; }
        \\  kv_mem = simd_sum(kv_mem);
        \\  float delta = (vs[dv] - kv_mem) * beta;
        \\  float out = 0.0f;
        \\  for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] + kk[i] * delta; out += st[j][i] * qq[i]; }
        \\  out = simd_sum(out);
        \\  uint base = (hv * DV + dv) * DK + lane * 4;
        \\  for (int i = 0; i < 4; ++i) so_b[base + i] = static_cast<StT>(st[j][i]);
        \\  if (lane == 0) y_b[hv * DV + dv] = static_cast<T>(out);
        \\}
    ;
    pub const K1S_SETUP_PRE =
        \\const int NSG = NT / 32;
        \\constexpr int RB = DV / SPLIT;
        \\const int R = RB / NSG;
        \\const int GRP = HV / HK;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint hv = threadgroup_position_in_grid.x / SPLIT;
        \\uint part = threadgroup_position_in_grid.x % SPLIT;
        \\uint hk = hv / GRP;
        \\#ifdef SUSHI_METALLIB
        \\constexpr int R_CAP = 4;
        \\float st[R_CAP][4];
        \\#else
        \\constexpr int R_CAP = R;
        \\float st[R][4];
        \\#endif
    ;
    pub const K1S_SETUP_TG =
        \\alignas(16) threadgroup Stage qs[K1S_CAP][DK], ks[K1S_CAP][DK], vs[K1S_CAP][DV];
    ;
    pub const K1S_SETUP_POST =
        \\uint row0 = part * RB + sg * R;
    ;
    pub const K1S_STATE_LOAD =
        \\#pragma clang loop unroll(full)
        \\for (int j = 0; j < R_CAP; ++j) if (j < R) {
        \\  uint base = (hv * DV + row0 + j) * DK + lane * 4;
        \\  const metal::vec<StT, 4> sv = *(const device metal::vec<StT, 4>*)(state_in + base);
        \\  st[j][0] = float(sv.x); st[j][1] = float(sv.y); st[j][2] = float(sv.z); st[j][3] = float(sv.w);
        \\}
    ;
    pub const K1S_SETUP = K1S_SETUP_PRE ++ "\n" ++ K1S_SETUP_TG ++ "\n" ++ K1S_SETUP_POST;
    pub const K1S_STEP_BODY = k1sStage(false) ++ "\n" ++ k1sRecur(false);
    pub const K1S_FOLD_NOCAP_STAGE = k1sStage(true);
    pub const K1S_FOLD_NOCAP_RECUR = k1sRecur(true);
    pub fn k1sStage(comptime wide: bool) []const u8 {
        const conv_load = if (wide)
            \\    #pragma clang loop unroll(full)
            \\    for (int i = 0; i < 4; ++i) {
            \\      uint ch = cb + lane * 4 + (i & 2);
            \\      const metal::vec<T, 8> pair = *(const device metal::vec<T, 8>*)(conv_w + ch * 4);
            \\      const int off = (i & 1) * 4;
            \\      const metal::vec<T, 4> cw(pair[off], pair[off + 1], pair[off + 2], pair[off + 3]);
        else
            \\    for (int i = 0; i < 4; ++i) {
            \\      uint ch = cb + lane * 4 + i;
            \\      const metal::vec<T, 4> cw = *(const device metal::vec<T, 4>*)(conv_w + ch * 4);
        ;
        return
        \\  // q, k and v of every token in this chunk are independent work items: spread them over the simdgroups.
        \\  for (int item = int(sg); item < 3 * tc; item += NSG) {
        \\    const int kind = item / tc;
        \\    const int lt = item % tc;
        \\    const int t = t0 + lt;
        \\    uint cb = kind == 0 ? hk * DK : (kind == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
        \\    T act[4];
        \\    float sumsq = 0.0f;
        \\    metal::vec<T, 4> xt[4];
        \\    #pragma clang loop unroll(full)
        \\    for (int tap = 0; tap < 4; ++tap) {
        \\      int w = t + tap;
        \\      xt[tap] = w < 3
        \\          ? *(const device metal::vec<T, 4>*)(conv_state + uint(w) * uint(C) + cb + lane * 4)
        \\          : *(const device metal::vec<T, 4>*)(qkv + uint(w - 3) * uint(C) + cb + lane * 4);
        \\    }
        ++ "\n" ++ conv_load ++ "\n" ++
            \\      float acc = 0.0f;
            \\      acc += float(xt[0][i]) * float(cw.x);
            \\      acc += float(xt[1][i]) * float(cw.y);
            \\      acc += float(xt[2][i]) * float(cw.z);
            \\      acc += float(xt[3][i]) * float(cw.w);
            \\      const T conv = T(acc);
            \\      T sy = T(1) / (T(1) + metal::exp(metal::abs(conv))); T sig = conv < T(0) ? sy : T(1) - sy;
            \\      act[i] = conv * sig;
            \\      float v = float(act[i]);
            \\      sumsq += v * v;
            \\    }
            \\    if (kind < 2) {
            \\      sumsq = simd_sum(sumsq);
            \\      float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
            \\      const T scale = kind == 0 ? q_scale : k_scale;
            \\      threadgroup Stage* dst = kind == 0 ? qs[lt] : ks[lt];
            \\      for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = Stage(scale * T(1) * T(float(act[i]) * inv));
            \\    } else {
            \\      for (int i = 0; i < 4; ++i) vs[lt][lane * 4 + i] = Stage(act[i]);
            \\    }
            \\  }
            \\  if (t0 == 0 && sg < 3 && part == 0 && (sg == 2 || hv % GRP == 0)) {
            \\    uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
            \\    uint ch0 = cb + lane * 4;
            \\    for (int j = 0; j < 3; ++j) {
            \\      int w = TL + j;
            \\      *(device metal::vec<T, 4>*)(conv_out + uint(j) * uint(C) + ch0) = w < 3
            \\          ? *(const device metal::vec<T, 4>*)(conv_state + uint(w) * uint(C) + ch0)
            \\          : *(const device metal::vec<T, 4>*)(qkv + uint(w - 3) * uint(C) + ch0);
            \\    }
            \\  }
            \\  // Keep (g, beta) per chunk step in simdgroup registers (tc <= K1S_CAP <= 9 < 32) and broadcast via
            \\  // simd_shuffle so CAP=4 TG SRAM fits in 8,192 B exact (4 TGs/core instead of 3 at 8,224 B).
            \\  float g_lane = 0.0f, beta_lane = 0.0f;
            \\  if (lane < uint(tc)) {
            \\    const int lt = int(lane);
            \\    const int t = t0 + lt;
            \\    const bool ab_packed = (a_in_shape[2] == 2 * HV);
            \\    const int a_stride = ab_packed ? (2 * HV) : HV;
            \\    float ea = metal::precise::exp(float(A_log[hv]));
            \\    const T bv = ab_packed ? a_in[t * a_stride + HV + hv] : b_in[t * HV + hv];
            \\    T by = T(1) / (T(1) + metal::exp(metal::abs(bv))); T bsig = bv < T(0) ? by : T(1) - by;
            \\    beta_lane = float(bsig);
            \\    const float apd_raw = float(a_in[t * a_stride + hv]) + float(dt_bias[hv]);
            \\    const float apd = GATE_F32 ? apd_raw : float(T(apd_raw));
            \\    float sp = sushi_log1p(metal::precise::exp(apd));
            \\    const float g_raw = metal::precise::exp(-(ea * sp));
            \\    g_lane = GATE_F32 ? g_raw : float(T(g_raw));
            \\  }
            \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        ;
    }
    pub fn k1sRecur(comptime wide: bool) []const u8 {
        const qk_load = if (wide)
            \\    const float4 kk = float4(*(const threadgroup metal::vec<T, 4>*)(ks[lt] + lane * 4));
            \\    const float4 qq = float4(*(const threadgroup metal::vec<T, 4>*)(qs[lt] + lane * 4));
        else
            \\    float kk[4], qq[4];
            \\    for (int i = 0; i < 4; ++i) { kk[i] = float(ks[lt][lane * 4 + i]); qq[i] = float(qs[lt][lane * 4 + i]); }
        ;
        return
        \\  for (int lt = 0; lt < tc; ++lt) {
        \\    const int t = t0 + lt;
        ++ "\n" ++ qk_load ++ "\n" ++
            \\    const float g = metal::simd_shuffle(g_lane, ushort(lt));
            \\    const float beta = metal::simd_shuffle(beta_lane, ushort(lt));
            \\    #pragma clang loop unroll(full)
            \\    for (int j = 0; j < R_CAP; ++j) if (j < R) {
            \\      uint dv = row0 + j;
            \\      float kv_mem = 0.0f;
            \\      for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] * g; kv_mem += st[j][i] * kk[i]; }
            \\      kv_mem = simd_sum(kv_mem);
            \\      float delta = (float(vs[lt][dv]) - kv_mem) * beta;
            \\      float out = 0.0f;
            \\      for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] + kk[i] * delta; out += st[j][i] * qq[i]; }
            \\      out = simd_sum(out);
        ;
    }
    pub const K1S_SEQ_CAP =
        \\#ifdef SUSHI_METALLIB
        \\constexpr int K1S_CAP = 9;
        \\#else
        \\constexpr int K1S_CAP = TL < 9 ? TL : 9;
        \\#endif
    ;
    pub const K1S_STATE_STORE =
        \\#pragma clang loop unroll(full)
        \\for (int j = 0; j < R_CAP; ++j) if (j < R) {
        \\  uint base = (hv * DV + row0 + j) * DK + lane * 4;
        \\  *(device metal::vec<StT, 4>*)(state_out + base) = metal::vec<StT, 4>(
        \\      static_cast<StT>(st[j][0]), static_cast<StT>(st[j][1]),
        \\      static_cast<StT>(st[j][2]), static_cast<StT>(st[j][3]));
        \\}
    ;
    pub const K1S_CAP_STORE =
        \\      if (t + 1 < TL) {
        \\        uint sbase = uint(t) * uint(HV * DV * DK) + (hv * DV + dv) * DK + lane * 4;
        \\        for (int i = 0; i < 4; ++i) {
        \\          state_seq[sbase + i] = static_cast<StT>(st[j][i]);
        \\          st[j][i] = static_cast<float>(state_seq[sbase + i]);
        \\        }
        \\      }
        \\    }
        \\  }
    ;
    pub const K1S_NOCAP_STORE =
        \\      if (t + 1 < TL) {
        \\        for (int i = 0; i < 4; ++i) st[j][i] = static_cast<float>(static_cast<StT>(st[j][i]));
        \\      }
        \\    }
        \\  }
    ;
    pub fn k1sSeqSource(comptime stage: []const u8, comptime inner_tail: []const u8) [:0]const u8 {
        return K1S_SEQ_CAP ++ "\n" ++ stage ++ "\n" ++ K1S_SETUP ++ "\n" ++ K1S_STATE_LOAD ++ "\n" ++
            \\if (TL <= K1S_CAP) {
            \\  const int t0 = 0;
            \\  const int tc = TL;
        ++ "\n" ++ K1S_STEP_BODY ++ "\n" ++
            \\      if (lane == 0) y[(t * HV + hv) * DV + dv] = static_cast<T>(out);
        ++ "\n" ++ inner_tail ++ "\n" ++
            \\} else {
            \\  for (int t0 = 0; t0 < TL; t0 += K1S_CAP) {
            \\    if (t0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    const int tc = metal::min(K1S_CAP, TL - t0);
        ++ "\n" ++ K1S_STEP_BODY ++ "\n" ++
            \\      if (lane == 0) y[(t * HV + hv) * DV + dv] = static_cast<T>(out);
        ++ "\n" ++ inner_tail ++ "\n" ++
            \\  }
            \\}
        ++ "\n" ++ K1S_STATE_STORE;
    }
    pub const K1S_SOURCE = k1sSeqSource("typedef float Stage;", K1S_CAP_STORE);
    pub const K1S_NOCAP_SOURCE = k1sSeqSource("typedef T Stage;", K1S_NOCAP_STORE);
    pub const K1S_FOLD_CONV_IN =
        \\  if (sg < 3 && (sg == 2 || hv % GRP == 0)) {
        \\    uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
        \\    uint ch0 = cb + lane * 4;
        \\    for (int w = 0; w < 3 + TL; ++w) {
        \\      *(device metal::vec<T, 4>*)(conv_in + uint(w) * uint(C) + ch0) = w < 3
        \\          ? *(const device metal::vec<T, 4>*)(conv_state + uint(w) * uint(C) + ch0)
        \\          : *(const device metal::vec<T, 4>*)(qkv + uint(w - 3) * uint(C) + ch0);
        \\    }
        \\  }
    ;
    pub const K1S_FOLD_GATE =
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  for (uint lt = sg; lt < uint(tc); lt += uint(NSG)) {
        \\    float xs[4];
        \\    float sumsq = 0.0f;
        \\    for (int i = 0; i < 4; ++i) { xs[i] = float(ys[lt][lane * 4 + i]); sumsq += xs[i] * xs[i]; }
        \\    sumsq = simd_sum(sumsq);
        \\    float inv = metal::precise::rsqrt(sumsq / float(DV) + eps);
        \\    uint base = ((uint(t0) + lt) * HV + hv) * DV + lane * 4;
        \\    const metal::vec<T, 4> nw4 = *(const device metal::vec<T, 4>*)(norm_w + lane * 4);
        \\    const metal::vec<T, 4> z4 = *(const device metal::vec<T, 4>*)(z + base);
        \\    metal::vec<T, 4> out4;
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 4; ++i) {
        \\      const T normed = nw4[i] * T(xs[i] * inv);
        \\      const T zv = z4[i];
        \\      T sy = T(1) / (T(1) + metal::exp(metal::abs(zv))); T sig = zv < T(0) ? sy : T(1) - sy;
        \\      out4[i] = SWISH ? (zv * sig) * normed : normed * sig;
        \\    }
        \\    *(device metal::vec<T, 4>*)(gated + base) = out4;
        \\  }
    ;
    pub const K1_FOLD_SOURCE =
        \\constexpr int NSG = NT / 32;
        \\constexpr int R = DV / NSG;
        \\const int GRP = HV / HK;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint hv = threadgroup_position_in_grid.x;
        \\uint hk = hv / GRP;
        \\threadgroup float qs[DK], ks[DK], vs[DV], ys[DV];
        \\threadgroup float gb[2];
        \\uint row0 = sg * R;
        \\float st[R][4];
        \\#pragma clang loop unroll(full)
        \\for (int j = 0; j < R; ++j) {
        \\  uint base = (hv * DV + row0 + j) * DK + lane * 4;
        \\  const metal::vec<StT, 4> sv = *(const device metal::vec<StT, 4>*)(state_in + base);
        \\  st[j][0] = float(sv.x); st[j][1] = float(sv.y); st[j][2] = float(sv.z); st[j][3] = float(sv.w);
        \\}
        \\if (sg < 3) {
        \\  uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
        \\  T act[4];
        \\  float sumsq = 0.0f;
        \\  for (int i = 0; i < 4; ++i) {
        \\    uint ch = cb + lane * 4 + i;
        \\    float acc = 0.0f;
        \\    for (int tap = 0; tap < 3; ++tap) acc += float(conv_state[tap * C + ch]) * float(conv_w[ch * 4 + tap]);
        \\    acc += float(qkv[ch]) * float(conv_w[ch * 4 + 3]);
        \\    const T conv = T(acc);
        \\    T sy = T(1) / (T(1) + metal::exp(metal::abs(conv))); T sig = conv < T(0) ? sy : T(1) - sy;
        \\    act[i] = conv * sig;
        \\    float v = float(act[i]);
        \\    sumsq += v * v;
        \\  }
        \\  if (sg < 2) {
        \\    sumsq = simd_sum(sumsq);
        \\    float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
        \\    const T scale = sg == 0 ? q_scale : k_scale;
        \\    threadgroup float* dst = sg == 0 ? qs : ks;
        \\    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = float(scale * T(1) * T(float(act[i]) * inv));
        \\  } else {
        \\    for (int i = 0; i < 4; ++i) vs[lane * 4 + i] = float(act[i]);
        \\  }
        \\  if (sg == 2 || hv % GRP == 0) {
        \\    for (int i = 0; i < 4; ++i) {
        \\      uint ch = cb + lane * 4 + i;
        \\      conv_out[ch] = conv_state[C + ch];
        \\      conv_out[C + ch] = conv_state[2 * C + ch];
        \\      conv_out[2 * C + ch] = qkv[ch];
        \\    }
        \\  }
        \\}
        \\if (sg == (NSG > 3 ? 3 : 0) && lane == 31) {
        \\  const bool ab_packed = (a_in_shape[2] == 2 * HV);
        \\  const T bv = ab_packed ? a_in[HV + hv] : b_in[hv];
        \\  T by = T(1) / (T(1) + metal::exp(metal::abs(bv))); T bsig = bv < T(0) ? by : T(1) - by;
        \\  gb[1] = float(bsig);
        \\  const float apd_raw = float(a_in[hv]) + float(dt_bias[hv]);
        \\  const float apd = GATE_F32 ? apd_raw : float(T(apd_raw));
        \\  float sp = sushi_log1p(metal::precise::exp(apd));
        \\  float ea = metal::precise::exp(float(A_log[hv]));
        \\  const float g_raw = metal::precise::exp(-(ea * sp));
        \\  gb[0] = GATE_F32 ? g_raw : float(T(g_raw));
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float kk[4], qq[4];
        \\for (int i = 0; i < 4; ++i) { kk[i] = ks[lane * 4 + i]; qq[i] = qs[lane * 4 + i]; }
        \\const float g = gb[0], beta = gb[1];
        \\#pragma clang loop unroll(full)
        \\for (int j = 0; j < R; ++j) {
        \\  uint dv = row0 + j;
        \\  float kv_mem = 0.0f;
        \\  for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] * g; kv_mem += st[j][i] * kk[i]; }
        \\  kv_mem = simd_sum(kv_mem);
        \\  float delta = (vs[dv] - kv_mem) * beta;
        \\  float out = 0.0f;
        \\  for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] + kk[i] * delta; out += st[j][i] * qq[i]; }
        \\  out = simd_sum(out);
        \\  uint base = (hv * DV + dv) * DK + lane * 4;
        \\  *(device metal::vec<StT, 4>*)(state_out + base) = metal::vec<StT, 4>(
        \\      static_cast<StT>(st[j][0]), static_cast<StT>(st[j][1]),
        \\      static_cast<StT>(st[j][2]), static_cast<StT>(st[j][3]));
        \\  if (lane == 0) ys[dv] = float(static_cast<T>(out));
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (sg == 0) {
        \\  float xs[4];
        \\  float sumsq = 0.0f;
        \\  for (int i = 0; i < 4; ++i) { xs[i] = ys[lane * 4 + i]; sumsq += xs[i] * xs[i]; }
        \\  sumsq = simd_sum(sumsq);
        \\  float inv = metal::precise::rsqrt(sumsq / float(DV) + eps);
        \\  uint base = hv * DV + lane * 4;
        \\  for (int i = 0; i < 4; ++i) {
        \\    const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
        \\    const T zv = z[base + i];
        \\    T sy = T(1) / (T(1) + metal::exp(metal::abs(zv))); T sig = zv < T(0) ? sy : T(1) - sy;
        \\    gated[base + i] = SWISH ? (zv * sig) * normed : normed * sig;
        \\  }
        \\}
    ;
    pub const K1_FOLD_SLOTS_SOURCE =
        \\constexpr int NSG = NT / 32;
        \\constexpr int R = DV / NSG;
        \\const int GRP = HV / HK;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint hv = threadgroup_position_in_grid.x;
        \\uint slot_idx = threadgroup_position_in_grid.y;
        \\uint hk = hv / GRP;
        \\const device T* qkv_b = qkv + size_t(slot_idx) * C;
        \\const device T* z_b = z + size_t(slot_idx) * (HV * DV);
        \\device T* gated_b = gated + size_t(slot_idx) * (HV * DV);
        \\const device T* cs_b = (slot_idx == 0) ? cs0 : ((slot_idx == 1) ? cs1 : ((slot_idx == 2) ? cs2 : cs3));
        \\const device StT* si_b = (slot_idx == 0) ? si0 : ((slot_idx == 1) ? si1 : ((slot_idx == 2) ? si2 : si3));
        \\device T* co_b = (slot_idx == 0) ? co0 : ((slot_idx == 1) ? co1 : ((slot_idx == 2) ? co2 : co3));
        \\device StT* so_b = (slot_idx == 0) ? so0 : ((slot_idx == 1) ? so1 : ((slot_idx == 2) ? so2 : so3));
        \\threadgroup float qs[DK], ks[DK], vs[DV], ys[DV];
        \\threadgroup float gb[2];
        \\uint row0 = sg * R;
        \\float st[R][4];
        \\#pragma clang loop unroll(full)
        \\for (int j = 0; j < R; ++j) {
        \\  uint base = (hv * DV + row0 + j) * DK + lane * 4;
        \\  const metal::vec<StT, 4> sv = *(const device metal::vec<StT, 4>*)(si_b + base);
        \\  st[j][0] = float(sv.x); st[j][1] = float(sv.y); st[j][2] = float(sv.z); st[j][3] = float(sv.w);
        \\}
        \\if (sg < 3) {
        \\  uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
        \\  T act[4];
        \\  float sumsq = 0.0f;
        \\  for (int i = 0; i < 4; ++i) {
        \\    uint ch = cb + lane * 4 + i;
        \\    float acc = 0.0f;
        \\    for (int tap = 0; tap < 3; ++tap) acc += float(cs_b[tap * C + ch]) * float(conv_w[ch * 4 + tap]);
        \\    acc += float(qkv_b[ch]) * float(conv_w[ch * 4 + 3]);
        \\    const T conv = T(acc);
        \\    T sy = T(1) / (T(1) + metal::exp(metal::abs(conv))); T sig = conv < T(0) ? sy : T(1) - sy;
        \\    act[i] = conv * sig;
        \\    float v = float(act[i]);
        \\    sumsq += v * v;
        \\  }
        \\  if (sg < 2) {
        \\    sumsq = simd_sum(sumsq);
        \\    float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
        \\    const T scale = sg == 0 ? q_scale : k_scale;
        \\    threadgroup float* dst = sg == 0 ? qs : ks;
        \\    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = float(scale * T(1) * T(float(act[i]) * inv));
        \\  } else {
        \\    for (int i = 0; i < 4; ++i) vs[lane * 4 + i] = float(act[i]);
        \\  }
        \\  if (sg == 2 || hv % GRP == 0) {
        \\    for (int i = 0; i < 4; ++i) {
        \\      uint ch = cb + lane * 4 + i;
        \\      co_b[ch] = cs_b[C + ch];
        \\      co_b[C + ch] = cs_b[2 * C + ch];
        \\      co_b[2 * C + ch] = qkv_b[ch];
        \\    }
        \\  }
        \\}
        \\if (sg == (NSG > 3 ? 3 : 0) && lane == 31) {
        \\  const bool ab_packed = (a_in_shape[2] == 2 * HV);
        \\  const size_t a_off = size_t(slot_idx) * uint(a_in_shape[2]);
        \\  const T bv = ab_packed ? a_in[a_off + HV + hv] : b_in[size_t(slot_idx) * HV + hv];
        \\  T by = T(1) / (T(1) + metal::exp(metal::abs(bv))); T bsig = bv < T(0) ? by : T(1) - by;
        \\  gb[1] = float(bsig);
        \\  const float apd_raw = float(a_in[a_off + hv]) + float(dt_bias[hv]);
        \\  const float apd = GATE_F32 ? apd_raw : float(T(apd_raw));
        \\  float sp = sushi_log1p(metal::precise::exp(apd));
        \\  float ea = metal::precise::exp(float(A_log[hv]));
        \\  const float g_raw = metal::precise::exp(-(ea * sp));
        \\  gb[0] = GATE_F32 ? g_raw : float(T(g_raw));
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float kk[4], qq[4];
        \\for (int i = 0; i < 4; ++i) { kk[i] = ks[lane * 4 + i]; qq[i] = qs[lane * 4 + i]; }
        \\const float g = gb[0], beta = gb[1];
        \\#pragma clang loop unroll(full)
        \\for (int j = 0; j < R; ++j) {
        \\  uint dv = row0 + j;
        \\  float kv_mem = 0.0f;
        \\  for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] * g; kv_mem += st[j][i] * kk[i]; }
        \\  kv_mem = simd_sum(kv_mem);
        \\  float delta = (vs[dv] - kv_mem) * beta;
        \\  float out = 0.0f;
        \\  for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] + kk[i] * delta; out += st[j][i] * qq[i]; }
        \\  out = simd_sum(out);
        \\  uint base = (hv * DV + dv) * DK + lane * 4;
        \\  *(device metal::vec<StT, 4>*)(so_b + base) = metal::vec<StT, 4>(
        \\      static_cast<StT>(st[j][0]), static_cast<StT>(st[j][1]),
        \\      static_cast<StT>(st[j][2]), static_cast<StT>(st[j][3]));
        \\  if (lane == 0) ys[dv] = float(static_cast<T>(out));
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (sg == 0) {
        \\  float xs[4];
        \\  float sumsq = 0.0f;
        \\  for (int i = 0; i < 4; ++i) { xs[i] = ys[lane * 4 + i]; sumsq += xs[i] * xs[i]; }
        \\  sumsq = simd_sum(sumsq);
        \\  float inv = metal::precise::rsqrt(sumsq / float(DV) + eps);
        \\  uint base = hv * DV + lane * 4;
        \\  for (int i = 0; i < 4; ++i) {
        \\    const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
        \\    const T zv = z_b[base + i];
        \\    T sy = T(1) / (T(1) + metal::exp(metal::abs(zv))); T sig = zv < T(0) ? sy : T(1) - sy;
        \\    gated_b[base + i] = SWISH ? (zv * sig) * normed : normed * sig;
        \\  }
        \\}
    ;
    pub const K1S_SETUP_PRE_CT =
        \\constexpr int NSG = NT / 32;
        \\constexpr int RB = DV / SPLIT;
        \\constexpr int R = RB / NSG;
        \\const int GRP = HV / HK;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint hv = threadgroup_position_in_grid.x / SPLIT;
        \\uint part = threadgroup_position_in_grid.x % SPLIT;
        \\uint hk = hv / GRP;
        \\typedef T Stage;
        \\const int K1S_CAP = CAP;
        \\// Q/K/V already round to T. Each SIMD group owns disjoint V rows,
        \\// reused for Y until the norm-gate barrier. 768 bytes per token.
        \\typedef T Row[DK];
        \\static_assert(DK == DV, "GDN row widths must match");
        \\alignas(16) threadgroup Row small[3 * 2], medium[3 * 4], large[3 * 9];
        \\threadgroup Row* qs = CAP <= 2 ? small : (CAP <= 4 ? medium : large);
        \\threadgroup Row* ks = qs + CAP;
        \\threadgroup Row* vs = ks + CAP;
        \\threadgroup Row* ys = vs;
    ;
    pub const K1S_FOLD_NOCAP_AB =
        \\  if (part == 0 && hv == 0 && a_in_shape[2] == 2 * HV) {
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const uint nab = metal::min(uint(TL) * 2 * HV, uint(a_in_shape[0]) * uint(a_in_shape[1]) * uint(a_in_shape[2]));
        \\    for (uint i = tid; i < nab; i += NT) ab_out[i] = a_in[i];
        \\  }
    ;
    pub const K1S_FOLD_NOCAP_SOURCE =
        K1S_SETUP_PRE_CT ++ "\n" ++
        \\if (TL <= K1S_CAP) {
        \\  const int t0 = 0;
        \\  const int tc = TL;
        ++ "\n" ++ K1S_FOLD_NOCAP_STAGE ++ "\n" ++
        \\  // Tile rows after staging so convolution and full-head state never overlap.
        \\  constexpr int R_CAP = 4;
        \\  #pragma clang loop unroll(disable)
        \\  for (int r = 0; r < R; r += R_CAP) {
        \\    uint row0 = sg * R + r;
        \\    float st[R_CAP][4];
        ++ "\n" ++ K1S_STATE_LOAD ++ "\n" ++ K1S_FOLD_NOCAP_RECUR ++ "\n" ++
        \\      simdgroup_barrier(mem_flags::mem_threadgroup);
        \\      if (lane == 0) ys[lt][dv] = T(out);
        ++ "\n" ++ K1S_NOCAP_STORE ++ "\n" ++ K1S_STATE_STORE ++ "\n" ++
        \\  }
        ++ "\n" ++ K1S_FOLD_CONV_IN ++ "\n" ++ K1S_FOLD_GATE ++ "\n" ++ K1S_FOLD_NOCAP_AB ++ "\n" ++
        \\} else {
        \\  constexpr int R_CAP = R;
        \\  float st[R_CAP][4];
        ++ "\n" ++ K1S_SETUP_POST ++ "\n" ++ K1S_STATE_LOAD ++ "\n" ++
        \\  for (int t0 = 0; t0 < TL; t0 += K1S_CAP) {
        \\    if (t0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    const int tc = metal::min(K1S_CAP, TL - t0);
        ++ "\n" ++ K1S_FOLD_NOCAP_STAGE ++ "\n" ++ K1S_FOLD_NOCAP_RECUR ++ "\n" ++
        \\      simdgroup_barrier(mem_flags::mem_threadgroup);
        \\      if (lane == 0) ys[lt][dv] = T(out);
        ++ "\n" ++ K1S_NOCAP_STORE ++ "\n" ++
        \\    if (t0 + K1S_CAP >= TL) {
        ++ "\n" ++ K1S_STATE_STORE ++ "\n" ++ K1S_FOLD_CONV_IN ++ "\n" ++ K1S_FOLD_NOCAP_AB ++ "\n" ++
        \\    }
        ++ "\n" ++ K1S_FOLD_GATE ++ "\n" ++
        \\  }
        \\}
        ;
    pub const K1S_FOLD_TG =
        \\#ifdef SUSHI_METALLIB
        \\const int K1S_CAP = CAP;
        \\typedef float TgRowK[DK];
        \\typedef float TgRowV[DV];
        \\threadgroup TgRowV tg2_ys[2];
        \\alignas(16) threadgroup TgRowK tg2_qs[2], tg2_ks[2];
        \\threadgroup TgRowV tg2_vs[2];
        \\threadgroup TgRowV tg4_ys[4];
        \\alignas(16) threadgroup TgRowK tg4_qs[4], tg4_ks[4];
        \\threadgroup TgRowV tg4_vs[4];
        \\threadgroup TgRowV tg9_ys[9];
        \\alignas(16) threadgroup TgRowK tg9_qs[9], tg9_ks[9];
        \\threadgroup TgRowV tg9_vs[9];
        \\threadgroup TgRowV* ys = (CAP <= 2) ? tg2_ys : ((CAP <= 4) ? tg4_ys : tg9_ys);
        \\threadgroup TgRowK* qs = (CAP <= 2) ? tg2_qs : ((CAP <= 4) ? tg4_qs : tg9_qs);
        \\threadgroup TgRowK* ks = (CAP <= 2) ? tg2_ks : ((CAP <= 4) ? tg4_ks : tg9_ks);
        \\threadgroup TgRowV* vs = (CAP <= 2) ? tg2_vs : ((CAP <= 4) ? tg4_vs : tg9_vs);
        \\#else
        \\constexpr int K1S_CAP = CAP;
        \\threadgroup float ys[K1S_CAP][DV];
        \\alignas(16) threadgroup float qs[K1S_CAP][DK], ks[K1S_CAP][DK], vs[K1S_CAP][DV];
        \\#endif
    ;
    pub const K1S_FOLD_SOURCE =
        K1S_SETUP_PRE ++ "\ntypedef float Stage;\n" ++ K1S_FOLD_TG ++ "\n" ++ K1S_SETUP_POST ++ "\n" ++ K1S_STATE_LOAD ++ "\n" ++
        \\if (TL <= K1S_CAP) {
        \\  const int t0 = 0;
        \\  const int tc = TL;
        ++ "\n" ++ K1S_STEP_BODY ++ "\n" ++
        \\      if (lane == 0) ys[lt][dv] = float(static_cast<T>(out));
        ++ "\n" ++ K1S_CAP_STORE ++ "\n" ++ K1S_STATE_STORE ++ "\n" ++ K1S_FOLD_CONV_IN ++ "\n" ++ K1S_FOLD_GATE ++ "\n" ++
        \\} else {
        \\  for (int t0 = 0; t0 < TL; t0 += K1S_CAP) {
        \\    if (t0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    const int tc = metal::min(K1S_CAP, TL - t0);
        ++ "\n" ++ K1S_STEP_BODY ++ "\n" ++
        \\      if (lane == 0) ys[lt][dv] = float(static_cast<T>(out));
        ++ "\n" ++ K1S_CAP_STORE ++ "\n" ++
        \\    if (t0 + K1S_CAP >= TL) {
        ++ "\n" ++ K1S_STATE_STORE ++ "\n" ++ K1S_FOLD_CONV_IN ++ "\n" ++
        \\    }
        ++ "\n" ++ K1S_FOLD_GATE ++ "\n" ++
        \\  }
        \\}
        ;
};

// ── src/qwen4/qwen4_attn_kernels.zig ──
pub const qattn_k = struct {
    pub const QK_NORM_ROPE_SOURCE =
        \\constexpr uint HD = 128;
        \\uint head = threadgroup_position_in_grid.x;
        \\uint lane = thread_position_in_threadgroup.x;
        \\bool is_q = head < uint(HQ);
        \\const device T* src = is_q ? (q + head * HD) : (k + (head - uint(HQ)) * HD);
        \\const device T* w = is_q ? qw : kw;
        \\device T* dst = is_q ? (oq + head * HD) : (ok + (head - uint(HQ)) * HD);
        \\uint base = lane * 4;
        \\float acc = 0.0f;
        \\for (uint i = 0; i < 4; ++i) {
        \\    float v = float(src[base + i]);
        \\    acc += v * v;
        \\}
        \\acc = simd_sum(acc);
        \\float inv = metal::precise::rsqrt(acc / float(HD) + float(eps));
        \\T nrm[4];
        \\for (uint i = 0; i < 4; ++i) {
        \\    nrm[i] = w[base + i] * T(float(src[base + i]) * inv);
        \\}
        \\const uint half_rd = uint(RD) / 2;
        \\float partner[4];
        \\for (uint i = 0; i < 4; ++i) {
        \\    partner[i] = simd_shuffle(float(nrm[i]), lane ^ (half_rd / 4));
        \\}
        \\for (uint i = 0; i < 4; ++i) {
        \\    uint j = base + i;
        \\    T r;
        \\    if (j < half_rd) {
        \\        r = T(float(nrm[i]) * angles[j] - partner[i] * angles[half_rd + j]);
        \\    } else if (j < uint(RD)) {
        \\        r = T(partner[i] * angles[j] + float(nrm[i]) * angles[j - half_rd]);
        \\    } else {
        \\        r = nrm[i];
        \\    }
        \\    if (SCALED != 0) {
        \\        r = r * ms[j];
        \\    }
        \\    dst[j] = r;
        \\}
    ;
    pub const QK_NORM_ROPE_256_SOURCE =
        \\constexpr uint HD = 256;
        \\const uint half_rd = uint(RD) / 2;
        \\uint S = uint(q_shape[1]);
        \\uint q_stride = uint(q_shape[3]);
        \\uint row = threadgroup_position_in_grid.x;
        \\uint tid = thread_position_in_threadgroup.x;
        \\uint simd_lane = thread_index_in_simdgroup;
        \\uint simd_group = simdgroup_index_in_threadgroup;
        \\uint q_rows = uint(HQ) * S;
        \\bool is_q = row < q_rows;
        \\uint local_row = is_q ? row : row - q_rows;
        \\uint head = local_row / S;
        \\uint seq = local_row % S;
        \\// Inputs are row-contiguous [1, S, H, 256] or packed q+gate [1, S, HQ, 512]; outputs head-major [1, H, S, 256].
        \\const device T* src = is_q ? (q + (size_t)(seq * uint(HQ) + head) * (size_t)q_stride)
        \\                           : (k + (size_t)(seq * uint(HK) + head) * (size_t)HD);
        \\const device T* w = is_q ? qw : kw;
        \\device T* dst = is_q ? (oq + local_row * HD) : (ok + local_row * HD);
        \\uint base = tid * 4;
        \\threadgroup float local_sums[32];
        \\threadgroup float local_inv[1];
        \\threadgroup T nrm[HD];
        \\float acc = 0.0f;
        \\for (uint i = 0; i < 4; ++i) {
        \\    float v = float(src[base + i]);
        \\    acc += v * v;
        \\}
        \\acc = simd_sum(acc);
        \\if (simd_group == 0) {
        \\    local_sums[simd_lane] = 0.0f;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (simd_lane == 0) {
        \\    local_sums[simd_group] = acc;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (simd_group == 0) {
        \\    acc = simd_sum(local_sums[simd_lane]);
        \\    if (simd_lane == 0) {
        \\        local_inv[0] = metal::precise::rsqrt(acc / float(HD) + float(eps));
        \\    }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float inv = local_inv[0];
        \\for (uint i = 0; i < 4; ++i) {
        \\    nrm[base + i] = w[base + i] * T(float(src[base + i]) * inv);
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\const device float* arow = angles + seq * uint(RD);
        \\for (uint i = 0; i < 4; ++i) {
        \\    uint j = base + i;
        \\    T r;
        \\    if (j < half_rd) {
        \\        r = T(float(nrm[j]) * arow[j] - float(nrm[j + half_rd]) * arow[half_rd + j]);
        \\    } else if (j < uint(RD)) {
        \\        r = T(float(nrm[j - half_rd]) * arow[j] + float(nrm[j]) * arow[j - half_rd]);
        \\    } else {
        \\        r = nrm[j];
        \\    }
        \\    dst[j] = r;
        \\}
    ;
    pub const ATTN_GATE_INT8_HEADER: [:0]const u8 = affine_int8.QUANT_HEADER ++ fp8_int8.QUANT_HEADER;
    pub const ATTN_GATE_INT8_SOURCE: [:0]const u8 =
        \\const int B = attn_shape[0];
        \\const int S = attn_shape[2];
        \\const int M = B * S;
        \\const int K = H * D;
        \\const int RPAD = int(threads_per_grid.y);
        \\const int KG = (GS == 128) ? (K >> 7) : ((GS == 64) ? (K >> 6) : (K >> 5));
        \\const uint simd_lid = thread_index_in_simdgroup;
        \\const int k = int(thread_position_in_grid.x) * 8;
        \\const int row = int(thread_position_in_grid.y);
        \\const bool valid = k < K;
        \\vec<T, 8> v = vec<T, 8>(0);
        \\if (valid && row < M) {
        \\  const int b = (B == 1) ? 0 : (row / S);
        \\  const int s = (B == 1) ? row : (row - b * S);
        \\  const int h = k / D;
        \\  const int d = k - h * D;
        \\  const int64_t a_off = ((int64_t(b) * H + h) * S + s) * D + d;
        \\  const vec<T, 8> av = *(const device vec<T, 8>*)(attn + a_off);
        \\  if (GATED == 0) {
        \\    v = av;
        \\  } else {
        \\    const int64_t g_off = (GATED == 2)
        \\        ? ((int64_t(row) * H + h) * (2 * D) + D + d)
        \\        : ((int64_t(row) * H + h) * D + d);
        \\    const vec<T, 8> gv = *(const device vec<T, 8>*)(gate_in + g_off);
        \\    #pragma clang loop unroll(full)
        \\    for (short j = 0; j < 8; j++) {
        \\      const T sig = sigtab[as_type<ushort>(gv[j])];
        \\      v[j] = T(float(av[j]) * float(sig));
        \\    }
        \\  }
        \\}
        \\if (WITH_QSUM != 0) {
        \\  affine_int8_quantize_vec8<T>(v, valid, k, row, K, KG, GS, simd_lid, xq, xs);
        \\} else {
        \\  fp8_int8_quantize_vec8<T>(v, valid, k, row, 0, K, RPAD, KG, GS, simd_lid, xq, xs);
        \\}
    ;
};

// ── src/qwen4/qwen4_gdn.zig ──
pub const qgdn = struct {
    pub const GDN_KERNEL_BLOCKED_BODY =
        \\constexpr int DB = 32;                             // dv rows per threadgroup
        \\const int tid = thread_position_in_threadgroup.x;  // 0..255
        \\const int blk = threadgroup_position_in_grid.x;    // Dv/DB block
        \\const int hv  = threadgroup_position_in_grid.y;
        \\const int b   = threadgroup_position_in_grid.z;
        \\const int hk  = hv / (Hv / Hk);
        \\const int dv0 = blk * DB;
        \\
        \\// thread -> (dv row, 16-wide d segment); 8 threads per dv row, all in
        \\// the same simdgroup (lane = (dvr%4)*8 + seg).
        \\const int dvr = tid / 8;            // 0..31
        \\const int seg = tid % 8;            // 0..7
        \\const int d0  = seg * 16;
        \\
        \\threadgroup InT k_s[TB][Dk + 8];
        \\threadgroup InT q_s[TB][Dk + 8];
        \\threadgroup InT v_s[TB][DB + 8];
        \\threadgroup float g_s[TB];
        \\threadgroup float b_s[TB];
        \\
        \\auto k_base = k + ((size_t)b * T * Hk + hk) * Dk;
        \\auto q_base = q + ((size_t)b * T * Hk + hk) * Dk;
        \\auto v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
        \\const size_t krow = (size_t)Hk * Dk;
        \\
        \\// state fragment in registers: [dv0+dvr][d0..d0+16]
        \\float4 st[4];
        \\{
        \\    const device vec<StT,4>* S_in = (const device vec<StT,4>*)(
        \\        state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dvr) * Dk + d0);
        \\    for (int i = 0; i < 4; ++i) st[i] = float4(S_in[i]);
        \\}
        \\
        \\device OutT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;
        \\
        \\for (int t0 = 0; t0 < T; t0 += TB) {
        \\    const int tt = min(TB, T - t0);
        \\    // cooperative staging (coalesced): k/q rows, v slice, g/beta
        \\    for (int p = tid; p < tt * Dk; p += 256) {
        \\        const int r = p / Dk, d = p % Dk;
        \\        k_s[r][d] = static_cast<InT>(k_base[(size_t)(t0 + r) * krow + d]);
        \\        q_s[r][d] = static_cast<InT>(q_base[(size_t)(t0 + r) * krow + d]);
        \\    }
        \\    for (int p = tid; p < tt * DB; p += 256) {
        \\        const int r = p / DB, d = p % DB;
        \\        v_s[r][d] = static_cast<InT>(v_base[(size_t)(t0 + r) * Hv * Dv + d]);
        \\    }
        \\    for (int p = tid; p < tt; p += 256) {
        \\        g_s[p] = (float)g[((size_t)b * T + t0 + p) * Hv + hv];
        \\        b_s[p] = (float)beta[((size_t)b * T + t0 + p) * Hv + hv];
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\    for (int t = 0; t < tt; ++t) {
        \\        const float gt = g_s[t];
        \\        const float bt = b_s[t];
        \\        const threadgroup vec<InT,4>* k4 =
        \\            (const threadgroup vec<InT,4>*)&k_s[t][d0];
        \\        const threadgroup vec<InT,4>* q4 =
        \\            (const threadgroup vec<InT,4>*)&q_s[t][d0];
        \\        float4 kf[4];
        \\        for (int i = 0; i < 4; ++i) kf[i] = float4(k4[i]);
        \\        // kv_mem = (g*state) . k ; decay applied to state first
        \\        float4 p4 = 0.0f;
        \\        for (int i = 0; i < 4; ++i) {
        \\            st[i] *= gt;
        \\            p4 += st[i] * kf[i];
        \\        }
        \\        float part = p4.x + p4.y + p4.z + p4.w;
        \\        // reduce across the 8 segment-threads of this dv row
        \\        part += simd_shuffle_down(part, 4);
        \\        part += simd_shuffle_down(part, 2);
        \\        part += simd_shuffle_down(part, 1);
        \\        const float kv_mem = simd_shuffle(part, (tid % 32) / 8 * 8);
        \\        const float delta = ((float)v_s[t][dvr] - kv_mem) * bt;
        \\
        \\        float4 o4 = 0.0f;
        \\        for (int i = 0; i < 4; ++i) {
        \\            st[i] += kf[i] * delta;
        \\            o4 += st[i] * float4(q4[i]);
        \\        }
        \\        float out = o4.x + o4.y + o4.z + o4.w;
        \\        out += simd_shuffle_down(out, 4);
        \\        out += simd_shuffle_down(out, 2);
        \\        out += simd_shuffle_down(out, 1);
        \\        if (seg == 0) {
        \\            y_base[(size_t)(t0 + t) * Hv * Dv + dvr] = static_cast<OutT>(out);
        \\        }
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\}
        \\
        \\{
        \\    device vec<StT,4>* S_out = (device vec<StT,4>*)(
        \\        state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dvr) * Dk + d0);
        \\    for (int i = 0; i < 4; ++i) S_out[i] = vec<StT,4>(st[i]);
        \\}
    ;
    pub fn gdnBlockedSource(comptime tb: u32) [:0]const u8 {
        return std.fmt.comptimePrint("constexpr int TB = {d};\n", .{tb}) ++ GDN_KERNEL_BLOCKED_BODY;
    }
    pub const GDN_PREWORK_SOURCE =
        \\uint lane = thread_position_in_threadgroup.x;
        \\// Grid row = b*S + r over the batch: q/k/v/g/beta/b/a are [B,S,..] flat
        \\// so `row` indexes them directly; the conv taps + next state are per batch.
        \\uint row = threadgroup_position_in_grid.y;
        \\uint b = row / uint(seq);
        \\uint r = row - b * uint(seq);
        \\uint logical_head = threadgroup_position_in_grid.z;
        \\const uint q_heads = uint(HK);
        \\const uint k_head_base = uint(HK);
        \\const uint v_head_base = 2 * uint(HK);
        \\bool is_q = logical_head < q_heads;
        \\bool is_k = logical_head >= k_head_base && logical_head < v_head_base;
        \\uint head = is_q ? logical_head
        \\           : (is_k ? logical_head - k_head_base : logical_head - v_head_base);
        \\uint channel_base = is_q ? head * uint(DK)
        \\                   : (is_k ? uint(HK) * uint(DK) + head * uint(DK)
        \\                           : 2 * uint(HK) * uint(DK) + head * uint(DV));
        \\T activated[4];
        \\float sumsq = 0.0f;
        \\for (uint i = 0; i < 4; ++i) {
        \\    uint channel = channel_base + lane * 4 + i;
        \\    float acc = 0.0f;
        \\    for (uint tap = 0; tap < 4; ++tap) {
        \\        uint input_row = r + tap;
        \\        const T xv = input_row < uint(NKEEP)
        \\            ? conv_state[(b * uint(NKEEP) + input_row) * uint(C) + channel]
        \\            : qkv[(row + tap - uint(NKEEP)) * uint(QSTRIDE) + uint(QOFF) + channel];
        \\        acc += float(xv) * float(conv_w[channel * 4 + tap]);
        \\    }
        \\    const T conv = T(acc);
        \\    // MLX's unary Sigmoid formula (unary_ops.h), verbatim, in the tensor dtype.
        \\    T sig;
        \\    if (TAB) sig = sigtab[as_type<ushort>(conv)];
        \\    else { T sy = T(1) / (T(1) + metal::exp(metal::abs(conv))); sig = conv < T(0) ? sy : T(1) - sy; }
        \\    const T act = conv * sig;
        \\    activated[i] = act;
        \\    float value = float(act);
        \\    sumsq += value * value;
        \\}
        \\if (is_q || is_k) {
        \\    sumsq = simd_sum(sumsq);
        \\    float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
        \\    const T scale = is_q ? q_scale : k_scale;
        \\    uint out_base = (row * uint(HK) + head) * uint(DK) + lane * 4;
        \\    for (uint i = 0; i < 4; ++i) {
        \\        // ones-weight rms_norm rounding (T(x*inv)), then the separate
        \\        // scalar multiply's rounding — the composed chain's two casts.
        \\        const T rms = T(1) * T(float(activated[i]) * inv);
        \\        const T value = scale * rms;
        \\        if (is_q) {
        \\            q_out[out_base + i] = value;
        \\        } else {
        \\            k_out[out_base + i] = value;
        \\        }
        \\    }
        \\} else {
        \\    uint out_base = (row * uint(HV) + head) * uint(DV) + lane * 4;
        \\    for (uint i = 0; i < 4; ++i) {
        \\        v_out[out_base + i] = activated[i];
        \\    }
        \\    if (lane == 0) {
        \\        // beta = sigmoid(b) (MLX unary formula); g = exp(-exp(A_log) *
        \\        // softplus(a + dt_bias)) with the compiled chain's own casts:
        \\        // GT add, f32 precise exp / log1p / exp, GT store.
        \\        const T bv = b_in[row * uint(BSTRIDE) + uint(BOFF) + head];
        \\        T bsig;
        \\        if (TAB) bsig = sigtab[as_type<ushort>(bv)];
        \\        else { T by = T(1) / (T(1) + metal::exp(metal::abs(bv))); bsig = bv < T(0) ? by : T(1) - by; }
        \\        beta_out[row * uint(HV) + head] = bsig;
        \\        const GT apd = GT(float(a_in[row * uint(ASTRIDE) + uint(AOFF) + head]) + float(dt_bias[head]));
        \\        float sp = sushi_log1p(metal::precise::exp(float(apd)));
        \\        float ea = metal::precise::exp(float(A_log[head]));
        \\        g_out[row * uint(HV) + head] = GT(metal::precise::exp(-(ea * sp)));
        \\    }
        \\}
        \\// Next conv state = rows [S, S+NKEEP) of concat(conv_state, qkv).
        \\if (r + uint(NKEEP) >= uint(seq)) {
        \\    uint state_row = r + uint(NKEEP) - uint(seq);
        \\    uint raw_base = row * uint(QSTRIDE) + uint(QOFF) + channel_base + lane * 4;
        \\    uint state_base = (b * uint(NKEEP) + state_row) * uint(C) + channel_base + lane * 4;
        \\    for (uint i = 0; i < 4; ++i) {
        \\        conv_out[state_base + i] = qkv[raw_base + i];
        \\    }
        \\}
        \\if (r == 0) {
        \\    for (uint rr = 0; rr + uint(seq) < uint(NKEEP); ++rr) {
        \\        uint src_base = (b * uint(NKEEP) + rr + uint(seq)) * uint(C) + channel_base + lane * 4;
        \\        uint dst_base = (b * uint(NKEEP) + rr) * uint(C) + channel_base + lane * 4;
        \\        for (uint i = 0; i < 4; ++i) {
        \\            conv_out[dst_base + i] = conv_state[src_base + i];
        \\        }
        \\    }
        \\}
    ;
    /// Exact 0-ULP Stock-MLX `sigmoid(bfloat)` under `-fmetal-math-mode=safe`.
    /// Branchless, AIR-identical (`insight air --equiv` `EQUIV`) to Cooler's `sushi_sigmoid(bfloat)`
    /// (`src/tensor/metallib_spec.zig`): uses `metal::precise::exp`, `bfloat` intermediate rounding,
    /// and native `fdiv bfloat` with 0 `fast_exp`, 0 `nnan`, 0 `ninf`, and 0 branches/divergence.
    pub const SIGMOID_BF16_HEADER: [:0]const u8 =
        \\inline bfloat sushi_q4_sigmoid_bf16_exact(bfloat x) {
        \\    const bfloat y = bfloat(1.0f) / (bfloat(1.0f) + bfloat(metal::precise::exp(metal::abs(float(x)))));
        \\    return (x < bfloat(0.0f)) ? y : (bfloat(1.0f) - y);
        \\}
        \\inline bfloat sushi_q4_normgate_elem(float xv, bfloat wv, bfloat zv, float inv, bool swish) {
        \\    const bfloat normed = wv * bfloat(xv * inv);
        \\    const bfloat sig = sushi_q4_sigmoid_bf16_exact(zv);
        \\    return swish ? (zv * sig) * normed : normed * sig;
        \\}
        \\inline bfloat sushi_q4_add_silu_bf16(bfloat g, bfloat c) {
        \\    #pragma clang fp contract(off)
        \\    const bfloat act = c * sushi_q4_sigmoid_bf16_exact(c);
        \\    return g + act;
        \\}
        \\inline vec<bfloat, 4> sushi_q4_load_bf4(const device bfloat* p, bool aligned8) {
        \\    return aligned8 ? *(const device vec<bfloat, 4>*)p : vec<bfloat, 4>(p[0], p[1], p[2], p[3]);
        \\}
        \\inline void sushi_q4_store_bf4(device bfloat* p, vec<bfloat, 4> v, bool aligned8) {
        \\    if (aligned8) {
        \\        *(device vec<bfloat, 4>*)p = v;
        \\    } else {
        \\        p[0] = v.x;
        \\        p[1] = v.y;
        \\        p[2] = v.z;
        \\        p[3] = v.w;
        \\    }
        \\}
        \\
    ;
    pub const SIGMOID_BF16_ORACLE_SOURCE: [:0]const u8 =
        \\const ulong idx = ulong(thread_position_in_grid.x);
        \\if (idx < 65536ul) {
        \\    out[idx] = sushi_q4_sigmoid_bf16_exact(in[idx]);
        \\}
    ;
    pub const GDN_NORMGATE_HEADER: [:0]const u8 = SIGMOID_BF16_HEADER;
    pub const GDN_NORMGATE_SOURCE: [:0]const u8 =
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\// 4 heads per threadgroup (4 simdgroups x 32 lanes); uniform per-simdgroup guard.
        \\const uint head = threadgroup_position_in_grid.y * 4u + sg;
        \\if (head >= uint(HV)) return;
        \\const ulong row = ulong(threadgroup_position_in_grid.z);
        \\const ulong hv_u = ulong(HV);
        \\const ulong dv_u = ulong(DV);
        \\const ulong y_row_base = (row * hv_u + ulong(head)) * dv_u;
        \\const ulong z_row_base = row * ulong(ZSTRIDE) + ulong(ZOFF) + ulong(head) * dv_u;
        \\const bool swish = (SWISH != 0);
        \\if (DV == 128) {
        \\    const ulong loff = ulong(lane) * 4ul;
        \\    const bool y_al = (reinterpret_cast<ulong>(y) & 7ul) == 0ul;
        \\    const bool w_al = (reinterpret_cast<ulong>(norm_w) & 7ul) == 0ul;
        \\    const bool z_al = ((ZOFF & 3) == 0) && ((ZSTRIDE & 3) == 0) && ((reinterpret_cast<ulong>(z) & 7ul) == 0ul);
        \\    const bool o_al = (reinterpret_cast<ulong>(out) & 7ul) == 0ul;
        \\    // 1-pass coalesced 8-byte vec<bfloat,4> load register-cached in float4 (0 stack allocas, 0 DRAM reloads).
        \\    const vec<bfloat, 4> y4 = sushi_q4_load_bf4(y + y_row_base + loff, y_al);
        \\    const float4 xf = float4(y4);
        \\    float sumsq = 0.0f;
        \\    sumsq += xf.x * xf.x;
        \\    sumsq += xf.y * xf.y;
        \\    sumsq += xf.z * xf.z;
        \\    sumsq += xf.w * xf.w;
        \\    sumsq = simd_sum(sumsq);
        \\    const float inv = metal::precise::rsqrt(sumsq / 128.0f + eps);
        \\    const vec<bfloat, 4> w4 = sushi_q4_load_bf4(norm_w + loff, w_al);
        \\    const vec<bfloat, 4> z4 = sushi_q4_load_bf4(z + z_row_base + loff, z_al);
        \\    vec<bfloat, 4> o4;
        \\    o4.x = sushi_q4_normgate_elem(xf.x, w4.x, z4.x, inv, swish);
        \\    o4.y = sushi_q4_normgate_elem(xf.y, w4.y, z4.y, inv, swish);
        \\    o4.z = sushi_q4_normgate_elem(xf.z, w4.z, z4.z, inv, swish);
        \\    o4.w = sushi_q4_normgate_elem(xf.w, w4.w, z4.w, inv, swish);
        \\    sushi_q4_store_bf4(out + y_row_base + loff, o4, o_al);
        \\} else {
        \\    // Clean scalar fallback for arbitrary DV != 128, matching rms_single_row's
        \\    // 4-contiguous-elements/lane, 128-elements/simdgroup reduction tree bit-for-bit.
        \\    float sumsq = 0.0f;
        \\    const device bfloat* yp = y + y_row_base;
        \\    for (uint chunk = 0u; chunk < uint(DV); chunk += 128u) {
        \\        const uint d0 = chunk + lane * 4u;
        \\        float cacc = 0.0f;
        \\        for (uint i = 0u; i < 4u; ++i) {
        \\            const uint d = d0 + i;
        \\            const float xv = (d < uint(DV)) ? float(yp[ulong(d)]) : 0.0f;
        \\            cacc += xv * xv;
        \\        }
        \\        sumsq += simd_sum(cacc);
        \\    }
        \\    const float inv = metal::precise::rsqrt(sumsq / float(DV) + eps);
        \\    const device bfloat* zp = z + z_row_base;
        \\    device bfloat* op = out + y_row_base;
        \\    for (uint chunk = 0u; chunk < uint(DV); chunk += 128u) {
        \\        const uint d0 = chunk + lane * 4u;
        \\        for (uint i = 0u; i < 4u; ++i) {
        \\            const uint d = d0 + i;
        \\            if (d < uint(DV)) {
        \\                const ulong du = ulong(d);
        \\                op[du] = sushi_q4_normgate_elem(float(yp[du]), norm_w[du], zp[du], inv, swish);
        \\            }
        \\        }
        \\    }
        \\}
    ;
    pub const GDN_NORMGATE_INT8_SOURCE: [:0]const u8 =
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\// 4 heads per threadgroup (4 simdgroups x 32 lanes); uniform per-simdgroup guard.
        \\const uint head = threadgroup_position_in_grid.y * 4u + sg;
        \\if (head >= uint(HV)) return;
        \\const ulong row = ulong(threadgroup_position_in_grid.z);
        \\const ulong M = ulong(y_shape[0]) * ulong(y_shape[1]);
        \\const ulong hv_u = ulong(HV);
        \\const ulong K = hv_u * 128ul;
        \\const uint gph = (GS == 128) ? 1u : ((GS == 64) ? 2u : 4u);
        \\const ulong KG = hv_u * ulong(gph);
        \\const uint lane_mask = (GS == 128) ? 31u : ((GS == 64) ? 15u : 7u);
        \\const uint g_local = (GS == 128) ? 0u : ((GS == 64) ? (lane >> 4) : (lane >> 3));
        \\const ulong g = ulong(head) * ulong(gph) + ulong(g_local);
        \\const ulong xq_off = row * K + ulong(head) * 128ul + ulong(lane) * 4ul;
        \\if (row >= M) {
        \\  ((device uint*)xq)[xq_off >> 2] = 0u;
        \\  if ((lane & lane_mask) == 0u) {
        \\    if (WITH_QSUM != 0) {
        \\      device float* row_xs = xs + row * (2ul * KG);
        \\      row_xs[g] = 0.0f;
        \\      row_xs[KG + g] = 0.0f;
        \\    } else {
        \\      xs[row * KG + g] = 0.0f;
        \\    }
        \\  }
        \\  return;
        \\}
        \\const ulong loff = ulong(lane) * 4ul;
        \\const ulong ybase = (row * hv_u + ulong(head)) * 128ul + loff;
        \\const bool y_al = (reinterpret_cast<ulong>(y) & 7ul) == 0ul;
        \\const bool w_al = (reinterpret_cast<ulong>(norm_w) & 7ul) == 0ul;
        \\const bool z_al = ((ZOFF & 3) == 0) && ((ZSTRIDE & 3) == 0) && ((reinterpret_cast<ulong>(z) & 7ul) == 0ul);
        \\const vec<bfloat, 4> y4 = sushi_q4_load_bf4(y + ybase, y_al);
        \\const float4 xf = float4(y4);
        \\float sumsq = 0.0f;
        \\sumsq += xf.x * xf.x;
        \\sumsq += xf.y * xf.y;
        \\sumsq += xf.z * xf.z;
        \\sumsq += xf.w * xf.w;
        \\sumsq = simd_sum(sumsq);
        \\const float inv = metal::precise::rsqrt(sumsq / 128.0f + eps);
        \\const vec<bfloat, 4> w4 = sushi_q4_load_bf4(norm_w + loff, w_al);
        \\const ulong zbase = row * ulong(ZSTRIDE) + ulong(ZOFF) + ulong(head) * 128ul + loff;
        \\const vec<bfloat, 4> z4 = sushi_q4_load_bf4(z + zbase, z_al);
        \\const bool swish = (SWISH != 0);
        \\const bfloat b0 = sushi_q4_normgate_elem(xf.x, w4.x, z4.x, inv, swish);
        \\const bfloat b1 = sushi_q4_normgate_elem(xf.y, w4.y, z4.y, inv, swish);
        \\const bfloat b2 = sushi_q4_normgate_elem(xf.z, w4.z, z4.z, inv, swish);
        \\const bfloat b3 = sushi_q4_normgate_elem(xf.w, w4.w, z4.w, inv, swish);
        \\const ushort r0 = as_type<ushort>(b0);
        \\const ushort r1 = as_type<ushort>(b1);
        \\const ushort r2 = as_type<ushort>(b2);
        \\const ushort r3 = as_type<ushort>(b3);
        \\const uint ab0 = uint(r0 & 0x7FFFu);
        \\const uint ab1 = uint(r1 & 0x7FFFu);
        \\const uint ab2 = uint(r2 & 0x7FFFu);
        \\const uint ab3 = uint(r3 & 0x7FFFu);
        \\int has_nan = int(ab0 > 0x7F80u) | int(ab1 > 0x7F80u) | int(ab2 > 0x7F80u) | int(ab3 > 0x7F80u);
        \\uint max_ab = max(max(ab0, ab1), max(ab2, ab3));
        \\max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(1)));
        \\has_nan |= simd_shuffle_xor(has_nan, ushort(1));
        \\max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(2)));
        \\has_nan |= simd_shuffle_xor(has_nan, ushort(2));
        \\max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(4)));
        \\has_nan |= simd_shuffle_xor(has_nan, ushort(4));
        \\if (GS >= 64) {
        \\  max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(8)));
        \\  has_nan |= simd_shuffle_xor(has_nan, ushort(8));
        \\}
        \\if (GS == 128) {
        \\  max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(16)));
        \\  has_nan |= simd_shuffle_xor(has_nan, ushort(16));
        \\}
        \\const bool nan_grp = has_nan != 0;
        \\const bool finite_grp = !nan_grp && (max_ab < 0x7F80u);
        \\const bool tiny_grp = finite_grp && (max_ab > 0u) && (max_ab < 0x0E00u);
        \\float amax = 0.0f;
        \\float4 fv;
        \\if (tiny_grp) {
        \\  amax = (max_ab < 0x0080u)
        \\      ? (as_type<float>(0x1D000000u) * float(max_ab))
        \\      : as_type<float>((max_ab + 0x2000u) << 16);
        \\  fv.x = (ab0 < 0x0080u) ? (as_type<float>((uint(r0 & 0x8000u) << 16) | 0x1D000000u) * float(ab0)) : as_type<float>((uint(r0) + 0x2000u) << 16);
        \\  fv.y = (ab1 < 0x0080u) ? (as_type<float>((uint(r1 & 0x8000u) << 16) | 0x1D000000u) * float(ab1)) : as_type<float>((uint(r1) + 0x2000u) << 16);
        \\  fv.z = (ab2 < 0x0080u) ? (as_type<float>((uint(r2 & 0x8000u) << 16) | 0x1D000000u) * float(ab2)) : as_type<float>((uint(r2) + 0x2000u) << 16);
        \\  fv.w = (ab3 < 0x0080u) ? (as_type<float>((uint(r3 & 0x8000u) << 16) | 0x1D000000u) * float(ab3)) : as_type<float>((uint(r3) + 0x2000u) << 16);
        \\} else {
        \\  amax = (max_ab == 0u) ? 0.0f : as_type<float>(max_ab << 16);
        \\  fv = float4(float(b0), float(b1), float(b2), float(b3));
        \\}
        \\const float qinv = (finite_grp && amax > 0.0f) ? (127.0f / amax) : 0.0f;
        \\int q0, q1, q2, q3;
        \\if (finite_grp) {
        \\  q0 = clamp(int(rint(fv.x * qinv)), -127, 127);
        \\  q1 = clamp(int(rint(fv.y * qinv)), -127, 127);
        \\  q2 = clamp(int(rint(fv.z * qinv)), -127, 127);
        \\  q3 = clamp(int(rint(fv.w * qinv)), -127, 127);
        \\} else {
        \\  q0 = nan_grp ? 0 : (isinf(fv.x) ? (fv.x > 0.0f ? 127 : -127) : 0);
        \\  q1 = nan_grp ? 0 : (isinf(fv.y) ? (fv.y > 0.0f ? 127 : -127) : 0);
        \\  q2 = nan_grp ? 0 : (isinf(fv.z) ? (fv.z > 0.0f ? 127 : -127) : 0);
        \\  q3 = nan_grp ? 0 : (isinf(fv.w) ? (fv.w > 0.0f ? 127 : -127) : 0);
        \\}
        \\int qsum = q0 + q1 + q2 + q3;
        \\if (WITH_QSUM != 0) {
        \\  qsum += simd_shuffle_xor(qsum, ushort(1));
        \\  qsum += simd_shuffle_xor(qsum, ushort(2));
        \\  qsum += simd_shuffle_xor(qsum, ushort(4));
        \\  if (GS >= 64) qsum += simd_shuffle_xor(qsum, ushort(8));
        \\  if (GS == 128) qsum += simd_shuffle_xor(qsum, ushort(16));
        \\}
        \\const char4 q4 = char4(static_cast<char>(q0), static_cast<char>(q1), static_cast<char>(q2), static_cast<char>(q3));
        \\((device uint*)xq)[xq_off >> 2] = as_type<uint>(q4);
        \\if ((lane & lane_mask) == 0u) {
        \\  const float scale = nan_grp ? NAN : (tiny_grp ? -(amax / 127.0f) : (amax / 127.0f));
        \\  if (WITH_QSUM != 0) {
        \\    device float* row_xs = xs + row * (2ul * KG);
        \\    row_xs[g] = scale;
        \\    row_xs[KG + g] = nan_grp ? NAN : float(qsum);
        \\  } else {
        \\    xs[row * KG + g] = scale;
        \\  }
        \\}
    ;
};

// ── src/qwen4/qwen4_hc.zig ──
pub const qhc = struct {
    pub const PLE_CONV_HEADER: [:0]const u8 = qgdn.SIGMOID_BF16_HEADER;
    /// Fused dilated depthwise causal conv1d over `cat [B, T_in, C]` with weights `conv_w [C, K, 1]`,
    /// optional fused `gv + silu(conv)` (`FUSE_ACT_ADD != 0`).
    /// - 8-byte aligned `vec<bfloat, 4>` fast path (`VEC4 != 0`, `C % 4 == 0`), fully unrolled for `K == 4`
    ///   with 0 `mul i64` inside tap loops, 0 stack allocas, and 0-ULP bit-exact parity vs stock `mlx_conv1d + silu + add`.
    /// - Clean scalar fallback (`VEC4 == 0`, arbitrary `C` and `K`) with pointer-increment `p += step` (0 `mul i64` in loop).
    pub const PLE_CONV_SOURCE: [:0]const u8 =
        \\const uint B = uint(gv_shape[0]);
        \\const uint S = uint(gv_shape[1]);
        \\const uint C = uint(gv_shape[2]);
        \\const uint T_in = uint(cat_shape[1]);
        \\const uint s = thread_position_in_grid.y;
        \\const uint b = thread_position_in_grid.z;
        \\if (s >= S || b >= B || K <= 0 || DILATION <= 0) return;
        \\const ulong c_u = ulong(C);
        \\const ulong step = ulong(DILATION) * c_u;
        \\const ulong in_row = (ulong(b) * ulong(T_in) + ulong(s)) * c_u;
        \\const ulong out_row = (ulong(b) * ulong(S) + ulong(s)) * c_u;
        \\if (VEC4 != 0) {
        \\    const uint c4 = thread_position_in_grid.x * 4u;
        \\    if (c4 >= C) return;
        \\    const ulong c4_u = ulong(c4);
        \\    const bool cat_al = (reinterpret_cast<ulong>(cat) & 7ul) == 0ul;
        \\    const bool w_al = (reinterpret_cast<ulong>(conv_w) & 7ul) == 0ul;
        \\    const bool gv_al = (reinterpret_cast<ulong>(gv) & 7ul) == 0ul;
        \\    const bool out_al = (reinterpret_cast<ulong>(out) & 7ul) == 0ul;
        \\    const device bfloat* p = cat + in_row + c4_u;
        \\    float4 acc = float4(0.0f);
        \\    if (K == 4) {
        \\        const vec<bfloat, 4> w0 = sushi_q4_load_bf4(conv_w + c4_u * 4ul, w_al);
        \\        const vec<bfloat, 4> w1 = sushi_q4_load_bf4(conv_w + (c4_u + 1ul) * 4ul, w_al);
        \\        const vec<bfloat, 4> w2 = sushi_q4_load_bf4(conv_w + (c4_u + 2ul) * 4ul, w_al);
        \\        const vec<bfloat, 4> w3 = sushi_q4_load_bf4(conv_w + (c4_u + 3ul) * 4ul, w_al);
        \\        const float4 x0 = float4(sushi_q4_load_bf4(p, cat_al)); p += step;
        \\        const float4 x1 = float4(sushi_q4_load_bf4(p, cat_al)); p += step;
        \\        const float4 x2 = float4(sushi_q4_load_bf4(p, cat_al)); p += step;
        \\        const float4 x3 = float4(sushi_q4_load_bf4(p, cat_al));
        \\        acc += x0 * float4(float(w0.x), float(w1.x), float(w2.x), float(w3.x));
        \\        acc += x1 * float4(float(w0.y), float(w1.y), float(w2.y), float(w3.y));
        \\        acc += x2 * float4(float(w0.z), float(w1.z), float(w2.z), float(w3.z));
        \\        acc += x3 * float4(float(w0.w), float(w1.w), float(w2.w), float(w3.w));
        \\    } else {
        \\        const ulong k_u = ulong(K);
        \\        const device bfloat* wp0 = conv_w + c4_u * k_u;
        \\        const device bfloat* wp1 = wp0 + k_u;
        \\        const device bfloat* wp2 = wp1 + k_u;
        \\        const device bfloat* wp3 = wp2 + k_u;
        \\        if (cat_al) {
        \\            for (uint k = 0u; k < uint(K); ++k) {
        \\                const float4 xk = float4(*(const device vec<bfloat, 4>*)p);
        \\                p += step;
        \\                acc += xk * float4(float(wp0[k]), float(wp1[k]), float(wp2[k]), float(wp3[k]));
        \\            }
        \\        } else {
        \\            for (uint k = 0u; k < uint(K); ++k) {
        \\                const float4 xk = float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
        \\                p += step;
        \\                acc += xk * float4(float(wp0[k]), float(wp1[k]), float(wp2[k]), float(wp3[k]));
        \\            }
        \\        }
        \\    }
        \\    const vec<bfloat, 4> c4v = vec<bfloat, 4>(acc);
        \\    if (FUSE_ACT_ADD != 0) {
        \\        const vec<bfloat, 4> g4 = sushi_q4_load_bf4(gv + out_row + c4_u, gv_al);
        \\        vec<bfloat, 4> res;
        \\        res.x = sushi_q4_add_silu_bf16(g4.x, c4v.x);
        \\        res.y = sushi_q4_add_silu_bf16(g4.y, c4v.y);
        \\        res.z = sushi_q4_add_silu_bf16(g4.z, c4v.z);
        \\        res.w = sushi_q4_add_silu_bf16(g4.w, c4v.w);
        \\        sushi_q4_store_bf4(out + out_row + c4_u, res, out_al);
        \\    } else {
        \\        sushi_q4_store_bf4(out + out_row + c4_u, c4v, out_al);
        \\    }
        \\} else {
        \\    const uint c = thread_position_in_grid.x;
        \\    if (c >= C) return;
        \\    const ulong cu = ulong(c);
        \\    const device bfloat* p = cat + in_row + cu;
        \\    const device bfloat* wp = conv_w + cu * ulong(K);
        \\    float acc = 0.0f;
        \\    for (uint k = 0u; k < uint(K); ++k) {
        \\        acc += float(*p) * float(wp[k]);
        \\        p += step;
        \\    }
        \\    const bfloat cv = bfloat(acc);
        \\    if (FUSE_ACT_ADD != 0) {
        \\        out[out_row + cu] = sushi_q4_add_silu_bf16(gv[out_row + cu], cv);
        \\    } else {
        \\        out[out_row + cu] = cv;
        \\    }
        \\}
    ;
    pub const HC_MIX_INT8_HEADER: [:0]const u8 = affine_int8.QUANT_HEADER ++ fp8_int8.QUANT_HEADER;
    pub const HC_MIX_INT8_SOURCE: [:0]const u8 =
        \\const int M = normed_shape[0] * normed_shape[1];
        \\const int K = H;
        \\const int RPAD = int(threads_per_grid.y);
        \\const int KG = (GS == 128) ? (K >> 7) : ((GS == 64) ? (K >> 6) : (K >> 5));
        \\const uint simd_lid = thread_index_in_simdgroup;
        \\const int k = int(thread_position_in_grid.x) * 8;
        \\const int row = int(thread_position_in_grid.y);
        \\const bool valid = k < K;
        \\vec<T, 8> v = vec<T, 8>(0);
        \\if (valid && row < M) {
        \\  const T inv_hc = T(1.0f / float(HC));
        \\  const float inv_hc_f = float(inv_hc);
        \\  for (int h = 0; h < HC; h++) {
        \\    const int64_t off = (int64_t(row) * HC + h) * K + k;
        \\    const vec<T, 8> uv = *(const device vec<T, 8>*)(up + off);
        \\    const vec<T, 8> nv = *(const device vec<T, 8>*)(normed + off);
        \\    #pragma clang loop unroll(full)
        \\    for (short j = 0; j < 8; j++) {
        \\      const T sig = sigtab[as_type<ushort>(uv[j])];
        \\      const T product = T(float(sig) * float(nv[j]));
        \\      v[j] = (h == 0) ? product : T(float(product) + float(v[j]));
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (short j = 0; j < 8; j++) {
        \\    v[j] = T(float(v[j]) * inv_hc_f);
        \\  }
        \\}
        \\if (WITH_QSUM != 0) {
        \\  affine_int8_quantize_vec8<T>(v, valid, k, row, K, KG, GS, simd_lid, xq, xs);
        \\} else {
        \\  fp8_int8_quantize_vec8<T>(v, valid, k, row, 0, K, RPAD, KG, GS, simd_lid, xq, xs);
        \\}
    ;
    pub const HC_FUSED_N_SOURCE =
        \\uint tid = thread_index_in_threadgroup;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint h = threadgroup_position_in_grid.x;
        \\uint row = threadgroup_position_in_grid.y;
        \\threadgroup float tgs[8];
        \\#ifdef SUSHI_METALLIB
        \\threadgroup float tgi[64];
        \\#else
        \\threadgroup float tgi[8 * HC];
        \\#endif
        \\const int base = int(h) * H;
        \\const int PER = H / 256;
        \\// Rows (batch*seq) are independent: every per-row buffer is offset here once.
        \\const device T* x = x_in + (size_t)row * (size_t)(HC * H);
        \\device T* xn = xn_out + (size_t)row * (size_t)(HC * H);
        \\device T* xs = xs_out + (WR ? (size_t)row * (size_t)(HC * H) : 0);
        \\device float* ipart = ipart_out + (size_t)row * (size_t)(HC * HC);
        \\const device T* wo = wo_in + (size_t)row * (size_t)H;
        \\#ifdef SUSHI_METALLIB
        \\float xv[16];
        \\#else
        \\float xv[PER];
        \\#endif
        \\if (WR) {
        \\  // Pending hcWrite: stream' = T(stream + T(out * inj)), the chain's two roundings.
        \\  // (`wi_in` can be < 8 elements and land in `constant`: no pointer rebind.)
        \\  float g = float(wi_in[(size_t)row * (size_t)HC + h]);
        \\  for (int i = 0; i < PER; ++i) {
        \\    int k = base + int(tid) + 256 * i;
        \\    T v = T(float(x[k]) + float(T(float(wo[k - base]) * g)));
        \\    xs[k] = v;
        \\    xv[i] = float(v);
        \\  }
        \\} else {
        \\  for (int i = 0; i < PER; ++i) xv[i] = float(x[base + int(tid) + 256 * i]);
        \\}
        \\float a = 0.0f;
        \\for (int i = 0; i < PER; ++i) a += xv[i] * xv[i];
        \\a = simd_sum(a);
        \\if (lane == 0) tgs[sg] = a;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float t = 0.0f;
        \\for (int g = 0; g < 8; ++g) t += tgs[g];
        \\float rsh = rsqrt(t / float(H) + eps[0]);
        \\#ifdef SUSHI_METALLIB
        \\float ip[8];
        \\#else
        \\float ip[HC];
        \\#endif
        \\for (int c = 0; c < HC; ++c) ip[c] = 0.0f;
        \\for (int i = 0; i < PER; ++i) {
        \\  int k = base + int(tid) + 256 * i;
        \\  T v = T(float(T(xv[i] * rsh)) * float(nw[k]));
        \\  xn[k] = v;
        \\  if (INJ) { for (int c = 0; c < HC; ++c) ip[c] += float(v) * float(iw[(size_t)k * (size_t)HC + (size_t)c]); }
        \\}
        \\if (INJ) {
        \\  for (int c = 0; c < HC; ++c) { float pa = simd_sum(ip[c]); if (lane == 0) tgi[sg * HC + c] = pa; }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  if (tid < uint(HC)) {
        \\    float tt = 0.0f;
        \\    for (int g = 0; g < 8; ++g) tt += tgi[g * HC + tid];
        \\    ipart[h * HC + tid] = tt;
        \\  }
        \\}
    ;
    pub const HC_FUSED_D_SOURCE =
        \\#ifdef SUSHI_METALLIB
        \\uint tid = thread_index_in_threadgroup;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint n = threadgroup_position_in_grid.y;
        \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
        \\threadgroup float part[64];
        \\const int K = HC * H;
        \\const int VPW = 32 / BITS;
        \\const int K_by_p = K / VPW;
        \\const int K_by_gs = K / GS;
        \\const int SLICE = K_by_p / 8;
        \\const int ITERS = SLICE / 32;
        \\const uint mask = (1u << BITS) - 1u;
        \\if (n < uint(R)) {
        \\  const size_t wbase = (size_t)n * (size_t)K_by_p;
        \\  const size_t gbase = (size_t)n * (size_t)K_by_gs;
        \\  const int p0 = int(sg) * SLICE + int(lane);
        \\  uint32_t pw[16];
        \\  for (int i = 0; i < ITERS; ++i) pw[i] = dw_q[wbase + (size_t)(p0 + 32 * i)];
        \\  float a0[8], a1[8], a2[8], a3[8];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 8; ++r) {
        \\    if (r >= ROWS) break;
        \\    a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f; a3[r] = 0.0f;
        \\  }
        \\  for (int i = 0; i < ITERS; ++i) {
        \\    const int k_base = (p0 + 32 * i) * VPW;
        \\    const int gi = k_base / GS;
        \\    const float sj = sushi_fc_ld(dw_s, gbase + (size_t)gi, T_DT);
        \\    const float bj = sushi_fc_ld(dw_b, gbase + (size_t)gi, T_DT);
        \\    const uint32_t word = pw[i];
        \\    for (int ki = 0; ki < VPW; ki += 4) {
        \\      const int k = k_base + ki;
        \\      const uint32_t q = word >> (ki * BITS);
        \\      const float w0 = float((q >> (0 * BITS)) & mask) * sj + bj;
        \\      const float w1 = float((q >> (1 * BITS)) & mask) * sj + bj;
        \\      const float w2 = float((q >> (2 * BITS)) & mask) * sj + bj;
        \\      const float w3 = float((q >> (3 * BITS)) & mask) * sj + bj;
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < 8; ++r) {
        \\        if (r >= ROWS) break;
        \\        const int rr = metal::min(int(row0) + r, NROWS - 1);
        \\        const float4 xv = sushi_fc_ld4(xn_in, (size_t)rr * K + (size_t)k, T_DT);
        \\        a0[r] += xv.x * w0;
        \\        a1[r] += xv.y * w1;
        \\        a2[r] += xv.z * w2;
        \\        a3[r] += xv.w * w3;
        \\      }
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 8; ++r) {
        \\    if (r >= ROWS) break;
        \\    float acc = simd_sum((a0[r] + a1[r]) + (a2[r] + a3[r]));
        \\    if (lane == 0) part[r * 8 + int(sg)] = acc;
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  if (tid < uint(ROWS) && row0 + tid < uint(NROWS)) {
        \\    float t = 0.0f;
        \\    for (int g = 0; g < 8; ++g) t += part[tid * 8 + uint(g)];
        \\    const float v = sushi_fc_round(t, T_DT);
        \\    const float sig = sushi_fc_round(1.0f / (1.0f + metal::exp(-v)), T_DT);
        \\    sushi_fc_st(act_out, (size_t)(row0 + tid) * (size_t)R + n, sushi_fc_round(v * sig, T_DT), T_DT);
        \\  }
        \\} else if (tid < uint(ROWS) && row0 + tid < uint(NROWS)) {
        \\  const uint row = row0 + tid;
        \\  const device float* ipart = ipart_in + (size_t)row * (size_t)(HC * HC);
        \\  int c = int(n) - R;
        \\  float t = 0.0f;
        \\  for (int hh = 0; hh < HC; ++hh) t += ipart[hh * HC + c];
        \\  const float v = sushi_fc_round(t, T_DT);
        \\  const float sig = sushi_fc_round(1.0f / (1.0f + metal::exp(-v)), T_DT);
        \\  sushi_fc_st(inj_out, (size_t)row * (size_t)HC + c, sushi_fc_round(sig * 2.0f, T_DT), T_DT);
        \\}
        \\#else
        \\uint tid = thread_index_in_threadgroup;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint n = threadgroup_position_in_grid.y;
        \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
        \\threadgroup float part[8 * ROWS];
        \\const int K = HC * H;
        \\const int VPW = 32 / BITS;
        \\const int K_by_p = K / VPW;
        \\const int K_by_gs = K / GS;
        \\const int SLICE = K_by_p / 8;
        \\const int ITERS = SLICE / 32;
        \\uint mask = (1u << BITS) - 1u;
        \\if (n < uint(R)) {
        \\  size_t wbase = (size_t)n * (size_t)K_by_p;
        \\  size_t gbase = (size_t)n * (size_t)K_by_gs;
        \\  int p0 = int(sg) * SLICE + int(lane);
        \\  #ifdef SUSHI_METALLIB
        \\  uint32_t pw[16];
        \\  #else
        \\  uint32_t pw[ITERS];
        \\  #endif
        \\  for (int i = 0; i < ITERS; ++i) pw[i] = dw_q[wbase + (size_t)(p0 + 32 * i)];
        \\  float a0[ROWS], a1[ROWS], a2[ROWS], a3[ROWS];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < ROWS; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f; a3[r] = 0.0f; }
        \\  for (int i = 0; i < ITERS; ++i) {
        \\    const int k_base = (p0 + 32 * i) * VPW;
        \\    const int gi = k_base / GS;
        \\    const float sj = float(dw_s[gbase + (size_t)gi]);
        \\    const float bj = float(dw_b[gbase + (size_t)gi]);
        \\    const uint32_t word = pw[i];
        \\    for (int ki = 0; ki < VPW; ki += 4) {
        \\      const int k = k_base + ki;
        \\      const uint32_t q = word >> (ki * BITS);
        \\      const float w0 = float((q >> (0 * BITS)) & mask) * sj + bj;
        \\      const float w1 = float((q >> (1 * BITS)) & mask) * sj + bj;
        \\      const float w2 = float((q >> (2 * BITS)) & mask) * sj + bj;
        \\      const float w3 = float((q >> (3 * BITS)) & mask) * sj + bj;
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < ROWS; ++r) {
        \\        const device T* xn = xn_in + (size_t)min(row0 + uint(r), uint(NROWS - 1)) * (size_t)K;
        \\        const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(xn + k);
        \\        a0[r] += float(xv.x) * w0;
        \\        a1[r] += float(xv.y) * w1;
        \\        a2[r] += float(xv.z) * w2;
        \\        a3[r] += float(xv.w) * w3;
        \\      }
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < ROWS; ++r) {
        \\    float acc = simd_sum((a0[r] + a1[r]) + (a2[r] + a3[r]));
        \\    if (lane == 0) part[r * 8 + int(sg)] = acc;
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  if (tid < uint(ROWS) && row0 + tid < uint(NROWS)) {
        \\    float t = 0.0f;
        \\    for (int g = 0; g < 8; ++g) t += part[tid * 8 + uint(g)];
        \\    T v = T(t);
        \\    T sig = T(1.0f / (1.0f + metal::exp(-float(v))));
        \\    act_out[(size_t)(row0 + tid) * (size_t)R + n] = v * sig;
        \\  }
        \\} else if (tid < uint(ROWS) && row0 + tid < uint(NROWS)) {
        \\  const uint row = row0 + tid;
        \\  const device float* ipart = ipart_in + (size_t)row * (size_t)(HC * HC);
        \\  int c = int(n) - R;
        \\  float t = 0.0f;
        \\  for (int hh = 0; hh < HC; ++hh) t += ipart[hh * HC + c];
        \\  T v = T(t);
        \\  T sig = T(1.0f / (1.0f + metal::exp(-float(v))));
        \\  inj_out[(size_t)row * (size_t)HC + c] = sig * T(2.0f);
        \\}
        \\#endif
    ;
    pub const HC_FUSED_U_SOURCE =
        \\#ifdef SUSHI_METALLIB
        \\uint lane = thread_index_in_simdgroup;
        \\uint j = thread_position_in_grid.y;
        \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
        \\const int VPW = 32 / BITS;
        \\const int R_by_p = R / VPW;
        \\const int R_by_gs = R / GS;
        \\const int RIT = (R_by_p + 31) / 32;
        \\const uint mask = (1u << BITS) - 1u;
        \\float sum[8];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < 8; ++r) {
        \\  if (r >= ROWS) break;
        \\  sum[r] = 0.0f;
        \\}
        \\for (int h = 0; h < HC; ++h) {
        \\  const size_t row = (size_t)h * (size_t)H + (size_t)j;
        \\  const size_t wbase = row * (size_t)R_by_p;
        \\  const size_t gbase = row * (size_t)R_by_gs;
        \\  float a0[8], a1[8], a2[8], a3[8];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 8; ++r) {
        \\    if (r >= ROWS) break;
        \\    a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f; a3[r] = 0.0f;
        \\  }
        \\  if (RIT <= 4) {
        \\    uint32_t pw_buf[4];
        \\    float sj_buf[4], bj_buf[4];
        \\    for (int i = 0; i < 4; ++i) {
        \\      if (i >= RIT) break;
        \\      const int pack = int(lane) + 32 * i;
        \\      if (pack < R_by_p) {
        \\        pw_buf[i] = uw_q[wbase + (size_t)pack];
        \\        const int gi = (pack * VPW) / GS;
        \\        sj_buf[i] = sushi_fc_ld(uw_s, gbase + (size_t)gi, T_DT);
        \\        bj_buf[i] = sushi_fc_ld(uw_b, gbase + (size_t)gi, T_DT);
        \\      }
        \\    }
        \\    for (int i = 0; i < 4; ++i) {
        \\      if (i >= RIT) break;
        \\      const int pack = int(lane) + 32 * i;
        \\      if (pack < R_by_p) {
        \\        const uint32_t pw = pw_buf[i];
        \\        const float sj = sj_buf[i];
        \\        const float bj = bj_buf[i];
        \\        const int k_base = pack * VPW;
        \\        for (int ki = 0; ki < VPW; ki += 4) {
        \\          const int k = k_base + ki;
        \\          const uint32_t q = pw >> (ki * BITS);
        \\          const float w0 = float((q >> (0 * BITS)) & mask) * sj + bj;
        \\          const float w1 = float((q >> (1 * BITS)) & mask) * sj + bj;
        \\          const float w2 = float((q >> (2 * BITS)) & mask) * sj + bj;
        \\          const float w3 = float((q >> (3 * BITS)) & mask) * sj + bj;
        \\          #pragma clang loop unroll(full)
        \\          for (int r = 0; r < 8; ++r) {
        \\            if (r >= ROWS) break;
        \\            const uint rr = (ROWS == 1) ? row0 : uint(metal::min(int(row0) + r, NROWS - 1));
        \\            const float4 xv = sushi_fc_ld4(act_in, (size_t)rr * (size_t)R + (size_t)k, T_DT);
        \\            a0[r] += xv.x * w0;
        \\            a1[r] += xv.y * w1;
        \\            a2[r] += xv.z * w2;
        \\            a3[r] += xv.w * w3;
        \\          }
        \\        }
        \\      }
        \\    }
        \\  } else {
        \\    for (int i = 0; i < RIT; ++i) {
        \\      const int pack = int(lane) + 32 * i;
        \\      if (pack < R_by_p) {
        \\        const uint32_t pw = uw_q[wbase + (size_t)pack];
        \\        const int k_base = pack * VPW;
        \\        const int gi = k_base / GS;
        \\        const float sj = sushi_fc_ld(uw_s, gbase + (size_t)gi, T_DT);
        \\        const float bj = sushi_fc_ld(uw_b, gbase + (size_t)gi, T_DT);
        \\        for (int ki = 0; ki < VPW; ki += 4) {
        \\          const int k = k_base + ki;
        \\          const uint32_t q = pw >> (ki * BITS);
        \\          const float w0 = float((q >> (0 * BITS)) & mask) * sj + bj;
        \\          const float w1 = float((q >> (1 * BITS)) & mask) * sj + bj;
        \\          const float w2 = float((q >> (2 * BITS)) & mask) * sj + bj;
        \\          const float w3 = float((q >> (3 * BITS)) & mask) * sj + bj;
        \\          #pragma clang loop unroll(full)
        \\          for (int r = 0; r < 8; ++r) {
        \\            if (r >= ROWS) break;
        \\            const uint rr = (ROWS == 1) ? row0 : uint(metal::min(int(row0) + r, NROWS - 1));
        \\            const float4 xv = sushi_fc_ld4(act_in, (size_t)rr * (size_t)R + (size_t)k, T_DT);
        \\            a0[r] += xv.x * w0;
        \\            a1[r] += xv.y * w1;
        \\            a2[r] += xv.z * w2;
        \\            a3[r] += xv.w * w3;
        \\          }
        \\        }
        \\      }
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 8; ++r) {
        \\    if (r >= ROWS) break;
        \\    const uint rr = (ROWS == 1) ? row0 : uint(metal::min(int(row0) + r, NROWS - 1));
        \\    const float acc = simd_sum((a0[r] + a1[r]) + (a2[r] + a3[r]));
        \\    const float sg = sushi_fc_round(acc, T_DT);
        \\    const float sig = sushi_fc_round(1.0f / (1.0f + metal::exp(-sg)), T_DT);
        \\    sum[r] += sushi_fc_round(sig * sushi_fc_ld(xn_in, (size_t)rr * (size_t)(HC * H) + (size_t)(h * H + int(j)), T_DT), T_DT);
        \\  }
        \\}
        \\if (lane == 0) {
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 8; ++r) {
        \\    if (r >= ROWS) break;
        \\    if (row0 + uint(r) < uint(NROWS)) {
        \\      const float sv = sushi_fc_round(sum[r], T_DT);
        \\      const float inv = sushi_fc_round(1.0f / float(HC), T_DT);
        \\      sushi_fc_st(mixed_out, (size_t)(row0 + uint(r)) * (size_t)H + j, sushi_fc_round(sv * inv, T_DT), T_DT);
        \\    }
        \\  }
        \\}
        \\#else
        \\uint lane = thread_index_in_simdgroup;
        \\uint j = thread_position_in_grid.y;
        \\const uint row0 = thread_position_in_grid.z * uint(ROWS);
        \\const int VPW = 32 / BITS;
        \\const int R_by_p = R / VPW;
        \\const int R_by_gs = R / GS;
        \\const int RIT = (R_by_p + 31) / 32;
        \\uint mask = (1u << BITS) - 1u;
        \\float sum[ROWS];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < ROWS; ++r) sum[r] = 0.0f;
        \\for (int h = 0; h < HC; ++h) {
        \\  size_t row = (size_t)h * (size_t)H + (size_t)j;
        \\  size_t wbase = row * (size_t)R_by_p;
        \\  size_t gbase = row * (size_t)R_by_gs;
        \\  float a0[ROWS], a1[ROWS], a2[ROWS], a3[ROWS];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < ROWS; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f; a3[r] = 0.0f; }
        \\  if (RIT <= 4) {
        \\    // Preload all weight words and group scale/bias for this stream up front
        \\    // (full MLP across RIT), then hoist weight dequantization across ROWS.
        \\    uint32_t pw_buf[4];
        \\    T sj_buf[4], bj_buf[4];
        \\    for (int i = 0; i < RIT; ++i) {
        \\      int pack = int(lane) + 32 * i;
        \\      if (pack < R_by_p) {
        \\        pw_buf[i] = uw_q[wbase + (size_t)pack];
        \\        int gi = (pack * VPW) / GS;
        \\        sj_buf[i] = uw_s[gbase + (size_t)gi];
        \\        bj_buf[i] = uw_b[gbase + (size_t)gi];
        \\      }
        \\    }
        \\    for (int i = 0; i < RIT; ++i) {
        \\      int pack = int(lane) + 32 * i;
        \\      if (pack < R_by_p) {
        \\        const uint32_t pw = pw_buf[i];
        \\        const float sj = float(sj_buf[i]);
        \\        const float bj = float(bj_buf[i]);
        \\        const int k_base = pack * VPW;
        \\        for (int ki = 0; ki < VPW; ki += 4) {
        \\          const int k = k_base + ki;
        \\          const uint32_t q = pw >> (ki * BITS);
        \\          const float w0 = float((q >> (0 * BITS)) & mask) * sj + bj;
        \\          const float w1 = float((q >> (1 * BITS)) & mask) * sj + bj;
        \\          const float w2 = float((q >> (2 * BITS)) & mask) * sj + bj;
        \\          const float w3 = float((q >> (3 * BITS)) & mask) * sj + bj;
        \\          #pragma clang loop unroll(full)
        \\          for (int r = 0; r < ROWS; ++r) {
        \\            const uint rr = (ROWS == 1) ? row0 : min(row0 + uint(r), uint(NROWS - 1));
        \\            const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(act_in + (size_t)rr * (size_t)R + (size_t)k);
        \\            a0[r] += float(xv.x) * w0;
        \\            a1[r] += float(xv.y) * w1;
        \\            a2[r] += float(xv.z) * w2;
        \\            a3[r] += float(xv.w) * w3;
        \\          }
        \\        }
        \\      }
        \\    }
        \\  } else {
        \\    for (int i = 0; i < RIT; ++i) {
        \\      int pack = int(lane) + 32 * i;
        \\      if (pack < R_by_p) {
        \\        uint32_t pw = uw_q[wbase + (size_t)pack];
        \\        int k_base = pack * VPW;
        \\        int gi = k_base / GS;
        \\        float sj = float(uw_s[gbase + (size_t)gi]);
        \\        float bj = float(uw_b[gbase + (size_t)gi]);
        \\        for (int ki = 0; ki < VPW; ki += 4) {
        \\          int k = k_base + ki;
        \\          uint32_t q = pw >> (ki * BITS);
        \\          const float w0 = float((q >> (0 * BITS)) & mask) * sj + bj;
        \\          const float w1 = float((q >> (1 * BITS)) & mask) * sj + bj;
        \\          const float w2 = float((q >> (2 * BITS)) & mask) * sj + bj;
        \\          const float w3 = float((q >> (3 * BITS)) & mask) * sj + bj;
        \\          #pragma clang loop unroll(full)
        \\          for (int r = 0; r < ROWS; ++r) {
        \\            const uint rr = (ROWS == 1) ? row0 : min(row0 + uint(r), uint(NROWS - 1));
        \\            const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(act_in + (size_t)rr * (size_t)R + (size_t)k);
        \\            a0[r] += float(xv.x) * w0;
        \\            a1[r] += float(xv.y) * w1;
        \\            a2[r] += float(xv.z) * w2;
        \\            a3[r] += float(xv.w) * w3;
        \\          }
        \\        }
        \\      }
        \\    }
        \\  }
        \\  // Keep sum[r] simdgroup-uniform (no lane==0 guard here) so it stays in uniform
        \\  // scalar registers rather than consuming ROWS vector registers across HC.
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < ROWS; ++r) {
        \\    const uint rr = (ROWS == 1) ? row0 : min(row0 + uint(r), uint(NROWS - 1));
        \\    const device T* xn = xn_in + (size_t)rr * (size_t)(HC * H);
        \\    float acc = simd_sum((a0[r] + a1[r]) + (a2[r] + a3[r]));
        \\    T u = T(acc);
        \\    T sg = T(1.0f / (1.0f + metal::exp(-float(u))));
        \\    sum[r] += float(T(float(sg) * float(xn[row])));
        \\  }
        \\}
        \\if (lane == 0) {
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < ROWS; ++r) {
        \\    if (row0 + uint(r) < uint(NROWS)) mixed_out[(size_t)(row0 + uint(r)) * (size_t)H + j] = T(float(T(sum[r])) * float(T(1.0f / float(HC))));
        \\  }
        \\}
        \\#endif
    ;
    pub const HC_FUSED8_HEADER =
        \\template <typename T>
        \\static inline float4 hc8_load_f4(const device T* p) {
        \\  const metal::vec<T, 4> v = *(const device metal::vec<T, 4>*)p;
        \\  return float4(float(v.x), float(v.y), float(v.z), float(v.w));
        \\}
        \\template <typename T>
        \\static inline metal::vec<T, 4> hc8_wr4(float4 v, float4 wo, float g) {
        \\  return metal::vec<T, 4>(
        \\    T(v.x + float(T(wo.x * g))),
        \\    T(v.y + float(T(wo.y * g))),
        \\    T(v.z + float(T(wo.z * g))),
        \\    T(v.w + float(T(wo.w * g))));
        \\}
        \\template <typename T>
        \\static inline metal::vec<T, 4> hc8_norm4(float4 v, float4 nw, float rsh) {
        \\  return metal::vec<T, 4>(
        \\    T(float(T(v.x * rsh)) * nw.x),
        \\    T(float(T(v.y * rsh)) * nw.y),
        \\    T(float(T(v.z * rsh)) * nw.z),
        \\    T(float(T(v.w * rsh)) * nw.w));
        \\}
        \\template <typename T>
        \\static inline float4 hc8_f4(metal::vec<T, 4> v) {
        \\  return float4(float(v.x), float(v.y), float(v.z), float(v.w));
        \\}
        \\static inline float4 hc8_inj_dot4(float4 nv, float4 w0, float4 w1, float4 w2, float4 w3) {
        \\  return float4(
        \\    metal::fma(nv.x, w0.x, metal::fma(nv.y, w1.x, metal::fma(nv.z, w2.x, nv.w * w3.x))),
        \\    metal::fma(nv.x, w0.y, metal::fma(nv.y, w1.y, metal::fma(nv.z, w2.y, nv.w * w3.y))),
        \\    metal::fma(nv.x, w0.z, metal::fma(nv.y, w1.z, metal::fma(nv.z, w2.z, nv.w * w3.z))),
        \\    metal::fma(nv.x, w0.w, metal::fma(nv.y, w1.w, metal::fma(nv.z, w2.w, nv.w * w3.w))));
        \\}
    ;
    pub const HC_FUSED8_N_SOURCE =
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const int h = int(threadgroup_position_in_grid.x);
        \\const uint row = threadgroup_position_in_grid.y;
        \\const int h_base = h * H;
        \\const int NSTEPS = H / 512;
        \\const device T* xr = x_in + (size_t)row * (size_t)(4 * H) + h_base;
        \\const device T* wor = wo_in + (size_t)row * (size_t)H;
        \\device T* xnr = xn_out + (size_t)row * (size_t)(4 * H) + h_base;
        \\device T* xsr = xs_out + (WR ? (size_t)row * (size_t)(4 * H) + h_base : 0);
        \\const float g_wr = WR ? float(wi_in[(size_t)row * 4u + uint(h)]) : 0.0f;
        \\metal::vec<T, 4> bs[8];
        \\float ss = 0.0f;
        \\#pragma clang loop unroll(full)
        \\for (int s = 0; s < 8; ++s) {
        \\  if (s < NSTEPS) {
        \\    const int col = (s * 128 + int(tid)) * 4;
        \\    float4 v = hc8_load_f4<T>(xr + col);
        \\    if (WR) {
        \\      bs[s] = hc8_wr4<T>(v, hc8_load_f4<T>(wor + col), g_wr);
        \\      *(device metal::vec<T, 4>*)(xsr + col) = bs[s];
        \\      v = hc8_f4<T>(bs[s]);
        \\    } else {
        \\      bs[s] = *(const device metal::vec<T, 4>*)(xr + col);
        \\    }
        \\    ss += metal::dot(v, v);
        \\  }
        \\}
        \\threadgroup float tgs[4];
        \\ss = metal::simd_sum(ss);
        \\if (lane == 0) tgs[sg] = ss;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float rsh = metal::rsqrt(((tgs[0] + tgs[1]) + (tgs[2] + tgs[3])) / float(H) + eps[0]);
        \\#pragma clang loop unroll(full)
        \\for (int s = 0; s < 8; ++s) {
        \\  if (s < NSTEPS) {
        \\    const int col = (s * 128 + int(tid)) * 4;
        \\    *(device metal::vec<T, 4>*)(xnr + col) = hc8_norm4<T>(hc8_f4<T>(bs[s]), hc8_load_f4<T>(nw + h_base + col), rsh);
        \\  }
        \\}
    ;
    pub fn hcFused8DSource(comptime unroll_rows: bool) [:0]const u8 {
        const metallib_row_loop = if (unroll_rows)
            \\    #pragma clang loop unroll(full)
            \\    for (int r = 0; r < 8; ++r) {
            \\      if (r >= ROWS) break;
        else
            \\    #pragma clang loop unroll(disable)
            \\    for (int r = 0; r < ROWS; ++r) {
        ;
        const jit_row_loop = if (unroll_rows)
            \\    #pragma clang loop unroll(full)
            \\    for (int r = 0; r < ROWS; ++r) {
        else
            \\    #pragma clang loop unroll(disable)
            \\    for (int r = 0; r < ROWS; ++r) {
        ;
        return
        \\#ifdef SUSHI_METALLIB
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint blk = threadgroup_position_in_grid.y;
        \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
        \\const int K = 4 * H;
        \\const int K_by_p = K / 4;
        \\const int K_by_gs = K / GS;
        \\const int NSTEPS = H / 512;
        \\const int NIPART = NSTEPS * 16;
        \\const int inj_sg = int(blk & 3u);
        \\const int inj_q = int((blk >> 2) & 3u);
        \\const int inj_s = int(blk >> 4);
        \\if (ROWS == 1) {
        \\  if (row0 >= uint(NROWS)) return;
        \\  const size_t xn_off = (size_t)row0 * (size_t)K;
        \\  const uint n0 = blk * 2u;
        \\  float acc0 = 0.0f, acc1 = 0.0f;
        \\  for (int s = 0; s < NSTEPS; ++s) {
        \\    const int k = (s * 128 + int(tid)) * 16;
        \\    const int p = k / 4;
        \\    const int gi = k / GS;
        \\    const float4 xa0 = sushi_fc_ld4(xn_in, xn_off + (size_t)k, T_DT);
        \\    const float4 xa1 = sushi_fc_ld4(xn_in, xn_off + (size_t)k + 4u, T_DT);
        \\    const float4 xa2 = sushi_fc_ld4(xn_in, xn_off + (size_t)k + 8u, T_DT);
        \\    const float4 xa3 = sushi_fc_ld4(xn_in, xn_off + (size_t)k + 12u, T_DT);
        \\    if (INJ && blk < uint(NIPART) && int(sg) == inj_sg && s == inj_s) {
        \\      const size_t iw_off = (size_t)(k + inj_q * 4) * 4;
        \\      const float4 w0 = sushi_fc_ld4(iw, iw_off, T_DT);
        \\      const float4 w1 = sushi_fc_ld4(iw, iw_off + 4u, T_DT);
        \\      const float4 w2 = sushi_fc_ld4(iw, iw_off + 8u, T_DT);
        \\      const float4 w3 = sushi_fc_ld4(iw, iw_off + 12u, T_DT);
        \\      const float4 nv = (inj_q == 0) ? xa0 : (inj_q == 1) ? xa1 : (inj_q == 2) ? xa2 : xa3;
        \\      const float4 ip = hc8_inj_dot4(nv, w0, w1, w2, w3);
        \\      const float s0 = metal::simd_sum(ip.x);
        \\      const float s1 = metal::simd_sum(ip.y);
        \\      const float s2 = metal::simd_sum(ip.z);
        \\      const float s3 = metal::simd_sum(ip.w);
        \\      if (lane == 0) {
        \\        const size_t base_ip = (size_t)row0 * (size_t)(NIPART * 4) + (size_t)blk * 4u;
        \\        ipart_out[base_ip + 0u] = s0;
        \\        ipart_out[base_ip + 1u] = s1;
        \\        ipart_out[base_ip + 2u] = s2;
        \\        ipart_out[base_ip + 3u] = s3;
        \\      }
        \\    }
        \\    const float xsum = (xa0.x + xa0.y + xa0.z + xa0.w) + (xa1.x + xa1.y + xa1.z + xa1.w)
        \\                     + (xa2.x + xa2.y + xa2.z + xa2.w) + (xa3.x + xa3.y + xa3.z + xa3.w);
        \\    {
        \\      const uint4 w = *(const device uint4*)(dw_q + (size_t)(n0 + 0u) * (size_t)K_by_p + (size_t)p);
        \\      const size_t go = (size_t)(n0 + 0u) * (size_t)K_by_gs + (size_t)gi;
        \\      const float dq = metal::dot(xa0, float4(as_type<uchar4>(w.x))) + metal::dot(xa1, float4(as_type<uchar4>(w.y)))
        \\                     + metal::dot(xa2, float4(as_type<uchar4>(w.z))) + metal::dot(xa3, float4(as_type<uchar4>(w.w)));
        \\      acc0 = metal::fma(dq, sushi_fc_ld(dw_s, go, T_DT), metal::fma(xsum, sushi_fc_ld(dw_b, go, T_DT), acc0));
        \\    }
        \\    {
        \\      const uint4 w = *(const device uint4*)(dw_q + (size_t)(n0 + 1u) * (size_t)K_by_p + (size_t)p);
        \\      const size_t go = (size_t)(n0 + 1u) * (size_t)K_by_gs + (size_t)gi;
        \\      const float dq = metal::dot(xa0, float4(as_type<uchar4>(w.x))) + metal::dot(xa1, float4(as_type<uchar4>(w.y)))
        \\                     + metal::dot(xa2, float4(as_type<uchar4>(w.z))) + metal::dot(xa3, float4(as_type<uchar4>(w.w)));
        \\      acc1 = metal::fma(dq, sushi_fc_ld(dw_s, go, T_DT), metal::fma(xsum, sushi_fc_ld(dw_b, go, T_DT), acc1));
        \\    }
        \\  }
        \\  threadgroup float part[8];
        \\  const float r0 = metal::simd_sum(acc0);
        \\  const float r1 = metal::simd_sum(acc1);
        \\  if (lane == 0) {
        \\    part[0 * 4 + int(sg)] = r0;
        \\    part[1 * 4 + int(sg)] = r1;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (tid < 2u) {
        \\    const float tt = (part[tid * 4u + 0u] + part[tid * 4u + 1u]) + (part[tid * 4u + 2u] + part[tid * 4u + 3u]);
        \\    const float v = sushi_fc_round(tt, T_DT);
        \\    const float sig = sushi_fc_round(1.0f / (1.0f + metal::exp(-v)), T_DT);
        \\    sushi_fc_st(act_out, (size_t)row0 * (size_t)R + n0 + tid, sushi_fc_round(v * sig, T_DT), T_DT);
        \\  }
        \\} else {
        \\  const size_t wbase = (size_t)blk * (size_t)K_by_p;
        \\  const size_t gbase = (size_t)blk * (size_t)K_by_gs;
        \\  float acc[8];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 8; ++r) {
        \\    if (r >= ROWS) break;
        \\    acc[r] = 0.0f;
        \\  }
        \\  for (int s = 0; s < NSTEPS; ++s) {
        \\    const int k = (s * 128 + int(tid)) * 16;
        \\    const int p = k / 4;
        \\    const int gi = k / GS;
        \\    const uint4 w = *(const device uint4*)(dw_q + wbase + (size_t)p);
        \\    const float sj = sushi_fc_ld(dw_s, gbase + (size_t)gi, T_DT);
        \\    const float bj = sushi_fc_ld(dw_b, gbase + (size_t)gi, T_DT);
        \\    const float4 q0 = float4(as_type<uchar4>(w.x));
        \\    const float4 q1 = float4(as_type<uchar4>(w.y));
        \\    const float4 q2 = float4(as_type<uchar4>(w.z));
        \\    const float4 q3 = float4(as_type<uchar4>(w.w));
        \\    const bool do_inj = (INJ && blk < uint(NIPART) && int(sg) == inj_sg && s == inj_s);
        \\    float4 iw0, iw1, iw2, iw3;
        \\    if (do_inj) {
        \\      const size_t iw_off = (size_t)(k + inj_q * 4) * 4;
        \\      iw0 = sushi_fc_ld4(iw, iw_off, T_DT);
        \\      iw1 = sushi_fc_ld4(iw, iw_off + 4u, T_DT);
        \\      iw2 = sushi_fc_ld4(iw, iw_off + 8u, T_DT);
        \\      iw3 = sushi_fc_ld4(iw, iw_off + 12u, T_DT);
        \\    }
        \\
        ++ metallib_row_loop ++ "\n" ++
            \\      const int rr = (ROWS == 1) ? int(row0) : metal::min(int(row0) + r, NROWS - 1);
            \\      const size_t xp_off = (size_t)rr * (size_t)K + (size_t)k;
            \\      const float4 xa0 = sushi_fc_ld4(xn_in, xp_off, T_DT);
            \\      const float4 xa1 = sushi_fc_ld4(xn_in, xp_off + 4u, T_DT);
            \\      const float4 xa2 = sushi_fc_ld4(xn_in, xp_off + 8u, T_DT);
            \\      const float4 xa3 = sushi_fc_ld4(xn_in, xp_off + 12u, T_DT);
            \\      if (do_inj) {
            \\        const float4 nv = (inj_q == 0) ? xa0 : (inj_q == 1) ? xa1 : (inj_q == 2) ? xa2 : xa3;
            \\        const float4 ip = hc8_inj_dot4(nv, iw0, iw1, iw2, iw3);
            \\        const float s0 = metal::simd_sum(ip.x);
            \\        const float s1 = metal::simd_sum(ip.y);
            \\        const float s2 = metal::simd_sum(ip.z);
            \\        const float s3 = metal::simd_sum(ip.w);
            \\        if (lane == 0 && row0 + uint(r) < uint(NROWS)) {
            \\          const size_t base_ip = (size_t)(row0 + uint(r)) * (size_t)(NIPART * 4) + (size_t)blk * 4u;
            \\          ipart_out[base_ip + 0u] = s0;
            \\          ipart_out[base_ip + 1u] = s1;
            \\          ipart_out[base_ip + 2u] = s2;
            \\          ipart_out[base_ip + 3u] = s3;
            \\        }
            \\      }
            \\      const float xsum = (xa0.x + xa0.y + xa0.z + xa0.w) + (xa1.x + xa1.y + xa1.z + xa1.w)
            \\                       + (xa2.x + xa2.y + xa2.z + xa2.w) + (xa3.x + xa3.y + xa3.z + xa3.w);
            \\      const float dq = metal::dot(xa0, q0) + metal::dot(xa1, q1) + metal::dot(xa2, q2) + metal::dot(xa3, q3);
            \\      acc[r] = metal::fma(dq, sj, metal::fma(xsum, bj, acc[r]));
            \\    }
            \\  }
            \\  threadgroup float part[64];
            \\  #pragma clang loop unroll(full)
            \\  for (int r = 0; r < 8; ++r) {
            \\    if (r >= ROWS) break;
            \\    const float v = metal::simd_sum(acc[r]);
            \\    if (lane == 0) part[r * 4 + int(sg)] = v;
            \\  }
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  if (tid < uint(ROWS) && row0 + tid < uint(NROWS)) {
            \\    const float tt = (part[tid * 4u + 0u] + part[tid * 4u + 1u]) + (part[tid * 4u + 2u] + part[tid * 4u + 3u]);
            \\    const float v = sushi_fc_round(tt, T_DT);
            \\    const float sig = sushi_fc_round(1.0f / (1.0f + metal::exp(-v)), T_DT);
            \\    sushi_fc_st(act_out, (size_t)(row0 + tid) * (size_t)R + blk, sushi_fc_round(v * sig, T_DT), T_DT);
            \\  }
            \\}
            \\#else
            \\const uint tid = thread_index_in_threadgroup;
            \\const uint lane = thread_index_in_simdgroup;
            \\const uint sg = simdgroup_index_in_threadgroup;
            \\const uint blk = threadgroup_position_in_grid.y;
            \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
            \\const int K = 4 * H;
            \\const int K_by_p = K / 4;
            \\const int K_by_gs = K / GS;
            \\const int NSTEPS = H / 512;
            \\const int NIPART = NSTEPS * 16;
            \\const int inj_sg = int(blk & 3u);
            \\const int inj_q = int((blk >> 2) & 3u);
            \\const int inj_s = int(blk >> 4);
            \\if (ROWS == 1) {
            \\  if (row0 >= uint(NROWS)) return;
            \\  const device T* xn = xn_in + (size_t)row0 * (size_t)K;
            \\  const uint n0 = blk * 2u;
            \\  float acc0 = 0.0f, acc1 = 0.0f;
            \\  for (int s = 0; s < NSTEPS; ++s) {
            \\    const int k = (s * 128 + int(tid)) * 16;
            \\    const int p = k / 4;
            \\    const int gi = k / GS;
            \\    const float4 xa0 = hc8_load_f4<T>(xn + k);
            \\    const float4 xa1 = hc8_load_f4<T>(xn + k + 4);
            \\    const float4 xa2 = hc8_load_f4<T>(xn + k + 8);
            \\    const float4 xa3 = hc8_load_f4<T>(xn + k + 12);
            \\    if (INJ && blk < uint(NIPART) && int(sg) == inj_sg && s == inj_s) {
            \\      const device T* iwp = iw + (size_t)(k + inj_q * 4) * 4;
            \\      const float4 w0 = hc8_load_f4<T>(iwp);
            \\      const float4 w1 = hc8_load_f4<T>(iwp + 4);
            \\      const float4 w2 = hc8_load_f4<T>(iwp + 8);
            \\      const float4 w3 = hc8_load_f4<T>(iwp + 12);
            \\      const float4 nv = (inj_q == 0) ? xa0 : (inj_q == 1) ? xa1 : (inj_q == 2) ? xa2 : xa3;
            \\      const float4 ip = hc8_inj_dot4(nv, w0, w1, w2, w3);
            \\      const float s0 = metal::simd_sum(ip.x);
            \\      const float s1 = metal::simd_sum(ip.y);
            \\      const float s2 = metal::simd_sum(ip.z);
            \\      const float s3 = metal::simd_sum(ip.w);
            \\      if (lane == 0) {
            \\        const size_t base_ip = (size_t)row0 * (size_t)(NIPART * 4) + (size_t)blk * 4u;
            \\        ipart_out[base_ip + 0u] = s0;
            \\        ipart_out[base_ip + 1u] = s1;
            \\        ipart_out[base_ip + 2u] = s2;
            \\        ipart_out[base_ip + 3u] = s3;
            \\      }
            \\    }
            \\    const float xsum = (xa0.x + xa0.y + xa0.z + xa0.w) + (xa1.x + xa1.y + xa1.z + xa1.w)
            \\                     + (xa2.x + xa2.y + xa2.z + xa2.w) + (xa3.x + xa3.y + xa3.z + xa3.w);
            \\    {
            \\      const uint4 w = *(const device uint4*)(dw_q + (size_t)(n0 + 0u) * (size_t)K_by_p + (size_t)p);
            \\      const size_t go = (size_t)(n0 + 0u) * (size_t)K_by_gs + (size_t)gi;
            \\      const float dq = metal::dot(xa0, float4(as_type<uchar4>(w.x))) + metal::dot(xa1, float4(as_type<uchar4>(w.y)))
            \\                     + metal::dot(xa2, float4(as_type<uchar4>(w.z))) + metal::dot(xa3, float4(as_type<uchar4>(w.w)));
            \\      acc0 = metal::fma(dq, float(dw_s[go]), metal::fma(xsum, float(dw_b[go]), acc0));
            \\    }
            \\    {
            \\      const uint4 w = *(const device uint4*)(dw_q + (size_t)(n0 + 1u) * (size_t)K_by_p + (size_t)p);
            \\      const size_t go = (size_t)(n0 + 1u) * (size_t)K_by_gs + (size_t)gi;
            \\      const float dq = metal::dot(xa0, float4(as_type<uchar4>(w.x))) + metal::dot(xa1, float4(as_type<uchar4>(w.y)))
            \\                     + metal::dot(xa2, float4(as_type<uchar4>(w.z))) + metal::dot(xa3, float4(as_type<uchar4>(w.w)));
            \\      acc1 = metal::fma(dq, float(dw_s[go]), metal::fma(xsum, float(dw_b[go]), acc1));
            \\    }
            \\  }
            \\  threadgroup float part[8];
            \\  const float r0 = metal::simd_sum(acc0);
            \\  const float r1 = metal::simd_sum(acc1);
            \\  if (lane == 0) {
            \\    part[0 * 4 + int(sg)] = r0;
            \\    part[1 * 4 + int(sg)] = r1;
            \\  }
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  if (tid < 2u) {
            \\    const float tt = (part[tid * 4u + 0u] + part[tid * 4u + 1u]) + (part[tid * 4u + 2u] + part[tid * 4u + 3u]);
            \\    const T v = T(tt);
            \\    const T sig = T(1.0f / (1.0f + metal::exp(-float(v))));
            \\    act_out[(size_t)row0 * (size_t)R + n0 + tid] = v * sig;
            \\  }
            \\} else {
            \\  const size_t wbase = (size_t)blk * (size_t)K_by_p;
            \\  const size_t gbase = (size_t)blk * (size_t)K_by_gs;
            \\  float acc[ROWS];
            \\  #pragma clang loop unroll(full)
            \\  for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
            \\  for (int s = 0; s < NSTEPS; ++s) {
            \\    const int k = (s * 128 + int(tid)) * 16;
            \\    const int p = k / 4;
            \\    const int gi = k / GS;
            \\    const uint4 w = *(const device uint4*)(dw_q + wbase + (size_t)p);
            \\    const float sj = float(dw_s[gbase + (size_t)gi]);
            \\    const float bj = float(dw_b[gbase + (size_t)gi]);
            \\    const float4 q0 = float4(as_type<uchar4>(w.x));
            \\    const float4 q1 = float4(as_type<uchar4>(w.y));
            \\    const float4 q2 = float4(as_type<uchar4>(w.z));
            \\    const float4 q3 = float4(as_type<uchar4>(w.w));
            \\    const bool do_inj = (INJ && blk < uint(NIPART) && int(sg) == inj_sg && s == inj_s);
            \\    float4 iw0, iw1, iw2, iw3;
            \\    if (do_inj) {
            \\      const device T* iwp = iw + (size_t)(k + inj_q * 4) * 4;
            \\      iw0 = hc8_load_f4<T>(iwp);
            \\      iw1 = hc8_load_f4<T>(iwp + 4);
            \\      iw2 = hc8_load_f4<T>(iwp + 8);
            \\      iw3 = hc8_load_f4<T>(iwp + 12);
            \\    }
            \\
        ++ jit_row_loop ++ "\n" ++
            \\      const uint rr = metal::min(row0 + uint(r), uint(NROWS - 1));
            \\      const device T* xp = xn_in + (size_t)rr * (size_t)K + k;
            \\      const float4 xa0 = hc8_load_f4<T>(xp);
            \\      const float4 xa1 = hc8_load_f4<T>(xp + 4);
            \\      const float4 xa2 = hc8_load_f4<T>(xp + 8);
            \\      const float4 xa3 = hc8_load_f4<T>(xp + 12);
            \\      if (do_inj) {
            \\        const float4 nv = (inj_q == 0) ? xa0 : (inj_q == 1) ? xa1 : (inj_q == 2) ? xa2 : xa3;
            \\        const float4 ip = hc8_inj_dot4(nv, iw0, iw1, iw2, iw3);
            \\        const float s0 = metal::simd_sum(ip.x);
            \\        const float s1 = metal::simd_sum(ip.y);
            \\        const float s2 = metal::simd_sum(ip.z);
            \\        const float s3 = metal::simd_sum(ip.w);
            \\        if (lane == 0 && row0 + uint(r) < uint(NROWS)) {
            \\          const size_t base_ip = (size_t)(row0 + uint(r)) * (size_t)(NIPART * 4) + (size_t)blk * 4u;
            \\          ipart_out[base_ip + 0u] = s0;
            \\          ipart_out[base_ip + 1u] = s1;
            \\          ipart_out[base_ip + 2u] = s2;
            \\          ipart_out[base_ip + 3u] = s3;
            \\        }
            \\      }
            \\      const float xsum = (xa0.x + xa0.y + xa0.z + xa0.w) + (xa1.x + xa1.y + xa1.z + xa1.w)
            \\                       + (xa2.x + xa2.y + xa2.z + xa2.w) + (xa3.x + xa3.y + xa3.z + xa3.w);
            \\      const float dq = metal::dot(xa0, q0) + metal::dot(xa1, q1) + metal::dot(xa2, q2) + metal::dot(xa3, q3);
            \\      acc[r] = metal::fma(dq, sj, metal::fma(xsum, bj, acc[r]));
            \\    }
            \\  }
            \\  threadgroup float part[ROWS * 4];
            \\  #pragma clang loop unroll(full)
            \\  for (int r = 0; r < ROWS; ++r) {
            \\    const float v = metal::simd_sum(acc[r]);
            \\    if (lane == 0) part[r * 4 + int(sg)] = v;
            \\  }
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  if (tid < uint(ROWS) && row0 + tid < uint(NROWS)) {
            \\    const float tt = (part[tid * 4u + 0u] + part[tid * 4u + 1u]) + (part[tid * 4u + 2u] + part[tid * 4u + 3u]);
            \\    const T v = T(tt);
            \\    const T sig = T(1.0f / (1.0f + metal::exp(-float(v))));
            \\    act_out[(size_t)(row0 + tid) * (size_t)R + blk] = v * sig;
            \\  }
            \\}
            \\#endif
        ;
    }
    pub const HC_FUSED8_D_SOURCE = hcFused8DSource(true);
    pub const HC_FUSED8_D_NOUNROLL_SOURCE = hcFused8DSource(false);
    pub const HC_FUSED8_U_SOURCE =
        \\#ifdef SUSHI_METALLIB
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint tg_y = threadgroup_position_in_grid.y;
        \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
        \\const int NIPART = H / 32;
        \\if (INJ && tg_y == 0 && tid < uint(ROWS * 4)) {
        \\  const uint r = tid >> 2;
        \\  const uint c = tid & 3u;
        \\  if (ROWS == 1 || row0 + r < uint(NROWS)) {
        \\    const uint rr = (ROWS == 1) ? row0 : (row0 + r);
        \\    const size_t base_ip = (size_t)rr * (size_t)(NIPART * 4);
        \\    float tt = 0.0f;
        \\    for (int b = 0; b < NIPART; ++b) tt += ipart_in[base_ip + (size_t)b * 4u + c];
        \\    const float v = sushi_fc_round(tt, T_DT);
        \\    const float sig = sushi_fc_round(1.0f / (1.0f + metal::exp(-v)), T_DT);
        \\    sushi_fc_st(inj_out, (size_t)rr * 4u + c, sushi_fc_round(sig * 2.0f, T_DT), T_DT);
        \\  }
        \\}
        \\const int R_by_p = R / 4;
        \\const int R_by_gs = R / GS;
        \\const int NSTEPS = R / 64;
        \\const int sub_col = int(lane) >> 3;
        \\const int sub_lane = int(lane) & 7;
        \\const uint j = (tg_y * 4u + sg) * 4u + uint(sub_col);
        \\if (j >= uint(H)) return;
        \\float sum[8];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < 8; ++r) {
        \\  if (r >= ROWS) break;
        \\  sum[r] = 0.0f;
        \\}
        \\if (ROWS == 1 && NSTEPS <= 5) {
        \\  float4 a0[5], a1[5];
        \\  float asum[5];
        \\  #pragma clang loop unroll(full)
        \\  for (int s = 0; s < 5; ++s) {
        \\    if (s < NSTEPS) {
        \\      const int k0 = (s * 8 + sub_lane) * 8;
        \\      a0[s] = sushi_fc_ld4(act_in, (size_t)row0 * (size_t)R + (size_t)k0, T_DT);
        \\      a1[s] = sushi_fc_ld4(act_in, (size_t)row0 * (size_t)R + (size_t)k0 + 4u, T_DT);
        \\      asum[s] = (a0[s].x + a0[s].y + a0[s].z + a0[s].w) + (a1[s].x + a1[s].y + a1[s].z + a1[s].w);
        \\    }
        \\  }
        \\  for (int h = 0; h < 4; ++h) {
        \\    const size_t row = (size_t)h * (size_t)H + (size_t)j;
        \\    const device uint2* wq2 = (const device uint2*)(uw_q + row * (size_t)R_by_p);
        \\    float acc = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int s = 0; s < 5; ++s) {
        \\      if (s < NSTEPS) {
        \\        const int p2 = s * 8 + sub_lane;
        \\        const int gi = (p2 * 8) / GS;
        \\        const uint2 w = wq2[p2];
        \\        const float dq = metal::dot(a0[s], float4(as_type<uchar4>(w.x))) + metal::dot(a1[s], float4(as_type<uchar4>(w.y)));
        \\        acc = metal::fma(dq, sushi_fc_ld(uw_s, row * (size_t)R_by_gs + (size_t)gi, T_DT), metal::fma(asum[s], sushi_fc_ld(uw_b, row * (size_t)R_by_gs + (size_t)gi, T_DT), acc));
        \\      }
        \\    }
        \\    acc += metal::simd_shuffle_xor(acc, ushort(4));
        \\    acc += metal::simd_shuffle_xor(acc, ushort(2));
        \\    acc += metal::simd_shuffle_xor(acc, ushort(1));
        \\    if (sub_lane == 0) {
        \\      const float u = sushi_fc_round(acc, T_DT);
        \\      const float sgv = sushi_fc_round(1.0f / (1.0f + metal::exp(-u)), T_DT);
        \\      sum[0] += sushi_fc_round(sgv * sushi_fc_ld(xn_in, (size_t)row0 * (size_t)(4 * H) + row, T_DT), T_DT);
        \\    }
        \\  }
        \\} else {
        \\  for (int h = 0; h < 4; ++h) {
        \\    const size_t row = (size_t)h * (size_t)H + (size_t)j;
        \\    const device uint2* wq2 = (const device uint2*)(uw_q + row * (size_t)R_by_p);
        \\    float acc[8];
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < 8; ++r) {
        \\      if (r >= ROWS) break;
        \\      acc[r] = 0.0f;
        \\    }
        \\    for (int s = 0; s < NSTEPS; ++s) {
        \\      const int p2 = s * 8 + sub_lane;
        \\      const int k0 = p2 * 8;
        \\      const int gi = k0 / GS;
        \\      const uint2 w = wq2[p2];
        \\      const float sj = sushi_fc_ld(uw_s, row * (size_t)R_by_gs + (size_t)gi, T_DT);
        \\      const float bj = sushi_fc_ld(uw_b, row * (size_t)R_by_gs + (size_t)gi, T_DT);
        \\      const float4 q0 = float4(as_type<uchar4>(w.x));
        \\      const float4 q1 = float4(as_type<uchar4>(w.y));
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < 8; ++r) {
        \\        if (r >= ROWS) break;
        \\        const int rr = (ROWS == 1) ? int(row0) : metal::min(int(row0) + r, NROWS - 1);
        \\        const float4 x0 = sushi_fc_ld4(act_in, (size_t)rr * (size_t)R + (size_t)k0, T_DT);
        \\        const float4 x1 = sushi_fc_ld4(act_in, (size_t)rr * (size_t)R + (size_t)k0 + 4u, T_DT);
        \\        const float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        \\        acc[r] = metal::fma(metal::dot(x0, q0) + metal::dot(x1, q1), sj, metal::fma(xs, bj, acc[r]));
        \\      }
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < 8; ++r) {
        \\      if (r >= ROWS) break;
        \\      float a = acc[r];
        \\      a += metal::simd_shuffle_xor(a, ushort(4));
        \\      a += metal::simd_shuffle_xor(a, ushort(2));
        \\      a += metal::simd_shuffle_xor(a, ushort(1));
        \\      if (sub_lane == 0) {
        \\        const int rr = (ROWS == 1) ? int(row0) : metal::min(int(row0) + r, NROWS - 1);
        \\        const float u = sushi_fc_round(a, T_DT);
        \\        const float sgv = sushi_fc_round(1.0f / (1.0f + metal::exp(-u)), T_DT);
        \\        sum[r] += sushi_fc_round(sgv * sushi_fc_ld(xn_in, (size_t)rr * (size_t)(4 * H) + row, T_DT), T_DT);
        \\      }
        \\    }
        \\  }
        \\}
        \\if (sub_lane == 0) {
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 8; ++r) {
        \\    if (r >= ROWS) break;
        \\    if (ROWS == 1 || row0 + uint(r) < uint(NROWS)) {
        \\      const float sv = sushi_fc_round(sum[r], T_DT);
        \\      const float inv = sushi_fc_round(0.25f, T_DT);
        \\      sushi_fc_st(mixed_out, (size_t)(row0 + uint(r)) * (size_t)H + j, sushi_fc_round(sv * inv, T_DT), T_DT);
        \\    }
        \\  }
        \\}
        \\#else
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint tg_y = threadgroup_position_in_grid.y;
        \\const uint row0 = threadgroup_position_in_grid.z * uint(ROWS);
        \\const int NIPART = H / 32;
        \\if (INJ && tg_y == 0 && tid < uint(ROWS * 4)) {
        \\  const uint r = tid >> 2;
        \\  const uint c = tid & 3u;
        \\  if (ROWS == 1 || row0 + r < uint(NROWS)) {
        \\    const uint rr = (ROWS == 1) ? row0 : (row0 + r);
        \\    const size_t base_ip = (size_t)rr * (size_t)(NIPART * 4);
        \\    float tt = 0.0f;
        \\    for (int b = 0; b < NIPART; ++b) tt += ipart_in[base_ip + (size_t)b * 4u + c];
        \\    const T v = T(tt);
        \\    const T sig = T(1.0f / (1.0f + metal::exp(-float(v))));
        \\    inj_out[(size_t)rr * 4u + c] = sig * T(2.0f);
        \\  }
        \\}
        \\const int R_by_p = R / 4;
        \\const int R_by_gs = R / GS;
        \\const int NSTEPS = R / 64;
        \\const int sub_col = int(lane) >> 3;
        \\const int sub_lane = int(lane) & 7;
        \\const uint j = (tg_y * 4u + sg) * 4u + uint(sub_col);
        \\if (j >= uint(H)) return;
        \\float sum[ROWS];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < ROWS; ++r) sum[r] = 0.0f;
        \\if (ROWS == 1 && NSTEPS <= 5) {
        \\  float4 a0[5], a1[5];
        \\  float asum[5];
        \\  #pragma clang loop unroll(full)
        \\  for (int s = 0; s < 5; ++s) {
        \\    if (s < NSTEPS) {
        \\      const int k0 = (s * 8 + sub_lane) * 8;
        \\      const device T* ap = act_in + (size_t)row0 * (size_t)R + (size_t)k0;
        \\      a0[s] = hc8_load_f4<T>(ap);
        \\      a1[s] = hc8_load_f4<T>(ap + 4);
        \\      asum[s] = (a0[s].x + a0[s].y + a0[s].z + a0[s].w) + (a1[s].x + a1[s].y + a1[s].z + a1[s].w);
        \\    }
        \\  }
        \\  for (int h = 0; h < 4; ++h) {
        \\    const size_t row = (size_t)h * (size_t)H + (size_t)j;
        \\    const device uint2* wq2 = (const device uint2*)(uw_q + row * (size_t)R_by_p);
        \\    const device T* ws = uw_s + row * (size_t)R_by_gs;
        \\    const device T* wb = uw_b + row * (size_t)R_by_gs;
        \\    float acc = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int s = 0; s < 5; ++s) {
        \\      if (s < NSTEPS) {
        \\        const int p2 = s * 8 + sub_lane;
        \\        const int gi = (p2 * 8) / GS;
        \\        const uint2 w = wq2[p2];
        \\        const float dq = metal::dot(a0[s], float4(as_type<uchar4>(w.x))) + metal::dot(a1[s], float4(as_type<uchar4>(w.y)));
        \\        acc = metal::fma(dq, float(ws[gi]), metal::fma(asum[s], float(wb[gi]), acc));
        \\      }
        \\    }
        \\    acc += metal::simd_shuffle_xor(acc, ushort(4));
        \\    acc += metal::simd_shuffle_xor(acc, ushort(2));
        \\    acc += metal::simd_shuffle_xor(acc, ushort(1));
        \\    if (sub_lane == 0) {
        \\      const T u = T(acc);
        \\      const T sg_v = T(1.0f / (1.0f + metal::exp(-float(u))));
        \\      sum[0] += float(T(float(sg_v) * float(xn_in[(size_t)row0 * (size_t)(4 * H) + row])));
        \\    }
        \\  }
        \\} else {
        \\  for (int h = 0; h < 4; ++h) {
        \\    const size_t row = (size_t)h * (size_t)H + (size_t)j;
        \\    const device uint2* wq2 = (const device uint2*)(uw_q + row * (size_t)R_by_p);
        \\    const device T* ws = uw_s + row * (size_t)R_by_gs;
        \\    const device T* wb = uw_b + row * (size_t)R_by_gs;
        \\    float acc[ROWS];
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
        \\    for (int s = 0; s < NSTEPS; ++s) {
        \\      const int p2 = s * 8 + sub_lane;
        \\      const int k0 = p2 * 8;
        \\      const int gi = k0 / GS;
        \\      const uint2 w = wq2[p2];
        \\      const float sj = float(ws[gi]);
        \\      const float bj = float(wb[gi]);
        \\      const float4 q0 = float4(as_type<uchar4>(w.x));
        \\      const float4 q1 = float4(as_type<uchar4>(w.y));
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < ROWS; ++r) {
        \\        const uint rr = (ROWS == 1) ? row0 : metal::min(row0 + uint(r), uint(NROWS - 1));
        \\        const device T* ap = act_in + (size_t)rr * (size_t)R + (size_t)k0;
        \\        const float4 x0 = hc8_load_f4<T>(ap);
        \\        const float4 x1 = hc8_load_f4<T>(ap + 4);
        \\        const float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        \\        acc[r] = metal::fma(metal::dot(x0, q0) + metal::dot(x1, q1), sj, metal::fma(xs, bj, acc[r]));
        \\      }
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < ROWS; ++r) {
        \\      float a = acc[r];
        \\      a += metal::simd_shuffle_xor(a, ushort(4));
        \\      a += metal::simd_shuffle_xor(a, ushort(2));
        \\      a += metal::simd_shuffle_xor(a, ushort(1));
        \\      if (sub_lane == 0) {
        \\        const uint rr = (ROWS == 1) ? row0 : metal::min(row0 + uint(r), uint(NROWS - 1));
        \\        const T u = T(a);
        \\        const T sg_v = T(1.0f / (1.0f + metal::exp(-float(u))));
        \\        sum[r] += float(T(float(sg_v) * float(xn_in[(size_t)rr * (size_t)(4 * H) + row])));
        \\      }
        \\    }
        \\  }
        \\}
        \\if (sub_lane == 0) {
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < ROWS; ++r) {
        \\    if (ROWS == 1 || row0 + uint(r) < uint(NROWS)) {
        \\      mixed_out[(size_t)(row0 + uint(r)) * (size_t)H + j] = T(float(T(sum[r])) * float(T(0.25f)));
        \\    }
        \\  }
        \\}
        \\#endif
    ;
};

// ── src/qwen4/qwen4_qsa_gather.zig ──
pub const qgat = struct {
    pub const KV_UNPACK_HEADER = trunk_mod.KV_UNPACK_HEADER;
    pub const ATTN_QSA256_KERNEL_SOURCE =
        \\constexpr int BD = 256;
        \\constexpr int LDK = BK + 8;
        \\constexpr int LDV = BD + 8;
        \\const int NT = 32 * NSG;
        \\constexpr int KT = BK / 8;
        \\
        \\const int qL = q_shape[2];
        \\#ifdef QSA_SLAB
        \\const int kL = meta[0];
        \\const int n_slabs = meta[1];
        \\const int page_bytes = meta[2];
        \\const int blk_bytes = meta[3];
        \\const int off_kq = meta[4], off_ks = meta[5], off_kb = meta[6];
        \\const int off_vq = meta[7], off_vs = meta[8], off_vb = meta[9];
        \\const int Hq = q_shape[1];
        \\const int Hk = meta[10];
        \\#if QSA_PACKED
        \\const ulong q_row_bytes = ulong((BD * BITS) / 8);
        \\const ulong s_row_bytes = ulong((BD / GS) * 2);
        \\#endif
        \\#else
        \\const int kL = k_shape[2];
        \\const int Hq = q_shape[1];
        \\const int Hk = k_shape[1];
        \\#endif
        \\const int gqa = Hq / Hk;
        \\const int KB = blocks_shape[2];
        \\
        \\const int s = int(threadgroup_position_in_grid.x);
        \\const int hk = int(threadgroup_position_in_grid.y);
        \\const int bb = int(threadgroup_position_in_grid.z);
        \\const ushort lane = ushort(thread_index_in_simdgroup);
        \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
        \\const int tix = int(thread_index_in_threadgroup);
        \\
        \\const float scale_log2e = scl[0] * 1.44269504088896340736f;
        \\// Query s sits at absolute key position p (bottom-right aligned). Its
        \\// visible keys: `count` complete blocks, then the tail [tail_start, p].
        \\const int p = (kL - qL) + s;
        \\const int complete = (p + 1) / RATIO;
        \\const int count = metal::min(complete, KB);
        \\const int sel_len = count * RATIO;
        \\const int tail_start = complete * RATIO;
        \\const int L = sel_len + (p + 1 - tail_start);
        \\
        \\const device int* blk = blocks + (long)bb * blocks_strides[0] + (long)s * blocks_strides[1];
        \\#ifdef QSA_SLAB
        \\const int s_tail_phys = tail_phys[s];
        \\#elif QSA_SYM_I8
        \\const device uint32_t* Kp = k + bb * k_strides[0] + hk * k_strides[1];
        \\const device uint32_t* Vp = v + bb * v_strides[0] + hk * v_strides[1];
        \\const device half* Kscp = ksc + bb * ksc_strides[0] + hk * ksc_strides[1];
        \\const device half* Vscp = vsc + bb * vsc_strides[0] + hk * vsc_strides[1];
        \\#elif QSA_PACKED
        \\const device uint32_t* Kp = k + bb * k_strides[0] + hk * k_strides[1];
        \\const device uint32_t* Vp = v + bb * v_strides[0] + hk * v_strides[1];
        \\const device T* Kscp = ksc + bb * ksc_strides[0] + hk * ksc_strides[1];
        \\const device T* Kbip = kbi + bb * kbi_strides[0] + hk * kbi_strides[1];
        \\const device T* Vscp = vsc + bb * vsc_strides[0] + hk * vsc_strides[1];
        \\const device T* Vbip = vbi + bb * vbi_strides[0] + hk * vbi_strides[1];
        \\#else
        \\const device T* Kp = k + bb * k_strides[0] + hk * k_strides[1];
        \\const device T* Vp = v + bb * v_strides[0] + hk * v_strides[1];
        \\#endif
        \\
        \\threadgroup T KVs[LDK * BD];
        \\threadgroup T* Ks = KVs;
        \\threadgroup T* Vs = KVs;
        \\
        \\const short2 sc = sushi_coord(lane);
        \\const short sn = sc.x;
        \\const short sm = sc.y;
        \\const short tm = 8 * short(warp);
        \\const int Ks_off = sm * LDK + sn;
        \\const int Vs_off = sm * LDV + sn;
        \\const int row = tm + sm;
        \\const bool row_ok = row < gqa;
        \\
        \\float2 Qfrag[BD / 8];
        \\if (row_ok) {
        \\  const device T* Qrow = q + bb * q_strides[0] + (long)(hk * gqa + row) * q_strides[1] + (long)s * q_strides[2];
        \\  for (int dd = 0; dd < BD / 8; ++dd) {
        \\    const vec<T, 2> pr = *((const device vec<T, 2>*)(Qrow + dd * 8 + sn));
        \\    Qfrag[dd] = float2(float(pr.x), float(pr.y));
        \\  }
        \\} else {
        \\  for (int dd = 0; dd < BD / 8; ++dd) Qfrag[dd] = float2(0.0f);
        \\}
        \\float2 Ofrag[BD / 8];
        \\for (int i = 0; i < BD / 8; ++i) Ofrag[i] = float2(0.0f);
        \\float max_score = -3.0e38f;
        \\float sum_score = 0.0f;
        \\
        \\for (int t0 = 0; t0 < L; t0 += BK) {
        \\  const int rows_k = metal::min(BK, L - t0);
        \\
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int i = tix; i < BK * (BD / 8); i += NT) {
        \\    const int r = i >> 5;
        \\    const int c8 = i & 31;
        \\    uint4 w = uint4(0);
        \\    if (r < rows_k) {
        \\#ifdef QSA_SLAB
        \\      const int vi = t0 + r;
        \\      const int bi = vi / RATIO;
        \\      const int pb = (vi < sel_len) ? blk[bi] : s_tail_phys;
        \\      const int in_blk = (vi < sel_len) ? (vi - bi * RATIO) : (vi - sel_len);
        \\      if (pb >= 0 && (uint(pb) >> 4) < uint(n_slabs)) {
        \\        const ulong bbase = ulong(uint(pb) >> 4) * ulong(page_bytes) + ulong(uint(pb) & 0xFu) * ulong(blk_bytes);
        \\        const ulong ridx = ulong(hk * RATIO + in_blk);
        \\#if QSA_PACKED
        \\        const device uint32_t* kq_p = (const device uint32_t*)(slab + bbase + ulong(off_kq) + ridx * q_row_bytes);
        \\        const device T* ks_p = (const device T*)(slab + bbase + ulong(off_ks) + ridx * s_row_bytes);
        \\        const device T* kb_p = (const device T*)(slab + bbase + ulong(off_kb) + ridx * s_row_bytes);
        \\        w = sushi_qsa_unpack8<T>(kq_p, ks_p, kb_p, c8, BITS, GS);
        \\#else
        \\        const device T* kp = (const device T*)(slab + bbase + ulong(off_kq) + ridx * ulong(BD * 2));
        \\        w = *((const device uint4*)kp + c8);
        \\#endif
        \\      }
        \\#else
        \\#if QSA_SYM_I8
        \\      const int pos = sushi_sym_pos(blk, t0 + r, sel_len, tail_start, RATIO);
        \\      if (pos >= 0) w = sushi_qsa_unpack8_sym_i8<T>(Kp + (long)pos * k_strides[2], Kscp + (long)pos * ksc_strides[2], c8, GS);
        \\#else
        \\      const int pos = sushi_qsa_pos(blk, t0 + r, sel_len, tail_start, RATIO);
        \\#if QSA_PACKED
        \\      w = sushi_qsa_unpack8<T>(Kp + (long)pos * k_strides[2], Kscp + (long)pos * ksc_strides[2], Kbip + (long)pos * kbi_strides[2], c8, BITS, GS);
        \\#else
        \\      w = *((const device uint4*)(Kp + (long)pos * k_strides[2]) + c8);
        \\#endif
        \\#endif
        \\#endif
        \\    }
        \\    thread T* e = (thread T*)&w;
        \\    const int cb = c8 * 8;
        \\    for (int j = 0; j < 8; ++j) Ks[(cb + j) * LDK + r] = e[j];
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\
        \\  float2 Sfrag[KT];
        \\  for (int i = 0; i < KT; ++i) Sfrag[i] = float2(0.0f);
        \\  for (int dd = 0; dd < BD / 8; ++dd) {
        \\    const float2 qf = Qfrag[dd];
        \\    const int kbase = Ks_off + dd * 8 * LDK;
        \\    for (int kt = 0; kt < KT; ++kt) {
        \\      const float2 kf = float2(float(Ks[kbase + kt * 8]), float(Ks[kbase + kt * 8 + 1]));
        \\      sushi_mma(Sfrag[kt], qf, kf);
        \\    }
        \\  }
        \\  for (int kt = 0; kt < KT; ++kt) Sfrag[kt] *= scale_log2e;
        \\#if QSA_SYM_I8
        \\  for (int kt = 0; kt < KT; ++kt) {
        \\    for (int j = 0; j < 2; ++j) {
        \\      const int col = kt * 8 + sn + j;
        \\      if (col >= rows_k || sushi_sym_pos(blk, t0 + col, sel_len, tail_start, RATIO) < 0) Sfrag[kt][j] = -INFINITY;
        \\    }
        \\  }
        \\#else
        \\  if (rows_k < BK) {
        \\    for (int kt = 0; kt < KT; ++kt) {
        \\      if (kt * 8 + sn >= rows_k) Sfrag[kt].x = -INFINITY;
        \\      if (kt * 8 + sn + 1 >= rows_k) Sfrag[kt].y = -INFINITY;
        \\    }
        \\  }
        \\
        \\#endif
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int i = tix; i < BK * (BD / 8); i += NT) {
        \\    const int r = i >> 5;
        \\    const int c8 = i & 31;
        \\    uint4 w = uint4(0);
        \\    if (r < rows_k) {
        \\#ifdef QSA_SLAB
        \\      const int vi = t0 + r;
        \\      const int bi = vi / RATIO;
        \\      const int pb = (vi < sel_len) ? blk[bi] : s_tail_phys;
        \\      const int in_blk = (vi < sel_len) ? (vi - bi * RATIO) : (vi - sel_len);
        \\      if (pb >= 0 && (uint(pb) >> 4) < uint(n_slabs)) {
        \\        const ulong bbase = ulong(uint(pb) >> 4) * ulong(page_bytes) + ulong(uint(pb) & 0xFu) * ulong(blk_bytes);
        \\        const ulong ridx = ulong(hk * RATIO + in_blk);
        \\#if QSA_PACKED
        \\        const device uint32_t* vq_p = (const device uint32_t*)(slab + bbase + ulong(off_vq) + ridx * q_row_bytes);
        \\        const device T* vs_p = (const device T*)(slab + bbase + ulong(off_vs) + ridx * s_row_bytes);
        \\        const device T* vb_p = (const device T*)(slab + bbase + ulong(off_vb) + ridx * s_row_bytes);
        \\        w = sushi_qsa_unpack8<T>(vq_p, vs_p, vb_p, c8, BITS, GS);
        \\#else
        \\        const device T* vp = (const device T*)(slab + bbase + ulong(off_vq) + ridx * ulong(BD * 2));
        \\        w = *((const device uint4*)vp + c8);
        \\#endif
        \\      }
        \\#else
        \\#if QSA_SYM_I8
        \\      const int pos = sushi_sym_pos(blk, t0 + r, sel_len, tail_start, RATIO);
        \\      if (pos >= 0) w = sushi_qsa_unpack8_sym_i8<T>(Vp + (long)pos * v_strides[2], Vscp + (long)pos * vsc_strides[2], c8, GS);
        \\#else
        \\      const int pos = sushi_qsa_pos(blk, t0 + r, sel_len, tail_start, RATIO);
        \\#if QSA_PACKED
        \\      w = sushi_qsa_unpack8<T>(Vp + (long)pos * v_strides[2], Vscp + (long)pos * vsc_strides[2], Vbip + (long)pos * vbi_strides[2], c8, BITS, GS);
        \\#else
        \\      w = *((const device uint4*)(Vp + (long)pos * v_strides[2]) + c8);
        \\#endif
        \\#endif
        \\#endif
        \\    }
        \\    *((threadgroup uint4*)(Vs + r * LDV) + c8) = w;
        \\  }
        \\
        \\  float new_max = max_score;
        \\  for (int kt = 0; kt < KT; ++kt) new_max = metal::max(new_max, sushi_row_max(Sfrag[kt]));
        \\  float rowsum = 0.0f;
        \\  for (int kt = 0; kt < KT; ++kt) {
        \\    Sfrag[kt] = metal::exp2(Sfrag[kt] - new_max);
        \\    rowsum += sushi_row_sum(Sfrag[kt]);
        \\  }
        \\  const float factor = metal::exp2(max_score - new_max);
        \\  max_score = new_max;
        \\  sum_score = sum_score * factor + rowsum;
        \\  for (int i = 0; i < BD / 8; ++i) Ofrag[i] *= factor;
        \\
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int id = 0; id < BD / 8; ++id) {
        \\    const int vbase = Vs_off + id * 8;
        \\    for (int kt = 0; kt < KT; ++kt) {
        \\      const float2 vf = float2(float(Vs[vbase + kt * 8 * LDV]), float(Vs[vbase + kt * 8 * LDV + 1]));
        \\      sushi_mma(Ofrag[id], Sfrag[kt], vf);
        \\    }
        \\  }
        \\}
        \\
        \\if (row_ok) {
        \\  const float inv = (sum_score > 0.0f) ? (1.0f / sum_score) : 0.0f;
        \\  device T* Optr = out + (((long)bb * Hq + (hk * gqa + row)) * (long)qL + (long)s) * BD + sn;
        \\  for (int id = 0; id < BD / 8; ++id) {
        \\    Optr[id * 8] = T(Ofrag[id].x * inv);
        \\    Optr[id * 8 + 1] = T(Ofrag[id].y * inv);
        \\  }
        \\}
    ;
    pub const QSA_TILE_UNION_KERNEL_HEADER =
        \\inline int sushi_qsa_union_eval(const device int* blk, int idx, int nsel, int comp) {
        \\  return (idx < nsel) ? blk[idx] : comp;
        \\}
        \\
    ;
    pub const QSA_TILE_UNION_KERNEL_SOURCE =
        \\constexpr int NT = 64;
        \\constexpr int SENTINEL = 2147483647;
        \\
        \\const int qL = blocks_shape[1];
        \\const int KB = blocks_shape[2];
        \\const int kL = kl_in;
        \\const int U_max = umax_in;
        \\const int n_tiles = (qL + 3) / 4;
        \\
        \\const int t = int(threadgroup_position_in_grid.x);
        \\const int bb = int(threadgroup_position_in_grid.y);
        \\const int tid = int(thread_position_in_threadgroup.x);
        \\const ushort lane = ushort(thread_index_in_simdgroup);
        \\const ushort sg = ushort(simdgroup_index_in_threadgroup);
        \\
        \\const int q_base = t * 4;
        \\const int q_cnt = metal::min(4, qL - q_base);
        \\const int q_off = kL - qL;
        \\
        \\const device int* bptr[4];
        \\int nsel[4];
        \\int comp[4];
        \\int len[4];
        \\for (int i = 0; i < 4; ++i) {
        \\  if (i < q_cnt) {
        \\    const int q_idx = q_base + i;
        \\    const int p = q_off + q_idx;
        \\    const int c = (p + 1) / RATIO;
        \\    const int ns = metal::min(KB, c);
        \\    const int nt = (p + 1) - c * RATIO;
        \\    bptr[i] = blocks + (long)bb * blocks_strides[0] + (long)q_idx * blocks_strides[1];
        \\    nsel[i] = ns;
        \\    comp[i] = c;
        \\    len[i] = ns + (nt > 0 ? 1 : 0);
        \\  } else {
        \\    bptr[i] = blocks;
        \\    nsel[i] = 0;
        \\    comp[i] = 0;
        \\    len[i] = 0;
        \\  }
        \\}
        \\
        \\const int piv = q_cnt - 1;
        \\const int lpiv = len[piv];
        \\const int k_lo = (tid * lpiv) / NT;
        \\const int k_hi = ((tid + 1) * lpiv) / NT;
        \\const int v_lo = (tid == 0) ? -1 : ((k_lo < lpiv) ? sushi_qsa_union_eval(bptr[piv], k_lo, nsel[piv], comp[piv]) : SENTINEL);
        \\const int v_hi = (tid == NT - 1) ? SENTINEL : ((k_hi < lpiv) ? sushi_qsa_union_eval(bptr[piv], k_hi, nsel[piv], comp[piv]) : SENTINEL);
        \\
        \\int lo[4];
        \\int hi[4];
        \\for (int i = 0; i < 4; ++i) {
        \\  if (len[i] == 0 || v_lo >= v_hi) {
        \\    lo[i] = 0;
        \\    hi[i] = 0;
        \\  } else {
        \\    int a = 0, b = len[i];
        \\    if (v_lo >= 0) {
        \\      while (a < b) {
        \\        const int m = (a + b) >> 1;
        \\        if (sushi_qsa_union_eval(bptr[i], m, nsel[i], comp[i]) < v_lo) a = m + 1;
        \\        else b = m;
        \\      }
        \\    }
        \\    lo[i] = a;
        \\    if (v_hi == SENTINEL) {
        \\      hi[i] = len[i];
        \\    } else {
        \\      int c = a, d = len[i];
        \\      while (c < d) {
        \\        const int m = (c + d) >> 1;
        \\        if (sushi_qsa_union_eval(bptr[i], m, nsel[i], comp[i]) < v_hi) c = m + 1;
        \\        else d = m;
        \\      }
        \\      hi[i] = c;
        \\    }
        \\  }
        \\}
        \\
        \\uint my_cnt = 0;
        \\{
        \\  int idx[4] = { lo[0], lo[1], lo[2], lo[3] };
        \\  int val[4];
        \\  for (int i = 0; i < 4; ++i) {
        \\    val[i] = (idx[i] < hi[i]) ? sushi_qsa_union_eval(bptr[i], idx[i], nsel[i], comp[i]) : SENTINEL;
        \\  }
        \\  while (true) {
        \\    const int mv = metal::min(metal::min(val[0], val[1]), metal::min(val[2], val[3]));
        \\    if (mv == SENTINEL) break;
        \\    ++my_cnt;
        \\    for (int i = 0; i < 4; ++i) {
        \\      if (val[i] == mv) {
        \\        do {
        \\          ++idx[i];
        \\          val[i] = (idx[i] < hi[i]) ? sushi_qsa_union_eval(bptr[i], idx[i], nsel[i], comp[i]) : SENTINEL;
        \\        } while (val[i] == mv);
        \\      }
        \\    }
        \\  }
        \\}
        \\
        \\threadgroup uint sg_sums[2];
        \\const uint sg_pre = metal::simd_prefix_exclusive_sum(my_cnt);
        \\const uint sg_tot = metal::simd_sum(my_cnt);
        \\if (lane == 0) sg_sums[sg] = sg_tot;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\
        \\const uint my_off = sg_pre + (sg == 1 ? sg_sums[0] : 0u);
        \\const uint total_u = sg_sums[0] + sg_sums[1];
        \\if (tid == 0) {
        \\  tile_counts[(size_t)bb * (size_t)n_tiles + (size_t)t] = int(total_u);
        \\}
        \\
        \\const size_t out_base = ((size_t)bb * (size_t)n_tiles + (size_t)t) * (size_t)U_max;
        \\device int* dst_blk = unique_blocks + out_base + (size_t)my_off;
        \\device uint8_t* dst_msk = row_mask + out_base + (size_t)my_off;
        \\{
        \\  int idx[4] = { lo[0], lo[1], lo[2], lo[3] };
        \\  int val[4];
        \\  for (int i = 0; i < 4; ++i) {
        \\    val[i] = (idx[i] < hi[i]) ? sushi_qsa_union_eval(bptr[i], idx[i], nsel[i], comp[i]) : SENTINEL;
        \\  }
        \\  uint w = 0;
        \\  while (true) {
        \\    const int mv = metal::min(metal::min(val[0], val[1]), metal::min(val[2], val[3]));
        \\    if (mv == SENTINEL) break;
        \\    uint8_t m = 0;
        \\    for (int i = 0; i < 4; ++i) {
        \\      if (val[i] == mv) {
        \\        m |= uint8_t(1u << i);
        \\        do {
        \\          ++idx[i];
        \\          val[i] = (idx[i] < hi[i]) ? sushi_qsa_union_eval(bptr[i], idx[i], nsel[i], comp[i]) : SENTINEL;
        \\        } while (val[i] == mv);
        \\      }
        \\    }
        \\    dst_blk[w] = mv;
        \\    dst_msk[w] = m;
        \\    ++w;
        \\  }
        \\}
    ;
    pub const ATTN_QSA256_TILED_KERNEL_SOURCE =
        \\constexpr int BD = 256;
        \\const int NT = 32 * NSG;
        \\constexpr int KT = BK / 8;
        \\static_assert(KT == 4, "sushi_attn_qsa256_tiled assumes BK == 32 (KT == 4)");
        \\const int SB = BK / RATIO;
        \\
        \\const int qL = q_shape[2];
        \\#ifdef QSA_SLAB
        \\const int kL = meta[0];
        \\const int n_slabs = meta[1];
        \\const int page_bytes = meta[2];
        \\const int blk_bytes = meta[3];
        \\const int off_kq = meta[4], off_ks = meta[5], off_kb = meta[6];
        \\const int off_vq = meta[7], off_vs = meta[8], off_vb = meta[9];
        \\const int Hq = q_shape[1];
        \\const int Hk = meta[10];
        \\#if QSA_PACKED
        \\const ulong q_row_bytes = ulong((BD * BITS) / 8);
        \\const ulong s_row_bytes = ulong((BD / GS) * 2);
        \\#endif
        \\#else
        \\const int kL = k_shape[2];
        \\const int Hq = q_shape[1];
        \\const int Hk = k_shape[1];
        \\#endif
        \\const int gqa = Hq / Hk;
        \\
        \\const int t = int(threadgroup_position_in_grid.x);
        \\const int hk = int(threadgroup_position_in_grid.y);
        \\const int bb = int(threadgroup_position_in_grid.z);
        \\const ushort lane = ushort(thread_index_in_simdgroup);
        \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
        \\const int tix = int(thread_index_in_threadgroup);
        \\
        \\const float scale_log2e = scl[0] * 1.44269504088896340736f;
        \\const int q_base = t * 4;
        \\const int q_cnt = metal::min(4, qL - q_base);
        \\const int U_t = tile_counts[(long)bb * tile_counts_strides[0] + (long)t * tile_counts_strides[1]];
        \\
        \\const device int* ublk = unique_blocks + (long)bb * unique_blocks_strides[0] + (long)t * unique_blocks_strides[1];
        \\const device uint8_t* umask = row_mask + (long)bb * row_mask_strides[0] + (long)t * row_mask_strides[1];
        \\#ifdef QSA_SLAB
        \\const device int* pblk = phys_blocks + (long)bb * phys_blocks_strides[0] + (long)t * phys_blocks_strides[1];
        \\#elif QSA_PACKED
        \\const device uint32_t* Kp = k + (long)bb * k_strides[0] + (long)hk * k_strides[1];
        \\const device uint32_t* Vp = v + (long)bb * v_strides[0] + (long)hk * v_strides[1];
        \\const device T* Kscp = ksc + (long)bb * ksc_strides[0] + (long)hk * ksc_strides[1];
        \\const device T* Kbip = kbi + (long)bb * kbi_strides[0] + (long)hk * kbi_strides[1];
        \\const device T* Vscp = vsc + (long)bb * vsc_strides[0] + (long)hk * vsc_strides[1];
        \\const device T* Vbip = vbi + (long)bb * vbi_strides[0] + (long)hk * vbi_strides[1];
        \\#else
        \\const device T* Kp = k + (long)bb * k_strides[0] + (long)hk * k_strides[1];
        \\const device T* Vp = v + (long)bb * v_strides[0] + (long)hk * v_strides[1];
        \\#endif
        \\
        \\alignas(16) threadgroup T KVs[BK * BD];
        \\
        \\const short2 sc = sushi_coord(lane);
        \\const short sn = sc.x;
        \\const short sm = sc.y;
        \\const short tm = 8 * short(warp);
        \\const int row = tm + sm;
        \\const int local_q = row / gqa;
        \\const int local_h = row - local_q * gqa;
        \\const bool row_ok = (local_q < q_cnt) && (row < 4 * gqa);
        \\const int q_pos = (kL - qL) + q_base + local_q;
        \\const uint8_t q_bit = row_ok ? uint8_t(1u << local_q) : uint8_t(0);
        \\
        \\vec<T, 2> Qfrag[BD / 8];
        \\if (row_ok) {
        \\  const device T* Qrow = q + (long)bb * q_strides[0]
        \\      + (long)(hk * gqa + local_h) * q_strides[1]
        \\      + (long)(q_base + local_q) * q_strides[2];
        \\  for (int dd = 0; dd < BD / 8; ++dd) {
        \\    Qfrag[dd] = *((const device vec<T, 2>*)(Qrow + dd * 8 + sn));
        \\  }
        \\} else {
        \\  for (int dd = 0; dd < BD / 8; ++dd) Qfrag[dd] = vec<T, 2>(T(0), T(0));
        \\}
        \\float2 Ofrag[BD / 8];
        \\for (int i = 0; i < BD / 8; ++i) Ofrag[i] = float2(0.0f);
        \\float max_score = -3.0e38f;
        \\float sum_score = 0.0f;
        \\
        \\for (int u0 = 0; u0 < U_t; u0 += SB) {
        \\  const int nb_step = metal::min(SB, U_t - u0);
        \\  const int rows_k = nb_step * RATIO;
        \\
        \\  if (u0 > 0) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int i = tix; i < BK * (BD / 8); i += NT) {
        \\    const int r = i >> 5;
        \\    const int c8 = i & 31;
        \\    uint4 w = uint4(0);
        \\    if (r < rows_k) {
        \\      const int bi = (RATIO == 4) ? (r >> 2) : (r / RATIO);
        \\      const int in_blk = (RATIO == 4) ? (r & 3) : (r - bi * RATIO);
        \\      const int pos = ublk[u0 + bi] * RATIO + in_blk;
        \\      if ((uint)pos < (uint)kL) {
        \\#ifdef QSA_SLAB
        \\        const int pb = pblk[u0 + bi];
        \\        if (pb >= 0 && (uint(pb) >> 4) < uint(n_slabs)) {
        \\          const ulong bbase = ulong(uint(pb) >> 4) * ulong(page_bytes) + ulong(uint(pb) & 0xFu) * ulong(blk_bytes);
        \\          const ulong ridx = ulong(hk * RATIO + in_blk);
        \\#if QSA_PACKED
        \\          const device uint32_t* kq_p = (const device uint32_t*)(slab + bbase + ulong(off_kq) + ridx * q_row_bytes);
        \\          const device T* ks_p = (const device T*)(slab + bbase + ulong(off_ks) + ridx * s_row_bytes);
        \\          const device T* kb_p = (const device T*)(slab + bbase + ulong(off_kb) + ridx * s_row_bytes);
        \\          w = sushi_qsa_unpack8<T>(kq_p, ks_p, kb_p, c8, BITS, GS);
        \\#else
        \\          const device T* kp = (const device T*)(slab + bbase + ulong(off_kq) + ridx * ulong(BD * 2));
        \\          w = *((const device uint4*)kp + c8);
        \\#endif
        \\        }
        \\#elif QSA_PACKED
        \\        w = sushi_qsa_unpack8<T>(Kp + (long)pos * k_strides[2], Kscp + (long)pos * ksc_strides[2], Kbip + (long)pos * kbi_strides[2], c8, BITS, GS);
        \\#else
        \\        w = *((const device uint4*)(Kp + (long)pos * k_strides[2]) + c8);
        \\#endif
        \\      }
        \\    }
        \\    *((threadgroup uint4*)(KVs + r * BD) + (c8 ^ (r & 7))) = w;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\
        \\  uint kt_active = 0u;
        \\  for (int kt = 0; kt < KT; ++kt) {
        \\    const int b_lo = (kt * 8) / RATIO;
        \\    const int b_hi = (kt * 8 + 7) / RATIO;
        \\    uint8_t m_kt = 0;
        \\    for (int bi = b_lo; bi <= b_hi; ++bi) {
        \\      if (bi < nb_step) m_kt |= umask[u0 + bi];
        \\    }
        \\    if (metal::simd_any((m_kt & q_bit) != 0)) kt_active |= (1u << kt);
        \\  }
        \\
        \\  float2 Sfrag[KT];
        \\  if (kt_active == 0xFu) {
        \\    Sfrag[0] = float2(0.0f);
        \\    Sfrag[1] = float2(0.0f);
        \\    Sfrag[2] = float2(0.0f);
        \\    Sfrag[3] = float2(0.0f);
        \\    const threadgroup T* k0 = KVs + sn * BD + sm;
        \\    const threadgroup T* k1 = KVs + (sn + 1) * BD + sm;
        \\    const int kswz0 = sn & 7;
        \\    const int kswz1 = (sn + 1) & 7;
        \\    for (int dd = 0; dd < BD / 8; ++dd) {
        \\      const float2 qf = float2(float(Qfrag[dd].x), float(Qfrag[dd].y));
        \\      const int d0 = (dd ^ kswz0) << 3;
        \\      const int d1 = (dd ^ kswz1) << 3;
        \\      sushi_mma(Sfrag[0], qf, float2(float(k0[d0]),            float(k1[d1])));
        \\      sushi_mma(Sfrag[1], qf, float2(float(k0[8 * BD + d0]),  float(k1[8 * BD + d1])));
        \\      sushi_mma(Sfrag[2], qf, float2(float(k0[16 * BD + d0]), float(k1[16 * BD + d1])));
        \\      sushi_mma(Sfrag[3], qf, float2(float(k0[24 * BD + d0]), float(k1[24 * BD + d1])));
        \\    }
        \\    for (int kt = 0; kt < KT; ++kt) {
        \\      const int col0 = kt * 8 + sn;
        \\      const int col1 = col0 + 1;
        \\      const int bi0 = (RATIO == 4) ? (col0 >> 2) : (col0 / RATIO);
        \\      const int bi1 = (RATIO == 4) ? (col1 >> 2) : (col1 / RATIO);
        \\      const int ib0 = (RATIO == 4) ? (col0 & 3) : (col0 - bi0 * RATIO);
        \\      const int ib1 = (RATIO == 4) ? (col1 & 3) : (col1 - bi1 * RATIO);
        \\      const bool ok0 = (col0 < rows_k) && (bi0 < nb_step) && ((umask[u0 + bi0] & q_bit) != 0) && ((ublk[u0 + bi0] * RATIO + ib0) <= q_pos);
        \\      const bool ok1 = (col1 < rows_k) && (bi1 < nb_step) && ((umask[u0 + bi1] & q_bit) != 0) && ((ublk[u0 + bi1] * RATIO + ib1) <= q_pos);
        \\      Sfrag[kt] = float2(ok0 ? (Sfrag[kt].x * scale_log2e) : -INFINITY, ok1 ? (Sfrag[kt].y * scale_log2e) : -INFINITY);
        \\    }
        \\  } else if (kt_active != 0u) {
        \\    for (int kt = 0; kt < KT; ++kt) Sfrag[kt] = float2(0.0f);
        \\    const threadgroup T* k0 = KVs + sn * BD + sm;
        \\    const threadgroup T* k1 = KVs + (sn + 1) * BD + sm;
        \\    const int kswz0 = sn & 7;
        \\    const int kswz1 = (sn + 1) & 7;
        \\    for (int dd = 0; dd < BD / 8; ++dd) {
        \\      const float2 qf = float2(float(Qfrag[dd].x), float(Qfrag[dd].y));
        \\      const int d0 = (dd ^ kswz0) << 3;
        \\      const int d1 = (dd ^ kswz1) << 3;
        \\      if (kt_active & 1u) sushi_mma(Sfrag[0], qf, float2(float(k0[d0]),            float(k1[d1])));
        \\      if (kt_active & 2u) sushi_mma(Sfrag[1], qf, float2(float(k0[8 * BD + d0]),  float(k1[8 * BD + d1])));
        \\      if (kt_active & 4u) sushi_mma(Sfrag[2], qf, float2(float(k0[16 * BD + d0]), float(k1[16 * BD + d1])));
        \\      if (kt_active & 8u) sushi_mma(Sfrag[3], qf, float2(float(k0[24 * BD + d0]), float(k1[24 * BD + d1])));
        \\    }
        \\    for (int kt = 0; kt < KT; ++kt) {
        \\      if ((kt_active & (1u << kt)) == 0u) {
        \\        Sfrag[kt] = float2(-INFINITY);
        \\        continue;
        \\      }
        \\      const int col0 = kt * 8 + sn;
        \\      const int col1 = col0 + 1;
        \\      const int bi0 = (RATIO == 4) ? (col0 >> 2) : (col0 / RATIO);
        \\      const int bi1 = (RATIO == 4) ? (col1 >> 2) : (col1 / RATIO);
        \\      const int ib0 = (RATIO == 4) ? (col0 & 3) : (col0 - bi0 * RATIO);
        \\      const int ib1 = (RATIO == 4) ? (col1 & 3) : (col1 - bi1 * RATIO);
        \\      const bool ok0 = (col0 < rows_k) && (bi0 < nb_step) && ((umask[u0 + bi0] & q_bit) != 0) && ((ublk[u0 + bi0] * RATIO + ib0) <= q_pos);
        \\      const bool ok1 = (col1 < rows_k) && (bi1 < nb_step) && ((umask[u0 + bi1] & q_bit) != 0) && ((ublk[u0 + bi1] * RATIO + ib1) <= q_pos);
        \\      Sfrag[kt] = float2(ok0 ? (Sfrag[kt].x * scale_log2e) : -INFINITY, ok1 ? (Sfrag[kt].y * scale_log2e) : -INFINITY);
        \\    }
        \\  }
        \\
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int i = tix; i < BK * (BD / 8); i += NT) {
        \\    const int r = i >> 5;
        \\    const int c8 = i & 31;
        \\    uint4 w = uint4(0);
        \\    if (r < rows_k) {
        \\      const int bi = (RATIO == 4) ? (r >> 2) : (r / RATIO);
        \\      const int in_blk = (RATIO == 4) ? (r & 3) : (r - bi * RATIO);
        \\      const int pos = ublk[u0 + bi] * RATIO + in_blk;
        \\      if ((uint)pos < (uint)kL) {
        \\#ifdef QSA_SLAB
        \\        const int pb = pblk[u0 + bi];
        \\        if (pb >= 0 && (uint(pb) >> 4) < uint(n_slabs)) {
        \\          const ulong bbase = ulong(uint(pb) >> 4) * ulong(page_bytes) + ulong(uint(pb) & 0xFu) * ulong(blk_bytes);
        \\          const ulong ridx = ulong(hk * RATIO + in_blk);
        \\#if QSA_PACKED
        \\          const device uint32_t* vq_p = (const device uint32_t*)(slab + bbase + ulong(off_vq) + ridx * q_row_bytes);
        \\          const device T* vs_p = (const device T*)(slab + bbase + ulong(off_vs) + ridx * s_row_bytes);
        \\          const device T* vb_p = (const device T*)(slab + bbase + ulong(off_vb) + ridx * s_row_bytes);
        \\          w = sushi_qsa_unpack8<T>(vq_p, vs_p, vb_p, c8, BITS, GS);
        \\#else
        \\          const device T* vp = (const device T*)(slab + bbase + ulong(off_vq) + ridx * ulong(BD * 2));
        \\          w = *((const device uint4*)vp + c8);
        \\#endif
        \\        }
        \\#elif QSA_PACKED
        \\        w = sushi_qsa_unpack8<T>(Vp + (long)pos * v_strides[2], Vscp + (long)pos * vsc_strides[2], Vbip + (long)pos * vbi_strides[2], c8, BITS, GS);
        \\#else
        \\        w = *((const device uint4*)(Vp + (long)pos * v_strides[2]) + c8);
        \\#endif
        \\      }
        \\    }
        \\    *((threadgroup uint4*)(KVs + r * BD) + (c8 ^ (r & 7))) = w;
        \\  }
        \\
        \\  if (kt_active == 0xFu) {
        \\    float new_max = metal::max(max_score, sushi_row_max(Sfrag[0]));
        \\    new_max = metal::max(new_max, sushi_row_max(Sfrag[1]));
        \\    new_max = metal::max(new_max, sushi_row_max(Sfrag[2]));
        \\    new_max = metal::max(new_max, sushi_row_max(Sfrag[3]));
        \\    Sfrag[0] = metal::exp2(Sfrag[0] - new_max);
        \\    Sfrag[1] = metal::exp2(Sfrag[1] - new_max);
        \\    Sfrag[2] = metal::exp2(Sfrag[2] - new_max);
        \\    Sfrag[3] = metal::exp2(Sfrag[3] - new_max);
        \\    const float factor = metal::exp2(max_score - new_max);
        \\    max_score = new_max;
        \\    const float rowsum = sushi_row_sum(Sfrag[0]) + sushi_row_sum(Sfrag[1])
        \\        + sushi_row_sum(Sfrag[2]) + sushi_row_sum(Sfrag[3]);
        \\    sum_score = sum_score * factor + rowsum;
        \\    for (int i = 0; i < BD / 8; ++i) Ofrag[i] *= factor;
        \\  } else if (kt_active != 0u) {
        \\    float new_max = max_score;
        \\    for (int kt = 0; kt < KT; ++kt) {
        \\      if ((kt_active & (1u << kt)) != 0u) new_max = metal::max(new_max, sushi_row_max(Sfrag[kt]));
        \\    }
        \\    float rowsum = 0.0f;
        \\    for (int kt = 0; kt < KT; ++kt) {
        \\      if ((kt_active & (1u << kt)) != 0u) {
        \\        Sfrag[kt] = metal::exp2(Sfrag[kt] - new_max);
        \\        rowsum += sushi_row_sum(Sfrag[kt]);
        \\      }
        \\    }
        \\    const float factor = metal::exp2(max_score - new_max);
        \\    max_score = new_max;
        \\    sum_score = sum_score * factor + rowsum;
        \\    for (int i = 0; i < BD / 8; ++i) Ofrag[i] *= factor;
        \\  }
        \\
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (kt_active == 0xFu) {
        \\    for (int kt = 0; kt < KT; ++kt) {
        \\      const float2 sf = Sfrag[kt];
        \\      const threadgroup T* vr = KVs + kt * 8 * BD + int(sm) * BD + int(sn);
        \\      const int vr_swz = int(sm) & 7;
        \\      for (int id = 0; id < BD / 8; ++id) {
        \\        const vec<T, 2> vp = *((const threadgroup vec<T, 2>*)(vr + ((id ^ vr_swz) << 3)));
        \\        sushi_mma(Ofrag[id], sf, float2(float(vp.x), float(vp.y)));
        \\      }
        \\    }
        \\  } else if (kt_active != 0u) {
        \\    for (int kt = 0; kt < KT; ++kt) {
        \\      if ((kt_active & (1u << kt)) == 0u) continue;
        \\      const float2 sf = Sfrag[kt];
        \\      const threadgroup T* vr = KVs + kt * 8 * BD + int(sm) * BD + int(sn);
        \\      const int vr_swz = int(sm) & 7;
        \\      for (int id = 0; id < BD / 8; ++id) {
        \\        const vec<T, 2> vp = *((const threadgroup vec<T, 2>*)(vr + ((id ^ vr_swz) << 3)));
        \\        sushi_mma(Ofrag[id], sf, float2(float(vp.x), float(vp.y)));
        \\      }
        \\    }
        \\  }
        \\}
        \\
        \\if (row_ok) {
        \\  const float inv = (sum_score > 0.0f) ? (1.0f / sum_score) : 0.0f;
        \\  device T* Optr = out + (((long)bb * Hq + (hk * gqa + local_h)) * (long)qL + (long)(q_base + local_q)) * BD + sn;
        \\  for (int id = 0; id < BD / 8; ++id) {
        \\    Optr[id * 8] = T(Ofrag[id].x * inv);
        \\    Optr[id * 8 + 1] = T(Ofrag[id].y * inv);
        \\  }
        \\}
    ;
    pub const QSA_PACKED_HEADER = "#define QSA_PACKED 1\n" ++ KV_UNPACK_HEADER ++
        \\template <typename T>
        \\inline uint4 sushi_qsa_unpack8(const device uint32_t* wq, const device T* sc, const device T* bi, int c8, int bits, int gs) {
        \\  const int g = (gs == 64) ? (c8 >> 3) : ((c8 * 8) / gs);
        \\  const float sj = float(sc[g]);
        \\  const float bj = float(bi[g]);
        \\  if (bits == 8) {
        \\    const uint2 w = *((const device uint2*)(wq + c8 * 2));
        \\    const vec<T, 2> p0(T(float((w.x) & 0xFFu) * sj + bj), T(float((w.x >> 8) & 0xFFu) * sj + bj));
        \\    const vec<T, 2> p1(T(float((w.x >> 16) & 0xFFu) * sj + bj), T(float((w.x >> 24) & 0xFFu) * sj + bj));
        \\    const vec<T, 2> p2(T(float((w.y) & 0xFFu) * sj + bj), T(float((w.y >> 8) & 0xFFu) * sj + bj));
        \\    const vec<T, 2> p3(T(float((w.y >> 16) & 0xFFu) * sj + bj), T(float((w.y >> 24) & 0xFFu) * sj + bj));
        \\    return uint4(as_type<uint>(p0), as_type<uint>(p1), as_type<uint>(p2), as_type<uint>(p3));
        \\  } else if (bits == 4) {
        \\    const uint w = wq[c8];
        \\    const vec<T, 2> p0(T(float((w) & 0xFu) * sj + bj), T(float((w >> 4) & 0xFu) * sj + bj));
        \\    const vec<T, 2> p1(T(float((w >> 8) & 0xFu) * sj + bj), T(float((w >> 12) & 0xFu) * sj + bj));
        \\    const vec<T, 2> p2(T(float((w >> 16) & 0xFu) * sj + bj), T(float((w >> 20) & 0xFu) * sj + bj));
        \\    const vec<T, 2> p3(T(float((w >> 24) & 0xFu) * sj + bj), T(float((w >> 28) & 0xFu) * sj + bj));
        \\    return uint4(as_type<uint>(p0), as_type<uint>(p1), as_type<uint>(p2), as_type<uint>(p3));
        \\  }
        \\  uint4 out = uint4(0);
        \\  thread T* ev = (thread T*)&out;
        \\  if (bits == 2)      sushi_kv_unpack8<T, 2>(wq, c8, sj, bj, ev);
        \\  else if (bits == 3) sushi_kv_unpack8<T, 3>(wq, c8, sj, bj, ev);
        \\  else if (bits == 6) sushi_kv_unpack8<T, 6>(wq, c8, sj, bj, ev);
        \\  return out;
        \\}
        \\
    ;
    pub const QSA_SLAB_HEADER = "#define QSA_SLAB 1\n";
    pub const SLAB_APPEND_BF16_SOURCE =
        \\const int d = int(thread_position_in_grid.x);
        \\const int r = int(thread_position_in_grid.y);
        \\const int hk = int(thread_position_in_grid.z);
        \\const int pos0 = meta[0];
        \\const int first_blk = meta[1];
        \\const int page_bytes = meta[2];
        \\const int blk_bytes = meta[3];
        \\const int off_kq = meta[4];
        \\const int n_slabs = meta[5];
        \\const int ratio = meta[6];
        \\const int off_vq = meta[7];
        \\const int T = meta[8];
        \\const int D = meta[9];
        \\const int Hk = meta[10];
        \\if (d >= D || r >= T || hk >= Hk) return;
        \\const int pos = pos0 + r;
        \\const int blk_id = pos / ratio;
        \\const int in_blk = pos - blk_id * ratio;
        \\const int pb = tail_phys[blk_id - first_blk];
        \\if (pb < 0 || (uint(pb) >> 4) >= uint(n_slabs)) return;
        \\const ulong bbase = ulong(uint(pb) >> 4) * ulong(page_bytes) + ulong(uint(pb) & 0xFu) * ulong(blk_bytes);
        \\const ulong ridx = ulong(hk * ratio + in_blk);
        \\const ulong k_off = (ulong)hk * (ulong)k_strides[1] + (ulong)r * (ulong)k_strides[2] + (ulong)d;
        \\const ulong v_off = (ulong)hk * (ulong)v_strides[1] + (ulong)r * (ulong)v_strides[2] + (ulong)d;
        \\device bfloat16_t* kd = (device bfloat16_t*)(slab + bbase + ulong(off_kq) + ridx * ulong(D * 2));
        \\device bfloat16_t* vd = (device bfloat16_t*)(slab + bbase + ulong(off_vq) + ridx * ulong(D * 2));
        \\kd[d] = k[k_off];
        \\vd[d] = v[v_off];
    ;
    pub const SLAB_APPEND_QFUSED_SOURCE =
        \\const uint tid = thread_position_in_grid.x;
        \\const int r = int(thread_position_in_grid.y);
        \\const int hk = int(thread_position_in_grid.z);
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint g_global = tid >> 5;
        \\const int pos0 = meta[0];
        \\const int first_blk = meta[1];
        \\const int page_bytes = meta[2];
        \\const int blk_bytes = meta[3];
        \\const int off_kq = meta[4], off_ks = meta[5], off_kb = meta[6];
        \\const int off_vq = meta[7], off_vs = meta[8], off_vb = meta[9];
        \\const int n_slabs = meta[10];
        \\const int ratio = meta[11];
        \\const int T = meta[12];
        \\const int Hk = meta[13];
        \\const int D = meta[14];
        \\const int bits = meta[15];
        \\const uint n_groups = uint(D >> 6);
        \\if (g_global >= 2u * n_groups || r >= T || hk >= Hk) return;
        \\const int pos = pos0 + r;
        \\const int blk_id = pos / ratio;
        \\const int in_blk = pos - blk_id * ratio;
        \\const int pb = tail_phys[blk_id - first_blk];
        \\if (pb < 0 || (uint(pb) >> 4) >= uint(n_slabs)) return;
        \\const bool is_v = g_global >= n_groups;
        \\const uint g = is_v ? (g_global - n_groups) : g_global;
        \\const size_t src_base = is_v
        \\    ? (size_t(hk) * size_t(v_strides[1]) + size_t(r) * size_t(v_strides[2]))
        \\    : (size_t(hk) * size_t(k_strides[1]) + size_t(r) * size_t(k_strides[2]));
        \\const device bfloat16_t* src_row = (is_v ? v : k) + src_base;
        \\constexpr float eps = 1e-7f;
        \\const float n_bins = float((1 << bits) - 1);
        \\const size_t in_off = size_t(g) * 64u + size_t(lane) * 2u;
        \\float w0 = float(src_row[in_off]);
        \\float w1 = float(src_row[in_off + 1u]);
        \\float w_min = simd_min(min(w0, w1));
        \\float w_max = simd_max(max(max(w0, w1), 0.0f));
        \\float scale = max((w_max - w_min) / n_bins, eps);
        \\bool side = abs(w_min) > abs(w_max);
        \\scale = side ? scale : -scale;
        \\float edge = side ? w_min : w_max;
        \\float q0 = round(edge / scale);
        \\bool at_zero = q0 == 0.0f;
        \\scale = at_zero ? scale : edge / q0;
        \\float bias = at_zero ? 0.0f : edge;
        \\const ulong bbase = ulong(uint(pb) >> 4) * ulong(page_bytes) + ulong(uint(pb) & 0xFu) * ulong(blk_bytes);
        \\const ulong ridx = ulong(hk * ratio + in_blk);
        \\if (lane == 0u) {
        \\  const int off_s = is_v ? off_vs : off_ks;
        \\  const int off_b = is_v ? off_vb : off_kb;
        \\  device bfloat16_t* sd = (device bfloat16_t*)(slab + bbase + ulong(off_s) + ridx * ulong(n_groups * 2u));
        \\  device bfloat16_t* bd = (device bfloat16_t*)(slab + bbase + ulong(off_b) + ridx * ulong(n_groups * 2u));
        \\  sd[g] = bfloat16_t(scale);
        \\  bd[g] = bfloat16_t(bias);
        \\}
        \\uint8_t qv0 = uint8_t(min(round((w0 - bias) / scale), n_bins));
        \\uint8_t qv1 = uint8_t(min(round((w1 - bias) / scale), n_bins));
        \\const ulong row_words = (ulong(D) * ulong(bits)) >> 5;
        \\const ulong g_words = (64ul * ulong(bits)) >> 5;
        \\const int off_q = is_v ? off_vq : off_kq;
        \\device uint32_t* qd = (device uint32_t*)(slab + bbase + ulong(off_q) + ridx * row_words * 4ul) + ulong(g) * g_words;
        \\if (bits == 8) {
        \\  uint32_t h0 = uint32_t(qv0) | (uint32_t(qv1) << 8);
        \\  uint32_t h1 = simd_shuffle_down(h0, 1);
        \\  if ((lane & 1u) == 0u) qd[lane >> 1] = h0 | (h1 << 16);
        \\} else {
        \\  uint32_t b0 = uint32_t(qv0) | (uint32_t(qv1) << 4);
        \\  uint32_t h0 = b0 | (simd_shuffle_down(b0, 1) << 8);
        \\  uint32_t h1 = simd_shuffle_down(h0, 2);
        \\  if ((lane & 3u) == 0u) qd[lane >> 2] = h0 | (h1 << 16);
        \\}
    ;
    pub const SLAB_APPEND_Q_SOURCE =
        \\const int w = int(thread_position_in_grid.x);
        \\const int r = int(thread_position_in_grid.y);
        \\const int hk = int(thread_position_in_grid.z);
        \\const int pos0 = meta[0];
        \\const int first_blk = meta[1];
        \\const int page_bytes = meta[2];
        \\const int blk_bytes = meta[3];
        \\const int off_kq = meta[4], off_ks = meta[5], off_kb = meta[6];
        \\const int off_vq = meta[7], off_vs = meta[8], off_vb = meta[9];
        \\const int n_slabs = meta[10];
        \\const int ratio = meta[11];
        \\const int T = meta[12];
        \\const int Hk = meta[13];
        \\const int W = meta[14];
        \\const int G = meta[15];
        \\if (w >= W || r >= T || hk >= Hk) return;
        \\const int pos = pos0 + r;
        \\const int blk_id = pos / ratio;
        \\const int in_blk = pos - blk_id * ratio;
        \\const int pb = tail_phys[blk_id - first_blk];
        \\if (pb < 0 || (uint(pb) >> 4) >= uint(n_slabs)) return;
        \\const ulong bbase = ulong(uint(pb) >> 4) * ulong(page_bytes) + ulong(uint(pb) & 0xFu) * ulong(blk_bytes);
        \\const ulong ridx = ulong(hk * ratio + in_blk);
        \\const ulong row_id = (ulong)hk * (ulong)T + (ulong)r;
        \\device uint32_t* kqd = (device uint32_t*)(slab + bbase + ulong(off_kq) + ridx * ulong(W * 4));
        \\device uint32_t* vqd = (device uint32_t*)(slab + bbase + ulong(off_vq) + ridx * ulong(W * 4));
        \\kqd[w] = kq[row_id * (ulong)W + (ulong)w];
        \\vqd[w] = vq[row_id * (ulong)W + (ulong)w];
        \\if (w < G) {
        \\  device bfloat16_t* ksd = (device bfloat16_t*)(slab + bbase + ulong(off_ks) + ridx * ulong(G * 2));
        \\  device bfloat16_t* kbd = (device bfloat16_t*)(slab + bbase + ulong(off_kb) + ridx * ulong(G * 2));
        \\  device bfloat16_t* vsd = (device bfloat16_t*)(slab + bbase + ulong(off_vs) + ridx * ulong(G * 2));
        \\  device bfloat16_t* vbd = (device bfloat16_t*)(slab + bbase + ulong(off_vb) + ridx * ulong(G * 2));
        \\  const ulong sg_off = row_id * (ulong)G + (ulong)w;
        \\  ksd[w] = ks[sg_off];
        \\  kbd[w] = kb[sg_off];
        \\  vsd[w] = vs[sg_off];
        \\  vbd[w] = vb[sg_off];
        \\}
    ;
    pub const SLAB_LUT_REMAP_SOURCE =
        \\const int col = int(thread_position_in_grid.x);
        \\const int row = int(thread_position_in_grid.y);
        \\const int rows = meta[0];
        \\const int cols = meta[1];
        \\const int kL = meta[2];
        \\const int ratio = meta[3];
        \\const int bps = meta[4];
        \\const int lut_stride = meta[5];
        \\const int is_tiled = meta[6];
        \\if (col >= cols || row >= rows) return;
        \\const int max_valid_blk = (kL + ratio - 1) / ratio;
        \\const int out_idx = row * cols + col;
        \\if (is_tiled == 0) {
        \\  const int p = (kL - rows) + row;
        \\  const int complete = (p + 1) / ratio;
        \\  const int valid_cnt = metal::min(complete, cols);
        \\  if (col < valid_cnt) {
        \\    const int b = blocks[size_t(row) * size_t(blocks_strides[1]) + size_t(col) * size_t(blocks_strides[2])];
        \\    if (b >= 0 && b < max_valid_blk) {
        \\      const int pg = b / bps;
        \\      const int sub = b - pg * bps;
        \\      const int slab = (pg < lut_stride) ? page_lut[pg] : -1;
        \\      phys_out[out_idx] = (slab >= 0) ? ((slab << 4) | sub) : -1;
        \\    } else {
        \\      phys_out[out_idx] = -1;
        \\    }
        \\  } else {
        \\    phys_out[out_idx] = -1;
        \\  }
        \\  if (col == 0) {
        \\    const int ntail = (p + 1) - complete * ratio;
        \\    if (ntail > 0 && complete < max_valid_blk) {
        \\      const int pg = complete / bps;
        \\      const int sub = complete - pg * bps;
        \\      const int slab = (pg < lut_stride) ? page_lut[pg] : -1;
        \\      tail_out[row] = (slab >= 0) ? ((slab << 4) | sub) : -1;
        \\    } else {
        \\      tail_out[row] = -1;
        \\    }
        \\  }
        \\} else {
        \\  const int b = blocks[size_t(row) * size_t(blocks_strides[1]) + size_t(col) * size_t(blocks_strides[2])];
        \\  if (b >= 0 && b < max_valid_blk) {
        \\    const int pg = b / bps;
        \\    const int sub = b - pg * bps;
        \\    const int slab = (pg < lut_stride) ? page_lut[pg] : -1;
        \\    phys_out[out_idx] = (slab >= 0) ? ((slab << 4) | sub) : -1;
        \\  } else {
        \\    phys_out[out_idx] = -1;
        \\  }
        \\  if (col == 0) tail_out[row] = -1;
        \\}
    ;
};

// ── src/qwen4/qwen4_qsa_select.zig ──
pub const qsel = struct {
    pub const QSA_SELECT_KERNEL_HEADER =
        \\// Monotone f32 -> uint32: ascending order preserved, NaN above every
        \\// number, -0.0 and +0.0 the SAME key (torch compares them equal, and a
        \\// relu sum can produce either).
        \\inline uint sushi_qsa_ord(float v) {
        \\  if (metal::isnan(v)) { return 0xFFFFFFFFu; }
        \\  if (v == 0.0f) { return 0x80000000u; }
        \\  uint u = as_type<uint>(v);
        \\  return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
        \\}
        \\
        \\inline float4 sushi_qsa_load4(const device float* p) { return *(const device float4*)p; }
        \\inline float4 sushi_qsa_load4(const constant float* p) { return *(const constant float4*)p; }
        \\
        \\// One element's run-length histogram push (shared by scalar, float4, and indirect walks).
        \\inline void sushi_qsa_hist_push(
        \\    uint u, uint fixed, uint hi_b, uint pref, uint shift, uint nbins,
        \\    thread uint& last_d, thread uint& run, threadgroup metal::atomic_uint* hist) {
        \\  if (fixed != 0u && (u >> hi_b) != pref) return;
        \\  const uint d = (u >> shift) & (nbins - 1u);
        \\  if (d == last_d) {
        \\    run += 1u;
        \\  } else {
        \\    if (run != 0u) metal::atomic_fetch_add_explicit(&hist[last_d], run, metal::memory_order_relaxed);
        \\    last_d = d;
        \\    run = 1u;
        \\  }
        \\}
        \\
    ;
    pub const QSA_SELECT_SHARED =
        \\const uint TGN   = (uint)TGS;
        \\constexpr uint SIMDW = 32u;
        \\const uint NSIMD = TGN / SIMDW;
        \\const uint NLEV  = (DIGITS == 8) ? 4u : 3u;
        \\const uint KTOP  = (uint)K;
        \\constexpr int  SENTINEL = 2147483647;
        \\#ifndef SUSHI_METALLIB
        \\static_assert(NSIMD <= SIMDW);
        \\#endif
        \\
        \\#ifdef SUSHI_METALLIB
        \\threadgroup metal::atomic_uint hist8[256];
        \\threadgroup metal::atomic_uint hist11[2048];
        \\threadgroup metal::atomic_uint* hist = (DIGITS == 8) ? hist8 : hist11;
        \\threadgroup uint sgs[64];
        \\#else
        \\constexpr uint BINS = (DIGITS == 8) ? 256u : 2048u;
        \\threadgroup metal::atomic_uint hist[BINS];
        \\threadgroup uint sgs[2u * NSIMD];
        \\#endif
        \\threadgroup uint sh[4];
        \\
        \\const uint row  = threadgroup_position_in_grid.y;
        \\const uint tid  = thread_position_in_threadgroup.x;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg   = simdgroup_index_in_threadgroup;
        \\
    ;
    pub const QSA_SELECT_RADIX_BODY =
        \\uint pref = 0u;
        \\uint fixed = 0u;
        \\uint need = KTOP;
        \\uint T = 0u;
        \\uint need_eq = 0u;
        \\
        \\for (uint lv = 0u; lv < NLEV; ++lv) {
        \\  const uint width = (DIGITS == 8) ? 8u : ((lv == 2u) ? 10u : 11u);
        \\  const uint nbins = 1u << width;
        \\  const uint shift = 32u - fixed - width;
        \\  const uint hi_b  = (fixed == 0u) ? 31u : (32u - fixed);
        \\
        \\  for (uint b = tid; b < nbins; b += TGN) metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
        \\  if (tid == 0u) { sh[0] = 0u; sh[1] = 0u; sh[2] = 0u; }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\
        \\  uint last_d = 0xFFFFFFFFu;
        \\  uint run = 0u;
        \\#if SEL_CONTIG
        \\  // Vectorized float4 walk over contiguous scores (4x fewer load ops; exact alignment handling).
        \\  const ulong row_el0 = (ulong)row * (ulong)nb;
        \\  const uint rem0 = (uint)((4ul - ((row_el0 + SEL_LO) & 3ul)) & 3ul);
        \\  const uint vec_lo = metal::min(SEL_LO + rem0, SEL_HI);
        \\  const uint vec_hi = vec_lo + ((SEL_HI - vec_lo) & ~3u);
        \\  if (SEL_LO + tid < vec_lo) {
        \\    sushi_qsa_hist_push(sushi_qsa_ord(sc[SEL_LO + tid]), fixed, hi_b, pref, shift, nbins, last_d, run, hist);
        \\  }
        \\  const auto sc4_base = scores + row_el0 + vec_lo;
        \\  const uint nvec = (vec_hi - vec_lo) >> 2;
        \\  for (uint v = tid; v < nvec; v += TGN) {
        \\    const float4 fv = sushi_qsa_load4(sc4_base + (ulong)v * 4ul);
        \\    const float arr[4] = { fv.x, fv.y, fv.z, fv.w };
        \\    #pragma unroll
        \\    for (int e = 0; e < 4; ++e) {
        \\      sushi_qsa_hist_push(sushi_qsa_ord(arr[e]), fixed, hi_b, pref, shift, nbins, last_d, run, hist);
        \\    }
        \\  }
        \\  if (vec_hi + tid < SEL_HI) {
        \\    sushi_qsa_hist_push(sushi_qsa_ord(sc[vec_hi + tid]), fixed, hi_b, pref, shift, nbins, last_d, run, hist);
        \\  }
        \\#else
        \\  for (uint base = SEL_LO; base < SEL_HI; base += TGN) {
        \\    const uint i = base + tid;
        \\    uint u = 0u;
        \\    int out_idx = SENTINEL;
        \\    uint ok = 0u;
        \\    SEL_LOAD(i, u, out_idx, ok)
        \\    if (ok != 0u) {
        \\      sushi_qsa_hist_push(u, fixed, hi_b, pref, shift, nbins, last_d, run, hist);
        \\    }
        \\  }
        \\#endif
        \\  if (run != 0u) metal::atomic_fetch_add_explicit(&hist[last_d], run, metal::memory_order_relaxed);
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\
        \\  if (sg == 0u) {
        \\    const uint chunk = nbins / SIMDW;
        \\    const uint base  = nbins - (lane + 1u) * chunk;
        \\    uint tot = 0u;
        \\    for (uint j = 0u; j < chunk; ++j) tot += metal::atomic_load_explicit(&hist[base + j], metal::memory_order_relaxed);
        \\    const uint pre = metal::simd_prefix_exclusive_sum(tot);
        \\    if (pre < need && need <= pre + tot) {
        \\      uint acc = pre;
        \\      for (uint jj = chunk; jj > 0u; --jj) {
        \\        const uint bidx = base + jj - 1u;
        \\        const uint c = metal::atomic_load_explicit(&hist[bidx], metal::memory_order_relaxed);
        \\        if (acc + c >= need) { sh[0] = bidx; sh[1] = acc; sh[2] = c; break; }
        \\        acc += c;
        \\      }
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  const uint d_sel   = sh[0];
        \\  const uint above_w = sh[1];
        \\  const uint cnt_d   = sh[2];
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\
        \\  need = need - above_w;
        \\  pref = (pref << width) | d_sel;
        \\  fixed += width;
        \\  if (cnt_d == need || fixed >= 32u) {
        \\    T = (fixed >= 32u) ? pref : (pref << (32u - fixed));
        \\    need_eq = need;
        \\    break;
        \\  }
        \\}
        \\
        \\for (uint base = 0u; base < KTOP; base += TGN) {
        \\  const uint i = base + tid;
        \\  if (i < KTOP) outp[i] = SENTINEL;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_device);
        \\
        \\constexpr uint EPT = SEL_CONTIG ? 4u : 1u;
        \\uint run_gt = 0u;
        \\uint run_eq = 0u;
        \\#if SEL_CONTIG
        \\const ulong c_row_el0 = (ulong)row * (ulong)nb;
        \\#endif
        \\for (uint base = SEL_LO; base < SEL_HI; base += TGN * EPT) {
        \\  const uint i0 = base + tid * EPT;
        \\  uint gmask = 0u;
        \\  uint emask = 0u;
        \\  int out_ids[EPT];
        \\#if SEL_CONTIG
        \\  if (i0 + 4u <= SEL_HI && ((c_row_el0 + i0) & 3ul) == 0ul) {
        \\    const float4 fv = sushi_qsa_load4(scores + c_row_el0 + i0);
        \\    const float arr[4] = { fv.x, fv.y, fv.z, fv.w };
        \\    #pragma unroll
        \\    for (uint e = 0u; e < 4u; ++e) {
        \\      const uint u = sushi_qsa_ord(arr[e]);
        \\      out_ids[e] = int(i0 + e);
        \\      if (u > T) gmask |= (1u << e);
        \\      else if (u == T) emask |= (1u << e);
        \\    }
        \\  } else {
        \\    #pragma unroll
        \\    for (uint e = 0u; e < 4u; ++e) {
        \\      out_ids[e] = int(i0 + e);
        \\      if (i0 + e < SEL_HI) {
        \\        const uint u = sushi_qsa_ord(sc[i0 + e]);
        \\        if (u > T) gmask |= (1u << e);
        \\        else if (u == T) emask |= (1u << e);
        \\      }
        \\    }
        \\  }
        \\#else
        \\  {
        \\    uint u = 0u;
        \\    int out_idx = SENTINEL;
        \\    uint ok = 0u;
        \\    SEL_LOAD(i0, u, out_idx, ok)
        \\    out_ids[0] = out_idx;
        \\    if (ok != 0u) {
        \\      if (u > T) gmask = 1u;
        \\      else if (u == T) emask = 1u;
        \\    }
        \\  }
        \\#endif
        \\  const uint gtf = metal::popcount(gmask);
        \\  const uint ec  = metal::popcount(emask);
        \\  const uint pg = metal::simd_prefix_exclusive_sum(gtf);
        \\  const uint pe = metal::simd_prefix_exclusive_sum(ec);
        \\  const uint sg_g = metal::simd_sum(gtf);
        \\  const uint sg_e = metal::simd_sum(ec);
        \\  if (lane == 0u) { sgs[sg] = sg_g; sgs[NSIMD + sg] = sg_e; }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  uint off_g = 0u, off_e = 0u, tot_g = 0u, tot_e = 0u;
        \\  {
        \\    const uint a = (lane < NSIMD) ? sgs[lane] : 0u;
        \\    const uint b = (lane < NSIMD) ? sgs[NSIMD + lane] : 0u;
        \\    const uint pa = metal::simd_prefix_exclusive_sum(a);
        \\    const uint pb = metal::simd_prefix_exclusive_sum(b);
        \\    off_g = metal::simd_shuffle(pa, sg);
        \\    off_e = metal::simd_shuffle(pb, sg);
        \\    tot_g = metal::simd_sum(a);
        \\    tot_e = metal::simd_sum(b);
        \\  }
        \\  if ((gmask | emask) != 0u) {
        \\    uint gb = run_gt + off_g + pg;
        \\    uint eb = run_eq + off_e + pe;
        \\    #pragma unroll
        \\    for (uint e = 0u; e < EPT; ++e) {
        \\      if ((gmask & (1u << e)) != 0u) {
        \\        const uint pos = gb + metal::min(eb, need_eq);
        \\        if (pos < KTOP) outp[pos] = out_ids[e];
        \\        gb += 1u;
        \\      } else if ((emask & (1u << e)) != 0u) {
        \\        if (eb < need_eq) {
        \\          const uint pos = gb + eb;
        \\          if (pos < KTOP) outp[pos] = out_ids[e];
        \\        }
        \\        eb += 1u;
        \\      }
        \\    }
        \\  }
        \\  run_gt += tot_g;
        \\  run_eq += tot_e;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (run_gt + metal::min(run_eq, need_eq) >= KTOP) break;
        \\}
    ;
    pub const QSA_SELECT_SINGLE_SETUP =
        \\const uint nb = (uint)scores_shape[2];
        \\const int  vbi = bounds[row];
        \\const uint vb  = (vbi > 0) ? (uint)vbi : 0u;
        \\const auto sc = scores + (ulong)row * (ulong)nb;
        \\device int* outp = ids + (ulong)row * (ulong)KTOP;
        \\if (vb <= KTOP) {
        \\  for (uint i = tid; i < KTOP; i += TGN) outp[i] = (i < vb) ? int(i) : SENTINEL;
        \\  return;
        \\}
        \\#define SEL_LO 0u
        \\#define SEL_HI vb
        \\#define SEL_CONTIG 1
        \\#define SEL_LOAD(i, u, out_idx, ok) { ok = 0u; out_idx = SENTINEL; if ((i) < SEL_HI) { out_idx = int(i); u = sushi_qsa_ord(sc[i]); ok = 1u; } }
        \\
    ;
    pub const QSA_SELECT_SLICE_SETUP =
        \\const uint g    = threadgroup_position_in_grid.x;
        \\const uint G    = threadgroups_per_grid.x;
        \\const uint nb = (uint)scores_shape[2];
        \\const int  vbi = bounds[row];
        \\const uint vb  = (vbi > 0) ? (uint)vbi : 0u;
        \\const uint lo  = (uint)(((ulong)g * (ulong)vb) / (ulong)G);
        \\const uint hi  = (uint)(((ulong)(g + 1u) * (ulong)vb) / (ulong)G);
        \\const uint nsl = hi - lo;
        \\const auto sc = scores + (ulong)row * (ulong)nb;
        \\device int* outp = ids + (((ulong)row * (ulong)G) + (ulong)g) * (ulong)KTOP;
        \\if (nsl <= KTOP) {
        \\  for (uint i = tid; i < KTOP; i += TGN) outp[i] = (i < nsl) ? int(lo + i) : SENTINEL;
        \\  return;
        \\}
        \\#define SEL_LO lo
        \\#define SEL_HI hi
        \\#define SEL_CONTIG 1
        \\#define SEL_LOAD(i, u, out_idx, ok) { ok = 0u; out_idx = SENTINEL; if ((i) < SEL_HI) { out_idx = int(i); u = sushi_qsa_ord(sc[i]); ok = 1u; } }
        \\
    ;
    pub const QSA_SELECT_MERGE_SETUP =
        \\const uint nb = (uint)scores_shape[2];
        \\const uint nc = (uint)local_ids_shape[2];
        \\const auto sc = scores + (ulong)row * (ulong)nb;
        \\const auto loc = local_ids + (ulong)row * (ulong)nc;
        \\device int* outp = ids + (ulong)row * (ulong)KTOP;
        \\
        \\uint nvalid = 0u;
        \\for (uint base = 0u; base < nc; base += TGN) {
        \\  const uint i = base + tid;
        \\  uint v = 0u;
        \\  if (i < nc) v = (loc[i] != SENTINEL) ? 1u : 0u;
        \\  nvalid += metal::simd_sum(v);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (lane == 0u) sgs[sg] = nvalid;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\{
        \\  const uint a = (lane < NSIMD) ? sgs[lane] : 0u;
        \\  nvalid = metal::simd_sum(a);
        \\}
        \\
        \\if (nvalid <= KTOP) {
        \\  for (uint i = tid; i < KTOP; i += TGN) outp[i] = SENTINEL;
        \\  threadgroup_barrier(metal::mem_flags::mem_device);
        \\  uint run = 0u;
        \\  for (uint base = 0u; base < nc; base += TGN) {
        \\    const uint i = base + tid;
        \\    uint gtf = 0u;
        \\    int idx = SENTINEL;
        \\    if (i < nc) {
        \\      idx = loc[i];
        \\      gtf = (idx != SENTINEL) ? 1u : 0u;
        \\    }
        \\    const uint pg = metal::simd_prefix_exclusive_sum(gtf);
        \\    const uint sg_g = metal::simd_sum(gtf);
        \\    if (lane == 0u) sgs[sg] = sg_g;
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    uint off_g = 0u, tot_g = 0u;
        \\    {
        \\      const uint a = (lane < NSIMD) ? sgs[lane] : 0u;
        \\      const uint pa = metal::simd_prefix_exclusive_sum(a);
        \\      off_g = metal::simd_shuffle(pa, sg);
        \\      tot_g = metal::simd_sum(a);
        \\    }
        \\    const uint pos = run + off_g + pg;
        \\    if (gtf != 0u && pos < KTOP) outp[pos] = idx;
        \\    run += tot_g;
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\  return;
        \\}
        \\#define SEL_LO 0u
        \\#define SEL_HI nc
        \\#define SEL_CONTIG 0
        \\#define SEL_LOAD(i, u, out_idx, ok) { ok = 0u; out_idx = SENTINEL; if ((i) < SEL_HI) { out_idx = loc[i]; if (out_idx != SENTINEL) { u = sushi_qsa_ord(sc[out_idx]); ok = 1u; } } }
        \\
    ;
    pub const QSA_SELECT_KERNEL_SOURCE = std.fmt.comptimePrint("{s}{s}{s}", .{ QSA_SELECT_SHARED, QSA_SELECT_SINGLE_SETUP, QSA_SELECT_RADIX_BODY });
    pub const QSA_SELECT_SPLIT_LOCAL_SOURCE = std.fmt.comptimePrint("{s}{s}{s}", .{ QSA_SELECT_SHARED, QSA_SELECT_SLICE_SETUP, QSA_SELECT_RADIX_BODY });
    pub const QSA_SELECT_SPLIT_MERGE_SOURCE = std.fmt.comptimePrint("{s}{s}{s}", .{ QSA_SELECT_SHARED, QSA_SELECT_MERGE_SETUP, QSA_SELECT_RADIX_BODY });
    pub const QSA_SCORE_SLAB_BLOCKS: c_int = 64;
    pub const QSA_SCORE_KERNEL_SOURCE =
        \\constexpr uint NSG = (uint)NSGVAL;
        \\constexpr uint SLAB = (uint)SLABVAL;
        \\constexpr uint USEH4 = (uint)USEH4VAL;
        \\constexpr uint KDIM = (uint)KDIMVAL;
        \\// Rows of Q a threadgroup scores: the h4 layout packs four heads a row, so 16 rows a simdgroup
        \\// there and 4 in the base layout.
        \\constexpr uint R_TG = (USEH4 != 0u) ? (NSG * 16u) : (NSG * 4u);
        \\static_assert(SLAB == 64u);
        \\
        \\// Cooperative multi-simdgroup MPP matmul2d reading Q and POOL directly via tensor views (zero
        \\// threadgroup memory, zero barriers, zero register tile). K stays KDIM/16 ascending 16-deep
        \\// `op.run` calls to preserve exact bit-identity with the stock tf32 GEMM (`qsaScoreSheetComposed`).
        \\constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        \\    (int)R_TG, (int)SLAB, 16, false, true, true,
        \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        \\mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<NSG>> op;
        \\
        \\const uint nb   = (uint)POOL_shape[1];
        \\const uint rows = (uint)Q_shape[2];
        \\const uint rg   = threadgroup_position_in_grid.y;
        \\const uint gsh  = threadgroup_position_in_grid.x;
        \\const uint NSH  = (uint)threadgroups_per_grid.x;
        \\const uint nslab = (nb + SLAB - 1u) / SLAB;
        \\const uint qrow0 = rg * R_TG;
        \\
        \\auto tp   = metal::tensor((device bfloat*)POOL, metal::dextents<int, 2>((int)KDIM, (int)nb));
        \\auto tq0  = metal::tensor((device bfloat*)Q,    metal::dextents<int, 2>((int)KDIM, (int)rows));
        \\auto tout = metal::tensor(OUT, metal::dextents<int, 2>((int)nb, (int)rows));
        \\auto ct_c   = op.template get_destination_cooperative_tensor<decltype(tq0), decltype(tp), float>();
        \\auto ct_acc = op.template get_destination_cooperative_tensor<decltype(tq0), decltype(tp), float>();
        \\
        \\for (uint sl = gsh; sl < nslab; sl += NSH) {
        \\  const uint n0 = sl * SLAB;
        \\  const bool full_tile = (qrow0 + R_TG <= rows) && (n0 + SLAB <= nb);
        \\  #pragma unroll
        \\  for (ushort e = 0; e < ct_acc.get_capacity(); e++) ct_acc[e] = 0.0f;
        \\  #pragma unroll
        \\  for (short h = 0; h < 4; h++) {
        \\    auto tqh = metal::tensor(
        \\        (device bfloat*)(Q + (ulong)h * (ulong)rows * (ulong)KDIM),
        \\        metal::dextents<int, 2>((int)KDIM, (int)rows));
        \\    #pragma unroll
        \\    for (ushort e = 0; e < ct_c.get_capacity(); e++) ct_c[e] = 0.0f;
        \\    if (full_tile) {
        \\      #pragma unroll
        \\      for (int ks = 0; ks < (int)(KDIM / 16u); ks++) {
        \\        auto sa = tqh.template slice<16, (int)R_TG>(ks * 16, (int)qrow0);
        \\        auto sb = tp.template slice<16, (int)SLAB>(ks * 16, (int)n0);
        \\        op.run(sa, sb, ct_c);
        \\      }
        \\    } else {
        \\      #pragma unroll
        \\      for (int ks = 0; ks < (int)(KDIM / 16u); ks++) {
        \\        auto sa = tqh.slice(ks * 16, (int)qrow0);
        \\        auto sb = tp.slice(ks * 16, (int)n0);
        \\        op.run(sa, sb, ct_c);
        \\      }
        \\    }
        \\    #pragma unroll
        \\    // heads accumulate ascending in f32: mlx_sum_axis reduces a length-4 axis sequentially
        \\    for (ushort e = 0; e < ct_acc.get_capacity(); e++) {
        \\      ct_acc[e] += metal::max(ct_c[e], 0.0f);
        \\    }
        \\  }
        \\  if (full_tile) {
        \\    auto sout = tout.template slice<(int)SLAB, (int)R_TG>((int)n0, (int)qrow0);
        \\    ct_acc.store(sout);
        \\  } else {
        \\    auto sout = tout.slice((int)n0, (int)qrow0);
        \\    ct_acc.store(sout);
        \\  }
        \\}
        \\
    ;
    pub const QSA_SCORE_SIMD_KERNEL_HEADER =
        \\#include <metal_simdgroup_matrix>
        \\
        \\inline short2 sushi_qsa_score_simd_coord(ushort lane) {
        \\  const short qid = short(lane / 4u);
        \\  const short fm = (qid & 4) + ((short(lane) / 2) % 4);
        \\  const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
        \\  return short2(fn, fm);
        \\}
        \\inline float2 sushi_qsa_score_simd_bf16_f2(uint w) {
        \\  return float2(as_type<float>(w << 16u), as_type<float>(w & 0xFFFF0000u));
        \\}
        \\inline void sushi_qsa_score_simd_mma(thread float2 &d, float2 a, float2 b) {
        \\  metal::simdgroup_float8x8 D, A, B, C;
        \\  A.thread_elements()[0] = a.x;
        \\  A.thread_elements()[1] = a.y;
        \\  B.thread_elements()[0] = b.x;
        \\  B.thread_elements()[1] = b.y;
        \\  C.thread_elements()[0] = d.x;
        \\  C.thread_elements()[1] = d.y;
        \\  metal::simdgroup_multiply_accumulate(D, A, B, C);
        \\  d.x = D.thread_elements()[0];
        \\  d.y = D.thread_elements()[1];
        \\}
        \\inline float sushi_qsa_score_simd_dot4(uint2 qw, float2 k0, float2 k1) {
        \\  const float2 a0 = sushi_qsa_score_simd_bf16_f2(qw.x);
        \\  const float2 a1 = sushi_qsa_score_simd_bf16_f2(qw.y);
        \\  return metal::fma(a0.x, k0.x, metal::fma(a0.y, k0.y, metal::fma(a1.x, k1.x, a1.y * k1.y)));
        \\}
        \\inline float sushi_qsa_score_simd_dot8(uint4 qw, float2 k0, float2 k1, float2 k2, float2 k3) {
        \\  const float2 a0 = sushi_qsa_score_simd_bf16_f2(qw.x);
        \\  const float2 a1 = sushi_qsa_score_simd_bf16_f2(qw.y);
        \\  const float2 a2 = sushi_qsa_score_simd_bf16_f2(qw.z);
        \\  const float2 a3 = sushi_qsa_score_simd_bf16_f2(qw.w);
        \\  return metal::fma(a0.x, k0.x, metal::fma(a0.y, k0.y,
        \\         metal::fma(a1.x, k1.x, metal::fma(a1.y, k1.y,
        \\         metal::fma(a2.x, k2.x, metal::fma(a2.y, k2.y,
        \\         metal::fma(a3.x, k3.x, a3.y * k3.y)))))));
        \\}
        \\inline void sushi_qsa_score_simd_stage16(
        \\    threadgroup ushort* ktile,
        \\    const device bfloat* k_src,
        \\    uint c16,
        \\    uint n_local,
        \\    bool key_ok) {
        \\  if (key_ok) {
        \\    const device uint4* src = (const device uint4*)k_src;
        \\    const uint4 v0 = src[0];
        \\    const uint4 v1 = src[1];
        \\    ktile[(c16 + 0u) * 72u + n_local] = ushort(v0.x & 0xFFFFu);
        \\    ktile[(c16 + 1u) * 72u + n_local] = ushort(v0.x >> 16u);
        \\    ktile[(c16 + 2u) * 72u + n_local] = ushort(v0.y & 0xFFFFu);
        \\    ktile[(c16 + 3u) * 72u + n_local] = ushort(v0.y >> 16u);
        \\    ktile[(c16 + 4u) * 72u + n_local] = ushort(v0.z & 0xFFFFu);
        \\    ktile[(c16 + 5u) * 72u + n_local] = ushort(v0.z >> 16u);
        \\    ktile[(c16 + 6u) * 72u + n_local] = ushort(v0.w & 0xFFFFu);
        \\    ktile[(c16 + 7u) * 72u + n_local] = ushort(v0.w >> 16u);
        \\    ktile[(c16 + 8u) * 72u + n_local] = ushort(v1.x & 0xFFFFu);
        \\    ktile[(c16 + 9u) * 72u + n_local] = ushort(v1.x >> 16u);
        \\    ktile[(c16 + 10u) * 72u + n_local] = ushort(v1.y & 0xFFFFu);
        \\    ktile[(c16 + 11u) * 72u + n_local] = ushort(v1.y >> 16u);
        \\    ktile[(c16 + 12u) * 72u + n_local] = ushort(v1.z & 0xFFFFu);
        \\    ktile[(c16 + 13u) * 72u + n_local] = ushort(v1.z >> 16u);
        \\    ktile[(c16 + 14u) * 72u + n_local] = ushort(v1.w & 0xFFFFu);
        \\    ktile[(c16 + 15u) * 72u + n_local] = ushort(v1.w >> 16u);
        \\  } else {
        \\    #pragma clang loop unroll(full)
        \\    for (uint j = 0u; j < 16u; ++j) ktile[(c16 + j) * 72u + n_local] = 0u;
        \\  }
        \\}
        \\
    ;
    pub const QSA_SCORE_SIMD_KERNEL_SOURCE =
        \\alignas(16) threadgroup ushort ktile[64u * 72u];
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint sg = tid / 32u;
        \\const uint lane = tid % 32u;
        \\const uint nb = (uint)POOL_shape[1];
        \\const uint rows = (uint)Q_shape[2];
        \\const uint nh = (uint)NHVAL;
        \\const uint kdim = (uint)KDIMVAL;
        \\
        \\if (ARM == 0) {
        \\  const uint n = threadgroup_position_in_grid.x * 4u + sg;
        \\  if (n >= nb) return;
        \\  if (KDIMVAL == 128) {
        \\    const uint2 kw = *(const device uint2*)(POOL + (ulong)n * 128ul + (ulong)(lane * 4u));
        \\    const float2 k0 = sushi_qsa_score_simd_bf16_f2(kw.x);
        \\    const float2 k1 = sushi_qsa_score_simd_bf16_f2(kw.y);
        \\    const ulong hstep = (ulong)rows * 128ul;
        \\    for (uint r = 0u; r < rows; ++r) {
        \\      float score = 0.0f;
        \\      if (NHVAL == 4) {
        \\        const ulong base0 = (ulong)r * 128ul + (ulong)(lane * 4u);
        \\        const float p0 = sushi_qsa_score_simd_dot4(*(const device uint2*)(Q + base0), k0, k1);
        \\        const float p1 = sushi_qsa_score_simd_dot4(*(const device uint2*)(Q + base0 + hstep), k0, k1);
        \\        const float p2 = sushi_qsa_score_simd_dot4(*(const device uint2*)(Q + base0 + 2ul * hstep), k0, k1);
        \\        const float p3 = sushi_qsa_score_simd_dot4(*(const device uint2*)(Q + base0 + 3ul * hstep), k0, k1);
        \\        score = metal::max(metal::simd_sum(p0), 0.0f);
        \\        score += metal::max(metal::simd_sum(p1), 0.0f);
        \\        score += metal::max(metal::simd_sum(p2), 0.0f);
        \\        score += metal::max(metal::simd_sum(p3), 0.0f);
        \\      } else {
        \\        for (uint h = 0u; h < nh; ++h) {
        \\          const uint2 qw = *(const device uint2*)(Q + ((ulong)h * (ulong)rows + (ulong)r) * 128ul + (ulong)(lane * 4u));
        \\          score += metal::max(metal::simd_sum(sushi_qsa_score_simd_dot4(qw, k0, k1)), 0.0f);
        \\        }
        \\      }
        \\      if (lane == 0u) OUT[(ulong)r * (ulong)nb + (ulong)n] = score;
        \\    }
        \\  } else {
        \\    const uint4 kw = *(const device uint4*)(POOL + (ulong)n * 256ul + (ulong)(lane * 8u));
        \\    const float2 k0 = sushi_qsa_score_simd_bf16_f2(kw.x);
        \\    const float2 k1 = sushi_qsa_score_simd_bf16_f2(kw.y);
        \\    const float2 k2 = sushi_qsa_score_simd_bf16_f2(kw.z);
        \\    const float2 k3 = sushi_qsa_score_simd_bf16_f2(kw.w);
        \\    const ulong hstep = (ulong)rows * 256ul;
        \\    for (uint r = 0u; r < rows; ++r) {
        \\      float score = 0.0f;
        \\      if (NHVAL == 4) {
        \\        const ulong base0 = (ulong)r * 256ul + (ulong)(lane * 8u);
        \\        const float p0 = sushi_qsa_score_simd_dot8(*(const device uint4*)(Q + base0), k0, k1, k2, k3);
        \\        const float p1 = sushi_qsa_score_simd_dot8(*(const device uint4*)(Q + base0 + hstep), k0, k1, k2, k3);
        \\        const float p2 = sushi_qsa_score_simd_dot8(*(const device uint4*)(Q + base0 + 2ul * hstep), k0, k1, k2, k3);
        \\        const float p3 = sushi_qsa_score_simd_dot8(*(const device uint4*)(Q + base0 + 3ul * hstep), k0, k1, k2, k3);
        \\        score = metal::max(metal::simd_sum(p0), 0.0f);
        \\        score += metal::max(metal::simd_sum(p1), 0.0f);
        \\        score += metal::max(metal::simd_sum(p2), 0.0f);
        \\        score += metal::max(metal::simd_sum(p3), 0.0f);
        \\      } else {
        \\        for (uint h = 0u; h < nh; ++h) {
        \\          const uint4 qw = *(const device uint4*)(Q + ((ulong)h * (ulong)rows + (ulong)r) * 256ul + (ulong)(lane * 8u));
        \\          score += metal::max(metal::simd_sum(sushi_qsa_score_simd_dot8(qw, k0, k1, k2, k3)), 0.0f);
        \\        }
        \\      }
        \\      if (lane == 0u) OUT[(ulong)r * (ulong)nb + (ulong)n] = score;
        \\    }
        \\  }
        \\  return;
        \\}
        \\
        \\const uint ng = threadgroup_position_in_grid.x;
        \\const uint rg = threadgroup_position_in_grid.y;
        \\const uint sg_m = sg >> 1;
        \\const uint sg_n = sg & 1u;
        \\const short2 sc = sushi_qsa_score_simd_coord(ushort(lane));
        \\const uint fn = uint(sc.x);
        \\const uint fm = uint(sc.y);
        \\const uint row = rg * 32u + sg_m * 8u + fm;
        \\const bool row_ok = (row < rows);
        \\const uint n0 = ng * 64u + sg_n * 32u;
        \\const uint n_local = tid >> 2;
        \\const uint c16 = (tid & 3u) * 16u;
        \\const uint key_idx = ng * 64u + n_local;
        \\const bool key_ok = (key_idx < nb);
        \\const device bfloat* k_base = key_ok ? (POOL + (ulong)key_idx * (ulong)kdim + (ulong)c16) : POOL;
        \\
        \\if (NHVAL == 4) {
        \\  float2 acc[4][4];
        \\  #pragma clang loop unroll(full)
        \\  for (uint h = 0u; h < 4u; ++h) {
        \\    #pragma clang loop unroll(full)
        \\    for (uint tn = 0u; tn < 4u; ++tn) acc[h][tn] = float2(0.0f);
        \\  }
        \\  const ulong hstep = (ulong)rows * (ulong)kdim;
        \\  const device bfloat* q0 = row_ok ? (Q + (ulong)row * (ulong)kdim + (ulong)fn) : Q;
        \\  const device bfloat* q1 = row_ok ? (q0 + hstep) : Q;
        \\  const device bfloat* q2 = row_ok ? (q0 + 2ul * hstep) : Q;
        \\  const device bfloat* q3 = row_ok ? (q0 + 3ul * hstep) : Q;
        \\  for (uint k0 = 0u; k0 < kdim; k0 += 64u) {
        \\    sushi_qsa_score_simd_stage16(ktile, k_base + k0, c16, n_local, key_ok);
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    #pragma clang loop unroll(full)
        \\    for (uint kk = 0u; kk < 64u; kk += 8u) {
        \\      const uint k_row = kk + fm;
        \\      const threadgroup uint* kp = (const threadgroup uint*)(ktile + k_row * 72u + sg_n * 32u + fn);
        \\      const float2 b0 = sushi_qsa_score_simd_bf16_f2(kp[0]);
        \\      const float2 b1 = sushi_qsa_score_simd_bf16_f2(kp[4]);
        \\      const float2 b2 = sushi_qsa_score_simd_bf16_f2(kp[8]);
        \\      const float2 b3 = sushi_qsa_score_simd_bf16_f2(kp[12]);
        \\      const uint qoff = k0 + kk;
        \\      const float2 a0 = row_ok ? sushi_qsa_score_simd_bf16_f2(*(const device uint*)(q0 + qoff)) : float2(0.0f);
        \\      const float2 a1 = row_ok ? sushi_qsa_score_simd_bf16_f2(*(const device uint*)(q1 + qoff)) : float2(0.0f);
        \\      const float2 a2 = row_ok ? sushi_qsa_score_simd_bf16_f2(*(const device uint*)(q2 + qoff)) : float2(0.0f);
        \\      const float2 a3 = row_ok ? sushi_qsa_score_simd_bf16_f2(*(const device uint*)(q3 + qoff)) : float2(0.0f);
        \\      sushi_qsa_score_simd_mma(acc[0][0], a0, b0);
        \\      sushi_qsa_score_simd_mma(acc[0][1], a0, b1);
        \\      sushi_qsa_score_simd_mma(acc[0][2], a0, b2);
        \\      sushi_qsa_score_simd_mma(acc[0][3], a0, b3);
        \\      sushi_qsa_score_simd_mma(acc[1][0], a1, b0);
        \\      sushi_qsa_score_simd_mma(acc[1][1], a1, b1);
        \\      sushi_qsa_score_simd_mma(acc[1][2], a1, b2);
        \\      sushi_qsa_score_simd_mma(acc[1][3], a1, b3);
        \\      sushi_qsa_score_simd_mma(acc[2][0], a2, b0);
        \\      sushi_qsa_score_simd_mma(acc[2][1], a2, b1);
        \\      sushi_qsa_score_simd_mma(acc[2][2], a2, b2);
        \\      sushi_qsa_score_simd_mma(acc[2][3], a2, b3);
        \\      sushi_qsa_score_simd_mma(acc[3][0], a3, b0);
        \\      sushi_qsa_score_simd_mma(acc[3][1], a3, b1);
        \\      sushi_qsa_score_simd_mma(acc[3][2], a3, b2);
        \\      sushi_qsa_score_simd_mma(acc[3][3], a3, b3);
        \\    }
        \\    if (k0 + 64u < kdim) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\  if (row_ok) {
        \\    device float* dst = OUT + (ulong)row * (ulong)nb + (ulong)n0 + (ulong)fn;
        \\    #pragma clang loop unroll(full)
        \\    for (uint tn = 0u; tn < 4u; ++tn) {
        \\      float2 v = metal::max(acc[0][tn], float2(0.0f));
        \\      v += metal::max(acc[1][tn], float2(0.0f));
        \\      v += metal::max(acc[2][tn], float2(0.0f));
        \\      v += metal::max(acc[3][tn], float2(0.0f));
        \\      const uint c0 = n0 + tn * 8u + fn;
        \\      if (c0 < nb) dst[tn * 8u] = v.x;
        \\      if (c0 + 1u < nb) dst[tn * 8u + 1u] = v.y;
        \\    }
        \\  }
        \\} else {
        \\  float2 sum_acc[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
        \\  for (uint h0 = 0u; h0 < nh; h0 += 4u) {
        \\    float2 acc[4][4];
        \\    #pragma clang loop unroll(full)
        \\    for (uint h = 0u; h < 4u; ++h) {
        \\      #pragma clang loop unroll(full)
        \\      for (uint tn = 0u; tn < 4u; ++tn) acc[h][tn] = float2(0.0f);
        \\    }
        \\    for (uint k0 = 0u; k0 < kdim; k0 += 64u) {
        \\      sushi_qsa_score_simd_stage16(ktile, k_base + k0, c16, n_local, key_ok);
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      #pragma clang loop unroll(full)
        \\      for (uint kk = 0u; kk < 64u; kk += 8u) {
        \\        const uint k_row = kk + fm;
        \\        const threadgroup uint* kp = (const threadgroup uint*)(ktile + k_row * 72u + sg_n * 32u + fn);
        \\        const float2 b0 = sushi_qsa_score_simd_bf16_f2(kp[0]);
        \\        const float2 b1 = sushi_qsa_score_simd_bf16_f2(kp[4]);
        \\        const float2 b2 = sushi_qsa_score_simd_bf16_f2(kp[8]);
        \\        const float2 b3 = sushi_qsa_score_simd_bf16_f2(kp[12]);
        \\        const uint qoff = k0 + kk;
        \\        #pragma clang loop unroll(full)
        \\        for (uint h = 0u; h < 4u; ++h) {
        \\          const uint hh = h0 + h;
        \\          const bool ok = row_ok && (hh < nh);
        \\          const float2 a = ok ? sushi_qsa_score_simd_bf16_f2(*(const device uint*)(Q + ((ulong)hh * (ulong)rows + (ulong)row) * (ulong)kdim + (ulong)(qoff + fn))) : float2(0.0f);
        \\          sushi_qsa_score_simd_mma(acc[h][0], a, b0);
        \\          sushi_qsa_score_simd_mma(acc[h][1], a, b1);
        \\          sushi_qsa_score_simd_mma(acc[h][2], a, b2);
        \\          sushi_qsa_score_simd_mma(acc[h][3], a, b3);
        \\        }
        \\      }
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (uint h = 0u; h < 4u; ++h) {
        \\      if (h0 + h < nh) {
        \\        #pragma clang loop unroll(full)
        \\        for (uint tn = 0u; tn < 4u; ++tn) sum_acc[tn] += metal::max(acc[h][tn], float2(0.0f));
        \\      }
        \\    }
        \\  }
        \\  if (row_ok) {
        \\    device float* dst = OUT + (ulong)row * (ulong)nb + (ulong)n0 + (ulong)fn;
        \\    #pragma clang loop unroll(full)
        \\    for (uint tn = 0u; tn < 4u; ++tn) {
        \\      const uint c0 = n0 + tn * 8u + fn;
        \\      if (c0 < nb) dst[tn * 8u] = sum_acc[tn].x;
        \\      if (c0 + 1u < nb) dst[tn * 8u + 1u] = sum_acc[tn].y;
        \\    }
        \\  }
        \\}
        \\
    ;
    pub const QSA_POOL_ROPE_SOURCE =
        \\uint lane = thread_position_in_threadgroup.x;
        \\uint row = threadgroup_position_in_grid.y;
        \\uint blk = row % uint(nblk);
        \\ulong kbase = ulong(row) * ulong(R) * ulong(D) + ulong(lane * 4u);
        \\float xs0[4];
        \\float sumsq0 = 0.0f;
        \\for (uint j = 0; j < 4; ++j) {
        \\    float acc = 0.0f;
        \\    for (uint r = 0; r < uint(R); ++r) acc = float(kb[kbase + ulong(r) * ulong(D) + j]) + acc;
        \\    const T pooled = T(acc * inv_r);
        \\    xs0[j] = float(pooled);
        \\    sumsq0 += xs0[j] * xs0[j];
        \\}
        \\float sumsq = simd_sum(sumsq0);
        \\float xs1[4];
        \\if constexpr (D == 256) {
        \\    float sumsq1 = 0.0f;
        \\    for (uint j = 0; j < 4; ++j) {
        \\        float acc = 0.0f;
        \\        for (uint r = 0; r < uint(R); ++r) acc = float(kb[kbase + 128ul + ulong(r) * ulong(D) + j]) + acc;
        \\        const T pooled = T(acc * inv_r);
        \\        xs1[j] = float(pooled);
        \\        sumsq1 += xs1[j] * xs1[j];
        \\    }
        \\    sumsq += simd_sum(sumsq1);
        \\}
        \\float inv = metal::precise::rsqrt(sumsq / float(D) + eps);
        \\const ulong obase = ulong(row) * ulong(D);
        \\const ulong cbase = ulong(blk) * ulong(RD);
        \\for (uint j = 0; j < 4; ++j) {
        \\    const uint d0 = lane * 4u + j;
        \\    const T nv0 = norm_w[d0] * T(xs0[j] * inv);
        \\    const float nf0 = float(nv0);
        \\    if constexpr (D == 256) {
        \\        const uint d1 = 128u + d0;
        \\        const T nv1 = norm_w[d1] * T(xs1[j] * inv);
        \\        const float nf1 = float(nv1);
        \\        T o0 = nv0;
        \\        T o1 = nv1;
        \\        if (uint(RD) == 256u) {
        \\            const T a0 = T(nf0 * float(cosv[cbase + d0]));
        \\            const T b0 = T(float(T(-nf1)) * float(sinv[cbase + d0]));
        \\            o0 = T(float(a0) + float(b0));
        \\            const T a1 = T(nf1 * float(cosv[cbase + d1]));
        \\            const T b1 = T(float(T(nf0)) * float(sinv[cbase + d1]));
        \\            o1 = T(float(a1) + float(b1));
        \\        } else {
        \\            const float up = simd_shuffle_down(nf0, ushort(HALF / 4));
        \\            const float dn = simd_shuffle_up(nf0, ushort(HALF / 4));
        \\            if (d0 < uint(RD)) {
        \\                const T rot = d0 < uint(HALF) ? T(-up) : T(dn);
        \\                const T a = T(nf0 * float(cosv[cbase + d0]));
        \\                const T b = T(float(rot) * float(sinv[cbase + d0]));
        \\                o0 = T(float(a) + float(b));
        \\            }
        \\        }
        \\        out[obase + d0] = o0;
        \\        out[obase + d1] = o1;
        \\    } else {
        \\        const float up = simd_shuffle_down(nf0, ushort(HALF / 4));
        \\        const float dn = simd_shuffle_up(nf0, ushort(HALF / 4));
        \\        T o = nv0;
        \\        if (d0 < uint(RD)) {
        \\            const T rot = d0 < uint(HALF) ? T(-up) : T(dn);
        \\            const T a = T(nf0 * float(cosv[cbase + d0]));
        \\            const T b = T(float(rot) * float(sinv[cbase + d0]));
        \\            o = T(float(a) + float(b));
        \\        }
        \\        out[obase + d0] = o;
        \\    }
        \\}
    ;
    pub const IDX_Q_NORM_ROPE_SOURCE =
        \\const uint half_rd = uint(RD) / 2;
        \\uint S = uint(qk_shape[1]);
        \\uint qk_stride = uint(qk_shape[2]);
        \\uint row = threadgroup_position_in_grid.x;
        \\uint lane = thread_index_in_simdgroup;
        \\uint head = row / S;
        \\uint seq = row % S;
        \\const device T* src = qk + (size_t)seq * (size_t)qk_stride + (size_t)head * uint(HD);
        \\device T* dst = oq + (size_t)row * uint(HD);
        \\uint base = lane * 4;
        \\float acc0 = 0.0f;
        \\for (uint i = 0; i < 4; ++i) {
        \\    float v = float(src[base + i]);
        \\    acc0 += v * v;
        \\}
        \\float acc = simd_sum(acc0);
        \\if constexpr (HD == 256) {
        \\    float acc1 = 0.0f;
        \\    for (uint i = 0; i < 4; ++i) {
        \\        float v = float(src[128u + base + i]);
        \\        acc1 += v * v;
        \\    }
        \\    acc += simd_sum(acc1);
        \\}
        \\float inv = metal::precise::rsqrt(acc / float(HD) + float(eps));
        \\T nrm0[4];
        \\for (uint i = 0; i < 4; ++i) {
        \\    nrm0[i] = qw[base + i] * T(float(src[base + i]) * inv);
        \\}
        \\const device float* arow = angles + (size_t)seq * uint(RD);
        \\if constexpr (HD == 256) {
        \\    T nrm1[4];
        \\    for (uint i = 0; i < 4; ++i) {
        \\        nrm1[i] = qw[128u + base + i] * T(float(src[128u + base + i]) * inv);
        \\    }
        \\    if (uint(RD) == 256u) {
        \\        for (uint i = 0; i < 4; ++i) {
        \\            uint j = base + i;
        \\            dst[j] = T(float(nrm0[i]) * arow[j] - float(nrm1[i]) * arow[128u + j]);
        \\            dst[128u + j] = T(float(nrm0[i]) * arow[128u + j] + float(nrm1[i]) * arow[j]);
        \\        }
        \\    } else {
        \\        float partner[4];
        \\        for (uint i = 0; i < 4; ++i) {
        \\            partner[i] = simd_shuffle(float(nrm0[i]), lane ^ (half_rd / 4));
        \\        }
        \\        for (uint i = 0; i < 4; ++i) {
        \\            uint j = base + i;
        \\            T r;
        \\            if (j < half_rd) {
        \\                r = T(float(nrm0[i]) * arow[j] - partner[i] * arow[half_rd + j]);
        \\            } else if (j < uint(RD)) {
        \\                r = T(partner[i] * arow[j] + float(nrm0[i]) * arow[j - half_rd]);
        \\            } else {
        \\                r = nrm0[i];
        \\            }
        \\            dst[j] = r;
        \\            dst[128u + j] = nrm1[i];
        \\        }
        \\    }
        \\} else {
        \\    float partner[4];
        \\    for (uint i = 0; i < 4; ++i) {
        \\        partner[i] = simd_shuffle(float(nrm0[i]), lane ^ (half_rd / 4));
        \\    }
        \\    for (uint i = 0; i < 4; ++i) {
        \\        uint j = base + i;
        \\        T r;
        \\        if (j < half_rd) {
        \\            r = T(float(nrm0[i]) * arow[j] - partner[i] * arow[half_rd + j]);
        \\        } else if (j < uint(RD)) {
        \\            r = T(partner[i] * arow[j] + float(nrm0[i]) * arow[j - half_rd]);
        \\        } else {
        \\            r = nrm0[i];
        \\        }
        \\        dst[j] = r;
        \\    }
        \\}
    ;
};

// ── src/qwen4/qwen4_qsa_state.zig ──
pub const qstate = struct {
    pub const ScatterJobParams = extern struct {
        pub const metal_abi: metal_abi_mod.ParamsTag = .generated;
        width: u32 = 0,
        at: u32 = 0,
        drop: u32 = 0,
        rows: u32 = 0,
        src_slot_off: u32 = 0,
        src_row_stride: u32 = 0,
        src_head_stride: u32 = 0,
        dst_head_stride: u32 = 0,
        val_slot_stride: u32 = 0,
        val_head_stride: u32 = 0,
    };

    pub const ScatterMetaParams = extern struct {
        pub const metal_abi: metal_abi_mod.ParamsTag = .generated;
        jobs: [8]ScatterJobParams = @splat(.{}),
        val_row_stride: u32 = 0,
    };

    pub const scatter_kernel = custom.KernelSpec{
        .name = "sushi_qwen4_scatter_append",
        .inputs = &blk: {
            var ins: [18]custom.InputSlot = undefined;
            ins[0] = .{ .name = "meta", .ty = .{ .fixed = .uint32 } };
            ins[1] = .{ .name = "values", .ty = .{ .fixed = .uint16 } };
            for (0..8) |i| {
                ins[2 + i] = .{ .name = std.fmt.comptimePrint("s{d}", .{i}), .ty = .{ .fixed = .uint16 } };
                ins[10 + i] = .{ .name = std.fmt.comptimePrint("v{d}", .{i}), .ty = .{ .fixed = .uint16 } };
            }
            break :blk @as([18]custom.InputSlot, ins);
        },
        .outputs = &blk: {
            var outs: [8]custom.OutputSlot = undefined;
            for (&outs, 0..) |*o, i| o.* = .{ .name = std.fmt.comptimePrint("d{d}", .{i}), .ty = .{ .fixed = .uint16 } };
            break :blk @as([8]custom.OutputSlot, outs);
        },
        .header = metal_abi_mod.mslStruct(ScatterJobParams, "ScatterJobParams") ++
            metal_abi_mod.mslStruct(ScatterMetaParams, "ScatterMetaParams"),
        .source =
        \\uint3 g = thread_position_in_grid;
        \\uint i = g.z;
        \\const device ScatterMetaParams *mp = reinterpret_cast<const device ScatterMetaParams*>(meta);
        \\const device ScatterJobParams &m = mp->jobs[i];
        \\const device ushort *sources[] = {s0,s1,s2,s3,s4,s5,s6,s7};
        \\device ushort *keys[] = {d0,d1,d2,d3,d4,d5,d6,d7};
        \\const device ushort *vs[] = {v0,v1,v2,v3,v4,v5,v6,v7};
        \\uint col = g.x * 4;
        \\uint width = m.width, at = m.at, drop = m.drop, rows = m.rows;
        \\device ushort *dst = keys[i] + g.y*m.dst_head_stride + col;
        \\const device ushort *src = sources[i] + m.src_slot_off + g.y*m.src_head_stride + col;
        \\// Each lane owns four columns across the whole ring, including the overlap.
        \\if (drop) for (uint r=0; r<at; ++r)
        \\    *reinterpret_cast<device ushort4*>(dst+r*width) = *reinterpret_cast<const device ushort4*>(dst+(r+drop)*width);
        \\for (uint r=0; r<rows; ++r) {
        \\    *reinterpret_cast<device ushort4*>(dst+(at+r)*width) = *reinterpret_cast<const device ushort4*>(src+r*m.src_row_stride);
        \\    if (m.dst_head_stride) {
        \\        device ushort *vd = const_cast<device ushort*>(vs[i]) + g.y*m.dst_head_stride + col;
        \\        const device ushort *v = values + i*m.val_slot_stride + g.y*m.val_head_stride + col;
        \\        *reinterpret_cast<device ushort4*>(vd+(at+r)*width) = *reinterpret_cast<const device ushort4*>(v+r*mp->val_row_stride);
        \\    }
        \\}
        ,
    };
};
