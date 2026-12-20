//! Fused GatedDeltaNet decode and verify step (B=1, per-head gate, bf16 activations): the
//! prework (conv, silu, q/k norm, gate, beta) and the recurrence in ONE dispatch,
//! then the norm-gate epilogue, or folds it and rollback history into verify.
//! Each head runs over SPLIT threadgroups in the unfolded kernel; each
//! recomputes its head's prework (cheaper than a barrier between kernels) before
//! its slice of the recurrence rows. Outputs are the bf16 y and the state and capture
//! buffers (bf16 or f32, as the incoming state) of `gdnPreworkFused -> gated_delta_step[_seq]`,
//! bit for bit.
//! Port of mlx-serve `src/gdn_decode.zig` (K1 by David Dalcu; the verify-width
//! kernel and host plumbing from mlx-serve #517 by Samuel Reed); its Hadamard
//! norm-gate-rotate kernel is not ported. The verify fold adapts mlx-serve #558.
const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const trunk_mod = @import("../trunk.zig");
const ssm_cache = @import("../ssm_cache.zig");
const testing = std.testing;
const qwen4_test_support = @import("qwen4_test_support.zig");
const logicalSsmCapture = qwen4_test_support.logicalSsmCapture;
const test_support = @import("../test_support.zig");
const qsaArraysAllEqual = test_support.qsaArraysAllEqual;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;

const HEADER = @import("../trunk.zig").GDN_KERNEL_HEADER;
const nax_gate = @import("../nax_gate.zig");

/// Batch ceiling for the S=1 decode `step` (`recur`): NAX Macs scale up to
/// `MAX_BATCH_ROWS` (64); non-NAX Macs keep the measured 16-row ceiling
/// (mlx-serve #1673).
pub fn recurMaxBatch() c_int {
    return if (nax_gate.verifyQmmNaxAvailable()) @intCast(trunk_mod.MAX_BATCH_ROWS) else 16;
}

// Grid.y is the batch row (S=1 only, B=1..recurMaxBatch): every per-row
// pointer is offset by batch_idx, so each row's arithmetic is bit-identical
// to its solo B=1 dispatch (mlx-serve #1673 decode_k1.metal port).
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

// K1 over TL tokens (verify widths). Each captured step stores the state and
// carries the stored value on, as gated_delta_step_seq does, so state_seq[t]
// is the state serial decode holds after token t. state_seq[TL-1] is never
// written (the capture-tail trim).
const K1S_SETUP_PRE =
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

const K1S_SETUP_TG =
    \\alignas(16) threadgroup Stage qs[K1S_CAP][DK], ks[K1S_CAP][DK], vs[K1S_CAP][DV];
;

const K1S_SETUP_POST =
    \\uint row0 = part * RB + sg * R;
;

const K1S_STATE_LOAD =
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < R_CAP; ++j) if (j < R) {
    \\  uint base = (hv * DV + row0 + j) * DK + lane * 4;
    \\  const metal::vec<StT, 4> sv = *(const device metal::vec<StT, 4>*)(state_in + base);
    \\  st[j][0] = float(sv.x); st[j][1] = float(sv.y); st[j][2] = float(sv.z); st[j][3] = float(sv.w);
    \\}
;

const K1S_SETUP = K1S_SETUP_PRE ++ "\n" ++ K1S_SETUP_TG ++ "\n" ++ K1S_SETUP_POST;

const K1S_STEP_BODY = k1sStage(false) ++ "\n" ++ k1sRecur(false);
const K1S_FOLD_NOCAP_STAGE = k1sStage(true);
const K1S_FOLD_NOCAP_RECUR = k1sRecur(true);

// Keep the other recurrence kernels on their original load paths. Folded
// verify owns four consecutive channels per lane, with four taps per channel.
fn k1sStage(comptime wide: bool) []const u8 {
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

fn k1sRecur(comptime wide: bool) []const u8 {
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

const K1S_SEQ_CAP =
    \\#ifdef SUSHI_METALLIB
    \\constexpr int K1S_CAP = 9;
    \\#else
    \\constexpr int K1S_CAP = TL < 9 ? TL : 9;
    \\#endif
;

const K1S_STATE_STORE =
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < R_CAP; ++j) if (j < R) {
    \\  uint base = (hv * DV + row0 + j) * DK + lane * 4;
    \\  *(device metal::vec<StT, 4>*)(state_out + base) = metal::vec<StT, 4>(
    \\      static_cast<StT>(st[j][0]), static_cast<StT>(st[j][1]),
    \\      static_cast<StT>(st[j][2]), static_cast<StT>(st[j][3]));
    \\}
;

const K1S_CAP_STORE =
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

const K1S_NOCAP_STORE =
    \\      if (t + 1 < TL) {
    \\        for (int i = 0; i < 4; ++i) st[j][i] = static_cast<float>(static_cast<StT>(st[j][i]));
    \\      }
    \\    }
    \\  }
;

fn k1sSeqSource(comptime stage: []const u8, comptime inner_tail: []const u8) [:0]const u8 {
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

// The same recurrence with no per-step state buffer: each step still rounds the carried state to its stored width.
pub const K1S_NOCAP_SOURCE = k1sSeqSource("typedef T Stage;", K1S_NOCAP_STORE);

const K1S_FOLD_CONV_IN =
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

const K1S_FOLD_GATE =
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

// Single-token decode recurrence with the norm-gate epilogue folded in (SPLIT=1, one TG per head).
// NT is compile-time so `st[R][4]` sizes exactly to DV / (NT / 32) without spills.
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

/// Max plain (`S=1`) decode slots served by one `sushi_gdn_decode_fold_slots` dispatch.
/// 11 shared inputs + 2*4 per-slot state inputs + 1 shape info (`a_in_shape`) + 9 outputs = 29 / 31 Metal slots.
pub const GDN_FOLD_SLOTS_MAX: usize = 4;

/// Partition `remaining >= 2` eligible slots into chunks of `2..4` without leaving a trailing singleton.
pub fn gdnFoldSlotsChunk(remaining: usize) usize {
    return if (remaining == GDN_FOLD_SLOTS_MAX + 1) GDN_FOLD_SLOTS_MAX - 1 else @min(remaining, GDN_FOLD_SLOTS_MAX);
}

// Multi-slot counterpart to `K1_FOLD_SOURCE` (`sushi_gdn_decode_fold_slots`, B=2..4 via `grid.y`):
// each `(hv, slot_idx)` threadgroup runs bit-identical arithmetic to solo `K1_FOLD_SOURCE` while
// reading/writing each slot's own independent `conv_state`/`ssm_state` ring buffers directly in place
// (zero state concatenation copies, 4x TG occupancy per GPU core, 4x fewer Metal dispatches).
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

const K1S_SETUP_PRE_CT =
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

// Multi-token verify recurrence with norm-gate and conv_in folded, WITHOUT writing per-step state_seq.
// Partial-accept rollback replays from pre-verify state + conv_in + a/b (`replayState`).
// The packed a/b is stashed into `ab_out` in the same dispatch (see K1S_FOLD_NOCAP_AB),
// so capture needs no separate copy_into.
const K1S_FOLD_NOCAP_AB =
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

// One threadgroup owns a head. Its stored-precision y stays in shared memory
// for the norm-gate reduction; rollback also receives the convolution inputs.
// CAP ({2, 4, 9}) selects one of three disjoint threadgroup buffers (4/8/18 KiB,
// total 30.0 KiB <= 32 KiB) so Metal PSO specialization DCEs the unused buckets
// and preserves exact 4/8 KiB wave overlap while CAP and TL stay fc_int.
const K1S_FOLD_TG =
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

const SPLIT: c_int = 4;
const NT: c_int = 256; // 4 dv rows per simdgroup
pub const MAX_SEQ: c_int = 9;

pub const Geometry = struct { hk: c_int, hv: c_int, dk: c_int, dv: c_int };

/// The unprojected GDN inputs the chain's prework reads, for S tokens.
pub const Inputs = struct {
    qkv: mlx.mlx_array, // [1,S,C]
    a: mlx.mlx_array, // [1,S,Hv]
    b: mlx.mlx_array, // [1,S,Hv]
    conv_state: mlx.mlx_array, // [1,3,C]
    ssm_state: mlx.mlx_array, // [1,Hv,Dv,Dk]
    conv_w: mlx.mlx_array, // [C,4,1]
    A_log: mlx.mlx_array, // [Hv]
    dt_bias: mlx.mlx_array, // [Hv]
    q_scale: mlx.mlx_array, // 0-dim bf16
    k_scale: mlx.mlx_array, // 0-dim bf16
    gate_dtype: mlx.mlx_dtype = .bfloat16, // the decay gate's rounding: bf16 or f32
};

/// y [1,S,Hv,Dv], the next conv state [1,3,C] and the final state [1,Hv,Dv,Dk];
/// `state_seq` [S,1,Hv,Dv,Dk] (row S-1 unwritten) at verify widths only.
pub const Recur = struct {
    y: mlx.mlx_array,
    conv_state: mlx.mlx_array,
    ssm_state: mlx.mlx_array,
    state_seq: mlx.mlx_array = .{ .ctx = null },

    pub fn deinit(self: Recur) void {
        inline for (.{ self.y, self.conv_state, self.ssm_state, self.state_seq }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
    }
};

var k1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var k1s_kernel: ?mlx.mlx_fast_metal_kernel = null;
var k1s_nocap_kernel: ?mlx.mlx_fast_metal_kernel = null;
const Widths = struct { g: Geometry, state: mlx.mlx_dtype, gate: mlx.mlx_dtype, a_log: mlx.mlx_dtype };
var cfg_key: ?Widths = null;
/// Index = token count; 1 is the decode kernel's, 2..MAX_SEQ the verify kernel's; [1] holds the uncaptured ones.
var cfgs: [2][MAX_SEQ + 1]?mlx.mlx_fast_metal_kernel_config = @splat(@splat(null));
/// Decode (t_len == 1) configs by batch row B, index = B (B=1 uses cfgs[1][1]).
var cfgs_decode: [trunk_mod.MAX_BATCH_ROWS + 1]?mlx.mlx_fast_metal_kernel_config = @splat(null);

fn makeKernel(name: [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const ins = [_][*:0]const u8{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale" };
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, HEADER, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn buildConfig(g: Geometry, t_len: c_int, state: mlx.mlx_dtype, gate: mlx.mlx_dtype, capture: bool, batch: c_int) !mlx.mlx_fast_metal_kernel_config {
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, t_len, g.hv, g.dv }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, 3, c }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, g.hv, g.dv, g.dk }, 4, state));
    if (capture and t_len > 1) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ t_len, 1, g.hv, g.dv, g.dk }, 5, state));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g.hv * SPLIT * NT, batch, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, NT, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", state));
    inline for (.{ .{ "GATE_F32", @as(c_int, @intFromBool(gate == .float32)) }, .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "NT", NT }, .{ "SPLIT", SPLIT } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    if (t_len > 1) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TL", t_len));
    return cfg;
}

fn shapeIs(a: mlx.mlx_array, want: []const c_int) bool {
    return std.mem.eql(c_int, mlx.getShape(a), want);
}

fn isStateWidth(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float32;
}

fn inputsFit(g: Geometry, t_len: c_int, in: Inputs) bool {
    return inputsFitBatch(g, 1, t_len, in);
}

fn inputsFitBatch(g: Geometry, batch: c_int, t_len: c_int, in: Inputs) bool {
    if (t_len < 1 or t_len > MAX_SEQ or batch < 1) return false;
    // Batched rows are S=1 decode only; verify widths stay B=1.
    if (batch > 1 and (t_len != 1 or batch > recurMaxBatch())) return false;
    if (g.dk != 128 or g.dv != 128 or g.hk < 1 or @rem(g.hv, g.hk) != 0) return false;
    for ([_]mlx.mlx_array{ in.qkv, in.a, in.b, in.conv_state, in.conv_w, in.dt_bias, in.q_scale, in.k_scale }) |arr|
        if (mlx.mlx_array_dtype(arr) != .bfloat16) return false;
    if (!isStateWidth(mlx.mlx_array_dtype(in.ssm_state)) or !isStateWidth(in.gate_dtype)) return false;
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const ab_split = shapeIs(in.a, &.{ batch, t_len, g.hv }) and shapeIs(in.b, &.{ batch, t_len, g.hv });
    const ab_packed = shapeIs(in.a, &.{ batch, t_len, 2 * g.hv }) and shapeIs(in.b, &.{ batch, t_len, 2 * g.hv });
    if (!shapeIs(in.qkv, &.{ batch, t_len, c }) or (!ab_split and !ab_packed) or
        !shapeIs(in.conv_state, &.{ batch, 3, c }) or !shapeIs(in.ssm_state, &.{ batch, g.hv, g.dv, g.dk }) or
        mlx.mlx_array_size(in.conv_w) != @as(usize, @intCast(c * 4)) or mlx.getShape(in.conv_w)[0] != c) return false;

    return mlx.mlx_array_size(in.A_log) == @as(usize, @intCast(g.hv)) and
        mlx.mlx_array_size(in.dt_bias) == @as(usize, @intCast(g.hv)) and
        mlx.mlx_array_size(in.q_scale) == 1 and mlx.mlx_array_size(in.k_scale) == 1;
}

/// Optional pre-allocated sole Cooler ring buffers for direct `kernelApplyInPlace` output writes.
/// Any non-null field receives that output directly (zero arena ask, zero `copy_into`); null
/// fields allocate fresh engine arena buffers. Callers guarantee each non-null buffer is sole,
/// flat `[>= elems, 1]`, row-contiguous, matches the output dtype, and does not alias any input.
pub const DirectDsts = struct {
    conv_out: ?mlx.mlx_array = null,
    ssm_out: ?mlx.mlx_array = null,
    conv_in: ?mlx.mlx_array = null,
    state_seq: ?mlx.mlx_array = null,
    /// Packed a/b stash for `stepFoldNocapInto` only: receives `inputs.a` (`[1, t_len, 2*hv]`)
    /// verbatim in the same dispatch, so spec-replay capture needs no separate copy_into.
    ab_out: ?mlx.mlx_array = null,

    pub fn any(self: DirectDsts) bool {
        return self.conv_out != null or self.ssm_out != null or self.conv_in != null or self.state_seq != null or self.ab_out != null;
    }
};

/// Returns a zero-copy reshaped view of the first `prod(shape)` elements of flat `[>= n, 1]` ring owner `owner`.
pub fn viewFixed(owner: mlx.mlx_array, shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var n: usize = 1;
    for (shape) |d| {
        if (d < 0) return error.TensorShape;
        n = std.math.mul(usize, n, @intCast(d)) catch return error.TensorShape;
    }
    const osh = mlx.getShape(owner);
    if (osh.len != 2 or osh[1] != 1 or osh[0] < 0 or n > @as(usize, @intCast(osh[0]))) return error.TensorShape;
    const head = blk: {
        var h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(h);
        try mlx.check(mlx.mlx_slice(&h, owner, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(n), 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        break :blk h;
    };
    if (shape.len == 2 and shape[1] == 1) return head;
    defer _ = mlx.mlx_array_free(head);
    var view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_reshape(&view, head, shape.ptr, shape.len, s));
    return view;
}

fn viewOrTake(dst_owner: ?mlx.mlx_array, tmp: *mlx.mlx_array, shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    if (dst_owner) |owner| return viewFixed(owner, shape, s);
    const taken = tmp.*;
    tmp.* = .{ .ctx = null };
    return taken;
}

/// Prework + recurrence over `t_len` tokens (1 = decode, 2..MAX_SEQ = verify). `capture` adds the
/// per-step states at verify widths; without it only the final state is stored. Null outside the
/// kernels' geometry, off bf16 activations (the chain's prework and norm-gate serve no other) and for
/// a state or gate that is neither bf16 nor f32.
pub fn step(g: Geometry, t_len: c_int, in: Inputs, capture: bool, s: mlx.mlx_stream) !?Recur {
    return stepInto(g, t_len, in, capture, .{}, s);
}

/// `step` writing any non-null `dsts` directly into sole Cooler ring owners via `kernelApplyInPlace`.
pub fn stepInto(g: Geometry, t_len: c_int, in: Inputs, capture: bool, dsts: DirectDsts, s: mlx.mlx_stream) !?Recur {
    const batch: c_int = if (mlx.getShape(in.qkv).len >= 1) mlx.getShape(in.qkv)[0] else 1;
    if (!mlx.streamIsGpu(s) or !inputsFitBatch(g, batch, t_len, in)) return null;
    // Batched decode rows take the plain fast-kernel apply (no ring direct writes).
    const dsts_eff = if (batch > 1) DirectDsts{} else dsts;
    // Either verify can be rebuilt at a shorter accepted count: from its per-step states or from a Replay.
    if (t_len > 1) try makeReplayAhead(g, t_len, in, s);

    const seq = t_len > 1 and capture;
    const kernel = if (t_len > 1)
        if (capture)
            k1s_kernel orelse blk: {
                k1s_kernel = try makeKernel("sushi_gdn_decode_recur_seq", &.{ "y", "conv_out", "state_out", "state_seq" }, K1S_SOURCE);
                break :blk k1s_kernel.?;
            }
        else
            k1s_nocap_kernel orelse blk: {
                k1s_nocap_kernel = try makeKernel("sushi_gdn_decode_recur_seq_nocap", &.{ "y", "conv_out", "state_out" }, K1S_NOCAP_SOURCE);
                break :blk k1s_nocap_kernel.?;
            }
    else
        k1_kernel orelse blk: {
            k1_kernel = try makeKernel("sushi_gdn_decode_recur", &.{ "y", "conv_out", "state_out" }, K1_SOURCE);
            break :blk k1_kernel.?;
        };
    const widths = Widths{ .g = g, .state = mlx.mlx_array_dtype(in.ssm_state), .gate = in.gate_dtype, .a_log = mlx.mlx_array_dtype(in.A_log) };
    if (cfg_key == null or !std.meta.eql(cfg_key.?, widths)) {
        for (&cfgs) |*row| for (row) |*slot| if (slot.*) |cf| {
            _ = mlx.mlx_fast_metal_kernel_config_free(cf);
            slot.* = null;
        };
        for (&cfgs_decode) |*slot| if (slot.*) |cf| {
            _ = mlx.mlx_fast_metal_kernel_config_free(cf);
            slot.* = null;
        };
        cfg_key = widths;
    }
    const idx: usize = @intCast(t_len);
    const arm: usize = @intFromBool(!capture);
    const cfg_ptr: *?mlx.mlx_fast_metal_kernel_config = blk: {
        if (t_len == 1 and batch > 1) {
            const bi: usize = @intCast(batch);
            break :blk &cfgs_decode[bi];
        }
        break :blk &cfgs[arm][idx];
    };
    if (cfg_ptr.* == null) cfg_ptr.* = try buildConfig(g, t_len, widths.state, widths.gate, capture, batch);
    const the_cfg = cfg_ptr.*.?;

    // Batched rows must be contiguous for the kernel's row-major indexing.
    var qkv_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qkv_c);
    var a_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_c);
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    var cs_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cs_c);
    var ss_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ss_c);
    if (batch > 1) {
        try mlx.check(mlx.mlx_contiguous(&qkv_c, in.qkv, false, s));
        try mlx.check(mlx.mlx_contiguous(&a_c, in.a, false, s));
        try mlx.check(mlx.mlx_contiguous(&b_c, in.b, false, s));
        try mlx.check(mlx.mlx_contiguous(&cs_c, in.conv_state, false, s));
        try mlx.check(mlx.mlx_contiguous(&ss_c, in.ssm_state, false, s));
    }
    const ins = [_]mlx.mlx_array{ if (batch > 1) qkv_c else in.qkv, if (batch > 1) a_c else in.a, if (batch > 1) b_c else in.b, if (batch > 1) cs_c else in.conv_state, if (batch > 1) ss_c else in.ssm_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale };
    const v = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(v);
    const direct_seq = if (seq) dsts_eff.state_seq else null;
    if ((dsts_eff.conv_out != null or dsts_eff.ssm_out != null or direct_seq != null) and mlx.engine.isStream(s)) {
        const c = 2 * g.hk * g.dk + g.hv * g.dv;
        var y_arr = mlx.mlx_array_new();
        errdefer if (y_arr.ctx != null) {
            _ = mlx.mlx_array_free(y_arr);
        };
        try mlx.check(mlx.engine.freshArray(&y_arr, &[_]c_int{ 1, t_len, g.hv, g.dv }, .bfloat16));
        var conv_tmp = mlx.mlx_array{ .ctx = null };
        defer if (conv_tmp.ctx != null) {
            _ = mlx.mlx_array_free(conv_tmp);
        };
        if (dsts.conv_out == null) {
            conv_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&conv_tmp, &[_]c_int{ 1, 3, c }, .bfloat16));
        }
        var ssm_tmp = mlx.mlx_array{ .ctx = null };
        defer if (ssm_tmp.ctx != null) {
            _ = mlx.mlx_array_free(ssm_tmp);
        };
        if (dsts.ssm_out == null) {
            ssm_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&ssm_tmp, &[_]c_int{ 1, g.hv, g.dv, g.dk }, widths.state));
        }
        var seq_tmp = mlx.mlx_array{ .ctx = null };
        defer if (seq_tmp.ctx != null) {
            _ = mlx.mlx_array_free(seq_tmp);
        };
        if (seq and direct_seq == null) {
            seq_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&seq_tmp, &[_]c_int{ t_len, 1, g.hv, g.dv, g.dk }, widths.state));
        }
        const out_buf = [_]mlx.mlx_array{ y_arr, dsts_eff.conv_out orelse conv_tmp, dsts_eff.ssm_out orelse ssm_tmp, direct_seq orelse seq_tmp };
        const n_out: usize = if (seq) 4 else 3;
        if (mlx.kernelApplyInPlace(kernel, v, the_cfg, s, out_buf[0..n_out])) |rc| {
            try mlx.check(rc);
            var out = Recur{ .y = y_arr, .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null } };
            y_arr = .{ .ctx = null };
            errdefer out.deinit();
            out.conv_state = try viewOrTake(dsts.conv_out, &conv_tmp, &[_]c_int{ 1, 3, c }, s);
            out.ssm_state = try viewOrTake(dsts.ssm_out, &ssm_tmp, &[_]c_int{ 1, g.hv, g.dv, g.dk }, s);
            if (seq) out.state_seq = try viewOrTake(direct_seq, &seq_tmp, &[_]c_int{ t_len, 1, g.hv, g.dv, g.dk }, s);
            return out;
        }
        _ = mlx.mlx_array_free(y_arr);
        y_arr = .{ .ctx = null };
    }
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, kernel, v, the_cfg, s));
    var out = Recur{ .y = mlx.mlx_array_new(), .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new() };
    if (seq) out.state_seq = mlx.mlx_array_new();
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.y, o, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_state, o, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.ssm_state, o, 2));
    if (seq) try mlx.check(mlx.mlx_vector_array_get(&out.state_seq, o, 3));
    return out;
}

var replay_ahead: [MAX_SEQ + 1]bool = @splat(false);
var replay_ahead_key: ?Widths = null;

/// A partial accept replays a verify's first rows without capture (`replayState`), at counts the warm's mostly accepted
/// rounds may never take: before the seal, on the engine, a captured verify also runs that kernel at each count up to
/// its own, so a request compiles none.
fn makeReplayAhead(g: Geometry, t_len: c_int, in: Inputs, s: mlx.mlx_stream) anyerror!void {
    if (mlx.engine.sealed() or !mlx.engine.isStream(s) or @import("../tensor/core.zig").dryOn()) return;
    const widths = Widths{ .g = g, .state = mlx.mlx_array_dtype(in.ssm_state), .gate = in.gate_dtype, .a_log = mlx.mlx_array_dtype(in.A_log) };
    if (replay_ahead_key == null or !std.meta.eql(replay_ahead_key.?, widths)) {
        replay_ahead = @splat(false);
        replay_ahead_key = widths;
    }
    const ab_packed = mlx.getShape(in.a)[2] == 2 * g.hv;
    var rows: c_int = 1;
    while (rows <= t_len) : (rows += 1) {
        const i: usize = @intCast(rows);
        if (replay_ahead[i]) continue;
        replay_ahead[i] = true;
        const qkv = try rowsOf(in.qkv, 0, rows, s);
        defer _ = mlx.mlx_array_free(qkv);
        const a = try rowsOf(in.a, 0, rows, s);
        defer _ = mlx.mlx_array_free(a);
        const b = if (ab_packed) a else try rowsOf(in.b, 0, rows, s);
        defer if (!ab_packed) {
            _ = mlx.mlx_array_free(b);
        };
        var sub = in;
        sub.qkv = qkv;
        sub.a = a;
        sub.b = b;
        var r = (try step(g, rows, sub, false, s)) orelse continue;
        r.deinit();
    }
}

/// What a verify that stored only its final state keeps so a partial accept can rebuild the state
/// after any accepted prefix: the pre-verify state, the gate inputs and the layer's constants.
pub const Replay = struct {
    pre_state: mlx.mlx_array = .{ .ctx = null },
    a: mlx.mlx_array = .{ .ctx = null },
    b: mlx.mlx_array = .{ .ctx = null },
    conv_w: mlx.mlx_array = .{ .ctx = null },
    A_log: mlx.mlx_array = .{ .ctx = null },
    dt_bias: mlx.mlx_array = .{ .ctx = null },
    q_scale: mlx.mlx_array = .{ .ctx = null },
    k_scale: mlx.mlx_array = .{ .ctx = null },
    geo: Geometry = .{ .hk = 0, .hv = 0, .dk = 0, .dv = 0 },
    gate_dtype: mlx.mlx_dtype = .bfloat16,

    pub fn held(self: Replay) bool {
        return self.pre_state.ctx != null;
    }

    pub fn deinit(self: *Replay) void {
        inline for (.{ "pre_state", "a", "b", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale" }) |name| {
            if (@field(self, name).ctx != null) _ = mlx.mlx_array_free(@field(self, name));
        }
        self.* = .{};
    }

    /// Takes `pre_state`; shares the other arrays.
    pub fn hold(self: *Replay, pre_state: mlx.mlx_array, geo: Geometry, in: Inputs) !void {
        self.deinit();
        errdefer self.deinit();
        self.pre_state = pre_state;
        inline for (.{ "a", "b", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale" }) |name| {
            @field(self, name) = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&@field(self, name), @field(in, name)));
        }
        self.geo = geo;
        self.gate_dtype = in.gate_dtype;
    }
};

fn rowsOf(arr: mlx.mlx_array, from: c_int, to: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const shape = mlx.getShape(arr);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, arr, &[_]c_int{ 0, from, 0 }, 3, &[_]c_int{ shape[0], to, shape[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    return out;
}

/// The state serial decode holds after the first `rows` verify rows. `conv_input` is the verify's
/// convolution input [1, 3 + R, C].
pub fn replayState(rep: Replay, conv_input: mlx.mlx_array, rows: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const res = try replayStateInto(rep, conv_input, rows, .{}, s);
    if (res.conv_state.ctx != null) _ = mlx.mlx_array_free(res.conv_state);
    return res.ssm_state;
}

/// Like `replayState`, optionally writing the replayed `ssm_state` and `conv_state` directly into
/// caller-provided sole Cooler fixed-ring buffers (`dsts`) to avoid post-replay `copy_into` passes.
pub fn replayStateInto(rep: Replay, conv_input: mlx.mlx_array, rows: c_int, dsts: ssm_cache.ReplayDirectDsts, s: mlx.mlx_stream) !ssm_cache.ReplayIntoResult {
    // Bounds-check `rows` against `conv_input` ([1, 3 + T, C]) and gate tensors ([1, T, ...])
    // before slicing (`proof/ssm-gdn/SsmRollback.lean`: `replay_exact`, `verify_bounds`).
    const ci_sh = mlx.getShape(conv_input);
    const a_sh = mlx.getShape(rep.a);
    if (rows < 1 or ci_sh.len != 3 or a_sh.len != 3) return error.GdnReplayOutOfBounds;
    if (ci_sh[1] < 3 + rows or a_sh[1] < rows) return error.GdnReplayOutOfBounds;
    const ab_packed = a_sh[2] == 2 * rep.geo.hv;
    if (!ab_packed) {
        const b_sh = mlx.getShape(rep.b);
        if (b_sh.len != 3 or b_sh[1] < rows) return error.GdnReplayOutOfBounds;
    }
    // Slot by slot behind the defer: a literal of `try`s owns nothing until its last one returns.
    var parts: [4]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (parts) |p| if (p.ctx != null) {
        _ = mlx.mlx_array_free(p);
    };
    parts[0] = try rowsOf(conv_input, 0, 3, s);
    parts[1] = try rowsOf(conv_input, 3, 3 + rows, s);
    parts[2] = try rowsOf(rep.a, 0, rows, s);
    if (!ab_packed) parts[3] = try rowsOf(rep.b, 0, rows, s);
    const in = Inputs{
        .qkv = parts[1],
        .a = parts[2],
        .b = if (ab_packed) parts[2] else parts[3],
        .conv_state = parts[0],
        .ssm_state = rep.pre_state,
        .conv_w = rep.conv_w,
        .A_log = rep.A_log,
        .dt_bias = rep.dt_bias,
        .q_scale = rep.q_scale,
        .k_scale = rep.k_scale,
        .gate_dtype = rep.gate_dtype,
    };
    var r = (try stepInto(rep.geo, rows, in, false, .{
        .conv_out = dsts.conv_out,
        .ssm_out = dsts.ssm_out,
    }, s)) orelse return error.GdnReplayUnavailable;
    defer r.deinit();
    const direct_ssm = if (dsts.ssm_out) |d|
        mlx.engine.isOurs(r.ssm_state) and mlx.engine.isOurs(d) and mlx.engine.storeKey(r.ssm_state) == mlx.engine.storeKey(d)
    else
        false;
    const direct_conv = if (dsts.conv_out) |d|
        mlx.engine.isOurs(r.conv_state) and mlx.engine.isOurs(d) and mlx.engine.storeKey(r.conv_state) == mlx.engine.storeKey(d)
    else
        false;
    const state = r.ssm_state;
    r.ssm_state = .{ .ctx = null };
    const conv = if (direct_conv) blk: {
        const c = r.conv_state;
        r.conv_state = .{ .ctx = null };
        break :blk c;
    } else mlx.mlx_array{ .ctx = null };
    return .{
        .ssm_state = state,
        .conv_state = conv,
        .direct_ssm = direct_ssm,
        .direct_conv = direct_conv,
    };
}

pub const replay_vtable: ssm_cache.ReplayVTable = .{
    .held = struct {
        fn f(raw: *const anyopaque) bool {
            const rep: *const Replay = @ptrCast(@alignCast(raw));
            return rep.held();
        }
    }.f,
    .deinit = struct {
        fn f(raw: *anyopaque) void {
            const rep: *Replay = @ptrCast(@alignCast(raw));
            rep.deinit();
        }
    }.f,
    .replay_state = struct {
        fn f(raw: *const anyopaque, conv_input: mlx.mlx_array, rows: c_int, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
            const rep: *const Replay = @ptrCast(@alignCast(raw));
            return replayState(rep.*, conv_input, rows, s);
        }
    }.f,
    .pre_state_info = struct {
        fn f(raw: *const anyopaque) ?ssm_cache.ReplayPreStateInfo {
            const rep: *const Replay = @ptrCast(@alignCast(raw));
            if (rep.pre_state.ctx == null) return null;
            return .{
                .key = if (mlx.engine.isOurs(rep.pre_state)) mlx.engine.storeKey(rep.pre_state) else null,
                .elems = mlx.mlx_array_size(rep.pre_state),
                .dtype = mlx.mlx_array_dtype(rep.pre_state),
            };
        }
    }.f,
    .replay_state_into = struct {
        fn f(raw: *const anyopaque, conv_input: mlx.mlx_array, rows: c_int, dsts: ssm_cache.ReplayDirectDsts, s: mlx.mlx_stream) anyerror!ssm_cache.ReplayIntoResult {
            const rep: *const Replay = @ptrCast(@alignCast(raw));
            return replayStateInto(rep.*, conv_input, rows, dsts, s);
        }
    }.f,
};

pub fn replaySlot(slot: *ssm_cache.ReplaySlot) *Replay {
    return slot.init(Replay, &replay_vtable);
}

pub fn replayConst(slot: *const ssm_cache.ReplaySlot) ?*const Replay {
    return slot.getConst(Replay, &replay_vtable);
}

pub const Fold = struct {
    gated: mlx.mlx_array,
    conv_state: mlx.mlx_array,
    ssm_state: mlx.mlx_array,
    state_seq: mlx.mlx_array,
    conv_input: mlx.mlx_array,

    pub fn deinit(self: Fold) void {
        inline for (.{ self.gated, self.conv_state, self.ssm_state, self.state_seq, self.conv_input }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
    }
};

const FOLD_NT: c_int = 1024;
pub var fold_nt_override: ?c_int = null;
var fold_kernel: ?mlx.mlx_fast_metal_kernel = null;
var fold_cfgs: [MAX_SEQ + 1]?mlx.mlx_fast_metal_kernel_config = @splat(null);
var fold_ok: [MAX_SEQ + 1]?bool = @splat(null);
const FoldKey = struct { g: Geometry, swish: bool, nt: c_int, state: mlx.mlx_dtype, gate: mlx.mlx_dtype, a_log: mlx.mlx_dtype };
var fold_key: ?FoldKey = null;

pub fn foldDeclined(t_len: c_int) bool {
    return t_len >= 2 and t_len <= MAX_SEQ and fold_ok[@intCast(t_len)] == false;
}

fn foldCapFor(t_len: c_int) c_int {
    return if (t_len <= 2) 2 else if (t_len <= 4) 4 else 9;
}

fn buildFoldConfig(key: FoldKey, t_len: c_int) !mlx.mlx_fast_metal_kernel_config {
    const g = key.g;
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const out_dtypes = [_]mlx.mlx_dtype{ .bfloat16, .bfloat16, key.state, key.state, .bfloat16 };
    // Capture-tail trim: row `t_len - 1` is never written (`t + 1 < TL`), so size `state_seq` to `t_len - 1`.
    inline for (.{ &[_]c_int{ 1, t_len, g.hv * g.dv }, &[_]c_int{ 1, 3, c }, &[_]c_int{ 1, g.hv, g.dv, g.dk }, &[_]c_int{ t_len - 1, 1, g.hv, g.dv, g.dk }, &[_]c_int{ 1, 3 + t_len, c } }, 0..) |shape, i|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape, shape.len, out_dtypes[i]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g.hv * key.nt, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, key.nt, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", key.state));
    inline for (.{ .{ "GATE_F32", @as(c_int, @intFromBool(key.gate == .float32)) }, .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "NT", key.nt }, .{ "SPLIT", @as(c_int, 1) }, .{ "CAP", foldCapFor(t_len) }, .{ "TL", t_len }, .{ "SWISH", @as(c_int, @intFromBool(key.swish)) } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    return cfg;
}

/// Verify recurrence, norm-gate and rollback convolution history in one dispatch.
/// The recurrence retains the stored state between tokens, as serial decode does.
pub fn stepFold(g: Geometry, t_len: c_int, in: Inputs, z: mlx.mlx_array, norm_w: mlx.mlx_array, eps: mlx.mlx_array, swish: bool, s: mlx.mlx_stream) !?Fold {
    return stepFoldInto(g, t_len, in, z, norm_w, eps, swish, .{}, s);
}

/// `stepFold` writing any non-null `dsts` directly into sole Cooler ring owners via `kernelApplyInPlace`.
pub fn stepFoldInto(g: Geometry, t_len: c_int, in: Inputs, z: mlx.mlx_array, norm_w: mlx.mlx_array, eps: mlx.mlx_array, swish: bool, dsts: DirectDsts, s: mlx.mlx_stream) !?Fold {
    if (!mlx.streamIsGpu(s) or t_len < 2 or !inputsFit(g, t_len, in)) return null;
    if (mlx.mlx_array_dtype(z) != .bfloat16 or mlx.mlx_array_dtype(norm_w) != .bfloat16 or mlx.mlx_array_dtype(eps) != .float32) return null;
    if (!shapeIs(z, &.{ 1, t_len, g.hv * g.dv }) or !shapeIs(norm_w, &.{g.dv}) or mlx.mlx_array_size(eps) != 1) return null;
    if (fold_kernel == null) {
        const ins = [_][*:0]const u8{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "z", "norm_w", "eps" };
        const outs = [_][*:0]const u8{ "gated", "conv_out", "state_out", "state_seq", "conv_in" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("sushi_gdn_verify_fold", iv, ov, K1S_FOLD_SOURCE, HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        fold_kernel = k;
    }
    const key = FoldKey{ .g = g, .swish = swish, .nt = fold_nt_override orelse FOLD_NT, .state = mlx.mlx_array_dtype(in.ssm_state), .gate = in.gate_dtype, .a_log = mlx.mlx_array_dtype(in.A_log) };
    if (fold_key == null or !std.meta.eql(fold_key.?, key)) {
        for (&fold_cfgs) |*slot| if (slot.*) |cfg| {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            slot.* = null;
        };
        fold_key = key;
        fold_ok = @splat(null);
    }
    const idx: usize = @intCast(t_len);
    if (fold_ok[idx] == false) return null;
    if (fold_cfgs[idx] == null) fold_cfgs[idx] = try buildFoldConfig(key, t_len);
    const ins = [_]mlx.mlx_array{ in.qkv, in.a, in.b, in.conv_state, in.ssm_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale, z, norm_w, eps };
    // Probe with independent zeros: evaluating real inputs here could read a PLE
    // leaf before the caller fills it, or synchronize a still-lazy draft chain.
    if (fold_ok[idx] == null) {
        if (mlx.engine.isStream(s) and @import("../tensor/core.zig").dryOn()) return null;
        const ok = try probeFoldKernel(fold_kernel.?, fold_cfgs[idx].?, &ins, s, "gdn-fold", t_len, key.nt);
        fold_ok[idx] = ok;
        if (!ok) return null;
    }
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    if ((dsts.conv_out != null or dsts.ssm_out != null or dsts.conv_in != null or dsts.state_seq != null) and mlx.engine.isStream(s)) {
        const c = 2 * g.hk * g.dk + g.hv * g.dv;
        var gated_arr = mlx.mlx_array_new();
        errdefer if (gated_arr.ctx != null) {
            _ = mlx.mlx_array_free(gated_arr);
        };
        try mlx.check(mlx.engine.freshArray(&gated_arr, &[_]c_int{ 1, t_len, g.hv * g.dv }, .bfloat16));
        var conv_tmp = mlx.mlx_array{ .ctx = null };
        defer if (conv_tmp.ctx != null) {
            _ = mlx.mlx_array_free(conv_tmp);
        };
        if (dsts.conv_out == null) {
            conv_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&conv_tmp, &[_]c_int{ 1, 3, c }, .bfloat16));
        }
        var ssm_tmp = mlx.mlx_array{ .ctx = null };
        defer if (ssm_tmp.ctx != null) {
            _ = mlx.mlx_array_free(ssm_tmp);
        };
        if (dsts.ssm_out == null) {
            ssm_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&ssm_tmp, &[_]c_int{ 1, g.hv, g.dv, g.dk }, key.state));
        }
        var seq_tmp = mlx.mlx_array{ .ctx = null };
        defer if (seq_tmp.ctx != null) {
            _ = mlx.mlx_array_free(seq_tmp);
        };
        if (dsts.state_seq == null) {
            seq_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&seq_tmp, &[_]c_int{ t_len - 1, 1, g.hv, g.dv, g.dk }, key.state));
        }
        var ci_tmp = mlx.mlx_array{ .ctx = null };
        defer if (ci_tmp.ctx != null) {
            _ = mlx.mlx_array_free(ci_tmp);
        };
        if (dsts.conv_in == null) {
            ci_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&ci_tmp, &[_]c_int{ 1, 3 + t_len, c }, .bfloat16));
        }
        const out_buf = [_]mlx.mlx_array{
            gated_arr,
            dsts.conv_out orelse conv_tmp,
            dsts.ssm_out orelse ssm_tmp,
            dsts.state_seq orelse seq_tmp,
            dsts.conv_in orelse ci_tmp,
        };
        if (mlx.kernelApplyInPlace(fold_kernel.?, iv, fold_cfgs[idx].?, s, &out_buf)) |rc| {
            try mlx.check(rc);
            var out = Fold{ .gated = gated_arr, .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .state_seq = .{ .ctx = null }, .conv_input = .{ .ctx = null } };
            gated_arr = .{ .ctx = null };
            errdefer out.deinit();
            out.conv_state = try viewOrTake(dsts.conv_out, &conv_tmp, &[_]c_int{ 1, 3, c }, s);
            out.ssm_state = try viewOrTake(dsts.ssm_out, &ssm_tmp, &[_]c_int{ 1, g.hv, g.dv, g.dk }, s);
            out.state_seq = try viewOrTake(dsts.state_seq, &seq_tmp, &[_]c_int{ t_len - 1, 1, g.hv, g.dv, g.dk }, s);
            out.conv_input = try viewOrTake(dsts.conv_in, &ci_tmp, &[_]c_int{ 1, 3 + t_len, c }, s);
            return out;
        }
        _ = mlx.mlx_array_free(gated_arr);
        gated_arr = .{ .ctx = null };
    }
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, fold_kernel.?, iv, fold_cfgs[idx].?, s));
    var out = Fold{ .gated = mlx.mlx_array_new(), .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .state_seq = mlx.mlx_array_new(), .conv_input = mlx.mlx_array_new() };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.gated, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_state, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.ssm_state, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&out.state_seq, ov, 3));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_input, ov, 4));
    return out;
}

pub const FoldDecode = struct {
    gated: mlx.mlx_array,
    conv_state: mlx.mlx_array,
    ssm_state: mlx.mlx_array,

    pub fn deinit(self: FoldDecode) void {
        inline for (.{ self.gated, self.conv_state, self.ssm_state }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
    }
};

pub const FoldNocap = struct {
    gated: mlx.mlx_array,
    conv_state: mlx.mlx_array,
    ssm_state: mlx.mlx_array,
    conv_input: mlx.mlx_array,
    /// Verbatim copy of the packed `inputs.a` (`[1, t_len, 2*hv]`) the kernel stashed this
    /// dispatch; a view of the `DirectDsts.ab_out` ring when one was given, else a fresh
    /// buffer. Meaningful only for packed a/b inputs (split inputs copy `a` padded/truncated).
    ab_out: mlx.mlx_array = .{ .ctx = null },

    pub fn deinit(self: FoldNocap) void {
        inline for (.{ self.gated, self.conv_state, self.ssm_state, self.conv_input, self.ab_out }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
    }
};

const FOLD_NOCAP_DEFAULT_NT: c_int = 512;
pub var fold_nocap_nt_override: ?c_int = null;
var fold_decode_kernel: ?mlx.mlx_fast_metal_kernel = null;
var fold_decode_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var fold_decode_key: ?FoldKey = null;
var fold_decode_ok: ?bool = null;

var fold_decode_slots_kernel: ?mlx.mlx_fast_metal_kernel = null;
var fold_decode_slots_cfgs: [GDN_FOLD_SLOTS_MAX + 1]?mlx.mlx_fast_metal_kernel_config = @splat(null);
var fold_decode_slots_key: ?FoldKey = null;
var fold_decode_slots_ok: ?bool = null;
var fold_decode_slots_nt: c_int = FOLD_NOCAP_DEFAULT_NT;

var fold_nocap_kernel: ?mlx.mlx_fast_metal_kernel = null;
var fold_nocap_cfgs: [MAX_SEQ + 1]?mlx.mlx_fast_metal_kernel_config = @splat(null);
var fold_nocap_ok: [MAX_SEQ + 1]?bool = @splat(null);
var fold_nocap_key: ?FoldKey = null;

fn resolveNocapFoldNt() ?c_int {
    if (fold_nocap_nt_override) |nt| return if (nt <= 0) null else nt;
    return FOLD_NOCAP_DEFAULT_NT;
}

fn buildFoldDecodeConfig(key: FoldKey) !mlx.mlx_fast_metal_kernel_config {
    const g = key.g;
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 1, g.hv * g.dv }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 3, c }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, key.state));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g.hv * key.nt, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, key.nt, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", key.state));
    inline for (.{ .{ "GATE_F32", @as(c_int, @intFromBool(key.gate == .float32)) }, .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "NT", key.nt }, .{ "SWISH", @as(c_int, @intFromBool(key.swish)) } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    return cfg;
}

fn buildFoldNocapConfig(key: FoldKey, t_len: c_int) !mlx.mlx_fast_metal_kernel_config {
    const g = key.g;
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const out_dtypes = [_]mlx.mlx_dtype{ .bfloat16, .bfloat16, key.state, .bfloat16, .bfloat16 };
    inline for (.{ &[_]c_int{ 1, t_len, g.hv * g.dv }, &[_]c_int{ 1, 3, c }, &[_]c_int{ 1, g.hv, g.dv, g.dk }, &[_]c_int{ 1, 3 + t_len, c }, &[_]c_int{ 1, t_len, 2 * g.hv } }, 0..) |shape, i|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape, shape.len, out_dtypes[i]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g.hv * key.nt, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, key.nt, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", key.state));
    inline for (.{ .{ "GATE_F32", @as(c_int, @intFromBool(key.gate == .float32)) }, .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "NT", key.nt }, .{ "SPLIT", @as(c_int, 1) }, .{ "CAP", foldCapFor(t_len) }, .{ "TL", t_len }, .{ "SWISH", @as(c_int, @intFromBool(key.swish)) } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    return cfg;
}

fn probeFoldKernel(kernel: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, ins: []const mlx.mlx_array, s: mlx.mlx_stream, label: []const u8, t_len: c_int, nt: c_int) !bool {
    if (mlx.engine.isStream(s) and @import("../tensor/core.zig").dryOn()) return false;
    if (mlx.errorPending()) return error.MlxError;
    var dummy: [13]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (dummy) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    for (ins, 0..) |a, i| {
        dummy[i] = mlx.mlx_array_new();
        const shape = mlx.getShape(a);
        try mlx.check(mlx.mlx_zeros(&dummy[i], shape.ptr, shape.len, mlx.mlx_array_dtype(a), s));
    }
    _ = mlx.mlx_array_free(dummy[12]);
    dummy[12] = try mlx.newFloat(1e-6);
    const pv = mlx.mlx_vector_array_new_data(&dummy, ins.len);
    defer _ = mlx.mlx_vector_array_free(pv);
    var po = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(po);
    // Cooler checks pipeline.max_threads synchronously in apply; MLX checks on eval.
    mlx.expected_refusal = "Thread group size";
    defer mlx.expected_refusal = null;
    const apply_rc = mlx.mlx_fast_metal_kernel_apply(&po, kernel, pv, cfg, s);
    if (apply_rc != 0) {
        if (mlx.takeErrorIf("maximum allowed threads per threadgroup")) {
            log.info("[{s}] declined at S={d}: pipeline threadgroup limit below {d}\n", .{ label, t_len, nt });
            return false;
        }
        try mlx.check(apply_rc);
    }
    const eval_rc = mlx.mlx_eval(po);
    if (mlx.takeErrorIf("maximum allowed threads per threadgroup")) {
        log.info("[{s}] declined at S={d}: pipeline threadgroup limit below {d}\n", .{ label, t_len, nt });
        return false;
    }
    try mlx.check(eval_rc);
    if (mlx.errorPending()) return error.MlxError;
    return true;
}

/// Single-token decode recurrence + norm-gate in one dispatch.
pub fn stepFoldDecode(g: Geometry, in: Inputs, z: mlx.mlx_array, norm_w: mlx.mlx_array, eps: mlx.mlx_array, swish: bool, s: mlx.mlx_stream) !?FoldDecode {
    return stepFoldDecodeInto(g, in, z, norm_w, eps, swish, .{}, s);
}

/// `stepFoldDecode` writing any non-null `dsts` directly into sole Cooler ring owners via `kernelApplyInPlace`.
pub fn stepFoldDecodeInto(g: Geometry, in: Inputs, z: mlx.mlx_array, norm_w: mlx.mlx_array, eps: mlx.mlx_array, swish: bool, dsts: DirectDsts, s: mlx.mlx_stream) !?FoldDecode {
    const req_nt = resolveNocapFoldNt() orelse return null;
    if (!mlx.streamIsGpu(s) or !inputsFit(g, 1, in)) return null;
    if (mlx.mlx_array_dtype(z) != .bfloat16 or mlx.mlx_array_dtype(norm_w) != .bfloat16 or mlx.mlx_array_dtype(eps) != .float32) return null;
    if (!shapeIs(z, &.{ 1, 1, g.hv * g.dv }) or !shapeIs(norm_w, &.{g.dv}) or mlx.mlx_array_size(eps) != 1) return null;
    if (fold_decode_kernel == null) {
        const ins = [_][*:0]const u8{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "z", "norm_w", "eps" };
        const outs = [_][*:0]const u8{ "gated", "conv_out", "state_out" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("sushi_gdn_decode_fold", iv, ov, K1_FOLD_SOURCE, HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        fold_decode_kernel = k;
    }
    const key = FoldKey{ .g = g, .swish = swish, .nt = req_nt, .state = mlx.mlx_array_dtype(in.ssm_state), .gate = in.gate_dtype, .a_log = mlx.mlx_array_dtype(in.A_log) };
    if (fold_decode_key == null or !std.meta.eql(fold_decode_key.?, key)) {
        if (fold_decode_cfg) |cfg| {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            fold_decode_cfg = null;
        }
        fold_decode_key = key;
        fold_decode_ok = null;
    }
    if (fold_decode_ok == false) return null;
    const ins = [_]mlx.mlx_array{ in.qkv, in.a, in.b, in.conv_state, in.ssm_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale, z, norm_w, eps };
    if (fold_decode_ok == null) {
        if (mlx.engine.isStream(s) and @import("../tensor/core.zig").dryOn()) return null;
        const cands: []const c_int = if (fold_nocap_nt_override != null) &.{req_nt} else &.{ 512, 256 };
        var granted: ?mlx.mlx_fast_metal_kernel_config = null;
        for (cands) |cand_nt| {
            var cand_key = key;
            cand_key.nt = cand_nt;
            const cfg = try buildFoldDecodeConfig(cand_key);
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            if (try probeFoldKernel(fold_decode_kernel.?, cfg, &ins, s, "gdn-decode-fold", 1, cand_nt)) {
                granted = cfg;
                break;
            }
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        }
        if (granted) |cfg| {
            fold_decode_cfg = cfg;
            fold_decode_ok = true;
        } else {
            fold_decode_ok = false;
            return null;
        }
    }
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    if ((dsts.conv_out != null or dsts.ssm_out != null) and mlx.engine.isStream(s)) {
        const c = 2 * g.hk * g.dk + g.hv * g.dv;
        var gated_arr = mlx.mlx_array_new();
        errdefer if (gated_arr.ctx != null) {
            _ = mlx.mlx_array_free(gated_arr);
        };
        try mlx.check(mlx.engine.freshArray(&gated_arr, &[_]c_int{ 1, 1, g.hv * g.dv }, .bfloat16));
        var conv_tmp = mlx.mlx_array{ .ctx = null };
        defer if (conv_tmp.ctx != null) {
            _ = mlx.mlx_array_free(conv_tmp);
        };
        if (dsts.conv_out == null) {
            conv_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&conv_tmp, &[_]c_int{ 1, 3, c }, .bfloat16));
        }
        var ssm_tmp = mlx.mlx_array{ .ctx = null };
        defer if (ssm_tmp.ctx != null) {
            _ = mlx.mlx_array_free(ssm_tmp);
        };
        if (dsts.ssm_out == null) {
            ssm_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&ssm_tmp, &[_]c_int{ 1, g.hv, g.dv, g.dk }, key.state));
        }
        const out_buf = [_]mlx.mlx_array{ gated_arr, dsts.conv_out orelse conv_tmp, dsts.ssm_out orelse ssm_tmp };
        if (mlx.kernelApplyInPlace(fold_decode_kernel.?, iv, fold_decode_cfg.?, s, &out_buf)) |rc| {
            try mlx.check(rc);
            var out = FoldDecode{ .gated = gated_arr, .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null } };
            gated_arr = .{ .ctx = null };
            errdefer out.deinit();
            out.conv_state = try viewOrTake(dsts.conv_out, &conv_tmp, &[_]c_int{ 1, 3, c }, s);
            out.ssm_state = try viewOrTake(dsts.ssm_out, &ssm_tmp, &[_]c_int{ 1, g.hv, g.dv, g.dk }, s);
            return out;
        }
        _ = mlx.mlx_array_free(gated_arr);
        gated_arr = .{ .ctx = null };
    }
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, fold_decode_kernel.?, iv, fold_decode_cfg.?, s));
    var out = FoldDecode{ .gated = mlx.mlx_array_new(), .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new() };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.gated, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_state, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.ssm_state, ov, 2));
    return out;
}

pub const FoldDecodeSlots = struct {
    gated: mlx.mlx_array,
    n: usize,
    conv_states: [GDN_FOLD_SLOTS_MAX]mlx.mlx_array = @splat(.{ .ctx = null }),
    ssm_states: [GDN_FOLD_SLOTS_MAX]mlx.mlx_array = @splat(.{ .ctx = null }),

    pub fn deinit(self: *FoldDecodeSlots) void {
        if (self.gated.ctx != null) _ = mlx.mlx_array_free(self.gated);
        for (self.conv_states[0..self.n]) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
        for (self.ssm_states[0..self.n]) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
        self.gated = .{ .ctx = null };
        self.n = 0;
    }
};

fn buildFoldDecodeSlotsConfig(key: FoldKey, bn: usize) !mlx.mlx_fast_metal_kernel_config {
    const g = key.g;
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, @intCast(bn), g.hv * g.dv }, 3, .bfloat16));
    const one = [_]c_int{1};
    for (0..GDN_FOLD_SLOTS_MAX) |i| {
        if (i < bn) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 3, c }, 3, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, key.state));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &one, 1, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &one, 1, key.state));
        }
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g.hv * key.nt, @intCast(bn), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, key.nt, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", key.state));
    inline for (.{ .{ "GATE_F32", @as(c_int, @intFromBool(key.gate == .float32)) }, .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "NT", key.nt }, .{ "SWISH", @as(c_int, @intFromBool(key.swish)) } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    return cfg;
}

fn probeFoldSlotsKernel(kernel: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, ins: []const mlx.mlx_array, s: mlx.mlx_stream, nt: c_int) !bool {
    if (mlx.engine.isStream(s) and @import("../tensor/core.zig").dryOn()) return false;
    if (mlx.errorPending()) return error.MlxError;
    var dummy: [19]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (dummy) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    for (ins, 0..) |a, i| {
        dummy[i] = mlx.mlx_array_new();
        const shape = mlx.getShape(a);
        try mlx.check(mlx.mlx_zeros(&dummy[i], shape.ptr, shape.len, mlx.mlx_array_dtype(a), s));
    }
    _ = mlx.mlx_array_free(dummy[10]);
    dummy[10] = try mlx.newFloat(1e-6);
    const pv = mlx.mlx_vector_array_new_data(&dummy, ins.len);
    defer _ = mlx.mlx_vector_array_free(pv);
    var po = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(po);
    mlx.expected_refusal = "Thread group size";
    defer mlx.expected_refusal = null;
    const apply_rc = mlx.mlx_fast_metal_kernel_apply(&po, kernel, pv, cfg, s);
    if (apply_rc != 0) {
        if (mlx.takeErrorIf("maximum allowed threads per threadgroup")) {
            log.info("[gdn-decode-fold-slots] declined: pipeline threadgroup limit below {d}\n", .{nt});
            return false;
        }
        try mlx.check(apply_rc);
    }
    const eval_rc = mlx.mlx_eval(po);
    if (mlx.takeErrorIf("maximum allowed threads per threadgroup")) {
        log.info("[gdn-decode-fold-slots] declined: pipeline threadgroup limit below {d}\n", .{nt});
        return false;
    }
    try mlx.check(eval_rc);
    if (mlx.errorPending()) return error.MlxError;
    return true;
}

/// Multi-slot (`bn = 2..4`) single-token GDN decode recurrence + norm-gate in ONE Metal dispatch,
/// writing each slot's `conv_out` / `state_out` directly into sole Cooler ring owners via `kernelApplyInPlace`.
pub fn stepFoldDecodeSlotsInto(
    g: Geometry,
    bn: usize,
    qkv: mlx.mlx_array,
    a: mlx.mlx_array,
    b: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    z: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    eps: mlx.mlx_array,
    gate_dtype: mlx.mlx_dtype,
    swish: bool,
    conv_ins: []const mlx.mlx_array,
    ssm_ins: []const mlx.mlx_array,
    conv_dsts: []const ?mlx.mlx_array,
    ssm_dsts: []const ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !?FoldDecodeSlots {
    if (bn < 2 or bn > GDN_FOLD_SLOTS_MAX) return null;
    if (conv_ins.len != bn or ssm_ins.len != bn or conv_dsts.len != bn or ssm_dsts.len != bn) return null;
    const req_nt = resolveNocapFoldNt() orelse return null;
    if (!mlx.streamIsGpu(s)) return null;
    if (g.hk <= 0 or g.hv <= 0 or @rem(g.hv, g.hk) != 0 or g.dk != 128 or g.dv != 128) return null;
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const bn_i: c_int = @intCast(bn);
    if (mlx.mlx_array_dtype(qkv) != .bfloat16 or mlx.mlx_array_dtype(a) != .bfloat16 or mlx.mlx_array_dtype(b) != .bfloat16) return null;
    if (mlx.mlx_array_dtype(conv_w) != .bfloat16 or mlx.mlx_array_dtype(dt_bias) != .bfloat16) return null;
    if (mlx.mlx_array_dtype(q_scale) != .bfloat16 or mlx.mlx_array_dtype(k_scale) != .bfloat16) return null;
    if (mlx.mlx_array_dtype(z) != .bfloat16 or mlx.mlx_array_dtype(norm_w) != .bfloat16 or mlx.mlx_array_dtype(eps) != .float32) return null;
    const al_dt = mlx.mlx_array_dtype(a_log);
    if (al_dt != .bfloat16 and al_dt != .float32) return null;
    const st_dt = mlx.mlx_array_dtype(ssm_ins[0]);
    if (st_dt != .bfloat16 and st_dt != .float32) return null;
    if (gate_dtype != .bfloat16 and gate_dtype != .float32) return null;
    if (!shapeIs(qkv, &.{ 1, bn_i, c }) or !shapeIs(z, &.{ 1, bn_i, g.hv * g.dv })) return null;
    const ab_packed = shapeIs(a, &.{ 1, bn_i, 2 * g.hv });
    if (!(ab_packed or (shapeIs(a, &.{ 1, bn_i, g.hv }) and shapeIs(b, &.{ 1, bn_i, g.hv })))) return null;
    if (mlx.mlx_array_size(conv_w) != @as(usize, @intCast(c * 4)) or mlx.getShape(conv_w)[0] != c) return null;
    if (mlx.mlx_array_size(a_log) != @as(usize, @intCast(g.hv)) or mlx.mlx_array_size(dt_bias) != @as(usize, @intCast(g.hv))) return null;
    if (!shapeIs(norm_w, &.{g.dv}) or mlx.mlx_array_size(eps) != 1 or mlx.mlx_array_size(q_scale) != 1 or mlx.mlx_array_size(k_scale) != 1) return null;
    for (0..bn) |i| {
        if (mlx.mlx_array_dtype(conv_ins[i]) != .bfloat16 or mlx.mlx_array_dtype(ssm_ins[i]) != st_dt) return null;
        if (!shapeIs(conv_ins[i], &.{ 1, 3, c }) or !shapeIs(ssm_ins[i], &.{ 1, g.hv, g.dv, g.dk })) return null;
    }

    if (fold_decode_slots_kernel == null) {
        const in_names = [_][*:0]const u8{
            "qkv", "a_in", "b_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "z", "norm_w", "eps",
            "cs0", "si0",  "cs1",  "si1",    "cs2",   "si2",     "cs3",     "si3",
        };
        const out_names = [_][*:0]const u8{
            "gated", "co0", "so0", "co1", "so1", "co2", "so2", "co3", "so3",
        };
        const iv = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("sushi_gdn_decode_fold_slots", iv, ov, K1_FOLD_SLOTS_SOURCE, HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        fold_decode_slots_kernel = k;
    }
    const key = FoldKey{ .g = g, .swish = swish, .nt = req_nt, .state = st_dt, .gate = gate_dtype, .a_log = al_dt };
    if (fold_decode_slots_key == null or !std.meta.eql(fold_decode_slots_key.?, key)) {
        for (&fold_decode_slots_cfgs) |*slot| if (slot.*) |cfg| {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            slot.* = null;
        };
        fold_decode_slots_key = key;
        fold_decode_slots_ok = null;
    }
    if (fold_decode_slots_ok == false) return null;

    var ins: [19]mlx.mlx_array = undefined;
    ins[0..11].* = .{ qkv, a, b, conv_w, a_log, dt_bias, q_scale, k_scale, z, norm_w, eps };
    for (0..GDN_FOLD_SLOTS_MAX) |i| {
        const src = if (i < bn) i else 0;
        ins[11 + 2 * i] = conv_ins[src];
        ins[11 + 2 * i + 1] = ssm_ins[src];
    }

    if (fold_decode_slots_ok == null) {
        if (mlx.engine.isStream(s) and @import("../tensor/core.zig").dryOn()) return null;
        const cands: []const c_int = if (fold_nocap_nt_override != null) &.{req_nt} else &.{ 512, 256 };
        var granted_nt: ?c_int = null;
        for (cands) |cand_nt| {
            var cand_key = key;
            cand_key.nt = cand_nt;
            const probe_cfg = try buildFoldDecodeSlotsConfig(cand_key, bn);
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(probe_cfg);
            if (try probeFoldSlotsKernel(fold_decode_slots_kernel.?, probe_cfg, &ins, s, cand_nt)) {
                fold_decode_slots_cfgs[bn] = probe_cfg;
                granted_nt = cand_nt;
                break;
            }
            _ = mlx.mlx_fast_metal_kernel_config_free(probe_cfg);
        }
        if (granted_nt) |nt| {
            fold_decode_slots_nt = nt;
            fold_decode_slots_ok = true;
        } else {
            fold_decode_slots_ok = false;
            return null;
        }
    }
    if (fold_decode_slots_cfgs[bn] == null) {
        var settled_key = key;
        settled_key.nt = fold_decode_slots_nt;
        fold_decode_slots_cfgs[bn] = try buildFoldDecodeSlotsConfig(settled_key, bn);
    }

    const cfg = fold_decode_slots_cfgs[bn].?;
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);

    var any_direct = false;
    for (0..bn) |i| {
        if (conv_dsts[i] != null or ssm_dsts[i] != null) {
            any_direct = true;
            break;
        }
    }
    if (any_direct and mlx.engine.isStream(s)) {
        var gated_arr = mlx.mlx_array_new();
        errdefer if (gated_arr.ctx != null) {
            _ = mlx.mlx_array_free(gated_arr);
        };
        try mlx.check(mlx.engine.freshArray(&gated_arr, &[_]c_int{ 1, bn_i, g.hv * g.dv }, .bfloat16));
        var conv_tmps: [GDN_FOLD_SLOTS_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (conv_tmps) |a_t| {
            if (a_t.ctx != null) _ = mlx.mlx_array_free(a_t);
        };
        var ssm_tmps: [GDN_FOLD_SLOTS_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (ssm_tmps) |a_t| {
            if (a_t.ctx != null) _ = mlx.mlx_array_free(a_t);
        };
        var out_buf: [1 + 2 * GDN_FOLD_SLOTS_MAX]mlx.mlx_array = undefined;
        out_buf[0] = gated_arr;
        const one = [_]c_int{1};
        for (0..GDN_FOLD_SLOTS_MAX) |i| {
            if (i < bn) {
                if (conv_dsts[i]) |cd| {
                    out_buf[1 + 2 * i] = cd;
                } else {
                    conv_tmps[i] = mlx.mlx_array_new();
                    try mlx.check(mlx.engine.freshArray(&conv_tmps[i], &[_]c_int{ 1, 3, c }, .bfloat16));
                    out_buf[1 + 2 * i] = conv_tmps[i];
                }
                if (ssm_dsts[i]) |sd| {
                    out_buf[1 + 2 * i + 1] = sd;
                } else {
                    ssm_tmps[i] = mlx.mlx_array_new();
                    try mlx.check(mlx.engine.freshArray(&ssm_tmps[i], &[_]c_int{ 1, g.hv, g.dv, g.dk }, st_dt));
                    out_buf[1 + 2 * i + 1] = ssm_tmps[i];
                }
            } else {
                conv_tmps[i] = mlx.mlx_array_new();
                try mlx.check(mlx.engine.freshArray(&conv_tmps[i], &one, .bfloat16));
                out_buf[1 + 2 * i] = conv_tmps[i];
                ssm_tmps[i] = mlx.mlx_array_new();
                try mlx.check(mlx.engine.freshArray(&ssm_tmps[i], &one, st_dt));
                out_buf[1 + 2 * i + 1] = ssm_tmps[i];
            }
        }
        if (mlx.kernelApplyInPlace(fold_decode_slots_kernel.?, iv, cfg, s, &out_buf)) |rc| {
            try mlx.check(rc);
            var out = FoldDecodeSlots{ .gated = gated_arr, .n = bn };
            gated_arr = .{ .ctx = null };
            errdefer out.deinit();
            for (0..bn) |i| {
                out.conv_states[i] = try viewOrTake(conv_dsts[i], &conv_tmps[i], &[_]c_int{ 1, 3, c }, s);
                out.ssm_states[i] = try viewOrTake(ssm_dsts[i], &ssm_tmps[i], &[_]c_int{ 1, g.hv, g.dv, g.dk }, s);
            }
            return out;
        }
        _ = mlx.mlx_array_free(gated_arr);
        gated_arr = .{ .ctx = null };
    }

    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, fold_decode_slots_kernel.?, iv, cfg, s));
    var out = FoldDecodeSlots{ .gated = mlx.mlx_array_new(), .n = bn };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.gated, ov, 0));
    for (0..bn) |i| {
        out.conv_states[i] = mlx.mlx_array_new();
        out.ssm_states[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.conv_states[i], ov, 1 + 2 * i));
        try mlx.check(mlx.mlx_vector_array_get(&out.ssm_states[i], ov, 1 + 2 * i + 1));
    }
    return out;
}

/// Verify recurrence, norm-gate, and rollback convolution history in one dispatch WITHOUT writing per-step state_seq.
pub fn stepFoldNocap(g: Geometry, t_len: c_int, in: Inputs, z: mlx.mlx_array, norm_w: mlx.mlx_array, eps: mlx.mlx_array, swish: bool, s: mlx.mlx_stream) !?FoldNocap {
    return stepFoldNocapInto(g, t_len, in, z, norm_w, eps, swish, .{}, s);
}

/// `stepFoldNocap` writing any non-null `dsts` directly into sole Cooler ring owners via `kernelApplyInPlace`.
pub fn stepFoldNocapInto(g: Geometry, t_len: c_int, in: Inputs, z: mlx.mlx_array, norm_w: mlx.mlx_array, eps: mlx.mlx_array, swish: bool, dsts: DirectDsts, s: mlx.mlx_stream) !?FoldNocap {
    const req_nt = resolveNocapFoldNt() orelse return null;
    if (!mlx.streamIsGpu(s) or t_len < 2 or !inputsFit(g, t_len, in)) return null;
    // `ab_out` honors only packed a/b: a split input has no packed stash to mirror.
    const ab_packed = shapeIs(in.a, &.{ 1, t_len, 2 * g.hv }) and shapeIs(in.b, &.{ 1, t_len, 2 * g.hv });
    if (mlx.mlx_array_dtype(z) != .bfloat16 or mlx.mlx_array_dtype(norm_w) != .bfloat16 or mlx.mlx_array_dtype(eps) != .float32) return null;
    if (!shapeIs(z, &.{ 1, t_len, g.hv * g.dv }) or !shapeIs(norm_w, &.{g.dv}) or mlx.mlx_array_size(eps) != 1) return null;
    try makeReplayAhead(g, t_len, in, s);
    if (fold_nocap_kernel == null) {
        const ins = [_][*:0]const u8{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "z", "norm_w", "eps" };
        const outs = [_][*:0]const u8{ "gated", "conv_out", "state_out", "conv_in", "ab_out" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("sushi_gdn_verify_fold_nocap", iv, ov, K1S_FOLD_NOCAP_SOURCE, HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        fold_nocap_kernel = k;
    }
    const key = FoldKey{ .g = g, .swish = swish, .nt = req_nt, .state = mlx.mlx_array_dtype(in.ssm_state), .gate = in.gate_dtype, .a_log = mlx.mlx_array_dtype(in.A_log) };
    if (fold_nocap_key == null or !std.meta.eql(fold_nocap_key.?, key)) {
        for (&fold_nocap_cfgs) |*slot| if (slot.*) |cfg| {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            slot.* = null;
        };
        fold_nocap_key = key;
        fold_nocap_ok = @splat(null);
    }
    const idx: usize = @intCast(t_len);
    if (fold_nocap_ok[idx] == false) return null;
    const ins = [_]mlx.mlx_array{ in.qkv, in.a, in.b, in.conv_state, in.ssm_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale, z, norm_w, eps };
    if (fold_nocap_ok[idx] == null) {
        if (mlx.engine.isStream(s) and @import("../tensor/core.zig").dryOn()) return null;
        const cands: []const c_int = if (fold_nocap_nt_override != null) &.{req_nt} else &.{ 512, 256 };
        var granted: ?mlx.mlx_fast_metal_kernel_config = null;
        for (cands) |cand_nt| {
            var cand_key = key;
            cand_key.nt = cand_nt;
            const cfg = try buildFoldNocapConfig(cand_key, t_len);
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            if (try probeFoldKernel(fold_nocap_kernel.?, cfg, &ins, s, "gdn-fold-nocap", t_len, cand_nt)) {
                granted = cfg;
                break;
            }
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        }
        if (granted) |cfg| {
            fold_nocap_cfgs[idx] = cfg;
            fold_nocap_ok[idx] = true;
        } else {
            fold_nocap_ok[idx] = false;
            return null;
        }
    }
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    const direct_ab = if (ab_packed) dsts.ab_out else null;
    if ((dsts.conv_out != null or dsts.ssm_out != null or dsts.conv_in != null or direct_ab != null) and mlx.engine.isStream(s)) {
        const c = 2 * g.hk * g.dk + g.hv * g.dv;
        var gated_arr = mlx.mlx_array_new();
        errdefer if (gated_arr.ctx != null) {
            _ = mlx.mlx_array_free(gated_arr);
        };
        try mlx.check(mlx.engine.freshArray(&gated_arr, &[_]c_int{ 1, t_len, g.hv * g.dv }, .bfloat16));
        var conv_tmp = mlx.mlx_array{ .ctx = null };
        defer if (conv_tmp.ctx != null) {
            _ = mlx.mlx_array_free(conv_tmp);
        };
        if (dsts.conv_out == null) {
            conv_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&conv_tmp, &[_]c_int{ 1, 3, c }, .bfloat16));
        }
        var ssm_tmp = mlx.mlx_array{ .ctx = null };
        defer if (ssm_tmp.ctx != null) {
            _ = mlx.mlx_array_free(ssm_tmp);
        };
        if (dsts.ssm_out == null) {
            ssm_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&ssm_tmp, &[_]c_int{ 1, g.hv, g.dv, g.dk }, key.state));
        }
        var ci_tmp = mlx.mlx_array{ .ctx = null };
        defer if (ci_tmp.ctx != null) {
            _ = mlx.mlx_array_free(ci_tmp);
        };
        if (dsts.conv_in == null) {
            ci_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&ci_tmp, &[_]c_int{ 1, 3 + t_len, c }, .bfloat16));
        }
        var ab_tmp = mlx.mlx_array{ .ctx = null };
        defer if (ab_tmp.ctx != null) {
            _ = mlx.mlx_array_free(ab_tmp);
        };
        if (direct_ab == null) {
            ab_tmp = mlx.mlx_array_new();
            try mlx.check(mlx.engine.freshArray(&ab_tmp, &[_]c_int{ 1, t_len, 2 * g.hv }, .bfloat16));
        }
        const out_buf = [_]mlx.mlx_array{
            gated_arr,
            dsts.conv_out orelse conv_tmp,
            dsts.ssm_out orelse ssm_tmp,
            dsts.conv_in orelse ci_tmp,
            direct_ab orelse ab_tmp,
        };
        if (mlx.kernelApplyInPlace(fold_nocap_kernel.?, iv, fold_nocap_cfgs[idx].?, s, &out_buf)) |rc| {
            try mlx.check(rc);
            var out = FoldNocap{ .gated = gated_arr, .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .conv_input = .{ .ctx = null } };
            gated_arr = .{ .ctx = null };
            errdefer out.deinit();
            out.conv_state = try viewOrTake(dsts.conv_out, &conv_tmp, &[_]c_int{ 1, 3, c }, s);
            out.ssm_state = try viewOrTake(dsts.ssm_out, &ssm_tmp, &[_]c_int{ 1, g.hv, g.dv, g.dk }, s);
            out.conv_input = try viewOrTake(dsts.conv_in, &ci_tmp, &[_]c_int{ 1, 3 + t_len, c }, s);
            out.ab_out = try viewOrTake(direct_ab, &ab_tmp, &[_]c_int{ 1, t_len, 2 * g.hv }, s);
            return out;
        }
        _ = mlx.mlx_array_free(gated_arr);
        gated_arr = .{ .ctx = null };
    }
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, fold_nocap_kernel.?, iv, fold_nocap_cfgs[idx].?, s));
    var out = FoldNocap{ .gated = mlx.mlx_array_new(), .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .conv_input = mlx.mlx_array_new(), .ab_out = mlx.mlx_array_new() };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.gated, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_state, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.ssm_state, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_input, ov, 3));
    try mlx.check(mlx.mlx_vector_array_get(&out.ab_out, ov, 4));
    return out;
}

/// Pre-warms `stepFold`, `stepFoldDecode`, `stepFoldNocap`, and `makeReplayAhead` verdicts/pipelines outside dry recording.
pub fn prepareFoldAndReplay(
    g: Geometry,
    max_seq: c_int,
    state_dtype: mlx.mlx_dtype,
    gate_dtype: mlx.mlx_dtype,
    a_log_dtype: mlx.mlx_dtype,
    swish: bool,
    q_scale: mlx.mlx_array,
    k_scale: mlx.mlx_array,
    eps: mlx.mlx_array,
    s: mlx.mlx_stream,
) !void {
    if (!mlx.streamIsGpu(s) or max_seq < 2) return;
    if (g.dk != 128 or g.dv != 128 or g.hk < 1 or @rem(g.hv, g.hk) != 0) return;
    const cap: c_int = @min(max_seq, MAX_SEQ);
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    var conv_state = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_state);
    try mlx.check(mlx.mlx_zeros(&conv_state, &.{ 1, 3, c }, 3, .bfloat16, s));
    var ssm_state = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ssm_state);
    try mlx.check(mlx.mlx_zeros(&ssm_state, &.{ 1, g.hv, g.dv, g.dk }, 4, state_dtype, s));
    var conv_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_w);
    try mlx.check(mlx.mlx_zeros(&conv_w, &.{ c, 4, 1 }, 3, .bfloat16, s));
    var a_log = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_log);
    try mlx.check(mlx.mlx_zeros(&a_log, &.{g.hv}, 1, a_log_dtype, s));
    var dt_bias = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dt_bias);
    try mlx.check(mlx.mlx_zeros(&dt_bias, &.{g.hv}, 1, .bfloat16, s));
    var norm_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(norm_w);
    try mlx.check(mlx.mlx_zeros(&norm_w, &.{g.dv}, 1, .bfloat16, s));
    var qkv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qkv);
    try mlx.check(mlx.mlx_zeros(&qkv, &.{ 1, cap, c }, 3, .bfloat16, s));
    var a_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_in);
    try mlx.check(mlx.mlx_zeros(&a_in, &.{ 1, cap, g.hv }, 3, .bfloat16, s));
    var b_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_in);
    try mlx.check(mlx.mlx_zeros(&b_in, &.{ 1, cap, g.hv }, 3, .bfloat16, s));
    var z_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_in);
    try mlx.check(mlx.mlx_zeros(&z_in, &.{ 1, cap, g.hv * g.dv }, 3, .bfloat16, s));

    const in_full = Inputs{
        .qkv = qkv,
        .a = a_in,
        .b = b_in,
        .conv_state = conv_state,
        .ssm_state = ssm_state,
        .conv_w = conv_w,
        .A_log = a_log,
        .dt_bias = dt_bias,
        .q_scale = q_scale,
        .k_scale = k_scale,
        .gate_dtype = gate_dtype,
    };
    try makeReplayAhead(g, cap, in_full, s);
    {
        const sub_qkv = try rowsOf(qkv, 0, 1, s);
        defer _ = mlx.mlx_array_free(sub_qkv);
        const sub_a = try rowsOf(a_in, 0, 1, s);
        defer _ = mlx.mlx_array_free(sub_a);
        const sub_b = try rowsOf(b_in, 0, 1, s);
        defer _ = mlx.mlx_array_free(sub_b);
        const sub_z = try rowsOf(z_in, 0, 1, s);
        defer _ = mlx.mlx_array_free(sub_z);
        var sub_in = in_full;
        sub_in.qkv = sub_qkv;
        sub_in.a = sub_a;
        sub_in.b = sub_b;
        if (try stepFoldDecode(g, sub_in, sub_z, norm_w, eps, swish, s)) |f| f.deinit();
    }
    if (cap >= 2) {
        const sub_qkv = try rowsOf(qkv, 0, 2, s);
        defer _ = mlx.mlx_array_free(sub_qkv);
        const sub_a = try rowsOf(a_in, 0, 2, s);
        defer _ = mlx.mlx_array_free(sub_a);
        const sub_b = try rowsOf(b_in, 0, 2, s);
        defer _ = mlx.mlx_array_free(sub_b);
        const sub_z = try rowsOf(z_in, 0, 2, s);
        defer _ = mlx.mlx_array_free(sub_z);
        const c_ins = [_]mlx.mlx_array{ conv_state, conv_state };
        const s_ins = [_]mlx.mlx_array{ ssm_state, ssm_state };
        const no_dsts = [_]?mlx.mlx_array{ null, null };
        if (try stepFoldDecodeSlotsInto(
            g,
            2,
            sub_qkv,
            sub_a,
            sub_b,
            conv_w,
            a_log,
            dt_bias,
            q_scale,
            k_scale,
            sub_z,
            norm_w,
            eps,
            gate_dtype,
            swish,
            &c_ins,
            &s_ins,
            &no_dsts,
            &no_dsts,
            s,
        )) |f| {
            var tmp = f;
            tmp.deinit();
        }
    }
    var rows: c_int = 2;
    while (rows <= cap) : (rows += 1) {
        const sub_qkv = try rowsOf(qkv, 0, rows, s);
        defer _ = mlx.mlx_array_free(sub_qkv);
        const sub_a = try rowsOf(a_in, 0, rows, s);
        defer _ = mlx.mlx_array_free(sub_a);
        const sub_b = try rowsOf(b_in, 0, rows, s);
        defer _ = mlx.mlx_array_free(sub_b);
        const sub_z = try rowsOf(z_in, 0, rows, s);
        defer _ = mlx.mlx_array_free(sub_z);
        var sub_in = in_full;
        sub_in.qkv = sub_qkv;
        sub_in.a = sub_a;
        sub_in.b = sub_b;
        if (try stepFold(g, rows, sub_in, sub_z, norm_w, eps, swish, s)) |f| f.deinit();
        if (try stepFoldNocap(g, rows, sub_in, sub_z, norm_w, eps, swish, s)) |f| f.deinit();
    }
}

test "gdn recur: on the engine before the seal a captured verify makes the replay kernel at each count up to its own" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    // One key head and one value head: a geometry no other test takes, so its pipelines are this test's to make.
    const g: Geometry = .{ .hk = 1, .hv = 1, .dk = 128, .dv = 128 };
    const c: c_int = 2 * 128 + 128;
    const t: c_int = 4;
    const Arr = struct {
        fn zeros(shape: []const c_int, dtype: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_zeros(&out, shape.ptr, shape.len, dtype, st));
            return out;
        }
    };
    var held: [10]mlx.mlx_array = undefined;
    const shapes = [_][]const c_int{ &.{ 1, t, c }, &.{ 1, t, 1 }, &.{ 1, t, 1 }, &.{ 1, 3, c }, &.{ 1, 1, 128, 128 }, &.{ c, 4, 1 }, &.{1}, &.{1}, &.{}, &.{} };
    const dtypes = [_]mlx.mlx_dtype{ .bfloat16, .bfloat16, .bfloat16, .bfloat16, .float32, .bfloat16, .float32, .bfloat16, .bfloat16, .bfloat16 };
    for (&held, shapes, dtypes) |*h, shape, dtype| h.* = try Arr.zeros(shape, dtype, s);
    defer for (held) |h| {
        _ = mlx.mlx_array_free(h);
    };
    const in = Inputs{ .qkv = held[0], .a = held[1], .b = held[2], .conv_state = held[3], .ssm_state = held[4], .conv_w = held[5], .A_log = held[6], .dt_bias = held[7], .q_scale = held[8], .k_scale = held[9], .gate_dtype = .float32 };
    var verify = (try step(g, t, in, true, s)) orelse return error.GdnStepDeclined;
    verify.deinit();
    mlx.engine.seal(true);
    defer mlx.engine.seal(false);
    const late = mlx.engine.latePipelines();
    var rows: c_int = 2;
    while (rows < t) : (rows += 1) {
        const qkv = try rowsOf(in.qkv, 0, rows, s);
        defer _ = mlx.mlx_array_free(qkv);
        const a = try rowsOf(in.a, 0, rows, s);
        defer _ = mlx.mlx_array_free(a);
        const b = try rowsOf(in.b, 0, rows, s);
        defer _ = mlx.mlx_array_free(b);
        var sub = in;
        sub.qkv = qkv;
        sub.a = a;
        sub.b = b;
        var replay = (try step(g, rows, sub, false, s)) orelse return error.GdnStepDeclined;
        replay.deinit();
    }
    try testing.expectEqual(late, mlx.engine.latePipelines());
}

test "gdn recur: on the engine before the seal a verify that keeps only its final state makes the replay at each count up to its own" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    // One key head and two value heads: a geometry no other test takes, so its pipelines are this test's to make.
    const g: Geometry = .{ .hk = 1, .hv = 2, .dk = 128, .dv = 128 };
    const c: c_int = 2 * 128 + 2 * 128;
    const t: c_int = 5;
    var held: [10]mlx.mlx_array = undefined;
    const shapes = [_][]const c_int{ &.{ 1, t, c }, &.{ 1, t, 2 }, &.{ 1, t, 2 }, &.{ 1, 3, c }, &.{ 1, 2, 128, 128 }, &.{ c, 4, 1 }, &.{2}, &.{2}, &.{}, &.{} };
    const dtypes = [_]mlx.mlx_dtype{ .bfloat16, .bfloat16, .bfloat16, .bfloat16, .float32, .bfloat16, .float32, .bfloat16, .bfloat16, .bfloat16 };
    for (&held, shapes, dtypes) |*h, shape, dtype| {
        h.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(h, shape.ptr, shape.len, dtype, s));
    }
    defer for (held) |h| {
        _ = mlx.mlx_array_free(h);
    };
    const in = Inputs{ .qkv = held[0], .a = held[1], .b = held[2], .conv_state = held[3], .ssm_state = held[4], .conv_w = held[5], .A_log = held[6], .dt_bias = held[7], .q_scale = held[8], .k_scale = held[9], .gate_dtype = .float32 };
    // A verify that keeps a Replay: a partial accept rebuilds the state at the accepted count.
    var verify = (try step(g, t, in, false, s)) orelse return error.GdnStepDeclined;
    verify.deinit();
    mlx.engine.seal(true);
    defer mlx.engine.seal(false);
    const late = mlx.engine.latePipelines();
    var rows: c_int = 2;
    while (rows < t) : (rows += 1) {
        const qkv = try rowsOf(in.qkv, 0, rows, s);
        defer _ = mlx.mlx_array_free(qkv);
        const a = try rowsOf(in.a, 0, rows, s);
        defer _ = mlx.mlx_array_free(a);
        const b = try rowsOf(in.b, 0, rows, s);
        defer _ = mlx.mlx_array_free(b);
        var sub = in;
        sub.qkv = qkv;
        sub.a = a;
        sub.b = b;
        var replay = (try step(g, rows, sub, false, s)) orelse return error.GdnStepDeclined;
        replay.deinit();
    }
    try testing.expectEqual(late, mlx.engine.latePipelines());
}

test "logical capture includes every defined state and the separate final state" {
    const stream = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    const captures = [_]mlx.mlx_array{
        mlx.mlx_array_new_data(&[_]f32{ 11, 22, 999 }, &[_]c_int{ 3, 1, 1, 1, 1 }, 5, .float32),
        mlx.mlx_array_new_data(&[_]f32{ 11, 22, -999 }, &[_]c_int{ 3, 1, 1, 1, 1 }, 5, .float32),
        mlx.mlx_array_new_data(&[_]f32{ 11, 23, 999 }, &[_]c_int{ 3, 1, 1, 1, 1 }, 5, .float32),
    };
    defer for (captures) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    const final = mlx.mlx_array_new_data(&[_]f32{33}, &[_]c_int{ 1, 1, 1, 1 }, 4, .float32);
    defer _ = mlx.mlx_array_free(final);
    var entries: [3]SSMCacheEntry = undefined;
    for (&entries, captures) |*entry, capture| entry.* = .{ .conv_state = .{ .ctx = null }, .ssm_state = final, .initialized = true, .spec_state_seq = capture };
    const a = try logicalSsmCapture(stream, &entries[0]);
    defer _ = mlx.mlx_array_free(a);
    const b = try logicalSsmCapture(stream, &entries[1]);
    defer _ = mlx.mlx_array_free(b);
    const c = try logicalSsmCapture(stream, &entries[2]);
    defer _ = mlx.mlx_array_free(c);
    try testing.expect(try qsaArraysAllEqual(a, b, stream));
    try testing.expect(!try qsaArraysAllEqual(a, c, stream));
    const changed_final = mlx.mlx_array_new_data(&[_]f32{34}, &[_]c_int{ 1, 1, 1, 1 }, 4, .float32);
    defer _ = mlx.mlx_array_free(changed_final);
    entries[1].ssm_state = changed_final;
    const d = try logicalSsmCapture(stream, &entries[1]);
    defer _ = mlx.mlx_array_free(d);
    try testing.expect(!try qsaArraysAllEqual(a, d, stream));
}

test "gdn recur FC: TL > 9 resolves via sushi.metallib and matches serial decode bit-for-bit" {
    try mlx.requireGpu();
    try testing.expectEqual(@as(c_int, 2), foldCapFor(0));
    try testing.expectEqual(@as(c_int, 2), foldCapFor(1));
    try testing.expectEqual(@as(c_int, 2), foldCapFor(2));
    try testing.expectEqual(@as(c_int, 4), foldCapFor(3));
    try testing.expectEqual(@as(c_int, 4), foldCapFor(4));
    try testing.expectEqual(@as(c_int, 9), foldCapFor(5));
    try testing.expectEqual(@as(c_int, 9), foldCapFor(9));
    try testing.expectEqual(@as(c_int, 9), foldCapFor(10));
    try testing.expectEqual(@as(c_int, 9), foldCapFor(19));

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const g: Geometry = .{ .hk = 1, .hv = 2, .dk = 128, .dv = 128 };
    const c: c_int = 2 * g.hk * g.dk + g.hv * g.dv;

    const randArr = struct {
        fn make(r: std.Random, shape: []const c_int, dtype: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try testing.allocator.alloc(f32, n);
            defer testing.allocator.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * 0.5;
            const a32 = try mlx.newData(buf.ptr, shape, .float32);
            defer _ = mlx.mlx_array_free(a32);
            if (dtype == .float32) {
                var copy = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(copy);
                try mlx.check(mlx.mlx_astype(&copy, a32, .float32, st));
                return copy;
            }
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, a32, dtype, st));
            return out;
        }
    }.make;

    // Cover 2-chunk (TL = 10 = 9+1, TL = 18 = 9+9 exact multiple) and 3-chunk (TL = 19 = 9+9+1),
    // plus both GATE_F32=1/StT=f32 and GATE_F32=0/StT=bf16.
    const Case = struct { tl: c_int, state: mlx.mlx_dtype, gate: mlx.mlx_dtype, seed: u64 };
    const cases = [_]Case{
        .{ .tl = 19, .state = .float32, .gate = .float32, .seed = 0x71_19 },
        .{ .tl = 19, .state = .bfloat16, .gate = .bfloat16, .seed = 0x71_1A },
        .{ .tl = 18, .state = .float32, .gate = .bfloat16, .seed = 0x71_18 },
        .{ .tl = 10, .state = .bfloat16, .gate = .float32, .seed = 0x71_10 },
    };

    const k_cap = try makeKernel("sushi_gdn_decode_recur_seq", &.{ "y", "conv_out", "state_out", "state_seq" }, K1S_SOURCE);
    defer _ = mlx.mlx_fast_metal_kernel_free(k_cap);
    const k_nocap = try makeKernel("sushi_gdn_decode_recur_seq_nocap", &.{ "y", "conv_out", "state_out" }, K1S_NOCAP_SOURCE);
    defer _ = mlx.mlx_fast_metal_kernel_free(k_nocap);
    const f_ins_n = [_][*:0]const u8{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "z", "norm_w", "eps" };
    const f_outs_n = [_][*:0]const u8{ "gated", "conv_out", "state_out", "state_seq", "conv_in" };
    const fiv = mlx.mlx_vector_string_new_data(&f_ins_n, f_ins_n.len);
    defer _ = mlx.mlx_vector_string_free(fiv);
    const fov = mlx.mlx_vector_string_new_data(&f_outs_n, f_outs_n.len);
    defer _ = mlx.mlx_vector_string_free(fov);
    const fk = mlx.mlx_fast_metal_kernel_new("sushi_gdn_verify_fold", fiv, fov, K1S_FOLD_SOURCE, HEADER, true, false);
    if (fk.ctx == null) return error.MetalKernelCompileFailed;
    defer _ = mlx.mlx_fast_metal_kernel_free(fk);

    var fold_noted = false;
    for (cases) |tc| {
        const tl = tc.tl;
        const tlu: usize = @intCast(tl);
        var prng = std.Random.DefaultPrng.init(tc.seed);
        const rnd = prng.random();

        const qkv = try randArr(rnd, &.{ 1, tl, c }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(qkv);
        const a_in = try randArr(rnd, &.{ 1, tl, g.hv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(a_in);
        const b_in = try randArr(rnd, &.{ 1, tl, g.hv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(b_in);
        const conv_state = try randArr(rnd, &.{ 1, 3, c }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(conv_state);
        const state_in = try randArr(rnd, &.{ 1, g.hv, g.dv, g.dk }, tc.state, s);
        defer _ = mlx.mlx_array_free(state_in);
        const conv_w = try randArr(rnd, &.{ c, 4, 1 }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(conv_w);
        const A_log = try randArr(rnd, &.{g.hv}, .float32, s);
        defer _ = mlx.mlx_array_free(A_log);
        const dt_bias = try randArr(rnd, &.{g.hv}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(dt_bias);
        const q_scale = try randArr(rnd, &.{}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(q_scale);
        const k_scale = try randArr(rnd, &.{}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(k_scale);
        const z = try randArr(rnd, &.{ 1, tl, g.hv * g.dv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(z);
        const norm_w = try randArr(rnd, &.{g.dv}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(norm_w);
        const eps = try mlx.newFloat(1e-6);
        defer _ = mlx.mlx_array_free(eps);

        // Reference: tl serial single-token steps via step(t_len = 1).
        var cur_conv = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&cur_conv, conv_state));
        defer _ = mlx.mlx_array_free(cur_conv);
        var cur_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&cur_state, state_in));
        defer _ = mlx.mlx_array_free(cur_state);
        var ys: [19]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (ys) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_array_free(arr);
        };
        var seq_states: [18]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (seq_states) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_array_free(arr);
        };
        for (0..tlu) |ti| {
            const t_i: c_int = @intCast(ti);
            const q1 = try rowsOf(qkv, t_i, t_i + 1, s);
            defer _ = mlx.mlx_array_free(q1);
            const a1 = try rowsOf(a_in, t_i, t_i + 1, s);
            defer _ = mlx.mlx_array_free(a1);
            const b1 = try rowsOf(b_in, t_i, t_i + 1, s);
            defer _ = mlx.mlx_array_free(b1);
            var r = (try step(g, 1, .{
                .qkv = q1,
                .a = a1,
                .b = b1,
                .conv_state = cur_conv,
                .ssm_state = cur_state,
                .conv_w = conv_w,
                .A_log = A_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .gate_dtype = tc.gate,
            }, false, s)) orelse return error.GdnStepDeclined;
            defer r.deinit();
            ys[ti] = r.y;
            r.y = .{ .ctx = null };
            _ = mlx.mlx_array_free(cur_conv);
            cur_conv = r.conv_state;
            r.conv_state = .{ .ctx = null };
            _ = mlx.mlx_array_free(cur_state);
            cur_state = r.ssm_state;
            r.ssm_state = .{ .ctx = null };
            if (ti + 1 < tlu) {
                seq_states[ti] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&seq_states[ti], cur_state));
            }
        }
        const y_vec = mlx.mlx_vector_array_new_data(&ys, tlu);
        defer _ = mlx.mlx_vector_array_free(y_vec);
        var ref_y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_y);
        try mlx.check(mlx.mlx_concatenate_axis(&ref_y, y_vec, 1, s));

        // Zero MLX fallback during all Cooler dispatches (proves precompiled sushi.metallib resolution).
        const mlx_before = mlx.engine.mlxCalls();

        const ins10 = [_]mlx.mlx_array{ qkv, a_in, b_in, conv_state, state_in, conv_w, A_log, dt_bias, q_scale, k_scale };
        const v10 = mlx.mlx_vector_array_new_data(&ins10, ins10.len);
        defer _ = mlx.mlx_vector_array_free(v10);
        for ([_]bool{ true, false }) |cap| {
            const cfg = try buildConfig(g, tl, tc.state, tc.gate, cap, 1);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, if (cap) k_cap else k_nocap, v10, cfg, s));
            var got_y = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_y);
            var got_conv = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_conv);
            var got_st = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_st);
            try mlx.check(mlx.mlx_vector_array_get(&got_y, ov, 0));
            try mlx.check(mlx.mlx_vector_array_get(&got_conv, ov, 1));
            try mlx.check(mlx.mlx_vector_array_get(&got_st, ov, 2));
            try testing.expect(try qsaArraysAllEqual(got_y, ref_y, s));
            try testing.expect(try qsaArraysAllEqual(got_conv, cur_conv, s));
            try testing.expect(try qsaArraysAllEqual(got_st, cur_state, s));
            if (cap) {
                var got_seq = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(got_seq);
                try mlx.check(mlx.mlx_vector_array_get(&got_seq, ov, 3));
                // Check every chunk boundary and final captured step: 0, 8, 9, tl-2.
                for ([_]usize{ 0, 8, 9, tlu - 2 }) |chk| {
                    if (chk + 1 >= tlu) continue;
                    const ci: c_int = @intCast(chk);
                    var sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sl);
                    try mlx.check(mlx.mlx_slice(&sl, got_seq, &[_]c_int{ ci, 0, 0, 0, 0 }, 5, &[_]c_int{ ci + 1, 1, g.hv, g.dv, g.dk }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
                    var rsh = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(rsh);
                    try mlx.check(mlx.mlx_reshape(&rsh, sl, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, s));
                    try testing.expect(try qsaArraysAllEqual(rsh, seq_states[chk], s));
                }
            }
        }

        // Verify fold at TL (CAP = 9 -> 2 or 3 chunks).
        const fcfg = try buildFoldConfig(.{ .g = g, .swish = true, .nt = FOLD_NT, .state = tc.state, .gate = tc.gate, .a_log = .float32 }, tl);
        defer _ = mlx.mlx_fast_metal_kernel_config_free(fcfg);
        const ins13 = [_]mlx.mlx_array{ qkv, a_in, b_in, conv_state, state_in, conv_w, A_log, dt_bias, q_scale, k_scale, z, norm_w, eps };
        const v13 = mlx.mlx_vector_array_new_data(&ins13, ins13.len);
        defer _ = mlx.mlx_vector_array_free(v13);
        var f_out = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(f_out);
        // A GPU that grants the fold fewer than FOLD_NT threads a group is not served it (`stepFold` declines the
        // launch there, as an M1 Max's 832 does): the two recurrence kernels are held above, the fold's part said.
        mlx.expected_refusal = "Thread group size";
        const fold_rc = mlx.mlx_fast_metal_kernel_apply(&f_out, fk, v13, fcfg, s);
        mlx.expected_refusal = null;
        if (fold_rc != 0) {
            if (!mlx.takeErrorIf("Thread group size")) return error.MlxError;
            try testing.expectEqual(mlx_before, mlx.engine.mlxCalls());
            if (!fold_noted) @import("../test_note.zig").notePartSkipped("the verify fold: this GPU grants it fewer than 1,024 threads a group");
            fold_noted = true;
            continue;
        }
        var f_gated = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f_gated);
        var f_conv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f_conv);
        var f_st = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f_st);
        var f_seq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f_seq);
        var f_cin = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f_cin);
        try mlx.check(mlx.mlx_vector_array_get(&f_gated, f_out, 0));
        try mlx.check(mlx.mlx_vector_array_get(&f_conv, f_out, 1));
        try mlx.check(mlx.mlx_vector_array_get(&f_st, f_out, 2));
        try mlx.check(mlx.mlx_vector_array_get(&f_seq, f_out, 3));
        try mlx.check(mlx.mlx_vector_array_get(&f_cin, f_out, 4));
        try testing.expect(try qsaArraysAllEqual(f_conv, cur_conv, s));
        try testing.expect(try qsaArraysAllEqual(f_st, cur_state, s));
        for ([_]usize{ 0, 8, 9, tlu - 2 }) |chk| {
            if (chk + 1 >= tlu) continue;
            const ci: c_int = @intCast(chk);
            var f_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f_sl);
            try mlx.check(mlx.mlx_slice(&f_sl, f_seq, &[_]c_int{ ci, 0, 0, 0, 0 }, 5, &[_]c_int{ ci + 1, 1, g.hv, g.dv, g.dk }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
            var f_rsh = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f_rsh);
            try mlx.check(mlx.mlx_reshape(&f_rsh, f_sl, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, s));
            try testing.expect(try qsaArraysAllEqual(f_rsh, seq_states[chk], s));
        }
        const cin_parts = [_]mlx.mlx_array{ conv_state, qkv };
        const cin_vec = mlx.mlx_vector_array_new_data(&cin_parts, cin_parts.len);
        defer _ = mlx.mlx_vector_array_free(cin_vec);
        var ref_cin = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_cin);
        try mlx.check(mlx.mlx_concatenate_axis(&ref_cin, cin_vec, 1, s));
        try testing.expect(try qsaArraysAllEqual(f_cin, ref_cin, s));
        // All three GDN FC kernels (recur_seq, recur_seq_nocap, verify_fold) ran strictly on Cooler.
        try testing.expectEqual(mlx_before, mlx.engine.mlxCalls());

        // Verify gated across all chunk boundaries via gdnNormGateFused on ref_y (serial reference),
        // chunked in <= 9-row slices so every tl (including 10, 18, 19) hits the decode normgate arm.
        const qgdn = @import("qwen4_gdn.zig");
        var g_parts: [3]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (g_parts) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_array_free(arr);
        };
        var n_parts: usize = 0;
        var r0: c_int = 0;
        while (r0 < tl) : (r0 += 9) {
            const r1 = @min(tl, r0 + 9);
            var ry = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ry);
            try mlx.check(mlx.mlx_slice(&ry, ref_y, &[_]c_int{ 0, r0, 0, 0 }, 4, &[_]c_int{ 1, r1, g.hv, g.dv }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            const rz = try rowsOf(z, r0, r1, s);
            defer _ = mlx.mlx_array_free(rz);
            g_parts[n_parts] = (try qgdn.gdnNormGateFused(s, ry, rz, 0, g.hv * g.dv, norm_w, eps, true, g.hv, g.dv, 1, r1 - r0)) orelse return error.FusedDeclined;
            n_parts += 1;
        }
        const gp_vec = mlx.mlx_vector_array_new_data(&g_parts, n_parts);
        defer _ = mlx.mlx_vector_array_free(gp_vec);
        var ref_gated = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_gated);
        try mlx.check(mlx.mlx_concatenate_axis(&ref_gated, gp_vec, 1, s));
        try testing.expect(try qsaArraysAllEqual(f_gated, ref_gated, s));
    }

    // Verify maxTotalThreadsPerThreadgroup on the specialized FC pipelines (CAP in {2, 4, 9}, NSG in {1, 8}, HC).
    const catalog = @import("../metallib_catalog.zig");
    const stock = @import("../tensor/stock.zig");
    const metal_mod = @import("../metal.zig");
    const vf_in = [_]catalog.RuntimeInput{
        .{ .name = "qkv", .dtype = .bfloat16 },
        .{ .name = "a_in", .dtype = .bfloat16 },
        .{ .name = "b_in", .dtype = .bfloat16 },
        .{ .name = "conv_state", .dtype = .bfloat16 },
        .{ .name = "state_in", .dtype = .float32 },
        .{ .name = "conv_w", .dtype = .bfloat16 },
        .{ .name = "A_log", .dtype = .float32 },
        .{ .name = "dt_bias", .dtype = .bfloat16 },
        .{ .name = "q_scale", .dtype = .bfloat16, .scalar = true },
        .{ .name = "k_scale", .dtype = .bfloat16, .scalar = true },
        .{ .name = "z", .dtype = .bfloat16 },
        .{ .name = "norm_w", .dtype = .bfloat16 },
        .{ .name = "eps", .dtype = .float32, .scalar = true },
    };
    const vf_out = [_]catalog.Dtype{ .bfloat16, .bfloat16, .float32, .float32, .bfloat16 };
    for ([_]i32{ 2, 4, 9 }) |cap_v| {
        var res: catalog.Resolved = .{};
        try testing.expect(catalog.resolve("sushi_gdn_verify_fold", &vf_in, &vf_out, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "StT", .value = .{ .dtype = .float32 } },
            .{ .name = "GATE_F32", .value = .{ .int = 1 } },
            .{ .name = "HK", .value = .{ .int = 1 } },
            .{ .name = "HV", .value = .{ .int = 2 } },
            .{ .name = "DK", .value = .{ .int = 128 } },
            .{ .name = "DV", .value = .{ .int = 128 } },
            .{ .name = "C", .value = .{ .int = 512 } },
            .{ .name = "NT", .value = .{ .int = FOLD_NT } },
            .{ .name = "SPLIT", .value = .{ .int = 1 } },
            .{ .name = "CAP", .value = .{ .int = cap_v } },
            .{ .name = "TL", .value = .{ .int = cap_v } },
            .{ .name = "SWISH", .value = .{ .int = 1 } },
        }, &res));
        var ints_fc: [catalog.max_fc_ints]metal_mod.IntConstant = undefined;
        for (res.intSlice(), 0..) |ci, i| ints_fc[i] = .{ .index = ci.index, .value = ci.value };
        const p = try stock.kernelConstants(res.fnName(), res.hashKey(), &.{}, ints_fc[0..res.n_ints]);
        try testing.expect(p.max_threads >= 640);
    }
    const qp_in = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "k", .dtype = .uint32 },
        .{ .name = "v", .dtype = .uint32 },
        .{ .name = "scl", .dtype = .float32 },
        .{ .name = "blocks", .dtype = .int32 },
        .{ .name = "ksc", .dtype = .bfloat16 },
        .{ .name = "kbi", .dtype = .bfloat16 },
        .{ .name = "vsc", .dtype = .bfloat16 },
        .{ .name = "vbi", .dtype = .bfloat16 },
    };
    const qp_out = [_]catalog.Dtype{.bfloat16};
    for ([_]i32{ 1, 2, 8 }) |nsg_v| {
        var res: catalog.Resolved = .{};
        try testing.expect(catalog.resolve("sushi_attn_qsa256_packed", &qp_in, &qp_out, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "NSG", .value = .{ .int = nsg_v } },
            .{ .name = "BK", .value = .{ .int = 32 } },
            .{ .name = "RATIO", .value = .{ .int = 4 } },
            .{ .name = "BITS", .value = .{ .int = 3 } },
            .{ .name = "GS", .value = .{ .int = 64 } },
        }, &res));
        var ints_fc: [catalog.max_fc_ints]metal_mod.IntConstant = undefined;
        for (res.intSlice(), 0..) |ci, i| ints_fc[i] = .{ .index = ci.index, .value = ci.value };
        const p = try stock.kernelConstants(res.fnName(), res.hashKey(), &.{}, ints_fc[0..res.n_ints]);
        try testing.expect(p.max_threads >= @as(usize, @intCast(nsg_v)) * 32);
    }

    // Relocated trunk GDN step kernels: valid Dk + KDA (InT=f32, BT=bf16) + OOB rejection + PSO occupancy.
    const gdn_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .float32 },
        .{ .name = "k", .dtype = .float32 },
        .{ .name = "v", .dtype = .float32 },
        .{ .name = "g", .dtype = .float32 },
        .{ .name = "beta", .dtype = .bfloat16 },
        .{ .name = "state_in", .dtype = .float32 },
        .{ .name = "T", .dtype = .int32, .scalar = true },
    };
    const gdn_ok = [_]catalog.RuntimeTarg{
        .{ .name = "InT", .value = .{ .dtype = .float32 } },
        .{ .name = "StT", .value = .{ .dtype = .float32 } },
        .{ .name = "OutT", .value = .{ .dtype = .float32 } },
        .{ .name = "Dk", .value = .{ .int = 128 } },
        .{ .name = "Dv", .value = .{ .int = 128 } },
        .{ .name = "Hk", .value = .{ .int = 16 } },
        .{ .name = "Hv", .value = .{ .int = 48 } },
    };
    {
        var res: catalog.Resolved = .{};
        try testing.expect(catalog.resolve("gated_delta_step_vec", &gdn_ins, &.{ .float32, .float32 }, &gdn_ok, &res));
        var ints_fc: [catalog.max_fc_ints]metal_mod.IntConstant = undefined;
        for (res.intSlice(), 0..) |ci, i| ints_fc[i] = .{ .index = ci.index, .value = ci.value };
        const p = try stock.kernelConstants(res.fnName(), res.hashKey(), &.{}, ints_fc[0..res.n_ints]);
        try testing.expect(p.max_threads >= 640);
    }
    const gdn_seq_ins = gdn_ins ++ [_]catalog.RuntimeInput{
        .{ .name = "seq_stride", .dtype = .int32, .scalar = true },
    };
    var gdn_seq_ok = gdn_ok;
    gdn_seq_ok[2] = .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } };
    {
        var res: catalog.Resolved = .{};
        try testing.expect(catalog.resolve("gated_delta_step_seq_vec", &gdn_seq_ins, &.{ .bfloat16, .float32, .float32 }, &gdn_seq_ok, &res));
        var ints_fc: [catalog.max_fc_ints]metal_mod.IntConstant = undefined;
        for (res.intSlice(), 0..) |ci, i| ints_fc[i] = .{ .index = ci.index, .value = ci.value };
        const p = try stock.kernelConstants(res.fnName(), res.hashKey(), &.{}, ints_fc[0..res.n_ints]);
        try testing.expect(p.max_threads >= 640);
    }
    for ([_][3]i32{ .{ 288, 16, 48 }, .{ 48, 16, 48 }, .{ 128, 16, 50 } }) |bad| {
        var res: catalog.Resolved = .{};
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "InT", .value = .{ .dtype = .float32 } },
            .{ .name = "StT", .value = .{ .dtype = .float32 } },
            .{ .name = "OutT", .value = .{ .dtype = .float32 } },
            .{ .name = "Dk", .value = .{ .int = bad[0] } },
            .{ .name = "Dv", .value = .{ .int = 128 } },
            .{ .name = "Hk", .value = .{ .int = bad[1] } },
            .{ .name = "Hv", .value = .{ .int = bad[2] } },
        };
        try testing.expect(!catalog.resolve("gated_delta_step_vec", &gdn_ins, &.{ .float32, .float32 }, &targs, &res));
    }
}

fn expectPairsAllEqual(pairs: []const [2]mlx.mlx_array, st: mlx.mlx_stream) !void {
    var eqs: [4]mlx.mlx_array = @splat(mlx.mlx_array_new());
    try testing.expect(pairs.len <= eqs.len);
    defer for (eqs) |e| {
        if (e.ctx != null) _ = mlx.mlx_array_free(e);
    };
    var alls: [4]mlx.mlx_array = @splat(mlx.mlx_array_new());
    defer for (alls) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    for (pairs, 0..) |pair, i| {
        try testing.expectEqual(mlx.mlx_array_ndim(pair[0]), mlx.mlx_array_ndim(pair[1]));
        try testing.expectEqual(mlx.mlx_array_dtype(pair[0]), mlx.mlx_array_dtype(pair[1]));
        try testing.expectEqualSlices(c_int, mlx.getShape(pair[0]), mlx.getShape(pair[1]));
        try mlx.check(mlx.mlx_equal(&eqs[i], pair[0], pair[1], st));
        try mlx.check(mlx.mlx_all(&alls[i], eqs[i], false, st));
    }
    const vec = mlx.mlx_vector_array_new_data(&alls, pairs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    for (pairs, 0..) |_, i| {
        var ok: bool = false;
        try mlx.check(mlx.mlx_array_item_bool(&ok, alls[i]));
        try testing.expect(ok);
    }
}

test "gdn decode fold and verify nocap fold match unfolded recur + normgate + conv_in bit-for-bit" {
    try mlx.requireGpu();
    const qgdn = @import("qwen4_gdn.zig");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x6D4F01D);
    const rnd = prng.random();

    const g: Geometry = .{ .hk = 2, .hv = 4, .dk = 128, .dv = 128 };
    const c: c_int = 2 * g.hk * g.dk + g.hv * g.dv;
    const randArr = struct {
        fn f(a: std.mem.Allocator, r: std.Random, st: mlx.mlx_stream, shape: []const c_int, dt: mlx.mlx_dtype, scale: f32, off: f32) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            if (dt == .bfloat16) {
                const b16 = try a.alloc(u16, n);
                defer a.free(b16);
                for (b16) |*v| {
                    const bits: u32 = @bitCast((r.float(f32) - 0.5) * scale + off);
                    v.* = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
                }
                _ = st;
                return mlx.mlx_array_new_data(b16.ptr, shape.ptr, @intCast(shape.len), .bfloat16);
            }
            const buf = try a.alloc(f32, n);
            defer a.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * scale + off;
            _ = st;
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
        }
    }.f;

    const streams = [_]mlx.mlx_stream{ mlx.engine.stream(), mlx.gpuStream() };
    const dt_arms = [_][2]mlx.mlx_dtype{
        .{ .bfloat16, .float32 }, // live --qwen-gdn 16 (bf16 state, f32 decay gate)
        .{ .bfloat16, .bfloat16 },
        .{ .float32, .float32 },
    };
    for (streams) |s| {
        const scope = mlx.engine.enter(s);
        defer scope.end();
        const q_scale = try randArr(allocator, rnd, s, &.{}, .bfloat16, 0.1, 0.25);
        defer _ = mlx.mlx_array_free(q_scale);
        const k_scale = try randArr(allocator, rnd, s, &.{}, .bfloat16, 0.1, 0.5);
        defer _ = mlx.mlx_array_free(k_scale);
        const eps = try mlx.newFloat(1e-6);
        defer _ = mlx.mlx_array_free(eps);

        const conv_state = try randArr(allocator, rnd, s, &.{ 1, 3, c }, .bfloat16, 1.5, 0.0);
        defer _ = mlx.mlx_array_free(conv_state);
        const conv_w = try randArr(allocator, rnd, s, &.{ c, 4, 1 }, .bfloat16, 0.5, 0.0);
        defer _ = mlx.mlx_array_free(conv_w);
        const a_log = try randArr(allocator, rnd, s, &.{g.hv}, .float32, 1.0, -1.0);
        defer _ = mlx.mlx_array_free(a_log);
        const dt_bias = try randArr(allocator, rnd, s, &.{g.hv}, .bfloat16, 0.5, 0.0);
        defer _ = mlx.mlx_array_free(dt_bias);
        const norm_w = try randArr(allocator, rnd, s, &.{g.dv}, .bfloat16, 0.5, 1.0);
        defer _ = mlx.mlx_array_free(norm_w);
        const ssm_state_bf16 = try randArr(allocator, rnd, s, &.{ 1, g.hv, g.dv, g.dk }, .bfloat16, 0.5, 0.0);
        defer _ = mlx.mlx_array_free(ssm_state_bf16);
        const ssm_state_f32 = try randArr(allocator, rnd, s, &.{ 1, g.hv, g.dv, g.dk }, .float32, 0.5, 0.0);
        defer _ = mlx.mlx_array_free(ssm_state_f32);
        const qkv1 = try randArr(allocator, rnd, s, &.{ 1, 1, c }, .bfloat16, 1.5, 0.0);
        defer _ = mlx.mlx_array_free(qkv1);
        const a1 = try randArr(allocator, rnd, s, &.{ 1, 1, g.hv }, .bfloat16, 1.0, 0.0);
        defer _ = mlx.mlx_array_free(a1);
        const b1 = try randArr(allocator, rnd, s, &.{ 1, 1, g.hv }, .bfloat16, 1.0, 0.0);
        defer _ = mlx.mlx_array_free(b1);
        const z1 = try randArr(allocator, rnd, s, &.{ 1, 1, g.hv * g.dv }, .bfloat16, 2.0, 0.0);
        defer _ = mlx.mlx_array_free(z1);
        const t_lens = [_]c_int{ 2, 3, 4, 9 };
        var qkv_t: [t_lens.len]mlx.mlx_array = @splat(mlx.mlx_array_new());
        defer for (qkv_t) |v| {
            if (v.ctx != null) _ = mlx.mlx_array_free(v);
        };
        var a_t: [t_lens.len]mlx.mlx_array = @splat(mlx.mlx_array_new());
        defer for (a_t) |v| {
            if (v.ctx != null) _ = mlx.mlx_array_free(v);
        };
        var b_t: [t_lens.len]mlx.mlx_array = @splat(mlx.mlx_array_new());
        defer for (b_t) |v| {
            if (v.ctx != null) _ = mlx.mlx_array_free(v);
        };
        var z_t: [t_lens.len]mlx.mlx_array = @splat(mlx.mlx_array_new());
        defer for (z_t) |v| {
            if (v.ctx != null) _ = mlx.mlx_array_free(v);
        };
        for (t_lens, 0..) |t_len, ti| {
            qkv_t[ti] = try randArr(allocator, rnd, s, &.{ 1, t_len, c }, .bfloat16, 1.5, 0.0);
            a_t[ti] = try randArr(allocator, rnd, s, &.{ 1, t_len, g.hv }, .bfloat16, 1.0, 0.0);
            b_t[ti] = try randArr(allocator, rnd, s, &.{ 1, t_len, g.hv }, .bfloat16, 1.0, 0.0);
            z_t[ti] = try randArr(allocator, rnd, s, &.{ 1, t_len, g.hv * g.dv }, .bfloat16, 2.0, 0.0);
        }

        const nts: []const c_int = if (mlx.engine.isStream(s)) &.{ 512, 256 } else &.{512};
        for (nts) |nt| {
            fold_nocap_nt_override = nt;
            defer fold_nocap_nt_override = null;
            for (dt_arms) |dts| {
                const st_dt = dts[0];
                const gate_dt = dts[1];
                for ([_]bool{ false, true }) |swish| {
                    if (nt == 256 and swish) continue;
                    const ssm_state = if (st_dt == .bfloat16) ssm_state_bf16 else ssm_state_f32;

                    // S=1 decode fold vs step + gdnNormGateFused
                    {
                        const qkv = qkv1;
                        const a_in = a1;
                        const b_in = b1;
                        const z = z1;
                        const in = Inputs{ .qkv = qkv, .a = a_in, .b = b_in, .conv_state = conv_state, .ssm_state = ssm_state, .conv_w = conv_w, .A_log = a_log, .dt_bias = dt_bias, .q_scale = q_scale, .k_scale = k_scale, .gate_dtype = gate_dt };

                        var ref = (try step(g, 1, in, false, s)) orelse return error.GdnStepDeclined;
                        defer ref.deinit();
                        const ref_gated = (try qgdn.gdnNormGateFused(s, ref.y, z, 0, g.hv * g.dv, norm_w, eps, swish, g.hv, g.dv, 1, 1)) orelse return error.GdnNormGateDeclined;
                        defer _ = mlx.mlx_array_free(ref_gated);
                        var got = (try stepFoldDecode(g, in, z, norm_w, eps, swish, s)) orelse return error.GdnFoldDecodeDeclined;
                        defer got.deinit();

                        try expectPairsAllEqual(&.{ .{ ref_gated, got.gated }, .{ ref.conv_state, got.conv_state }, .{ ref.ssm_state, got.ssm_state } }, s);
                    }

                    // S=2,3,4,9 verify nocap fold vs step(nocap) + gdnNormGateFused + concat2 + replayState
                    for (t_lens, 0..) |t_len, ti| {
                        const qkv = qkv_t[ti];
                        const a_in = a_t[ti];
                        const b_in = b_t[ti];
                        const z = z_t[ti];
                        const in = Inputs{ .qkv = qkv, .a = a_in, .b = b_in, .conv_state = conv_state, .ssm_state = ssm_state, .conv_w = conv_w, .A_log = a_log, .dt_bias = dt_bias, .q_scale = q_scale, .k_scale = k_scale, .gate_dtype = gate_dt };

                        var ref = (try step(g, t_len, in, false, s)) orelse return error.GdnStepDeclined;
                        defer ref.deinit();
                        const ref_gated = (try qgdn.gdnNormGateFused(s, ref.y, z, 0, g.hv * g.dv, norm_w, eps, swish, g.hv, g.dv, 1, t_len)) orelse return error.GdnNormGateDeclined;
                        defer _ = mlx.mlx_array_free(ref_gated);
                        var ref_cin = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(ref_cin);
                        const parts = [_]mlx.mlx_array{ conv_state, qkv };
                        const pvec = mlx.mlx_vector_array_new_data(&parts, 2);
                        defer _ = mlx.mlx_vector_array_free(pvec);
                        try mlx.check(mlx.mlx_concatenate_axis(&ref_cin, pvec, 1, s));

                        var got = (try stepFoldNocap(g, t_len, in, z, norm_w, eps, swish, s)) orelse return error.GdnFoldNocapDeclined;
                        defer got.deinit();

                        try expectPairsAllEqual(&.{ .{ ref_gated, got.gated }, .{ ref.conv_state, got.conv_state }, .{ ref.ssm_state, got.ssm_state }, .{ ref_cin, got.conv_input } }, s);

                        // Partial-accept rollback via replayState matches cap-step state_seq[1] bit-for-bit.
                        if (t_len == 4 and nt == 512 and !swish) {
                            var cap_ref = (try step(g, t_len, in, true, s)) orelse return error.GdnStepDeclined;
                            defer cap_ref.deinit();
                            var pre_copy = mlx.mlx_array_new();
                            errdefer _ = mlx.mlx_array_free(pre_copy);
                            try mlx.check(mlx.mlx_array_set(&pre_copy, ssm_state));
                            var rep: Replay = .{};
                            defer rep.deinit();
                            try rep.hold(pre_copy, g, in);
                            pre_copy = .{ .ctx = null };
                            const replayed = try replayState(rep, got.conv_input, 2, s);
                            defer _ = mlx.mlx_array_free(replayed);
                            var want_s2 = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(want_s2);
                            try mlx.check(mlx.mlx_slice(&want_s2, cap_ref.state_seq, &.{ 1, 0, 0, 0, 0 }, 5, &.{ 2, 1, g.hv, g.dv, g.dk }, 5, &.{ 1, 1, 1, 1, 1 }, 5, s));
                            var want_s2_4d = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(want_s2_4d);
                            try mlx.check(mlx.mlx_reshape(&want_s2_4d, want_s2, &.{ 1, g.hv, g.dv, g.dk }, 4, s));
                            try testing.expect(try qsaArraysAllEqual(want_s2_4d, replayed, s));
                        }
                    }
                }
            }
        }
    }
}

test "gdn recur: stepFoldDecode + stepFoldNocap before the seal compiles zero late pipelines on 0-accepted replayState(rows=1)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    // Unique geometry (hk=1, hv=3) and bf16 A_log so 1-row sushi_gdn_decode_recur is compiled
    // solely by makeReplayAhead during warm, never pre-cached by another test.
    const g: Geometry = .{ .hk = 1, .hv = 3, .dk = 128, .dv = 128 };
    const c: c_int = 2 * g.hk * g.dk + g.hv * g.dv;
    const t: c_int = 4;
    const zeros = struct {
        fn f(shape: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_zeros(&out, shape.ptr, shape.len, dt, st));
            return out;
        }
    }.f;

    const qkv = try zeros(&.{ 1, t, c }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(qkv);
    const a_in = try zeros(&.{ 1, t, g.hv }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(a_in);
    const b_in = try zeros(&.{ 1, t, g.hv }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(b_in);
    const z_in = try zeros(&.{ 1, t, g.hv * g.dv }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(z_in);
    const conv_state = try zeros(&.{ 1, 3, c }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv_state);
    const ssm_state = try zeros(&.{ 1, g.hv, g.dv, g.dk }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(ssm_state);
    const conv_w = try zeros(&.{ c, 4, 1 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv_w);
    const a_log = try zeros(&.{g.hv}, .bfloat16, s);
    defer _ = mlx.mlx_array_free(a_log);
    const dt_bias = try zeros(&.{g.hv}, .bfloat16, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    const norm_w = try zeros(&.{g.dv}, .bfloat16, s);
    defer _ = mlx.mlx_array_free(norm_w);
    const q_scale = try zeros(&.{}, .bfloat16, s);
    defer _ = mlx.mlx_array_free(q_scale);
    const k_scale = try zeros(&.{}, .bfloat16, s);
    defer _ = mlx.mlx_array_free(k_scale);
    const eps = try mlx.newFloat(1e-6);
    defer _ = mlx.mlx_array_free(eps);

    const in_full = Inputs{
        .qkv = qkv,
        .a = a_in,
        .b = b_in,
        .conv_state = conv_state,
        .ssm_state = ssm_state,
        .conv_w = conv_w,
        .A_log = a_log,
        .dt_bias = dt_bias,
        .q_scale = q_scale,
        .k_scale = k_scale,
        .gate_dtype = .float32,
    };

    // Warm S=1 via stepFoldDecode (does not run 1-row sushi_gdn_decode_recur)
    // and S=4 via stepFoldNocap (must warm 1..4 replay pipelines via makeReplayAhead).
    {
        const q1 = try rowsOf(qkv, 0, 1, s);
        defer _ = mlx.mlx_array_free(q1);
        const a1 = try rowsOf(a_in, 0, 1, s);
        defer _ = mlx.mlx_array_free(a1);
        const b1 = try rowsOf(b_in, 0, 1, s);
        defer _ = mlx.mlx_array_free(b1);
        const z1 = try rowsOf(z_in, 0, 1, s);
        defer _ = mlx.mlx_array_free(z1);
        var in1 = in_full;
        in1.qkv = q1;
        in1.a = a1;
        in1.b = b1;
        var f1 = (try stepFoldDecode(g, in1, z1, norm_w, eps, false, s)) orelse return error.GdnFoldDecodeDeclined;
        f1.deinit();
    }
    var fnocap = (try stepFoldNocap(g, t, in_full, z_in, norm_w, eps, false, s)) orelse return error.GdnFoldNocapDeclined;
    defer fnocap.deinit();

    var pre_copy = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(pre_copy);
    try mlx.check(mlx.mlx_array_set(&pre_copy, ssm_state));
    var rep: Replay = .{};
    defer rep.deinit();
    try rep.hold(pre_copy, g, in_full);
    pre_copy = .{ .ctx = null };

    mlx.engine.seal(true);
    defer mlx.engine.seal(false);
    const late = mlx.engine.latePipelines();

    // 0-accepted MTP rollback calls replayState(acc + 1 = 1), plus 1-accepted (rows = 2).
    for ([_]c_int{ 1, 2 }) |rows| {
        const st_out = try replayState(rep, fnocap.conv_input, rows, s);
        defer _ = mlx.mlx_array_free(st_out);
        try mlx.check(mlx.mlx_array_eval(st_out));
    }
    try testing.expectEqual(late, mlx.engine.latePipelines());
}

test "gdn decode and verify: packed [1, S, 2*Hv] ab matches split (a, b) bit for bit on MLX and Cooler" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    defer test_support.restoreEngine(was);

    const g = Geometry{ .hk = 2, .hv = 4, .dk = 128, .dv = 128 };
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const t: c_int = 4;

    const randArr = struct {
        fn f(rnd: std.Random, shape: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try testing.allocator.alloc(f32, n);
            defer testing.allocator.free(buf);
            for (buf) |*v| v.* = (rnd.float(f32) - 0.5) * 0.5;
            const raw = try mlx.newData(buf.ptr, shape, .float32);
            if (dt == .float32) return raw;
            defer _ = mlx.mlx_array_free(raw);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, raw, dt, st));
            return out;
        }
    }.f;

    for ([_]bool{ false, true }) |on_engine| {
        mlx.engine.enabled = on_engine;
        const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();
        const scope = if (on_engine) mlx.engine.enter(s) else null;
        defer if (scope) |sc| sc.end();

        var prng = std.Random.DefaultPrng.init(0xab_4200 + @as(u64, @intFromBool(on_engine)));
        const rnd = prng.random();

        const qkv = try randArr(rnd, &.{ 1, t, c }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(qkv);
        const a_in = try randArr(rnd, &.{ 1, t, g.hv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(a_in);
        const b_in = try randArr(rnd, &.{ 1, t, g.hv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(b_in);
        var ab_in = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ab_in);
        {
            const pair = [_]mlx.mlx_array{ a_in, b_in };
            const vec = mlx.mlx_vector_array_new_data(&pair, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&ab_in, vec, 2, s));
        }
        const conv_state = try randArr(rnd, &.{ 1, 3, c }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(conv_state);
        const ssm_state = try randArr(rnd, &.{ 1, g.hv, g.dv, g.dk }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(ssm_state);
        const conv_w = try randArr(rnd, &.{ c, 4, 1 }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(conv_w);
        const a_log = try randArr(rnd, &.{g.hv}, .float32, s);
        defer _ = mlx.mlx_array_free(a_log);
        const dt_bias = try randArr(rnd, &.{g.hv}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(dt_bias);
        const norm_w = try randArr(rnd, &.{g.dv}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(norm_w);
        const z_in = try randArr(rnd, &.{ 1, t, g.hv * g.dv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(z_in);
        const q_scale_f = try mlx.newFloat(1.0 / 128.0);
        defer _ = mlx.mlx_array_free(q_scale_f);
        var q_scale = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_scale);
        try mlx.check(mlx.mlx_astype(&q_scale, q_scale_f, .bfloat16, s));
        const k_scale_f = try mlx.newFloat(1.0 / @sqrt(@as(f32, 128.0)));
        defer _ = mlx.mlx_array_free(k_scale_f);
        var k_scale = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_scale);
        try mlx.check(mlx.mlx_astype(&k_scale, k_scale_f, .bfloat16, s));
        const eps = try mlx.newFloat(1e-6);
        defer _ = mlx.mlx_array_free(eps);

        const in_split = Inputs{
            .qkv = qkv,
            .a = a_in,
            .b = b_in,
            .conv_state = conv_state,
            .ssm_state = ssm_state,
            .conv_w = conv_w,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .gate_dtype = .bfloat16,
        };
        var in_packed = in_split;
        in_packed.a = ab_in;
        in_packed.b = ab_in;

        // S=1 step and stepFoldDecode
        {
            const q1 = try rowsOf(qkv, 0, 1, s);
            defer _ = mlx.mlx_array_free(q1);
            const a1 = try rowsOf(a_in, 0, 1, s);
            defer _ = mlx.mlx_array_free(a1);
            const b1 = try rowsOf(b_in, 0, 1, s);
            defer _ = mlx.mlx_array_free(b1);
            const ab1 = try rowsOf(ab_in, 0, 1, s);
            defer _ = mlx.mlx_array_free(ab1);
            const z1 = try rowsOf(z_in, 0, 1, s);
            defer _ = mlx.mlx_array_free(z1);
            var s1 = in_split;
            s1.qkv = q1;
            s1.a = a1;
            s1.b = b1;
            var p1 = in_packed;
            p1.qkv = q1;
            p1.a = ab1;
            p1.b = ab1;
            const rs = (try step(g, 1, s1, false, s)) orelse return error.TestUnexpectedResult;
            defer rs.deinit();
            const rp = (try step(g, 1, p1, false, s)) orelse return error.TestUnexpectedResult;
            defer rp.deinit();
            try testing.expect(try qsaArraysAllEqual(rs.y, rp.y, s));
            try testing.expect(try qsaArraysAllEqual(rs.ssm_state, rp.ssm_state, s));

            const fs = (try stepFoldDecode(g, s1, z1, norm_w, eps, true, s)) orelse return error.GdnFoldDecodeDeclined;
            defer fs.deinit();
            const fp = (try stepFoldDecode(g, p1, z1, norm_w, eps, true, s)) orelse return error.GdnFoldDecodeDeclined;
            defer fp.deinit();
            try testing.expect(try qsaArraysAllEqual(fs.gated, fp.gated, s));
            try testing.expect(try qsaArraysAllEqual(fs.ssm_state, fp.ssm_state, s));
        }

        // S=4 stepFoldNocap + replayState
        const fns = (try stepFoldNocap(g, t, in_split, z_in, norm_w, eps, true, s)) orelse return error.GdnFoldNocapDeclined;
        defer fns.deinit();
        const fnp = (try stepFoldNocap(g, t, in_packed, z_in, norm_w, eps, true, s)) orelse return error.GdnFoldNocapDeclined;
        defer fnp.deinit();
        try testing.expect(try qsaArraysAllEqual(fns.gated, fnp.gated, s));
        try testing.expect(try qsaArraysAllEqual(fns.conv_state, fnp.conv_state, s));
        try testing.expect(try qsaArraysAllEqual(fns.ssm_state, fnp.ssm_state, s));

        var pre_s = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(pre_s);
        try mlx.check(mlx.mlx_array_set(&pre_s, ssm_state));
        var rep_s: Replay = .{};
        defer rep_s.deinit();
        try rep_s.hold(pre_s, g, in_split);
        pre_s = .{ .ctx = null };

        var pre_p = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(pre_p);
        try mlx.check(mlx.mlx_array_set(&pre_p, ssm_state));
        var rep_p: Replay = .{};
        defer rep_p.deinit();
        try rep_p.hold(pre_p, g, in_packed);
        pre_p = .{ .ctx = null };

        for ([_]c_int{ 1, 2, 3 }) |rows| {
            const st_s = try replayState(rep_s, fns.conv_input, rows, s);
            defer _ = mlx.mlx_array_free(st_s);
            const st_p = try replayState(rep_p, fnp.conv_input, rows, s);
            defer _ = mlx.mlx_array_free(st_p);
            try testing.expect(try qsaArraysAllEqual(st_s, st_p, s));
        }
    }
}

test "gdn_decode direct ring writes match fresh outputs bit-for-bit across decode, verify, and step" {
    try mlx.requireGpu();
    const mlx_pages = @import("../mlx_pages.zig");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var prng = std.Random.DefaultPrng.init(0xD1EC_0001);
    const rnd = prng.random();
    const randArr = struct {
        fn make(r: std.Random, shape: []const c_int, dtype: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try testing.allocator.alloc(f32, n);
            defer testing.allocator.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * 0.5;
            const a32 = try mlx.newData(buf.ptr, shape, .float32);
            defer _ = mlx.mlx_array_free(a32);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, a32, dtype, st));
            return out;
        }
    }.make;
    const g = Geometry{ .hk = 1, .hv = 2, .dk = 128, .dv = 128 };
    const c: c_int = 2 * g.hk * g.dk + g.hv * g.dv;
    const t: c_int = 3;
    const conv_elems: c_int = 3 * c;
    const ssm_elems: c_int = g.hv * g.dv * g.dk;

    const q_scale_f = try mlx.newFloat(1.0 / 128.0);
    defer _ = mlx.mlx_array_free(q_scale_f);
    var q_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_scale);
    try mlx.check(mlx.mlx_astype(&q_scale, q_scale_f, .bfloat16, s));
    const k_scale_f = try mlx.newFloat(1.0 / @sqrt(@as(f32, 128.0)));
    defer _ = mlx.mlx_array_free(k_scale_f);
    var k_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_scale);
    try mlx.check(mlx.mlx_astype(&k_scale, k_scale_f, .bfloat16, s));
    const eps = try mlx.newFloat(1e-6);
    defer _ = mlx.mlx_array_free(eps);

    inline for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |st_dt| {
        const qkv = try randArr(rnd, &.{ 1, t, c }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(qkv);
        const a_in = try randArr(rnd, &.{ 1, t, g.hv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(a_in);
        const b_in = try randArr(rnd, &.{ 1, t, g.hv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(b_in);
        const conv_state = try randArr(rnd, &.{ 1, 3, c }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(conv_state);
        const ssm_state = try randArr(rnd, &.{ 1, g.hv, g.dv, g.dk }, st_dt, s);
        defer _ = mlx.mlx_array_free(ssm_state);
        const conv_w = try randArr(rnd, &.{ c, 4, 1 }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(conv_w);
        const a_log = try randArr(rnd, &.{g.hv}, .float32, s);
        defer _ = mlx.mlx_array_free(a_log);
        const dt_bias = try randArr(rnd, &.{g.hv}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(dt_bias);
        const norm_w = try randArr(rnd, &.{g.dv}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(norm_w);
        const z_in = try randArr(rnd, &.{ 1, t, g.hv * g.dv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(z_in);

        const conv_ring = (try mlx_pages.ringBuffer(&.{ conv_elems, 1 }, .bfloat16, s)).array;
        defer _ = mlx.mlx_array_free(conv_ring);
        const ssm_ring = (try mlx_pages.ringBuffer(&.{ ssm_elems, 1 }, st_dt, s)).array;
        defer _ = mlx.mlx_array_free(ssm_ring);
        const ci_ring = (try mlx_pages.ringBuffer(&.{ (3 + t) * c, 1 }, .bfloat16, s)).array;
        defer _ = mlx.mlx_array_free(ci_ring);
        const seq_ring = (try mlx_pages.ringBuffer(&.{ (t - 1) * ssm_elems, 1 }, st_dt, s)).array;
        defer _ = mlx.mlx_array_free(seq_ring);

        // S=1 stepFoldDecodeInto + stepInto
        {
            const q1 = try rowsOf(qkv, 0, 1, s);
            defer _ = mlx.mlx_array_free(q1);
            const a1 = try rowsOf(a_in, 0, 1, s);
            defer _ = mlx.mlx_array_free(a1);
            const b1 = try rowsOf(b_in, 0, 1, s);
            defer _ = mlx.mlx_array_free(b1);
            const z1 = try rowsOf(z_in, 0, 1, s);
            defer _ = mlx.mlx_array_free(z1);
            const in1 = Inputs{
                .qkv = q1,
                .a = a1,
                .b = b1,
                .conv_state = conv_state,
                .ssm_state = ssm_state,
                .conv_w = conv_w,
                .A_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .gate_dtype = .bfloat16,
            };

            const ref_fd = (try stepFoldDecode(g, in1, z1, norm_w, eps, true, s)) orelse return error.GdnFoldDecodeDeclined;
            defer ref_fd.deinit();
            const dir_fd = (try stepFoldDecodeInto(g, in1, z1, norm_w, eps, true, .{ .conv_out = conv_ring, .ssm_out = ssm_ring }, s)) orelse return error.GdnFoldDecodeDeclined;
            defer dir_fd.deinit();
            try testing.expectEqual(mlx.engine.storeKey(conv_ring), mlx.engine.storeKey(dir_fd.conv_state));
            try testing.expectEqual(mlx.engine.storeKey(ssm_ring), mlx.engine.storeKey(dir_fd.ssm_state));
            try testing.expect(try qsaArraysAllEqual(ref_fd.gated, dir_fd.gated, s));
            try testing.expect(try qsaArraysAllEqual(ref_fd.conv_state, dir_fd.conv_state, s));
            try testing.expect(try qsaArraysAllEqual(ref_fd.ssm_state, dir_fd.ssm_state, s));
        }

        // Reuse the same sole rings after `dir_fd.deinit()` dropped its views.
        {
            const q1 = try rowsOf(qkv, 0, 1, s);
            defer _ = mlx.mlx_array_free(q1);
            const a1 = try rowsOf(a_in, 0, 1, s);
            defer _ = mlx.mlx_array_free(a1);
            const b1 = try rowsOf(b_in, 0, 1, s);
            defer _ = mlx.mlx_array_free(b1);
            const in1 = Inputs{
                .qkv = q1,
                .a = a1,
                .b = b1,
                .conv_state = conv_state,
                .ssm_state = ssm_state,
                .conv_w = conv_w,
                .A_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .gate_dtype = .bfloat16,
            };
            const ref_st = (try step(g, 1, in1, false, s)) orelse return error.TestUnexpectedResult;
            defer ref_st.deinit();
            const dir_st = (try stepInto(g, 1, in1, false, .{ .conv_out = conv_ring, .ssm_out = ssm_ring }, s)) orelse return error.TestUnexpectedResult;
            defer dir_st.deinit();
            try testing.expectEqual(mlx.engine.storeKey(conv_ring), mlx.engine.storeKey(dir_st.conv_state));
            try testing.expectEqual(mlx.engine.storeKey(ssm_ring), mlx.engine.storeKey(dir_st.ssm_state));
            try testing.expect(try qsaArraysAllEqual(ref_st.y, dir_st.y, s));
            try testing.expect(try qsaArraysAllEqual(ref_st.conv_state, dir_st.conv_state, s));
            try testing.expect(try qsaArraysAllEqual(ref_st.ssm_state, dir_st.ssm_state, s));
        }

        // S=3 stepFoldNocapInto
        const in_seq = Inputs{
            .qkv = qkv,
            .a = a_in,
            .b = b_in,
            .conv_state = conv_state,
            .ssm_state = ssm_state,
            .conv_w = conv_w,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .gate_dtype = .bfloat16,
        };
        {
            const ref_nc = (try stepFoldNocap(g, t, in_seq, z_in, norm_w, eps, true, s)) orelse return error.GdnFoldNocapDeclined;
            defer ref_nc.deinit();
            const dir_nc = (try stepFoldNocapInto(g, t, in_seq, z_in, norm_w, eps, true, .{ .conv_out = conv_ring, .ssm_out = ssm_ring, .conv_in = ci_ring }, s)) orelse return error.GdnFoldNocapDeclined;
            defer dir_nc.deinit();
            try testing.expectEqual(mlx.engine.storeKey(conv_ring), mlx.engine.storeKey(dir_nc.conv_state));
            try testing.expectEqual(mlx.engine.storeKey(ssm_ring), mlx.engine.storeKey(dir_nc.ssm_state));
            try testing.expectEqual(mlx.engine.storeKey(ci_ring), mlx.engine.storeKey(dir_nc.conv_input));
            try testing.expect(try qsaArraysAllEqual(ref_nc.gated, dir_nc.gated, s));
            try testing.expect(try qsaArraysAllEqual(ref_nc.conv_state, dir_nc.conv_state, s));
            try testing.expect(try qsaArraysAllEqual(ref_nc.ssm_state, dir_nc.ssm_state, s));
            try testing.expect(try qsaArraysAllEqual(ref_nc.conv_input, dir_nc.conv_input, s));
        }

        // S=3 stepFoldInto (with state_seq capture)
        if (try stepFold(g, t, in_seq, z_in, norm_w, eps, true, s)) |ref_fl| {
            defer ref_fl.deinit();
            const dir_fl = (try stepFoldInto(g, t, in_seq, z_in, norm_w, eps, true, .{ .conv_out = conv_ring, .ssm_out = ssm_ring, .conv_in = ci_ring, .state_seq = seq_ring }, s)) orelse return error.TestUnexpectedResult;
            defer dir_fl.deinit();
            try testing.expectEqual(mlx.engine.storeKey(conv_ring), mlx.engine.storeKey(dir_fl.conv_state));
            try testing.expectEqual(mlx.engine.storeKey(ssm_ring), mlx.engine.storeKey(dir_fl.ssm_state));
            try testing.expectEqual(mlx.engine.storeKey(ci_ring), mlx.engine.storeKey(dir_fl.conv_input));
            try testing.expectEqual(mlx.engine.storeKey(seq_ring), mlx.engine.storeKey(dir_fl.state_seq));
            try testing.expect(try qsaArraysAllEqual(ref_fl.gated, dir_fl.gated, s));
            try testing.expect(try qsaArraysAllEqual(ref_fl.conv_state, dir_fl.conv_state, s));
            try testing.expect(try qsaArraysAllEqual(ref_fl.ssm_state, dir_fl.ssm_state, s));
            try testing.expect(try qsaArraysAllEqual(ref_fl.conv_input, dir_fl.conv_input, s));
            try testing.expect(try qsaArraysAllEqual(ref_fl.state_seq, dir_fl.state_seq, s));
        }
    }
}

test "gdn_decode stepFoldNocapInto direct ab_out: wide (>32, >NT, >K1S_CAP) parity and unpacked safety" {
    try mlx.requireGpu();
    const mlx_pages = @import("../mlx_pages.zig");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var prng = std.Random.DefaultPrng.init(0xAB00_5120);
    const rnd = prng.random();
    const randArr = struct {
        fn make(r: std.Random, shape: []const c_int, dtype: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try testing.allocator.alloc(f32, n);
            defer testing.allocator.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * 0.5;
            const a32 = try mlx.newData(buf.ptr, shape, .float32);
            defer _ = mlx.mlx_array_free(a32);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, a32, dtype, st));
            return out;
        }
    }.make;

    const q_scale_f = try mlx.newFloat(1.0 / 128.0);
    defer _ = mlx.mlx_array_free(q_scale_f);
    var q_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_scale);
    try mlx.check(mlx.mlx_astype(&q_scale, q_scale_f, .bfloat16, s));
    const k_scale_f = try mlx.newFloat(1.0 / @sqrt(@as(f32, 128.0)));
    defer _ = mlx.mlx_array_free(k_scale_f);
    var k_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_scale);
    try mlx.check(mlx.mlx_astype(&k_scale, k_scale_f, .bfloat16, s));
    const eps = try mlx.newFloat(1e-6);
    defer _ = mlx.mlx_array_free(eps);

    // Covers >32 (256), >NT=512 (576), and MAX_SEQ=9 (864).
    const cases = [_]struct { hv: c_int, tl: c_int }{
        .{ .hv = 32, .tl = 4 },
        .{ .hv = 48, .tl = 6 },
        .{ .hv = 48, .tl = MAX_SEQ },
    };
    for (cases) |tc| {
        const g = Geometry{ .hk = 16, .hv = tc.hv, .dk = 128, .dv = 128 };
        const c: c_int = 2 * g.hk * g.dk + g.hv * g.dv;
        const t = tc.tl;
        const nab: c_int = t * 2 * g.hv;

        const qkv = try randArr(rnd, &.{ 1, t, c }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(qkv);
        const ab_packed = try randArr(rnd, &.{ 1, t, 2 * g.hv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(ab_packed);
        const conv_state = try randArr(rnd, &.{ 1, 3, c }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(conv_state);
        const ssm_state = try randArr(rnd, &.{ 1, g.hv, g.dv, g.dk }, .float32, s);
        defer _ = mlx.mlx_array_free(ssm_state);
        const conv_w = try randArr(rnd, &.{ c, 4, 1 }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(conv_w);
        const a_log = try randArr(rnd, &.{g.hv}, .float32, s);
        defer _ = mlx.mlx_array_free(a_log);
        const dt_bias = try randArr(rnd, &.{g.hv}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(dt_bias);
        const norm_w = try randArr(rnd, &.{g.dv}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(norm_w);
        const z_in = try randArr(rnd, &.{ 1, t, g.hv * g.dv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(z_in);

        // Pre-fill ab_ring with sentinel -7.5 so any unwritten lane fails equality immediately.
        const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
        var ab_ring_slot: ?mlx.mlx_array = (try mlx_pages.ringBuffer(&.{ nab, 1 }, .bfloat16, s)).array;
        defer fixed_ring.freeOne(&ab_ring_slot);
        const sent_val = try mlx.newFloat(-7.5);
        defer _ = mlx.mlx_array_free(sent_val);
        var sent_buf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sent_buf);
        try mlx.check(mlx.mlx_full(&sent_buf, &.{ nab, 1 }, 2, sent_val, .bfloat16, s));
        try fixed_ring.writeFixed(&ab_ring_slot, sent_buf, &.{ nab, 1 }, s);
        const ab_ring = ab_ring_slot.?;

        const in_p = Inputs{
            .qkv = qkv,
            .a = ab_packed,
            .b = ab_packed,
            .conv_state = conv_state,
            .ssm_state = ssm_state,
            .conv_w = conv_w,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .gate_dtype = .bfloat16,
        };
        const dir = (try stepFoldNocapInto(g, t, in_p, z_in, norm_w, eps, true, .{ .ab_out = ab_ring }, s)) orelse return error.GdnFoldNocapDeclined;
        defer dir.deinit();
        try testing.expectEqual(mlx.engine.storeKey(ab_ring), mlx.engine.storeKey(dir.ab_out));
        try testing.expect(try qsaArraysAllEqual(ab_packed, dir.ab_out, s));

        // Verify unpacked split inputs with sentinel-filled ab_ring never touch ab_ring or OOB-read.
        if (tc.hv == 32 and tc.tl == 4) {
            try fixed_ring.writeFixed(&ab_ring_slot, sent_buf, &.{ nab, 1 }, s);
            const ab_ring_s = ab_ring_slot.?;
            const a_split = try randArr(rnd, &.{ 1, t, g.hv }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(a_split);
            const b_split = try randArr(rnd, &.{ 1, t, g.hv }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(b_split);
            var in_s = in_p;
            in_s.a = a_split;
            in_s.b = b_split;
            const dir_s = (try stepFoldNocapInto(g, t, in_s, z_in, norm_w, eps, true, .{ .ab_out = ab_ring_s }, s)) orelse return error.GdnFoldNocapDeclined;
            defer dir_s.deinit();
            try testing.expect(mlx.engine.storeKey(ab_ring_s) != mlx.engine.storeKey(dir_s.ab_out));
            try testing.expect(try qsaArraysAllEqual(sent_buf, ab_ring_s, s));
        }
    }
}

test "gdn_decode: stepFoldDecodeSlotsInto matches solo stepFoldDecode bit-for-bit across B=2..4 (Qwen4 and QwenFlash)" {
    const api = @import("../tensor/api.zig");
    try api.requireGpu();
    const s = api.stream();
    const prev_eng = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(prev_eng);
    const scope = api.enter(s);
    defer scope.end();

    var prng = std.Random.DefaultPrng.init(0x6D4F_5107);
    const rnd = prng.random();
    const randArr = struct {
        fn make(r: std.Random, shape: []const c_int, dtype: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var n_el: usize = 1;
            for (shape) |d| n_el *= @intCast(d);
            const buf = try testing.allocator.alloc(f32, n_el);
            defer testing.allocator.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * 0.5;
            const a32 = try mlx.newData(buf.ptr, shape, .float32);
            if (dtype == .float32) return a32;
            defer _ = mlx.mlx_array_free(a32);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, a32, dtype, st));
            return out;
        }
    }.make;
    const q_scale_f = try mlx.newFloat(1.0 / 128.0);
    defer _ = mlx.mlx_array_free(q_scale_f);
    var q_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_scale);
    try mlx.check(mlx.mlx_astype(&q_scale, q_scale_f, .bfloat16, s));
    const k_scale_f = try mlx.newFloat(1.0 / @sqrt(@as(f32, 128.0)));
    defer _ = mlx.mlx_array_free(k_scale_f);
    var k_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_scale);
    try mlx.check(mlx.mlx_astype(&k_scale, k_scale_f, .bfloat16, s));
    const eps = try mlx.newFloat(1e-6);
    defer _ = mlx.mlx_array_free(eps);

    const cases = [_]struct { hk: c_int, hv: c_int, swish: bool, st: mlx.mlx_dtype }{
        .{ .hk = 16, .hv = 32, .swish = true, .st = .float32 }, // Qwen4-35B-A3B
        .{ .hk = 16, .hv = 48, .swish = false, .st = .bfloat16 }, // Qwen3.8-Flash-Next
    };
    for (cases, 0..) |tc, ci| {
        const g = Geometry{ .hk = tc.hk, .hv = tc.hv, .dk = 128, .dv = 128 };
        const c = 2 * g.hk * g.dk + g.hv * g.dv;
        // Exercise both live 3D `[c, 4, 1]` and compact 2D `[c, 4]` conv weights.
        const conv_w = if (ci == 0)
            try randArr(rnd, &.{ c, 4, 1 }, .bfloat16, s)
        else
            try randArr(rnd, &.{ c, 4 }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(conv_w);
        const a_log = try randArr(rnd, &.{g.hv}, .float32, s);
        defer _ = mlx.mlx_array_free(a_log);
        const dt_bias = try randArr(rnd, &.{g.hv}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(dt_bias);
        const norm_w = try randArr(rnd, &.{g.dv}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(norm_w);

        for ([_]usize{ 2, 3, 4 }) |bn| {
            const bn_i: c_int = @intCast(bn);
            const qkv_all = try randArr(rnd, &.{ 1, bn_i, c }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(qkv_all);
            const ab_all = try randArr(rnd, &.{ 1, bn_i, 2 * g.hv }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(ab_all);
            const z_all = try randArr(rnd, &.{ 1, bn_i, g.hv * g.dv }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(z_all);

            var conv_ins: [GDN_FOLD_SLOTS_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
            var ssm_ins: [GDN_FOLD_SLOTS_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
            var solo_gated: [GDN_FOLD_SLOTS_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
            var solo_conv: [GDN_FOLD_SLOTS_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
            var solo_ssm: [GDN_FOLD_SLOTS_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
            defer for (0..bn) |i| {
                if (conv_ins[i].ctx != null) _ = mlx.mlx_array_free(conv_ins[i]);
                if (ssm_ins[i].ctx != null) _ = mlx.mlx_array_free(ssm_ins[i]);
                if (solo_gated[i].ctx != null) _ = mlx.mlx_array_free(solo_gated[i]);
                if (solo_conv[i].ctx != null) _ = mlx.mlx_array_free(solo_conv[i]);
                if (solo_ssm[i].ctx != null) _ = mlx.mlx_array_free(solo_ssm[i]);
            };

            for (0..bn) |i| {
                conv_ins[i] = try randArr(rnd, &.{ 1, 3, c }, .bfloat16, s);
                ssm_ins[i] = try randArr(rnd, &.{ 1, g.hv, g.dv, g.dk }, tc.st, s);
                const ii: c_int = @intCast(i);
                var qkv_i = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qkv_i);
                try mlx.check(mlx.mlx_slice(&qkv_i, qkv_all, &.{ 0, ii, 0 }, 3, &.{ 1, ii + 1, c }, 3, &.{ 1, 1, 1 }, 3, s));
                var ab_i = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ab_i);
                try mlx.check(mlx.mlx_slice(&ab_i, ab_all, &.{ 0, ii, 0 }, 3, &.{ 1, ii + 1, 2 * g.hv }, 3, &.{ 1, 1, 1 }, 3, s));
                var z_i = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(z_i);
                try mlx.check(mlx.mlx_slice(&z_i, z_all, &.{ 0, ii, 0 }, 3, &.{ 1, ii + 1, g.hv * g.dv }, 3, &.{ 1, 1, 1 }, 3, s));
                const solo = (try stepFoldDecode(g, .{
                    .qkv = qkv_i,
                    .a = ab_i,
                    .b = ab_i,
                    .conv_state = conv_ins[i],
                    .ssm_state = ssm_ins[i],
                    .conv_w = conv_w,
                    .A_log = a_log,
                    .dt_bias = dt_bias,
                    .q_scale = q_scale,
                    .k_scale = k_scale,
                    .gate_dtype = .bfloat16,
                }, z_i, norm_w, eps, tc.swish, s)) orelse return error.GdnFoldDeclined;
                solo_gated[i] = solo.gated;
                solo_conv[i] = solo.conv_state;
                solo_ssm[i] = solo.ssm_state;
            }

            const no_dsts: [GDN_FOLD_SLOTS_MAX]?mlx.mlx_array = @splat(null);
            var batched = (try stepFoldDecodeSlotsInto(
                g,
                bn,
                qkv_all,
                ab_all,
                ab_all,
                conv_w,
                a_log,
                dt_bias,
                q_scale,
                k_scale,
                z_all,
                norm_w,
                eps,
                .bfloat16,
                tc.swish,
                conv_ins[0..bn],
                ssm_ins[0..bn],
                no_dsts[0..bn],
                no_dsts[0..bn],
                s,
            )) orelse return error.GdnFoldSlotsDeclined;
            defer batched.deinit();

            for (0..bn) |i| {
                const ii: c_int = @intCast(i);
                var bg_i = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(bg_i);
                try mlx.check(mlx.mlx_slice(&bg_i, batched.gated, &.{ 0, ii, 0 }, 3, &.{ 1, ii + 1, g.hv * g.dv }, 3, &.{ 1, 1, 1 }, 3, s));
                try testing.expect(try qsaArraysAllEqual(solo_gated[i], bg_i, s));
                try testing.expect(try qsaArraysAllEqual(solo_conv[i], batched.conv_states[i], s));
                try testing.expect(try qsaArraysAllEqual(solo_ssm[i], batched.ssm_states[i], s));
            }
        }
    }
}
