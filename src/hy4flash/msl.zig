//! Pure leaf containing Hy4.1-Flash MSL kernel source constants (`gen-metallib` & `metallib_resolve.o`).
//! Imports ONLY `std`, `../kernels/msl/metal_def.zig`, `../metal_keys.zig`, `../kernels/msl/sparse.zig`,
//! and `sushi_trellis_sources`.
const std = @import("std");
const metal_compose = @import("../metal_compose.zig");
const metal_def = @import("../kernels/msl/metal_def.zig");
const metal_keys = @import("../metal_keys.zig");
const sparse = @import("../kernels/msl/sparse.zig");
const shared_hc = @import("../kernels/msl/hc.zig");
const exl3_i8 = @import("sushi_trellis_sources").kernels_source_i8;

// ── hy4_attn.zig ──
pub const attn = struct {
    const head: [:0]const u8 =
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int l = int(threadgroup_position_in_grid.y) * BQ;
        \\const int h0 = threadgroup_position_in_grid.x * HB;
        \\const int H = ql_shape[0];
        \\const int N = meta[2], row0 = meta[5], T = meta[6];
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\// Shift small probabilities into half range and undo the shift at normalization.
        \\constexpr float V_SHIFT = 128.0f;
        \\const float scale2 = as_type<float>(meta[4]) * LOG2E;
        \\const int NL = L / 64;
        \\constexpr int QS = 2, NK = KT / 16, NJ = KT / 16;
        \\const bool rsg = int(sg) == NL, work = int(sg) < NSG;
        \\const int d0 = rsg ? 0 : int(sg) * 64;
        \\alignas(8) threadgroup float sp[NSG * KT * HB];
        \\// Keep half probabilities typed through the store and load. A scalar half-to-bfloat
        \\// as_type can compile to a numeric conversion before the half4 load.
        \\alignas(8) threadgroup half pf[HB * KT];
        \\alignas(8) threadgroup bfloat16_t ph[HB * KT], pl[HB * KT];
        \\threadgroup float cr[HB], rl[BQ][HB];
        \\const int hh = int(tid) >> 4, sub = int(tid) & 15;
        \\const bool soft = int(tid) < HB * 16;
        \\const float sink_val = soft ? float(sink[metal::min(h0 + hh, H - 1)]) * LOG2E : -INFINITY;
        \\const bool sink_fin = soft && metal::isfinite(sink_val);
        \\const device float* query = rsg ? qp : ql;
        \\const constant int64_t* strides = rsg ? qp_strides : ql_strides;
        \\const size_t qs0 = size_t(strides[0]), qs1 = size_t(strides[1]), qs2 = size_t(strides[2]);
        \\float m[BQ], lsum[BQ], accum[BQ][32];
        \\bfloat16_t qh[BQ][QS][16], qm[QS][16], qo[QS][16];
        \\#pragma clang loop unroll(full)
        \\for (int qi = 0; qi < BQ; ++qi) {
        \\  m[qi] = sink_fin ? sink_val : -INFINITY;
        \\  lsum[qi] = sink_fin ? 1.0f : 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 32; ++i) accum[qi][i] = 0.0f;
        \\  const size_t qrow_off = size_t(row0 + l + qi) * qs1;
        \\  const size_t base = qrow_off + size_t(d0) * qs2;
        \\  #pragma clang loop unroll(full)
        \\  for (int ks = 0; ks < QS; ++ks)
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 16; ++i) {
        \\      const int ch = ks * 32 + (i / 8) * 16 + hy4_nax_r(lane, i % 8);
        \\      const int head = h0 + hy4_nax_c(lane, i % 8);
        \\      float v = 0.0f;
        \\      if (head < H && work && l + qi < T && (!rsg || ch < R))
        \\        v = query[size_t(head) * qs0 + base + size_t(ch) * qs2];
        \\      const bfloat16_t hi = bfloat16_t(v);
        \\      qh[qi][ks][i] = hi;
        \\      if (!single_pass) {
        \\        const float r1 = v - float(hi);
        \\        const bfloat16_t md = bfloat16_t(r1);
        \\        qm[ks][i] = md;
        \\        qo[ks][i] = bfloat16_t(r1 - float(md));
        \\      }
        \\    }
        \\}
    ;

    /// Load the union of adjacent windows, then mask both ends for each query before softmax.
    const range_rows: [:0]const u8 =
        \\const int pos = meta[0] + l, window = meta[1];
        \\const int c0 = window > 0 ? metal::max(0, pos - window + 1) : 0;
        \\const int c1 = metal::min(pos + metal::min(BQ, T - l) - 1, N - 1);
        \\#define VALID(j) (t0 + (j) < total && t0 + (j) <= pos - c0 + qi && (window <= 0 || t0 + (j) > pos - c0 + qi - window))
        \\const int total = c1 >= c0 ? c1 - c0 + 1 : 0;
        \\#define SRC(t) ((t) < total ? c0 + (t) : -1)
        \\#define TSRC(jj) SRC(t0 + (jj))
        \\#define PRELUDE
        \\#define PREFETCH
    ;

    /// The key rows a row picked: `rows[l, t]` where `keep[l, t]`, the rope group fetches the next 32 IDs while the eight latent groups run softmax at L=512.
    const picks_rows: [:0]const u8 =
        \\const int S = meta[3], total = S;
        \\threadgroup int rsrc[2][KT];
        \\const device uint* r_row = rows + size_t(l) * size_t(S);
        \\const device bool* k_row = keep + size_t(l) * size_t(S);
        \\auto pick_src = [&](int t) -> int {
        \\  if (t >= S || N <= 0) return -1;
        \\  const uint ri = r_row[t];
        \\  return k_row[t] && ri < uint(N) ? int(ri) : -1;
        \\};
        \\#define VALID(j) (TSRC(j) >= 0)
        \\#define TSRC(jj) rsrc[bb][(jj)]
        \\#define PRELUDE if (tid < KT) rsrc[0][tid] = pick_src(int(tid)); threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\#define PREFETCH if (rsg && t0 + KT < total) rsrc[bb ^ 1][lane] = pick_src(t0 + KT + int(lane));
    ;

    const tile_open: [:0]const u8 =
        \\const short r0 = hy4_nax_r(lane, 0), c0f = hy4_nax_c(lane, 0);
        \\const device bfloat16_t* key_base = rsg ? kp : kc + size_t(d0);
        \\const size_t key_stride = size_t(rsg ? R : L);
        \\int bb = 0;
        \\PRELUDE
        \\for (int t0 = 0; t0 < total; t0 += KT, bb ^= 1) {
        \\  bfloat16_t kf[NK][QS][16];
        \\  if (work) {
        \\    #pragma clang loop unroll(full)
        \\    for (int kt = 0; kt < NK; ++kt) {
        \\      #pragma clang loop unroll(full)
        \\      for (int row = 0; row < 2; ++row) {
        \\        // One validity check covers all four vectors of this key on full-width tiles.
        \\        const int src = TSRC(kt * 16 + r0 + row * 8);
        \\        using Key4 = metal::vec<bfloat16_t, 4>;
        \\        Key4 v[4] = {};
        \\        if (src >= 0) {
        \\          const device bfloat16_t* key = key_base + size_t(src) * key_stride;
        \\          #pragma clang loop unroll(full)
        \\          for (int b = 0; b < 4; ++b) {
        \\            const int ch = b * 16 + c0f;
        \\            if (R == 64 || !rsg || ch < R) v[b] = *(const device Key4*)(key + ch);
        \\          }
        \\        }
        \\        // NAX interleaves the two rows eight keys apart within each 32-channel fragment.
        \\        #pragma clang loop unroll(full)
        \\        for (int b = 0; b < 4; ++b)
        \\          #pragma clang loop unroll(full)
        \\          for (int j = 0; j < 4; ++j)
        \\            kf[kt][b / 2][(b & 1) * 8 + row * 4 + j] = v[b][j];
        \\      }
        \\    }
        \\  }
        \\  // Each query reuses the register tile and the same score scratch. The two
        \\  // barriers per query protect sp and ph across both query and key iterations.
        \\  #pragma clang loop unroll(full)
        \\  for (int qi = 0; qi < BQ; ++qi) {
        \\  thread float* o = accum[qi];
        \\  if (work) {
        \\  #pragma clang loop unroll(full)
        \\  for (int kt = 0; kt < NK; ++kt) {
        \\    float s[8];
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 8; ++i) s[i] = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int ks = 0; ks < QS; ++ks) {
        \\      if (!single_pass) {
        \\        hy4_nax_mma<16, 32>(s, kf[kt][ks], qo[ks]);
        \\        hy4_nax_mma<16, 32>(s, kf[kt][ks], qm[ks]);
        \\      }
        \\      hy4_nax_mma<16, 32>(s, kf[kt][ks], qh[qi][ks]);
        \\    }
        \\    // The first 16 NAX lanes vary key bits 0 and 1 against head bits 2 and 3.
        \\    // Encode them in bank bits 4 and 1, preserving adjacent head pairs.
        \\    threadgroup float* dst = sp + (int(sg) * KT + kt * 16) * HB + int(r0) * 32;
        \\    const int col = int(c0f) ^ hy4_score_xor(r0);
        \\    *(threadgroup float2*)(dst + col) = float2(s[0], s[1]);
        \\    *(threadgroup float2*)(dst + (col ^ 2)) = float2(s[2], s[3]);
        \\    *(threadgroup float2*)(dst + (col ^ HB)) = float2(s[4], s[5]);
        \\    *(threadgroup float2*)(dst + (col ^ HB ^ 2)) = float2(s[6], s[7]);
        \\  }
        \\  }
    ;

    const tile_close: [:0]const u8 =
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  PREFETCH
        \\  if (soft) {
        \\    float sv[NJ], tmax = -INFINITY;
        \\    constexpr int SP_STEP = KT * HB;
        \\    #pragma clang loop unroll(full)
        \\    for (int jj = 0; jj < NJ; ++jj) {
        \\      const int j = sub + jj * 16;
        \\      float v = -INFINITY;
        \\      if (VALID(j)) {
        \\        const threadgroup float* spp = sp + jj * 16 * HB + (sub & 7) * 32 + (hh ^ hy4_score_xor(sub));
        \\        float a;
        \\        if (NSG == 9) {
        \\          const float s0 = (spp[0 * SP_STEP] + spp[1 * SP_STEP]) + (spp[2 * SP_STEP] + spp[3 * SP_STEP]);
        \\          const float s1 = (spp[4 * SP_STEP] + spp[5 * SP_STEP]) + (spp[6 * SP_STEP] + spp[7 * SP_STEP]);
        \\          a = (s0 + s1) + spp[8 * SP_STEP];
        \\        } else {
        \\          a = 0.0f;
        \\          #pragma clang loop unroll(full)
        \\          for (int g = 0; g < NSG; ++g) a += spp[g * SP_STEP];
        \\        }
        \\        v = a * scale2;
        \\        if (!metal::isfinite(v)) v = -INFINITY;
        \\      }
        \\      sv[jj] = v;
        \\      tmax = metal::max(tmax, v);
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int off = 8; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
        \\    const float mn = metal::max(m[qi], tmax);
        \\    const float corr = (m[qi] > -INFINITY) ? metal::exp2(m[qi] - mn) : 0.0f;
        \\    float psum = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int jj = 0; jj < NJ; ++jj) {
        \\      const float p = (sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
        \\      psum += p;
        \\      const int idx = (jj * HB + hh) * 16 + sub;
        \\      if (single_pass) {
        \\        pf[idx] = half(p * V_SHIFT);
        \\      } else {
        \\        const bfloat16_t hi = bfloat16_t(p);
        \\        ph[idx] = hi;
        \\        pl[idx] = bfloat16_t(p - float(hi));
        \\      }
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int off = 8; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
        \\    lsum[qi] = lsum[qi] * corr + psum;
        \\    m[qi] = mn;
        \\    if (sub == 0) cr[hh] = corr;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (work && !rsg) {
        \\    const float cr0 = cr[int(r0)], cr1 = cr[int(r0) + 8];
        \\    if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
        \\      #pragma clang loop unroll(full)
        \\      for (int f = 0; f < 4; ++f) {
        \\        o[f * 8 + 0] *= cr0; o[f * 8 + 1] *= cr0; o[f * 8 + 2] *= cr0; o[f * 8 + 3] *= cr0;
        \\        o[f * 8 + 4] *= cr1; o[f * 8 + 5] *= cr1; o[f * 8 + 6] *= cr1; o[f * 8 + 7] *= cr1;
        \\      }
        \\    }
        \\    if (single_pass) {
        \\      half prob[16];
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 4; ++i) {
        \\        const int idx = ((i / 2) * HB + int(r0) + (i & 1) * 8) * 16 + int(c0f);
        \\        const half4 a = *(const threadgroup half4*)(pf + idx);
        \\        #pragma clang loop unroll(full)
        \\        for (int j = 0; j < 4; ++j) prob[i * 4 + j] = a[j];
        \\      }
        \\      #pragma clang loop unroll(full)
        \\      for (int g = 0; g < QS; ++g) {
        \\        bfloat16_t value[32];
        \\        #pragma clang loop unroll(full)
        \\        for (int i = 0; i < 32; ++i) value[i] = kf[i / 16][g][i % 16];
        \\        hy4_nax_mma<32, 32>(o + g * 16, prob, value);
        \\      }
        \\    } else {
        \\    #pragma clang loop unroll(full)
        \\    for (int kt = 0; kt < NK; ++kt) {
        \\      const metal::vec<bfloat16_t, 4> ah0 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(ph + (kt * HB + int(r0)) * 16 + int(c0f));
        \\      const metal::vec<bfloat16_t, 4> ah1 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(ph + (kt * HB + int(r0) + 8) * 16 + int(c0f));
        \\      const metal::vec<bfloat16_t, 4> al0 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(pl + (kt * HB + int(r0)) * 16 + int(c0f));
        \\      const metal::vec<bfloat16_t, 4> al1 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(pl + (kt * HB + int(r0) + 8) * 16 + int(c0f));
        \\      const bfloat16_t ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
        \\      const bfloat16_t al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
        \\      #pragma clang loop unroll(full)
        \\      for (int g = 0; g < QS; ++g) {
        \\        hy4_nax_mma<32, 16>(o + g * 16, al, kf[kt][g]);
        \\        hy4_nax_mma<32, 16>(o + g * 16, ah, kf[kt][g]);
        \\      }
        \\    }
        \\    }
        \\  }
        \\  }
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int qi = 0; qi < BQ; ++qi) {
        \\  if (soft && sub == 0) rl[qi][hh] = lsum[qi] > 0.0f ? ((single_pass ? 1.0f / V_SHIFT : 1.0f) / lsum[qi]) : 0.0f;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\#pragma clang loop unroll(full)
        \\for (int qi = 0; qi < BQ; ++qi) {
        \\  if (!work || rsg || l + qi >= T) continue;
        \\  thread float* o = accum[qi];
        \\  #pragma clang loop unroll(full)
        \\  for (int hs = 0; hs < 2; ++hs) {
        \\    const int row = int(r0) + hs * 8;
        \\    const float inv = rl[qi][row];
        \\    const int head = h0 + row;
        \\    if (head < H) {
        \\      device float* dst = out + (size_t(head) * size_t(T) + size_t(l + qi)) * size_t(L) + size_t(d0 + int(c0f));
        \\      #pragma clang loop unroll(full)
        \\      for (int f = 0; f < 2 * QS; ++f) {
        \\        *(device float4*)(dst + f * 16) = float4(
        \\          o[f * 8 + hs * 4 + 0] * inv, o[f * 8 + hs * 4 + 1] * inv,
        \\          o[f * 8 + hs * 4 + 2] * inv, o[f * 8 + hs * 4 + 3] * inv);
        \\      }
        \\    }
        \\  }
        \\}
    ;

    /// The matrix-unit fragment layout and product of `metal_def.NAX_HEADER`.
    pub const header: [:0]const u8 = metal_def.NAX_HEADER ++
        \\inline int hy4_score_xor(int key) { return (((key ^ (key >> 3)) & 1) << 4) | ((key & 1) << 3) | (key & 6); }
        \\inline short hy4_nax_r(ushort lane, int i) { return sushi_nax_r(lane, i); }
        \\inline short hy4_nax_c(ushort lane, int i) { return sushi_nax_c(lane, i); }
        \\template <int N, int KK, typename AT, typename BT>
        \\inline void hy4_nax_mma(thread float* c, thread const AT* a, thread const BT* b) { sushi_nax_mma<N, KK>(c, a, b); }
        \\
    ;

    pub const range_source: [:0]const u8 = "constexpr bool single_pass = BQ > 1;\n" ++ head ++ "\n" ++ range_rows ++ "\n" ++ tile_open ++ "\n" ++ tile_close;
    pub const picks_source: [:0]const u8 = "constexpr int BQ = 1; const bool single_pass = SINGLE;\n" ++ head ++ "\n" ++ picks_rows ++ "\n" ++ tile_open ++ "\n" ++ tile_close;

    /// Non-NAX `simdgroup_float8x8` header: fragment coordinate map, bitwise BF16→F32 unpack, and IEEE f32 8x8 MMA.
    pub const simd_header: [:0]const u8 =
        \\#include <metal_simdgroup_matrix>
        \\inline short2 hy4_simd_coord(ushort lane) {
        \\  const short qid = short(lane / 4u);
        \\  const short fm = (qid & 4) + ((short(lane) / 2) % 4);
        \\  const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
        \\  return short2(fn, fm);
        \\}
        \\inline float2 hy4_bf16_u1_f2(uint w) {
        \\  return float2(as_type<metal::vec<bfloat16_t, 2>>(w));
        \\}
        \\inline void hy4_simd_mma(thread float2 &d, float2 a, float2 b) {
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

    /// Each simdgroup owns 64 latent channels (`DT = 8` 8x8 tiles) across `HB = 8` heads and `KT = 16` keys,
    /// keeping `L = 512` at `NSG = 8` (256 threads/TG, ~4.7 KiB TG memory) so Metal 3 GPUs (M1/M2) run well
    /// below their per-PSO threadgroup cap with zero register spills and zero `sp` bank conflicts.
    const simd_head: [:0]const u8 =
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int l = int(threadgroup_position_in_grid.y);
        \\const int h0 = int(threadgroup_position_in_grid.x) * HB;
        \\const int H = ql_shape[0];
        \\const int p0 = meta[0], window = meta[1], N = meta[2], S = meta[3], row0 = meta[5], T = meta[6];
        \\const float scale2 = as_type<float>(meta[4]) * 1.4426950408889634f;
        \\constexpr int KC = KT / 8, DT = 8;
        \\constexpr bool all_work = (NSG * 32 >= HB * KT);
        \\const bool work = all_work || (int(sg) < NSG);
        \\const int d0 = int(sg) * 64;
        \\const short2 rc = hy4_simd_coord(lane);
        \\const int fn = int(rc.x), fm = int(rc.y);
        \\threadgroup float sp[NSG * HB * KT];
        \\alignas(8) threadgroup float pf[HB * KT];
        \\threadgroup float cr[HB], rl[HB];
        \\const int hh = int(tid) >> 4, sub = int(tid) & 15;
        \\const bool soft = int(tid) < HB * KT;
        \\const float sink_val = soft ? float(sink[metal::min(h0 + hh, H - 1)]) * 1.4426950408889634f : -INFINITY;
        \\const bool sink_fin = soft && metal::isfinite(sink_val);
        \\float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
        \\float2 qf[DT];
        \\float2 qr;
        \\const int rd0 = int(sg) * 8;
        \\const bool has_rope = work && (rd0 < R);
        \\{
        \\  const size_t qs0 = size_t(ql_strides[0]), qs1 = size_t(ql_strides[1]), qs2 = size_t(ql_strides[2]);
        \\  const size_t ps0 = size_t(qp_strides[0]), ps1 = size_t(qp_strides[1]), ps2 = size_t(qp_strides[2]);
        \\  const int head0 = h0 + fn, head1 = head0 + 1;
        \\  const size_t qrow0 = size_t(head0 < H ? head0 : 0) * qs0 + size_t(row0 + l) * qs1;
        \\  const size_t qrow1 = size_t(head1 < H ? head1 : 0) * qs0 + size_t(row0 + l) * qs1;
        \\  #pragma clang loop unroll(full)
        \\  for (int d = 0; d < DT; ++d) {
        \\    const int ch = d0 + d * 8 + fm;
        \\    float v0 = 0.0f, v1 = 0.0f;
        \\    if (work) {
        \\      if (head0 < H) v0 = ql[qrow0 + size_t(ch) * qs2];
        \\      if (head1 < H) v1 = ql[qrow1 + size_t(ch) * qs2];
        \\    }
        \\    qf[d] = float2(v0, v1);
        \\  }
        \\  float rv0 = 0.0f, rv1 = 0.0f;
        \\  const int rch = rd0 + fm;
        \\  if (has_rope && rch < R) {
        \\    const size_t prow0 = size_t(head0 < H ? head0 : 0) * ps0 + size_t(row0 + l) * ps1 + size_t(rch) * ps2;
        \\    const size_t prow1 = size_t(head1 < H ? head1 : 0) * ps0 + size_t(row0 + l) * ps1 + size_t(rch) * ps2;
        \\    if (head0 < H) rv0 = qp[prow0];
        \\    if (head1 < H) rv1 = qp[prow1];
        \\  }
        \\  qr = float2(rv0, rv1);
        \\}
        \\float2 o[DT];
        \\#pragma clang loop unroll(full)
        \\for (int d = 0; d < DT; ++d) o[d] = float2(0.0f);
    ;

    const simd_range_rows: [:0]const u8 =
        \\const int pos = p0 + l;
        \\const int c0 = window > 0 ? metal::max(0, pos - window + 1) : 0;
        \\const int c1 = metal::min(pos, N - 1);
        \\const int total = c1 >= c0 ? c1 - c0 + 1 : 0;
        \\#define SSRC(t) ((t) < total ? c0 + (t) : -1)
        \\#define STSRC(jj) SSRC(t0 + (jj))
        \\#define SPRELUDE
        \\#define SPREFETCH
    ;

    const simd_picks_rows: [:0]const u8 =
        \\const int total = S;
        \\threadgroup int rsrc[2][KT];
        \\const device uint* r_row = rows + size_t(l) * size_t(S);
        \\const device bool* k_row = keep + size_t(l) * size_t(S);
        \\const uint uN = N > 0 ? uint(N) : 0u;
        \\#define SSRC(t) ((t) < S && k_row[(t)] && r_row[(t)] < uN ? int(r_row[(t)]) : -1)
        \\#define STSRC(jj) rsrc[bb][(jj)]
        \\#define SPRELUDE if (tid < KT) rsrc[0][tid] = SSRC(int(tid)); threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\// SG 4 is free during softmax at NSG=8 (256 threads; softmax uses tid < 128).
        \\const int pre = int(tid) - (NSG > 4 ? HB * KT : 0);
        \\#define SPREFETCH if (uint(pre) < KT) rsrc[bb ^ 1][pre] = SSRC(t0 + KT + pre);
    ;

    const simd_body: [:0]const u8 =
        \\const device bfloat16_t* kc_d = kc + size_t(d0 + fn);
        \\int bb = 0;
        \\SPRELUDE
        \\for (int t0 = 0; t0 < total; t0 += KT, bb ^= 1) {
        \\  uint kf[KC][DT];
        \\  if (work) {
        \\    const int h_sp_base = (int(sg) * HB + fn) * KT;
        \\    #pragma clang loop unroll(full)
        \\    for (int c = 0; c < KC; ++c) {
        \\      const int src = STSRC(c * 8 + fm);
        \\      if (src >= 0) {
        \\        const device bfloat16_t* krow = kc_d + size_t(src) * size_t(L);
        \\        #pragma clang loop unroll(full)
        \\        for (int d = 0; d < DT; ++d) kf[c][d] = *(const device uint*)(krow + d * 8);
        \\      } else {
        \\        #pragma clang loop unroll(full)
        \\        for (int d = 0; d < DT; ++d) kf[c][d] = 0u;
        \\      }
        \\      float2 sc = float2(0.0f);
        \\      if (has_rope) {
        \\        const int rcol = rd0 + fn;
        \\        const uint rw = (src >= 0 && rcol < R) ? *(const device uint*)(kp + size_t(src) * size_t(R) + size_t(rcol)) : 0u;
        \\        hy4_simd_mma(sc, hy4_bf16_u1_f2(rw), qr);
        \\      }
        \\      if (has_rope && NSG * 8 < R) {
        \\        const size_t ps0 = size_t(qp_strides[0]), ps1 = size_t(qp_strides[1]), ps2 = size_t(qp_strides[2]);
        \\        const int head0 = h0 + fn, head1 = head0 + 1;
        \\        for (int rd = (int(sg) + NSG) * 8; rd < R; rd += NSG * 8) {
        \\          const int rch = rd + fm;
        \\          const int rc2 = rd + fn;
        \\          float v0 = 0.0f, v1 = 0.0f;
        \\          if (rch < R) {
        \\            if (head0 < H) v0 = qp[size_t(head0) * ps0 + size_t(row0 + l) * ps1 + size_t(rch) * ps2];
        \\            if (head1 < H) v1 = qp[size_t(head1) * ps0 + size_t(row0 + l) * ps1 + size_t(rch) * ps2];
        \\          }
        \\          const uint xw = (src >= 0 && rc2 < R) ? *(const device uint*)(kp + size_t(src) * size_t(R) + size_t(rc2)) : 0u;
        \\          hy4_simd_mma(sc, hy4_bf16_u1_f2(xw), float2(v0, v1));
        \\        }
        \\      }
        \\      #pragma clang loop unroll(full)
        \\      for (int d = 0; d < DT; ++d) hy4_simd_mma(sc, hy4_bf16_u1_f2(kf[c][d]), qf[d]);
        \\      // XOR within each head pair so the four even heads hit distinct banks.
        \\      const int j = (c * 8 + fm) ^ ((fn & 6) * 4);
        \\      sp[h_sp_base + j] = sc.x;
        \\      sp[h_sp_base + (j ^ KT)] = sc.y;
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  SPREFETCH
        \\  if (soft) {
        \\    const int score_idx = (hh * KT + sub) ^ ((hh & 6) * 4);
        \\    float v = -INFINITY;
        \\    if (STSRC(sub) != -1) {
        \\      const threadgroup float* spp = sp + score_idx;
        \\      constexpr int SP_STEP = HB * KT;
        \\      float a;
        \\      if (NSG == 8) {
        \\        const float s0 = spp[0 * SP_STEP] + spp[1 * SP_STEP];
        \\        const float s1 = spp[2 * SP_STEP] + spp[3 * SP_STEP];
        \\        const float s2 = spp[4 * SP_STEP] + spp[5 * SP_STEP];
        \\        const float s3 = spp[6 * SP_STEP] + spp[7 * SP_STEP];
        \\        a = (s0 + s1) + (s2 + s3);
        \\      } else {
        \\        a = 0.0f;
        \\        #pragma clang loop unroll(full)
        \\        for (int g = 0; g < NSG; ++g) a += spp[g * SP_STEP];
        \\      }
        \\      v = a * scale2;
        \\      if (!metal::isfinite(v)) v = -INFINITY;
        \\    }
        \\    float tmax = v;
        \\    #pragma clang loop unroll(full)
        \\    for (int off = 8; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
        \\    const float mn = metal::max(m, tmax);
        \\    const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
        \\    pf[score_idx] = p;
        \\    float psum = p;
        \\    #pragma clang loop unroll(full)
        \\    for (int off = 8; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
        \\    if (sub == 0) {
        \\      const float corr = (m > -INFINITY) ? ((mn > m) ? metal::exp2(m - mn) : 1.0f) : 0.0f;
        \\      lsum = lsum * corr + psum;
        \\      cr[hh] = corr;
        \\    }
        \\    m = mn;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (work) {
        \\    const float c_r = cr[fm];
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) o[d] *= c_r;
        \\    const int h = fm;
        \\    const int h_base = (h * KT + fn) ^ ((h & 6) * 4);
        \\    {
        \\      const float2 a0 = *(const threadgroup float2*)(pf + h_base);
        \\      #pragma clang loop unroll(full)
        \\      for (int d = 0; d < DT; ++d) hy4_simd_mma(o[d], a0, hy4_bf16_u1_f2(kf[0][d]));
        \\    }
        \\    {
        \\      const float2 a1 = *(const threadgroup float2*)(pf + (h_base ^ 8));
        \\      #pragma clang loop unroll(full)
        \\      for (int d = 0; d < DT; ++d) hy4_simd_mma(o[d], a1, hy4_bf16_u1_f2(kf[1][d]));
        \\    }
        \\  }
        \\}
        \\if (soft && sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (work) {
        \\  const int head = h0 + fm;
        \\  if (head < H) {
        \\    const float inv = rl[fm];
        \\    device float* dst = out + (size_t(head) * size_t(T) + size_t(l)) * size_t(L) + size_t(d0 + fn);
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT; ++d) {
        \\      *(device float2*)(dst + d * 8) = o[d] * inv;
        \\    }
        \\  }
        \\}
    ;

    pub const simd_range_source: [:0]const u8 = simd_head ++ "\n" ++ simd_range_rows ++ "\n" ++ simd_body;
    pub const simd_picks_source: [:0]const u8 = simd_head ++ "\n" ++ simd_picks_rows ++ "\n" ++ simd_body;
};

// ── hy4_hc.zig ──
pub const hc = struct {
    const head =
        \\const int l = threadgroup_position_in_grid.y;
        \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        \\const int N = HC * D, DT = (D + TG - 1) / TG;
        \\#ifdef SUSHI_METALLIB
        \\threadgroup float t_d[MIXN][33], t_s[32], t_pre[HC], t_s2[32];
        \\#else
        \\threadgroup float t_d[MIXN][TG / 32 + 1], t_s[TG / 32], t_pre[HC], t_s2[TG / 32];
        \\#endif
        \\const float e0 = eps[0], e1 = eps[1], e2 = eps[2];
        \\const float zs = tid < uint(MIXN) ? scale[tid / uint(HC)] : 0.0f, zb = tid < uint(MIXN) ? HY4HC_RD(base, tid, TBASE_DT) : 0.0f;
        \\
    ;

    // The mixes' simd sums into `t_d` and `t_s`: thread `tid` the terms `k = tid + c·TG` in order.
    const mix_sums =
        \\constexpr int MAX_DT = 6;
        \\const bool cache_sv = (D % TG == 0) && (DT <= MAX_DT);
        \\float sv[HC][MAX_DT];
        \\#pragma clang loop unroll(full)
        \\for (int hc_i = 0; hc_i < HC; ++hc_i)
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < MAX_DT; ++i) sv[hc_i][i] = 0.0f;
        \\if (cache_sv) {
        \\  float ss = 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int hc_i = 0; hc_i < HC; ++hc_i) {
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < MAX_DT; ++i) {
        \\      if (i >= DT) break;
        \\      const int d = int(tid) + i * TG;
        \\      const int k = hc_i * D + d;
        \\      const size_t o = size_t(l) * N + k;
        \\      const float v = STREAM_Y(o, hc_i, Y_VAL(d));
        \\      STORE_M;
        \\      sv[hc_i][i] = v;
        \\      ss = metal::fma(v, v, ss);
        \\    }
        \\  }
        \\  { const float v = metal::simd_sum(ss); if (lane == 0) t_s[sg] = v; }
        \\  #pragma clang loop unroll(disable)
        \\  for (int j = 0; j < MIXN; ++j) {
        \\    const device float *fn_j = fn + size_t(j) * N + int(tid);
        \\    float d_acc = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int hc_i = 0; hc_i < HC; ++hc_i) {
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < MAX_DT; ++i) {
        \\        if (i >= DT) break;
        \\        d_acc = metal::fma(sv[hc_i][i], fn_j[hc_i * D + i * TG], d_acc);
        \\      }
        \\    }
        \\    const float v = metal::simd_sum(d_acc);
        \\    if (lane == 0) t_d[j][sg] = v;
        \\  }
        \\} else {
        \\  float dd[MIXN], ss = 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int j = 0; j < MIXN; ++j) dd[j] = 0.0f;
        \\  for (int k = int(tid); k < N; k += TG) {
        \\    const size_t o = size_t(l) * N + k;
        \\    const float v = STREAM(o, k);
        \\    STORE_M;
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < MIXN; ++j) dd[j] = metal::fma(v, fn[size_t(j) * N + k], dd[j]);
        \\    ss = metal::fma(v, v, ss);
        \\  }
        \\  for (int j = 0; j < MIXN; ++j) { const float v = metal::simd_sum(dd[j]); if (lane == 0) t_d[j][sg] = v; }
        \\  { const float v = metal::simd_sum(ss); if (lane == 0) t_s[sg] = v; }
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\
    ;

    // The split, the collapse by `pre` and the norm from the sums in `t_d` and `t_s`.
    const mix_tail =
        \\if (tid < uint(MIXN)) {
        \\  const int j = int(tid), c = j % HC;
        \\  float a = 0.0f, b = 0.0f;
        \\#ifndef SUSHI_METALLIB
        \\  #pragma clang loop unroll(full)
        \\#endif
        \\  for (int g = 0; g < TG / 32; ++g) { a += t_d[j][g]; b += t_s[g]; }
        \\  const float z = a * metal::precise::rsqrt(b / float(N) + e0) * zs + zb;
        \\  if (j < HC) t_pre[c] = 1.0f / (1.0f + metal::precise::exp(-z)) + e1;
        \\  else post[l * HC + c] = (1.0f / (1.0f + metal::precise::exp(-z))) * e2 + e1;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\float cp[HC];
        \\#pragma clang loop unroll(full)
        \\for (int j = 0; j < HC; ++j) cp[j] = t_pre[j];
        \\if (DT <= MAX_DT) {
        \\  float s2 = 0.0f, hv[MAX_DT];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < MAX_DT; ++i) {
        \\    if (i >= DT) break;
        \\    const int d = int(tid) + i * TG;
        \\    hv[i] = 0.0f;
        \\    if (d < D) {
        \\      float h = 0.0f;
        \\      #pragma clang loop unroll(full)
        \\      for (int j = 0; j < HC; ++j) h += cp[j] * SV(j, i, d);
        \\      hv[i] = h;
        \\      s2 += h * h;
        \\    }
        \\  }
        \\  s2 = metal::simd_sum(s2);
        \\  if (lane == 0) t_s2[sg] = s2;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float tot = 0.0f;
        \\#ifndef SUSHI_METALLIB
        \\  #pragma clang loop unroll(full)
        \\#endif
        \\  for (int g = 0; g < TG / 32; ++g) tot += t_s2[g];
        \\  const float inv = metal::precise::rsqrt(tot / float(D) + e0);
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < MAX_DT; ++i) {
        \\    if (i >= DT) break;
        \\    const int d = int(tid) + i * TG;
        \\    if (d < D) h_out[size_t(l) * D + d] = WV(i, d) * float(hv[i] * inv);
        \\  }
        \\} else {
        \\  float s2 = 0.0f;
        \\  for (int i = 0; i < DT; ++i) {
        \\    const int d = int(tid) + i * TG;
        \\    if (d < D) {
        \\      float h = 0.0f;
        \\      #pragma clang loop unroll(full)
        \\      for (int j = 0; j < HC; ++j) h += cp[j] * STREAM((size_t(l) * HC + j) * D + d, j * D + d);
        \\      h_out[size_t(l) * D + d] = h;
        \\      s2 += h * h;
        \\    }
        \\  }
        \\  s2 = metal::simd_sum(s2);
        \\  if (lane == 0) t_s2[sg] = s2;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float tot = 0.0f;
        \\#ifndef SUSHI_METALLIB
        \\  #pragma clang loop unroll(full)
        \\#endif
        \\  for (int g = 0; g < TG / 32; ++g) tot += t_s2[g];
        \\  const float inv = metal::precise::rsqrt(tot / float(D) + e0);
        \\  for (int i = 0; i < DT; ++i) {
        \\    const int d = int(tid) + i * TG;
        \\    if (d < D) {
        \\      const size_t o = size_t(l) * D + d;
        \\      h_out[o] = HY4HC_RD(w, d, TW_DT) * float(h_out[o] * inv);
        \\    }
        \\  }
        \\}
    ;

    // One threadgroup per mix keeps the same lane and reduction order as mix_sums. On whole
    // tiles the collapse prefetch also feeds the dot. The last group to publish its partials
    // through the counter page owns the tail and resets the count. No group spins.
    const wide_sums =
        \\constexpr int MAX_DT = 6;
        \\threadgroup bool t_last[1];
        \\float sv[HC][MAX_DT];
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < MAX_DT; ++i) {
        \\  #pragma clang loop unroll(full)
        \\  for (int j = 0; j < HC; ++j) sv[j][i] = 0.0f;
        \\}
        \\if (DT <= MAX_DT) {
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < MAX_DT; ++i) {
        \\    if (i >= DT) break;
        \\    const int d = int(tid) + i * TG;
        \\    if (d < D) {
        \\      const float yv = Y_VAL(d);
        \\      #pragma clang loop unroll(full)
        \\      for (int j = 0; j < HC; ++j) sv[j][i] = STREAM_Y((size_t(l) * HC + j) * D + d, j, yv);
        \\    }
        \\  }
        \\}
        \\{
        \\  device metal::atomic_float *pr = (device metal::atomic_float *)(ctr + CTR) + size_t(l) * (MIXN + 1) * (TG / 32);
        \\  {
        \\    const int j = int(threadgroup_position_in_grid.x);
        \\    const uint vs = sg;
        \\    float dd = 0.0f, ss = 0.0f;
        \\    if (D % TG == 0 && DT <= MAX_DT) {
        \\      #pragma clang loop unroll(full)
        \\      for (int h = 0; h < HC; ++h) {
        \\        #pragma clang loop unroll(full)
        \\        for (int i = 0; i < MAX_DT; ++i) {
        \\          if (i >= DT) break;
        \\          const int k = h * D + int(tid) + i * TG;
        \\          const float v = sv[h][i];
        \\          dd = metal::fma(v, fn[size_t(j) * N + k], dd);
        \\          if (j == 0) {
        \\            const size_t o = size_t(l) * N + k;
        \\            STORE_M;
        \\            ss = metal::fma(v, v, ss);
        \\          }
        \\        }
        \\      }
        \\    } else {
        \\      for (int k = int(tid); k < N; k += TG) {
        \\        const size_t o = size_t(l) * N + k;
        \\        const float v = STREAM(o, k);
        \\        dd = metal::fma(v, fn[size_t(j) * N + k], dd);
        \\        if (j == 0) { STORE_M; ss = metal::fma(v, v, ss); }
        \\      }
        \\    }
        \\    dd = metal::simd_sum(dd);
        \\    if (j == 0) ss = metal::simd_sum(ss);
        \\    if (lane == 0) {
        \\      metal::atomic_store_explicit(&pr[j * (TG / 32) + vs], dd, metal::memory_order_relaxed);
        \\      if (j == 0) metal::atomic_store_explicit(&pr[MIXN * (TG / 32) + vs], ss, metal::memory_order_relaxed);
        \\    }
        \\  }
        \\  // Publish all SIMD partials through the counter. Only the last group consumes them.
        \\  threadgroup_barrier(metal::mem_flags::mem_device);
        \\  if (tid == 0) {
        \\    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
        \\    t_last[0] = metal::atomic_fetch_add_explicit((device metal::atomic_uint *)ctr + l, 1u, metal::memory_order_relaxed) == uint(MIXN - 1);
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (!t_last[0]) return;
        \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
        \\  for (int i = int(tid); i < (MIXN + 1) * (TG / 32); i += TG) {
        \\    const float v = metal::atomic_load_explicit(&pr[i], metal::memory_order_relaxed);
        \\    if (i < MIXN * (TG / 32)) t_d[i / (TG / 32)][i % (TG / 32)] = v; else t_s[i - MIXN * (TG / 32)] = v;
        \\  }
        \\  if (tid == 0) metal::atomic_store_explicit((device metal::atomic_uint *)ctr + l, 0u, metal::memory_order_relaxed);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\
    ;

    // Share the RMS loads across the mix's column order using the existing reduction barrier.
    fn wideNorm(comptime back: bool) []const u8 {
        const load = if (back)
            \\#define HY4_RAW(i) (HY4HC_RD(a, (i), TA_DT) + HY4HC_RD(b, (i), TB_DT))
            \\#define HY4_WEIGHT(c) HY4HC_RD(wn, (c), TW_DT)
            \\#define HY4_EPS EPS
            \\#ifdef SUSHI_METALLIB
            \\#define HY4_RAW4(i) (sushi_fc_ld4(a, (i), TA_DT) + sushi_fc_ld4(b, (i), TB_DT))
            \\#else
            \\#define HY4_RAW4(i) float4(HY4_RAW(i), HY4_RAW((i)+1), HY4_RAW((i)+2), HY4_RAW((i)+3))
            \\#endif
        else
            \\#define HY4_RAW(i) oy[i]
            \\#define HY4_RAW4(i) (*(const device float4*)(oy + (i)))
            \\#define HY4_WEIGHT(c) HY4HC_RD(ow, (c), TW_DT)
            \\#define HY4_EPS OEPS
        ;
        return load ++ "\n" ++
            \\alignas(16) threadgroup float t_raw[3072];
            \\threadgroup float t_ls[32];
            \\const uint blocks = (uint(D) + 127u) / 128u;
            \\for (uint blk = sg; blk < blocks; blk += uint(TG) / 32u) {
            \\  const uint c = blk * 128u + lane * 4u;
            \\  const size_t off = size_t(l) * D + c;
            \\  float4 v = 0.0f;
            \\  if (D % 4 == 0 && c < uint(D)) v = HY4_RAW4(off);
            \\  else for (uint i = 0; i < 4; ++i) if (c + i < uint(D)) v[i] = HY4_RAW(off + i);
            \\  if (c < uint(D)) *((threadgroup float4*)(t_raw + c)) = v;
            \\  float acc = 0.0f;
            \\  for (uint i = 0; i < 4; ++i) {
        ++ (if (back) "acc += v[i] * v[i];" else "acc = metal::fma(v[i], v[i], acc);") ++
            \\  }
            \\  acc = metal::simd_sum(acc);
            \\  if (lane == 0) t_ls[blk] = acc;
            \\}
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\const float inv_y = metal::precise::rsqrt(metal::simd_sum(lane < blocks ? t_ls[lane] : 0.0f) / uint(D) + as_type<float>(HY4_EPS));
            \\auto norm_y = [&](int c) -> float {
            \\  return HY4_WEIGHT(c) * (t_raw[c] * inv_y);
            \\};
            \\#undef HY4_RAW
            \\#undef HY4_RAW4
            \\#undef HY4_WEIGHT
            \\#undef HY4_EPS
        ;
    }

    // The back form's first part, outside the mix's contract(off): `hy4_norm.rowsExpand`'s norm of `a + b` by `wn`
    // (MLX's `rms_single_row`: its RG threads of four columns each, here RR to a lane, the same simd sums in the same
    // lanes), the normed row into `t_y`.
    const norm_storage =
        \\#ifdef SUSHI_METALLIB
        \\alignas(16) threadgroup float t_y[3072];
        \\threadgroup float t_ls[32], t_inv[1];
        \\#else
        \\alignas(16) threadgroup float t_y[D];
        \\threadgroup float t_ls[32], t_inv[1];
        \\#endif
        \\
    ;

    fn backNorm(comptime add: bool) []const u8 {
        return
        \\{
        \\  const uint axis_size = uint(D);
        \\  const int RG = 32 * ((((D + 3) / 4) + 31) / 32), RR = (RG + TG - 1) / TG;
        \\  const bool ab_al4 = ((axis_size & 3u) == 0u) && HY4HC_ALIGNED4(a, TA_DT)
        ++ (if (add) " && HY4HC_ALIGNED4(b, TB_DT)" else "") ++
            \\;
            \\  const bool wn_al4 = ((axis_size & 3u) == 0u) && HY4HC_ALIGNED4(wn, TW_DT);
            \\  if (sg == 0) t_ls[lane] = 0;
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  if (RR <= 2) {
            \\    float thread_x[2][4];
            \\    #pragma clang loop unroll(full)
            \\    for (int r = 0; r < 2; ++r) {
            \\      if (r >= RR) break;
            \\      const uint vt = tid + uint(r * TG);
            \\      if (vt < uint(RG)) {
            \\        float acc = 0;
            \\        const uint c0 = vt * 4u;
            \\        if (ab_al4) {
            \\          float4 v4 = float4(0.0f);
            \\          if (c0 < axis_size) {
            \\            const size_t base_ab = size_t(l) * D + c0;
            \\            v4 = HY4HC_RD4(a, base_ab, TA_DT);
            \\
        ++ (if (add)
            \\            v4 = v4 + HY4HC_RD4(b, base_ab, TB_DT);
            \\
        else
            "") ++
            \\          }
            \\          thread_x[r][0] = v4.x; acc += v4.x * v4.x;
            \\          thread_x[r][1] = v4.y; acc += v4.y * v4.y;
            \\          thread_x[r][2] = v4.z; acc += v4.z * v4.z;
            \\          thread_x[r][3] = v4.w; acc += v4.w * v4.w;
            \\        } else {
            \\          for (int i = 0; i < 4; i++) {
            \\            uint c = c0 + uint(i);
            \\            float v = 0;
            \\            if (c < axis_size) {
            \\              v = HY4HC_RD(a, size_t(l) * D + c, TA_DT);
            \\
        ++ (if (add)
            \\              v = v + HY4HC_RD(b, size_t(l) * D + c, TB_DT);
            \\
        else
            "") ++
            \\            }
            \\            thread_x[r][i] = v;
            \\            acc += thread_x[r][i] * thread_x[r][i];
            \\          }
            \\        }
            \\        acc = simd_sum(acc);
            \\        if (lane == 0) t_ls[vt / 32] = acc;
            \\      }
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    if (sg == 0) {
            \\      float acc = simd_sum(t_ls[lane]);
            \\      if (lane == 0) t_inv[0] = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    const float inv = t_inv[0];
            \\    #pragma clang loop unroll(full)
            \\    for (int r = 0; r < 2; ++r) {
            \\      if (r >= RR) break;
            \\      const uint vt = tid + uint(r * TG);
            \\      if (vt < uint(RG)) {
            \\        const uint c0 = vt * 4u;
            \\        if (wn_al4 && c0 + 4u <= axis_size) {
            \\          const float4 w4 = HY4HC_RD4(wn, c0, TW_DT);
            \\          *((threadgroup float4*)(t_y + c0)) = float4(
            \\            w4.x * static_cast<float>(thread_x[r][0] * inv),
            \\            w4.y * static_cast<float>(thread_x[r][1] * inv),
            \\            w4.z * static_cast<float>(thread_x[r][2] * inv),
            \\            w4.w * static_cast<float>(thread_x[r][3] * inv));
            \\        } else {
            \\          for (uint i = 0; i < 4u; ++i) {
            \\            const uint c = c0 + i;
            \\            if (c < axis_size) t_y[c] = HY4HC_RD(wn, c, TW_DT) * static_cast<float>(thread_x[r][i] * inv);
            \\          }
            \\        }
            \\      }
            \\    }
            \\  } else {
            \\    for (int r = 0; r < RR; ++r) {
            \\      const uint vt = tid + uint(r * TG);
            \\      if (vt < uint(RG)) {
            \\        float acc = 0;
            \\        const uint c0 = vt * 4u;
            \\        if (ab_al4) {
            \\          if (c0 < axis_size) {
            \\            const size_t base_ab = size_t(l) * D + c0;
            \\            float4 v4 = HY4HC_RD4(a, base_ab, TA_DT);
            \\
        ++ (if (add)
            \\            v4 = v4 + HY4HC_RD4(b, base_ab, TB_DT);
            \\
        else
            "") ++
            \\            *((threadgroup float4*)(t_y + c0)) = v4;
            \\            acc += v4.x * v4.x;
            \\            acc += v4.y * v4.y;
            \\            acc += v4.z * v4.z;
            \\            acc += v4.w * v4.w;
            \\          }
            \\        } else {
            \\          for (int i = 0; i < 4; i++) {
            \\            uint c = c0 + uint(i);
            \\            float v = 0;
            \\            if (c < axis_size) {
            \\              v = HY4HC_RD(a, size_t(l) * D + c, TA_DT);
            \\
        ++ (if (add)
            \\              v = v + HY4HC_RD(b, size_t(l) * D + c, TB_DT);
            \\
        else
            "") ++
            \\              t_y[c] = v;
            \\            }
            \\            acc += v * v;
            \\          }
            \\        }
            \\        acc = simd_sum(acc);
            \\        if (lane == 0) t_ls[vt / 32] = acc;
            \\      }
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    if (sg == 0) {
            \\      float acc = simd_sum(t_ls[lane]);
            \\      if (lane == 0) t_inv[0] = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    const float inv = t_inv[0];
            \\    if (wn_al4) {
            \\      for (int r = 0; r < RR; ++r) {
            \\        const uint vt = tid + uint(r * TG);
            \\        const uint c0 = vt * 4u;
            \\        if (vt < uint(RG) && c0 < axis_size) {
            \\          const float4 w4 = HY4HC_RD4(wn, c0, TW_DT);
            \\          const float4 tv = *((const threadgroup float4*)(t_y + c0));
            \\          *((threadgroup float4*)(t_y + c0)) = float4(
            \\            w4.x * static_cast<float>(tv.x * inv),
            \\            w4.y * static_cast<float>(tv.y * inv),
            \\            w4.z * static_cast<float>(tv.z * inv),
            \\            w4.w * static_cast<float>(tv.w * inv));
            \\        }
            \\      }
            \\    } else {
            \\      for (int r = 0; r < RR; ++r) {
            \\        const uint vt = tid + uint(r * TG);
            \\        for (int i = 0; i < 4; i++) {
            \\          uint c = vt * 4 + i;
            \\          if (vt < uint(RG) && c < axis_size) t_y[c] = HY4HC_RD(wn, c, TW_DT) * static_cast<float>(t_y[c] * inv);
            \\        }
            \\      }
            \\    }
            \\  }
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\}
            \\
        ;
    }

    const back_norm = backNorm(true);

    const back_inner_norm =
        \\{
        \\#pragma clang fp contract(off)
        \\  const uint NB = uint(D) / 128u;
        \\  const float psc = 0.08838834764831845f;
        \\  for (uint blk = sg; blk < NB; blk += uint(TG) / 32u) {
        \\    const uint col = blk * 128u + lane;
        \\    const size_t xb = (size_t)l * uint(D) + col;
        \\    float4 va = trellis_h128(float4(float(a[xb]), float(a[xb + 32u]), float(a[xb + 64u]), float(a[xb + 96u])), lane);
        \\    float4 vb = trellis_h128(float4(float(b[xb]), float(b[xb + 32u]), float(b[xb + 64u]), float(b[xb + 96u])), lane);
        \\    t_y[col] = float(bfloat16_t(va.x * psc * float(asvh[col]))) + float(bfloat16_t(vb.x * psc * float(bsvh[col])));
        \\    t_y[col + 32u] = float(bfloat16_t(va.y * psc * float(asvh[col + 32u]))) + float(bfloat16_t(vb.y * psc * float(bsvh[col + 32u])));
        \\    t_y[col + 64u] = float(bfloat16_t(va.z * psc * float(asvh[col + 64u]))) + float(bfloat16_t(vb.z * psc * float(bsvh[col + 64u])));
        \\    t_y[col + 96u] = float(bfloat16_t(va.w * psc * float(asvh[col + 96u]))) + float(bfloat16_t(vb.w * psc * float(bsvh[col + 96u])));
        \\  }
        \\}
        \\{
        \\  const uint axis_size = uint(D);
        \\  const int RG = 32 * ((((D + 3) / 4) + 31) / 32), RR = (RG + TG - 1) / TG;
        \\  const bool wn_al4 = ((axis_size & 3u) == 0u) && HY4HC_ALIGNED4(wn, TW_DT);
        \\  if (sg == 0) t_ls[lane] = 0;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (RR <= 2) {
        \\    float thread_x[2][4];
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < 2; ++r) {
        \\      if (r >= RR) break;
        \\      const uint vt = tid + uint(r * TG);
        \\      if (vt < uint(RG)) {
        \\        float acc = 0;
        \\        const uint c0 = vt * 4u;
        \\        if (c0 + 4u <= axis_size) {
        \\          const float4 tv = *((const threadgroup float4*)(t_y + c0));
        \\          thread_x[r][0] = tv.x; acc += tv.x * tv.x;
        \\          thread_x[r][1] = tv.y; acc += tv.y * tv.y;
        \\          thread_x[r][2] = tv.z; acc += tv.z * tv.z;
        \\          thread_x[r][3] = tv.w; acc += tv.w * tv.w;
        \\        } else {
        \\          for (int i = 0; i < 4; i++) {
        \\            uint c = c0 + uint(i);
        \\            float v = c < axis_size ? t_y[c] : 0;
        \\            thread_x[r][i] = v;
        \\            acc += thread_x[r][i] * thread_x[r][i];
        \\          }
        \\        }
        \\        acc = simd_sum(acc);
        \\        if (lane == 0) t_ls[vt / 32] = acc;
        \\      }
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    if (sg == 0) {
        \\      float acc = simd_sum(t_ls[lane]);
        \\      if (lane == 0) t_inv[0] = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    const float inv = t_inv[0];
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < 2; ++r) {
        \\      if (r >= RR) break;
        \\      const uint vt = tid + uint(r * TG);
        \\      if (vt < uint(RG)) {
        \\        const uint c0 = vt * 4u;
        \\        if (wn_al4 && c0 + 4u <= axis_size) {
        \\          const float4 w4 = HY4HC_RD4(wn, c0, TW_DT);
        \\          *((threadgroup float4*)(t_y + c0)) = float4(
        \\            w4.x * static_cast<float>(thread_x[r][0] * inv),
        \\            w4.y * static_cast<float>(thread_x[r][1] * inv),
        \\            w4.z * static_cast<float>(thread_x[r][2] * inv),
        \\            w4.w * static_cast<float>(thread_x[r][3] * inv));
        \\        } else {
        \\          for (uint i = 0; i < 4u; ++i) {
        \\            const uint c = c0 + i;
        \\            if (c < axis_size) t_y[c] = HY4HC_RD(wn, c, TW_DT) * static_cast<float>(thread_x[r][i] * inv);
        \\          }
        \\        }
        \\      }
        \\    }
        \\  } else {
        \\    for (int r = 0; r < RR; ++r) {
        \\      const uint vt = tid + uint(r * TG);
        \\      if (vt < uint(RG)) {
        \\        float acc = 0;
        \\        for (int i = 0; i < 4; i++) {
        \\          uint c = vt * 4 + i;
        \\          float v = c < axis_size ? t_y[c] : 0;
        \\          acc += v * v;
        \\        }
        \\        acc = simd_sum(acc);
        \\        if (lane == 0) t_ls[vt / 32] = acc;
        \\      }
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    if (sg == 0) {
        \\      float acc = simd_sum(t_ls[lane]);
        \\      if (lane == 0) t_inv[0] = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    const float inv = t_inv[0];
        \\    if (wn_al4) {
        \\      for (int r = 0; r < RR; ++r) {
        \\        const uint vt = tid + uint(r * TG);
        \\        const uint c0 = vt * 4u;
        \\        if (vt < uint(RG) && c0 < axis_size) {
        \\          const float4 w4 = HY4HC_RD4(wn, c0, TW_DT);
        \\          const float4 tv = *((const threadgroup float4*)(t_y + c0));
        \\          *((threadgroup float4*)(t_y + c0)) = float4(
        \\            w4.x * static_cast<float>(tv.x * inv),
        \\            w4.y * static_cast<float>(tv.y * inv),
        \\            w4.z * static_cast<float>(tv.z * inv),
        \\            w4.w * static_cast<float>(tv.w * inv));
        \\        }
        \\      }
        \\    } else {
        \\      for (int r = 0; r < RR; ++r) {
        \\        const uint vt = tid + uint(r * TG);
        \\        for (int i = 0; i < 4; i++) {
        \\          uint c = vt * 4 + i;
        \\          if (vt < uint(RG) && c < axis_size) t_y[c] = HY4HC_RD(wn, c, TW_DT) * static_cast<float>(t_y[c] * inv);
        \\        }
        \\      }
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\
    ;

    /// The expand form's `y` as `W_o`'s launch's finish and norm give it (`rows_finish_rms_thru`), from that launch's k-split
    /// partials `op` (`[L * OSPLIT, D]` f32), its `osvh` and the norm's `ow` and ε (`OEPS`, f32 bits): each simdgroup
    /// finishes its 128-blocks into `t_y` (the parts summed in order, H128, `psc · svh`, the bf16 rounding), squares four
    /// neighbours of a block by fused multiply-adds, sums them a block by `simd_sum` and the blocks' sums by simdgroup 0,
    /// and leaves `ow · (y · inv)` in `t_y`, as that finish's one threadgroup does.
    const o_norm =
        \\#ifdef SUSHI_METALLIB
        \\threadgroup float t_y[3072], t_ls[32], t_inv[1];
        \\#else
        \\threadgroup float t_y[D], t_ls[32], t_inv[1];
        \\#endif
        \\{
        \\#pragma clang fp contract(off)
        \\  const uint NB = uint(D) / 128u;
        \\  const float psc = 0.08838834764831845f;
        \\  if (sg == 0) t_ls[lane] = 0.0f;
        \\  for (uint blk = sg; blk < NB; blk += uint(TG) / 32u) {
        \\    const uint b = blk * 128u + lane;
        \\    float4 v = 0.0f;
        \\#ifndef SUSHI_METALLIB
        \\    #pragma clang loop unroll(full)
        \\#endif
        \\    for (uint s = 0u; s < uint(OSPLIT); s++) {
        \\      const device float *p = op + ((size_t)l * uint(OSPLIT) + s) * uint(D) + b;
        \\      v += float4(p[0], p[32], p[64], p[96]);
        \\    }
        \\    v = trellis_h128(v, lane);
        \\    t_y[b] = float(bfloat16_t(v.x * psc * float(osvh[b])));
        \\    t_y[b + 32u] = float(bfloat16_t(v.y * psc * float(osvh[b + 32u])));
        \\    t_y[b + 64u] = float(bfloat16_t(v.z * psc * float(osvh[b + 64u])));
        \\    t_y[b + 96u] = float(bfloat16_t(v.w * psc * float(osvh[b + 96u])));
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (uint blk = sg; blk < NB; blk += uint(TG) / 32u) {
        \\    float acc = 0.0f;
        \\    for (int i = 0; i < 4; i++) {
        \\      const float tx = t_y[blk * 128u + lane * 4u + uint(i)];
        \\      acc = metal::fma(tx, tx, acc);
        \\    }
        \\    acc = simd_sum(acc);
        \\    if (lane == 0) t_ls[blk] = acc;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (sg == 0) {
        \\    const float acc = simd_sum(t_ls[lane]);
        \\    if (lane == 0) t_inv[0] = metal::precise::rsqrt(acc / uint(D) + as_type<float>(OEPS));
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (uint blk = sg; blk < NB; blk += uint(TG) / 32u) {
        \\    for (int i = 0; i < 4; i++) {
        \\      const uint c = blk * 128u + lane * 4u + uint(i);
        \\      t_y[c] = HY4HC_RD(ow, c, TW_DT) * (t_y[c] * t_inv[0]);
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\
    ;

    /// The expand form's `y` as `rows_finish_rms_thru` norms W_o's finished rows `oy` (`[L, D]` f32) by `ow` and ε (`OEPS`):
    /// `o_norm` past its finish, each simdgroup's 128-blocks read from `oy` in that finish's lanes, into `t_y`.
    const o_rows_norm =
        \\#ifdef SUSHI_METALLIB
        \\threadgroup float t_y[3072], t_ls[32], t_inv[1];
        \\#else
        \\threadgroup float t_y[D], t_ls[32], t_inv[1];
        \\#endif
        \\{
        \\#pragma clang fp contract(off)
        \\  const uint NB = uint(D) / 128u, SGN = uint(TG) / 32u, BR = (NB + SGN - 1u) / SGN;
        \\  const device float *yr = oy + size_t(l) * D;
        \\  if (sg == 0 && lane >= NB) t_ls[lane] = 0.0f;
        \\  if (BR <= 2u) {
        \\    float tx[2][4];
        \\    #pragma clang loop unroll(full)
        \\    for (uint i = 0u; i < 2u; i++) {
        \\      if (i >= BR) break;
        \\      const uint blk = sg + i * SGN;
        \\      if (blk < NB) {
        \\        float acc = 0.0f;
        \\        for (int q = 0; q < 4; q++) {
        \\          tx[i][q] = yr[blk * 128u + lane * 4u + uint(q)];
        \\          acc = metal::fma(tx[i][q], tx[i][q], acc);
        \\        }
        \\        acc = simd_sum(acc);
        \\        if (lane == 0) t_ls[blk] = acc;
        \\      }
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    if (sg == 0) {
        \\      const float acc = simd_sum(t_ls[lane]);
        \\      if (lane == 0) t_inv[0] = metal::precise::rsqrt(acc / uint(D) + as_type<float>(OEPS));
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    #pragma clang loop unroll(full)
        \\    for (uint i = 0u; i < 2u; i++) {
        \\      if (i >= BR) break;
        \\      const uint blk = sg + i * SGN;
        \\      if (blk < NB) for (int q = 0; q < 4; q++) {
        \\        const uint c = blk * 128u + lane * 4u + uint(q);
        \\        t_y[c] = HY4HC_RD(ow, c, TW_DT) * (tx[i][q] * t_inv[0]);
        \\      }
        \\    }
        \\  } else {
        \\    for (uint i = 0u; i < BR; i++) {
        \\      const uint blk = sg + i * SGN;
        \\      if (blk < NB) {
        \\        float acc = 0.0f;
        \\        for (int q = 0; q < 4; q++) {
        \\          const uint c = blk * 128u + lane * 4u + uint(q);
        \\          const float v = yr[c];
        \\          t_y[c] = v;
        \\          acc = metal::fma(v, v, acc);
        \\        }
        \\        acc = simd_sum(acc);
        \\        if (lane == 0) t_ls[blk] = acc;
        \\      }
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    if (sg == 0) {
        \\      const float acc = simd_sum(t_ls[lane]);
        \\      if (lane == 0) t_inv[0] = metal::precise::rsqrt(acc / uint(D) + as_type<float>(OEPS));
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    for (uint i = 0u; i < BR; i++) {
        \\      const uint blk = sg + i * SGN;
        \\      if (blk < NB) for (int q = 0; q < 4; q++) {
        \\        const uint c = blk * 128u + lane * 4u + uint(q);
        \\        t_y[c] = HY4HC_RD(ow, c, TW_DT) * (t_y[c] * t_inv[0]);
        \\      }
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\
    ;

    // Pack rows into vector components so each lane still owns exactly the scalar kernel's columns.
    // Fused 4-row norm (TG=1024, D=3072) avoids per-row barriers and 4-way TG bank conflicts.
    const tile_header =
        \\const int tiles = TG == 1024 && D == 3072 && threads_per_grid.y < uint(x_shape[0]) ? x_shape[0] / 4 : 0;
        \\const int group_row = int(threadgroup_position_in_grid.y);
        \\const bool tiled = (TG == 1024 && D == 3072) && (threadgroup_position_in_grid.y < uint(tiles));
        \\const int first_row = tiled ? 4 * group_row : group_row + 3 * tiles;
        \\const int l = first_row;
        \\
    ;

    const tile_expand_norm_body =
        \\float4 y4[3] = {};
        \\if (tiled) {
        \\  if (tid < 768u) {
        \\    const uint c0 = tid * 4u;
        \\    if (HY4HC_ALIGNED4(a, TA_DT)) {
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < 4; ++r) {
        \\        const size_t base_a = size_t(first_row + r) * 3072u + c0;
        \\        const float4 v4 = HY4HC_RD4(a, base_a, TA_DT);
        \\        float acc = v4.x * v4.x;
        \\        acc += v4.y * v4.y;
        \\        acc += v4.z * v4.z;
        \\        acc += v4.w * v4.w;
        \\        acc = simd_sum(acc);
        \\        if (lane == 0u) t_d[r][sg] = acc;
        \\      }
        \\    } else {
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < 4; ++r) {
        \\        float acc = 0.0f;
        \\        const size_t base_a = size_t(first_row + r) * 3072u + c0;
        \\        #pragma clang loop unroll(full)
        \\        for (uint i = 0u; i < 4u; ++i) {
        \\          const float v = HY4HC_RD(a, base_a + i, TA_DT);
        \\          acc += v * v;
        \\        }
        \\        acc = simd_sum(acc);
        \\        if (lane == 0u) t_d[r][sg] = acc;
        \\      }
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float inv4[4];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 4; ++r) {
        \\    const float acc = simd_sum(lane < 24u ? t_d[r][lane] : 0.0f);
        \\    inv4[r] = metal::precise::rsqrt(acc / 3072.0f + as_type<float>(EPS));
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 3; ++i) {
        \\    const uint d = tid + uint(i) * 1024u;
        \\    const float wv = HY4HC_RD(wn, d, TW_DT);
        \\    y4[i] = float4(
        \\      wv * static_cast<float>(HY4HC_RD(a, size_t(first_row + 0) * 3072u + d, TA_DT) * inv4[0]),
        \\      wv * static_cast<float>(HY4HC_RD(a, size_t(first_row + 1) * 3072u + d, TA_DT) * inv4[1]),
        \\      wv * static_cast<float>(HY4HC_RD(a, size_t(first_row + 2) * 3072u + d, TA_DT) * inv4[2]),
        \\      wv * static_cast<float>(HY4HC_RD(a, size_t(first_row + 3) * 3072u + d, TA_DT) * inv4[3]));
        \\  }
        \\} else {
        \\
    ;

    const tile_back_inner_body =
        \\float4 y4[3] = {};
        \\if (tiled) {
        \\  float4 tv0 = float4(0.0f), tv1 = float4(0.0f), tv2 = float4(0.0f), tv3 = float4(0.0f);
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 4; ++r) {
        \\    {
        \\#pragma clang fp contract(off)
        \\      if (sg < 24u) {
        \\        const float psc = 0.08838834764831845f;
        \\        const uint col = sg * 128u + lane;
        \\        const size_t xb = size_t(first_row + r) * 3072u + col;
        \\        float4 va = trellis_h128(float4(float(a[xb]), float(a[xb + 32u]), float(a[xb + 64u]), float(a[xb + 96u])), lane);
        \\        float4 vb = trellis_h128(float4(float(b[xb]), float(b[xb + 32u]), float(b[xb + 64u]), float(b[xb + 96u])), lane);
        \\        t_y[col] = float(bfloat16_t(va.x * psc * float(asvh[col]))) + float(bfloat16_t(vb.x * psc * float(bsvh[col])));
        \\        t_y[col + 32u] = float(bfloat16_t(va.y * psc * float(asvh[col + 32u]))) + float(bfloat16_t(vb.y * psc * float(bsvh[col + 32u])));
        \\        t_y[col + 64u] = float(bfloat16_t(va.z * psc * float(asvh[col + 64u]))) + float(bfloat16_t(vb.z * psc * float(bsvh[col + 64u])));
        \\        t_y[col + 96u] = float(bfloat16_t(va.w * psc * float(asvh[col + 96u]))) + float(bfloat16_t(vb.w * psc * float(bsvh[col + 96u])));
        \\      }
        \\    }
        \\    simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    if (sg < 24u) {
        \\      const float4 v = *((const threadgroup float4*)(t_y + tid * 4u));
        \\      if (r == 0) tv0 = v; else if (r == 1) tv1 = v; else if (r == 2) tv2 = v; else tv3 = v;
        \\      float acc = 0.0f;
        \\      acc += v.x * v.x;
        \\      acc += v.y * v.y;
        \\      acc += v.z * v.z;
        \\      acc += v.w * v.w;
        \\      acc = simd_sum(acc);
        \\      if (lane == 0u) t_d[r][sg] = acc;
        \\    }
        \\    simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  const float iv0 = metal::precise::rsqrt(simd_sum(lane < 24u ? t_d[0][lane] : 0.0f) / 3072.0f + as_type<float>(EPS));
        \\  const float iv1 = metal::precise::rsqrt(simd_sum(lane < 24u ? t_d[1][lane] : 0.0f) / 3072.0f + as_type<float>(EPS));
        \\  const float iv2 = metal::precise::rsqrt(simd_sum(lane < 24u ? t_d[2][lane] : 0.0f) / 3072.0f + as_type<float>(EPS));
        \\  const float iv3 = metal::precise::rsqrt(simd_sum(lane < 24u ? t_d[3][lane] : 0.0f) / 3072.0f + as_type<float>(EPS));
        \\  float4 wn4 = float4(0.0f);
        \\  if (tid < 768u) {
        \\    const uint c0 = tid * 4u;
        \\    wn4 = HY4HC_ALIGNED4(wn, TW_DT)
        \\      ? HY4HC_RD4(wn, c0, TW_DT)
        \\      : float4(HY4HC_RD(wn, c0 + 0u, TW_DT), HY4HC_RD(wn, c0 + 1u, TW_DT), HY4HC_RD(wn, c0 + 2u, TW_DT), HY4HC_RD(wn, c0 + 3u, TW_DT));
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 4; ++r) {
        \\    if (tid < 768u) {
        \\      const float4 vr = (r == 0) ? tv0 : ((r == 1) ? tv1 : ((r == 2) ? tv2 : tv3));
        \\      const float iv = (r == 0) ? iv0 : ((r == 1) ? iv1 : ((r == 2) ? iv2 : iv3));
        \\      *((threadgroup float4*)(t_y + tid * 4u)) = float4(
        \\        wn4.x * static_cast<float>(vr.x * iv),
        \\        wn4.y * static_cast<float>(vr.y * iv),
        \\        wn4.z * static_cast<float>(vr.z * iv),
        \\        wn4.w * static_cast<float>(vr.w * iv));
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    for (int i = 0; i < 3; ++i) y4[i] = float4(y4[i].yzw, t_y[tid + i * 1024]);
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\} else {
        \\
    ;

    const tile_finish =
        \\}
        \\if (tiled) {
        \\#pragma clang fp contract(off)
        \\  // Scalar streams avoid keeping both vectors and their extracts live through the dot loop.
        \\  float streams[12][4], ss[4] = {};
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < 4; ++c) {
        \\    float4 p;
        \\    for (int r = 0; r < 4; ++r) p[r] = pin[(l + r) * 4 + c];
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 3; ++i) {
        \\      const int k = c * 3 + i;
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < 4; ++r) {
        \\        const uint o = (l + r) * 12288u + k * 1024u + tid;
        \\        const float v = p[r] * y4[i][r] + x[o];
        \\        streams[k][r] = v;
        \\        m[o] = v;
        \\        ss[r] = metal::fma(v, v, ss[r]);
        \\      }
        \\    }
        \\  }
        \\  // Reuse the retired norm row for 9 x 32 partials, four rows apiece.
        \\  threadgroup float *parts = t_y;
        \\  #pragma clang loop unroll(disable)
        \\  for (int j = 0; j < 9; ++j) {
        \\    float dot[4] = {};
        \\    if (j == 8) {
        \\      for (int r = 0; r < 4; ++r) dot[r] = ss[r];
        \\    } else {
        \\      #pragma clang loop unroll(full)
        \\      for (int k = 0; k < 12; ++k) {
        \\        const float weight = fn[j * 12288u + k * 1024u + tid];
        \\        for (int r = 0; r < 4; ++r) dot[r] = metal::fma(streams[k][r], weight, dot[r]);
        \\      }
        \\    }
        \\    for (int r = 0; r < 4; ++r) {
        \\      const float v = metal::simd_sum(dot[r]);
        \\      if (lane == 0) parts[(sg * 9 + j) * 4 + r] = v;
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float pre_v = 0.0f;
        \\  if (lane < 16u || (sg == 0u && lane < 32u)) {
        \\    const int j = int(lane) / 4, r = int(lane) % 4;
        \\    float da = 0.0f, ds = 0.0f;
        \\    for (int g = 0; g < 32; ++g) {
        \\      da += parts[(g * 9 + j) * 4 + r];
        \\      ds += parts[(g * 9 + 8) * 4 + r];
        \\    }
        \\    const float z = da * metal::precise::rsqrt(ds / 12288.0f + e0) * scale[j / 4] + HY4HC_RD(base, j, TBASE_DT);
        \\    const float v = 1.0f / (1.0f + metal::precise::exp(-z));
        \\    if (j < 4) pre_v = v + e1;
        \\    else post[(l + r) * 4 + j - 4] = v * e2 + e1;
        \\  }
        \\  float hv[3][4] = {}, sq[4] = {};
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 4; ++r) {
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < 4; ++j) {
        \\      const float pv = metal::simd_broadcast(pre_v, ushort(j * 4 + r));
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 3; ++i) hv[i][r] += pv * streams[j * 3 + i][r];
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 3; ++i) sq[r] += hv[i][r] * hv[i][r];
        \\  }
        \\  threadgroup float *norm = parts + 9 * 128;
        \\  for (int r = 0; r < 4; ++r) {
        \\    const float v = metal::simd_sum(sq[r]);
        \\    if (lane == 0) norm[sg * 4 + r] = v;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float inv_l = 0.0f;
        \\  if (lane < 4u) {
        \\    float total = 0.0f;
        \\    for (int g = 0; g < 32; ++g) total += norm[g * 4 + int(lane)];
        \\    inv_l = metal::precise::rsqrt(total / 3072.0f + e0);
        \\  }
        \\  const float inv0 = metal::simd_broadcast(inv_l, 0);
        \\  const float inv1 = metal::simd_broadcast(inv_l, 1);
        \\  const float inv2 = metal::simd_broadcast(inv_l, 2);
        \\  const float inv3 = metal::simd_broadcast(inv_l, 3);
        \\  for (int i = 0; i < 3; ++i) {
        \\    const uint d = tid + i * 1024u;
        \\    const float weight = HY4HC_RD(w, d, TW_DT);
        \\    h_out[(l + 0) * 3072u + d] = weight * (hv[i][0] * inv0);
        \\    h_out[(l + 1) * 3072u + d] = weight * (hv[i][1] * inv1);
        \\    h_out[(l + 2) * 3072u + d] = weight * (hv[i][2] * inv2);
        \\    h_out[(l + 3) * 3072u + d] = weight * (hv[i][3] * inv3);
        \\  }
        \\  return;
        \\}
        \\
    ;

    /// A launch's form: the plain mix, the mix of the stream expanded by a sublayer's output `y`, or by the combine norm of
    /// `a + b` it computes first (`back`: the layer boundary); or expanded by `y` finished and normed from W_o's partials
    /// in the launch (`expand_parts`), or normed from W_o's finished rows (`expand_rows`).
    pub const Form = enum { plain, expand, back, back_inner, expand_norm, expand_parts, expand_rows };

    pub fn kernelSource(comptime f: Form, comptime w: bool) [:0]const u8 {
        const inline_y = w and (f == .back or f == .expand_rows);
        const stream = if (inline_y)
            "#define Y_VAL(d) norm_y((d))\n#define STREAM_Y(o, j, yv) (pin[l * HC + (j)] * (yv) + float(x[o]))\n#define STREAM(o, k) (pin[l * HC + (k) / D] * norm_y((k) % D) + float(x[o]))\n#define STORE_M m[o] = v\n"
        else switch (f) {
            .plain => "#define Y_VAL(d) 0.0f\n#define STREAM_Y(o, j, yv) float(x[o])\n#define STREAM(o, k) float(x[o])\n#define STORE_M (void)0\n",
            .expand => "#define Y_VAL(d) HY4HC_RD(y, size_t(l) * D + (d), TY_DT)\n#define STREAM_Y(o, j, yv) (pin[l * HC + (j)] * (yv) + float(x[o]))\n#define STREAM(o, k) (pin[l * HC + (k) / D] * HY4HC_RD(y, size_t(l) * D + (k) % D, TY_DT) + float(x[o]))\n#define STORE_M m[o] = v\n",
            .back, .back_inner, .expand_norm, .expand_parts, .expand_rows => "#define Y_VAL(d) t_y[(d)]\n#define STREAM_Y(o, j, yv) (pin[l * HC + (j)] * (yv) + float(x[o]))\n#define STREAM(o, k) (pin[l * HC + (k) / D] * t_y[(k) % D] + float(x[o]))\n#define STORE_M m[o] = v\n",
        };
        const tile = !w and (f == .expand_norm or f == .back_inner);
        const prefix = if (tile) sub(head, "const int l = threadgroup_position_in_grid.y;", "") else head;
        const first = if (inline_y) wideNorm(f == .back) else switch (f) {
            .plain, .expand => "",
            .back => norm_storage ++ back_norm,
            .back_inner => norm_storage ++ (if (tile) tile_header ++ tile_back_inner_body else "") ++
                back_inner_norm ++ (if (tile) tile_finish else ""),
            .expand_norm => norm_storage ++ (if (tile) tile_header ++ tile_expand_norm_body else "") ++
                backNorm(false) ++ (if (tile) tile_finish else ""),
            .expand_parts => o_norm,
            .expand_rows => o_rows_norm,
        };
        // Where the collapse reads its stream values and norm weight: the wide launch's prefetch, else the inputs.
        const sums = if (w) "#define SV(j, i, d) sv[(j)][(i)]\n#define WV(i, d) HY4HC_RD(w, d, TW_DT)\n" ++ wide_sums else "#define SV(j, i, d) (cache_sv ? sv[(j)][(i)] : STREAM((size_t(l) * HC + (j)) * D + (d), (j) * D + (d)))\n#define WV(i, d) HY4HC_RD(w, d, TW_DT)\n" ++ mix_sums;
        // A wide grid's padding row (`build`) returns before it reads.
        const gate = if (w) "if (l >= x_shape[0]) return;\n" else "";
        return
        \\#ifdef SUSHI_METALLIB
        \\#define HY4HC_RD(p, i, dt) sushi_fc_ld((p), (i), (dt))
        \\#define HY4HC_RD4(p, i, dt) sushi_fc_ld4((p), (i), (dt))
        \\#define HY4HC_ALIGNED4(p, dt) ((reinterpret_cast<size_t>(p) & ((dt) == SUSHI_DT_F32 ? 15u : 7u)) == 0u)
        \\#else
        \\#define HY4HC_RD(p, i, dt) float((p)[(i)])
        \\#define HY4HC_RD4(p, i, dt) float4(float((p)[(i)]), float((p)[(i) + 1u]), float((p)[(i) + 2u]), float((p)[(i) + 3u]))
        \\#define HY4HC_ALIGNED4(p, dt) true
        \\#endif
        \\
        ++ stream ++ prefix ++ gate ++ first ++ "\n{\n#pragma clang fp contract(off)\n" ++ sums ++ mix_tail ++ "}\n";
    }

    pub const HC_HEADER: [:0]const u8 = shared_hc.HC_HEADER;

    fn identitySplit(comptime with_post: bool) []const u8 {
        return
        \\#pragma clang fp contract(off)
        \\const int l = threadgroup_position_in_grid.y;
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
        \\const int D = x_shape[2];
        \\threadgroup float t_pre[8];
        \\if (tid < HC) {
        \\  const float pv = 1.0f / (1.0f + metal::precise::exp(-z[l * ZW + tid])) + eps[1];
        \\  t_pre[tid] = pv;
        \\  pre[l * HC + tid] = pv;
        \\
        ++ (if (with_post)
            \\  post[l * HC + tid] = (1.0f / (1.0f + metal::precise::exp(-z[l * ZW + HC + tid]))) * eps[2] + eps[1];
            \\
        else
            "") ++
            \\}
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\float cp[8];
            \\for (int j = 0; j < HC; ++j) cp[j] = t_pre[j];
            \\
        ;
    }

    const HC_COLLAPSE_NORM =
        \\float ss = 0.0f;
        \\for (int d = tid; d < D; d += TG) {
        \\  float h = 0.0f;
        \\  for (int j = 0; j < HC; ++j) h += cp[j] * float(x[(size_t(l) * HC + j) * D + d]);
        \\  const T hb = T(h);
        \\  h_out[size_t(l) * D + d] = hb;
        \\  ss += float(hb) * float(hb);
        \\}
        \\threadgroup float t_s[32];
        \\ss = metal::simd_sum(ss);
        \\if (thread_index_in_simdgroup == 0) t_s[sg] = ss;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\float tot = 0.0f;
        \\for (int g = 0; g < TG / 32; ++g) tot += t_s[g];
        \\const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
        \\for (int d = tid; d < D; d += TG) {
        \\  const size_t o = size_t(l) * D + d;
        \\  h_out[o] = w[d] * T(float(h_out[o]) * inv);
        \\}
    ;

    pub const HC_IDENT_NORM_SOURCE: [:0]const u8 = identitySplit(true) ++ HC_COLLAPSE_NORM;
    pub const HC_IDENT_HEAD_SOURCE: [:0]const u8 = identitySplit(false) ++ HC_COLLAPSE_NORM;
    pub const HC_IDENT_EXPAND_SOURCE: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\const int d = int(thread_position_in_grid.x), l = int(thread_position_in_grid.y), k = int(thread_position_in_grid.z);
        \\const int D = h_shape[2];
        \\if (d >= D) return;
        \\const size_t o = (size_t(l) * HC + k) * D + d;
        \\out[o] = post[l * HC + k] * float(y[size_t(l) * D + d]) + float(h[o]);
    ;

    fn sub(comptime src: []const u8, comptime old: []const u8, comptime new: []const u8) [:0]const u8 {
        const at = std.mem.indexOf(u8, src, old) orelse @compileError("kernel text not found: " ++ old);
        return src[0..at] ++ new ++ src[at + old.len ..] ++ "";
    }

    pub const HC_IDENT_MIX_EXPAND_SOURCE: [:0]const u8 = sub(sub(shared_hc.HC_MIX_SOURCE, "L = x_shape[0];", "L = h_shape[0], D = h_shape[2];"), "const float v = l0 + r < L ? float(x[size_t(l0 + r) * N + k]) : 0.0f;",
        \\float v = 0.0f;
        \\    if (l0 + r < L) {
        \\      const size_t o = size_t(l0 + r) * N + k;
        \\      v = post[(l0 + r) * HC + k / D] * float(y[size_t(l0 + r) * D + k % D]) + float(h[o]);
        \\      if (threadgroup_position_in_grid.x == 0) m[o] = v;
        \\    }
    );
};

// ── hy4_row.zig ──
pub const row = struct {
    pub const source: [:0]const u8 =
        \\using B4 = metal::vec<bfloat16_t, 4>;
        \\using F4 = metal::vec<float, 4>;
        \\constexpr int TN = 4;
        \\constexpr int BLOCK_N = 32 * TN;
        \\constexpr int MAX_R = 16;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\int out_row = (int(threadgroup_position_in_grid.x) * NSG + int(sg)) * TM;
        \\const device bfloat16_t* mat = w + (size_t)out_row * (size_t)K;
        \\#ifndef SUSHI_METALLIB
        \\static_assert(K % BLOCK_N == 0, "a row off the gemv tile");
        \\#endif
        \\float result[MAX_R][TM];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < MAX_R; ++r) {
        \\  if (r >= R) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int t = 0; t < TM; ++t) result[r][t] = 0.0f;
        \\}
        \\int bn = int(lane) * TN;
        \\const int n_iter = K / BLOCK_N;
        \\for (int i = 0; i < n_iter; ++i) {
        \\  float inter[TM][TN];
        \\  #pragma clang loop unroll(full)
        \\  for (int t = 0; t < TM; ++t) {
        \\    const B4 mv = *(const device B4*)(mat + (size_t)t * (size_t)K + bn);
        \\    #pragma clang loop unroll(full)
        \\    for (int tn = 0; tn < TN; ++tn) inter[t][tn] = static_cast<float>(mv[tn]);
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < MAX_R; ++r) {
        \\    if (r >= R) break;
        \\    const F4 cv = *(const device F4*)(x + (size_t)r * (size_t)K + bn);
        \\    #pragma clang loop unroll(full)
        \\    for (int t = 0; t < TM; ++t) {
        \\      #pragma clang loop unroll(full)
        \\      for (int tn = 0; tn < TN; ++tn) result[r][t] += inter[t][tn] * cv[tn];
        \\    }
        \\  }
        \\  bn += BLOCK_N;
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < MAX_R; ++r) {
        \\  if (r >= R) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int t = 0; t < TM; ++t) {
        \\    #pragma clang loop unroll(full)
        \\    for (ushort sn = 16; sn >= 1; sn >>= 1) result[r][t] += simd_shuffle_down(result[r][t], sn);
        \\  }
        \\}
        \\if (lane == 0u) {
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < MAX_R; ++r) {
        \\    if (r >= R) break;
        \\    #pragma clang loop unroll(full)
        \\    for (int t = 0; t < TM; ++t) out[(size_t)r * (size_t)N + out_row + t] = result[r][t];
        \\  }
        \\}
    ;

    pub const wide_source: [:0]const u8 =
        \\using B4 = metal::vec<bfloat16_t, 4>;
        \\using F4 = metal::vec<float, 4>;
        \\constexpr int TM = 4, TN = 4, BN = 8, SN = 32;
        \\constexpr int BLOCK_N = BN * SN * TN;
        \\constexpr int MAX_R = 16;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\threadgroup float tgp[BN * MAX_R * TM];
        \\float result[MAX_R][TM];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < MAX_R; r++) {
        \\  if (r >= R) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; tm++) result[r][tm] = 0.0f;
        \\}
        \\const int out_row = int(threadgroup_position_in_grid.x) * TM;
        \\const device bfloat16_t* mat = w + (size_t)out_row * (size_t)K;
        \\int bn = (SN * int(sg) + int(lane)) * TN;
        \\const int n_iter = K / BLOCK_N;
        \\const int leftover = K - BLOCK_N * n_iter;
        \\for (int i = 0; i < n_iter; ++i) {
        \\  if ((K & 3) == 0) {
        \\    B4 mv[TM];
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; tm++) {
        \\      mv[tm] = *(const device B4*)(mat + (size_t)tm * (size_t)K + (size_t)bn);
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < MAX_R; r++) {
        \\      if (r >= R) break;
        \\      const F4 cv = *(const device F4*)(x + (size_t)r * (size_t)K + (size_t)bn);
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; tm++) {
        \\        #pragma clang loop unroll(full)
        \\        for (int tn = 0; tn < TN; tn++) result[r][tm] += static_cast<float>(mv[tm][tn]) * cv[tn];
        \\      }
        \\    }
        \\  } else {
        \\    float inter[TM][TN];
        \\    size_t mat_offset = 0;
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; tm++) {
        \\      #pragma clang loop unroll(full)
        \\      for (int tn = 0; tn < TN; tn++) inter[tm][tn] = static_cast<float>(mat[mat_offset + (size_t)bn + tn]);
        \\      mat_offset += (size_t)K;
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < MAX_R; r++) {
        \\      if (r >= R) break;
        \\      const device float* xr = x + (size_t)r * (size_t)K;
        \\      float v_coeff[TN];
        \\      #pragma clang loop unroll(full)
        \\      for (int tn = 0; tn < TN; tn++) v_coeff[tn] = xr[(size_t)bn + tn];
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; tm++) {
        \\        #pragma clang loop unroll(full)
        \\        for (int tn = 0; tn < TN; tn++) result[r][tm] += inter[tm][tn] * v_coeff[tn];
        \\      }
        \\    }
        \\  }
        \\  bn += BLOCK_N;
        \\}
        \\if (leftover > 0) {
        \\  if ((K & 3) == 0) {
        \\    const bool in_bounds = bn < K;
        \\    B4 mv[TM];
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; tm++) {
        \\      mv[tm] = in_bounds ? *(const device B4*)(mat + (size_t)tm * (size_t)K + (size_t)bn) : B4(0);
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < MAX_R; r++) {
        \\      if (r >= R) break;
        \\      const F4 cv = in_bounds ? *(const device F4*)(x + (size_t)r * (size_t)K + (size_t)bn) : F4(0.0f);
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; tm++) {
        \\        #pragma clang loop unroll(full)
        \\        for (int tn = 0; tn < TN; tn++) result[r][tm] += static_cast<float>(mv[tm][tn]) * cv[tn];
        \\      }
        \\    }
        \\  } else {
        \\    float inter[TM][TN];
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; tm++) {
        \\      #pragma clang loop unroll(full)
        \\      for (int tn = 0; tn < TN; tn++) inter[tm][tn] = bn + tn < K ? static_cast<float>(mat[(size_t)tm * (size_t)K + (size_t)bn + tn]) : 0.0f;
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < MAX_R; r++) {
        \\      if (r >= R) break;
        \\      const device float* xr = x + (size_t)r * (size_t)K;
        \\      float v_coeff[TN];
        \\      #pragma clang loop unroll(full)
        \\      for (int tn = 0; tn < TN; tn++) v_coeff[tn] = bn + tn < K ? xr[(size_t)bn + tn] : 0.0f;
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; tm++) {
        \\        #pragma clang loop unroll(full)
        \\        for (int tn = 0; tn < TN; tn++) result[r][tm] += inter[tm][tn] * v_coeff[tn];
        \\      }
        \\    }
        \\  }
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < MAX_R; r++) {
        \\  if (r >= R) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; tm++) {
        \\    #pragma clang loop unroll(full)
        \\    for (ushort sn = SN / 2; sn >= 1; sn >>= 1) result[r][tm] += simd_shuffle_down(result[r][tm], sn);
        \\  }
        \\}
        \\threadgroup float* mine = tgp + sg * (R * TM);
        \\if (lane == 0) {
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < MAX_R; r++) {
        \\    if (r >= R) break;
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; tm++) mine[r * TM + tm] = result[r][tm];
        \\  }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (sg == 0 && lane == 0) {
        \\  #pragma clang loop unroll(full)
        \\  for (int sgn = 1; sgn < BN; sgn++) {
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < MAX_R; r++) {
        \\      if (r >= R) break;
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; tm++) result[r][tm] += tgp[sgn * (R * TM) + r * TM + tm];
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < MAX_R; r++) {
        \\    if (r >= R) break;
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; tm++) out[(size_t)r * (size_t)N + out_row + tm] = result[r][tm];
        \\  }
        \\}
    ;

    pub const thru_source: [:0]const u8 =
        \\using B4 = metal::vec<bfloat16_t, 4>;
        \\using F4 = metal::vec<float, 4>;
        \\#ifndef SUSHI_METALLIB
        \\using X4 = metal::vec<decltype(x[0] + x[0]), 4>;
        \\#endif
        \\constexpr int TM = 2;
        \\constexpr int NSG = 2;
        \\constexpr int TN = 4;
        \\constexpr int BLOCK_N = 32 * TN;
        \\constexpr int MAX_R = 16;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\int out_row = (int(threadgroup_position_in_grid.x) * NSG + int(sg)) * TM;
        \\const device bfloat16_t* mat = w + (size_t)out_row * (size_t)K;
        \\#ifndef SUSHI_METALLIB
        \\static_assert(K % BLOCK_N == 0, "a row off the gemv tile");
        \\#endif
        \\float result[MAX_R][TM];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < MAX_R; ++r) {
        \\  if (r >= R) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int t = 0; t < TM; ++t) result[r][t] = 0.0f;
        \\}
        \\int bn = int(lane) * TN;
        \\const int n_iter = K / BLOCK_N;
        \\for (int i = 0; i < n_iter; ++i) {
        \\  F4 cv[MAX_R];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < MAX_R; ++r) {
        \\    if (r >= R) break;
        \\#if defined(SUSHI_METALLIB)
        \\    const float4 sv = sushi_fc_ld4(x, (size_t)r * (size_t)K + (size_t)bn, XT_DT);
        \\#else
        \\    const X4 sv = *(const device X4*)(x + (size_t)r * (size_t)K + (size_t)bn);
        \\#endif
        \\    const auto xv = sv;
        \\    cv[r] = F4(
        \\      static_cast<float>(static_cast<bfloat16_t>(xv[0])),
        \\      static_cast<float>(static_cast<bfloat16_t>(xv[1])),
        \\      static_cast<float>(static_cast<bfloat16_t>(xv[2])),
        \\      static_cast<float>(static_cast<bfloat16_t>(xv[3])));
        \\  }
        \\  const B4 m0 = *(const device B4*)(mat + bn);
        \\  const B4 m1 = *(const device B4*)(mat + (size_t)K + bn);
        \\  {
        \\    const float w0 = static_cast<float>(m0[0]), w1 = static_cast<float>(m0[1]);
        \\    const float w2 = static_cast<float>(m0[2]), w3 = static_cast<float>(m0[3]);
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < MAX_R; ++r) {
        \\      if (r >= R) break;
        \\      result[r][0] += w0 * cv[r][0];
        \\      result[r][0] += w1 * cv[r][1];
        \\      result[r][0] += w2 * cv[r][2];
        \\      result[r][0] += w3 * cv[r][3];
        \\    }
        \\  }
        \\  {
        \\    const float w0 = static_cast<float>(m1[0]), w1 = static_cast<float>(m1[1]);
        \\    const float w2 = static_cast<float>(m1[2]), w3 = static_cast<float>(m1[3]);
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < MAX_R; ++r) {
        \\      if (r >= R) break;
        \\      result[r][1] += w0 * cv[r][0];
        \\      result[r][1] += w1 * cv[r][1];
        \\      result[r][1] += w2 * cv[r][2];
        \\      result[r][1] += w3 * cv[r][3];
        \\    }
        \\  }
        \\  bn += BLOCK_N;
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < MAX_R; ++r) {
        \\  if (r >= R) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int t = 0; t < TM; ++t) {
        \\    #pragma clang loop unroll(full)
        \\    for (ushort sn = 16; sn >= 1; sn >>= 1) result[r][t] += simd_shuffle_down(result[r][t], sn);
        \\  }
        \\}
        \\if (lane == 0u) {
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < MAX_R; ++r) {
        \\    if (r >= R) break;
        \\    #pragma clang loop unroll(full)
        \\    for (int t = 0; t < TM; ++t) {
        \\      const bfloat16_t bv = static_cast<bfloat16_t>(result[r][t]);
        \\#if defined(SUSHI_METALLIB)
        \\      sushi_fc_st(out, (size_t)r * (size_t)N + out_row + t, static_cast<float>(bv), OT_DT);
        \\#else
        \\      out[(size_t)r * (size_t)N + out_row + t] = static_cast<OT>(bv);
        \\#endif
        \\    }
        \\  }
        \\}
    ;
};

// ── Horizontal Decode Fronts (metal_compose.HorizontalSpec + 32 B HorizontalGridParams) ──
pub const horiz = struct {
    const gemv_body: [:0]const u8 =
        \\__attribute__((always_inline)) static inline float2 gemv_step_row(
        \\    float2 acc,
        \\    const device uint8_t* x,
        \\    int r,
        \\    int R,
        \\    int K,
        \\    int bn,
        \\    int xt_dt,
        \\    float w00, float w01, float w02, float w03,
        \\    float w10, float w11, float w12, float w13
        \\) {
        \\  if (r < R) {
        \\    const float4 xv = sushi_fc_ld4(x, (size_t)r * (size_t)K + (size_t)bn, xt_dt);
        \\    const float c0 = static_cast<float>(static_cast<bfloat16_t>(xv[0]));
        \\    const float c1 = static_cast<float>(static_cast<bfloat16_t>(xv[1]));
        \\    const float c2 = static_cast<float>(static_cast<bfloat16_t>(xv[2]));
        \\    const float c3 = static_cast<float>(static_cast<bfloat16_t>(xv[3]));
        \\    acc.x += w00 * c0;
        \\    acc.x += w01 * c1;
        \\    acc.x += w02 * c2;
        \\    acc.x += w03 * c3;
        \\    acc.y += w10 * c0;
        \\    acc.y += w11 * c1;
        \\    acc.y += w12 * c2;
        \\    acc.y += w13 * c3;
        \\  }
        \\  return acc;
        \\}
        \\__attribute__((always_inline)) static inline void gemv_finish_row(
        \\    float2 acc,
        \\    device uint8_t* out,
        \\    uint lane,
        \\    int r,
        \\    int R,
        \\    int N,
        \\    int out_row,
        \\    int ot_dt
        \\) {
        \\  if (r < R) {
        \\    acc += simd_shuffle_down(acc, 16);
        \\    acc += simd_shuffle_down(acc, 8);
        \\    acc += simd_shuffle_down(acc, 4);
        \\    acc += simd_shuffle_down(acc, 2);
        \\    acc += simd_shuffle_down(acc, 1);
        \\    if (lane == 0u) {
        \\      const bfloat16_t b0 = static_cast<bfloat16_t>(acc.x);
        \\      const bfloat16_t b1 = static_cast<bfloat16_t>(acc.y);
        \\      sushi_fc_st(out, (size_t)r * (size_t)N + out_row + 0, static_cast<float>(b0), ot_dt);
        \\      sushi_fc_st(out, (size_t)r * (size_t)N + out_row + 1, static_cast<float>(b1), ot_dt);
        \\    }
        \\  }
        \\}
        \\template <int RB> struct Runner;
        \\template <> struct Runner<1> {
        \\  __attribute__((always_inline)) static inline void run(const device bfloat16_t* w, const device uint8_t* x, device uint8_t* out, uint2 bid, uint lane, uint sg, int R, int K, int N, int xt_dt, int ot_dt) {
        \\    using B4 = metal::vec<bfloat16_t, 4>;
        \\    constexpr int BLOCK_N = 128;
        \\    const int out_row = (int(bid.x) * 2 + int(sg)) * 2;
        \\    const device bfloat16_t* mat = w + (size_t)out_row * (size_t)K;
        \\    float2 a0 = float2(0.0f);
        \\    int bn = int(lane) * 4;
        \\    const int n_iter = K / BLOCK_N;
        \\    for (int i = 0; i < n_iter; ++i) {
        \\      const B4 m0 = *(const device B4*)(mat + bn);
        \\      const B4 m1 = *(const device B4*)(mat + (size_t)K + bn);
        \\      const float w00 = static_cast<float>(m0[0]), w01 = static_cast<float>(m0[1]), w02 = static_cast<float>(m0[2]), w03 = static_cast<float>(m0[3]);
        \\      const float w10 = static_cast<float>(m1[0]), w11 = static_cast<float>(m1[1]), w12 = static_cast<float>(m1[2]), w13 = static_cast<float>(m1[3]);
        \\      a0 = gemv_step_row(a0, x, 0, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      bn += BLOCK_N;
        \\    }
        \\    gemv_finish_row(a0, out, lane, 0, R, N, out_row, ot_dt);
        \\  }
        \\};
        \\template <> struct Runner<4> {
        \\  __attribute__((always_inline)) static inline void run(const device bfloat16_t* w, const device uint8_t* x, device uint8_t* out, uint2 bid, uint lane, uint sg, int R, int K, int N, int xt_dt, int ot_dt) {
        \\    using B4 = metal::vec<bfloat16_t, 4>;
        \\    constexpr int BLOCK_N = 128;
        \\    const int out_row = (int(bid.x) * 2 + int(sg)) * 2;
        \\    const device bfloat16_t* mat = w + (size_t)out_row * (size_t)K;
        \\    float2 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
        \\    int bn = int(lane) * 4;
        \\    const int n_iter = K / BLOCK_N;
        \\    for (int i = 0; i < n_iter; ++i) {
        \\      const B4 m0 = *(const device B4*)(mat + bn);
        \\      const B4 m1 = *(const device B4*)(mat + (size_t)K + bn);
        \\      const float w00 = static_cast<float>(m0[0]), w01 = static_cast<float>(m0[1]), w02 = static_cast<float>(m0[2]), w03 = static_cast<float>(m0[3]);
        \\      const float w10 = static_cast<float>(m1[0]), w11 = static_cast<float>(m1[1]), w12 = static_cast<float>(m1[2]), w13 = static_cast<float>(m1[3]);
        \\      a0 = gemv_step_row(a0, x, 0, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      a1 = gemv_step_row(a1, x, 1, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      a2 = gemv_step_row(a2, x, 2, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      a3 = gemv_step_row(a3, x, 3, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      bn += BLOCK_N;
        \\    }
        \\    gemv_finish_row(a0, out, lane, 0, R, N, out_row, ot_dt);
        \\    gemv_finish_row(a1, out, lane, 1, R, N, out_row, ot_dt);
        \\    gemv_finish_row(a2, out, lane, 2, R, N, out_row, ot_dt);
        \\    gemv_finish_row(a3, out, lane, 3, R, N, out_row, ot_dt);
        \\  }
        \\};
        \\template <> struct Runner<8> {
        \\  __attribute__((always_inline)) static inline void run(const device bfloat16_t* w, const device uint8_t* x, device uint8_t* out, uint2 bid, uint lane, uint sg, int R, int K, int N, int xt_dt, int ot_dt) {
        \\    using B4 = metal::vec<bfloat16_t, 4>;
        \\    constexpr int BLOCK_N = 128;
        \\    const int out_row = (int(bid.x) * 2 + int(sg)) * 2;
        \\    const device bfloat16_t* mat = w + (size_t)out_row * (size_t)K;
        \\    float2 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f), a4(0.0f), a5(0.0f), a6(0.0f), a7(0.0f);
        \\    int bn = int(lane) * 4;
        \\    const int n_iter = K / BLOCK_N;
        \\    for (int i = 0; i < n_iter; ++i) {
        \\      const B4 m0 = *(const device B4*)(mat + bn);
        \\      const B4 m1 = *(const device B4*)(mat + (size_t)K + bn);
        \\      const float w00 = static_cast<float>(m0[0]), w01 = static_cast<float>(m0[1]), w02 = static_cast<float>(m0[2]), w03 = static_cast<float>(m0[3]);
        \\      const float w10 = static_cast<float>(m1[0]), w11 = static_cast<float>(m1[1]), w12 = static_cast<float>(m1[2]), w13 = static_cast<float>(m1[3]);
        \\      a0 = gemv_step_row(a0, x, 0, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      a1 = gemv_step_row(a1, x, 1, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      a2 = gemv_step_row(a2, x, 2, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      a3 = gemv_step_row(a3, x, 3, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      a4 = gemv_step_row(a4, x, 4, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      a5 = gemv_step_row(a5, x, 5, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      a6 = gemv_step_row(a6, x, 6, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      a7 = gemv_step_row(a7, x, 7, R, K, bn, xt_dt, w00, w01, w02, w03, w10, w11, w12, w13);
        \\      bn += BLOCK_N;
        \\    }
        \\    gemv_finish_row(a0, out, lane, 0, R, N, out_row, ot_dt);
        \\    gemv_finish_row(a1, out, lane, 1, R, N, out_row, ot_dt);
        \\    gemv_finish_row(a2, out, lane, 2, R, N, out_row, ot_dt);
        \\    gemv_finish_row(a3, out, lane, 3, R, N, out_row, ot_dt);
        \\    gemv_finish_row(a4, out, lane, 4, R, N, out_row, ot_dt);
        \\    gemv_finish_row(a5, out, lane, 5, R, N, out_row, ot_dt);
        \\    gemv_finish_row(a6, out, lane, 6, R, N, out_row, ot_dt);
        \\    gemv_finish_row(a7, out, lane, 7, R, N, out_row, ot_dt);
        \\  }
        \\};
        \\template <int RB>
        \\__attribute__((always_inline)) static inline void run(const device bfloat16_t* w, const device uint8_t* x, device uint8_t* out, uint2 bid, uint lane, uint sg, int R, int K, int N, int xt_dt, int ot_dt) {
        \\  Runner<RB>::run(w, x, out, bid, lane, sg, R, K, N, xt_dt, ot_dt);
        \\}
    ;

    pub const gemv_arm_a: metal_compose.HorizontalArm = .{
        .name = "hy4_gemv_a",
        .exec_unit = .simd,
        .threads_per_tg = 64,
        .tg_bytes = 0,
        .buffers = 2,
        .tg_struct_decl = "",
        .body_fn_name = "run",
        .body_source = gemv_body,
    };

    pub const gemv_arm_b: metal_compose.HorizontalArm = .{
        .name = "hy4_gemv_b",
        .exec_unit = .simd,
        .threads_per_tg = 64,
        .tg_bytes = 0,
        .buffers = 3,
        .tg_struct_decl = "",
        .body_fn_name = "run",
        .body_source = gemv_body,
    };

    pub const gemv_spec = metal_compose.HorizontalSpec(gemv_arm_a, gemv_arm_b);

    pub const gemv_source: [:0]const u8 =
        \\using namespace hz_hy4_gemv_a__hy4_gemv_b;
        \\const HorizontalGridParams hgrid = *reinterpret_cast<const device HorizontalGridParams*>(hgrid_raw);
        \\const uint tgid = threadgroup_position_in_grid.x;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const bool run_b = hgrid.b_first ? (tgid < hgrid.nb) : (tgid >= hgrid.na);
        \\if (!run_b) {
        \\  const uint local_tg = hgrid.b_first ? (tgid - hgrid.nb) : tgid;
        \\  if (hgrid.ax == 0u || local_tg >= hgrid.na) return;
        \\  const uint2 bid = uint2(local_tg % hgrid.ax, local_tg / hgrid.ax);
        \\  h_a::run<RB>(w_a, x, out_a, bid, lane, sg, R, K, int(hgrid.ax) * 4, XT_DT, OT_DT);
        \\} else {
        \\  const uint local_tg = hgrid.b_first ? tgid : (tgid - hgrid.na);
        \\  if (hgrid.bx == 0u || local_tg >= hgrid.nb) return;
        \\  const uint2 bid = uint2(local_tg % hgrid.bx, local_tg / hgrid.bx);
        \\  h_b::run<RB>(w_b, x, out_b, bid, lane, sg, R, K, int(hgrid.bx) * 4, XT_DT, OT_DT);
        \\}
    ;

    const wide_tg_decl: []const u8 = "struct Tg { float tgp[8 * 4 * 4]; };\n";
    const wide_body: [:0]const u8 =
        \\__attribute__((always_inline)) static inline float4 wide_step_row(
        \\    float4 acc,
        \\    const device float* x,
        \\    int r,
        \\    int R,
        \\    int K,
        \\    int bn,
        \\    bool in_bounds,
        \\    metal::vec<bfloat16_t, 4> m0,
        \\    metal::vec<bfloat16_t, 4> m1,
        \\    metal::vec<bfloat16_t, 4> m2,
        \\    metal::vec<bfloat16_t, 4> m3
        \\) {
        \\  if (r < R) {
        \\    const float4 cv = in_bounds ? *(const device float4*)(x + (size_t)r * (size_t)K + (size_t)bn) : float4(0.0f);
        \\    #pragma clang loop unroll(full)
        \\    for (int tn = 0; tn < 4; ++tn) {
        \\      acc.x += static_cast<float>(m0[tn]) * cv[tn];
        \\      acc.y += static_cast<float>(m1[tn]) * cv[tn];
        \\      acc.z += static_cast<float>(m2[tn]) * cv[tn];
        \\      acc.w += static_cast<float>(m3[tn]) * cv[tn];
        \\    }
        \\  }
        \\  return acc;
        \\}
        \\__attribute__((always_inline)) static inline float4 wide_reduce_stage(
        \\    float4 acc,
        \\    threadgroup float* mine,
        \\    uint lane,
        \\    int r,
        \\    int R
        \\) {
        \\  if (r < R) {
        \\    acc += simd_shuffle_down(acc, 16);
        \\    acc += simd_shuffle_down(acc, 8);
        \\    acc += simd_shuffle_down(acc, 4);
        \\    acc += simd_shuffle_down(acc, 2);
        \\    acc += simd_shuffle_down(acc, 1);
        \\    if (lane == 0u) {
        \\      mine[r * 4 + 0] = acc.x;
        \\      mine[r * 4 + 1] = acc.y;
        \\      mine[r * 4 + 2] = acc.z;
        \\      mine[r * 4 + 3] = acc.w;
        \\    }
        \\  }
        \\  return acc;
        \\}
        \\template <int RB>
        \\__attribute__((always_inline)) static inline void wide_store_row(
        \\    float4 acc,
        \\    threadgroup float* tgp,
        \\    device float* out,
        \\    int r,
        \\    int R,
        \\    int N,
        \\    int out_row
        \\) {
        \\  if (r < R) {
        \\    #pragma clang loop unroll(full)
        \\    for (int sgn = 1; sgn < 8; ++sgn) {
        \\      acc.x += tgp[sgn * (RB * 4) + r * 4 + 0];
        \\      acc.y += tgp[sgn * (RB * 4) + r * 4 + 1];
        \\      acc.z += tgp[sgn * (RB * 4) + r * 4 + 2];
        \\      acc.w += tgp[sgn * (RB * 4) + r * 4 + 3];
        \\    }
        \\    out[(size_t)r * (size_t)N + out_row + 0] = acc.x;
        \\    out[(size_t)r * (size_t)N + out_row + 1] = acc.y;
        \\    out[(size_t)r * (size_t)N + out_row + 2] = acc.z;
        \\    out[(size_t)r * (size_t)N + out_row + 3] = acc.w;
        \\  }
        \\}
        \\template <int RB> struct Runner;
        \\template <> struct Runner<1> {
        \\  __attribute__((always_inline)) static inline void run(threadgroup Tg& tg, const device bfloat16_t* w, const device float* x, device float* out, uint2 bid, uint lane, uint sg, int R, int K, int N) {
        \\    using B4 = metal::vec<bfloat16_t, 4>;
        \\    constexpr int BLOCK_N = 1024;
        \\    float4 a0 = float4(0.0f);
        \\    const int out_row = int(bid.x) * 4;
        \\    const device bfloat16_t* mat = w + (size_t)out_row * (size_t)K;
        \\    int bn = (32 * int(sg) + int(lane)) * 4;
        \\    const int n_iter = K / BLOCK_N;
        \\    const int leftover = K - BLOCK_N * n_iter;
        \\    for (int i = 0; i < n_iter; ++i) {
        \\      const B4 m0 = *(const device B4*)(mat + (size_t)bn);
        \\      const B4 m1 = *(const device B4*)(mat + (size_t)K + (size_t)bn);
        \\      const B4 m2 = *(const device B4*)(mat + (size_t)2 * (size_t)K + (size_t)bn);
        \\      const B4 m3 = *(const device B4*)(mat + (size_t)3 * (size_t)K + (size_t)bn);
        \\      a0 = wide_step_row(a0, x, 0, R, K, bn, true, m0, m1, m2, m3);
        \\      bn += BLOCK_N;
        \\    }
        \\    if (leftover > 0) {
        \\      const bool in_bounds = bn < K;
        \\      const B4 m0 = in_bounds ? *(const device B4*)(mat + (size_t)bn) : B4(0);
        \\      const B4 m1 = in_bounds ? *(const device B4*)(mat + (size_t)K + (size_t)bn) : B4(0);
        \\      const B4 m2 = in_bounds ? *(const device B4*)(mat + (size_t)2 * (size_t)K + (size_t)bn) : B4(0);
        \\      const B4 m3 = in_bounds ? *(const device B4*)(mat + (size_t)3 * (size_t)K + (size_t)bn) : B4(0);
        \\      a0 = wide_step_row(a0, x, 0, R, K, bn, in_bounds, m0, m1, m2, m3);
        \\    }
        \\    threadgroup float* mine = tg.tgp + sg * 4;
        \\    a0 = wide_reduce_stage(a0, mine, lane, 0, R);
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (sg == 0u && lane == 0u) wide_store_row<1>(a0, tg.tgp, out, 0, R, N, out_row);
        \\  }
        \\};
        \\template <> struct Runner<4> {
        \\  __attribute__((always_inline)) static inline void run(threadgroup Tg& tg, const device bfloat16_t* w, const device float* x, device float* out, uint2 bid, uint lane, uint sg, int R, int K, int N) {
        \\    using B4 = metal::vec<bfloat16_t, 4>;
        \\    constexpr int BLOCK_N = 1024;
        \\    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
        \\    const int out_row = int(bid.x) * 4;
        \\    const device bfloat16_t* mat = w + (size_t)out_row * (size_t)K;
        \\    int bn = (32 * int(sg) + int(lane)) * 4;
        \\    const int n_iter = K / BLOCK_N;
        \\    const int leftover = K - BLOCK_N * n_iter;
        \\    for (int i = 0; i < n_iter; ++i) {
        \\      const B4 m0 = *(const device B4*)(mat + (size_t)bn);
        \\      const B4 m1 = *(const device B4*)(mat + (size_t)K + (size_t)bn);
        \\      const B4 m2 = *(const device B4*)(mat + (size_t)2 * (size_t)K + (size_t)bn);
        \\      const B4 m3 = *(const device B4*)(mat + (size_t)3 * (size_t)K + (size_t)bn);
        \\      a0 = wide_step_row(a0, x, 0, R, K, bn, true, m0, m1, m2, m3);
        \\      a1 = wide_step_row(a1, x, 1, R, K, bn, true, m0, m1, m2, m3);
        \\      a2 = wide_step_row(a2, x, 2, R, K, bn, true, m0, m1, m2, m3);
        \\      a3 = wide_step_row(a3, x, 3, R, K, bn, true, m0, m1, m2, m3);
        \\      bn += BLOCK_N;
        \\    }
        \\    if (leftover > 0) {
        \\      const bool in_bounds = bn < K;
        \\      const B4 m0 = in_bounds ? *(const device B4*)(mat + (size_t)bn) : B4(0);
        \\      const B4 m1 = in_bounds ? *(const device B4*)(mat + (size_t)K + (size_t)bn) : B4(0);
        \\      const B4 m2 = in_bounds ? *(const device B4*)(mat + (size_t)2 * (size_t)K + (size_t)bn) : B4(0);
        \\      const B4 m3 = in_bounds ? *(const device B4*)(mat + (size_t)3 * (size_t)K + (size_t)bn) : B4(0);
        \\      a0 = wide_step_row(a0, x, 0, R, K, bn, in_bounds, m0, m1, m2, m3);
        \\      a1 = wide_step_row(a1, x, 1, R, K, bn, in_bounds, m0, m1, m2, m3);
        \\      a2 = wide_step_row(a2, x, 2, R, K, bn, in_bounds, m0, m1, m2, m3);
        \\      a3 = wide_step_row(a3, x, 3, R, K, bn, in_bounds, m0, m1, m2, m3);
        \\    }
        \\    threadgroup float* mine = tg.tgp + sg * 16;
        \\    a0 = wide_reduce_stage(a0, mine, lane, 0, R);
        \\    a1 = wide_reduce_stage(a1, mine, lane, 1, R);
        \\    a2 = wide_reduce_stage(a2, mine, lane, 2, R);
        \\    a3 = wide_reduce_stage(a3, mine, lane, 3, R);
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (sg == 0u && lane == 0u) {
        \\      wide_store_row<4>(a0, tg.tgp, out, 0, R, N, out_row);
        \\      wide_store_row<4>(a1, tg.tgp, out, 1, R, N, out_row);
        \\      wide_store_row<4>(a2, tg.tgp, out, 2, R, N, out_row);
        \\      wide_store_row<4>(a3, tg.tgp, out, 3, R, N, out_row);
        \\    }
        \\  }
        \\};
        \\template <int RB>
        \\__attribute__((always_inline)) static inline void run(threadgroup Tg& tg, const device bfloat16_t* w, const device float* x, device float* out, uint2 bid, uint lane, uint sg, int R, int K, int N) {
        \\  Runner<RB>::run(tg, w, x, out, bid, lane, sg, R, K, N);
        \\}
    ;

    pub const wide_arm_a: metal_compose.HorizontalArm = .{
        .name = "hy4_wide_a",
        .exec_unit = .simd,
        .threads_per_tg = 256,
        .tg_bytes = 512,
        .buffers = 2,
        .tg_struct_decl = wide_tg_decl,
        .body_fn_name = "run",
        .body_source = wide_body,
    };

    pub const wide_arm_b: metal_compose.HorizontalArm = .{
        .name = "hy4_wide_b",
        .exec_unit = .simd,
        .threads_per_tg = 256,
        .tg_bytes = 512,
        .buffers = 3,
        .tg_struct_decl = wide_tg_decl,
        .body_fn_name = "run",
        .body_source = wide_body,
    };

    pub const wide_spec = metal_compose.HorizontalSpec(wide_arm_a, wide_arm_b);

    pub const wide_source: [:0]const u8 =
        \\using namespace hz_hy4_wide_a__hy4_wide_b;
        \\threadgroup TgUnion tg;
        \\const HorizontalGridParams hgrid = *reinterpret_cast<const device HorizontalGridParams*>(hgrid_raw);
        \\const uint tgid = threadgroup_position_in_grid.x;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const bool run_b = hgrid.b_first ? (tgid < hgrid.nb) : (tgid >= hgrid.na);
        \\if (!run_b) {
        \\  const uint local_tg = hgrid.b_first ? (tgid - hgrid.nb) : tgid;
        \\  if (hgrid.ax == 0u || local_tg >= hgrid.na) return;
        \\  const uint2 bid = uint2(local_tg % hgrid.ax, local_tg / hgrid.ax);
        \\  h_a::run<RB>(tg.a, w_a, x, out_a, bid, lane, sg, R, K, int(hgrid.ax) * 4);
        \\} else {
        \\  const uint local_tg = hgrid.b_first ? tgid : (tgid - hgrid.na);
        \\  if (hgrid.bx == 0u || local_tg >= hgrid.nb) return;
        \\  const uint2 bid = uint2(local_tg % hgrid.bx, local_tg / hgrid.bx);
        \\  h_b::run<RB>(tg.b, w_b, x, out_b, bid, lane, sg, R, K, int(hgrid.bx) * 4);
        \\}
    ;
};

// ── hy4_norm.zig ──
pub const norm = struct {
    pub const source: [:0]const u8 =
        \\#ifdef SUSHI_METALLIB
        \\#define HY4_RD(p_bf, p_f32, idx, dt) ((dt) == SUSHI_DT_BF16 ? float((p_bf)[idx]) : (p_f32)[idx])
        \\#define HY4_RD4(p_bf, p_f32, off, dt) ((dt) == SUSHI_DT_BF16 ? float4(*(const device metal::vec<bfloat16_t, 4>*)((p_bf) + (off))) : *(const device float4*)((p_f32) + (off)))
        \\#define HY4_WR(p_bf, p_f32, idx, dt, val) do { if ((dt) == SUSHI_DT_BF16) { (p_bf)[idx] = static_cast<bfloat16_t>(val); } else { (p_f32)[idx] = (val); } } while (0)
        \\#define HY4_WR4(p_bf, p_f32, off, dt, val) do { if ((dt) == SUSHI_DT_BF16) { *(device metal::vec<bfloat16_t, 4>*)((p_bf) + (off)) = metal::vec<bfloat16_t, 4>(val); } else { *(device float4*)((p_f32) + (off)) = (val); } } while (0)
        \\#define HY4_ALIGNED4(p_bf, p_f32, dt) ((dt) == SUSHI_DT_BF16 ? ((reinterpret_cast<size_t>(p_bf) & 7u) == 0u) : ((reinterpret_cast<size_t>(p_f32) & 15u) == 0u))
        \\#endif
        \\constexpr int N_READS = 4;
        \\constexpr int SIMD_SIZE = 32;
        \\uint gid = threadgroup_position_in_grid.x;
        \\uint lid = thread_position_in_threadgroup.x;
        \\uint simd_lane_id = thread_index_in_simdgroup;
        \\uint simd_group_id = simdgroup_index_in_threadgroup;
        \\const uint axis_size = uint(D);
        \\const uint c0 = lid * N_READS;
        \\const bool full4 = (c0 + 4u <= axis_size);
        \\threadgroup float query_sums[SIMD_SIZE];
        \\threadgroup float local_sums[SIMD_SIZE];
        \\float4 vx = float4(0.0f);
        \\// HC = -1 computes Engram's second RMS from z, weighted by hs, before multiplying.
        \\float4 vq = float4(0.0f);
        \\#ifdef SUSHI_METALLIB
        \\const size_t x_off = (size_t)gid * (size_t)x_strides[0];
        \\const size_t y_off = YROW ? 0 : (size_t)gid * (size_t)y_strides[0];
        \\const size_t z_off = (size_t)gid * (size_t)z_strides[0];
        \\const device bfloat16_t* xr_bf = reinterpret_cast<const device bfloat16_t*>(x) + x_off;
        \\const device float* xr_f32 = reinterpret_cast<const device float*>(x) + x_off;
        \\const device bfloat16_t* yr_bf = reinterpret_cast<const device bfloat16_t*>(y) + y_off;
        \\const device float* yr_f32 = reinterpret_cast<const device float*>(y) + y_off;
        \\const device bfloat16_t* zr_bf = reinterpret_cast<const device bfloat16_t*>(z) + z_off;
        \\const device float* zr_f32 = reinterpret_cast<const device float*>(z) + z_off;
        \\const bool x_vec = full4 && x_strides[1] == 1 && HY4_ALIGNED4(xr_bf, xr_f32, T_DT);
        \\const bool y_vec = full4 && y_strides[1] == 1 && HY4_ALIGNED4(yr_bf, yr_f32, TY_DT);
        \\const bool z_vec = full4 && z_strides[1] == 1 && HY4_ALIGNED4(zr_bf, zr_f32, TZ_DT);
        \\if (x_vec) {
        \\  vx = HY4_RD4(xr_bf, xr_f32, c0, T_DT);
        \\} else {
        \\  const size_t xs1 = (size_t)x_strides[1];
        \\  if (c0 + 0u < axis_size) vx.x = HY4_RD(xr_bf, xr_f32, (size_t)(c0 + 0u) * xs1, T_DT);
        \\  if (c0 + 1u < axis_size) vx.y = HY4_RD(xr_bf, xr_f32, (size_t)(c0 + 1u) * xs1, T_DT);
        \\  if (c0 + 2u < axis_size) vx.z = HY4_RD(xr_bf, xr_f32, (size_t)(c0 + 2u) * xs1, T_DT);
        \\  if (c0 + 3u < axis_size) vx.w = HY4_RD(xr_bf, xr_f32, (size_t)(c0 + 3u) * xs1, T_DT);
        \\}
        \\if (ADD) {
        \\  if (y_vec) {
        \\    vx = vx + HY4_RD4(yr_bf, yr_f32, c0, TY_DT);
        \\  } else {
        \\    const size_t ys1 = (size_t)y_strides[1];
        \\    if (c0 + 0u < axis_size) vx.x = vx.x + HY4_RD(yr_bf, yr_f32, (size_t)(c0 + 0u) * ys1, TY_DT);
        \\    if (c0 + 1u < axis_size) vx.y = vx.y + HY4_RD(yr_bf, yr_f32, (size_t)(c0 + 1u) * ys1, TY_DT);
        \\    if (c0 + 2u < axis_size) vx.z = vx.z + HY4_RD(yr_bf, yr_f32, (size_t)(c0 + 2u) * ys1, TY_DT);
        \\    if (c0 + 3u < axis_size) vx.w = vx.w + HY4_RD(yr_bf, yr_f32, (size_t)(c0 + 3u) * ys1, TY_DT);
        \\  }
        \\}
        \\if (HC == -1) {
        \\  if (z_vec) {
        \\    vq = HY4_RD4(zr_bf, zr_f32, c0, TZ_DT);
        \\  } else {
        \\    const size_t zs1 = (size_t)z_strides[1];
        \\    if (c0 + 0u < axis_size) vq.x = HY4_RD(zr_bf, zr_f32, (size_t)(c0 + 0u) * zs1, TZ_DT);
        \\    if (c0 + 1u < axis_size) vq.y = HY4_RD(zr_bf, zr_f32, (size_t)(c0 + 1u) * zs1, TZ_DT);
        \\    if (c0 + 2u < axis_size) vq.z = HY4_RD(zr_bf, zr_f32, (size_t)(c0 + 2u) * zs1, TZ_DT);
        \\    if (c0 + 3u < axis_size) vq.w = HY4_RD(zr_bf, zr_f32, (size_t)(c0 + 3u) * zs1, TZ_DT);
        \\  }
        \\}
        \\#else
        \\const size_t x_off = (size_t)gid * (size_t)x_strides[0];
        \\const size_t y_off = YROW ? 0 : (size_t)gid * (size_t)y_strides[0];
        \\const size_t z_off = (size_t)gid * (size_t)z_strides[0];
        \\const device T* xr = x + x_off;
        \\const device TY* yr = y + y_off;
        \\const device TZ* zr = z + z_off;
        \\const bool x_vec = full4 && x_strides[1] == 1 && ((reinterpret_cast<size_t>(xr) & (alignof(metal::vec<T, 4>) - 1)) == 0u);
        \\const bool y_vec = full4 && y_strides[1] == 1 && ((reinterpret_cast<size_t>(yr) & (alignof(metal::vec<TY, 4>) - 1)) == 0u);
        \\const bool z_vec = full4 && z_strides[1] == 1 && ((reinterpret_cast<size_t>(zr) & (alignof(metal::vec<TZ, 4>) - 1)) == 0u);
        \\if (x_vec) {
        \\  vx = float4(*(const device metal::vec<T, 4>*)(xr + c0));
        \\} else {
        \\  const size_t xs1 = (size_t)x_strides[1];
        \\  if (c0 + 0u < axis_size) vx.x = static_cast<float>(xr[(size_t)(c0 + 0u) * xs1]);
        \\  if (c0 + 1u < axis_size) vx.y = static_cast<float>(xr[(size_t)(c0 + 1u) * xs1]);
        \\  if (c0 + 2u < axis_size) vx.z = static_cast<float>(xr[(size_t)(c0 + 2u) * xs1]);
        \\  if (c0 + 3u < axis_size) vx.w = static_cast<float>(xr[(size_t)(c0 + 3u) * xs1]);
        \\}
        \\if (ADD) {
        \\  if (y_vec) {
        \\    vx = vx + float4(*(const device metal::vec<TY, 4>*)(yr + c0));
        \\  } else {
        \\    const size_t ys1 = (size_t)y_strides[1];
        \\    if (c0 + 0u < axis_size) vx.x = vx.x + static_cast<float>(yr[(size_t)(c0 + 0u) * ys1]);
        \\    if (c0 + 1u < axis_size) vx.y = vx.y + static_cast<float>(yr[(size_t)(c0 + 1u) * ys1]);
        \\    if (c0 + 2u < axis_size) vx.z = vx.z + static_cast<float>(yr[(size_t)(c0 + 2u) * ys1]);
        \\    if (c0 + 3u < axis_size) vx.w = vx.w + static_cast<float>(yr[(size_t)(c0 + 3u) * ys1]);
        \\  }
        \\}
        \\if (HC == -1) {
        \\  if (z_vec) {
        \\    vq = float4(*(const device metal::vec<TZ, 4>*)(zr + c0));
        \\  } else {
        \\    const size_t zs1 = (size_t)z_strides[1];
        \\    if (c0 + 0u < axis_size) vq.x = static_cast<float>(zr[(size_t)(c0 + 0u) * zs1]);
        \\    if (c0 + 1u < axis_size) vq.y = static_cast<float>(zr[(size_t)(c0 + 1u) * zs1]);
        \\    if (c0 + 2u < axis_size) vq.z = static_cast<float>(zr[(size_t)(c0 + 2u) * zs1]);
        \\    if (c0 + 3u < axis_size) vq.w = static_cast<float>(zr[(size_t)(c0 + 3u) * zs1]);
        \\  }
        \\}
        \\#endif
        \\float acc = 0.0f;
        \\acc += vx.x * vx.x;
        \\acc += vx.y * vx.y;
        \\acc += vx.z * vx.z;
        \\acc += vx.w * vx.w;
        \\acc = simd_sum(acc);
        \\float query_acc = 0.0f;
        \\if (HC == -1) {
        \\  query_acc += vq.x * vq.x;
        \\  query_acc += vq.y * vq.y;
        \\  query_acc += vq.z * vq.z;
        \\  query_acc += vq.w * vq.w;
        \\  query_acc = simd_sum(query_acc);
        \\}
        \\if (axis_size > 128u) {
        \\  if (simd_lane_id == 0) {
        \\    local_sums[simd_group_id] = acc;
        \\    if (HC == -1) query_sums[simd_group_id] = query_acc;
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  // Each SIMD repeats the same zero-padded second fold, avoiding two barriers.
        \\  const bool active_sum = simd_lane_id < (axis_size + 127u) / 128u;
        \\  acc = simd_sum(active_sum ? local_sums[simd_lane_id] : 0.0f);
        \\  if (HC == -1) query_acc = simd_sum(active_sum ? query_sums[simd_lane_id] : 0.0f);
        \\}
        \\const float inv_mean = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
        \\const float query_inv = (HC == -1) ? metal::precise::rsqrt(query_acc / axis_size + as_type<float>(EPS)) : 0.0f;
        \\#ifdef SUSHI_METALLIB
        \\const size_t o_off = (size_t)gid * (size_t)(HC > 0 ? HC : 1) * (size_t)D;
        \\device bfloat16_t* o_bf = reinterpret_cast<device bfloat16_t*>(out) + o_off;
        \\device float* o_f32 = reinterpret_cast<device float*>(out) + o_off;
        \\const device bfloat16_t* w_bf = reinterpret_cast<const device bfloat16_t*>(w);
        \\const device float* w_f32 = reinterpret_cast<const device float*>(w);
        \\const size_t hs_off = HC > 0 ? (size_t)gid * (size_t)HC * (size_t)D : 0;
        \\const device bfloat16_t* hs_bf = reinterpret_cast<const device bfloat16_t*>(hs) + hs_off;
        \\const device float* hs_f32 = reinterpret_cast<const device float*>(hs) + hs_off;
        \\const size_t post_off = HC > 0 ? (size_t)gid * (size_t)HC : 0;
        \\const device bfloat16_t* post_bf = reinterpret_cast<const device bfloat16_t*>(post) + post_off;
        \\const device float* post_f32 = reinterpret_cast<const device float*>(post) + post_off;
        \\if (full4 && ((axis_size & 3u) == 0u) && HY4_ALIGNED4(w_bf, w_f32, TW_DT) && HY4_ALIGNED4(o_bf, o_f32, OT_DT) && ((HC == 0) || HY4_ALIGNED4(hs_bf, hs_f32, THP_DT))) {
        \\  const float4 w4 = HY4_RD4(w_bf, w_f32, c0, TW_DT);
        \\  float4 v4 = w4 * (vx * inv_mean);
        \\  if (HC == -1) {
        \\    v4 = v4 * (HY4_RD4(hs_bf, hs_f32, c0, THP_DT) * (vq * query_inv));
        \\  } else if (MUL) {
        \\    float4 vz;
        \\    if (z_vec) {
        \\      vz = HY4_RD4(zr_bf, zr_f32, c0, TZ_DT);
        \\    } else {
        \\      const size_t zs1 = (size_t)z_strides[1];
        \\      vz = float4(
        \\        HY4_RD(zr_bf, zr_f32, (size_t)(c0 + 0u) * zs1, TZ_DT),
        \\        HY4_RD(zr_bf, zr_f32, (size_t)(c0 + 1u) * zs1, TZ_DT),
        \\        HY4_RD(zr_bf, zr_f32, (size_t)(c0 + 2u) * zs1, TZ_DT),
        \\        HY4_RD(zr_bf, zr_f32, (size_t)(c0 + 3u) * zs1, TZ_DT));
        \\    }
        \\    v4 = vz * v4;
        \\  }
        \\  if (HC > 0) {
        \\    // The streams' write-back `post_k · y + h_k` (`hc_ident_expand`), one rounding a step.
        \\    for (int k = 0; k < HC; ++k) {
        \\      const float4 py = HY4_RD(post_bf, post_f32, k, THP_DT) * v4;
        \\      const size_t at = (size_t)k * (size_t)D + c0;
        \\      HY4_WR4(o_bf, o_f32, at, OT_DT, py + HY4_RD4(hs_bf, hs_f32, at, THP_DT));
        \\    }
        \\  } else {
        \\    HY4_WR4(o_bf, o_f32, c0, OT_DT, v4);
        \\  }
        \\} else {
        \\  #define HY4_SCALAR_LANE(idx, xv, qv) do { \
        \\    uint c = c0 + uint(idx); \
        \\    if (c < axis_size) { \
        \\      float v = HY4_RD(w_bf, w_f32, c, TW_DT) * static_cast<float>((xv) * inv_mean); \
        \\      if (HC == -1) v = v * (HY4_RD(hs_bf, hs_f32, c, THP_DT) * ((qv) * query_inv)); \
        \\      else if (MUL) v = HY4_RD(zr_bf, zr_f32, (size_t)c * (size_t)z_strides[1], TZ_DT) * v; \
        \\      if (HC > 0) { \
        \\        for (int k = 0; k < HC; ++k) { \
        \\          float py = HY4_RD(post_bf, post_f32, k, THP_DT) * v; \
        \\          size_t at = (size_t)k * (size_t)D + c; \
        \\          HY4_WR(o_bf, o_f32, at, OT_DT, py + HY4_RD(hs_bf, hs_f32, at, THP_DT)); \
        \\        } \
        \\      } else { \
        \\        HY4_WR(o_bf, o_f32, c, OT_DT, v); \
        \\      } \
        \\    } \
        \\  } while (0)
        \\  HY4_SCALAR_LANE(0, vx.x, vq.x);
        \\  HY4_SCALAR_LANE(1, vx.y, vq.y);
        \\  HY4_SCALAR_LANE(2, vx.z, vq.z);
        \\  HY4_SCALAR_LANE(3, vx.w, vq.w);
        \\  #undef HY4_SCALAR_LANE
        \\}
        \\#undef HY4_RD
        \\#undef HY4_RD4
        \\#undef HY4_WR
        \\#undef HY4_WR4
        \\#undef HY4_ALIGNED4
        \\#else
        \\device OT* o = out + (size_t)gid * (size_t)(HC > 0 ? HC : 1) * (size_t)D;
        \\const float tx[4] = { vx.x, vx.y, vx.z, vx.w };
        \\const float tq[4] = { vq.x, vq.y, vq.z, vq.w };
        \\for (int i = 0; i < N_READS; i++) {
        \\  uint c = c0 + uint(i);
        \\  if (c < axis_size) {
        \\    float v = static_cast<float>(w[c]) * static_cast<float>(tx[i] * inv_mean);
        \\    if (HC == -1) v = v * (static_cast<float>(hs[c]) * (tq[i] * query_inv));
        \\    else if (MUL) v = static_cast<float>(zr[(size_t)c * (size_t)z_strides[1]]) * v;
        \\    if (HC > 0) {
        \\      // The streams' write-back `post_k · y + h_k` (`hc_ident_expand`), one rounding a step.
        \\      for (int k = 0; k < HC; ++k) {
        \\        float py = static_cast<float>(post[(size_t)gid * HC + k]) * v;
        \\        size_t at = (size_t)k * (size_t)D + c;
        \\        o[at] = static_cast<OT>(py + static_cast<float>(hs[(size_t)gid * HC * (size_t)D + at]));
        \\      }
        \\    } else {
        \\      o[c] = static_cast<OT>(v);
        \\    }
        \\  }
        \\}
        \\#endif
    ;

    pub const expand_inner_source: [:0]const u8 =
        \\#ifdef SUSHI_METALLIB
        \\#define HY4N_RD(p, i, dt) sushi_fc_ld((p), (i), (dt))
        \\#else
        \\#define HY4N_RD(p, i, dt) float((p)[(i)])
        \\#endif
        \\constexpr int N_READS = 4;
        \\constexpr int SIMD_SIZE = 32;
        \\uint gid = threadgroup_position_in_grid.x;
        \\uint lid = thread_position_in_threadgroup.x;
        \\uint simd_lane_id = thread_index_in_simdgroup;
        \\uint simd_group_id = simdgroup_index_in_threadgroup;
        \\const uint axis_size = uint(D);
        \\#ifdef SUSHI_METALLIB
        \\threadgroup float t_sum[4096];
        \\#else
        \\threadgroup float t_sum[D];
        \\#endif
        \\threadgroup float local_inv_mean[1];
        \\threadgroup float local_sums[SIMD_SIZE];
        \\{
        \\#pragma clang fp contract(off)
        \\  const uint NB = uint(D) / 128u;
        \\  const float psc = 0.08838834764831845f;
        \\  for (uint blk = simd_group_id; blk < NB; blk += uint(TG) / 32u) {
        \\    const uint col = blk * 128u + simd_lane_id;
        \\    const size_t xb = (size_t)gid * uint(D) + col;
        \\    float4 va = float4(float(a[xb]), float(a[xb + 32u]), float(a[xb + 64u]), float(a[xb + 96u]));
        \\    for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\      const float4 p = simd_shuffle_xor(va, bit);
        \\      va = (simd_lane_id & bit) == 0u ? va + p : p - va;
        \\    }
        \\    const float as0 = va.x + va.y, as1 = va.x - va.y, as2 = va.z + va.w, as3 = va.z - va.w;
        \\    float4 vb = float4(float(b[xb]), float(b[xb + 32u]), float(b[xb + 64u]), float(b[xb + 96u]));
        \\    for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\      const float4 p = simd_shuffle_xor(vb, bit);
        \\      vb = (simd_lane_id & bit) == 0u ? vb + p : p - vb;
        \\    }
        \\    const float bs0 = vb.x + vb.y, bs1 = vb.x - vb.y, bs2 = vb.z + vb.w, bs3 = vb.z - vb.w;
        \\    t_sum[col] = float(bfloat16_t((as0 + as2) * psc * float(asvh[col]))) + float(bfloat16_t((bs0 + bs2) * psc * float(bsvh[col])));
        \\    t_sum[col + 32u] = float(bfloat16_t((as1 + as3) * psc * float(asvh[col + 32u]))) + float(bfloat16_t((bs1 + bs3) * psc * float(bsvh[col + 32u])));
        \\    t_sum[col + 64u] = float(bfloat16_t((as0 - as2) * psc * float(asvh[col + 64u]))) + float(bfloat16_t((bs0 - bs2) * psc * float(bsvh[col + 64u])));
        \\    t_sum[col + 96u] = float(bfloat16_t((as1 - as3) * psc * float(asvh[col + 96u]))) + float(bfloat16_t((bs1 - bs3) * psc * float(bsvh[col + 96u])));
        \\  }
        \\}
        \\if (simd_group_id == 0) {
        \\  local_sums[simd_lane_id] = 0;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float acc = 0;
        \\float thread_x[N_READS];
        \\for (int i = 0; i < N_READS; i++) {
        \\  uint c = lid * N_READS + i;
        \\  thread_x[i] = c < axis_size ? t_sum[c] : 0;
        \\  acc += thread_x[i] * thread_x[i];
        \\}
        \\acc = simd_sum(acc);
        \\if (simd_lane_id == 0) {
        \\  local_sums[simd_group_id] = acc;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (simd_group_id == 0) {
        \\  acc = simd_sum(local_sums[simd_lane_id]);
        \\  if (simd_lane_id == 0) {
        \\    local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
        \\  }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\device float* o = out + (size_t)gid * (size_t)HC * (size_t)D;
        \\for (int i = 0; i < N_READS; i++) {
        \\  uint c = lid * N_READS + i;
        \\  if (c < axis_size) {
        \\    float v = HY4N_RD(w, c, TW_DT) * static_cast<float>(thread_x[i] * local_inv_mean[0]);
        \\    for (int k = 0; k < HC; ++k) {
        \\      float py = static_cast<float>(post[(size_t)gid * HC + k]) * v;
        \\      size_t at = (size_t)k * (size_t)D + c;
        \\      o[at] = py + static_cast<float>(hs[(size_t)gid * HC * (size_t)D + at]);
        \\    }
        \\  }
        \\}
        \\#undef HY4N_RD
    ;
};

// Interleave [12,10,10] after scaling: pooled keys use their first token.
// For text, n=0 and thw aliases metadata. Joined decode rows are already shifted.
const mrope =
    \\#define HY4_AXIS(i) ((i) < 30u ? int((i) % 3u) : 0)
    \\#define HY4_POS(p, i, n, delta) ((p) < (n) ? thw[HY4_AXIS(i) * (n) + (p)] : (p) + (delta))
    \\
;

// ── hy4_rope.zig ──
pub const rope = struct {
    pub const source: [:0]const u8 = mrope ++
        \\#ifdef SUSHI_METALLIB
        \\#define HY4R_IN(idx) sushi_fc_ld(x, (size_t)a * (size_t)x_strides[0] + (size_t)t * (size_t)x_strides[1] + (idx), T_DT)
        \\#define HY4R_OUT(idx, val) sushi_fc_st(out, dst_base + (idx), (val), OT_DT)
        \\#else
        \\#define HY4R_IN(idx) float(x[(size_t)a * (size_t)x_strides[0] + (size_t)t * (size_t)x_strides[1] + (idx)])
        \\#define HY4R_OUT(idx, val) out[dst_base + (idx)] = static_cast<OT>(val)
        \\#endif
        \\uint j = thread_position_in_grid.x;
        \\uint t = thread_position_in_grid.y;
        \\uint a = thread_position_in_grid.z;
        \\const size_t dst_base = (ROW_MAJOR ? ((size_t)t * (size_t)threads_per_grid.z + (size_t)a) : ((size_t)a * (size_t)threads_per_grid.y + (size_t)t)) * (size_t)(NOPE + 2 * HALF);
        \\size_t s2 = (size_t)x_strides[2];
        \\if (j < uint(NOPE)) {
        \\  HY4R_OUT(j, HY4R_IN((size_t)j * s2));
        \\  return;
        \\}
        \\uint i = j - uint(NOPE);
        \\float d = static_cast<float>(i) / static_cast<float>(HALF);
        \\float inv_freq = metal::exp2(-d * as_type<float>(BASE));
        \\int physical = int(as_type<float>(SCALE)) * (PER_ROW ? pos[t] : (pos[0] + int(t)));
        \\float L = float(PER_ROW ? physical : HY4_POS(physical, i, pos[1], pos[2]));
        \\float theta = L * inv_freq;
        \\float costheta = metal::fast::cos(theta);
        \\float sintheta = metal::fast::sin(theta);
        \\float x1 = HY4R_IN((size_t)(NOPE + 2 * i) * s2);
        \\float x2 = HY4R_IN((size_t)(NOPE + 2 * i + 1) * s2);
        \\float rx1 = x1 * costheta - x2 * sintheta;
        \\float rx2 = x1 * sintheta + x2 * costheta;
        \\HY4R_OUT(NOPE + 2 * i, rx1);
        \\HY4R_OUT(NOPE + 2 * i + 1, rx2);
        \\#undef HY4R_IN
        \\#undef HY4R_OUT
        \\#undef HY4_AXIS
        \\#undef HY4_POS
    ;
};

// ── hy4_absorb.zig ──
pub const absorb = struct {
    pub const q_source: [:0]const u8 =
        \\using W4 = metal::vec<TW, 4>;
        \\using F4 = metal::vec<float, 4>;
        \\constexpr int SM = 8;
        \\constexpr int SN = 4;
        \\constexpr int TM = 4;
        \\constexpr int TN = 4;
        \\constexpr int BLOCK_M = SM * TM;
        \\constexpr int MAX_RT = 8;
        \\const int BLOCK_N = NSG * SN * TN;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint z = threadgroup_position_in_grid.z;
        \\uint h = z % uint(HEADS);
        \\int r0 = int(z / uint(HEADS)) * RT;
        \\const device TW* mat = kvb + (size_t)h * (size_t)ROWS * (size_t)LAT;
        \\const device float* q_h = q + (size_t)h * (size_t)q_strides[0];
        \\const size_t qs1 = (size_t)q_strides[1];
        \\const bool full_tile = (r0 + RT <= R);
        \\int thr_m = int(lane) / SN;
        \\int thr_n = int(lane) % SN;
        \\int bm = thr_m * TM;
        \\int out_col = int(threadgroup_position_in_grid.x) * BLOCK_N + (SN * int(sg) + thr_n) * TN;
        \\float result[MAX_RT][TN];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < MAX_RT; ++r) {
        \\  if (r >= RT) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int tn = 0; tn < TN; ++tn) result[r][tn] = 0.0f;
        \\}
        \\const int n_iter = NOPE / BLOCK_M;
        \\#ifndef SUSHI_METALLIB
        \\static_assert(NOPE % BLOCK_M == 0 && LAT % BLOCK_N == 0, "an absorbed shape off the gemv_t tile");
        \\#endif
        \\for (int i = 0; i < n_iter; ++i) {
        \\  F4 qv[MAX_RT];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < MAX_RT; ++r) {
        \\    if (r >= RT) break;
        \\    if (full_tile || r0 + r < R) {
        \\      qv[r] = *(const device F4*)(q_h + (size_t)(r0 + r) * qs1 + bm);
        \\    } else {
        \\      qv[r] = F4(0.0f);
        \\    }
        \\  }
        \\  W4 mv[TM];
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) {
        \\    mv[tm] = *(const device W4*)(mat + (size_t)(bm + tm) * (size_t)LAT + out_col);
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) {
        \\    const float w0 = static_cast<float>(mv[tm][0]);
        \\    const float w1 = static_cast<float>(mv[tm][1]);
        \\    const float w2 = static_cast<float>(mv[tm][2]);
        \\    const float w3 = static_cast<float>(mv[tm][3]);
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < MAX_RT; ++r) {
        \\      if (r >= RT) break;
        \\      const float vc = qv[r][tm];
        \\      result[r][0] += vc * w0;
        \\      result[r][1] += vc * w1;
        \\      result[r][2] += vc * w2;
        \\      result[r][3] += vc * w3;
        \\    }
        \\  }
        \\  bm += BLOCK_M;
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < MAX_RT; ++r) {
        \\  if (r >= RT) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int tn = 0; tn < TN; ++tn) {
        \\    #pragma clang loop unroll(full)
        \\    for (ushort sm = SM / 2; sm >= 1; sm >>= 1) result[r][tn] += simd_shuffle_down(result[r][tn], ushort(SN) * sm);
        \\  }
        \\}
        \\if (thr_m == 0) {
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < MAX_RT; ++r) {
        \\    if (r >= RT) break;
        \\    int rr = r0 + r;
        \\    if (rr < R) {
        \\      const size_t dst_row = ROW_MAJOR ? ((size_t)rr * (size_t)HEADS + (size_t)h) : ((size_t)h * (size_t)R + (size_t)rr);
        \\      device float* o = out + dst_row * (size_t)LAT + out_col;
        \\      *(device F4*)o = F4(result[r][0], result[r][1], result[r][2], result[r][3]);
        \\    }
        \\  }
        \\}
    ;

    /// `out[h, r] = Σ_k W[h·ROWS + NOPE + r, k] · u[h, k]`: `u` [H, LAT] f32. `gemv`'s tile: 4 simdgroups of 4 rows, 4
    /// columns a lane, 16 rows a threadgroup.
    const v_main: [:0]const u8 =
        \\using W4 = metal::vec<TW, 4>;
        \\using F4 = metal::vec<float, 4>;
        \\constexpr int TM = 4;
        \\constexpr int TN = 4;
        \\constexpr int BLOCK_N = 32 * TN;
        \\constexpr int MAX_RT = 8;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint z = threadgroup_position_in_grid.z;
        \\uint h = z % uint(HEADS);
        \\int r0 = int(z / uint(HEADS)) * RT;
        \\int out_row = int(threadgroup_position_in_grid.x) * 4 * TM + int(sg) * TM;
        \\const device TW* mat = kvb + ((size_t)h * (size_t)ROWS + (size_t)NOPE + (size_t)out_row) * (size_t)LAT;
        \\const device float* u_h = u + (size_t)h * (size_t)u_strides[0];
        \\const size_t us1 = (size_t)u_strides[1];
        \\const bool full_tile = (r0 + RT <= R);
        \\#ifndef SUSHI_METALLIB
        \\static_assert(LAT % BLOCK_N == 0 && VDIM % (4 * TM) == 0, "an absorbed shape off the gemv tile");
        \\#endif
        \\float result[MAX_RT][TM];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < MAX_RT; ++r) {
        \\  if (r >= RT) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) result[r][tm] = 0.0f;
        \\}
        \\int bn = int(lane) * TN;
        \\const int n_iter = LAT / BLOCK_N;
        \\for (int i = 0; i < n_iter; ++i) {
        \\  F4 uv[MAX_RT];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < MAX_RT; ++r) {
        \\    if (r >= RT) break;
        \\    if (full_tile || r0 + r < R) {
        \\      uv[r] = *(const device F4*)(u_h + (size_t)(r0 + r) * us1 + bn);
        \\    } else {
        \\      uv[r] = F4(0.0f);
        \\    }
        \\  }
        \\  W4 mv[TM];
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) {
        \\    mv[tm] = *(const device W4*)(mat + (size_t)tm * (size_t)LAT + bn);
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) {
        \\    const float w0 = static_cast<float>(mv[tm][0]);
        \\    const float w1 = static_cast<float>(mv[tm][1]);
        \\    const float w2 = static_cast<float>(mv[tm][2]);
        \\    const float w3 = static_cast<float>(mv[tm][3]);
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < MAX_RT; ++r) {
        \\      if (r >= RT) break;
        \\      result[r][tm] += w0 * uv[r][0];
        \\      result[r][tm] += w1 * uv[r][1];
        \\      result[r][tm] += w2 * uv[r][2];
        \\      result[r][tm] += w3 * uv[r][3];
        \\    }
        \\  }
        \\  bn += BLOCK_N;
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < MAX_RT; ++r) {
        \\  if (r >= RT) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) {
        \\    #pragma clang loop unroll(full)
        \\    for (ushort sn = 16; sn >= 1; sn >>= 1) result[r][tm] += simd_shuffle_down(result[r][tm], sn);
        \\  }
        \\}
    ;

    const v_out_plain: [:0]const u8 =
        \\if (lane == 0u) {
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < MAX_RT; ++r) {
        \\    if (r >= RT) break;
        \\    int rr = r0 + r;
        \\    if (rr < R) {
        \\      device float* o = out + ((size_t)h * (size_t)R + (size_t)rr) * (size_t)VDIM + out_row;
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; ++tm) o[tm] = result[r][tm];
        \\    }
        \\  }
        \\}
    ;

    const v_out_gated: [:0]const u8 =
        \\#ifdef SUSHI_METALLIB
        \\#define HY4A_GRD(idx) sushi_fc_ld(gate, (idx), TG_DT)
        \\#else
        \\#define HY4A_GRD(idx) float(gate[(idx)])
        \\#endif
        \\threadgroup float tg_res[4][32];
        \\if (lane == 0u) {
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < MAX_RT; ++r) {
        \\    if (r >= RT) break;
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) tg_res[sg][r * TM + tm] = result[r][tm];
        \\  }
        \\}
        \\simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (lane < uint(RT * TM)) {
        \\  const int r = int(lane) >> 2;
        \\  const int tm = int(lane) & 3;
        \\  const int rr = r0 + r;
        \\  if (full_tile || rr < R) {
        \\    const size_t row_off = ((size_t)rr * (size_t)HEADS + (size_t)h) * (size_t)VDIM + (size_t)(out_row + tm);
        \\    const size_t g_off = (size_t)rr * (size_t)gate_strides[0] + (size_t)h * (size_t)VDIM + (size_t)(out_row + tm);
        \\    out[row_off] = tg_res[sg][lane] * hy4_sigmoid(HY4A_GRD(g_off));
        \\  }
        \\}
        \\#undef HY4A_GRD
    ;

    pub const v_source = v_main ++ v_out_plain;
    pub const v_source_gated = v_main ++ "\n" ++ v_out_gated;

    pub const sigmoid_header: [:0]const u8 =
        \\inline float hy4_sigmoid(float x) {
        \\  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        \\  return (x < 0) ? y : 1 - y;
        \\}
    ;

    /// Wide-span absorbed query product `out[h, m, n] = Σ_k q[h, m, k] · float(kvb[h·ROWS + k, n])` on FP32
    /// `simdgroup_float8x8` (BM=64, BN=64, WM=2, WN=2): direct-L1 coalesced `uint` (2 BF16 → float2) fragment loads
    /// along contiguous `LAT` with 0 B threadgroup memory and 0 barriers, summing K in exact 8-wide ascending order.
    pub const q_sg_source: [:0]const u8 =
        \\constexpr int BM = 64, BN = 64;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const int R = q_shape[1];
        \\const int h = int(threadgroup_position_in_grid.z);
        \\const int m0 = int(threadgroup_position_in_grid.y) * BM;
        \\const int n0 = int(threadgroup_position_in_grid.x) * BN;
        \\const int sg_m = int(sg) >> 1, sg_n = int(sg) & 1;
        \\const int fm = int(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
        \\const int fn = int(((lane >> 1) & 4u) | ((lane & 1u) << 1));
        \\simdgroup_float8x8 acc[4][4];
        \\#pragma clang loop unroll(full)
        \\for (int mi = 0; mi < 4; ++mi)
        \\  #pragma clang loop unroll(full)
        \\  for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\const size_t qs0 = size_t(q_strides[0]), qs1 = size_t(q_strides[1]);
        \\const device bfloat16_t* kvb_p = kvb + (size_t(h) * size_t(ROWS) + size_t(fm)) * size_t(LAT) + size_t(n0 + sg_n * 32 + fn);
        \\if (m0 + BM <= R && q_strides[2] == 1) {
        \\  const device float* q_sg = q + size_t(h) * qs0 + size_t(m0 + sg_m * 32) * qs1;
        \\  for (int k0 = 0; k0 < NOPE; k0 += 8, kvb_p += 8 * LAT) {
        \\    simdgroup_float8x8 a[4];
        \\    #pragma clang loop unroll(full)
        \\    for (int mi = 0; mi < 4; ++mi) simdgroup_load(a[mi], q_sg + size_t(mi * 8) * qs1 + size_t(k0), qs1);
        \\    #pragma clang loop unroll(full)
        \\    for (int ni = 0; ni < 4; ++ni) {
        \\      const uint w = *(const device uint*)(kvb_p + ni * 8);
        \\      simdgroup_float8x8 b;
        \\      b.thread_elements()[0] = as_type<float>((w & 0xffffu) << 16u);
        \\      b.thread_elements()[1] = as_type<float>(w & 0xffff0000u);
        \\      #pragma clang loop unroll(full)
        \\      for (int mi = 0; mi < 4; ++mi) simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b, acc[mi][ni]);
        \\    }
        \\  }
        \\  device float* dst = out + (size_t(h) * size_t(R) + size_t(m0 + sg_m * 32)) * size_t(LAT) + size_t(n0 + sg_n * 32);
        \\  #pragma clang loop unroll(full)
        \\  for (int mi = 0; mi < 4; ++mi)
        \\    #pragma clang loop unroll(full)
        \\    for (int ni = 0; ni < 4; ++ni) simdgroup_store(acc[mi][ni], dst + size_t(mi * 8) * size_t(LAT) + ni * 8, LAT);
        \\} else if (m0 + sg_m * 32 < R) {
        \\  const size_t qs2 = size_t(q_strides[2]);
        \\  const device float* q_sg = q + size_t(h) * qs0 + size_t(m0 + sg_m * 32) * qs1;
        \\  const int rem_r = R - (m0 + sg_m * 32 + fm);
        \\  for (int k0 = 0; k0 < NOPE; k0 += 8, kvb_p += 8 * LAT) {
        \\    simdgroup_float8x8 a[4];
        \\    #pragma clang loop unroll(full)
        \\    for (int mi = 0; mi < 4; ++mi) {
        \\      if (mi * 8 < rem_r) {
        \\        const device float* qp = q_sg + size_t(fm + mi * 8) * qs1;
        \\        a[mi].thread_elements()[0] = qp[size_t(k0 + fn) * qs2];
        \\        a[mi].thread_elements()[1] = qp[size_t(k0 + fn + 1) * qs2];
        \\      } else {
        \\        a[mi].thread_elements()[0] = 0.0f;
        \\        a[mi].thread_elements()[1] = 0.0f;
        \\      }
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int ni = 0; ni < 4; ++ni) {
        \\      const uint w = *(const device uint*)(kvb_p + ni * 8);
        \\      simdgroup_float8x8 b;
        \\      b.thread_elements()[0] = as_type<float>((w & 0xffffu) << 16u);
        \\      b.thread_elements()[1] = as_type<float>(w & 0xffff0000u);
        \\      #pragma clang loop unroll(full)
        \\      for (int mi = 0; mi < 4; ++mi) simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b, acc[mi][ni]);
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int mi = 0; mi < 4; ++mi) {
        \\    if (mi * 8 < rem_r) {
        \\      const int mr = m0 + sg_m * 32 + fm + mi * 8;
        \\      device float* dst = out + (size_t(h) * size_t(R) + size_t(mr)) * size_t(LAT) + size_t(n0 + sg_n * 32 + fn);
        \\      #pragma clang loop unroll(full)
        \\      for (int ni = 0; ni < 4; ++ni) {
        \\        *(device float2*)(dst + ni * 8) = float2(acc[mi][ni].thread_elements()[0], acc[mi][ni].thread_elements()[1]);
        \\      }
        \\    }
        \\  }
        \\}
    ;

    /// Shared `u_lat @ W_v^T` FP32 `simdgroup_float8x8` core (BM=64, BN=64, WM=2, WN=2): direct-L1 BF16→F32 fragment
    /// loads along contiguous `LAT` with 0 B threadgroup memory and 0 barriers, preserving exact 8-wide ascending K order.
    const v_sg_core: [:0]const u8 =
        \\constexpr int BM = 64, BN = 64;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const int R = u_shape[1];
        \\const int h = int(threadgroup_position_in_grid.z);
        \\const int m0 = int(threadgroup_position_in_grid.y) * BM;
        \\const int n0 = int(threadgroup_position_in_grid.x) * BN;
        \\const int sg_m = int(sg) >> 1, sg_n = int(sg) & 1;
        \\const int fm = int(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
        \\const int fn = int(((lane >> 1) & 4u) | ((lane & 1u) << 1));
        \\simdgroup_float8x8 acc[4][4];
        \\#pragma clang loop unroll(full)
        \\for (int mi = 0; mi < 4; ++mi)
        \\  #pragma clang loop unroll(full)
        \\  for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\const size_t us0 = size_t(u_strides[0]), us1 = size_t(u_strides[1]), us2 = size_t(u_strides[2]);
        \\const device bfloat16_t* wv_p = kvb + (size_t(h) * size_t(ROWS) + size_t(NOPE) + size_t(n0 + sg_n * 32 + fn)) * size_t(LAT) + size_t(fm);
        \\const device float* u_sg = u + size_t(h) * us0 + size_t(m0 + sg_m * 32) * us1;
        \\const bool fast = (m0 + BM <= R && us2 == 1);
        \\const int rem_r = R - (m0 + sg_m * 32 + fm);
        \\if (m0 + sg_m * 32 < R) {
        \\  for (int k0 = 0; k0 < LAT; k0 += 8, wv_p += 8) {
        \\    simdgroup_float8x8 a[4];
        \\    if (fast) {
        \\      #pragma clang loop unroll(full)
        \\      for (int mi = 0; mi < 4; ++mi) simdgroup_load(a[mi], u_sg + size_t(mi * 8) * us1 + size_t(k0), us1);
        \\    } else {
        \\      #pragma clang loop unroll(full)
        \\      for (int mi = 0; mi < 4; ++mi) {
        \\        if (mi * 8 < rem_r) {
        \\          const device float* up = u_sg + size_t(fm + mi * 8) * us1;
        \\          a[mi].thread_elements()[0] = up[size_t(k0 + fn) * us2];
        \\          a[mi].thread_elements()[1] = up[size_t(k0 + fn + 1) * us2];
        \\        } else {
        \\          a[mi].thread_elements()[0] = 0.0f;
        \\          a[mi].thread_elements()[1] = 0.0f;
        \\        }
        \\      }
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int ni = 0; ni < 4; ++ni) {
        \\      const device bfloat16_t* wp = wv_p + size_t(ni * 8) * size_t(LAT);
        \\      simdgroup_float8x8 b;
        \\      b.thread_elements()[0] = float(wp[0]);
        \\      b.thread_elements()[1] = float(wp[LAT]);
        \\      #pragma clang loop unroll(full)
        \\      for (int mi = 0; mi < 4; ++mi) simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b, acc[mi][ni]);
        \\    }
        \\  }
        \\}
    ;

    pub const v_sg_source: [:0]const u8 = v_sg_core ++ "\n" ++
        \\if (m0 + BM <= R) {
        \\  device float* dst = out + (size_t(h) * size_t(R) + size_t(m0 + sg_m * 32)) * size_t(VDIM) + size_t(n0 + sg_n * 32);
        \\  #pragma clang loop unroll(full)
        \\  for (int mi = 0; mi < 4; ++mi)
        \\    #pragma clang loop unroll(full)
        \\    for (int ni = 0; ni < 4; ++ni) simdgroup_store(acc[mi][ni], dst + size_t(mi * 8) * size_t(VDIM) + ni * 8, VDIM);
        \\} else if (m0 + sg_m * 32 < R) {
        \\  #pragma clang loop unroll(full)
        \\  for (int mi = 0; mi < 4; ++mi) {
        \\    if (mi * 8 < rem_r) {
        \\      const int mr = m0 + sg_m * 32 + fm + mi * 8;
        \\      device float* dst = out + (size_t(h) * size_t(R) + size_t(mr)) * size_t(VDIM) + size_t(n0 + sg_n * 32 + fn);
        \\      #pragma clang loop unroll(full)
        \\      for (int ni = 0; ni < 4; ++ni) {
        \\        *(device float2*)(dst + ni * 8) = float2(acc[mi][ni].thread_elements()[0], acc[mi][ni].thread_elements()[1]);
        \\      }
        \\    }
        \\  }
        \\}
    ;

    /// Fused wide-span `u_lat @ W_v^T` + `hy4_sigmoid(gate)` written directly row-major to `out[row0 + m, h·VDIM + n]`
    /// as `OT` (bf16 or f32): 0 B threadgroup memory, 0 barriers, direct lane epilogue.
    const v_sg_gated_header: [:0]const u8 =
        \\#ifdef SUSHI_METALLIB
        \\#define HY4A_GRD(idx) sushi_fc_ld(gate, (idx), TG_DT)
        \\#define HY4A_GWR(idx, val) sushi_fc_st(out, (idx), (val), OT_DT)
        \\#else
        \\#define HY4A_GRD(idx) float(gate[(idx)])
        \\#define HY4A_GWR(idx, val) out[(idx)] = static_cast<OT>(val)
        \\#endif
    ;

    pub const v_sg_gated_source: [:0]const u8 = v_sg_gated_header ++ "\n" ++ v_sg_core ++ "\n" ++
        \\{
        \\  #pragma clang fp contract(off)
        \\  if (m0 + sg_m * 32 < R) {
        \\    const int base_row = row0[0];
        \\    const size_t hv = size_t(HEADS) * size_t(VDIM);
        \\    const size_t col0 = size_t(h) * size_t(VDIM) + size_t(n0 + sg_n * 32 + fn);
        \\    const size_t gs0 = size_t(gate_strides[0]), gs1 = size_t(gate_strides[1]);
        \\    #pragma clang loop unroll(full)
        \\    for (int mi = 0; mi < 4; ++mi) {
        \\      if (mi * 8 < rem_r) {
        \\        const int mr = m0 + sg_m * 32 + fm + mi * 8;
        \\        const size_t g_row = size_t(mr) * gs0;
        \\        const size_t o_row = size_t(base_row + mr) * hv;
        \\        #pragma clang loop unroll(full)
        \\        for (int ni = 0; ni < 4; ++ni) {
        \\          const size_t c = col0 + size_t(ni * 8);
        \\          const size_t g_off = g_row + c * gs1;
        \\          const size_t o_off = o_row + c;
        \\          HY4A_GWR(o_off, acc[mi][ni].thread_elements()[0] * hy4_sigmoid(HY4A_GRD(g_off)));
        \\          HY4A_GWR(o_off + 1, acc[mi][ni].thread_elements()[1] * hy4_sigmoid(HY4A_GRD(g_off + gs1)));
        \\        }
        \\      }
        \\    }
        \\  }
        \\}
        \\#undef HY4A_GRD
        \\#undef HY4A_GWR
    ;

    /// Fused wide-span `u_lat @ W_v^T` + `hy4_sigmoid(gate)` + bf16 round + `suh` Hadamard-128 written directly into
    /// `out[row0 + m, h·VDIM + n]` as `half` (BM=64, BN=128, WM=2, WN=4, 256 threads): direct-L1 BF16→F32 fragment
    /// loads with 0 K-loop barriers and an 8 KiB (16×128) 4-pass parallel 8-SG Hadamard-128 epilogue (2+ TG/core).
    pub const v_sg_prepared_into_source: [:0]const u8 =
        \\#ifdef SUSHI_METALLIB
        \\#define HY4P_GRD(idx) sushi_fc_ld(gate, (idx), TG_DT)
        \\#else
        \\#define HY4P_GRD(idx) float(gate[(idx)])
        \\#endif
        \\constexpr int BM = 64, BN = 128;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int R = u_shape[1];
        \\const int h = int(threadgroup_position_in_grid.z);
        \\const int m0 = int(threadgroup_position_in_grid.y) * BM;
        \\const int n0 = int(threadgroup_position_in_grid.x) * BN;
        \\const int sg_m = int(sg) >> 2, sg_n = int(sg) & 3;
        \\const int fm = int(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
        \\const int fn = int(((lane >> 1) & 4u) | ((lane & 1u) << 1));
        \\threadgroup float sm[16 * BN];
        \\simdgroup_float8x8 acc[4][4];
        \\#pragma clang loop unroll(full)
        \\for (int mi = 0; mi < 4; ++mi)
        \\  #pragma clang loop unroll(full)
        \\  for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\const size_t us0 = size_t(u_strides[0]), us1 = size_t(u_strides[1]), us2 = size_t(u_strides[2]);
        \\const device bfloat16_t* wv_p = kvb + (size_t(h) * size_t(ROWS) + size_t(NOPE) + size_t(n0 + sg_n * 32 + fn)) * size_t(LAT) + size_t(fm);
        \\const device float* u_sg = u + size_t(h) * us0 + size_t(m0 + sg_m * 32) * us1;
        \\const bool fast = (m0 + BM <= R && us2 == 1);
        \\const int rem_r = R - (m0 + sg_m * 32 + fm);
        \\if (m0 + sg_m * 32 < R) {
        \\  for (int k0 = 0; k0 < LAT; k0 += 8, wv_p += 8) {
        \\    simdgroup_float8x8 a[4];
        \\    if (fast) {
        \\      #pragma clang loop unroll(full)
        \\      for (int mi = 0; mi < 4; ++mi) simdgroup_load(a[mi], u_sg + size_t(mi * 8) * us1 + size_t(k0), us1);
        \\    } else {
        \\      #pragma clang loop unroll(full)
        \\      for (int mi = 0; mi < 4; ++mi) {
        \\        if (mi * 8 < rem_r) {
        \\          const device float* up = u_sg + size_t(fm + mi * 8) * us1;
        \\          a[mi].thread_elements()[0] = up[size_t(k0 + fn) * us2];
        \\          a[mi].thread_elements()[1] = up[size_t(k0 + fn + 1) * us2];
        \\        } else {
        \\          a[mi].thread_elements()[0] = 0.0f;
        \\          a[mi].thread_elements()[1] = 0.0f;
        \\        }
        \\      }
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int ni = 0; ni < 4; ++ni) {
        \\      const device bfloat16_t* wp = wv_p + size_t(ni * 8) * size_t(LAT);
        \\      simdgroup_float8x8 b;
        \\      b.thread_elements()[0] = float(wp[0]);
        \\      b.thread_elements()[1] = float(wp[LAT]);
        \\      #pragma clang loop unroll(full)
        \\      for (int mi = 0; mi < 4; ++mi) simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b, acc[mi][ni]);
        \\    }
        \\  }
        \\}
        \\{
        \\  #pragma clang fp contract(off)
        \\  const int base_row = row0[0];
        \\  const size_t hv = size_t(HEADS) * size_t(VDIM);
        \\  const size_t base_col = size_t(h) * size_t(VDIM) + size_t(n0);
        \\  const size_t gs0 = size_t(gate_strides[0]), gs1 = size_t(gate_strides[1]);
        \\  const float s_0 = float(suh[base_col + lane]);
        \\  const float s_1 = float(suh[base_col + lane + 32u]);
        \\  const float s_2 = float(suh[base_col + lane + 64u]);
        \\  const float s_3 = float(suh[base_col + lane + 96u]);
        \\  const float sc = 0.08838834764831845f;
        \\  #pragma clang loop unroll(full)
        \\  for (int pass = 0; pass < 4; ++pass) {
        \\    const int half_m = pass >> 1;
        \\    const int q_m = pass & 1;
        \\    const int pass_m0 = m0 + pass * 16;
        \\    if (pass_m0 < R) {
        \\      if (sg_m == half_m) {
        \\        #pragma clang loop unroll(full)
        \\        for (int mi = 0; mi < 2; ++mi)
        \\          #pragma clang loop unroll(full)
        \\          for (int ni = 0; ni < 4; ++ni) simdgroup_store(acc[q_m * 2 + mi][ni], sm + (mi * 8) * BN + sg_n * 32 + ni * 8, BN);
        \\      }
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      #pragma clang loop unroll(full)
        \\      for (int ri = 0; ri < 2; ++ri) {
        \\        const int r = int(sg) * 2 + ri;
        \\        const int mr = pass_m0 + r;
        \\        if (mr < R) {
        \\          const size_t g_row = size_t(mr) * gs0;
        \\          const float g0 = HY4P_GRD(g_row + (base_col + lane) * gs1);
        \\          const float g1 = HY4P_GRD(g_row + (base_col + lane + 32u) * gs1);
        \\          const float g2 = HY4P_GRD(g_row + (base_col + lane + 64u) * gs1);
        \\          const float g3 = HY4P_GRD(g_row + (base_col + lane + 96u) * gs1);
        \\          float4 v = float4(
        \\            float(bfloat16_t(sm[r * BN + lane] * hy4_sigmoid(g0))) * s_0,
        \\            float(bfloat16_t(sm[r * BN + lane + 32u] * hy4_sigmoid(g1))) * s_1,
        \\            float(bfloat16_t(sm[r * BN + lane + 64u] * hy4_sigmoid(g2))) * s_2,
        \\            float(bfloat16_t(sm[r * BN + lane + 96u] * hy4_sigmoid(g3))) * s_3);
        \\          #pragma clang loop unroll(full)
        \\          for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\            const float p0 = simd_shuffle_xor(v.x, bit);
        \\            const float p1 = simd_shuffle_xor(v.y, bit);
        \\            const float p2 = simd_shuffle_xor(v.z, bit);
        \\            const float p3 = simd_shuffle_xor(v.w, bit);
        \\            const bool lower = (lane & bit) == 0u;
        \\            v.x = lower ? v.x + p0 : p0 - v.x;
        \\            v.y = lower ? v.y + p1 : p1 - v.y;
        \\            v.z = lower ? v.z + p2 : p2 - v.z;
        \\            v.w = lower ? v.w + p3 : p3 - v.w;
        \\          }
        \\          const float s0 = v.x + v.y;
        \\          const float s1 = v.x - v.y;
        \\          const float s2 = v.z + v.w;
        \\          const float s3 = v.z - v.w;
        \\          const size_t yb = size_t(base_row + mr) * hv + base_col;
        \\          out[yb + lane] = half((s0 + s2) * sc);
        \\          out[yb + lane + 32u] = half((s1 + s3) * sc);
        \\          out[yb + lane + 64u] = half((s0 - s2) * sc);
        \\          out[yb + lane + 96u] = half((s1 - s3) * sc);
        \\        }
        \\      }
        \\      if (pass < 3) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    }
        \\  }
        \\}
        \\#undef HY4P_GRD
    ;
};

// ── hy4_engram_gate.zig ──
pub const engram_gate = struct {
    pub const header: [:0]const u8 =
        \\inline float hy4_sigmoid(float x) {
        \\  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        \\  return (x < 0) ? y : 1 - y;
        \\}
        \\inline float hy4_maximum(float x, float y) {
        \\  if (metal::isnan(x)) return x;
        \\  return x > y ? x : y;
        \\}
    ;

    /// The head norms' body after `HEAD_W` (the head's weight pointer) is chosen: `hy4_norm`'s single-row norm.
    pub const heads_body =
        \\constexpr int N_READS = 4;
        \\constexpr int SIMD_SIZE = 32;
        \\uint gid = threadgroup_position_in_grid.x;
        \\uint lid = thread_position_in_threadgroup.x;
        \\uint simd_lane_id = thread_index_in_simdgroup;
        \\uint simd_group_id = simdgroup_index_in_threadgroup;
        \\const uint axis_size = uint(D);
        \\uint t = gid / uint(NH);
        \\uint j = gid % uint(NH);
        \\threadgroup float local_inv_mean[1];
        \\threadgroup float local_sums[SIMD_SIZE];
        \\float acc = 0;
        \\float thread_x[N_READS];
        \\const device T* xr = x + (size_t)t * (size_t)x_strides[0] + (size_t)j * (size_t)x_strides[1];
        \\for (int i = 0; i < N_READS; i++) {
        \\  uint c = lid * N_READS + i;
        \\  thread_x[i] = c < axis_size ? static_cast<float>(xr[(size_t)c * (size_t)x_strides[2]]) : 0;
        \\  acc += thread_x[i] * thread_x[i];
        \\}
        \\acc = simd_sum(acc);
        \\if (simd_group_id == 0) {
        \\  local_sums[simd_lane_id] = 0;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (simd_lane_id == 0) {
        \\  local_sums[simd_group_id] = acc;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (simd_group_id == 0) {
        \\  acc = simd_sum(local_sums[simd_lane_id]);
        \\  if (simd_lane_id == 0) {
        \\    local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
        \\  }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\device float* o = out + (size_t)gid * (size_t)D;
        \\for (int i = 0; i < N_READS; i++) {
        \\  uint c = lid * N_READS + i;
        \\  if (c < axis_size) {
        \\    o[c] = static_cast<float>(hw[c]) * static_cast<float>(thread_x[i] * local_inv_mean[0]);
        \\  }
        \\}
    ;

    /// `v = lin + b` (the bias widened) and `v · v`.
    pub const value_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint i = thread_position_in_grid.x;
        \\uint t = thread_position_in_grid.y;
        \\size_t at = (size_t)t * (size_t)threads_per_grid.x + i;
        \\float v = lin[at] + static_cast<float>(b[i]);
        \\out_v[at] = v;
        \\out_sq[at] = v * v;
    ;

    pub const value_f16_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint i = thread_position_in_grid.x;
        \\uint t = thread_position_in_grid.y;
        \\size_t at = (size_t)t * (size_t)threads_per_grid.x + i;
        \\float v = static_cast<float>(lin[at]) + static_cast<float>(b[i]);
        \\out_v[at] = v;
        \\out_sq[at] = v * v;
    ;

    pub const key_rms_f16_source: [:0]const u8 =
        \\constexpr int N_READS = 4;
        \\constexpr int SIMD_SIZE = 32;
        \\uint gid = threadgroup_position_in_grid.x;
        \\uint lid = thread_position_in_threadgroup.x;
        \\uint simd_lane_id = thread_index_in_simdgroup;
        \\uint simd_group_id = simdgroup_index_in_threadgroup;
        \\const uint axis_size = uint(D);
        \\const uint c0 = lid * N_READS;
        \\threadgroup float local_sums[SIMD_SIZE];
        \\float4 vx = float4(0.0f);
        \\const size_t row_off = (size_t)gid * (size_t)axis_size;
        \\if (c0 + 4u <= axis_size) {
        \\  const half4 hx = *reinterpret_cast<const device half4*>(x + row_off + c0);
        \\  vx = float4(hx) + float4(
        \\      static_cast<float>(y[c0 + 0u]), static_cast<float>(y[c0 + 1u]),
        \\      static_cast<float>(y[c0 + 2u]), static_cast<float>(y[c0 + 3u]));
        \\} else {
        \\  if (c0 + 0u < axis_size) vx.x = static_cast<float>(x[row_off + c0 + 0u]) + static_cast<float>(y[c0 + 0u]);
        \\  if (c0 + 1u < axis_size) vx.y = static_cast<float>(x[row_off + c0 + 1u]) + static_cast<float>(y[c0 + 1u]);
        \\  if (c0 + 2u < axis_size) vx.z = static_cast<float>(x[row_off + c0 + 2u]) + static_cast<float>(y[c0 + 2u]);
        \\  if (c0 + 3u < axis_size) vx.w = static_cast<float>(x[row_off + c0 + 3u]) + static_cast<float>(y[c0 + 3u]);
        \\}
        \\float acc = metal::dot(vx, vx);
        \\acc = metal::simd_sum(acc);
        \\if (simd_group_id == 0) local_sums[simd_lane_id] = 0.0f;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (simd_group_id == 0) {
        \\  acc = metal::simd_sum(local_sums[simd_lane_id]);
        \\  if (simd_lane_id == 0) local_sums[0] = metal::precise::rsqrt(acc / float(D) + as_type<float>(EPS));
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\float rs = local_sums[0];
        \\if (c0 + 4u <= axis_size) {
        \\  float4 vw = float4(
        \\      static_cast<float>(w[c0 + 0u]), static_cast<float>(w[c0 + 1u]),
        \\      static_cast<float>(w[c0 + 2u]), static_cast<float>(w[c0 + 3u]));
        \\  *reinterpret_cast<device float4*>(out + row_off + c0) = vx * rs * vw;
        \\} else {
        \\  if (c0 + 0u < axis_size) out[row_off + c0 + 0u] = vx.x * rs * static_cast<float>(w[c0 + 0u]);
        \\  if (c0 + 1u < axis_size) out[row_off + c0 + 1u] = vx.y * rs * static_cast<float>(w[c0 + 1u]);
        \\  if (c0 + 2u < axis_size) out[row_off + c0 + 2u] = vx.z * rs * static_cast<float>(w[c0 + 2u]);
        \\  if (c0 + 3u < axis_size) out[row_off + c0 + 3u] = vx.w * rs * static_cast<float>(w[c0 + 3u]);
        \\}
    ;

    /// The delta's body (no contraction) after the stream's sum and scale pointers (`ds`, `sc`) are chosen: `INV_N` is
    /// `1 / D` as the mean takes it (in f64, stored f32), `INV_SQRT_D` the f32 `1 / √D`, both f32 bits.
    pub const delta_body =
        \\uint i = thread_position_in_grid.x;
        \\uint c = thread_position_in_grid.y;
        \\uint t = thread_position_in_grid.z;
        \\float mean = vsum[t] * as_type<float>(INV_N);
        \\float rs = metal::precise::rsqrt(mean + as_type<float>(EPS));
        \\float vr = v[(size_t)t * (size_t)D + i] * rs;
        \\float y = vr * static_cast<float>(gamma[i]);
        \\float dot = ds[t] * as_type<float>(INV_SQRT_D);
        \\float mag = metal::precise::sqrt(hy4_maximum(metal::abs(dot), 1e-6f));
        \\float sg = static_cast<float>((dot > 0.0f) - (dot < 0.0f));
        \\float gate = hy4_sigmoid(mag * sg);
        \\float with_scale = gate + static_cast<float>(sc[i]);
        \\float delta = with_scale * y;
        \\float masked = delta * live[t];
        \\size_t at = ((size_t)t * (size_t)NC + c) * (size_t)D + i;
        \\size_t ht = (size_t)t * (size_t)h_strides[0] + (size_t)c * (size_t)h_strides[1] + (size_t)i * (size_t)h_strides[2];
        \\out[at] = static_cast<float>(h[ht]) + masked;
    ;
};

// ── hy4_chain.zig ──
pub const chain = struct {
    pub const header: [:0]const u8 =
        \\inline float hy4_sigmoid(float x) {
        \\  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        \\  return (x < 0) ? y : 1 - y;
        \\}
        \\inline metal::vec<float, 4> hy4_kv8_unpack4(uint32_t word, half scale) {
        \\  const float s = float(scale);
        \\  return metal::vec<float, 4>(
        \\    float(as_type<char>(uchar(word & 0xffu))) * s,
        \\    float(as_type<char>(uchar((word >> 8) & 0xffu))) * s,
        \\    float(as_type<char>(uchar((word >> 16) & 0xffu))) * s,
        \\    float(as_type<char>(uchar((word >> 24) & 0xffu))) * s);
        \\}
    ;

    /// `(g · σ(g)) · u`: the SwiGLU's `silu` (`Ops.silu`, the Sigmoid then the Multiply) times the up rows.
    pub const swiglu_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint i = thread_position_in_grid.x;
        \\float x = static_cast<float>(g[i]);
        \\float a = x * hy4_sigmoid(x);
        \\out[i] = static_cast<OT>(a * static_cast<float>(u[i]));
    ;

    pub const swiglu_finish_prepare_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint block = uint(threadgroup_position_in_grid.x);
        \\uint slot = uint(threadgroup_position_in_grid.y);
        \\ushort lane = thread_index_in_simdgroup;
        \\const uint base = block * 128u;
        \\const size_t xb = (size_t)slot * (size_t)(DIM) + base;
        \\const float sc = 0.08838834764831845f;
        \\float4 vg = float4(
        \\  float(g_inner[xb + lane]),
        \\  float(g_inner[xb + lane + 32u]),
        \\  float(g_inner[xb + lane + 64u]),
        \\  float(g_inner[xb + lane + 96u]));
        \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\  const float p0 = simd_shuffle_xor(vg.x, bit);
        \\  const float p1 = simd_shuffle_xor(vg.y, bit);
        \\  const float p2 = simd_shuffle_xor(vg.z, bit);
        \\  const float p3 = simd_shuffle_xor(vg.w, bit);
        \\  const bool lower = (lane & bit) == 0u;
        \\  vg.x = lower ? vg.x + p0 : p0 - vg.x;
        \\  vg.y = lower ? vg.y + p1 : p1 - vg.y;
        \\  vg.z = lower ? vg.z + p2 : p2 - vg.z;
        \\  vg.w = lower ? vg.w + p3 : p3 - vg.w;
        \\}
        \\const float gs0 = vg.x + vg.y;
        \\const float gs1 = vg.x - vg.y;
        \\const float gs2 = vg.z + vg.w;
        \\const float gs3 = vg.z - vg.w;
        \\const float g0 = float(bfloat16_t((gs0 + gs2) * sc * float(g_svh[base + lane])));
        \\const float g1 = float(bfloat16_t((gs1 + gs3) * sc * float(g_svh[base + lane + 32u])));
        \\const float g2 = float(bfloat16_t((gs0 - gs2) * sc * float(g_svh[base + lane + 64u])));
        \\const float g3 = float(bfloat16_t((gs1 - gs3) * sc * float(g_svh[base + lane + 96u])));
        \\float4 vu = float4(
        \\  float(u_inner[xb + lane]),
        \\  float(u_inner[xb + lane + 32u]),
        \\  float(u_inner[xb + lane + 64u]),
        \\  float(u_inner[xb + lane + 96u]));
        \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\  const float p0 = simd_shuffle_xor(vu.x, bit);
        \\  const float p1 = simd_shuffle_xor(vu.y, bit);
        \\  const float p2 = simd_shuffle_xor(vu.z, bit);
        \\  const float p3 = simd_shuffle_xor(vu.w, bit);
        \\  const bool lower = (lane & bit) == 0u;
        \\  vu.x = lower ? vu.x + p0 : p0 - vu.x;
        \\  vu.y = lower ? vu.y + p1 : p1 - vu.y;
        \\  vu.z = lower ? vu.z + p2 : p2 - vu.z;
        \\  vu.w = lower ? vu.w + p3 : p3 - vu.w;
        \\}
        \\const float us0 = vu.x + vu.y;
        \\const float us1 = vu.x - vu.y;
        \\const float us2 = vu.z + vu.w;
        \\const float us3 = vu.z - vu.w;
        \\const float u0 = float(bfloat16_t((us0 + us2) * sc * float(u_svh[base + lane])));
        \\const float u1 = float(bfloat16_t((us1 + us3) * sc * float(u_svh[base + lane + 32u])));
        \\const float u2 = float(bfloat16_t((us0 - us2) * sc * float(u_svh[base + lane + 64u])));
        \\const float u3 = float(bfloat16_t((us1 - us3) * sc * float(u_svh[base + lane + 96u])));
        \\const float a0 = float(bfloat16_t((g0 * hy4_sigmoid(g0)) * u0));
        \\const float a1 = float(bfloat16_t((g1 * hy4_sigmoid(g1)) * u1));
        \\const float a2 = float(bfloat16_t((g2 * hy4_sigmoid(g2)) * u2));
        \\const float a3 = float(bfloat16_t((g3 * hy4_sigmoid(g3)) * u3));
        \\float4 v = float4(
        \\  a0 * float(d_suh[base + lane]),
        \\  a1 * float(d_suh[base + lane + 32u]),
        \\  a2 * float(d_suh[base + lane + 64u]),
        \\  a3 * float(d_suh[base + lane + 96u]));
        \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\  const float p0 = simd_shuffle_xor(v.x, bit);
        \\  const float p1 = simd_shuffle_xor(v.y, bit);
        \\  const float p2 = simd_shuffle_xor(v.z, bit);
        \\  const float p3 = simd_shuffle_xor(v.w, bit);
        \\  const bool lower = (lane & bit) == 0u;
        \\  v.x = lower ? v.x + p0 : p0 - v.x;
        \\  v.y = lower ? v.y + p1 : p1 - v.y;
        \\  v.z = lower ? v.z + p2 : p2 - v.z;
        \\  v.w = lower ? v.w + p3 : p3 - v.w;
        \\}
        \\const float s0 = v.x + v.y;
        \\const float s1 = v.x - v.y;
        \\const float s2 = v.z + v.w;
        \\const float s3 = v.z - v.w;
        \\out[xb + lane] = half((s0 + s2) * sc);
        \\out[xb + lane + 32u] = half((s1 + s3) * sc);
        \\out[xb + lane + 64u] = half((s0 - s2) * sc);
        \\out[xb + lane + 96u] = half((s1 - s3) * sc);
    ;

    pub const swiglu_finish_prepare_i8_source: [:0]const u8 = blk: {
        @setEvalBranchQuota(100_000);
        const old =
            \\out[xb + lane] = half((s0 + s2) * sc);
            \\out[xb + lane + 32u] = half((s1 + s3) * sc);
            \\out[xb + lane + 64u] = half((s0 - s2) * sc);
            \\out[xb + lane + 96u] = half((s1 - s3) * sc);
        ;
        const new = exl3_i8.i8QuantBlock("out", "out_s", "o", "DIM", "xb", "false");
        const at = std.mem.indexOf(u8, swiglu_finish_prepare_source, old).?;
        break :blk swiglu_finish_prepare_source[0..at] ++ new ++ swiglu_finish_prepare_source[at + old.len ..];
    };

    pub const groups_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint c = thread_position_in_grid.x;
        \\uint t = thread_position_in_grid.y;
        \\uint k = threads_per_grid.x;
        \\out[t * k + c] = c + 1 < k ? static_cast<float>(order[t * (k - 1) + c]) : metal::floor(static_cast<float>(meta[0] + int(t)) / static_cast<float>(meta[1]));
    ;

    /// `recalledRows` over the groups [T, k] f32 (own group last): each row's `k · ratio` key rows `pos = g · ratio + r`
    /// clamped to `n - 1` (uint32), and whether it reads each (`pos` at or before its position, and from an earlier group
    /// or the own group's column), in the ops' f32 order.
    pub const rows_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint s = thread_position_in_grid.x;
        \\uint t = thread_position_in_grid.y;
        \\uint width = threads_per_grid.x;
        \\int ratio = meta[1];
        \\uint k = width / uint(ratio);
        \\uint j = s / uint(ratio);
        \\uint r = s % uint(ratio);
        \\float g = groups[t * k + j];
        \\float own_group = groups[t * k + k - 1];
        \\bool ok = (g < own_group) || (static_cast<float>(k - 1) <= static_cast<float>(j));
        \\float base = g * static_cast<float>(ratio);
        \\float pos = base + static_cast<float>(r);
        \\bool reads = (pos <= static_cast<float>(meta[0] + int(t))) && ok;
        \\float last = static_cast<float>(meta[2] - 1);
        \\float clamped = metal::isnan(pos) ? pos : (pos < last ? pos : last);
        \\rows[t * width + s] = static_cast<uint>(clamped);
        \\keep[t * width + s] = reads;
    ;

    pub const gate_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint i = thread_position_in_grid.x;
        \\uint t = thread_position_in_grid.y;
        \\uint hv = threads_per_grid.x;
        \\uint h = i / uint(V);
        \\uint c = i % uint(V);
        \\float g = static_cast<float>(gate[(size_t)t * hv + i]);
        \\float uv = u[(size_t)h * (size_t)u_strides[0] + (size_t)t * (size_t)u_strides[1] + (size_t)c * (size_t)u_strides[2]];
        \\out[(size_t)t * hv + i] = uv * hy4_sigmoid(g);
    ;

    pub const gate_into_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint i = thread_position_in_grid.x;
        \\uint t = thread_position_in_grid.y;
        \\uint hv = threads_per_grid.x;
        \\uint h = i / uint(V);
        \\uint c = i % uint(V);
        \\float g = static_cast<float>(gate[(size_t)t * (size_t)gate_strides[0] + (size_t)i * (size_t)gate_strides[1]]);
        \\float uv = u[(size_t)h * (size_t)u_strides[0] + (size_t)t * (size_t)u_strides[1] + (size_t)c * (size_t)u_strides[2]];
        \\out[(size_t)(uint(row0[0]) + t) * hv + i] = static_cast<OT>(uv * hy4_sigmoid(g));
    ;

    pub const gate_prepared_into_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint block = uint(threadgroup_position_in_grid.x);
        \\uint t = uint(threadgroup_position_in_grid.y);
        \\ushort lane = thread_index_in_simdgroup;
        \\uint hv = uint(HV);
        \\uint base = block * 128u;
        \\float4 v;
        \\{
        \\  uint i0 = base + lane;
        \\  uint h0 = i0 / uint(V); uint c0 = i0 % uint(V);
        \\  float g0 = static_cast<float>(gate[(size_t)t * (size_t)gate_strides[0] + (size_t)i0 * (size_t)gate_strides[1]]);
        \\  float u0 = u[(size_t)h0 * (size_t)u_strides[0] + (size_t)t * (size_t)u_strides[1] + (size_t)c0 * (size_t)u_strides[2]];
        \\  v.x = float(bfloat16_t(u0 * hy4_sigmoid(g0))) * float(suh[i0]);
        \\  uint i1 = i0 + 32u;
        \\  uint h1 = i1 / uint(V); uint c1 = i1 % uint(V);
        \\  float g1 = static_cast<float>(gate[(size_t)t * (size_t)gate_strides[0] + (size_t)i1 * (size_t)gate_strides[1]]);
        \\  float u1 = u[(size_t)h1 * (size_t)u_strides[0] + (size_t)t * (size_t)u_strides[1] + (size_t)c1 * (size_t)u_strides[2]];
        \\  v.y = float(bfloat16_t(u1 * hy4_sigmoid(g1))) * float(suh[i1]);
        \\  uint i2 = i0 + 64u;
        \\  uint h2 = i2 / uint(V); uint c2 = i2 % uint(V);
        \\  float g2 = static_cast<float>(gate[(size_t)t * (size_t)gate_strides[0] + (size_t)i2 * (size_t)gate_strides[1]]);
        \\  float u2 = u[(size_t)h2 * (size_t)u_strides[0] + (size_t)t * (size_t)u_strides[1] + (size_t)c2 * (size_t)u_strides[2]];
        \\  v.z = float(bfloat16_t(u2 * hy4_sigmoid(g2))) * float(suh[i2]);
        \\  uint i3 = i0 + 96u;
        \\  uint h3 = i3 / uint(V); uint c3 = i3 % uint(V);
        \\  float g3 = static_cast<float>(gate[(size_t)t * (size_t)gate_strides[0] + (size_t)i3 * (size_t)gate_strides[1]]);
        \\  float u3 = u[(size_t)h3 * (size_t)u_strides[0] + (size_t)t * (size_t)u_strides[1] + (size_t)c3 * (size_t)u_strides[2]];
        \\  v.w = float(bfloat16_t(u3 * hy4_sigmoid(g3))) * float(suh[i3]);
        \\}
        \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\  const float p0 = simd_shuffle_xor(v.x, bit);
        \\  const float p1 = simd_shuffle_xor(v.y, bit);
        \\  const float p2 = simd_shuffle_xor(v.z, bit);
        \\  const float p3 = simd_shuffle_xor(v.w, bit);
        \\  const bool lower = (lane & bit) == 0u;
        \\  v.x = lower ? v.x + p0 : p0 - v.x;
        \\  v.y = lower ? v.y + p1 : p1 - v.y;
        \\  v.z = lower ? v.z + p2 : p2 - v.z;
        \\  v.w = lower ? v.w + p3 : p3 - v.w;
        \\}
        \\const float s0 = v.x + v.y;
        \\const float s1 = v.x - v.y;
        \\const float s2 = v.z + v.w;
        \\const float s3 = v.z - v.w;
        \\const float sc = 0.08838834764831845f;
        \\const size_t yb = (size_t)(uint(row0[0]) + t) * (size_t)hv + base;
        \\out[yb + lane] = half((s0 + s2) * sc);
        \\out[yb + lane + 32u] = half((s1 + s3) * sc);
        \\out[yb + lane + 64u] = half((s0 - s2) * sc);
        \\out[yb + lane + 96u] = half((s1 - s3) * sc);
    ;

    const sink_softmax_tail: [:0]const u8 =
        \\threadgroup float local_max[32];
        \\threadgroup float local_normalizer[32];
        \\if (simd_group_id == 0) {
        \\  local_max[simd_lane_id] = -metal::numeric_limits<float>::infinity();
        \\  local_normalizer[simd_lane_id] = 0.0f;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float maxval = -metal::numeric_limits<float>::max();
        \\for (int i = 0; i < 4; i++) {
        \\  maxval = (maxval < ld[i]) ? ld[i] : maxval;
        \\}
        \\maxval = simd_max(maxval);
        \\if (simd_lane_id == 0) {
        \\  local_max[simd_group_id] = maxval;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (simd_group_id == 0) {
        \\  maxval = simd_max(local_max[simd_lane_id]);
        \\  if (simd_lane_id == 0) {
        \\    local_max[0] = maxval;
        \\  }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\maxval = local_max[0];
        \\float normalizer = 0.0f;
        \\for (int i = 0; i < 4; i++) {
        \\  float exp_x = fast::exp(ld[i] - maxval);
        \\  ld[i] = exp_x;
        \\  normalizer += exp_x;
        \\}
        \\normalizer = simd_sum(normalizer);
        \\if (simd_lane_id == 0) {
        \\  local_normalizer[simd_group_id] = normalizer;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (simd_group_id == 0) {
        \\  normalizer = simd_sum(local_normalizer[simd_lane_id]);
        \\  if (simd_lane_id == 0) {
        \\    local_normalizer[0] = normalizer;
        \\  }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\normalizer = 1.0f / local_normalizer[0];
        \\device float* dst = out + (size_t)gid * (size_t)N + (size_t)lid * 4;
        \\if (lid * 4 + 4 <= N) {
        \\  for (int i = 0; i < 4; i++) {
        \\    dst[i] = ld[i] * normalizer;
        \\  }
        \\} else {
        \\  for (int i = 0; i < 4; i++) {
        \\    if (lid * 4 + i < N) {
        \\      dst[i] = ld[i] * normalizer;
        \\    }
        \\  }
        \\}
    ;

    pub const sink_softmax_causal_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint gid = threadgroup_position_in_grid.x;
        \\int lid = int(thread_index_in_threadgroup);
        \\uint simd_lane_id = thread_index_in_simdgroup;
        \\uint simd_group_id = simdgroup_index_in_threadgroup;
        \\int H = meta[0];
        \\int T = meta[1];
        \\int N = meta[2];
        \\int p0 = meta[3];
        \\int window = meta[4];
        \\float scale = as_type<float>(meta[5]);
        \\int h = HEADS_FIRST ? (int(gid) / T) : (int(gid) % H);
        \\int t = HEADS_FIRST ? (int(gid) % T) : (int(gid) / H);
        \\float rf = static_cast<float>(p0 + t);
        \\float wf = static_cast<float>(window);
        \\float ld[4];
        \\for (int i = 0; i < 4; i++) {
        \\  int col = lid * 4 + i;
        \\  if (col < N) {
        \\    size_t idx = (size_t)gid * (size_t)N + (size_t)col;
        \\    float s = SINGLE ? a[idx] : (a[idx] + b[idx]);
        \\    float sc = s * scale;
        \\    float cf = static_cast<float>(col);
        \\    bool keep = (cf <= rf) && (window <= 0 || (cf > (rf - wf)));
        \\    float m = keep ? 0.0f : -metal::numeric_limits<float>::infinity();
        \\    ld[i] = sc + m;
        \\  } else if (col == N) {
        \\    ld[i] = static_cast<float>(sinks[h]);
        \\  } else {
        \\    ld[i] = -metal::numeric_limits<float>::infinity();
        \\  }
        \\}
    ++ sink_softmax_tail;

    pub const sink_softmax_mask_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint gid = threadgroup_position_in_grid.x;
        \\int lid = int(thread_index_in_threadgroup);
        \\uint simd_lane_id = thread_index_in_simdgroup;
        \\uint simd_group_id = simdgroup_index_in_threadgroup;
        \\int H = meta[0];
        \\int T = meta[1];
        \\int N = meta[2];
        \\float scale = as_type<float>(meta[3]);
        \\int h = HEADS_FIRST ? (int(gid) / T) : (int(gid) % H);
        \\int t = HEADS_FIRST ? (int(gid) % T) : (int(gid) / H);
        \\float ld[4];
        \\for (int i = 0; i < 4; i++) {
        \\  int col = lid * 4 + i;
        \\  if (col < N) {
        \\    size_t idx = (size_t)gid * (size_t)N + (size_t)col;
        \\    float s = SINGLE ? a[idx] : (a[idx] + b[idx]);
        \\    float sc = s * scale;
        \\    size_t midx = (size_t)t * (size_t)N + (size_t)col;
        \\    float m = MASK_BOOL ? (mask[midx] ? 0.0f : -metal::numeric_limits<float>::infinity()) : static_cast<float>(mask[midx]);
        \\    ld[i] = sc + m;
        \\  } else if (col == N) {
        \\    ld[i] = static_cast<float>(sinks[h]);
        \\  } else {
        \\    ld[i] = -metal::numeric_limits<float>::infinity();
        \\  }
        \\}
    ++ sink_softmax_tail;

    pub const block_mask_source: [:0]const u8 =
        \\const int col = int(thread_position_in_grid.x);
        \\const int row = int(thread_position_in_grid.y);
        \\const int t = meta[0], p0 = meta[1], has_keep = meta[2];
        \\const int n = p0 + t;
        \\if (col < n && row < t) {
        \\  const bool ok = (col < p0) ? (has_keep == 0 || keep_in[col]) : ((col - p0) <= row);
        \\  out[size_t(row) * size_t(n) + size_t(col)] = ok ? 0.0f : -INFINITY;
        \\}
    ;

    pub const ring_keys_source: [:0]const u8 =
        \\uint col = thread_position_in_grid.x;
        \\uint i = thread_position_in_grid.y;
        \\uint r = thread_position_in_grid.z;
        \\int w = meta[1];
        \\int p0 = meta[2];
        \\int rp0 = meta[3];
        \\int lat = meta[4];
        \\int rope = meta[5];
        \\int lo = p0 + int(r) + 1 - w;
        \\int slot0 = (rp0 + int(r) + 1 - w) % w;
        \\if (slot0 < 0) slot0 += w;
        \\int src = lo + (int(i) < slot0 ? (w - slot0 + int(i)) : (int(i) - slot0));
        \\if (int(col) < lat) {
        \\  c_out[((size_t)r * (size_t)w + (size_t)i) * (size_t)lat + col] = static_cast<float>(c[(size_t)src * (size_t)lat + col]);
        \\} else {
        \\  uint pc = col - uint(lat);
        \\  pe_out[((size_t)r * (size_t)w + (size_t)i) * (size_t)rope + pc] = static_cast<PE_OUT>(k_pe[(size_t)src * (size_t)rope + pc]);
        \\}
    ;

    pub const steel_scores_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const int key0 = int(threadgroup_position_in_grid.x) * 8;
        \\const ulong qs = ulong(ql_strides[QA]);
        \\const ulong ps = ulong(qp_strides[PA]);
        \\const ulong cs = ulong(c_strides[CA]);
        \\const device float* qrow = ql + size_t(sg * 8) * size_t(qs);
        \\const device float* prow = qp + size_t(sg * 8) * size_t(ps);
        \\const device float* crow = c + size_t(key0) * size_t(cs);
        \\#ifdef SUSHI_METALLIB
        \\threadgroup float pes[8 * 128];
        \\#else
        \\threadgroup float pes[8 * R];
        \\#endif
        \\for (int e = int(thread_position_in_threadgroup.x); e < 8 * R; e += H * 4)
        \\  pes[e] = static_cast<float>(pe[size_t(key0 + e / R) * size_t(pe_strides[EA]) + size_t(e % R)]);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\const int ksteps = PK / 8;
        \\float v0 = 0.0f, v1 = 0.0f;
        \\for (int p = 0; p < NPART; ++p) {
        \\  simdgroup_float8x8 ap = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\  int kb = 0;
        \\  for (; kb + 4 <= ksteps; kb += 4) {
        \\    simdgroup_float8x8 a0, b0, a1, b1, a2, b2, a3, b3;
        \\    const int k0 = p * PK + kb * 8;
        \\    simdgroup_load(b0, crow + k0 + 0, cs, ulong2(0, 0), true);
        \\    simdgroup_load(a0, qrow + k0 + 0, qs);
        \\    simdgroup_load(b1, crow + k0 + 8, cs, ulong2(0, 0), true);
        \\    simdgroup_load(a1, qrow + k0 + 8, qs);
        \\    simdgroup_load(b2, crow + k0 + 16, cs, ulong2(0, 0), true);
        \\    simdgroup_load(a2, qrow + k0 + 16, qs);
        \\    simdgroup_load(b3, crow + k0 + 24, cs, ulong2(0, 0), true);
        \\    simdgroup_load(a3, qrow + k0 + 24, qs);
        \\    simdgroup_multiply_accumulate(ap, a0, b0, ap);
        \\    simdgroup_multiply_accumulate(ap, a1, b1, ap);
        \\    simdgroup_multiply_accumulate(ap, a2, b2, ap);
        \\    simdgroup_multiply_accumulate(ap, a3, b3, ap);
        \\  }
        \\  for (; kb < ksteps; ++kb) {
        \\    simdgroup_float8x8 a0, b0;
        \\    const int k0 = p * PK + kb * 8;
        \\    simdgroup_load(b0, crow + k0, cs, ulong2(0, 0), true);
        \\    simdgroup_load(a0, qrow + k0, qs);
        \\    simdgroup_multiply_accumulate(ap, a0, b0, ap);
        \\  }
        \\  v0 += ap.thread_elements()[0];
        \\  v1 += ap.thread_elements()[1];
        \\}
        \\simdgroup_float8x8 rope = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\{
        \\  const int rsteps = R / 8;
        \\  int kk = 0;
        \\  for (; kk + 4 <= rsteps; kk += 4) {
        \\    simdgroup_float8x8 a0, b0, a1, b1, a2, b2, a3, b3;
        \\    simdgroup_load(b0, pes + (kk + 0) * 8, R, ulong2(0, 0), true);
        \\    simdgroup_load(a0, prow + (kk + 0) * 8, ps);
        \\    simdgroup_load(b1, pes + (kk + 1) * 8, R, ulong2(0, 0), true);
        \\    simdgroup_load(a1, prow + (kk + 1) * 8, ps);
        \\    simdgroup_load(b2, pes + (kk + 2) * 8, R, ulong2(0, 0), true);
        \\    simdgroup_load(a2, prow + (kk + 2) * 8, ps);
        \\    simdgroup_load(b3, pes + (kk + 3) * 8, R, ulong2(0, 0), true);
        \\    simdgroup_load(a3, prow + (kk + 3) * 8, ps);
        \\    simdgroup_multiply_accumulate(rope, a0, b0, rope);
        \\    simdgroup_multiply_accumulate(rope, a1, b1, rope);
        \\    simdgroup_multiply_accumulate(rope, a2, b2, rope);
        \\    simdgroup_multiply_accumulate(rope, a3, b3, rope);
        \\  }
        \\  for (; kk < rsteps; ++kk) {
        \\    simdgroup_float8x8 a0, b0;
        \\    simdgroup_load(b0, pes + kk * 8, R, ulong2(0, 0), true);
        \\    simdgroup_load(a0, prow + kk * 8, ps);
        \\    simdgroup_multiply_accumulate(rope, a0, b0, rope);
        \\  }
        \\}
        \\simdgroup_float8x8 res;
        \\res.thread_elements()[0] = v0;
        \\res.thread_elements()[1] = v1;
        \\const int n_keys = int(c_shape[CA]);
        \\simdgroup_store(res, s1 + size_t(sg * 8) * n_keys + key0, n_keys);
        \\simdgroup_store(rope, s2 + size_t(sg * 8) * n_keys + key0, n_keys);
    ;

    pub const steel_values_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const int d0 = int(threadgroup_position_in_grid.x) * 8;
        \\const ulong ps = ulong(pp_strides[PA]);
        \\const ulong cs = ulong(c_strides[CA]);
        \\const device float* prow = pp + size_t(sg * 8) * size_t(ps);
        \\const device float* ccol = c + d0;
        \\const int pk = int(c_shape[CA]) / NPART;
        \\const int ksteps = pk / 8;
        \\float v0 = 0.0f, v1 = 0.0f;
        \\for (int p = 0; p < NPART; ++p) {
        \\  simdgroup_float8x8 ap = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\  int kb = 0;
        \\  for (; kb + 4 <= ksteps; kb += 4) {
        \\    simdgroup_float8x8 a0, b0, a1, b1, a2, b2, a3, b3;
        \\    const int k0 = p * pk + kb * 8;
        \\    simdgroup_load(b0, ccol + size_t(k0 + 0) * size_t(cs), cs);
        \\    simdgroup_load(a0, prow + k0 + 0, ps);
        \\    simdgroup_load(b1, ccol + size_t(k0 + 8) * size_t(cs), cs);
        \\    simdgroup_load(a1, prow + k0 + 8, ps);
        \\    simdgroup_load(b2, ccol + size_t(k0 + 16) * size_t(cs), cs);
        \\    simdgroup_load(a2, prow + k0 + 16, ps);
        \\    simdgroup_load(b3, ccol + size_t(k0 + 24) * size_t(cs), cs);
        \\    simdgroup_load(a3, prow + k0 + 24, ps);
        \\    simdgroup_multiply_accumulate(ap, a0, b0, ap);
        \\    simdgroup_multiply_accumulate(ap, a1, b1, ap);
        \\    simdgroup_multiply_accumulate(ap, a2, b2, ap);
        \\    simdgroup_multiply_accumulate(ap, a3, b3, ap);
        \\  }
        \\  for (; kb < ksteps; ++kb) {
        \\    simdgroup_float8x8 a0, b0;
        \\    const int k0 = p * pk + kb * 8;
        \\    simdgroup_load(b0, ccol + size_t(k0) * size_t(cs), cs);
        \\    simdgroup_load(a0, prow + k0, ps);
        \\    simdgroup_multiply_accumulate(ap, a0, b0, ap);
        \\  }
        \\  v0 += ap.thread_elements()[0];
        \\  v1 += ap.thread_elements()[1];
        \\}
        \\simdgroup_float8x8 res;
        \\res.thread_elements()[0] = v0;
        \\res.thread_elements()[1] = v1;
        \\simdgroup_store(res, u + size_t(sg * 8) * W + d0, W);
    ;

    pub const steel_scores_groups_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const int key0 = int(threadgroup_position_in_grid.x) * 8;
        \\const int grp = int(threadgroup_position_in_grid.y);
        \\const ulong qs = ulong(ql_strides[1]);
        \\const ulong ps = ulong(qp_strides[1]);
        \\const ulong cs = ulong(c_strides[1]);
        \\const device float* qrow = ql + (size_t(grp) * size_t(H) + size_t(sg * 8)) * size_t(qs);
        \\const device float* prow = qp + (size_t(grp) * size_t(H) + size_t(sg * 8)) * size_t(ps);
        \\const device float* crow = c + (size_t(grp) * size_t(N) + size_t(key0)) * size_t(cs);
        \\#ifdef SUSHI_METALLIB
        \\threadgroup float pes[8 * 128];
        \\#else
        \\threadgroup float pes[8 * R];
        \\#endif
        \\for (int e = int(thread_position_in_threadgroup.x); e < 8 * R; e += H * 4)
        \\  pes[e] = static_cast<float>(pe[(size_t(grp) * size_t(N) + size_t(key0 + e / R)) * size_t(R) + size_t(e % R)]);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\const int ksteps = PK / 8;
        \\float v0 = 0.0f, v1 = 0.0f;
        \\for (int p = 0; p < NPART; ++p) {
        \\  simdgroup_float8x8 ap = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\  int kb = 0;
        \\  for (; kb + 4 <= ksteps; kb += 4) {
        \\    simdgroup_float8x8 a0, b0, a1, b1, a2, b2, a3, b3;
        \\    const int k0 = p * PK + kb * 8;
        \\    simdgroup_load(b0, crow + k0 + 0, cs, ulong2(0, 0), true);
        \\    simdgroup_load(a0, qrow + k0 + 0, qs);
        \\    simdgroup_load(b1, crow + k0 + 8, cs, ulong2(0, 0), true);
        \\    simdgroup_load(a1, qrow + k0 + 8, qs);
        \\    simdgroup_load(b2, crow + k0 + 16, cs, ulong2(0, 0), true);
        \\    simdgroup_load(a2, qrow + k0 + 16, qs);
        \\    simdgroup_load(b3, crow + k0 + 24, cs, ulong2(0, 0), true);
        \\    simdgroup_load(a3, qrow + k0 + 24, qs);
        \\    simdgroup_multiply_accumulate(ap, a0, b0, ap);
        \\    simdgroup_multiply_accumulate(ap, a1, b1, ap);
        \\    simdgroup_multiply_accumulate(ap, a2, b2, ap);
        \\    simdgroup_multiply_accumulate(ap, a3, b3, ap);
        \\  }
        \\  for (; kb < ksteps; ++kb) {
        \\    simdgroup_float8x8 a0, b0;
        \\    const int k0 = p * PK + kb * 8;
        \\    simdgroup_load(b0, crow + k0, cs, ulong2(0, 0), true);
        \\    simdgroup_load(a0, qrow + k0, qs);
        \\    simdgroup_multiply_accumulate(ap, a0, b0, ap);
        \\  }
        \\  v0 += ap.thread_elements()[0];
        \\  v1 += ap.thread_elements()[1];
        \\}
        \\simdgroup_float8x8 rope = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\{
        \\  const int rsteps = R / 8;
        \\  int kk = 0;
        \\  for (; kk + 4 <= rsteps; kk += 4) {
        \\    simdgroup_float8x8 a0, b0, a1, b1, a2, b2, a3, b3;
        \\    simdgroup_load(b0, pes + (kk + 0) * 8, R, ulong2(0, 0), true);
        \\    simdgroup_load(a0, prow + (kk + 0) * 8, ps);
        \\    simdgroup_load(b1, pes + (kk + 1) * 8, R, ulong2(0, 0), true);
        \\    simdgroup_load(a1, prow + (kk + 1) * 8, ps);
        \\    simdgroup_load(b2, pes + (kk + 2) * 8, R, ulong2(0, 0), true);
        \\    simdgroup_load(a2, prow + (kk + 2) * 8, ps);
        \\    simdgroup_load(b3, pes + (kk + 3) * 8, R, ulong2(0, 0), true);
        \\    simdgroup_load(a3, prow + (kk + 3) * 8, ps);
        \\    simdgroup_multiply_accumulate(rope, a0, b0, rope);
        \\    simdgroup_multiply_accumulate(rope, a1, b1, rope);
        \\    simdgroup_multiply_accumulate(rope, a2, b2, rope);
        \\    simdgroup_multiply_accumulate(rope, a3, b3, rope);
        \\  }
        \\  for (; kk < rsteps; ++kk) {
        \\    simdgroup_float8x8 a0, b0;
        \\    simdgroup_load(b0, pes + kk * 8, R, ulong2(0, 0), true);
        \\    simdgroup_load(a0, prow + kk * 8, ps);
        \\    simdgroup_multiply_accumulate(rope, a0, b0, rope);
        \\  }
        \\}
        \\simdgroup_float8x8 res;
        \\res.thread_elements()[0] = v0;
        \\res.thread_elements()[1] = v1;
        \\const device float* s1g = s1 + (size_t(grp) * size_t(H) + size_t(sg * 8)) * size_t(N) + size_t(key0);
        \\const device float* s2g = s2 + (size_t(grp) * size_t(H) + size_t(sg * 8)) * size_t(N) + size_t(key0);
        \\simdgroup_store(res, const_cast<device float*>(s1g), N);
        \\simdgroup_store(rope, const_cast<device float*>(s2g), N);
    ;

    pub const steel_values_groups_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const int d0 = int(threadgroup_position_in_grid.x) * 8;
        \\const int grp = int(threadgroup_position_in_grid.y);
        \\const ulong ps = ulong(pp_strides[1]);
        \\const ulong cs = ulong(c_strides[1]);
        \\const device float* prow = pp + (size_t(grp) * size_t(H) + size_t(sg * 8)) * size_t(ps);
        \\const device float* ccol = c + size_t(grp) * size_t(N) * size_t(W) + size_t(d0);
        \\const int ksteps = PK / 8;
        \\float v0 = 0.0f, v1 = 0.0f;
        \\for (int p = 0; p < NPART; ++p) {
        \\  simdgroup_float8x8 ap = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\  int kb = 0;
        \\  for (; kb + 4 <= ksteps; kb += 4) {
        \\    simdgroup_float8x8 a0, b0, a1, b1, a2, b2, a3, b3;
        \\    const int k0 = p * PK + kb * 8;
        \\    simdgroup_load(b0, ccol + size_t(k0 + 0) * size_t(cs), cs);
        \\    simdgroup_load(a0, prow + k0 + 0, ps);
        \\    simdgroup_load(b1, ccol + size_t(k0 + 8) * size_t(cs), cs);
        \\    simdgroup_load(a1, prow + k0 + 8, ps);
        \\    simdgroup_load(b2, ccol + size_t(k0 + 16) * size_t(cs), cs);
        \\    simdgroup_load(a2, prow + k0 + 16, ps);
        \\    simdgroup_load(b3, ccol + size_t(k0 + 24) * size_t(cs), cs);
        \\    simdgroup_load(a3, prow + k0 + 24, ps);
        \\    simdgroup_multiply_accumulate(ap, a0, b0, ap);
        \\    simdgroup_multiply_accumulate(ap, a1, b1, ap);
        \\    simdgroup_multiply_accumulate(ap, a2, b2, ap);
        \\    simdgroup_multiply_accumulate(ap, a3, b3, ap);
        \\  }
        \\  for (; kb < ksteps; ++kb) {
        \\    simdgroup_float8x8 a0, b0;
        \\    const int k0 = p * PK + kb * 8;
        \\    simdgroup_load(b0, ccol + size_t(k0) * size_t(cs), cs);
        \\    simdgroup_load(a0, prow + k0, ps);
        \\    simdgroup_multiply_accumulate(ap, a0, b0, ap);
        \\  }
        \\  v0 += ap.thread_elements()[0];
        \\  v1 += ap.thread_elements()[1];
        \\}
        \\simdgroup_float8x8 res;
        \\res.thread_elements()[0] = v0;
        \\res.thread_elements()[1] = v1;
        \\simdgroup_store(res, u + (size_t(grp) * size_t(H) + size_t(sg * 8)) * size_t(W) + size_t(d0), W);
    ;

    fn steelScoresDirectSource(comptime kv8: bool) [:0]const u8 {
        return
        \\#pragma clang fp contract(off)
        \\using B4 = metal::vec<bfloat16_t, 4>;
        \\using F4 = metal::vec<float, 4>;
        \\
        ++ (if (kv8)
            \\using U2 = metal::vec<uint32_t, 2>;
            \\
        else
            "") ++
            \\const uint tid = thread_index_in_threadgroup;
            \\const uint sg = simdgroup_index_in_threadgroup;
            \\const int key0 = int(threadgroup_position_in_grid.x) * 8;
            \\const int grp = int(threadgroup_position_in_grid.y);
            \\const int h0 = int(sg) * 8;
            \\const int p0_mod = meta[1], window = meta[2], ha = meta[3], ga = meta[4];
            \\const ulong qs = ulong(ql_strides[ha]);
            \\const ulong ps = ulong(qp_strides[ha]);
            \\const device float* qrow = ql + size_t(grp) * size_t(ql_strides[ga]) + size_t(h0) * size_t(qs);
            \\const device float* prow = qp + size_t(grp) * size_t(qp_strides[ga]) + size_t(h0) * size_t(ps);
            \\const size_t c_s0 = size_t(c_strides[0]), cf_s0 = size_t(cf_strides[0]);
            \\const size_t pe_s0 = size_t(pe_strides[0]), pef_s0 = size_t(pef_strides[0]);
            \\const size_t rs0 = size_t(rows_strides[0]), rs1 = size_t(rows_strides[1]);
            \\
        ++ (if (kv8)
            \\const size_t cs_s0 = size_t(cs_strides[0]);
            \\const size_t cfs_s0 = size_t(cfs_strides[0]);
            \\
        else
            "") ++
            \\threadgroup int t_src[8];
            \\threadgroup uchar t_fr[8];
            \\if (tid < 8u) {
            \\  const int ki = key0 + int(tid);
            \\  if (MODE == 0) {
            \\    t_src[tid] = ki;
            \\    t_fr[tid] = 0;
            \\  } else if (MODE == 1) {
            \\    int d = ki - p0_mod;
            \\    if (d < 0) d += window;
            \\    if (d <= grp) { t_src[tid] = d; t_fr[tid] = 1; }
            \\    else { t_src[tid] = ki; t_fr[tid] = 0; }
            \\  } else {
            \\    t_src[tid] = int(rows[size_t(grp) * rs0 + size_t(ki) * rs1]);
            \\    t_fr[tid] = 0;
            \\  }
            \\}
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\constexpr int R_STR = 68;
            \\constexpr int C_STR = 132;
            \\constexpr int CS_SZ = 8 * C_STR;
            \\threadgroup float sm[2 * CS_SZ];
            \\{
            \\  const int r4 = R >> 2;
            \\  if (int(tid) < 8 * r4) {
            \\    const int r = int(tid) / r4;
            \\    const int c4 = (int(tid) % r4) * 4;
            \\    const bool fr = (MODE == 1) ? (t_fr[r] != 0) : false;
            \\    const device bfloat16_t* pbase = fr ? (pef + size_t(t_src[r]) * pef_s0) : (pe + size_t(t_src[r]) * pe_s0);
            \\    const B4 bv = *(const device B4*)(pbase + size_t(c4));
            \\    *(threadgroup F4*)(sm + r * R_STR + c4) = F4(float(bv[0]), float(bv[1]), float(bv[2]), float(bv[3]));
            \\  }
            \\}
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\simdgroup_float8x8 rope = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\for (int kk = 0; kk < R; kk += 8) {
            \\  simdgroup_float8x8 a, b;
            \\  simdgroup_load(b, sm + kk, R_STR, ulong2(0, 0), true);
            \\  simdgroup_load(a, prow + kk, ps);
            \\  simdgroup_multiply_accumulate(rope, a, b, rope);
            \\}
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\float v0 = 0.0f, v1 = 0.0f;
            \\if (NPART == 2 && PK >= 64 && (PK % 64) == 0) {
            \\  const bool two_v4 = (H == 32);
            \\  const int half_tg = two_v4 ? 64 : 128;
            \\  const int lp = int(tid) / half_tg;
            \\  const int lt = int(tid) % half_tg;
            \\  const int slots_per_row = two_v4 ? 8 : 16;
            \\  const int lr = lt / slots_per_row;
            \\  const int lc_p = (lt % slots_per_row) * (two_v4 ? 8 : 4);
            \\  const int lc_sm = lp * 64 + lc_p;
            \\  const int my_src = t_src[lr];
            \\  const bool my_fr = (MODE == 1) ? (t_fr[lr] != 0) : false;
            \\  {
            \\    const int g_k0 = lp * PK + lc_p;
            \\
        ++ (if (kv8)
            \\    const size_t g = size_t(g_k0 >> 4);
            \\    const half sc = my_fr ? cfs[size_t(my_src) * cfs_s0 + g] : cs[size_t(my_src) * cs_s0 + g];
            \\    const device uint32_t* wptr = reinterpret_cast<const device uint32_t*>(my_fr ? (cf + size_t(my_src) * cf_s0) : (c + size_t(my_src) * c_s0)) + size_t(g_k0 >> 2);
            \\    if (two_v4) {
            \\      const U2 w2 = *(const device U2*)wptr;
            \\      *(threadgroup F4*)(sm + lr * C_STR + lc_sm + 0) = hy4_kv8_unpack4(w2[0], sc);
            \\      *(threadgroup F4*)(sm + lr * C_STR + lc_sm + 4) = hy4_kv8_unpack4(w2[1], sc);
            \\    } else {
            \\      *(threadgroup F4*)(sm + lr * C_STR + lc_sm) = hy4_kv8_unpack4(wptr[0], sc);
            \\    }
            \\
        else
            \\    const device bfloat16_t* cbase = (my_fr ? (cf + size_t(my_src) * cf_s0) : (c + size_t(my_src) * c_s0)) + size_t(g_k0);
            \\    if (two_v4) {
            \\      const B4 b0 = *(const device B4*)(cbase + 0);
            \\      const B4 b1 = *(const device B4*)(cbase + 4);
            \\      *(threadgroup F4*)(sm + lr * C_STR + lc_sm + 0) = F4(float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]));
            \\      *(threadgroup F4*)(sm + lr * C_STR + lc_sm + 4) = F4(float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3]));
            \\    } else {
            \\      const B4 bv = *(const device B4*)cbase;
            \\      *(threadgroup F4*)(sm + lr * C_STR + lc_sm) = F4(float(bv[0]), float(bv[1]), float(bv[2]), float(bv[3]));
            \\    }
            \\
        ) ++
            \\  }
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  int buf = 0;
            \\  simdgroup_float8x8 ap0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\  simdgroup_float8x8 ap1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\  for (int k0 = 0; k0 < PK; k0 += 64, buf ^= 1) {
            \\    threadgroup float* cs_cur = sm + buf * CS_SZ;
            \\    const int next_k0 = k0 + 64;
            \\    const bool has_next = (next_k0 < PK);
            \\
        ++ (if (kv8)
            \\    uint32_t nw0 = 0, nw1 = 0;
            \\    half nsc = half(0);
            \\    if (has_next) {
            \\      const int g_k0 = lp * PK + next_k0 + lc_p;
            \\      const device uint32_t* wptr = reinterpret_cast<const device uint32_t*>(my_fr ? (cf + size_t(my_src) * cf_s0) : (c + size_t(my_src) * c_s0)) + size_t(g_k0 >> 2);
            \\      if (two_v4) {
            \\        const U2 w2 = *(const device U2*)wptr;
            \\        nw0 = w2[0]; nw1 = w2[1];
            \\      } else {
            \\        nw0 = wptr[0];
            \\      }
            \\      const size_t g = size_t(g_k0 >> 4);
            \\      nsc = my_fr ? cfs[size_t(my_src) * cfs_s0 + g] : cs[size_t(my_src) * cs_s0 + g];
            \\    }
            \\
        else
            \\    B4 nb0 = B4(0), nb1 = B4(0);
            \\    if (has_next) {
            \\      const int g_k0 = lp * PK + next_k0 + lc_p;
            \\      const device bfloat16_t* cbase = (my_fr ? (cf + size_t(my_src) * cf_s0) : (c + size_t(my_src) * c_s0)) + size_t(g_k0);
            \\      nb0 = *(const device B4*)(cbase + 0);
            \\      if (two_v4) nb1 = *(const device B4*)(cbase + 4);
            \\    }
            \\
        ) ++
            \\    for (int kk = 0; kk < 64; kk += 16) {
            \\      simdgroup_float8x8 a0, b0, a1, b1, a2, b2, a3, b3;
            \\      simdgroup_load(b0, cs_cur + kk + 0, C_STR, ulong2(0, 0), true);
            \\      simdgroup_load(a0, qrow + k0 + kk + 0, qs);
            \\      simdgroup_load(b1, cs_cur + 64 + kk + 0, C_STR, ulong2(0, 0), true);
            \\      simdgroup_load(a1, qrow + PK + k0 + kk + 0, qs);
            \\      simdgroup_load(b2, cs_cur + kk + 8, C_STR, ulong2(0, 0), true);
            \\      simdgroup_load(a2, qrow + k0 + kk + 8, qs);
            \\      simdgroup_load(b3, cs_cur + 64 + kk + 8, C_STR, ulong2(0, 0), true);
            \\      simdgroup_load(a3, qrow + PK + k0 + kk + 8, qs);
            \\      simdgroup_multiply_accumulate(ap0, a0, b0, ap0);
            \\      simdgroup_multiply_accumulate(ap1, a1, b1, ap1);
            \\      simdgroup_multiply_accumulate(ap0, a2, b2, ap0);
            \\      simdgroup_multiply_accumulate(ap1, a3, b3, ap1);
            \\    }
            \\    if (has_next) {
            \\      threadgroup float* dst = sm + (buf ^ 1) * CS_SZ + lr * C_STR + lc_sm;
            \\
        ++ (if (kv8)
            \\      *(threadgroup F4*)(dst + 0) = hy4_kv8_unpack4(nw0, nsc);
            \\      if (two_v4) *(threadgroup F4*)(dst + 4) = hy4_kv8_unpack4(nw1, nsc);
            \\
        else
            \\      *(threadgroup F4*)(dst + 0) = F4(float(nb0[0]), float(nb0[1]), float(nb0[2]), float(nb0[3]));
            \\      if (two_v4) *(threadgroup F4*)(dst + 4) = F4(float(nb1[0]), float(nb1[1]), float(nb1[2]), float(nb1[3]));
            \\
        ) ++
            \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    }
            \\  }
            \\  v0 += ap0.thread_elements()[0];
            \\  v1 += ap0.thread_elements()[1];
            \\  v0 += ap1.thread_elements()[0];
            \\  v1 += ap1.thread_elements()[1];
            \\} else {
            \\const int bk = (PK >= 128 && (PK % 128) == 0) ? 128 : ((PK >= 64 && (PK % 64) == 0) ? 64 : ((PK >= 32 && (PK % 32) == 0) ? 32 : 16));
            \\const bool two_v4 = (bk == 128) && (H == 32);
            \\const int bk_slots = two_v4 ? 16 : (bk >> 2);
            \\const int total_slots = 8 * bk_slots;
            \\const int lr = int(tid) / bk_slots;
            \\const int lc = (int(tid) % bk_slots) * (two_v4 ? 8 : 4);
            \\const bool loader = int(tid) < total_slots;
            \\const int my_src = loader ? t_src[lr] : 0;
            \\const bool my_fr = (loader && MODE == 1) ? (t_fr[lr] != 0) : false;
            \\if (loader) {
            \\
        ++ (if (kv8)
            \\  const size_t g = size_t(lc >> 4);
            \\  const half sc = my_fr ? cfs[size_t(my_src) * cfs_s0 + g] : cs[size_t(my_src) * cs_s0 + g];
            \\  const device uint32_t* wptr = reinterpret_cast<const device uint32_t*>(my_fr ? (cf + size_t(my_src) * cf_s0) : (c + size_t(my_src) * c_s0)) + size_t(lc >> 2);
            \\  if (two_v4) {
            \\    const U2 w2 = *(const device U2*)wptr;
            \\    *(threadgroup F4*)(sm + lr * C_STR + lc + 0) = hy4_kv8_unpack4(w2[0], sc);
            \\    *(threadgroup F4*)(sm + lr * C_STR + lc + 4) = hy4_kv8_unpack4(w2[1], sc);
            \\  } else {
            \\    *(threadgroup F4*)(sm + lr * C_STR + lc) = hy4_kv8_unpack4(wptr[0], sc);
            \\  }
            \\
        else
            \\  const device bfloat16_t* cbase = (my_fr ? (cf + size_t(my_src) * cf_s0) : (c + size_t(my_src) * c_s0)) + size_t(lc);
            \\  if (two_v4) {
            \\    const B4 b0 = *(const device B4*)(cbase + 0);
            \\    const B4 b1 = *(const device B4*)(cbase + 4);
            \\    *(threadgroup F4*)(sm + lr * C_STR + lc + 0) = F4(float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]));
            \\    *(threadgroup F4*)(sm + lr * C_STR + lc + 4) = F4(float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3]));
            \\  } else {
            \\    const B4 bv = *(const device B4*)cbase;
            \\    *(threadgroup F4*)(sm + lr * C_STR + lc) = F4(float(bv[0]), float(bv[1]), float(bv[2]), float(bv[3]));
            \\  }
            \\
        ) ++
            \\}
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\int buf = 0;
            \\for (int p = 0; p < NPART; ++p) {
            \\  simdgroup_float8x8 ap = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\  for (int k0 = 0; k0 < PK; k0 += bk, buf ^= 1) {
            \\    threadgroup float* cs_cur = sm + buf * CS_SZ;
            \\    int next_k0 = k0 + bk;
            \\    int next_p = p;
            \\    if (next_k0 >= PK) { next_k0 = 0; next_p = p + 1; }
            \\    const bool has_next = (next_p < NPART) && loader;
            \\
        ++ (if (kv8)
            \\    uint32_t nw0 = 0, nw1 = 0;
            \\    half nsc = half(0);
            \\    if (has_next) {
            \\      const int g_k0 = next_p * PK + next_k0 + lc;
            \\      const device uint32_t* wptr = reinterpret_cast<const device uint32_t*>(my_fr ? (cf + size_t(my_src) * cf_s0) : (c + size_t(my_src) * c_s0)) + size_t(g_k0 >> 2);
            \\      if (two_v4) {
            \\        const U2 w2 = *(const device U2*)wptr;
            \\        nw0 = w2[0]; nw1 = w2[1];
            \\      } else {
            \\        nw0 = wptr[0];
            \\      }
            \\      const size_t g = size_t(g_k0 >> 4);
            \\      nsc = my_fr ? cfs[size_t(my_src) * cfs_s0 + g] : cs[size_t(my_src) * cs_s0 + g];
            \\    }
            \\
        else
            \\    B4 nb0 = B4(0), nb1 = B4(0);
            \\    if (has_next) {
            \\      const int g_k0 = next_p * PK + next_k0 + lc;
            \\      const device bfloat16_t* cbase = (my_fr ? (cf + size_t(my_src) * cf_s0) : (c + size_t(my_src) * c_s0)) + size_t(g_k0);
            \\      nb0 = *(const device B4*)(cbase + 0);
            \\      if (two_v4) nb1 = *(const device B4*)(cbase + 4);
            \\    }
            \\
        ) ++
            \\    const int cur_g_k0 = p * PK + k0;
            \\    if ((bk & 31) == 0) {
            \\      for (int kk = 0; kk < bk; kk += 32) {
            \\        simdgroup_float8x8 a0, b0, a1, b1, a2, b2, a3, b3;
            \\        simdgroup_load(b0, cs_cur + kk + 0, C_STR, ulong2(0, 0), true);
            \\        simdgroup_load(a0, qrow + cur_g_k0 + kk + 0, qs);
            \\        simdgroup_load(b1, cs_cur + kk + 8, C_STR, ulong2(0, 0), true);
            \\        simdgroup_load(a1, qrow + cur_g_k0 + kk + 8, qs);
            \\        simdgroup_load(b2, cs_cur + kk + 16, C_STR, ulong2(0, 0), true);
            \\        simdgroup_load(a2, qrow + cur_g_k0 + kk + 16, qs);
            \\        simdgroup_load(b3, cs_cur + kk + 24, C_STR, ulong2(0, 0), true);
            \\        simdgroup_load(a3, qrow + cur_g_k0 + kk + 24, qs);
            \\        simdgroup_multiply_accumulate(ap, a0, b0, ap);
            \\        simdgroup_multiply_accumulate(ap, a1, b1, ap);
            \\        simdgroup_multiply_accumulate(ap, a2, b2, ap);
            \\        simdgroup_multiply_accumulate(ap, a3, b3, ap);
            \\      }
            \\    } else {
            \\      for (int kk = 0; kk < bk; kk += 16) {
            \\        simdgroup_float8x8 a0, b0, a1, b1;
            \\        simdgroup_load(b0, cs_cur + kk, C_STR, ulong2(0, 0), true);
            \\        simdgroup_load(a0, qrow + cur_g_k0 + kk, qs);
            \\        simdgroup_load(b1, cs_cur + kk + 8, C_STR, ulong2(0, 0), true);
            \\        simdgroup_load(a1, qrow + cur_g_k0 + kk + 8, qs);
            \\        simdgroup_multiply_accumulate(ap, a0, b0, ap);
            \\        simdgroup_multiply_accumulate(ap, a1, b1, ap);
            \\      }
            \\    }
            \\    if (has_next) {
            \\      threadgroup float* dst = sm + (buf ^ 1) * CS_SZ + lr * C_STR + lc;
            \\
        ++ (if (kv8)
            \\      *(threadgroup F4*)(dst + 0) = hy4_kv8_unpack4(nw0, nsc);
            \\      if (two_v4) *(threadgroup F4*)(dst + 4) = hy4_kv8_unpack4(nw1, nsc);
            \\
        else
            \\      *(threadgroup F4*)(dst + 0) = F4(float(nb0[0]), float(nb0[1]), float(nb0[2]), float(nb0[3]));
            \\      if (two_v4) *(threadgroup F4*)(dst + 4) = F4(float(nb1[0]), float(nb1[1]), float(nb1[2]), float(nb1[3]));
            \\
        ) ++
            \\    }
            \\    if (next_p < NPART) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  }
            \\  v0 += ap.thread_elements()[0];
            \\  v1 += ap.thread_elements()[1];
            \\}
            \\}
            \\simdgroup_float8x8 res;
            \\res.thread_elements()[0] = v0 + rope.thread_elements()[0];
            \\res.thread_elements()[1] = v1 + rope.thread_elements()[1];
            \\simdgroup_store(res, s + (size_t(grp) * size_t(H) + size_t(h0)) * size_t(N) + size_t(key0), N);
            \\
        ;
    }

    fn steelValuesDirectSource(comptime kv8: bool) [:0]const u8 {
        return
        \\#pragma clang fp contract(off)
        \\
        ++ (if (kv8)
            \\using U2 = metal::vec<uint32_t, 2>;
            \\
        else
            \\using B4 = metal::vec<bfloat16_t, 4>;
            \\
        ) ++
            \\using F4 = metal::vec<float, 4>;
            \\const uint tid = thread_index_in_threadgroup;
            \\const uint sg = simdgroup_index_in_threadgroup;
            \\const int G = pp_shape[0];
            \\const int grp = int(threadgroup_position_in_grid.y);
            \\const int h0 = int(sg) * 8;
            \\const int p0_mod = meta[1], window = meta[2], out_hf = meta[3];
            \\const ulong ps = ulong(pp_strides[1]);
            \\const size_t pp_s0 = size_t(pp_strides[0]);
            \\const device float* prow = pp + size_t(grp) * pp_s0 + size_t(h0) * size_t(ps);
            \\const size_t c_s0 = size_t(c_strides[0]), cf_s0 = size_t(cf_strides[0]);
            \\const size_t rs0 = size_t(rows_strides[0]), rs1 = size_t(rows_strides[1]);
            \\
        ++ (if (kv8)
            \\const size_t cs_s0 = size_t(cs_strides[0]);
            \\const size_t cfs_s0 = size_t(cfs_strides[0]);
            \\
        else
            "") ++
            \\threadgroup float sm[3072];
            \\if (KSG == 0) {
            \\  const int d0 = int(threadgroup_position_in_grid.x) * 8;
            \\  constexpr int C_STR = 12;
            \\  constexpr int CS_SZ = 128 * C_STR;
            \\  const bool two_v4 = (H == 32);
            \\  const int kr = two_v4 ? int(tid) : (int(tid) >> 1);
            \\  const int dc = two_v4 ? 0 : ((int(tid) & 1) * 4);
            \\
        ++ (if (kv8)
            \\  const size_t g = size_t(d0 >> 4);
            \\  const size_t col_w = size_t((d0 + dc) >> 2);
            \\
        else
            "") ++
            \\  float v0 = 0.0f, v1 = 0.0f;
            \\  if (NPART == 2 && PK >= 64 && (PK % 64) == 0) {
            \\    const int lp = kr >> 6;
            \\    const int kr_p = kr & 63;
            \\    {
            \\      const int ki = lp * PK + kr_p;
            \\      int src;
            \\      bool fr = false;
            \\      if (MODE == 0) { src = ki; }
            \\      else if (MODE == 1) {
            \\        int d = ki - p0_mod;
            \\        if (d < 0) d += window;
            \\        if (d <= grp) { src = d; fr = true; } else { src = ki; }
            \\      } else {
            \\        src = int(rows[size_t(grp) * rs0 + size_t(ki) * rs1]);
            \\      }
            \\      threadgroup float* dst = sm + kr * C_STR + dc;
            \\
        ++ (if (kv8)
            \\      const device uint32_t* wptr = reinterpret_cast<const device uint32_t*>(fr ? (cf + size_t(src) * cf_s0) : (c + size_t(src) * c_s0)) + col_w;
            \\      const half sc = fr ? cfs[size_t(src) * cfs_s0 + g] : cs[size_t(src) * cs_s0 + g];
            \\      if (two_v4) {
            \\        const U2 w2 = *(const device U2*)wptr;
            \\        *(threadgroup F4*)(dst + 0) = hy4_kv8_unpack4(w2[0], sc);
            \\        *(threadgroup F4*)(dst + 4) = hy4_kv8_unpack4(w2[1], sc);
            \\      } else {
            \\        *(threadgroup F4*)(dst + 0) = hy4_kv8_unpack4(wptr[0], sc);
            \\      }
            \\
        else
            \\      const device bfloat16_t* cbase = fr ? (cf + size_t(src) * cf_s0 + size_t(d0 + dc)) : (c + size_t(src) * c_s0 + size_t(d0 + dc));
            \\      if (two_v4) {
            \\        const B4 b0 = *(const device B4*)(cbase + 0);
            \\        const B4 b1 = *(const device B4*)(cbase + 4);
            \\        *(threadgroup F4*)(dst + 0) = F4(float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]));
            \\        *(threadgroup F4*)(dst + 4) = F4(float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3]));
            \\      } else {
            \\        const B4 bv0 = *(const device B4*)cbase;
            \\        *(threadgroup F4*)(dst + 0) = F4(float(bv0[0]), float(bv0[1]), float(bv0[2]), float(bv0[3]));
            \\      }
            \\
        ) ++
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    int buf = 0;
            \\    simdgroup_float8x8 ap0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\    simdgroup_float8x8 ap1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\    for (int k0 = 0; k0 < PK; k0 += 64, buf ^= 1) {
            \\      threadgroup float* cs_cur = sm + buf * CS_SZ;
            \\      const int next_k0 = k0 + 64;
            \\      const bool has_next = (next_k0 < PK);
            \\
        ++ (if (kv8)
            \\      uint32_t nw0 = 0, nw1 = 0;
            \\      half nsc = half(0);
            \\      if (has_next) {
            \\        const int ki = lp * PK + next_k0 + kr_p;
            \\        int src;
            \\        bool fr = false;
            \\        if (MODE == 0) { src = ki; }
            \\        else if (MODE == 1) {
            \\          int d = ki - p0_mod;
            \\          if (d < 0) d += window;
            \\          if (d <= grp) { src = d; fr = true; } else { src = ki; }
            \\        } else {
            \\          src = int(rows[size_t(grp) * rs0 + size_t(ki) * rs1]);
            \\        }
            \\        const device uint32_t* wptr = reinterpret_cast<const device uint32_t*>(fr ? (cf + size_t(src) * cf_s0) : (c + size_t(src) * c_s0)) + col_w;
            \\        if (two_v4) {
            \\          const U2 w2 = *(const device U2*)wptr;
            \\          nw0 = w2[0]; nw1 = w2[1];
            \\        } else {
            \\          nw0 = wptr[0];
            \\        }
            \\        nsc = fr ? cfs[size_t(src) * cfs_s0 + g] : cs[size_t(src) * cs_s0 + g];
            \\      }
            \\
        else
            \\      B4 nb0 = B4(0), nb1 = B4(0);
            \\      if (has_next) {
            \\        const int ki = lp * PK + next_k0 + kr_p;
            \\        int src;
            \\        bool fr = false;
            \\        if (MODE == 0) { src = ki; }
            \\        else if (MODE == 1) {
            \\          int d = ki - p0_mod;
            \\          if (d < 0) d += window;
            \\          if (d <= grp) { src = d; fr = true; } else { src = ki; }
            \\        } else {
            \\          src = int(rows[size_t(grp) * rs0 + size_t(ki) * rs1]);
            \\        }
            \\        const device bfloat16_t* cbase = fr ? (cf + size_t(src) * cf_s0 + size_t(d0 + dc)) : (c + size_t(src) * c_s0 + size_t(d0 + dc));
            \\        nb0 = *(const device B4*)(cbase + 0);
            \\        if (two_v4) nb1 = *(const device B4*)(cbase + 4);
            \\      }
            \\
        ) ++
            \\      for (int kk = 0; kk < 64; kk += 16) {
            \\        simdgroup_float8x8 a0, b0, a1, b1, a2, b2, a3, b3;
            \\        simdgroup_load(a0, prow + k0 + kk + 0, ps);
            \\        simdgroup_load(b0, cs_cur + (kk + 0) * C_STR, C_STR);
            \\        simdgroup_load(a1, prow + PK + k0 + kk + 0, ps);
            \\        simdgroup_load(b1, cs_cur + (64 + kk + 0) * C_STR, C_STR);
            \\        simdgroup_load(a2, prow + k0 + kk + 8, ps);
            \\        simdgroup_load(b2, cs_cur + (kk + 8) * C_STR, C_STR);
            \\        simdgroup_load(a3, prow + PK + k0 + kk + 8, ps);
            \\        simdgroup_load(b3, cs_cur + (64 + kk + 8) * C_STR, C_STR);
            \\        simdgroup_multiply_accumulate(ap0, a0, b0, ap0);
            \\        simdgroup_multiply_accumulate(ap1, a1, b1, ap1);
            \\        simdgroup_multiply_accumulate(ap0, a2, b2, ap0);
            \\        simdgroup_multiply_accumulate(ap1, a3, b3, ap1);
            \\      }
            \\      if (has_next) {
            \\        threadgroup float* dst = sm + (buf ^ 1) * CS_SZ + kr * C_STR + dc;
            \\
        ++ (if (kv8)
            \\        *(threadgroup F4*)(dst + 0) = hy4_kv8_unpack4(nw0, nsc);
            \\        if (two_v4) *(threadgroup F4*)(dst + 4) = hy4_kv8_unpack4(nw1, nsc);
            \\
        else
            \\        *(threadgroup F4*)(dst + 0) = F4(float(nb0[0]), float(nb0[1]), float(nb0[2]), float(nb0[3]));
            \\        if (two_v4) *(threadgroup F4*)(dst + 4) = F4(float(nb1[0]), float(nb1[1]), float(nb1[2]), float(nb1[3]));
            \\
        ) ++
            \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\      }
            \\    }
            \\    v0 += ap0.thread_elements()[0];
            \\    v1 += ap0.thread_elements()[1];
            \\    v0 += ap1.thread_elements()[0];
            \\    v1 += ap1.thread_elements()[1];
            \\  } else {
            \\  const int bk = (PK >= 128 && (PK % 128) == 0) ? 128 : ((PK >= 64 && (PK % 64) == 0) ? 64 : ((PK >= 32 && (PK % 32) == 0) ? 32 : 16));
            \\  const bool active = (kr < bk);
            \\  if (active) {
            \\    const int ki = kr;
            \\    int src;
            \\    bool fr = false;
            \\    if (MODE == 0) { src = ki; }
            \\    else if (MODE == 1) {
            \\      int d = ki - p0_mod;
            \\      if (d < 0) d += window;
            \\      if (d <= grp) { src = d; fr = true; } else { src = ki; }
            \\    } else {
            \\      src = int(rows[size_t(grp) * rs0 + size_t(ki) * rs1]);
            \\    }
            \\    threadgroup float* dst = sm + kr * C_STR + dc;
            \\
        ++ (if (kv8)
            \\    const device uint32_t* wptr = reinterpret_cast<const device uint32_t*>(fr ? (cf + size_t(src) * cf_s0) : (c + size_t(src) * c_s0)) + col_w;
            \\    const half sc = fr ? cfs[size_t(src) * cfs_s0 + g] : cs[size_t(src) * cs_s0 + g];
            \\    if (two_v4) {
            \\      const U2 w2 = *(const device U2*)wptr;
            \\      *(threadgroup F4*)(dst + 0) = hy4_kv8_unpack4(w2[0], sc);
            \\      *(threadgroup F4*)(dst + 4) = hy4_kv8_unpack4(w2[1], sc);
            \\    } else {
            \\      *(threadgroup F4*)(dst + 0) = hy4_kv8_unpack4(wptr[0], sc);
            \\    }
            \\
        else
            \\    const device bfloat16_t* cbase = fr ? (cf + size_t(src) * cf_s0 + size_t(d0 + dc)) : (c + size_t(src) * c_s0 + size_t(d0 + dc));
            \\    if (two_v4) {
            \\      const B4 b0 = *(const device B4*)(cbase + 0);
            \\      const B4 b1 = *(const device B4*)(cbase + 4);
            \\      *(threadgroup F4*)(dst + 0) = F4(float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]));
            \\      *(threadgroup F4*)(dst + 4) = F4(float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3]));
            \\    } else {
            \\      const B4 bv0 = *(const device B4*)cbase;
            \\      *(threadgroup F4*)(dst + 0) = F4(float(bv0[0]), float(bv0[1]), float(bv0[2]), float(bv0[3]));
            \\    }
            \\
        ) ++
            \\  }
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  int buf = 0;
            \\  for (int p = 0; p < NPART; ++p) {
            \\    simdgroup_float8x8 ap0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\    for (int k0 = 0; k0 < PK; k0 += bk, buf ^= 1) {
            \\      threadgroup float* cs_cur = sm + buf * CS_SZ;
            \\      const int cur_g_k0 = p * PK + k0;
            \\      int next_k0 = k0 + bk;
            \\      int next_p = p;
            \\      if (next_k0 >= PK) { next_k0 = 0; next_p = p + 1; }
            \\      const bool has_next = (next_p < NPART) && active;
            \\
        ++ (if (kv8)
            \\      uint32_t nw0 = 0, nw1 = 0;
            \\      half nsc = half(0);
            \\      if (has_next) {
            \\        const int ki = next_p * PK + next_k0 + kr;
            \\        int src;
            \\        bool fr = false;
            \\        if (MODE == 0) { src = ki; }
            \\        else if (MODE == 1) {
            \\          int d = ki - p0_mod;
            \\          if (d < 0) d += window;
            \\          if (d <= grp) { src = d; fr = true; } else { src = ki; }
            \\        } else {
            \\          src = int(rows[size_t(grp) * rs0 + size_t(ki) * rs1]);
            \\        }
            \\        const device uint32_t* wptr = reinterpret_cast<const device uint32_t*>(fr ? (cf + size_t(src) * cf_s0) : (c + size_t(src) * c_s0)) + col_w;
            \\        if (two_v4) {
            \\          const U2 w2 = *(const device U2*)wptr;
            \\          nw0 = w2[0]; nw1 = w2[1];
            \\        } else {
            \\          nw0 = wptr[0];
            \\        }
            \\        nsc = fr ? cfs[size_t(src) * cfs_s0 + g] : cs[size_t(src) * cs_s0 + g];
            \\      }
            \\
        else
            \\      B4 nb0 = B4(0), nb1 = B4(0);
            \\      if (has_next) {
            \\        const int ki = next_p * PK + next_k0 + kr;
            \\        int src;
            \\        bool fr = false;
            \\        if (MODE == 0) { src = ki; }
            \\        else if (MODE == 1) {
            \\          int d = ki - p0_mod;
            \\          if (d < 0) d += window;
            \\          if (d <= grp) { src = d; fr = true; } else { src = ki; }
            \\        } else {
            \\          src = int(rows[size_t(grp) * rs0 + size_t(ki) * rs1]);
            \\        }
            \\        const device bfloat16_t* cbase = fr ? (cf + size_t(src) * cf_s0 + size_t(d0 + dc)) : (c + size_t(src) * c_s0 + size_t(d0 + dc));
            \\        nb0 = *(const device B4*)(cbase + 0);
            \\        if (two_v4) nb1 = *(const device B4*)(cbase + 4);
            \\      }
            \\
        ) ++
            \\      if ((bk & 31) == 0) {
            \\        for (int kk = 0; kk < bk; kk += 32) {
            \\          simdgroup_float8x8 a0, b0, a1, b1, a2, b2, a3, b3;
            \\          simdgroup_load(a0, prow + cur_g_k0 + kk + 0, ps);
            \\          simdgroup_load(b0, cs_cur + (kk + 0) * C_STR, C_STR);
            \\          simdgroup_load(a1, prow + cur_g_k0 + kk + 8, ps);
            \\          simdgroup_load(b1, cs_cur + (kk + 8) * C_STR, C_STR);
            \\          simdgroup_load(a2, prow + cur_g_k0 + kk + 16, ps);
            \\          simdgroup_load(b2, cs_cur + (kk + 16) * C_STR, C_STR);
            \\          simdgroup_load(a3, prow + cur_g_k0 + kk + 24, ps);
            \\          simdgroup_load(b3, cs_cur + (kk + 24) * C_STR, C_STR);
            \\          simdgroup_multiply_accumulate(ap0, a0, b0, ap0);
            \\          simdgroup_multiply_accumulate(ap0, a1, b1, ap0);
            \\          simdgroup_multiply_accumulate(ap0, a2, b2, ap0);
            \\          simdgroup_multiply_accumulate(ap0, a3, b3, ap0);
            \\        }
            \\      } else {
            \\        for (int kk = 0; kk < bk; kk += 8) {
            \\          simdgroup_float8x8 a, b0;
            \\          simdgroup_load(a, prow + cur_g_k0 + kk, ps);
            \\          simdgroup_load(b0, cs_cur + kk * C_STR, C_STR);
            \\          simdgroup_multiply_accumulate(ap0, a, b0, ap0);
            \\        }
            \\      }
            \\      if (has_next) {
            \\        threadgroup float* dst = sm + (buf ^ 1) * CS_SZ + kr * C_STR + dc;
            \\
        ++ (if (kv8)
            \\        *(threadgroup F4*)(dst + 0) = hy4_kv8_unpack4(nw0, nsc);
            \\        if (two_v4) *(threadgroup F4*)(dst + 4) = hy4_kv8_unpack4(nw1, nsc);
            \\
        else
            \\        *(threadgroup F4*)(dst + 0) = F4(float(nb0[0]), float(nb0[1]), float(nb0[2]), float(nb0[3]));
            \\        if (two_v4) *(threadgroup F4*)(dst + 4) = F4(float(nb1[0]), float(nb1[1]), float(nb1[2]), float(nb1[3]));
            \\
        ) ++
            \\      }
            \\      if (next_p < NPART) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    }
            \\    v0 += ap0.thread_elements()[0];
            \\    v1 += ap0.thread_elements()[1];
            \\  }
            \\  }
            \\  simdgroup_float8x8 res0;
            \\  res0.thread_elements()[0] = v0;
            \\  res0.thread_elements()[1] = v1;
            \\  if (out_hf != 0) {
            \\    const size_t base = (size_t(h0) * size_t(G) + size_t(grp)) * size_t(W) + size_t(d0);
            \\    simdgroup_store(res0, u + base, ulong(G) * ulong(W));
            \\  } else {
            \\    const size_t base = (size_t(grp) * size_t(H) + size_t(h0)) * size_t(W) + size_t(d0);
            \\    simdgroup_store(res0, u + base, W);
            \\  }
            \\} else {
            \\  const int d0 = int(threadgroup_position_in_grid.x) * 16;
            \\  const int bk = (PK >= 64 && (PK % 64) == 0) ? 64 : ((PK >= 32 && (PK % 32) == 0) ? 32 : 16);
            \\  constexpr int C_STR = 20;
            \\  constexpr int CS_SZ = 64 * C_STR;
            \\  const bool two_v4 = (H == 32);
            \\  const int kr = two_v4 ? (int(tid) >> 1) : (int(tid) >> 2);
            \\  const int dc = two_v4 ? ((int(tid) & 1) * 8) : ((int(tid) & 3) * 4);
            \\  const bool active = (kr < bk);
            \\
        ++ (if (kv8)
            \\  const size_t g = size_t(d0 >> 4);
            \\  const size_t col_w = size_t((d0 + dc) >> 2);
            \\
        else
            "") ++
            \\  if (active) {
            \\    const int ki = kr;
            \\    int src;
            \\    bool fr = false;
            \\    if (MODE == 0) { src = ki; }
            \\    else if (MODE == 1) {
            \\      int d = ki - p0_mod;
            \\      if (d < 0) d += window;
            \\      if (d <= grp) { src = d; fr = true; } else { src = ki; }
            \\    } else {
            \\      src = int(rows[size_t(grp) * rs0 + size_t(ki) * rs1]);
            \\    }
            \\    threadgroup float* dst = sm + kr * C_STR + dc;
            \\
        ++ (if (kv8)
            \\    const device uint32_t* wptr = reinterpret_cast<const device uint32_t*>(fr ? (cf + size_t(src) * cf_s0) : (c + size_t(src) * c_s0)) + col_w;
            \\    const half sc = fr ? cfs[size_t(src) * cfs_s0 + g] : cs[size_t(src) * cs_s0 + g];
            \\    if (two_v4) {
            \\      const U2 w2 = *(const device U2*)wptr;
            \\      *(threadgroup F4*)(dst + 0) = hy4_kv8_unpack4(w2[0], sc);
            \\      *(threadgroup F4*)(dst + 4) = hy4_kv8_unpack4(w2[1], sc);
            \\    } else {
            \\      *(threadgroup F4*)(dst + 0) = hy4_kv8_unpack4(wptr[0], sc);
            \\    }
            \\
        else
            \\    const device bfloat16_t* cbase = fr ? (cf + size_t(src) * cf_s0 + size_t(d0 + dc)) : (c + size_t(src) * c_s0 + size_t(d0 + dc));
            \\    if (two_v4) {
            \\      const B4 b0 = *(const device B4*)(cbase + 0);
            \\      const B4 b1 = *(const device B4*)(cbase + 4);
            \\      *(threadgroup F4*)(dst + 0) = F4(float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]));
            \\      *(threadgroup F4*)(dst + 4) = F4(float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3]));
            \\    } else {
            \\      const B4 bv0 = *(const device B4*)cbase;
            \\      *(threadgroup F4*)(dst + 0) = F4(float(bv0[0]), float(bv0[1]), float(bv0[2]), float(bv0[3]));
            \\    }
            \\
        ) ++
            \\  }
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  int buf = 0;
            \\  float v0_0 = 0.0f, v1_0 = 0.0f, v0_1 = 0.0f, v1_1 = 0.0f;
            \\  for (int p = 0; p < NPART; ++p) {
            \\    simdgroup_float8x8 ap0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\    simdgroup_float8x8 ap1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\    for (int k0 = 0; k0 < PK; k0 += bk, buf ^= 1) {
            \\      threadgroup float* cs_cur = sm + buf * CS_SZ;
            \\      const int cur_g_k0 = p * PK + k0;
            \\      int next_k0 = k0 + bk;
            \\      int next_p = p;
            \\      if (next_k0 >= PK) { next_k0 = 0; next_p = p + 1; }
            \\      const bool has_next = (next_p < NPART) && active;
            \\
        ++ (if (kv8)
            \\      uint32_t nw0 = 0, nw1 = 0;
            \\      half nsc = half(0);
            \\      if (has_next) {
            \\        const int ki = next_p * PK + next_k0 + kr;
            \\        int src;
            \\        bool fr = false;
            \\        if (MODE == 0) { src = ki; }
            \\        else if (MODE == 1) {
            \\          int d = ki - p0_mod;
            \\          if (d < 0) d += window;
            \\          if (d <= grp) { src = d; fr = true; } else { src = ki; }
            \\        } else {
            \\          src = int(rows[size_t(grp) * rs0 + size_t(ki) * rs1]);
            \\        }
            \\        const device uint32_t* wptr = reinterpret_cast<const device uint32_t*>(fr ? (cf + size_t(src) * cf_s0) : (c + size_t(src) * c_s0)) + col_w;
            \\        if (two_v4) {
            \\          const U2 w2 = *(const device U2*)wptr;
            \\          nw0 = w2[0]; nw1 = w2[1];
            \\        } else {
            \\          nw0 = wptr[0];
            \\        }
            \\        nsc = fr ? cfs[size_t(src) * cfs_s0 + g] : cs[size_t(src) * cs_s0 + g];
            \\      }
            \\
        else
            \\      B4 nb0 = B4(0), nb1 = B4(0);
            \\      if (has_next) {
            \\        const int ki = next_p * PK + next_k0 + kr;
            \\        int src;
            \\        bool fr = false;
            \\        if (MODE == 0) { src = ki; }
            \\        else if (MODE == 1) {
            \\          int d = ki - p0_mod;
            \\          if (d < 0) d += window;
            \\          if (d <= grp) { src = d; fr = true; } else { src = ki; }
            \\        } else {
            \\          src = int(rows[size_t(grp) * rs0 + size_t(ki) * rs1]);
            \\        }
            \\        const device bfloat16_t* cbase = fr ? (cf + size_t(src) * cf_s0 + size_t(d0 + dc)) : (c + size_t(src) * c_s0 + size_t(d0 + dc));
            \\        nb0 = *(const device B4*)(cbase + 0);
            \\        if (two_v4) nb1 = *(const device B4*)(cbase + 4);
            \\      }
            \\
        ) ++
            \\      for (int kk = 0; kk < bk; kk += 16) {
            \\        simdgroup_float8x8 a0, b00, b01, a1, b10, b11;
            \\        simdgroup_load(a0, prow + cur_g_k0 + kk + 0, ps);
            \\        simdgroup_load(b00, cs_cur + (kk + 0) * C_STR + 0, C_STR);
            \\        simdgroup_load(b01, cs_cur + (kk + 0) * C_STR + 8, C_STR);
            \\        simdgroup_load(a1, prow + cur_g_k0 + kk + 8, ps);
            \\        simdgroup_load(b10, cs_cur + (kk + 8) * C_STR + 0, C_STR);
            \\        simdgroup_load(b11, cs_cur + (kk + 8) * C_STR + 8, C_STR);
            \\        simdgroup_multiply_accumulate(ap0, a0, b00, ap0);
            \\        simdgroup_multiply_accumulate(ap1, a0, b01, ap1);
            \\        simdgroup_multiply_accumulate(ap0, a1, b10, ap0);
            \\        simdgroup_multiply_accumulate(ap1, a1, b11, ap1);
            \\      }
            \\      if (has_next) {
            \\        threadgroup float* dst = sm + (buf ^ 1) * CS_SZ + kr * C_STR + dc;
            \\
        ++ (if (kv8)
            \\        *(threadgroup F4*)(dst + 0) = hy4_kv8_unpack4(nw0, nsc);
            \\        if (two_v4) *(threadgroup F4*)(dst + 4) = hy4_kv8_unpack4(nw1, nsc);
            \\
        else
            \\        *(threadgroup F4*)(dst + 0) = F4(float(nb0[0]), float(nb0[1]), float(nb0[2]), float(nb0[3]));
            \\        if (two_v4) *(threadgroup F4*)(dst + 4) = F4(float(nb1[0]), float(nb1[1]), float(nb1[2]), float(nb1[3]));
            \\
        ) ++
            \\      }
            \\      if (next_p < NPART) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    }
            \\    v0_0 += ap0.thread_elements()[0];
            \\    v1_0 += ap0.thread_elements()[1];
            \\    v0_1 += ap1.thread_elements()[0];
            \\    v1_1 += ap1.thread_elements()[1];
            \\  }
            \\  simdgroup_float8x8 res0, res1;
            \\  res0.thread_elements()[0] = v0_0;
            \\  res0.thread_elements()[1] = v1_0;
            \\  res1.thread_elements()[0] = v0_1;
            \\  res1.thread_elements()[1] = v1_1;
            \\  if (out_hf != 0) {
            \\    const size_t base = (size_t(h0) * size_t(G) + size_t(grp)) * size_t(W) + size_t(d0);
            \\    simdgroup_store(res0, u + base + 0, ulong(G) * ulong(W));
            \\    simdgroup_store(res1, u + base + 8, ulong(G) * ulong(W));
            \\  } else {
            \\    const size_t base = (size_t(grp) * size_t(H) + size_t(h0)) * size_t(W) + size_t(d0);
            \\    simdgroup_store(res0, u + base + 0, W);
            \\    simdgroup_store(res1, u + base + 8, W);
            \\  }
            \\}
            \\
        ;
    }

    pub const steel_scores_direct_source: [:0]const u8 = steelScoresDirectSource(false);
    pub const steel_scores_direct_kv8_source: [:0]const u8 = steelScoresDirectSource(true);
    pub const steel_values_direct_source: [:0]const u8 = steelValuesDirectSource(false);
    pub const steel_values_direct_kv8_source: [:0]const u8 = steelValuesDirectSource(true);
};

// ── hy4_front.zig ──
pub const front = struct {
    pub const source: [:0]const u8 = mrope ++
        \\#ifdef SUSHI_METALLIB
        \\#define HY4F_IN(idx) sushi_fc_ld(ckv, (size_t)gid * (size_t)CKW + (idx), T_DT)
        \\#define HY4F_W(idx) sushi_fc_ld(w, (idx), TW_DT)
        \\#define HY4F_OUT(idx, val) sushi_fc_st(c_out, (size_t)gid * (size_t)LAT + (idx), (val), OT_DT)
        \\#else
        \\#define HY4F_IN(idx) float(ckv[(size_t)gid * (size_t)CKW + (idx)])
        \\#define HY4F_W(idx) float(w[(idx)])
        \\#define HY4F_OUT(idx, val) c_out[(size_t)gid * (size_t)LAT + (idx)] = static_cast<OT>(val)
        \\#endif
        \\constexpr int N_READS = 4;
        \\constexpr int SIMD_SIZE = 32;
        \\uint gid = threadgroup_position_in_grid.x;
        \\uint lid = thread_position_in_threadgroup.x;
        \\uint simd_lane_id = thread_index_in_simdgroup;
        \\uint simd_group_id = simdgroup_index_in_threadgroup;
        \\threadgroup float local_inv_mean[1];
        \\threadgroup float local_sums[SIMD_SIZE];
        \\{
        \\  const uint axis_size = uint(LAT);
        \\  float acc = 0;
        \\  float thread_x[N_READS];
        \\  for (int i = 0; i < N_READS; i++) {
        \\    uint c = lid * N_READS + i;
        \\    float v = 0;
        \\    if (c < axis_size) v = HY4F_IN(c);
        \\    thread_x[i] = v;
        \\    acc += thread_x[i] * thread_x[i];
        \\  }
        \\  acc = simd_sum(acc);
        \\  if (simd_group_id == 0) local_sums[simd_lane_id] = 0;
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  if (simd_group_id == 0) {
        \\    acc = simd_sum(local_sums[simd_lane_id]);
        \\    if (simd_lane_id == 0) {
        \\      local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
        \\    }
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  for (int i = 0; i < N_READS; i++) {
        \\    uint c = lid * N_READS + i;
        \\    if (c < axis_size) {
        \\      float v = HY4F_W(c) * static_cast<float>(thread_x[i] * local_inv_mean[0]);
        \\      HY4F_OUT(c, v);
        \\    }
        \\  }
        \\  if (lid < uint(HALF)) {
        \\    uint i = lid;
        \\    uint t = gid;
        \\    device bfloat16_t* dst = k_out + (size_t)t * (size_t)(2 * HALF);
        \\    float d = static_cast<float>(i) / static_cast<float>(HALF);
        \\    float inv_freq = metal::exp2(-d * as_type<float>(BASE));
        \\    int physical = int(as_type<float>(SCALE)) * (PER_ROW ? pos[t] : (pos[0] + int(t)));
        \\    float L = float(PER_ROW ? physical : HY4_POS(physical, i, pos[1], pos[2]));
        \\    float theta = L * inv_freq;
        \\    float costheta = metal::fast::cos(theta);
        \\    float sintheta = metal::fast::sin(theta);
        \\    float x1 = HY4F_IN(LAT + 2 * i);
        \\    float x2 = HY4F_IN(LAT + 2 * i + 1);
        \\    dst[2 * i] = static_cast<bfloat16_t>(x1 * costheta - x2 * sintheta);
        \\    dst[2 * i + 1] = static_cast<bfloat16_t>(x1 * sintheta + x2 * costheta);
        \\  }
        \\}
        \\#undef HY4F_IN
        \\#undef HY4F_W
        \\#undef HY4F_OUT
        \\#undef HY4_AXIS
        \\#undef HY4_POS
    ;

    /// Direct in-place BF16 store variant of `source`.
    pub const into_source: [:0]const u8 = mrope ++
        \\#ifdef SUSHI_METALLIB
        \\#define HY4I_IN(idx) sushi_fc_ld(ckv, (size_t)gid * (size_t)CKW + (idx), T_DT)
        \\#define HY4I_W(idx) sushi_fc_ld(w, (idx), TW_DT)
        \\#else
        \\#define HY4I_IN(idx) float(ckv[(size_t)gid * (size_t)CKW + (idx)])
        \\#define HY4I_W(idx) float(w[(idx)])
        \\#endif
        \\constexpr int N_READS = 4;
        \\constexpr int SIMD_SIZE = 32;
        \\uint gid = threadgroup_position_in_grid.x;
        \\uint lid = thread_position_in_threadgroup.x;
        \\uint simd_lane_id = thread_index_in_simdgroup;
        \\uint simd_group_id = simdgroup_index_in_threadgroup;
        \\threadgroup float local_inv_mean[1];
        \\threadgroup float local_sums[SIMD_SIZE];
        \\{
        \\  const uint axis_size = uint(LAT);
        \\  float acc = 0;
        \\  float thread_x[N_READS];
        \\  for (int i = 0; i < N_READS; i++) {
        \\    uint c = lid * N_READS + i;
        \\    float v = 0;
        \\    if (c < axis_size) v = HY4I_IN(c);
        \\    thread_x[i] = v;
        \\    acc += thread_x[i] * thread_x[i];
        \\  }
        \\  acc = simd_sum(acc);
        \\  if (simd_group_id == 0) local_sums[simd_lane_id] = 0;
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  if (simd_group_id == 0) {
        \\    acc = simd_sum(local_sums[simd_lane_id]);
        \\    if (simd_lane_id == 0) {
        \\      local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
        \\    }
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  const uint start_row = uint(meta[1]);
        \\  const uint ring_len = uint(meta[2]);
        \\  const uint dst_row = ring_len > 0u ? ((start_row + gid) % ring_len) : (start_row + gid);
        \\  device bfloat16_t* o = c_dst + (size_t)dst_row * (size_t)LAT;
        \\  for (int i = 0; i < N_READS; i++) {
        \\    uint c = lid * N_READS + i;
        \\    if (c < axis_size) {
        \\      o[c] = static_cast<bfloat16_t>(HY4I_W(c) * static_cast<float>(thread_x[i] * local_inv_mean[0]));
        \\    }
        \\  }
        \\  if (lid < uint(HALF)) {
        \\    uint i = lid;
        \\    device bfloat16_t* dst = k_dst + (size_t)dst_row * (size_t)(2 * HALF);
        \\    float d = static_cast<float>(i) / static_cast<float>(HALF);
        \\    float inv_freq = metal::exp2(-d * as_type<float>(BASE));
        \\    float L = as_type<float>(SCALE) * float(HY4_POS(meta[0] + int(gid), i, meta[3], meta[4]));
        \\    float theta = L * inv_freq;
        \\    float costheta = metal::fast::cos(theta);
        \\    float sintheta = metal::fast::sin(theta);
        \\    float x1 = HY4I_IN(LAT + 2 * i);
        \\    float x2 = HY4I_IN(LAT + 2 * i + 1);
        \\    dst[2 * i] = static_cast<bfloat16_t>(x1 * costheta - x2 * sintheta);
        \\    dst[2 * i + 1] = static_cast<bfloat16_t>(x1 * sintheta + x2 * costheta);
        \\  }
        \\}
        \\#undef HY4I_IN
        \\#undef HY4I_W
        \\#undef HY4_AXIS
        \\#undef HY4_POS
    ;

    /// Direct in-place `sym_i8_gs16` variant of `into_source`: fuses RMSNorm, symmetric INT8 group-16 packing
    /// (exact `dsv41_pack_sym_i8.metal` scale clamp `[0x1p-24f, 515.5f]` and midpoint tie-break round-to-even),
    /// and RoPE into one launch writing `(c_dst: uint8, s_dst: float16, k_dst: bfloat16)`. Zero bias plane.
    /// Each thread handles 4 consecutive columns; 4 consecutive lanes = 16 elements = 1 group (2 xor shuffles).
    pub const into_kv8_source: [:0]const u8 = mrope ++
        \\#pragma clang fp contract(off)
        \\#ifdef SUSHI_METALLIB
        \\#define HY4I_IN(idx) sushi_fc_ld(ckv, (size_t)gid * (size_t)CKW + (idx), T_DT)
        \\#define HY4I_W(idx) sushi_fc_ld(w, (idx), TW_DT)
        \\#else
        \\#define HY4I_IN(idx) float(ckv[(size_t)gid * (size_t)CKW + (idx)])
        \\#define HY4I_W(idx) float(w[(idx)])
        \\#endif
        \\constexpr int N_READS = 4;
        \\constexpr int SIMD_SIZE = 32;
        \\uint gid = threadgroup_position_in_grid.x;
        \\uint lid = thread_position_in_threadgroup.x;
        \\uint simd_lane_id = thread_index_in_simdgroup;
        \\uint simd_group_id = simdgroup_index_in_threadgroup;
        \\threadgroup float local_sums[SIMD_SIZE];
        \\{
        \\  const uint axis_size = uint(LAT);
        \\  float acc = 0;
        \\  float thread_x[N_READS];
        \\  for (int i = 0; i < N_READS; i++) {
        \\    uint c = lid * N_READS + i;
        \\    float v = 0;
        \\    if (c < axis_size) v = HY4I_IN(c);
        \\    thread_x[i] = v;
        \\    acc += thread_x[i] * thread_x[i];
        \\  }
        \\  acc = simd_sum(acc);
        \\  if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  const bool active_sum = simd_lane_id < (axis_size + 127u) / 128u;
        \\  acc = simd_sum(active_sum ? local_sums[simd_lane_id] : 0.0f);
        \\  const float inv_m = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
        \\  const uint start_row = uint(meta[1]);
        \\  const uint ring_len = uint(meta[2]);
        \\  const uint dst_row = ring_len > 0u ? ((start_row + gid) % ring_len) : (start_row + gid);
        \\  const uint words = axis_size >> 2;
        \\  if (lid < words) {
        \\    float qv[4];
        \\    float amax = 0.0f;
        \\    for (int i = 0; i < 4; i++) {
        \\      uint c = lid * 4u + uint(i);
        \\      float v = HY4I_W(c) * static_cast<float>(thread_x[i] * inv_m);
        \\      v = static_cast<float>(static_cast<bfloat16_t>(v));
        \\      v = (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u ? v : 0.0f;
        \\      qv[i] = v;
        \\      amax = metal::max(amax, metal::fabs(v));
        \\    }
        \\    amax = metal::max(amax, simd_shuffle_xor(amax, ushort(1)));
        \\    amax = metal::max(amax, simd_shuffle_xor(amax, ushort(2)));
        \\    const half stored = amax == 0.0f ? half(0) :
        \\        half(metal::clamp(amax * (1.0f / 127.0f), 0x1p-24f, 515.5f));
        \\    const uint groups = axis_size >> 4;
        \\    const uint g = lid >> 2;
        \\    if ((simd_lane_id & 3u) == 0u) {
        \\      s_dst[size_t(dst_row) * size_t(groups) + size_t(g)] = stored;
        \\    }
        \\    const float sc = float(stored);
        \\    const float inv_s = sc > 0.0f ? 1.0f / sc : 0.0f;
        \\    device uchar* out_c = c_dst + size_t(dst_row) * size_t(axis_size) + size_t(lid) * 4u;
        \\    for (int i = 0; i < 4; i++) {
        \\      const float v = qv[i];
        \\      const float a = metal::min(metal::fabs(v), 127.0f * sc);
        \\      const int lo = int(metal::min(a * inv_s, 126.0f));
        \\      const float mid = (float(lo) + 0.5f) * sc;
        \\      const int q = lo + int(a > mid || (a == mid && (lo & 1)));
        \\      out_c[i] = as_type<uchar>(char(v < 0.0f ? -q : q));
        \\    }
        \\  }
        \\  if (lid < uint(HALF)) {
        \\    uint i = lid;
        \\    device bfloat16_t* dst = k_dst + (size_t)dst_row * (size_t)(2 * HALF);
        \\    float d = static_cast<float>(i) / static_cast<float>(HALF);
        \\    float inv_freq = metal::exp2(-d * as_type<float>(BASE));
        \\    float L = as_type<float>(SCALE) * float(HY4_POS(meta[0] + int(gid), i, meta[3], meta[4]));
        \\    float theta = L * inv_freq;
        \\    float costheta = metal::fast::cos(theta);
        \\    float sintheta = metal::fast::sin(theta);
        \\    float x1 = HY4I_IN(LAT + 2 * i);
        \\    float x2 = HY4I_IN(LAT + 2 * i + 1);
        \\    dst[2 * i] = static_cast<bfloat16_t>(x1 * costheta - x2 * sintheta);
        \\    dst[2 * i + 1] = static_cast<bfloat16_t>(x1 * sintheta + x2 * costheta);
        \\  }
        \\}
        \\#undef HY4I_IN
        \\#undef HY4I_W
        \\#undef HY4_AXIS
        \\#undef HY4_POS
    ;
};

// ── hy4_index.zig ──
pub const index = struct {
    pub const score_source: [:0]const u8 = mrope ++
        \\const int L = q_shape[0];
        \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
        \\const int KPT = TG / IH, P = IHD + 1;
        \\const int W = NOPE + HALF;
        \\const int nb = keys_shape[0];
        \\const int n0 = int(threadgroup_position_in_grid.x) * KPT;
        \\const int kk = int(tid) / IH, h = int(tid) % IH, n = n0 + kk;
        \\const int max_seen = (meta[0] + L - 1) / meta[1];
        \\if (n0 >= max_seen) {
        \\  if (h == 0 && n < nb) {
        \\    for (int l = 0; l < L; ++l) scores[size_t(l) * nb + n] = -INFINITY;
        \\  }
        \\  return;
        \\}
        \\#ifdef SUSHI_METALLIB
        \\threadgroup float sm[5160];
        \\threadgroup float* qs = sm;
        \\threadgroup float* ks = sm + IH * P;
        \\#else
        \\threadgroup float qs[IH * P], ks[KPT * P];
        \\#endif
        \\threadgroup float inv_f[64];
        \\const bool use_inv = (HALF <= 64);
        \\if (use_inv && int(tid) < HALF) {
        \\  const float d = static_cast<float>(tid) / static_cast<float>(HALF);
        \\  inv_f[tid] = metal::exp2(-d * as_type<float>(BASE));
        \\}
        \\if (use_inv) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\for (int e = int(tid); e < KPT * W; e += TG) {
        \\  const int kki = e / W, ni = n0 + kki;
        \\  const uint j = uint(e % W);
        \\  threadgroup float* dst = ks + kki * P;
        \\  if (ni >= nb) continue;
        \\  const device float* row = keys + size_t(ni) * IHD;
        \\  if (j < uint(NOPE)) {
        \\    dst[j] = static_cast<float>(row[j]);
        \\    continue;
        \\  }
        \\  uint i = j - uint(NOPE);
        \\  float inv_freq = use_inv ? inv_f[i] : metal::exp2(-(static_cast<float>(i) / static_cast<float>(HALF)) * as_type<float>(BASE));
        \\  float Lpos = float(HY4_POS(int(as_type<float>(KSCALE)) * ni, i, meta[2], meta[3]));
        \\  float theta = Lpos * inv_freq;
        \\  float costheta = metal::fast::cos(theta);
        \\  float sintheta = metal::fast::sin(theta);
        \\  float x1 = static_cast<float>(row[NOPE + 2 * i]);
        \\  float x2 = static_cast<float>(row[NOPE + 2 * i + 1]);
        \\  float rx1 = x1 * costheta - x2 * sintheta;
        \\  float rx2 = x1 * sintheta + x2 * costheta;
        \\  dst[NOPE + 2 * i] = rx1;
        \\  dst[NOPE + 2 * i + 1] = rx2;
        \\}
        \\const threadgroup float* qh = qs + h * P;
        \\const threadgroup float* kr = ks + kk * P;
        \\const uint first = lane - uint(h);
        \\for (int l = 0; l < L; ++l) {
        \\  if (l > 0) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int e = int(tid); e < IH * W; e += TG) {
        \\    const int hh = e / W;
        \\    const uint j = uint(e % W);
        \\    const device float* row = q + (size_t(l) * IH + hh) * IHD;
        \\    threadgroup float* dst = qs + hh * P;
        \\    if (j < uint(NOPE)) {
        \\      dst[j] = row[j];
        \\      continue;
        \\    }
        \\    uint i = j - uint(NOPE);
        \\    float inv_freq = use_inv ? inv_f[i] : metal::exp2(-(static_cast<float>(i) / static_cast<float>(HALF)) * as_type<float>(BASE));
        \\    float Lpos = as_type<float>(QSCALE) * float(HY4_POS(meta[0] + l, i, meta[2], meta[3]));
        \\    float theta = Lpos * inv_freq;
        \\    float costheta = metal::fast::cos(theta);
        \\    float sintheta = metal::fast::sin(theta);
        \\    float x1 = static_cast<float>(row[NOPE + 2 * i]);
        \\    float x2 = static_cast<float>(row[NOPE + 2 * i + 1]);
        \\    float rx1 = x1 * costheta - x2 * sintheta;
        \\    float rx2 = x1 * sintheta + x2 * costheta;
        \\    dst[NOPE + 2 * i] = rx1;
        \\    dst[NOPE + 2 * i + 1] = rx2;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float dot = 0.0f;
        \\  for (int j = 0; j < IHD; ++j) {
        \\    const float kv = kr[j];
        \\    dot += qh[j] * kv;
        \\  }
        \\  float s = 0.0f;
        \\  for (int hh = 0; hh < IH; ++hh) {
        \\    const float dh = metal::simd_shuffle(dot, ushort(first + uint(hh)));
        \\    s += (float(w[l * IH + hh]) * wsc[0]) * metal::max(dh, 0.0f);
        \\  }
        \\  const int seen = (meta[0] + l) / meta[1];
        \\  if (h == 0 && n < nb) scores[size_t(l) * nb + n] = n < seen ? s : -INFINITY;
        \\}
        \\#undef HY4_AXIS
        \\#undef HY4_POS
    ;

    pub const pick_source: [:0]const u8 = "#pragma clang fp contract(off)\n" ++ sparse.TOPK_PRE ++
        \\const int l = threadgroup_position_in_grid.y, n = x_shape[1];
        \\const auto xr = x + size_t(l) * n;
        \\const int KW = kk[0] + 1, ratio = meta[1];
        \\const float own_group = metal::floor(static_cast<float>(meta[0] + l) / static_cast<float>(meta[1]));
        \\auto emit = [&](uint j, float g) {
        \\  groups[size_t(l) * KW + j] = g;
        \\  const uint width = uint(KW * ratio);
        \\  for (int r = 0; r < ratio; ++r) {
        \\    const uint at = j * uint(ratio) + uint(r);
        \\    bool ok = (g < own_group) || (static_cast<float>(KW - 1) <= static_cast<float>(j));
        \\    float base = g * static_cast<float>(ratio);
        \\    float p = base + static_cast<float>(r);
        \\    bool reads = (p <= static_cast<float>(meta[0] + l)) && ok;
        \\    float last = static_cast<float>(meta[2] - 1);
        \\    float clamped = metal::isnan(p) ? p : (p < last ? p : last);
        \\    rows[size_t(l) * width + at] = static_cast<uint>(clamped);
        \\    keep[size_t(l) * width + at] = reads;
        \\  }
        \\};
        \\#define ELEM(i) sushi_key(xr[i])
        \\#define EMIT(p, i) emit(uint(p), static_cast<float>(i))
        \\
    ++ sparse.TOPK_BODY ++
        \\if (tid == 0) emit(uint(KW - 1), own_group);
    ;

    pub const wide_score_source: [:0]const u8 =
        \\constexpr int QL = 8, KN = 32, BK = 16, TG = 256, BK4 = BK / 4;
        \\const int IH4 = IH / 4;
        \\const int l0 = int(threadgroup_position_in_grid.y) * QL;
        \\const int n0 = int(threadgroup_position_in_grid.x) * KN;
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const int L = q_shape[0], nb = keys_shape[0];
        \\const int l = l0 + int(sg);
        \\const int n = n0 + int(lane);
        \\const int max_l = metal::min(l0 + QL - 1, L - 1);
        \\const int max_seen = (meta[0] + max_l + 1) / meta[1];
        \\if (n0 >= max_seen) {
        \\  if (l < L && n < nb) scores[size_t(l) * nb + n] = -INFINITY;
        \\  return;
        \\}
        \\#ifdef SUSHI_METALLIB
        \\constexpr int IH_CAP = 32, IH4_CAP = 8;
        \\alignas(16) threadgroup float qs8[QL * BK * 8];
        \\alignas(16) threadgroup float qs16[QL * BK * 16];
        \\alignas(16) threadgroup float qs32[QL * BK * 32];
        \\threadgroup float* qs = (IH <= 8) ? qs8 : ((IH <= 16) ? qs16 : qs32);
        \\#else
        \\constexpr int IH_CAP = IH, IH4_CAP = IH / 4;
        \\alignas(16) threadgroup float qs[QL * BK * IH];
        \\#endif
        \\threadgroup float ks[BK * KN];
        \\float dots[IH_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; dots[h] = 0.0f; }
        \\for (int k0 = 0; k0 < IHD; k0 += BK) {
        \\  for (int e = int(tid); e < QL * IH * BK4; e += TG) {
        \\    const int d4 = e % BK4;
        \\    const int tmp = e / BK4;
        \\    const int h = tmp % IH;
        \\    const int ql = tmp / IH;
        \\    const int row = l0 + ql;
        \\    float4 v = float4(0.0f);
        \\    if (row < L) {
        \\      const device float* qp = q + (size_t(row) * IH + h) * IHD + k0 + d4 * 4;
        \\      v = float4(qp[0], qp[1], qp[2], qp[3]);
        \\    }
        \\    qs[(ql * BK + d4 * 4 + 0) * IH + h] = v.x;
        \\    qs[(ql * BK + d4 * 4 + 1) * IH + h] = v.y;
        \\    qs[(ql * BK + d4 * 4 + 2) * IH + h] = v.z;
        \\    qs[(ql * BK + d4 * 4 + 3) * IH + h] = v.w;
        \\  }
        \\  if (int(tid) < KN * BK4) {
        \\    const int kn = int(tid) / BK4;
        \\    const int d4 = int(tid) % BK4;
        \\    const int key_idx = n0 + kn;
        \\    float4 v = float4(0.0f);
        \\    if (key_idx < nb) {
        \\      const device float* kp = keys + size_t(key_idx) * IHD + k0 + d4 * 4;
        \\      v = float4(kp[0], kp[1], kp[2], kp[3]);
        \\    }
        \\    ks[(d4 * 4 + 0) * KN + kn] = v.x;
        \\    ks[(d4 * 4 + 1) * KN + kn] = v.y;
        \\    ks[(d4 * 4 + 2) * KN + kn] = v.z;
        \\    ks[(d4 * 4 + 3) * KN + kn] = v.w;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  const threadgroup float4* qrow4 = (const threadgroup float4*)(qs + int(sg) * BK * IH);
        \\  #pragma clang loop unroll(full)
        \\  for (int j = 0; j < BK; ++j) {
        \\    const float kv = ks[j * KN + lane];
        \\    #pragma clang loop unroll(full)
        \\    for (int h4 = 0; h4 < IH4_CAP; ++h4) {
        \\      if (h4 >= IH4) break;
        \\      const float4 qv = qrow4[j * IH4 + h4];
        \\      dots[h4 * 4 + 0] += qv.x * kv;
        \\      dots[h4 * 4 + 1] += qv.y * kv;
        \\      dots[h4 * 4 + 2] += qv.z * kv;
        \\      dots[h4 * 4 + 3] += qv.w * kv;
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\if (l < L && n < nb) {
        \\  const int seen = (meta[0] + l + 1) / meta[1];
        \\  if (n < seen) {
        \\    float s = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int h = 0; h < IH_CAP; ++h) {
        \\      if (h >= IH) break;
        \\      s += (float(w[size_t(l) * IH + h]) * wsc[0]) * metal::max(dots[h], 0.0f);
        \\    }
        \\    scores[size_t(l) * nb + n] = s;
        \\  } else {
        \\    scores[size_t(l) * nb + n] = -INFINITY;
        \\  }
        \\}
    ;

    pub const wide_score_sg_source: [:0]const u8 =
        \\constexpr int QL = 8, KN = 32, BK = 32;
        \\const int HH = IH / 8;
        \\const int l0 = int(threadgroup_position_in_grid.y) * QL;
        \\const int n0 = int(threadgroup_position_in_grid.x) * KN;
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const int L = q_shape[0], nb = keys_shape[0];
        \\const int l = l0 + int(sg);
        \\const int n = n0 + int(lane);
        \\const int max_l = metal::min(l0 + QL - 1, L - 1);
        \\const int max_seen = (meta[0] + max_l + 1) / meta[1];
        \\if (n0 >= max_seen) {
        \\  if (l < L && n < nb) scores[size_t(l) * nb + n] = -INFINITY;
        \\  return;
        \\}
        \\#ifdef SUSHI_METALLIB
        \\constexpr int HH_CAP = 2;
        \\#else
        \\constexpr int HH_CAP = HH;
        \\#endif
        \\alignas(16) threadgroup float sm8[QL * 8 * KN];
        \\threadgroup float* ks = sm8;
        \\threadgroup float* ds = sm8;
        \\simdgroup_float8x8 acc[HH_CAP][4];
        \\#pragma clang loop unroll(full)
        \\for (int hh = 0; hh < HH_CAP; ++hh) {
        \\  if (hh >= HH) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int nn = 0; nn < 4; ++nn) {
        \\    acc[hh][nn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\  }
        \\}
        \\const int kn = int(tid) / 8;
        \\const int c4 = int(tid) % 8;
        \\const int key_idx = n0 + kn;
        \\#pragma clang loop unroll(disable)
        \\for (int k0 = 0; k0 < IHD; k0 += BK) {
        \\  float4 v = float4(0.0f);
        \\  if (key_idx < nb) {
        \\    v = *(const device float4*)(keys + size_t(key_idx) * IHD + k0 + c4 * 4);
        \\  }
        \\  *(threadgroup float4*)(ks + kn * BK + c4 * 4) = v;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (l < L) {
        \\    const device float* qrow = q + size_t(l) * size_t(IH) * size_t(IHD) + k0;
        \\    #pragma clang loop unroll(disable)
        \\    for (int kk = 0; kk < BK; kk += 8) {
        \\      #pragma clang loop unroll(full)
        \\      for (int hh = 0; hh < HH_CAP; ++hh) {
        \\        if (hh >= HH) break;
        \\        simdgroup_float8x8 qa;
        \\        simdgroup_load(qa, qrow + size_t(hh * 8) * IHD + kk, IHD);
        \\        #pragma clang loop unroll(full)
        \\        for (int nn = 0; nn < 4; ++nn) {
        \\          simdgroup_float8x8 kb;
        \\          simdgroup_load(kb, ks + (nn * 8) * BK + kk, BK, ulong2(0, 0), true);
        \\          simdgroup_multiply_accumulate(acc[hh][nn], qa, kb, acc[hh][nn]);
        \\        }
        \\      }
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\if (l < L) {
        \\  threadgroup float* dsg = ds + int(sg) * (8 * KN);
        \\  const int seen = (meta[0] + l + 1) / meta[1];
        \\  const bool active = (n < nb) && (n < seen);
        \\  float s = 0.0f;
        \\  const float sc = wsc[0];
        \\  const device float* wl = w + size_t(l) * IH;
        \\  #pragma clang loop unroll(full)
        \\  for (int hh = 0; hh < HH_CAP; ++hh) {
        \\    if (hh >= HH) break;
        \\    #pragma clang loop unroll(full)
        \\    for (int nn = 0; nn < 4; ++nn) {
        \\      simdgroup_store(acc[hh][nn], dsg + nn * 8, KN);
        \\    }
        \\    simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    if (active) {
        \\      #pragma clang loop unroll(full)
        \\      for (int h = 0; h < 8; ++h) {
        \\        s += (wl[hh * 8 + h] * sc) * metal::max(dsg[h * KN + int(lane)], 0.0f);
        \\      }
        \\    }
        \\    simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\  if (n < nb) {
        \\    scores[size_t(l) * nb + n] = active ? s : -INFINITY;
        \\  }
        \\}
    ;

    pub const wide_nax_header: [:0]const u8 = metal_def.NAX_HEADER ++ "\n" ++
        \\template <int N, int KK, typename AT, typename BT>
        \\inline void hy4_idx_nax_mma_nt(thread float* c, thread const AT* a, thread const BT* b) {
        \\  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, N, KK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        \\  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        \\  auto ca = op.template get_left_input_cooperative_tensor<AT, BT, float>();
        \\  auto cb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
        \\  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < KK / 2; ++i) ca[i] = a[i];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < KK * N / 32; ++i) cb[i] = b[i];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < N / 2; ++i) cc[i] = c[i];
        \\  op.run(ca, cb, cc);
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < N / 2; ++i) c[i] = cc[i];
        \\}
        \\
    ;

    /// Apple M5 NAX wide prefill indexer scores (`IH=16`, 8 query rows × 64 keys per TG, 256 threads): double-buffered
    /// 10 KiB two-part BF16 (`kh` + `kl`) TG staging, two-part F32 NAX `Q @ K^T` (`ql·kh + qh·kl + qh·kh`, full f32
    /// exponent range and ~15-bit mantissa), and zero-TG-memory register head reduction via 3 `simd_shuffle_xor`s.
    pub const wide_score_nax_source: [:0]const u8 =
        \\using B4 = metal::vec<bfloat16_t, 4>;
        \\using F4 = metal::vec<float, 4>;
        \\constexpr int QL = 8, KN = 64, BK = 16, K_STR = BK + 4, IH = 16;
        \\const int l0 = int(threadgroup_position_in_grid.y) * QL;
        \\const int n0 = int(threadgroup_position_in_grid.x) * KN;
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int L = q_shape[0], nb = keys_shape[0];
        \\const int l = l0 + int(sg);
        \\const int max_l = metal::min(l0 + QL - 1, L - 1);
        \\const int max_seen = (meta[0] + max_l + 1) / meta[1];
        \\if (n0 >= max_seen) {
        \\  if (l < L) {
        \\    const int na = n0 + int(lane), nb2 = na + 32;
        \\    if (na < nb) scores[size_t(l) * size_t(nb) + size_t(na)] = -INFINITY;
        \\    if (nb2 < nb) scores[size_t(l) * size_t(nb) + size_t(nb2)] = -INFINITY;
        \\  }
        \\  return;
        \\}
        \\alignas(8) threadgroup bfloat16_t kh[2][KN * K_STR];
        \\alignas(8) threadgroup bfloat16_t kl[2][KN * K_STR];
        \\float acc[2][16];
        \\#pragma clang loop unroll(full)
        \\for (int nn = 0; nn < 2; ++nn)
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 16; ++i) acc[nn][i] = 0.0f;
        \\const int kn = int(tid) >> 2;
        \\const int c4 = (int(tid) & 3) * 4;
        \\const int key_idx = n0 + kn;
        \\const bool key_valid = (key_idx < nb);
        \\const device float* k_row = keys + size_t(key_valid ? key_idx : 0) * size_t(IHD) + size_t(c4);
        \\{
        \\  const F4 kv = key_valid ? *(const device F4*)k_row : F4(0.0f);
        \\  const B4 khi = B4(bfloat16_t(kv[0]), bfloat16_t(kv[1]), bfloat16_t(kv[2]), bfloat16_t(kv[3]));
        \\  const B4 klo = B4(
        \\    bfloat16_t(kv[0] - float(khi[0])), bfloat16_t(kv[1] - float(khi[1])),
        \\    bfloat16_t(kv[2] - float(khi[2])), bfloat16_t(kv[3] - float(khi[3]))
        \\  );
        \\  *(threadgroup B4*)(kh[0] + kn * K_STR + c4) = khi;
        \\  *(threadgroup B4*)(kl[0] + kn * K_STR + c4) = klo;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const int r0 = int(sushi_nax_r(lane, 0)), c0 = int(sushi_nax_c(lane, 0));
        \\const device float* q_l = (l < L) ? (q + size_t(l) * size_t(IH) * size_t(IHD)) : q;
        \\int buf = 0;
        \\for (int k0 = 0; k0 < IHD; k0 += BK, buf ^= 1) {
        \\  F4 nkv = F4(0.0f);
        \\  const bool has_next = (k0 + BK < IHD);
        \\  if (has_next && key_valid) nkv = *(const device F4*)(k_row + size_t(k0 + BK));
        \\  if (l < L) {
        \\    const F4 qa = *(const device F4*)(q_l + size_t(r0) * size_t(IHD) + size_t(k0 + c0));
        \\    const F4 qb = *(const device F4*)(q_l + size_t(r0 + 8) * size_t(IHD) + size_t(k0 + c0));
        \\    const bfloat16_t qh[8] = {
        \\      bfloat16_t(qa[0]), bfloat16_t(qa[1]), bfloat16_t(qa[2]), bfloat16_t(qa[3]),
        \\      bfloat16_t(qb[0]), bfloat16_t(qb[1]), bfloat16_t(qb[2]), bfloat16_t(qb[3])
        \\    };
        \\    const bfloat16_t ql[8] = {
        \\      bfloat16_t(qa[0] - float(qh[0])), bfloat16_t(qa[1] - float(qh[1])),
        \\      bfloat16_t(qa[2] - float(qh[2])), bfloat16_t(qa[3] - float(qh[3])),
        \\      bfloat16_t(qb[0] - float(qh[4])), bfloat16_t(qb[1] - float(qh[5])),
        \\      bfloat16_t(qb[2] - float(qh[6])), bfloat16_t(qb[3] - float(qh[7]))
        \\    };
        \\    const threadgroup bfloat16_t* kh_cur = kh[buf] + r0 * K_STR + c0;
        \\    const threadgroup bfloat16_t* kl_cur = kl[buf] + r0 * K_STR + c0;
        \\    #pragma clang loop unroll(full)
        \\    for (int nn = 0; nn < 2; ++nn) {
        \\      const int boff = nn * 32 * K_STR;
        \\      const B4 h0 = *(const threadgroup B4*)(kh_cur + boff + 0 * K_STR);
        \\      const B4 h1 = *(const threadgroup B4*)(kh_cur + boff + 8 * K_STR);
        \\      const B4 h2 = *(const threadgroup B4*)(kh_cur + boff + 16 * K_STR);
        \\      const B4 h3 = *(const threadgroup B4*)(kh_cur + boff + 24 * K_STR);
        \\      const bfloat16_t bh[16] = {
        \\        h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3],
        \\        h2[0], h2[1], h2[2], h2[3], h3[0], h3[1], h3[2], h3[3]
        \\      };
        \\      const B4 l0v = *(const threadgroup B4*)(kl_cur + boff + 0 * K_STR);
        \\      const B4 l1v = *(const threadgroup B4*)(kl_cur + boff + 8 * K_STR);
        \\      const B4 l2v = *(const threadgroup B4*)(kl_cur + boff + 16 * K_STR);
        \\      const B4 l3v = *(const threadgroup B4*)(kl_cur + boff + 24 * K_STR);
        \\      const bfloat16_t bl[16] = {
        \\        l0v[0], l0v[1], l0v[2], l0v[3], l1v[0], l1v[1], l1v[2], l1v[3],
        \\        l2v[0], l2v[1], l2v[2], l2v[3], l3v[0], l3v[1], l3v[2], l3v[3]
        \\      };
        \\      hy4_idx_nax_mma_nt<32, 16>(acc[nn], ql, bh);
        \\      hy4_idx_nax_mma_nt<32, 16>(acc[nn], qh, bl);
        \\      hy4_idx_nax_mma_nt<32, 16>(acc[nn], qh, bh);
        \\    }
        \\  }
        \\  if (has_next) {
        \\    const B4 nkhi = B4(bfloat16_t(nkv[0]), bfloat16_t(nkv[1]), bfloat16_t(nkv[2]), bfloat16_t(nkv[3]));
        \\    const B4 nklo = B4(
        \\      bfloat16_t(nkv[0] - float(nkhi[0])), bfloat16_t(nkv[1] - float(nkhi[1])),
        \\      bfloat16_t(nkv[2] - float(nkhi[2])), bfloat16_t(nkv[3] - float(nkhi[3]))
        \\    );
        \\    *(threadgroup B4*)(kh[buf ^ 1] + kn * K_STR + c4) = nkhi;
        \\    *(threadgroup B4*)(kl[buf ^ 1] + kn * K_STR + c4) = nklo;
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\}
        \\if (l < L) {
        \\  const int seen = (meta[0] + l + 1) / meta[1];
        \\  const float sc = wsc[0];
        \\  const device float* wl = w + size_t(l) * size_t(IH);
        \\  const float wh0 = wl[r0] * sc;
        \\  const float wh1 = wl[r0 + 8] * sc;
        \\  device float* dst = scores + size_t(l) * size_t(nb);
        \\  #pragma clang loop unroll(full)
        \\  for (int nn = 0; nn < 2; ++nn) {
        \\    #pragma clang loop unroll(full)
        \\    for (int ct = 0; ct < 2; ++ct) {
        \\      const int b = ct * 8;
        \\      F4 s = wh0 * metal::max(F4(acc[nn][b + 0], acc[nn][b + 1], acc[nn][b + 2], acc[nn][b + 3]), 0.0f)
        \\           + wh1 * metal::max(F4(acc[nn][b + 4], acc[nn][b + 5], acc[nn][b + 6], acc[nn][b + 7]), 0.0f);
        \\      s += metal::simd_shuffle_xor(s, ushort(2));
        \\      s += metal::simd_shuffle_xor(s, ushort(4));
        \\      s += metal::simd_shuffle_xor(s, ushort(16));
        \\      if (r0 == 0) {
        \\        const int col0 = n0 + nn * 32 + ct * 16 + c0;
        \\        #pragma clang loop unroll(full)
        \\        for (int e = 0; e < 4; ++e) {
        \\          const int col = col0 + e;
        \\          if (col < nb) dst[col] = (col < seen) ? s[e] : -INFINITY;
        \\        }
        \\      }
        \\    }
        \\  }
        \\}
    ;
};

// ── hy4_latent.zig ──
pub const latent = struct {
    pub const pack_sym_i8_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\const size_t gid = size_t(thread_position_in_grid.x);
        \\const size_t ng = size_t(x_shape[0]) * size_t(x_shape[1]) / size_t(G);
        \\if (gid >= ng) return;
        \\const size_t base = gid * size_t(G);
        \\auto finite_x = [&](size_t i) {
        \\#ifdef SUSHI_METALLIB
        \\  const float v = sushi_fc_ld(x, i, T_DT);
        \\#else
        \\  const float v = float(x[i]);
        \\#endif
        \\  return (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u ? v : 0.0f;
        \\};
        \\float amax = 0.0f;
        \\for (uint k = 0; k < uint(G); ++k)
        \\  amax = metal::max(amax, metal::fabs(finite_x(base + k)));
        \\const half stored = amax == 0.0f ? half(0) :
        \\    half(metal::clamp(amax * (1.0f / 127.0f), 0x1p-24f, 515.5f));
        \\scales[gid] = stored;
        \\const float sc = float(stored);
        \\const float inv_s = sc > 0.0f ? 1.0f / sc : 0.0f;
        \\for (uint k = 0; k < uint(G); ++k) {
        \\  const float v = finite_x(base + k);
        \\  const float a = metal::min(metal::fabs(v), 127.0f * sc);
        \\  const int lo = int(metal::min(a * inv_s, 126.0f));
        \\  const float mid = (float(lo) + 0.5f) * sc;
        \\  const int q = lo + int(a > mid || (a == mid && (lo & 1)));
        \\  codes[base + k] = as_type<uchar>(char(v < 0.0f ? -q : q));
        \\}
    ;

    /// Reads 4 consecutive `sym_i8` bytes (`uint32_t` word) times their group's `float16` scale into `float4`.
    pub const source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint col_w = thread_position_in_grid.x;
        \\uint out_row = thread_position_in_grid.y;
        \\uint src_row = GATHER ? uint(idx[size_t(out_row) * size_t(idx_strides[0])]) : out_row;
        \\const device uchar* row_c = codes + size_t(src_row) * size_t(codes_strides[0]) + size_t(col_w) * 4u;
        \\uint g = (col_w * 4u) / uint(GS);
        \\float s = float(scales[size_t(src_row) * size_t(scales_strides[0]) + size_t(g) * size_t(scales_strides[1])]);
        \\device float4* dst = reinterpret_cast<device float4*>(out + (size_t(out_row) * size_t(WORDS) + size_t(col_w)) * 4u);
        \\*dst = float4(
        \\  float(as_type<char>(row_c[0])) * s,
        \\  float(as_type<char>(row_c[1])) * s,
        \\  float(as_type<char>(row_c[2])) * s,
        \\  float(as_type<char>(row_c[3])) * s);
    ;

    /// Range read returning `bfloat16` (4 values per thread).
    pub const source_bf16: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint col_w = thread_position_in_grid.x;
        \\uint out_row = thread_position_in_grid.y;
        \\const device uchar* row_c = codes + size_t(out_row) * size_t(codes_strides[0]) + size_t(col_w) * 4u;
        \\uint g = (col_w * 4u) / uint(GS);
        \\float s = float(scales[size_t(out_row) * size_t(scales_strides[0]) + size_t(g) * size_t(scales_strides[1])]);
        \\device bfloat16_t* dst = out + (size_t(out_row) * size_t(WORDS) + size_t(col_w)) * 4u;
        \\dst[0] = static_cast<bfloat16_t>(float(as_type<char>(row_c[0])) * s);
        \\dst[1] = static_cast<bfloat16_t>(float(as_type<char>(row_c[1])) * s);
        \\dst[2] = static_cast<bfloat16_t>(float(as_type<char>(row_c[2])) * s);
        \\dst[3] = static_cast<bfloat16_t>(float(as_type<char>(row_c[3])) * s);
    ;

    /// Packs `c` [rows, GROUPS*16] BF16 via `sym_i8_gs16` and writes `(c_dst, s_dst, pe_dst)` in place.
    /// Each thread handles 4 consecutive values; 4 consecutive lanes (16 values) form one symmetric group.
    pub const append_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint tid = thread_position_in_grid.x;
        \\uint row = thread_position_in_grid.y;
        \\uint start_row = uint(meta[0]);
        \\uint ring_len = uint(meta[1]);
        \\uint dst_row = ring_len > 0u ? ((start_row + row) % ring_len) : (start_row + row);
        \\uint words = uint(GROUPS) * 4u;
        \\if (tid < words) {
        \\  float xv[4];
        \\  float amax = 0.0f;
        \\  size_t base = (size_t(row) * size_t(words) + size_t(tid)) * 4u;
        \\  for (uint k = 0; k < 4u; ++k) {
        \\    float v = float(c[base + k]);
        \\    v = (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u ? v : 0.0f;
        \\    xv[k] = v;
        \\    amax = metal::max(amax, metal::fabs(v));
        \\  }
        \\  amax = metal::max(amax, simd_shuffle_xor(amax, ushort(1)));
        \\  amax = metal::max(amax, simd_shuffle_xor(amax, ushort(2)));
        \\  const half stored = amax == 0.0f ? half(0) :
        \\      half(metal::clamp(amax * (1.0f / 127.0f), 0x1p-24f, 515.5f));
        \\  const uint g = tid >> 2;
        \\  if ((tid & 3u) == 0u) {
        \\    s_dst[size_t(dst_row) * size_t(GROUPS) + size_t(g)] = stored;
        \\  }
        \\  const float sc = float(stored);
        \\  const float inv_s = sc > 0.0f ? 1.0f / sc : 0.0f;
        \\  device uchar* dst_c = c_dst + size_t(dst_row) * size_t(words * 4u) + size_t(tid) * 4u;
        \\  for (uint k = 0; k < 4u; ++k) {
        \\    const float v = xv[k];
        \\    const float a = metal::min(metal::fabs(v), 127.0f * sc);
        \\    const int lo = int(metal::min(a * inv_s, 126.0f));
        \\    const float mid = (float(lo) + 0.5f) * sc;
        \\    const int q = lo + int(a > mid || (a == mid && (lo & 1)));
        \\    dst_c[k] = as_type<uchar>(char(v < 0.0f ? -q : q));
        \\  }
        \\}
        \\for (uint j = tid; j < uint(ROPE); j += uint(GROUPS * 4u)) {
        \\  pe_dst[size_t(dst_row) * size_t(ROPE) + size_t(j)] = k_pe[size_t(row) * size_t(ROPE) + size_t(j)];
        \\}
    ;

    /// Copies `rows` `sym_i8` rows `(c_codes, c_scales, k_pe)` between linear/ring stores in one launch.
    pub const copy_ring_source: [:0]const u8 =
        \\const uint col = thread_position_in_grid.x;
        \\const uint r = thread_position_in_grid.y;
        \\const uint s0 = uint(meta[0]), d0 = uint(meta[1]), s_ring = uint(meta[2]), d_ring = uint(meta[3]);
        \\const uint s_row = s_ring > 0u ? ((s0 + r) % s_ring) : (s0 + r);
        \\const uint d_row = d_ring > 0u ? ((d0 + r) % d_ring) : (d0 + r);
        \\if (col < uint(WIDTH)) {
        \\  c_dst[size_t(d_row) * size_t(WIDTH) + size_t(col)] = c_src[size_t(s_row) * size_t(WIDTH) + size_t(col)];
        \\}
        \\if (col < uint(GROUPS)) {
        \\  s_dst[size_t(d_row) * size_t(GROUPS) + size_t(col)] = s_src[size_t(s_row) * size_t(GROUPS) + size_t(col)];
        \\}
        \\if (col < uint(ROPE)) {
        \\  pe_dst[size_t(d_row) * size_t(ROPE) + size_t(col)] = pe_src[size_t(s_row) * size_t(ROPE) + size_t(col)];
        \\}
    ;

    /// Builds all `rows` (`2..append_rows_max`) causal ring-order windows `[rows, win, width]` f32 and
    /// `[rows, win, rope]` bf16 in one launch from the post-update `sym_i8` ring plus `rows - 1` saved rows.
    pub const ring_windows_source: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\uint col_w = thread_position_in_grid.x;
        \\uint s = thread_position_in_grid.y;
        \\uint r = thread_position_in_grid.z;
        \\uint p0_mod = uint(meta[0]);
        \\uint w_len = uint(meta[1]);
        \\uint d = (s + w_len - p0_mod) % w_len;
        \\bool use_saved = (d >= 1u) && (d < uint(ROWS)) && (r < d);
        \\float4 cv;
        \\if (use_saved) {
        \\  const device float4* src = reinterpret_cast<const device float4*>(saved_c + size_t(d - 1u) * size_t(saved_c_strides[0]) + size_t(col_w) * 4u);
        \\  cv = *src;
        \\} else {
        \\  const device uchar* row_c = codes + size_t(s) * size_t(codes_strides[0]) + size_t(col_w) * 4u;
        \\  uint g = (col_w * 4u) / uint(GS);
        \\  float sc = float(scales[size_t(s) * size_t(scales_strides[0]) + size_t(g) * size_t(scales_strides[1])]);
        \\  cv = float4(
        \\    float(as_type<char>(row_c[0])) * sc,
        \\    float(as_type<char>(row_c[1])) * sc,
        \\    float(as_type<char>(row_c[2])) * sc,
        \\    float(as_type<char>(row_c[3])) * sc);
        \\}
        \\device float4* cdst = reinterpret_cast<device float4*>(c_out + ((size_t(r) * size_t(w_len) + size_t(s)) * size_t(WORDS) + size_t(col_w)) * 4u);
        \\*cdst = cv;
        \\for (uint j = col_w; j < uint(ROPE); j += uint(WORDS)) {
        \\  bfloat16_t pv = use_saved
        \\      ? saved_pe[size_t(d - 1u) * size_t(saved_pe_strides[0]) + size_t(j) * size_t(saved_pe_strides[1])]
        \\      : k_pe[size_t(s) * size_t(k_pe_strides[0]) + size_t(j) * size_t(k_pe_strides[1])];
        \\  pe_out[(size_t(r) * size_t(w_len) + size_t(s)) * size_t(ROPE) + size_t(j)] = pv;
        \\}
    ;
};

// ── hy4_route.zig ──
pub const route = struct {
    const bar = "threadgroup_barrier(mem_flags::mem_threadgroup);\n";

    /// The simdgroup helpers: ascending bitonic sort of 32 keys, the merge of a 32-lane bitonic sequence, and the 16 best of
    /// four sorted lists of 16 (`lists`, one after another), left in lanes 0 to 15 ascending. Every shuffle runs on all 32
    /// lanes: a lane a shuffle reads must be active.
    pub const header = metal_keys.HEADER ++
        \\inline ulong sg_shuffle(ulong v, ushort l) {
        \\  return (ulong(metal::simd_shuffle(uint(v >> 32), l)) << 32) | ulong(metal::simd_shuffle(uint(v), l));
        \\}
        \\inline ulong sg_xor(ulong v, ushort j) {
        \\  return (ulong(metal::simd_shuffle_xor(uint(v >> 32), j)) << 32) | ulong(metal::simd_shuffle_xor(uint(v), j));
        \\}
        \\inline ulong sg_sort32(ulong key, uint lane) {
        \\  #pragma clang loop unroll(full)
        \\  for (uint k = 2; k <= 32; k <<= 1) {
        \\    #pragma clang loop unroll(full)
        \\    for (uint j = k >> 1; j > 0; j >>= 1) {
        \\      ulong other = sg_xor(key, ushort(j));
        \\      key = (((lane & j) == 0) == ((lane & k) == 0)) ? metal::min(key, other) : metal::max(key, other);
        \\    }
        \\  }
        \\  return key;
        \\}
        \\inline ulong sg_merge32(ulong key, uint lane) {
        \\  #pragma clang loop unroll(full)
        \\  for (uint j = 16; j > 0; j >>= 1) {
        \\    ulong other = sg_xor(key, ushort(j));
        \\    key = ((lane & j) == 0) ? metal::min(key, other) : metal::max(key, other);
        \\  }
        \\  return key;
        \\}
        \\__attribute__((always_inline)) inline ulong sg_best16_of4(threadgroup const ulong* lists, uint lane) {
        \\  ulong a = sg_merge32(lane < 16 ? lists[lane] : lists[16 + (31 - lane)], lane);
        \\  ulong b = sg_merge32(lane < 16 ? lists[32 + lane] : lists[48 + (31 - lane)], lane);
        \\  ulong b_rev = sg_shuffle(b, ushort(31 - lane));
        \\  return sg_merge32(lane < 16 ? a : b_rev, lane);
        \\}
    ;

    const head =
        \\#pragma clang fp contract(off)
        \\uint i = thread_position_in_threadgroup.x;
        \\uint row = threadgroup_position_in_grid.y;
        \\uint lane = i & 31;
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
        \\const bool has_mult = (bias_shape[0] == 2 * E);
        \\if (i < uint(E)) {
        \\  float x = logits[size_t(row) * E + i];
        \\  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        \\  float s = (x < 0) ? y : 1 - y;
        \\  sc[i] = s;
        \\  float b = static_cast<float>(bias[i]);
        \\  float biased = has_mult ? metal::fma(s, static_cast<float>(bias[E + i]), b) : (s + b);
        \\  float a = -biased;
        \\  uint hi = sushi_float_key_nan_high(a);
        \\  key = (ulong(hi) << 32) | ulong(i);
        \\}
        \\if (FAST) {
        \\
    ;

    /// The selection path's phases; a barrier joins each to the next and none sits inside one.
    const fast_phases = [_][]const u8{
        \\key = sg_sort32(key, lane);
        \\if (lane < 16) cand[(i >> 5) * 16 + lane] = key;
        \\
        ,
        \\if ((i >> 5) < 4) {
        \\  ulong best = sg_best16_of4(cand + (i >> 5) * 64, lane);
        \\  if (lane < 16) cand2[(i >> 5) * 16 + lane] = best;
        \\}
        \\
        ,
        \\if ((i >> 5) == 0) {
        \\  uint e = uint(sg_best16_of4(cand2, lane));
        \\  float t = 0;
        \\  for (int r = 0; r < K; ++r) t = sc[metal::simd_shuffle(e, ushort(r))] + t;
        \\  float tot = t + 1e-20f;
        \\  if (lane < uint(K)) {
        \\    size_t out_i = size_t(row) * K + lane;
        \\    picks[out_i] = e;
        \\    float q = sc[e] / tot;
        \\    weights[out_i] = q * as_type<float>(SCALE);
        \\    if (MAP) slots[out_i] = static_cast<uint>(map[e]);
        \\  }
        \\}
        \\
    };

    /// The barriers of the selection path: one between each pair of phases.
    pub const fast_barriers: u32 = fast_phases.len - 1;

    const fast_body = blk: {
        var out: []const u8 = "";
        for (fast_phases, 0..) |ph, n| {
            if (std.mem.indexOf(u8, ph, "threadgroup_barrier") != null) @compileError("a selection phase holds a barrier");
            out = out ++ (if (n > 0) bar else "") ++ ph;
        }
        break :blk out;
    };

    const full_sort =
        \\} else {
        \\for (uint k = 2; k <= uint(N); k <<= 1) {
        \\  for (uint j = k >> 1; j > 0; j >>= 1) {
        \\    ulong other;
        \\    if (j < 32) {
        \\      other = sg_xor(key, ushort(j));
        \\    } else {
        \\      keys[i] = key;
        \\      threadgroup_barrier(mem_flags::mem_threadgroup);
        \\      other = keys[i ^ j];
        \\      threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    }
        \\    bool low = (i & j) == 0;
        \\    bool up = (i & k) == 0;
        \\    key = (low == up) ? metal::min(key, other) : metal::max(key, other);
        \\  }
        \\}
        \\if (i < uint(K)) picked_id[i] = uint(key);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (i == 0) {
        \\  float t = 0;
        \\  for (int r = 0; r < K; ++r) t = sc[picked_id[r]] + t;
        \\  total[0] = t + 1e-20f;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (i < uint(K)) {
        \\  uint e = picked_id[i];
        \\  size_t out_i = size_t(row) * K + i;
        \\  picks[out_i] = e;
        \\  float q = sc[e] / total[0];
        \\  weights[out_i] = q * as_type<float>(SCALE);
        \\  if (MAP) slots[out_i] = static_cast<uint>(map[e]);
        \\}
        \\}
        \\
    ;

    pub const source: [:0]const u8 = head ++ fast_body ++ full_sort;
};
