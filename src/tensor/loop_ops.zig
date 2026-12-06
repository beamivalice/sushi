//! Arch-neutral Sushi Cooler recurrent-depth loop ops:
//! - Fused mixed-precision LoRA (`loraDown`, `loraDownStream`, `loraUpAdd`, `loraUpAddInto`,
//!   `loraAdd`, `loraAddInto`, `loraUpAddRowMajor`, `loraAddRowMajor`, `loraUpPairSwiglu`,
//!   `loraUpPairSwigluStacked`, `loraUpAddRmsNorm`, `loraUpAddExpand`, `loraAddExpand`,
//!   `loraUpAddRope`, `loraUpAddRopeInto`) with
//!   zero `astype(x -> f32)`, zero hot-path transposes, and optional 0-B in-place writes over `base`.
//! - Fused workspace entry (`entryNormConcat` -> `loraDownStream` -> `entryUpMix`/`entryUpMixInto`,
//!   `entryApply`/`entryApplyInto`): single-pass vectorized RMS + `stats`, zero `delta` DRAM buffer,
//!   zero RMS recomputation, optional direct-destination writes with zero intermediate output allocation.
//! - Fused cross-pass mix (`rmsNormOnePlus` -> `loraDownStream` -> `cross_up_mix`, `crossMix`,
//!   `crossMixInto`): 3 dispatches, 0 transposes/copies, optional 0-B in-place write over `h_cur`.
//! - Single-pass vectorized masked `loopCdHidden`/`loopCdHiddenInto` and `loopCdHiddenMode`/`loopCdHiddenModeInto`
//!   with host short-circuit and optional direct-destination writes.
//! Every custom kernel resolves strictly to 10 precompiled `fc_dtype` functions in `sushi.metallib`
//! with zero runtime Metal compilation and bit-exact `L = 1..32` joined-row parity vs solo `L = 1`.

const std = @import("std");
const types = @import("types.zig");
const error_latch = @import("error_latch.zig");
const route = @import("route.zig");
const metal_def = @import("../metal_def.zig");
const core = @import("core.zig");

pub const A = types.Array;
pub const S = types.Stream;

const Def = metal_def.Def;

/// Row counts at or below this threshold take the 1-row-per-tile decode/verify arm (`TILE_M = 1`),
/// maximizing threadgroup occupancy while keeping adapter weights SLC-resident. Wide prefill (`L > 32`)
/// uses Cooler's NAX `matmul` (or `TILE_M = 4` fallback), preserving exact per-row K-reduction order.
pub const joined_rows_cap: usize = 32;

pub const Round = enum { trainer, sushi };

pub const SHatMode = enum {
    /// `s_hat = ns * (rms(anchor) / rms(ns))` (re-normalizes `ns` to match `anchor`'s RMS).
    rms_match,
    /// `s_hat = ns * rms(anchor)` (scales normalized state directly by `anchor`'s RMS).
    mul_ref_rms,
};

pub const CdRmsMode = enum {
    /// RMS computed independently per `(row, stream)` over `dim` (`[L, hc, dim]`).
    per_stream,
    /// RMS computed once per `row` over all `hc * dim` elements (`[L, hc * dim]`).
    global,
};

/// Pre-prepared workspace entry weights: `gs`, `gm`, and optional `norm_s_w`/`norm_a_w` MUST be
/// `.float32` (converted once at load; zero per-call `astype`). `a_t` is pre-transposed
/// `[r, 2*D]` or `[hc, r, 2*D]`; `b` is `[r, D]` or `[hc, r, D]`.
pub const EntryBuffers = struct {
    gs: A,
    gm: A,
    a_t: A,
    b: A,
    /// Optional zero-centered RMSNorm weights (`1 + w`), `.float32`, `[dim]` or `[hc, dim]`.
    norm_s_w: ?A = null,
    norm_a_w: ?A = null,
    s_hat_mode: SHatMode = .rms_match,
    /// When true, `gs` already holds pre-baked `tanh(gs)` and `tanh` is skipped.
    gs_is_tanh: bool = false,
    /// When true (`v4` RMS-matched delta), scales `delta = mid @ b` to match `rms(anchor)` per stream.
    delta_rms_match: bool = false,
    eps: f32 = 1e-6,
};

/// Result of `entryNormConcat`: normalized concatenated input `cat: [L, hc, 2*D]` and
/// precomputed per-stream `stats: [L, hc, 3]` (`[rms_s, rms_a, s_scale]` in `.float32`).
pub const EntryNormResult = struct {
    cat: A,
    stats: A,

    pub fn deinit(self: EntryNormResult) void {
        _ = route.mlx_array_free(self.cat);
        _ = route.mlx_array_free(self.stats);
    }
};

/// Pre-prepared cross-pass residual mixer weights: `one_plus_dk`, `gamma`, and optional `norm_w`
/// MUST be `.float32` (converted once at load). `a_t` is `[r, D]` or `[hc, r, D]`;
/// `b` is `[r, D]` or `[hc, r, D]`.
pub const CrossMixBuffers = struct {
    a_t: A,
    b: A,
    one_plus_dk: A,
    gamma: A,
    /// Optional zero-centered RMSNorm weight (`1 + w`), `.float32`, `[dim]` or `[hc, dim]`.
    norm_w: ?A = null,
    /// When true (`v4` RMS-matched delta), scales `delta = mid @ b` to match `rms(h_cur)` per stream.
    delta_rms_match: bool = false,
    eps: f32 = 1e-6,
};

/// Optional modifiers for direct `crossUpMixWith` / `crossUpMixIntoWith` calls.
pub const CrossUpOpts = struct {
    /// When true (`v4` RMS-matched delta), scales `delta = mid @ b` to match `rms(h_cur)` per stream.
    delta_rms_match: bool = false,
    eps: f32 = 1e-6,
};

/// Pre-prepared low-rank adapter pair: `a_t` is pre-transposed `[r, K]` (2D) or `[G, r, K]`
/// (grouped 3D); `b` is `[r, N]` or `[G, r, N]`. Use `prepareLoraAT` at load time.
pub const LoraPair = struct {
    a_t: A,
    b: A,
    scale: f32 = 1.0,
    round: Round = .sushi,
    /// Optional explicit output dtype override (defaults to `dtype(base)`).
    out_dtype: ?types.DType = null,
    /// When true, `b` is known all-zero and `loraAdd` returns `base` unchanged.
    zero: bool = false,
};

/// Hyper-connection stream expand buffers (`x: [L, hc, N]`, `post: [L, hc]` f32, `comb: [L, hc, hc]` f32).
pub const HcExpand = struct {
    x: A,
    post: A,
    comb: A,
};

/// Maximum hyper-connection stream count supported by `loraUpAddExpand` / `loraAddExpand`.
pub const expand_max_hc: usize = 8;

/// Maximum hidden width served by the single-dispatch register-cached `loraUpAddRmsNorm` kernel.
pub const rmsnorm_fast_max_n: usize = 8192;

// ── Precompiled Metal kernel sources (registered in src/tensor/metallib_shared.zig) ──

/// Shared `fc_dtype` typed scalar/vec4 load/store/copy/round helpers and 1-barrier 256-thread
/// threadgroup reductions (all dtype branches dead-code-eliminated per PSO via Metal FCs).
pub const LOOP_HEADER =
    \\inline float sushi_loop_ld(const device uint8_t* p, size_t idx, int dt) {
    \\  if (dt == SUSHI_DT_BF16) return float(reinterpret_cast<const device bfloat16_t*>(p)[idx]);
    \\  if (dt == SUSHI_DT_F16) return float(reinterpret_cast<const device float16_t*>(p)[idx]);
    \\  return reinterpret_cast<const device float*>(p)[idx];
    \\}
    \\inline void sushi_loop_st(device uint8_t* p, size_t idx, float v, int dt) {
    \\  if (dt == SUSHI_DT_BF16) reinterpret_cast<device bfloat16_t*>(p)[idx] = bfloat16_t(v);
    \\  else if (dt == SUSHI_DT_F16) reinterpret_cast<device float16_t*>(p)[idx] = float16_t(v);
    \\  else reinterpret_cast<device float*>(p)[idx] = v;
    \\}
    \\inline void sushi_loop_cp(device uint8_t* dst, const device uint8_t* src, size_t idx, int dt) {
    \\  if (dt == SUSHI_DT_BF16 || dt == SUSHI_DT_F16) {
    \\    reinterpret_cast<device uint16_t*>(dst)[idx] = reinterpret_cast<const device uint16_t*>(src)[idx];
    \\  } else {
    \\    reinterpret_cast<device uint32_t*>(dst)[idx] = reinterpret_cast<const device uint32_t*>(src)[idx];
    \\  }
    \\}
    \\inline void sushi_loop_cp2(device uint8_t* dst, size_t dst_idx, const device uint8_t* src, size_t src_idx, int dt) {
    \\  if (dt == SUSHI_DT_BF16 || dt == SUSHI_DT_F16) {
    \\    reinterpret_cast<device uint16_t*>(dst)[dst_idx] = reinterpret_cast<const device uint16_t*>(src)[src_idx];
    \\  } else {
    \\    reinterpret_cast<device uint32_t*>(dst)[dst_idx] = reinterpret_cast<const device uint32_t*>(src)[src_idx];
    \\  }
    \\}
    \\inline float sushi_loop_round(float v, int dt) {
    \\  if (dt == SUSHI_DT_BF16) return float(bfloat16_t(v));
    \\  if (dt == SUSHI_DT_F16) return float(float16_t(v));
    \\  return v;
    \\}
    \\inline float sushi_loop_add_round(float base_v, float dv, int base_dt, int round_dt, bool is_sushi) {
    \\  if (dv == 0.0f && base_dt == round_dt) return base_v;
    \\  if (is_sushi) {
    \\    return sushi_loop_round(sushi_loop_round(base_v, round_dt) + sushi_loop_round(dv, round_dt), round_dt);
    \\  }
    \\  return sushi_loop_round(base_v + dv, round_dt);
    \\}
    \\inline float sushi_loop_sigmoid_f32(float x) {
    \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    \\  return (x < 0.0f) ? y : (1.0f - y);
    \\}
    \\inline float4 sushi_loop_ld4(const device uint8_t* p, size_t idx, int dt) {
    \\  if (dt == SUSHI_DT_BF16) {
    \\    const metal::vec<bfloat16_t, 4> v = *(const device metal::vec<bfloat16_t, 4>*)(reinterpret_cast<const device bfloat16_t*>(p) + idx);
    \\    return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
    \\  }
    \\  if (dt == SUSHI_DT_F16) return float4(*(const device half4*)(reinterpret_cast<const device half*>(p) + idx));
    \\  return *(const device float4*)(reinterpret_cast<const device float*>(p) + idx);
    \\}
    \\inline void sushi_loop_st4(device uint8_t* p, size_t idx, float4 v, int dt) {
    \\  if (dt == SUSHI_DT_BF16) {
    \\    *(device metal::vec<bfloat16_t, 4>*)(reinterpret_cast<device bfloat16_t*>(p) + idx) = metal::vec<bfloat16_t, 4>(bfloat16_t(v.x), bfloat16_t(v.y), bfloat16_t(v.z), bfloat16_t(v.w));
    \\  } else if (dt == SUSHI_DT_F16) {
    \\    *(device half4*)(reinterpret_cast<device half*>(p) + idx) = half4(v);
    \\  } else {
    \\    *(device float4*)(reinterpret_cast<device float*>(p) + idx) = v;
    \\  }
    \\}
    \\inline void sushi_loop_cp4(device uint8_t* dst, const device uint8_t* src, size_t idx, int dt) {
    \\  if (dt == SUSHI_DT_BF16 || dt == SUSHI_DT_F16) {
    \\    *(device ushort4*)(reinterpret_cast<device uint16_t*>(dst) + idx) = *(const device ushort4*)(reinterpret_cast<const device uint16_t*>(src) + idx);
    \\  } else {
    \\    *(device uint4*)(reinterpret_cast<device uint32_t*>(dst) + idx) = *(const device uint4*)(reinterpret_cast<const device uint32_t*>(src) + idx);
    \\  }
    \\}
    \\inline float2 sushi_loop_tg_sum2(float2 partial, uint lane, uint sg, threadgroup float2* scratch) {
    \\  const float2 s = float2(metal::simd_sum(partial.x), metal::simd_sum(partial.y));
    \\  if (lane == 0u) scratch[sg] = s;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float2 tot = float2(0.0f);
    \\  for (uint i = 0u; i < 8u; ++i) tot += scratch[i];
    \\  return tot;
    \\}
    \\inline float sushi_loop_tg_sum1(float partial, uint lane, uint sg, threadgroup float* scratch) {
    \\  const float s = metal::simd_sum(partial);
    \\  if (lane == 0u) scratch[sg] = s;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float tot = 0.0f;
    \\  for (uint i = 0u; i < 8u; ++i) tot += scratch[i];
    \\  return tot;
    \\}
    \\inline float sushi_loop_ld_coh(const device uint8_t* p, size_t idx, int dt) {
    \\#if __METAL_VERSION__ >= 320
    \\  if (dt == SUSHI_DT_BF16) return float(((const device coherent(device) bfloat16_t*)p)[idx]);
    \\  if (dt == SUSHI_DT_F16) return float(((const device coherent(device) float16_t*)p)[idx]);
    \\  return ((const device coherent(device) float*)p)[idx];
    \\#else
    \\#error "sushi_loop_ld_coh requires Metal 3.2+ coherent(device)"
    \\#endif
    \\}
    \\inline void sushi_loop_st_coh(device uint8_t* p, size_t idx, float v, int dt) {
    \\#if __METAL_VERSION__ >= 320
    \\  if (dt == SUSHI_DT_BF16) ((device coherent(device) bfloat16_t*)p)[idx] = bfloat16_t(v);
    \\  else if (dt == SUSHI_DT_F16) ((device coherent(device) float16_t*)p)[idx] = float16_t(v);
    \\  else ((device coherent(device) float*)p)[idx] = v;
    \\#else
    \\#error "sushi_loop_st_coh requires Metal 3.2+ coherent(device)"
    \\#endif
    \\}
;

/// Kernel 1: Unified single-output fused loop kernel (`OP`: 0 = lora_up_add, 1 = entry_up_mix,
/// 2 = cross_up_mix, 3 = lora_down, 4 = rms_one_plus, 5 = cd_hidden). Specialized per PSO via
/// `OP`, `LAYOUT`, `GROUPED_W`, `TILE_M`, `T`, `WT`, `OT`, `FT` (`fc_int`/`fc_bool`/`fc_dtype`)
/// so every PSO compiles to exact zero-branch machine code while keeping `sushi.metallib` tiny.
pub const LOOP_PROJ_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\if (OP == 4 || OP == 5) {
    \\  const uint lane = thread_index_in_simdgroup;
    \\  const uint sg = simdgroup_index_in_threadgroup;
    \\  const uint h = threadgroup_position_in_grid.y;
    \\  const uint r = threadgroup_position_in_grid.z;
    \\  const int S = base_shape[1], W = base_shape[2];
    \\  const size_t idx0 = (size_t(r) * size_t(S) + size_t(h)) * size_t(W);
    \\  const bool fast = (W <= 8192) && ((W & 3) == 0);
    \\  threadgroup float tg1[8];
    \\  threadgroup float2 tg2[8];
    \\  float4 reg[8];
    \\  if (OP == 4) {
    \\    const uint norm_mode = uint(flags) & 3u;
    \\    float ss = 0.0f;
    \\    if (fast) {
    \\      int chunk = 0;
    \\      for (int d = int(tid) * 4; d < W; d += 1024, ++chunk) {
    \\        const float4 v = sushi_loop_ld4(base, idx0 + size_t(d), T_DT);
    \\        reg[chunk] = v;
    \\        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    \\      }
    \\    } else {
    \\      for (int d = int(tid); d < W; d += 256) {
    \\        const float v = sushi_loop_ld(base, idx0 + size_t(d), T_DT);
    \\        ss += v * v;
    \\      }
    \\    }
    \\    const float rms = metal::precise::sqrt(sushi_loop_tg_sum1(ss, lane, sg, tg1) / float(W) + eps_s);
    \\    if (fast) {
    \\      int c2 = 0;
    \\      for (int d = int(tid) * 4; d < W; d += 1024, ++c2) {
    \\        float4 v = reg[c2] / rms;
    \\        if (norm_mode != 0u) {
    \\          const size_t wi = (norm_mode == 2u ? size_t(h) * size_t(W) : 0u) + size_t(d);
    \\          v *= (float4(1.0f) + *(const device float4*)(reinterpret_cast<const device float*>(p0) + wi));
    \\        }
    \\        sushi_loop_st4(out, idx0 + size_t(d), v, OT_DT);
    \\      }
    \\    } else {
    \\      for (int d = int(tid); d < W; d += 256) {
    \\        float v = sushi_loop_ld(base, idx0 + size_t(d), T_DT) / rms;
    \\        if (norm_mode != 0u) v *= (1.0f + reinterpret_cast<const device float*>(p0)[(norm_mode == 2u ? size_t(h) * size_t(W) : 0u) + size_t(d)]);
    \\        sushi_loop_st(out, idx0 + size_t(d), v, OT_DT);
    \\      }
    \\    }
    \\  } else {
    \\    const uint mask = as_type<uint>(flags);
    \\    const float omega = scale;
    \\    const bool apply = (omega != 0.0f) && (mask == 0xFFFFFFFFu || (r < 32u && (((mask >> r) & 1u) != 0u)));
    \\    if (!apply) {
    \\      if ((W & 3) == 0) {
    \\        for (int d = int(tid) * 4; d < W; d += 1024) sushi_loop_cp4(out, base, idx0 + size_t(d), T_DT);
    \\      } else {
    \\        for (int d = int(tid); d < W; d += 256) sushi_loop_cp(out, base, idx0 + size_t(d), T_DT);
    \\      }
    \\      return;
    \\    }
    \\    float2 ss = float2(0.0f);
    \\    if (fast) {
    \\      int chunk = 0;
    \\      for (int d = int(tid) * 4; d < W; d += 1024, ++chunk) {
    \\        const float4 ff = sushi_loop_ld4(base, idx0 + size_t(d), T_DT);
    \\        const float4 rf = sushi_loop_ld4(aux, idx0 + size_t(d), T_DT);
    \\        const float4 hv = ff + omega * (ff - rf);
    \\        reg[chunk] = hv;
    \\        ss.x += ff.x * ff.x + ff.y * ff.y + ff.z * ff.z + ff.w * ff.w;
    \\        ss.y += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    \\      }
    \\    } else {
    \\      for (int d = int(tid); d < W; d += 256) {
    \\        const float ff = sushi_loop_ld(base, idx0 + size_t(d), T_DT);
    \\        const float rf = sushi_loop_ld(aux, idx0 + size_t(d), T_DT);
    \\        const float hv = ff + omega * (ff - rf);
    \\        ss.x += ff * ff;
    \\        ss.y += hv * hv;
    \\      }
    \\    }
    \\    const float2 tot = sushi_loop_tg_sum2(ss, lane, sg, tg2);
    \\    const float ratio = metal::precise::sqrt(tot.x / float(W) + eps_s) / metal::precise::sqrt(tot.y / float(W) + eps_s);
    \\    if (fast) {
    \\      int c2 = 0;
    \\      for (int d = int(tid) * 4; d < W; d += 1024, ++c2) sushi_loop_st4(out, idx0 + size_t(d), reg[c2] * ratio, OT_DT);
    \\    } else {
    \\      for (int d = int(tid); d < W; d += 256) {
    \\        const float ff = sushi_loop_ld(base, idx0 + size_t(d), T_DT);
    \\        const float rf = sushi_loop_ld(aux, idx0 + size_t(d), T_DT);
    \\        sushi_loop_st(out, idx0 + size_t(d), (ff + omega * (ff - rf)) * ratio, OT_DT);
    \\      }
    \\    }
    \\  }
    \\  return;
    \\}
    \\if (OP == 3) {
    \\  const uint lane = thread_index_in_simdgroup;
    \\  const uint sg = simdgroup_index_in_threadgroup;
    \\  const int rk = int(threadgroup_position_in_grid.x) * 4 + int(sg);
    \\  const int g = int(threadgroup_position_in_grid.y);
    \\  const int r0 = int(threadgroup_position_in_grid.z) * TILE_M;
    \\  const int L = (LAYOUT == 2) ? base_shape[1] : base_shape[0];
    \\  const int G = (LAYOUT == 0) ? 1 : ((LAYOUT == 1) ? base_shape[1] : base_shape[0]);
    \\  const int K = (LAYOUT == 0) ? base_shape[1] : base_shape[2];
    \\  const int R = GROUPED_W ? b_shape[1] : b_shape[0];
    \\  if (rk >= R || r0 >= L) return;
    \\  const int m_act = metal::min(TILE_M, L - r0);
    \\  const size_t a_off = (GROUPED_W ? (size_t(g) * size_t(R) + size_t(rk)) : size_t(rk)) * size_t(K);
    \\  size_t x_off[4], o_off[4];
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const size_t ri = (LAYOUT == 0) ? size_t(r0 + m)
    \\                    : ((LAYOUT == 1) ? (size_t(r0 + m) * size_t(G) + size_t(g))
    \\                                     : (size_t(g) * size_t(L) + size_t(r0 + m)));
    \\    x_off[m] = ri * size_t(K);
    \\    o_off[m] = ri * size_t(R) + size_t(rk);
    \\  }
    \\  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\  if ((K & 3) == 0) {
    \\    for (int k = int(lane) * 4; k < K; k += 128) {
    \\      const float4 av = sushi_loop_ld4(b, a_off + size_t(k), WT_DT);
    \\      for (int m = 0; m < m_act; ++m) {
    \\        const float4 xv = sushi_loop_ld4(base, x_off[m] + size_t(k), T_DT);
    \\        acc[m] += xv.x * av.x + xv.y * av.y + xv.z * av.z + xv.w * av.w;
    \\      }
    \\    }
    \\  } else {
    \\    for (int k = int(lane); k < K; k += 32) {
    \\      const float av = sushi_loop_ld(b, a_off + size_t(k), WT_DT);
    \\      for (int m = 0; m < m_act; ++m) acc[m] += sushi_loop_ld(base, x_off[m] + size_t(k), T_DT) * av;
    \\    }
    \\  }
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const float tot = metal::simd_sum(acc[m]);
    \\    if (lane == 0u) reinterpret_cast<device float*>(out)[o_off[m]] = tot;
    \\  }
    \\  return;
    \\}
    \\const int n = int(threadgroup_position_in_grid.x) * 128 + int(tid);
    \\const int g = int(threadgroup_position_in_grid.y);
    \\const int r0 = int(threadgroup_position_in_grid.z) * 4;
    \\const int L = (LAYOUT == 2) ? base_shape[1] : base_shape[0];
    \\const int G = (LAYOUT == 0) ? 1 : ((LAYOUT == 1) ? base_shape[1] : base_shape[0]);
    \\const int N = (LAYOUT == 0) ? base_shape[1] : base_shape[2];
    \\const int R = (LAYOUT == 0) ? mid_shape[1] : mid_shape[2];
    \\const bool mid_bcast = (LAYOUT == 1) && (mid_shape[1] == 1);
    \\if (r0 >= L) return;
    \\const int m_act = metal::min(4, L - r0);
    \\size_t r_idx[4];
    \\for (int m = 0; m < m_act; ++m) {
    \\  r_idx[m] = (LAYOUT == 0) ? size_t(r0 + m)
    \\           : ((LAYOUT == 1) ? (size_t(r0 + m) * size_t(G) + size_t(g))
    \\                            : (size_t(g) * size_t(L) + size_t(r0 + m)));
    \\}
    \\const size_t b_base = GROUPED_W ? (size_t(g) * size_t(R) * size_t(N)) : 0u;
    \\const device float* mid_f = reinterpret_cast<const device float*>(mid);
    \\const device float* p0_f = reinterpret_cast<const device float*>(p0);
    \\const device float* p1_f = reinterpret_cast<const device float*>(p1);
    \\const device float* p2_f = reinterpret_cast<const device float*>(p2);
    \\const device float* stats_f = reinterpret_cast<const device float*>(stats);
    \\threadgroup float s_mid[4][128];
    \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\for (int k0 = 0; k0 < R; k0 += 128) {
    \\  const int ck = metal::min(128, R - k0);
    \\  if (int(tid) < ck) {
    \\    for (int m = 0; m < m_act; ++m) {
    \\      const size_t mr = mid_bcast ? size_t(r0 + m) : r_idx[m];
    \\      s_mid[m][tid] = mid_f[mr * size_t(R) + size_t(k0) + size_t(tid)];
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (n < N) {
    \\    for (int k = 0; k < ck; ++k) {
    \\      const float bv = sushi_loop_ld(b, b_base + size_t(k0 + k) * size_t(N) + size_t(n), WT_DT);
    \\      for (int m = 0; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
    \\    }
    \\  }
    \\  if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\if (n >= N) return;
    \\if (OP == 0) {
    \\  const bool is_sushi = (flags & 1) != 0;
    \\  const bool row_major = (LAYOUT == 2) && ((flags & 2) != 0);
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const size_t in_idx = r_idx[m] * size_t(N) + size_t(n);
    \\    const size_t out_idx = row_major ? ((size_t(r0 + m) * size_t(G) + size_t(g)) * size_t(N) + size_t(n)) : in_idx;
    \\    const float dv = scale * acc[m];
    \\    if (dv == 0.0f && T_DT == OT_DT) {
    \\      sushi_loop_cp2(out, out_idx, base, in_idx, T_DT);
    \\    } else if (is_sushi) {
    \\      const float br = sushi_loop_round(sushi_loop_ld(base, in_idx, T_DT), OT_DT);
    \\      const float dr = sushi_loop_round(dv, OT_DT);
    \\      sushi_loop_st(out, out_idx, br + dr, OT_DT);
    \\    } else {
    \\      sushi_loop_st(out, out_idx, sushi_loop_ld(base, in_idx, T_DT) + dv, OT_DT);
    \\    }
    \\  }
    \\} else if (OP == 1) {
    \\  const bool gs_is_tanh = (flags & 2) != 0;
    \\  const bool gs_per_hc = (flags & 4) != 0;
    \\  const bool gm_per_hc = (flags & 8) != 0;
    \\  const uint norm_mode = (uint(flags) >> 4u) & 3u;
    \\  const float gsv = p0_f[(gs_per_hc ? (size_t(g) * size_t(N)) : 0u) + size_t(n)];
    \\  const float gmv = p1_f[(gm_per_hc ? (size_t(g) * size_t(N)) : 0u) + size_t(n)];
    \\  const float g_s = gs_is_tanh ? gsv : metal::precise::tanh(gsv);
    \\  const float nw = norm_mode == 1u ? (1.0f + p2_f[n]) : (norm_mode == 2u ? (1.0f + p2_f[size_t(g) * size_t(N) + size_t(n)]) : 1.0f);
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const size_t ri = r_idx[m];
    \\    const size_t idx = ri * size_t(N) + size_t(n);
    \\    if (g_s == 0.0f && gmv == 0.0f) {
    \\      sushi_loop_cp(out, base, idx, T_DT);
    \\    } else {
    \\      const float rms_s = stats_f[ri * 3u];
    \\      const float s_scale = stats_f[ri * 3u + 2u];
    \\      const float af = sushi_loop_ld(base, idx, T_DT);
    \\      const float ns = (sushi_loop_ld(aux, idx, T_DT) / rms_s) * nw;
    \\      const float s_hat = ns * s_scale;
    \\      const float mixed = af + g_s * (s_hat - af);
    \\      sushi_loop_st(out, idx, mixed + gmv * acc[m], OT_DT);
    \\    }
    \\  }
    \\} else if (OP == 2) {
    \\  const uint dk_mode = uint(flags) & 3u;
    \\  const uint gm_mode = (uint(flags) >> 2u) & 3u;
    \\  const float dk = dk_mode == 0u ? p0_f[0] : (dk_mode == 1u ? p0_f[n] : (dk_mode == 2u ? p0_f[size_t(g) * size_t(N) + size_t(n)] : p0_f[g]));
    \\  const float gm = gm_mode == 0u ? p1_f[0] : (gm_mode == 1u ? p1_f[n] : (gm_mode == 2u ? p1_f[size_t(g) * size_t(N) + size_t(n)] : p1_f[g]));
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const size_t idx = r_idx[m] * size_t(N) + size_t(n);
    \\    if (dk == 1.0f && gm == 0.0f) {
    \\      sushi_loop_cp(out, base, idx, T_DT);
    \\    } else {
    \\      sushi_loop_st(out, idx, dk * sushi_loop_ld(base, idx, T_DT) + gm * acc[m], OT_DT);
    \\    }
    \\  }
    \\}
;

/// Kernel 2: Single-pass vectorized `entry_norm_concat` emitting both `cat: [L, hc, 2*D]` and
/// `stats: [L, hc, 3]` (`[rms_s, rms_a, s_scale]`). Register-caches `vec4` loads for `D <= 8192`
/// (1 DRAM read, 1 barrier when `norm_s_w == null`), with 2-pass fallback for `D > 8192`.
pub const ENTRY_NORM_CONCAT_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint h = threadgroup_position_in_grid.y;
    \\const uint r = threadgroup_position_in_grid.z;
    \\const int hc = anchor_shape[1], D = anchor_shape[2];
    \\const size_t ri = size_t(r) * size_t(hc) + size_t(h);
    \\const size_t base = ri * size_t(D);
    \\const size_t out_base = base * 2u;
    \\const uint ns_mode = uint(modes) & 3u;
    \\const uint na_mode = (uint(modes) >> 2u) & 3u;
    \\const bool mul_ref_rms = (uint(modes) & 16u) != 0u;
    \\const bool fast = (D <= 8192) && ((D & 3) == 0);
    \\threadgroup float2 tg2[8];
    \\threadgroup float tg1[8];
    \\float4 sv_reg[8], av_reg[8];
    \\float2 ss = float2(0.0f);
    \\if (fast) {
    \\  int chunk = 0;
    \\  for (int d = int(tid) * 4; d < D; d += 1024, ++chunk) {
    \\    const float4 sv = sushi_loop_ld4(prev, base + size_t(d), T_DT);
    \\    const float4 av = sushi_loop_ld4(anchor, base + size_t(d), T_DT);
    \\    sv_reg[chunk] = sv;
    \\    av_reg[chunk] = av;
    \\    ss.x += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
    \\    ss.y += av.x * av.x + av.y * av.y + av.z * av.z + av.w * av.w;
    \\  }
    \\} else {
    \\  for (int d = int(tid); d < D; d += 256) {
    \\    const float sv = sushi_loop_ld(prev, base + size_t(d), T_DT);
    \\    const float av = sushi_loop_ld(anchor, base + size_t(d), T_DT);
    \\    ss.x += sv * sv;
    \\    ss.y += av * av;
    \\  }
    \\}
    \\const float2 tot = sushi_loop_tg_sum2(ss, lane, sg, tg2);
    \\const float rms_s = metal::precise::sqrt(tot.x / float(D) + eps);
    \\const float rms_a = metal::precise::sqrt(tot.y / float(D) + eps);
    \\float s_scale = rms_a;
    \\if (!mul_ref_rms) {
    \\  if (ns_mode == 0u) {
    \\    s_scale = rms_a / metal::precise::sqrt((tot.x / (rms_s * rms_s)) / float(D) + eps);
    \\  } else {
    \\    float ss_ns = 0.0f;
    \\    if (fast) {
    \\      int c2 = 0;
    \\      for (int d = int(tid) * 4; d < D; d += 1024, ++c2) {
    \\        const size_t wi = (ns_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d);
    \\        const float4 ns = (sv_reg[c2] / rms_s) * (float4(1.0f) + *(const device float4*)(reinterpret_cast<const device float*>(norm_s_w) + wi));
    \\        ss_ns += ns.x * ns.x + ns.y * ns.y + ns.z * ns.z + ns.w * ns.w;
    \\      }
    \\    } else {
    \\      for (int d = int(tid); d < D; d += 256) {
    \\        const size_t wi = (ns_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d);
    \\        const float ns = (sushi_loop_ld(prev, base + size_t(d), T_DT) / rms_s) * (1.0f + reinterpret_cast<const device float*>(norm_s_w)[wi]);
    \\        ss_ns += ns * ns;
    \\      }
    \\    }
    \\    s_scale = rms_a / metal::precise::sqrt(sushi_loop_tg_sum1(ss_ns, lane, sg, tg1) / float(D) + eps);
    \\  }
    \\}
    \\if (tid == 0u) {
    \\  stats[ri * 3u + 0u] = rms_s;
    \\  stats[ri * 3u + 1u] = rms_a;
    \\  stats[ri * 3u + 2u] = s_scale;
    \\}
    \\if (fast) {
    \\  int c3 = 0;
    \\  for (int d = int(tid) * 4; d < D; d += 1024, ++c3) {
    \\    float4 ns = sv_reg[c3] / rms_s;
    \\    float4 na = av_reg[c3] / rms_a;
    \\    if (ns_mode != 0u) {
    \\      const size_t wi = (ns_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d);
    \\      ns *= (float4(1.0f) + *(const device float4*)(reinterpret_cast<const device float*>(norm_s_w) + wi));
    \\    }
    \\    if (na_mode != 0u) {
    \\      const size_t wi = (na_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d);
    \\      na *= (float4(1.0f) + *(const device float4*)(reinterpret_cast<const device float*>(norm_a_w) + wi));
    \\    }
    \\    sushi_loop_st4(cat, out_base + size_t(d), ns, OT_DT);
    \\    sushi_loop_st4(cat, out_base + size_t(D) + size_t(d), na, OT_DT);
    \\  }
    \\} else {
    \\  for (int d = int(tid); d < D; d += 256) {
    \\    float ns = sushi_loop_ld(prev, base + size_t(d), T_DT) / rms_s;
    \\    float na = sushi_loop_ld(anchor, base + size_t(d), T_DT) / rms_a;
    \\    if (ns_mode != 0u) ns *= (1.0f + reinterpret_cast<const device float*>(norm_s_w)[(ns_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d)]);
    \\    if (na_mode != 0u) na *= (1.0f + reinterpret_cast<const device float*>(norm_a_w)[(na_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d)]);
    \\    sushi_loop_st(cat, out_base + size_t(d), ns, OT_DT);
    \\    sushi_loop_st(cat, out_base + size_t(D) + size_t(d), na, OT_DT);
    \\  }
    \\}
;

/// Kernel 3: Fused gate+up LoRA up-projection + `.trainer`/`.sushi` rounding + clamped SwiGLU
/// in 1 dispatch (`[L, N]`). Supports separate `mid_g`/`mid_u` OR zero-slice stacked `mid` via
/// `(mg_stride, mg_off)` / `(mu_stride, mu_off)` scalars; bit-exact to `2x loraUpAdd + clampedSwiglu`.
pub const LORA_PAIR_SWIGLU_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const int n = int(threadgroup_position_in_grid.x) * 128 + int(tid);
    \\const int r0 = int(threadgroup_position_in_grid.z) * 4;
    \\const int L = base_g_shape[0];
    \\const int N = base_g_shape[1];
    \\const int Rg = b_g_shape[0];
    \\const int Ru = b_u_shape[0];
    \\if (r0 >= L) return;
    \\const int m_act = metal::min(4, L - r0);
    \\threadgroup float s_mid[4][128];
    \\float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\if (scale_g != 0.0f) {
    \\  for (int k0 = 0; k0 < Rg; k0 += 128) {
    \\    const int ck = metal::min(128, Rg - k0);
    \\    if (int(tid) < ck) {
    \\      for (int m = 0; m < m_act; ++m) {
    \\        s_mid[m][tid] = mid_g[size_t(r0 + m) * size_t(mg_stride) + size_t(mg_off + k0) + size_t(tid)];
    \\      }
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (n < N) {
    \\      for (int k = 0; k < ck; ++k) {
    \\        const float bv = sushi_loop_ld(b_g, size_t(k0 + k) * size_t(N) + size_t(n), WG_DT);
    \\        for (int m = 0; m < m_act; ++m) acc_g[m] += s_mid[m][k] * bv;
    \\      }
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\if (scale_u != 0.0f) {
    \\  for (int k0 = 0; k0 < Ru; k0 += 128) {
    \\    const int ck = metal::min(128, Ru - k0);
    \\    if (int(tid) < ck) {
    \\      for (int m = 0; m < m_act; ++m) {
    \\        s_mid[m][tid] = mid_u[size_t(r0 + m) * size_t(mu_stride) + size_t(mu_off + k0) + size_t(tid)];
    \\      }
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (n < N) {
    \\      for (int k = 0; k < ck; ++k) {
    \\        const float bv = sushi_loop_ld(b_u, size_t(k0 + k) * size_t(N) + size_t(n), WU_DT);
    \\        for (int m = 0; m < m_act; ++m) acc_u[m] += s_mid[m][k] * bv;
    \\      }
    \\    }
    \\    if (k0 + 128 < Ru) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\if (n >= N) return;
    \\const bool sushi_g = (flags & 1) != 0;
    \\const bool sushi_u = (flags & 2) != 0;
    \\for (int m = 0; m < m_act; ++m) {
    \\  const size_t idx = size_t(r0 + m) * size_t(N) + size_t(n);
    \\  const float bg = sushi_loop_ld(base_g, idx, TG_DT);
    \\  const float bu = sushi_loop_ld(base_u, idx, TU_DT);
    \\  float g = (scale_g == 0.0f) ? sushi_loop_round(bg, OT_DT) : sushi_loop_add_round(bg, scale_g * acc_g[m], TG_DT, OT_DT, sushi_g);
    \\  float u = (scale_u == 0.0f) ? sushi_loop_round(bu, OT_DT) : sushi_loop_add_round(bu, scale_u * acc_u[m], TU_DT, OT_DT, sushi_u);
    \\  if (limit > 0.0f) {
    \\    g = metal::isnan(g) ? g : (g < limit ? g : limit);
    \\    u = metal::isnan(u) ? u : (u > -limit ? u : -limit);
    \\    u = metal::isnan(u) ? u : (u < limit ? u : limit);
    \\  }
    \\  const float act = (g * sushi_loop_sigmoid_f32(g)) * u;
    \\  sushi_loop_st(out, idx, act, OT_DT);
    \\}
;

/// Header for Kernel 4 (`sushi_loop_lora_up_rmsnorm`): register-cached single-pass LoRA up-add + RMSNorm
/// specialized by `CAP` (`8`/`16`/`32` floats/thread for `N <= 2048`/`4096`/`8192`).
pub const LORA_UP_RMSNORM_HEADER = LOOP_HEADER ++ "\n" ++
    \\template <int CAP>
    \\inline void sushi_loop_lora_rmsnorm_body(
    \\    const device uint8_t* base,
    \\    const device float* mid,
    \\    const device uint8_t* b,
    \\    const device uint8_t* norm_w,
    \\    device uint8_t* out,
    \\    float scale,
    \\    float eps,
    \\    bool is_sushi,
    \\    int r,
    \\    int N,
    \\    int R,
    \\    uint tid,
    \\    uint lane,
    \\    uint sg,
    \\    threadgroup float* s_mid,
    \\    threadgroup float* tg1,
    \\    int T_DT,
    \\    int WT_DT,
    \\    int NW_DT,
    \\    int OT_DT) {
    \\  #pragma clang fp contract(off)
    \\  const size_t row_base = size_t(r) * size_t(N);
    \\  const size_t mid_row = size_t(r) * size_t(R);
    \\  float reg[CAP];
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < CAP; ++c) reg[c] = 0.0f;
    \\  if (scale != 0.0f) {
    \\    for (int k0 = 0; k0 < R; k0 += 128) {
    \\      const int ck = metal::min(128, R - k0);
    \\      if (int(tid) < ck) s_mid[tid] = mid[mid_row + size_t(k0) + size_t(tid)];
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      for (int k = 0; k < ck; ++k) {
    \\        const float mv = s_mid[k];
    \\        const size_t b_row = size_t(k0 + k) * size_t(N);
    \\        #pragma clang loop unroll(full)
    \\        for (int c = 0; c < CAP; ++c) {
    \\          const int n = int(tid) + c * 256;
    \\          if (n < N) reg[c] += mv * sushi_loop_ld(b, b_row + size_t(n), WT_DT);
    \\        }
    \\      }
    \\      if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\  float ss = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < CAP; ++c) {
    \\    const int n = int(tid) + c * 256;
    \\    if (n < N) {
    \\      const float bv = sushi_loop_ld(base, row_base + size_t(n), T_DT);
    \\      const float yv = (scale == 0.0f) ? sushi_loop_round(bv, OT_DT) : sushi_loop_add_round(bv, scale * reg[c], T_DT, OT_DT, is_sushi);
    \\      reg[c] = yv;
    \\      ss += yv * yv;
    \\    }
    \\  }
    \\  const float inv = metal::precise::rsqrt(sushi_loop_tg_sum1(ss, lane, sg, tg1) / float(N) + eps);
    \\  const int norm_dt = (NW_DT == OT_DT) ? OT_DT : SUSHI_DT_F32;
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < CAP; ++c) {
    \\    const int n = int(tid) + c * 256;
    \\    if (n < N) {
    \\      const float normed = sushi_loop_round(reg[c] * inv, norm_dt);
    \\      const float wv = sushi_loop_round(sushi_loop_ld(norm_w, size_t(n), NW_DT), norm_dt);
    \\      sushi_loop_st(out, row_base + size_t(n), wv * normed, OT_DT);
    \\    }
    \\  }
    \\}
;

/// Kernel 4: Fused LoRA up-add + RMSNorm (`[L, N]`, `N <= 8192`) in 1 dispatch (256 threads/row).
pub const LORA_UP_RMSNORM_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int r = int(threadgroup_position_in_grid.y);
    \\const int N = base_shape[1];
    \\const int R = b_shape[0];
    \\const bool is_sushi = (flags & 1) != 0;
    \\threadgroup float s_mid[128];
    \\threadgroup float tg1[8];
    \\if (CAP == 8) {
    \\  sushi_loop_lora_rmsnorm_body<8>(base, mid, b, norm_w, out, scale, eps, is_sushi, r, N, R, tid, lane, sg, s_mid, tg1, T_DT, WT_DT, NW_DT, OT_DT);
    \\} else if (CAP == 16) {
    \\  sushi_loop_lora_rmsnorm_body<16>(base, mid, b, norm_w, out, scale, eps, is_sushi, r, N, R, tid, lane, sg, s_mid, tg1, T_DT, WT_DT, NW_DT, OT_DT);
    \\} else {
    \\  sushi_loop_lora_rmsnorm_body<32>(base, mid, b, norm_w, out, scale, eps, is_sushi, r, N, R, tid, lane, sg, s_mid, tg1, T_DT, WT_DT, NW_DT, OT_DT);
    \\}
;

/// Kernel 5: Fused LoRA up-add + hyper-connection stream expand (`[L, HC, N]`, `HC in 1..8`) in
/// 1 dispatch. Computes `y = loraUpAdd(base, mid, b, scale, round, XT)` in registers, then
/// `out[r, i, n] = XT(fma(post[r, i], y, sum_j fma(comb[r, j, i], x[r, j, n], acc)))`.
pub const LORA_UP_EXPAND_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const int n = int(threadgroup_position_in_grid.x) * 128 + int(tid);
    \\const int r0 = int(threadgroup_position_in_grid.z) * 4;
    \\const int L = base_shape[0];
    \\const int N = base_shape[1];
    \\const int R = b_shape[0];
    \\if (r0 >= L) return;
    \\const int m_act = metal::min(4, L - r0);
    \\threadgroup float s_mid[4][128];
    \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\if (scale != 0.0f) {
    \\  for (int k0 = 0; k0 < R; k0 += 128) {
    \\    const int ck = metal::min(128, R - k0);
    \\    if (int(tid) < ck) {
    \\      for (int m = 0; m < m_act; ++m) s_mid[m][tid] = mid[size_t(r0 + m) * size_t(R) + size_t(k0) + size_t(tid)];
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (n < N) {
    \\      for (int k = 0; k < ck; ++k) {
    \\        const float bv = sushi_loop_ld(b, size_t(k0 + k) * size_t(N) + size_t(n), WT_DT);
    \\        for (int m = 0; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
    \\      }
    \\    }
    \\    if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\if (n >= N) return;
    \\const bool is_sushi = (flags & 1) != 0;
    \\for (int m = 0; m < m_act; ++m) {
    \\  const int r = r0 + m;
    \\  const size_t base_idx = size_t(r) * size_t(N) + size_t(n);
    \\  const float base_v = sushi_loop_ld(base, base_idx, T_DT);
    \\  const float yv = (scale == 0.0f) ? sushi_loop_round(base_v, XT_DT) : sushi_loop_add_round(base_v, scale * acc[m], T_DT, XT_DT, is_sushi);
    \\  const size_t row = size_t(r) * size_t(HC);
    \\  float sv[8];
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 8; ++j) {
    \\    if (j >= HC) break;
    \\    sv[j] = sushi_loop_ld(x, (row + size_t(j)) * size_t(N) + size_t(n), XT_DT);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 8; ++i) {
    \\    if (i >= HC) break;
    \\    float s_acc = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 8; ++j) {
    \\      if (j >= HC) break;
    \\      s_acc = metal::fma(comb[(row + size_t(j)) * size_t(HC) + size_t(i)], sv[j], s_acc);
    \\    }
    \\    sushi_loop_st(out, (row + size_t(i)) * size_t(N) + size_t(n), metal::fma(post[row + size_t(i)], yv, s_acc), XT_DT);
    \\  }
    \\}
;

/// Kernel 6 (`sushi_loop_up_proj_ss`): full-GPU Stage 1 of `v4` `delta_rms_match`.
/// Launches `ceil(D/128) * hc * ceil(L/TILE_M)` threadgroups (128 threads each, coalesced along `D`)
/// to compute `acc_out = mid @ b` (`[L, hc, D]` f32) and per-tile sum-of-squares `part_ss` (`[L, hc, n_tiles]` f32).
pub const UP_PROJ_SS_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int tile_x = int(threadgroup_position_in_grid.x);
    \\const int d = tile_x * 128 + int(tid);
    \\const int g = int(threadgroup_position_in_grid.y);
    \\const int r0 = int(threadgroup_position_in_grid.z) * TILE_M;
    \\const int L = mid_shape[0];
    \\const int hc = hc_s;
    \\const int R = mid_shape[2];
    \\const int D = GROUPED_W ? b_shape[2] : b_shape[1];
    \\const int n_tiles = (D + 127) >> 7;
    \\const bool mid_bcast = (mid_shape[1] == 1);
    \\if (r0 >= L) return;
    \\const int m_act = (TILE_M == 1) ? 1 : metal::min(TILE_M, L - r0);
    \\size_t r_idx[4];
    \\for (int m = 0; m < m_act; ++m) r_idx[m] = size_t(r0 + m) * size_t(hc) + size_t(g);
    \\const size_t b_base = GROUPED_W ? (size_t(g) * size_t(R) * size_t(D)) : 0u;
    \\threadgroup float s_mid[4][128];
    \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\for (int k0 = 0; k0 < R; k0 += 128) {
    \\  const int ck = metal::min(128, R - k0);
    \\  if (int(tid) < ck) {
    \\    if (TILE_M == 1) {
    \\      const size_t mr = mid_bcast ? size_t(r0) : r_idx[0];
    \\      s_mid[0][tid] = mid[mr * size_t(R) + size_t(k0) + size_t(tid)];
    \\    } else {
    \\      for (int m = 0; m < m_act; ++m) {
    \\        const size_t mr = mid_bcast ? size_t(r0 + m) : r_idx[m];
    \\        s_mid[m][tid] = mid[mr * size_t(R) + size_t(k0) + size_t(tid)];
    \\      }
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (d < D) {
    \\    if (TILE_M == 1) {
    \\      float a0 = acc[0];
    \\      for (int k = 0; k < ck; ++k) {
    \\        a0 += s_mid[0][k] * sushi_loop_ld(b, b_base + size_t(k0 + k) * size_t(D) + size_t(d), WT_DT);
    \\      }
    \\      acc[0] = a0;
    \\    } else {
    \\      for (int k = 0; k < ck; ++k) {
    \\        const float bv = sushi_loop_ld(b, b_base + size_t(k0 + k) * size_t(D) + size_t(d), WT_DT);
    \\        for (int m = 0; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
    \\      }
    \\    }
    \\  }
    \\  if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\if (d < D) {
    \\  for (int m = 0; m < m_act; ++m) acc_out[r_idx[m] * size_t(D) + size_t(d)] = acc[m];
    \\}
    \\threadgroup float tg_ss[4][4];
    \\for (int m = 0; m < m_act; ++m) {
    \\  const float sq = (d < D) ? (acc[m] * acc[m]) : 0.0f;
    \\  const float s = metal::simd_sum(sq);
    \\  if (lane == 0u) tg_ss[m][sg] = s;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (tid < uint(m_act)) {
    \\  const int m = int(tid);
    \\  part_ss[r_idx[m] * size_t(n_tiles) + size_t(tile_x)] = tg_ss[m][0] + tg_ss[m][1] + tg_ss[m][2] + tg_ss[m][3];
    \\}
;

/// Kernel 7 (`sushi_loop_up_mix_rms`): 0-weight-read Stage 2 of `v4` `delta_rms_match` for arbitrary `D`
/// (`MODE == 0` entry, `MODE == 1` cross-mix with in-place support; vectorized `float4` fast path).
pub const UP_MIX_RMS_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int g = int(threadgroup_position_in_grid.y);
    \\const int r = int(threadgroup_position_in_grid.z);
    \\const int hc = base_shape[1];
    \\const int D = base_shape[2];
    \\const bool direct_acc_ss = (flags & 64) != 0;
    \\const int n_tiles = part_ss_shape[2];
    \\const size_t ri = size_t(r) * size_t(hc) + size_t(g);
    \\const size_t row_base = ri * size_t(D);
    \\const size_t pss_base = ri * size_t(n_tiles);
    \\threadgroup float tg1[8];
    \\threadgroup float2 tg2[8];
    \\float pss = 0.0f;
    \\if (!direct_acc_ss) {
    \\  for (int t = int(tid); t < n_tiles; t += 256) pss += part_ss[pss_base + size_t(t)];
    \\}
    \\if (MODE == 0) {
    \\  if (direct_acc_ss) {
    \\    if ((D & 3) == 0) {
    \\      for (int d = int(tid) * 4; d < D; d += 1024) {
    \\        const float4 ac = *(const device float4*)(acc + row_base + size_t(d));
    \\        pss += ac.x * ac.x + ac.y * ac.y + ac.z * ac.z + ac.w * ac.w;
    \\      }
    \\    } else {
    \\      for (int d = int(tid); d < D; d += 256) {
    \\        const float ac = acc[row_base + size_t(d)];
    \\        pss += ac * ac;
    \\      }
    \\    }
    \\  }
    \\  const float tot_acc = sushi_loop_tg_sum1(pss, lane, sg, tg1);
    \\  const float rms_s = stats[ri * 3u];
    \\  const float rms_a = stats[ri * 3u + 1u];
    \\  const float s_scale = stats[ri * 3u + 2u];
    \\  const float d_scale = (tot_acc > 0.0f) ? (rms_a / metal::precise::sqrt(tot_acc / float(D) + eps)) : 0.0f;
    \\  const bool gs_is_tanh = (flags & 2) != 0;
    \\  const bool gs_per_hc = (flags & 4) != 0;
    \\  const bool gm_per_hc = (flags & 8) != 0;
    \\  const uint norm_mode = (uint(flags) >> 4u) & 3u;
    \\  const size_t gs_off = gs_per_hc ? (size_t(g) * size_t(D)) : 0u;
    \\  const size_t gm_off = gm_per_hc ? (size_t(g) * size_t(D)) : 0u;
    \\  const size_t nw_off = (norm_mode == 2u) ? (size_t(g) * size_t(D)) : 0u;
    \\  if ((D & 3) == 0) {
    \\    for (int d = int(tid) * 4; d < D; d += 1024) {
    \\      const size_t idx = row_base + size_t(d);
    \\      const float4 gsv = *(const device float4*)(p0 + gs_off + size_t(d));
    \\      const float4 gmv = *(const device float4*)(p1 + gm_off + size_t(d));
    \\      const float4 gs4 = gs_is_tanh ? gsv : float4(metal::precise::tanh(gsv.x), metal::precise::tanh(gsv.y), metal::precise::tanh(gsv.z), metal::precise::tanh(gsv.w));
    \\      const float4 af = sushi_loop_ld4(base, idx, T_DT);
    \\      const float4 pf = sushi_loop_ld4(aux, idx, T_DT);
    \\      const float4 ac = *(const device float4*)(acc + idx);
    \\      const float4 nw = (norm_mode == 0u) ? float4(1.0f) : (float4(1.0f) + *(const device float4*)(p2 + nw_off + size_t(d)));
    \\      float4 ov;
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) {
    \\        if (gs4[j] == 0.0f && gmv[j] == 0.0f) {
    \\          ov[j] = af[j];
    \\        } else {
    \\          const float ns = (pf[j] / rms_s) * nw[j];
    \\          const float s_hat = ns * s_scale;
    \\          const float mixed = af[j] + gs4[j] * (s_hat - af[j]);
    \\          ov[j] = mixed + gmv[j] * (ac[j] * d_scale);
    \\        }
    \\      }
    \\      sushi_loop_st4(out, idx, ov, OT_DT);
    \\    }
    \\  } else {
    \\    for (int d = int(tid); d < D; d += 256) {
    \\      const size_t idx = row_base + size_t(d);
    \\      const float gsv = p0[gs_off + size_t(d)];
    \\      const float gmv = p1[gm_off + size_t(d)];
    \\      const float g_s = gs_is_tanh ? gsv : metal::precise::tanh(gsv);
    \\      if (g_s == 0.0f && gmv == 0.0f) {
    \\        sushi_loop_cp(out, base, idx, T_DT);
    \\      } else {
    \\        const float nw = (norm_mode == 0u) ? 1.0f : (1.0f + p2[nw_off + size_t(d)]);
    \\        const float af = sushi_loop_ld(base, idx, T_DT);
    \\        const float ns = (sushi_loop_ld(aux, idx, T_DT) / rms_s) * nw;
    \\        const float s_hat = ns * s_scale;
    \\        const float mixed = af + g_s * (s_hat - af);
    \\        sushi_loop_st(out, idx, mixed + gmv * (acc[idx] * d_scale), OT_DT);
    \\      }
    \\    }
    \\  }
    \\} else {
    \\  const bool fast = (D <= 8192) && ((D & 3) == 0);
    \\  float4 x_reg[8];
    \\  float ss_x = 0.0f;
    \\  if (fast) {
    \\    int chunk = 0;
    \\    for (int d = int(tid) * 4; d < D; d += 1024, ++chunk) {
    \\      const float4 xv = sushi_loop_ld4(base, row_base + size_t(d), T_DT);
    \\      x_reg[chunk] = xv;
    \\      ss_x += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    \\      if (direct_acc_ss) {
    \\        const float4 ac = *(const device float4*)(acc + row_base + size_t(d));
    \\        pss += ac.x * ac.x + ac.y * ac.y + ac.z * ac.z + ac.w * ac.w;
    \\      }
    \\    }
    \\  } else if ((D & 3) == 0) {
    \\    for (int d = int(tid) * 4; d < D; d += 1024) {
    \\      const float4 xv = sushi_loop_ld4(base, row_base + size_t(d), T_DT);
    \\      ss_x += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    \\      if (direct_acc_ss) {
    \\        const float4 ac = *(const device float4*)(acc + row_base + size_t(d));
    \\        pss += ac.x * ac.x + ac.y * ac.y + ac.z * ac.z + ac.w * ac.w;
    \\      }
    \\    }
    \\  } else {
    \\    for (int d = int(tid); d < D; d += 256) {
    \\      const float xv = sushi_loop_ld(base, row_base + size_t(d), T_DT);
    \\      ss_x += xv * xv;
    \\      if (direct_acc_ss) {
    \\        const float ac = acc[row_base + size_t(d)];
    \\        pss += ac * ac;
    \\      }
    \\    }
    \\  }
    \\  const float2 tot = sushi_loop_tg_sum2(float2(ss_x, pss), lane, sg, tg2);
    \\  const float rms_x = metal::precise::sqrt(tot.x / float(D) + eps);
    \\  const float d_scale = (tot.y > 0.0f) ? (rms_x / metal::precise::sqrt(tot.y / float(D) + eps)) : 0.0f;
    \\  const uint dk_mode = uint(flags) & 3u;
    \\  const uint gm_mode = (uint(flags) >> 2u) & 3u;
    \\  if ((D & 3) == 0) {
    \\    const float4 dk_sc = (dk_mode == 0u) ? float4(p0[0]) : ((dk_mode == 3u) ? float4(p0[g]) : float4(0.0f));
    \\    const float4 gm_sc = (gm_mode == 0u) ? float4(p1[0]) : ((gm_mode == 3u) ? float4(p1[g]) : float4(0.0f));
    \\    const size_t dk_off = (dk_mode == 2u) ? (size_t(g) * size_t(D)) : 0u;
    \\    const size_t gm_off = (gm_mode == 2u) ? (size_t(g) * size_t(D)) : 0u;
    \\    int chunk = 0;
    \\    for (int d = int(tid) * 4; d < D; d += 1024, ++chunk) {
    \\      const size_t idx = row_base + size_t(d);
    \\      const float4 xv = fast ? x_reg[chunk] : sushi_loop_ld4(base, idx, T_DT);
    \\      const float4 ac = *(const device float4*)(acc + idx);
    \\      const float4 dk4 = (dk_mode == 0u || dk_mode == 3u) ? dk_sc : *(const device float4*)(p0 + dk_off + size_t(d));
    \\      const float4 gm4 = (gm_mode == 0u || gm_mode == 3u) ? gm_sc : *(const device float4*)(p1 + gm_off + size_t(d));
    \\      float4 ov;
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) {
    \\        ov[j] = (dk4[j] == 1.0f && gm4[j] == 0.0f) ? xv[j] : (dk4[j] * xv[j] + gm4[j] * (ac[j] * d_scale));
    \\      }
    \\      sushi_loop_st4(out, idx, ov, OT_DT);
    \\    }
    \\  } else {
    \\    for (int d = int(tid); d < D; d += 256) {
    \\      const size_t idx = row_base + size_t(d);
    \\      const float dk = dk_mode == 0u ? p0[0] : (dk_mode == 1u ? p0[d] : (dk_mode == 2u ? p0[size_t(g) * size_t(D) + size_t(d)] : p0[g]));
    \\      const float gm = gm_mode == 0u ? p1[0] : (gm_mode == 1u ? p1[d] : (gm_mode == 2u ? p1[size_t(g) * size_t(D) + size_t(d)] : p1[g]));
    \\      if (dk == 1.0f && gm == 0.0f) {
    \\        sushi_loop_cp(out, base, idx, T_DT);
    \\      } else {
    \\        sushi_loop_st(out, idx, dk * sushi_loop_ld(base, idx, T_DT) + gm * (acc[idx] * d_scale), OT_DT);
    \\      }
    \\    }
    \\  }
    \\}
;

/// Kernel 8 (`sushi_loop_lora_up_rope`): Fused 2D LoRA up-add + adjacent-pair tail-RoPE (`[L, H * head_dim]`)
/// in 1 dispatch (128 threads/TG, `simd_shuffle_xor(yv, 1u)` partner exchange in registers; zero extra TG memory,
/// in-place safe over `base`). Bit-exact to `loraUpAdd(..., out_dtype)` followed by `ropeTailInPlace`.
pub const LORA_UP_ROPE_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const int n = int(threadgroup_position_in_grid.x) * 128 + int(tid);
    \\const int r0 = int(threadgroup_position_in_grid.z) * 4;
    \\const int L = base_shape[0];
    \\const int N = base_shape[1];
    \\const int R = b_shape[0];
    \\if (r0 >= L) return;
    \\const int m_act = metal::min(4, L - r0);
    \\threadgroup float s_mid[4][128];
    \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\if (scale != 0.0f) {
    \\  for (int k0 = 0; k0 < R; k0 += 128) {
    \\    const int ck = metal::min(128, R - k0);
    \\    if (int(tid) < ck) {
    \\      for (int m = 0; m < m_act; ++m) s_mid[m][tid] = mid[size_t(r0 + m) * size_t(R) + size_t(k0) + size_t(tid)];
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (n < N) {
    \\      for (int k = 0; k < ck; ++k) {
    \\        const float bv = sushi_loop_ld(b, size_t(k0 + k) * size_t(N) + size_t(n), WT_DT);
    \\        for (int m = 0; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
    \\      }
    \\    }
    \\    if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\const bool is_sushi = (flags & 1) != 0;
    \\const int head = head_dim - rope_dim;
    \\const int c = (n < N) ? (n % head_dim) : 0;
    \\const bool in_rope = (n < N) && (c >= head);
    \\const bool is_odd = (c & 1) != 0;
    \\const float freq = in_rope ? freqs[(c - head) >> 1] : 0.0f;
    \\for (int m = 0; m < m_act; ++m) {
    \\  const int r = r0 + m;
    \\  const size_t idx = size_t(r) * size_t(N) + size_t(n);
    \\  float yv = 0.0f;
    \\  if (n < N) {
    \\    const float dv = (scale == 0.0f) ? 0.0f : (scale * acc[m]);
    \\    if (in_rope) {
    \\      const float bv = sushi_loop_ld(base, idx, T_DT);
    \\      yv = (scale == 0.0f) ? sushi_loop_round(bv, OT_DT) : sushi_loop_add_round(bv, dv, T_DT, OT_DT, is_sushi);
    \\    } else if (dv == 0.0f && T_DT == OT_DT) {
    \\      sushi_loop_cp(out, base, idx, T_DT);
    \\    } else if (scale == 0.0f) {
    \\      sushi_loop_st(out, idx, sushi_loop_ld(base, idx, T_DT), OT_DT);
    \\    } else if (is_sushi) {
    \\      const float br = sushi_loop_round(sushi_loop_ld(base, idx, T_DT), OT_DT);
    \\      const float dr = sushi_loop_round(dv, OT_DT);
    \\      sushi_loop_st(out, idx, br + dr, OT_DT);
    \\    } else {
    \\      sushi_loop_st(out, idx, sushi_loop_ld(base, idx, T_DT) + dv, OT_DT);
    \\    }
    \\  }
    \\  const float partner = metal::simd_shuffle_xor(yv, 1u);
    \\  if (in_rope) {
    \\    const float x1 = is_odd ? partner : yv;
    \\    const float x2 = is_odd ? yv : partner;
    \\    const float theta = float(pos[r]) * freq;
    \\    const float cs = metal::precise::cos(theta);
    \\    const float sn = metal::precise::sin(theta);
    \\    const float rot = is_odd ? (x1 * sn + x2 * cs) : (x1 * cs - x2 * sn);
    \\    sushi_loop_st(out, idx, rot, OT_DT);
    \\  }
    \\}
;

/// Kernel 9 (`sushi_loop_lora_down_splitk`): 1-dispatch counted split-K LoRA down-projection for
/// decode, narrow verify, and joined batch (`L <= joined_rows_cap`, `K >= 1024`, `(K & 3) == 0`,
/// Cooler stream). Tiles up to 4 rows per TG (`m_act = min(4, L - r0)`) and counts per `(m_blk, g)`
/// (`blk = uint(gm)`, `arrivals = uint(r_blks * s_k)`), so `n_counters = G * m_blks <= 128 <= 256`
/// unconditionally for every `R` and `L <= 32`. Split factor `S` depends strictly on `(K, G)` —
/// never `R` — keeping both stacked vs unstacked AND joined `L = 1..32` vs solo `L = 1` 0-ULP bit-exact.
pub const LORA_DOWN_SPLITK_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int rk_blk = int(threadgroup_position_in_grid.x);
    \\const int rk = rk_blk * 4 + int(sg);
    \\const int gm = int(threadgroup_position_in_grid.y);
    \\const int ks = int(threadgroup_position_in_grid.z);
    \\const int L = (LAYOUT == 2) ? x_shape[1] : x_shape[0];
    \\const int G = (LAYOUT == 0) ? 1 : ((LAYOUT == 1) ? x_shape[1] : x_shape[0]);
    \\const int K = (LAYOUT == 0) ? x_shape[1] : x_shape[2];
    \\const int R = GROUPED_W ? a_t_shape[1] : a_t_shape[0];
    \\const int m_blk = gm / G;
    \\const int g = gm - m_blk * G;
    \\const int r0 = m_blk * 4;
    \\const int m_act = metal::min(4, L - r0);
    \\const int s_k = s_k_arg;
    \\const int chunk_k = chunk_k_arg;
    \\const int r_blks = (R + 3) / 4;
    \\size_t ri[4];
    \\for (int m = 0; m < m_act; ++m) {
    \\  ri[m] = (LAYOUT == 0) ? size_t(r0 + m)
    \\        : ((LAYOUT == 1) ? (size_t(r0 + m) * size_t(G) + size_t(g))
    \\                         : (size_t(g) * size_t(L) + size_t(r0 + m)));
    \\}
    \\if (rk < R) {
    \\  const int k_start = ks * chunk_k;
    \\  const int k_end = metal::min(K, k_start + chunk_k);
    \\  const size_t a_off = (GROUPED_W ? (size_t(g) * size_t(R) + size_t(rk)) : size_t(rk)) * size_t(K);
    \\  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\  for (int k = k_start + int(lane) * 4; k < k_end; k += 128) {
    \\    const float4 av = sushi_loop_ld4(a_t, a_off + size_t(k), WT_DT);
    \\    for (int m = 0; m < m_act; ++m) {
    \\      const float4 xv = sushi_loop_ld4(x, ri[m] * size_t(K) + size_t(k), T_DT);
    \\      acc[m] += xv.x * av.x + xv.y * av.y + xv.z * av.z + xv.w * av.w;
    \\    }
    \\  }
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const float tot = metal::simd_sum(acc[m]);
    \\    if (lane == 0u) {
    \\      const size_t gl_m = size_t(r0 + m) * size_t(G) + size_t(g);
    \\      const size_t p_idx = (gl_m * size_t(s_k) + size_t(ks)) * size_t(R) + size_t(rk);
    \\      metal::atomic_store_explicit((device metal::atomic_float*)part + p_idx, tot, metal::memory_order_relaxed);
    \\    }
    \\  }
    \\}
    \\threadgroup bool t_last[1];
    \\const uint blk = uint(gm);
    \\const uint arrivals = uint(r_blks) * uint(s_k);
    \\metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\threadgroup_barrier(metal::mem_flags::mem_device);
    \\if (tid == 0u) {
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\  t_last[0] = metal::atomic_fetch_add_explicit((device metal::atomic_uint*)ctr + blk, 1u, metal::memory_order_relaxed) == (arrivals - 1u);
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (!t_last[0]) return;
    \\metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\for (int rk_i = int(tid); rk_i < R; rk_i += 128) {
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const size_t gl_m = size_t(r0 + m) * size_t(G) + size_t(g);
    \\    const size_t p_base = gl_m * size_t(s_k) * size_t(R) + size_t(rk_i);
    \\    float sum = 0.0f;
    \\    for (int s = 0; s < s_k; ++s) {
    \\      sum += metal::atomic_load_explicit((device metal::atomic_float*)part + p_base + size_t(s) * size_t(R), metal::memory_order_relaxed);
    \\    }
    \\    out[ri[m] * size_t(R) + size_t(rk_i)] = sum;
    \\  }
    \\}
    \\if (tid == 0u) {
    \\  metal::atomic_store_explicit((device metal::atomic_uint*)ctr + blk, 0u, metal::memory_order_relaxed);
    \\}
;

/// Kernel 10 (`sushi_loop_lora_up_rmsnorm_mt`): 1-dispatch multi-TG counted LoRA up-add + RMSNorm
/// for Cooler stream (`L <= joined_rows_cap`, `512 <= N <= 8192`). Launches `ntg = (N + 127) / 128`
/// threadgroups of 128 threads per row so all GPU cores read `b` in parallel with zero register spill;
/// writes device-coherent `yv` to `out` and partial sum-of-squares to `ctr[CTR_OFF..]`; the last TG
/// sums partials in fixed order `0..ntg-1`, normalizes `out` from L2, and self-resets `ctr[r] = 0u`.
pub const LORA_UP_RMSNORM_MT_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int tb = int(threadgroup_position_in_grid.x);
    \\const int r = int(threadgroup_position_in_grid.y);
    \\const int N = base_shape[1];
    \\const int R = b_shape[0];
    \\const int ntg = (N + 127) / 128;
    \\const int n = tb * 128 + int(tid);
    \\const bool is_sushi = (flags & 1) != 0;
    \\const size_t row_base = size_t(r) * size_t(N);
    \\const size_t mid_row = size_t(r) * size_t(R);
    \\threadgroup float s_mid[128];
    \\float acc = 0.0f;
    \\if (scale != 0.0f) {
    \\  for (int k0 = 0; k0 < R; k0 += 128) {
    \\    const int ck = metal::min(128, R - k0);
    \\    if (int(tid) < ck) s_mid[tid] = mid[mid_row + size_t(k0) + size_t(tid)];
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (n < N) {
    \\      for (int k = 0; k < ck; ++k) {
    \\        acc += s_mid[k] * sushi_loop_ld(b, size_t(k0 + k) * size_t(N) + size_t(n), WT_DT);
    \\      }
    \\    }
    \\    if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\float yv = 0.0f;
    \\if (n < N) {
    \\  const float bv = sushi_loop_ld(base, row_base + size_t(n), T_DT);
    \\  yv = (scale == 0.0f) ? sushi_loop_round(bv, OT_DT) : sushi_loop_add_round(bv, scale * acc, T_DT, OT_DT, is_sushi);
    \\  sushi_loop_st_coh(out, row_base + size_t(n), yv, OT_DT);
    \\}
    \\threadgroup float tg4[4];
    \\const float sg_ss = metal::simd_sum(yv * yv);
    \\if (lane == 0u) tg4[sg] = sg_ss;
    \\threadgroup bool t_last[1];
    \\metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);
    \\if (tid == 0u) {
    \\  const float ss_tb = (tg4[0] + tg4[1]) + (tg4[2] + tg4[3]);
    \\  device metal::atomic_float* ss_part = (device metal::atomic_float*)(ctr + CTR_OFF);
    \\  metal::atomic_store_explicit(ss_part + size_t(r) * size_t(ntg) + size_t(tb), ss_tb, metal::memory_order_relaxed);
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\  t_last[0] = metal::atomic_fetch_add_explicit((device metal::atomic_uint*)ctr + uint(r), 1u, metal::memory_order_relaxed) == uint(ntg - 1);
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (!t_last[0]) return;
    \\metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\threadgroup float s_inv[1];
    \\if (tid == 0u) {
    \\  device metal::atomic_float* ss_part = (device metal::atomic_float*)(ctr + CTR_OFF);
    \\  const size_t ss_base = size_t(r) * size_t(ntg);
    \\  float ss_tot = 0.0f;
    \\  for (int i = 0; i < ntg; ++i) {
    \\    ss_tot += metal::atomic_load_explicit(ss_part + ss_base + size_t(i), metal::memory_order_relaxed);
    \\  }
    \\  s_inv[0] = metal::precise::rsqrt(ss_tot / float(N) + eps);
    \\  metal::atomic_store_explicit((device metal::atomic_uint*)ctr + uint(r), 0u, metal::memory_order_relaxed);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float inv = s_inv[0];
    \\const int norm_dt = (NW_DT == OT_DT) ? OT_DT : SUSHI_DT_F32;
    \\for (int idx = int(tid); idx < N; idx += 128) {
    \\  const float y_cur = sushi_loop_ld_coh(out, row_base + size_t(idx), OT_DT);
    \\  const float normed = sushi_loop_round(y_cur * inv, norm_dt);
    \\  const float wv = sushi_loop_round(sushi_loop_ld(norm_w, size_t(idx), NW_DT), norm_dt);
    \\  sushi_loop_st_coh(out, row_base + size_t(idx), wv * normed, OT_DT);
    \\}
;

// ── Kernel definitions ──

var loop_proj_def: Def = .{
    .name = "sushi_loop_proj",
    .ins = &.{ "base", "aux", "mid", "b", "p0", "p1", "p2", "stats", "scale", "flags", "eps_s" },
    .outs = &.{"out"},
    .source = LOOP_PROJ_SOURCE,
    .header = LOOP_HEADER,
};

var entry_norm_concat_def: Def = .{
    .name = "sushi_loop_entry_norm_concat",
    .ins = &.{ "anchor", "prev", "norm_s_w", "norm_a_w", "eps", "modes" },
    .outs = &.{ "cat", "stats" },
    .source = ENTRY_NORM_CONCAT_SOURCE,
    .header = LOOP_HEADER,
};

var lora_pair_swiglu_def: Def = .{
    .name = "sushi_loop_lora_pair_swiglu",
    .ins = &.{ "base_g", "base_u", "mid_g", "mid_u", "b_g", "b_u", "scale_g", "scale_u", "limit", "flags", "mg_stride", "mg_off", "mu_stride", "mu_off" },
    .outs = &.{"out"},
    .source = LORA_PAIR_SWIGLU_SOURCE,
    .header = LOOP_HEADER,
};

var lora_up_rmsnorm_def: Def = .{
    .name = "sushi_loop_lora_up_rmsnorm",
    .ins = &.{ "base", "mid", "b", "norm_w", "scale", "flags", "eps" },
    .outs = &.{"out"},
    .source = LORA_UP_RMSNORM_SOURCE,
    .header = LORA_UP_RMSNORM_HEADER,
};

var lora_up_expand_def: Def = .{
    .name = "sushi_loop_lora_up_expand",
    .ins = &.{ "base", "mid", "b", "x", "post", "comb", "scale", "flags" },
    .outs = &.{"out"},
    .source = LORA_UP_EXPAND_SOURCE,
    .header = LOOP_HEADER,
};

var up_proj_ss_def: Def = .{
    .name = "sushi_loop_up_proj_ss",
    .ins = &.{ "mid", "b", "hc_s" },
    .outs = &.{ "acc_out", "part_ss" },
    .source = UP_PROJ_SS_SOURCE,
    .header = LOOP_HEADER,
};

var up_mix_rms_def: Def = .{
    .name = "sushi_loop_up_mix_rms",
    .ins = &.{ "base", "aux", "acc", "part_ss", "p0", "p1", "p2", "stats", "flags", "eps" },
    .outs = &.{"out"},
    .source = UP_MIX_RMS_SOURCE,
    .header = LOOP_HEADER,
};

var lora_up_rope_def: Def = .{
    .name = "sushi_loop_lora_up_rope",
    .ins = &.{ "base", "mid", "b", "freqs", "pos", "scale", "flags", "head_dim", "rope_dim" },
    .outs = &.{"out"},
    .source = LORA_UP_ROPE_SOURCE,
    .header = LOOP_HEADER,
};

var lora_down_splitk_def: Def = .{
    .name = "sushi_loop_lora_down_splitk",
    .ins = &.{ "x", "a_t", "s_k_arg", "chunk_k_arg" },
    .outs = &.{ "out", "part", "ctr" },
    .source = LORA_DOWN_SPLITK_SOURCE,
    .header = LOOP_HEADER,
};

var lora_up_rmsnorm_mt_def: Def = .{
    .name = "sushi_loop_lora_up_rmsnorm_mt",
    .ins = &.{ "base", "mid", "b", "norm_w", "scale", "flags", "eps" },
    .outs = &.{ "out", "ctr" },
    .source = LORA_UP_RMSNORM_MT_SOURCE,
    .header = LOOP_HEADER,
};

// ── Low-level checked MLX/Cooler helpers ──

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn isFloatDtype(dt: types.DType) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

fn opShare(x: A) !A {
    var o = A{};
    errdefer _ = route.mlx_array_free(o);
    try error_latch.check(route.mlx_array_set(&o, x));
    return o;
}

fn opAstype(s: S, x: A, dt: types.DType) !A {
    if (route.arrayDtype(x) == dt) return opShare(x);
    var o = A{};
    errdefer _ = route.mlx_array_free(o);
    try error_latch.check(route.mlx_astype(&o, x, dt, s));
    return o;
}

fn opReshape(s: S, x: A, shape: []const c_int) !A {
    var o = A{};
    errdefer _ = route.mlx_array_free(o);
    try error_latch.check(route.mlx_reshape(&o, x, shape.ptr, shape.len, s));
    return o;
}

fn opTranspose(s: S, x: A, axes: []const c_int) !A {
    var o = A{};
    errdefer _ = route.mlx_array_free(o);
    try error_latch.check(route.mlx_transpose_axes(&o, x, axes.ptr, axes.len, s));
    return o;
}

fn opContiguous(s: S, x: A) !A {
    var o = A{};
    errdefer _ = route.mlx_array_free(o);
    try error_latch.check(route.mlx_contiguous(&o, x, false, s));
    return o;
}

fn opMatmul(s: S, a: A, b: A) !A {
    var o = A{};
    errdefer _ = route.mlx_array_free(o);
    try error_latch.check(route.mlx_matmul(&o, a, b, s));
    return o;
}

fn opRmsNorm(s: S, x: A, w: A, eps: f32) !A {
    var o = A{};
    errdefer _ = route.mlx_array_free(o);
    try error_latch.check(route.mlx_fast_rms_norm(&o, x, w, eps, s));
    return o;
}

fn opZeros(s: S, shape: []const c_int, dt: types.DType) !A {
    var o = A{};
    errdefer _ = route.mlx_array_free(o);
    try error_latch.check(route.mlx_zeros(&o, shape.ptr, shape.len, dt, s));
    return o;
}

fn transposeRowMajor(s: S, base: A, l: usize, gn: usize, out_dt: types.DType) !A {
    if (l == 1) {
        const r = try opReshape(s, base, &.{ 1, ci(gn) });
        if (route.arrayDtype(r) == out_dt) return r;
        defer _ = route.mlx_array_free(r);
        return opAstype(s, r, out_dt);
    }
    const tr = try opTranspose(s, base, &.{ 1, 0, 2 });
    defer _ = route.mlx_array_free(tr);
    const r = try opReshape(s, tr, &.{ ci(l), ci(gn) });
    if (route.arrayDtype(r) == out_dt) return r;
    defer _ = route.mlx_array_free(r);
    return opAstype(s, r, out_dt);
}

fn makeScalarF32(s: S, v: f32) !A {
    const host = route.enter(s);
    defer host.end();
    const a = route.mlx_array_new_float(v);
    if (a.ctx == null) return error.HostArrayRefused;
    return a;
}

fn makeScalarI32(s: S, v: i32) !A {
    const host = route.enter(s);
    defer host.end();
    const a = route.mlx_array_new_int(v);
    if (a.ctx == null) return error.HostArrayRefused;
    return a;
}

fn canWriteInto(s: S, dst: A, out_dt: types.DType) bool {
    if (out_dt != route.arrayDtype(dst)) return false;
    if (!route.isStream(s) or !route.isOurs(dst)) return false;
    const t = core.of(dst);
    return !t.repeats() and t.rowContiguous() and t.pending == null and (core.sole(t.store) catch false);
}

fn canWriteDest(s: S, dst: A, min_elems: usize, out_dt: types.DType) bool {
    if (dst.ctx == null) return false;
    if (route.arraySize(dst) < min_elems) return false;
    return canWriteInto(s, dst, out_dt);
}

fn sharesStore(a: A, b: A) bool {
    if (a.ctx == null or b.ctx == null) return false;
    if (!route.isOurs(a) or !route.isOurs(b)) return false;
    return route.storeKey(a) == route.storeKey(b);
}

const Shape3 = struct { l: usize, hc: usize, d: usize, was_2d: bool };

fn parseStreamShape(x: A) !Shape3 {
    const sh = route.getShape(x);
    if (sh.len == 3) {
        if (sh[0] <= 0 or sh[1] <= 0 or sh[2] <= 0) return error.TensorShape;
        return .{ .l = @intCast(sh[0]), .hc = @intCast(sh[1]), .d = @intCast(sh[2]), .was_2d = false };
    }
    if (sh.len == 2) {
        if (sh[0] <= 0 or sh[1] <= 0) return error.TensorShape;
        return .{ .l = @intCast(sh[0]), .hc = 1, .d = @intCast(sh[1]), .was_2d = true };
    }
    return error.TensorShape;
}

fn sameShape(a: A, b: A) bool {
    return std.mem.eql(c_int, route.getShape(a), route.getShape(b));
}

fn requireF32(x: A) !void {
    if (route.arrayDtype(x) != .float32) return core.refusing("loop_ops expects a float32 parameter tensor", error.TensorDtype);
}

/// Validates optional `.float32` RMSNorm weight shape (`[D]`/`[1, D]` -> 1; `[hc, D]` -> 2).
fn normWeightMode(w_opt: ?A, hc: usize, d: usize) !u32 {
    const w = w_opt orelse return 0;
    try requireF32(w);
    const sh = route.getShape(w);
    if (sh.len == 1 and sh[0] == ci(d)) return 1;
    if (sh.len == 2 and sh[1] == ci(d)) {
        if (sh[0] == 1) return 1;
        if (sh[0] == ci(hc)) return 2;
    }
    return error.TensorShape;
}

/// Validates `.float32` gate weight (`gs`/`gm`) shape (`[D]`/`[1, D]` -> false; `[hc, D]` -> true).
fn gatePerHc(w: A, hc: usize, d: usize) !bool {
    try requireF32(w);
    const sh = route.getShape(w);
    if (sh.len == 1 and sh[0] == ci(d)) return false;
    if (sh.len == 2 and sh[1] == ci(d)) {
        if (sh[0] == ci(hc)) return hc > 1;
        if (sh[0] == 1) return false;
    }
    return error.TensorShape;
}

/// Validates `.float32` cross-mix coeff shape: 0 = `[1]`/`[1,1]`, 1 = `[D]`/`[1,D]`, 2 = `[hc,D]`, 3 = `[hc]`/`[hc,1]`.
fn crossCoeffMode(w: A, hc: usize, d: usize) !u32 {
    try requireF32(w);
    const sh = route.getShape(w);
    if (sh.len == 1) {
        if (sh[0] == 1) return 0;
        if (sh[0] == ci(d)) return 1;
        if (sh[0] == ci(hc)) return 3;
        return error.TensorShape;
    }
    if (sh.len == 2) {
        if (sh[0] == 1 and sh[1] == 1) return 0;
        if (sh[0] == 1 and sh[1] == ci(d)) return 1;
        if (sh[0] == ci(hc) and sh[1] == ci(d)) return 2;
        if (sh[0] == ci(hc) and sh[1] == 1) return 3;
        return error.TensorShape;
    }
    return error.TensorShape;
}

fn asStream3(s: S, x: A, info: Shape3) !A {
    if (!info.was_2d) return opShare(x);
    return opReshape(s, x, &.{ ci(info.l), 1, ci(info.d) });
}

// ── Public load-time helper ──

/// Pre-transposes a LoRA / entry / cross `A` weight from `[K, r]` -> contiguous `[r, K]` (2D)
/// or `[G, K, r]` -> contiguous `[G, r, K]` (3D) once at load time so hot paths never transpose.
pub fn prepareLoraAT(s: S, a: A) !A {
    const sh = route.getShape(a);
    if (sh.len == 2) {
        const t = try opTranspose(s, a, &.{ 1, 0 });
        defer _ = route.mlx_array_free(t);
        return opContiguous(s, t);
    }
    if (sh.len == 3) {
        const t = try opTranspose(s, a, &.{ 0, 2, 1 });
        defer _ = route.mlx_array_free(t);
        return opContiguous(s, t);
    }
    return error.TensorShape;
}

// ── Public LoRA fused primitives ──

fn loraDownDispatch(s: S, x: A, a_t: A, layout: c_int, grouped_a: bool, l: usize, g: usize, k: usize, r: usize) !A {
    const dt = route.arrayDtype(x);
    const wdt = route.arrayDtype(a_t);
    if (!isFloatDtype(dt) or !isFloatDtype(wdt)) return core.refusing("loraDown requires float16/bfloat16/float32 operands", error.TensorDtype);

    // Wide prefill fast path: when WT == T and layout is standard 2D or grouped 3D, use Cooler's
    // native matmul with zero-copy transpose view on a_t (0 astype on x; tiny [L, r] cast only).
    if (l > joined_rows_cap and wdt == dt and (layout == 0 or layout == 2)) {
        const a_view = if (layout == 0)
            try opTranspose(s, a_t, &.{ 1, 0 })
        else
            try opTranspose(s, a_t, &.{ 0, 2, 1 });
        defer _ = route.mlx_array_free(a_view);
        const mm = try opMatmul(s, x, a_view);
        if (dt == .float32) return mm;
        defer _ = route.mlx_array_free(mm);
        return opAstype(s, mm, .float32);
    }

    const out_shape_2 = [_]c_int{ ci(l), ci(r) };
    const out_shape_s = [_]c_int{ ci(l), ci(g), ci(r) };
    const out_shape_g = [_]c_int{ ci(g), ci(l), ci(r) };
    const out_shape: []const c_int = switch (layout) {
        0 => &out_shape_2,
        1 => &out_shape_s,
        else => &out_shape_g,
    };

    // 1-dispatch counted split-K for decode, narrow verify, and joined batch (`L <= joined_rows_cap`,
    // `K >= 1024`, `(K & 3) == 0`). Tiles 4 rows/TG (`m_blks = (L + 3) / 4`) and counts per `(m_blk, g)`
    // (`n_counters = g * m_blks <= 128 <= 256` unconditionally when `s_k >= 2`, since `g <= 16` and
    // `m_blks <= 8`). Neither admission nor `s_k` depends on `R`, keeping both stacked vs unstacked
    // AND joined `L = 1..32` vs solo `L = 1` 0-ULP bit-exact across every `R`.
    if (route.enabled and core.isStream(s) and core.isOurs(x) and core.isOurs(a_t) and l <= joined_rows_cap and k >= 1024 and (k & 3) == 0) {
        const max_s: usize = @min(@as(usize, 16), @divTrunc(@as(usize, 32), @max(@as(usize, 1), g)));
        const s_k: usize = @min(max_s, @divTrunc(k, 256));
        const r_blks: usize = (r + 3) / 4;
        const m_blks: usize = (l + 3) / 4;
        const n_counters: usize = g * m_blks;
        if (s_k >= 2 and n_counters <= core.counter_words) {
            const chunk_k: usize = (((k + s_k - 1) / s_k) + 3) & ~@as(usize, 3);
            const s_k_t = try makeScalarI32(s, @intCast(s_k));
            defer _ = route.mlx_array_free(s_k_t);
            const chunk_k_t = try makeScalarI32(s, @intCast(chunk_k));
            defer _ = route.mlx_array_free(chunk_k_t);
            const part_shape = [_]c_int{ ci(l * g * s_k), ci(r) };
            const ctr_shape = [_]c_int{core.counter_page_words};
            const scope = route.enter(s);
            defer scope.end();
            var outs: [3]A = undefined;
            try metal_def.launchCounted(
                s,
                &lora_down_splitk_def,
                &.{ x, a_t, s_k_t, chunk_k_t },
                &.{
                    .{ .shape = out_shape, .dt = .float32 },
                    .{ .shape = &part_shape, .dt = .float32 },
                    .{ .shape = &ctr_shape, .dt = .uint32 },
                },
                .{ 128 * r_blks, g * m_blks, s_k },
                .{ 128, 1, 1 },
                &.{
                    .{ .name = "LAYOUT", .v = layout },
                    .{ .name = "GROUPED_W", .v = @intFromBool(grouped_a) },
                },
                &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt } },
                &outs,
            );
            _ = route.mlx_array_free(outs[1]);
            _ = route.mlx_array_free(outs[2]);
            return outs[0];
        }
    }

    const tile_m: usize = if (l > joined_rows_cap) 4 else 1;

    const zero_f = try makeScalarF32(s, 0.0);
    defer _ = route.mlx_array_free(zero_f);
    const zero_i = try makeScalarI32(s, 0);
    defer _ = route.mlx_array_free(zero_i);

    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &loop_proj_def,
        &.{ x, x, x, a_t, x, x, x, x, zero_f, zero_i, zero_f },
        &.{.{ .shape = out_shape, .dt = .float32 }},
        .{ 128 * ((r + 3) / 4), g, (l + tile_m - 1) / tile_m },
        .{ 128, 1, 1 },
        &.{
            .{ .name = "OP", .v = 3 },
            .{ .name = "LAYOUT", .v = layout },
            .{ .name = "GROUPED_W", .v = @intFromBool(grouped_a) },
            .{ .name = "TILE_M", .v = ci(tile_m) },
        },
        &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt }, .{ .name = "OT", .dt = .float32 }, .{ .name = "FT", .dt = dt } },
        &outs,
    );
    return outs[0];
}

/// Fused LoRA down-projection (`x @ a_t^T` -> `f32` `mid`):
/// - 2D `x: [L, K]`, `a_t: [r, K]` -> `[L, r]`
/// - Stream `x: [L, hc, K]`, `a_t: [r, K]` -> `[L, hc, r]`
/// - Grouped 3D `x: [G, L, K]`, `a_t: [G, r, K]` -> `[G, L, r]`
pub fn loraDown(s: S, x: A, a_t: A) !A {
    const xsh = route.getShape(x);
    const ash = route.getShape(a_t);
    if (xsh.len == 2 and ash.len == 2) {
        if (xsh[0] <= 0 or xsh[1] <= 0 or ash[0] <= 0 or ash[1] != xsh[1]) return error.TensorShape;
        return loraDownDispatch(s, x, a_t, 0, false, @intCast(xsh[0]), 1, @intCast(xsh[1]), @intCast(ash[0]));
    }
    if (xsh.len == 3 and ash.len == 2) {
        if (xsh[0] <= 0 or xsh[1] <= 0 or xsh[2] <= 0 or ash[0] <= 0 or ash[1] != xsh[2]) return error.TensorShape;
        return loraDownDispatch(s, x, a_t, 1, false, @intCast(xsh[0]), @intCast(xsh[1]), @intCast(xsh[2]), @intCast(ash[0]));
    }
    if (xsh.len == 3 and ash.len == 3) {
        if (xsh[0] <= 0 or xsh[1] <= 0 or xsh[2] <= 0 or ash[0] != xsh[0] or ash[1] <= 0 or ash[2] != xsh[2]) return error.TensorShape;
        return loraDownDispatch(s, x, a_t, 2, true, @intCast(xsh[1]), @intCast(xsh[0]), @intCast(xsh[2]), @intCast(ash[1]));
    }
    return error.TensorShape;
}

/// Fused stream-layout down-projection for `[L, hc, K]` with shared `[r, K]` OR per-stream `[hc, r, K]`
/// `a_t` -> `[L, hc, r]` (`.float32`), using native stream strides with zero transposes.
pub fn loraDownStream(s: S, x: A, a_t: A) !A {
    const xsh = route.getShape(x);
    const ash = route.getShape(a_t);
    if (xsh.len != 3 or xsh[0] <= 0 or xsh[1] <= 0 or xsh[2] <= 0) return error.TensorShape;
    if (ash.len == 2) {
        if (ash[0] <= 0 or ash[1] != xsh[2]) return error.TensorShape;
        return loraDownDispatch(s, x, a_t, 1, false, @intCast(xsh[0]), @intCast(xsh[1]), @intCast(xsh[2]), @intCast(ash[0]));
    }
    if (ash.len == 3) {
        if (ash[0] != xsh[1] or ash[1] <= 0 or ash[2] != xsh[2]) return error.TensorShape;
        return loraDownDispatch(s, x, a_t, 1, true, @intCast(xsh[0]), @intCast(xsh[1]), @intCast(xsh[2]), @intCast(ash[1]));
    }
    return error.TensorShape;
}

fn loraUpAddImpl(s: S, base: A, mid: A, b: A, scale: f32, round: Round, out_dtype: ?types.DType, in_place: bool) !A {
    const dt = route.arrayDtype(base);
    const wdt = route.arrayDtype(b);
    const out_dt = out_dtype orelse dt;
    if (!isFloatDtype(dt) or !isFloatDtype(wdt) or !isFloatDtype(out_dt)) return core.refusing("loraUpAdd requires float16/bfloat16/float32 operands", error.TensorDtype);
    try requireF32(mid);

    const bsh = route.getShape(base);
    const msh = route.getShape(mid);
    const wsh = route.getShape(b);
    if (bsh.len != msh.len or bsh.len < 2 or bsh.len > 3) return error.TensorShape;
    for (0..bsh.len - 1) |i| {
        if (bsh[i] != msh[i] or bsh[i] <= 0) return error.TensorShape;
    }
    if (bsh[bsh.len - 1] <= 0 or msh[msh.len - 1] <= 0) return error.TensorShape;

    var layout: c_int = 0;
    var grouped_b = false;
    var l: usize = 0;
    var g: usize = 1;
    var n: usize = 0;
    if (bsh.len == 2 and wsh.len == 2) {
        if (wsh[0] != msh[1] or wsh[1] != bsh[1]) return error.TensorShape;
        layout = 0;
        l = @intCast(bsh[0]);
        n = @intCast(bsh[1]);
    } else if (bsh.len == 3 and wsh.len == 2) {
        if (wsh[0] != msh[2] or wsh[1] != bsh[2]) return error.TensorShape;
        layout = 1;
        l = @intCast(bsh[0]);
        g = @intCast(bsh[1]);
        n = @intCast(bsh[2]);
    } else if (bsh.len == 3 and wsh.len == 3) {
        if (wsh[0] != bsh[0] or wsh[1] != msh[2] or wsh[2] != bsh[2]) return error.TensorShape;
        layout = 2;
        grouped_b = true;
        g = @intCast(bsh[0]);
        l = @intCast(bsh[1]);
        n = @intCast(bsh[2]);
    } else return error.TensorShape;

    if (scale == 0.0) return opAstype(s, base, out_dt);

    const sc_t = try makeScalarF32(s, scale);
    defer _ = route.mlx_array_free(sc_t);
    const fl_t = try makeScalarI32(s, if (round == .sushi) 1 else 0);
    defer _ = route.mlx_array_free(fl_t);

    const into: ?A = if (in_place and canWriteInto(s, base, out_dt)) base else null;
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &loop_proj_def,
        &.{ base, base, mid, b, mid, mid, mid, mid, sc_t, fl_t, sc_t },
        &.{.{ .shape = bsh, .dt = out_dt, .into = into }},
        .{ 128 * ((n + 127) / 128), g, (l + 3) / 4 },
        .{ 128, 1, 1 },
        &.{
            .{ .name = "OP", .v = 0 },
            .{ .name = "LAYOUT", .v = layout },
            .{ .name = "GROUPED_W", .v = @intFromBool(grouped_b) },
            .{ .name = "TILE_M", .v = 4 },
        },
        &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt }, .{ .name = "OT", .dt = out_dt }, .{ .name = "FT", .dt = .float32 } },
        &outs,
    );
    return outs[0];
}

/// Fused up-projection + scale + `.trainer`/`.sushi` rounding + add to `base` (non-aliasing fresh output).
pub fn loraUpAdd(s: S, base: A, mid: A, b: A, scale: f32, round: Round, out_dtype: ?types.DType) !A {
    return loraUpAddImpl(s, base, mid, b, scale, round, out_dtype, false);
}

/// Fused up-projection + add writing directly over `base` via `OutSpec{ .into = base }` (0-B output
/// allocation when `out_dt == dtype(base)` and `base` is a row-contiguous Cooler tensor).
pub fn loraUpAddInto(s: S, base: A, mid: A, b: A, scale: f32, round: Round, out_dtype: ?types.DType) !A {
    return loraUpAddImpl(s, base, mid, b, scale, round, out_dtype, true);
}

fn loraAddImpl(s: S, base: A, x: A, pair: LoraPair, in_place: bool) !A {
    const out_dt = pair.out_dtype orelse route.arrayDtype(base);
    if (!isFloatDtype(out_dt) or !isFloatDtype(route.arrayDtype(base)) or !isFloatDtype(route.arrayDtype(x))) {
        return core.refusing("loraAdd requires float16/bfloat16/float32 activation operands", error.TensorDtype);
    }
    if (!isFloatDtype(route.arrayDtype(pair.a_t)) or route.arrayDtype(pair.a_t) != route.arrayDtype(pair.b)) {
        return core.refusing("loraAdd requires matching float16/bfloat16/float32 adapter weights", error.TensorDtype);
    }
    const xsh = route.getShape(x);
    const bsh = route.getShape(base);
    const ash = route.getShape(pair.a_t);
    const pbsh = route.getShape(pair.b);
    if (xsh.len != bsh.len or xsh.len < 2 or xsh.len > 3) return error.TensorShape;
    for (0..xsh.len - 1) |i| {
        if (xsh[i] != bsh[i] or xsh[i] <= 0) return error.TensorShape;
    }
    if (xsh[xsh.len - 1] <= 0 or bsh[bsh.len - 1] <= 0) return error.TensorShape;
    if (ash.len == 2 and pbsh.len == 2) {
        if (ash[0] <= 0 or ash[1] != xsh[xsh.len - 1] or pbsh[0] != ash[0] or pbsh[1] != bsh[bsh.len - 1]) return error.TensorShape;
    } else if (ash.len == 3 and pbsh.len == 3) {
        if (xsh.len != 3 or ash[0] != xsh[0] or pbsh[0] != xsh[0] or ash[1] <= 0 or ash[2] != xsh[2] or pbsh[1] != ash[1] or pbsh[2] != bsh[2]) {
            return error.TensorShape;
        }
    } else return error.TensorShape;

    if (pair.zero or pair.scale == 0.0) return opAstype(s, base, out_dt);

    const mid = try loraDown(s, x, pair.a_t);
    defer _ = route.mlx_array_free(mid);
    return loraUpAddImpl(s, base, mid, pair.b, pair.scale, pair.round, out_dt, in_place);
}

/// Fused 2-dispatch LoRA addition (`loraDown` + `loraUpAdd`), non-aliasing fresh output.
pub fn loraAdd(s: S, base: A, x: A, pair: LoraPair) !A {
    return loraAddImpl(s, base, x, pair, false);
}

/// Fused 2-dispatch LoRA addition writing in place over `base` when eligible (0-B output allocation).
pub fn loraAddInto(s: S, base: A, x: A, pair: LoraPair) !A {
    return loraAddImpl(s, base, x, pair, true);
}

/// Fused grouped LoRA up-add (`[G, L, N]` base + `[G, L, R]` mid @ `[G, R, N]` b) emitting
/// row-major `[L, G * N]` directly in 1 dispatch (eliminating `[G, L, N] -> [L, G, N] -> [L, G*N]` copy).
pub fn loraUpAddRowMajor(s: S, base: A, mid: A, b: A, scale: f32, round: Round, out_dtype: ?types.DType) !A {
    const dt = route.arrayDtype(base);
    const wdt = route.arrayDtype(b);
    const out_dt = out_dtype orelse dt;
    if (!isFloatDtype(dt) or !isFloatDtype(wdt) or !isFloatDtype(out_dt)) return core.refusing("loraUpAddRowMajor requires float16/bfloat16/float32 operands", error.TensorDtype);
    try requireF32(mid);

    const bsh = route.getShape(base);
    const msh = route.getShape(mid);
    const wsh = route.getShape(b);
    if (bsh.len != 3 or msh.len != 3 or wsh.len != 3) return error.TensorShape;
    if (bsh[0] <= 0 or bsh[1] <= 0 or bsh[2] <= 0 or msh[2] <= 0) return error.TensorShape;
    if (msh[0] != bsh[0] or msh[1] != bsh[1] or wsh[0] != bsh[0] or wsh[1] != msh[2] or wsh[2] != bsh[2]) return error.TensorShape;

    const g: usize = @intCast(bsh[0]);
    const l: usize = @intCast(bsh[1]);
    const n: usize = @intCast(bsh[2]);
    if (scale == 0.0) return transposeRowMajor(s, base, l, g * n, out_dt);

    const sc_t = try makeScalarF32(s, scale);
    defer _ = route.mlx_array_free(sc_t);
    const fl_t = try makeScalarI32(s, (if (round == .sushi) @as(i32, 1) else 0) | 2);
    defer _ = route.mlx_array_free(fl_t);

    const out_shape = [_]c_int{ ci(l), ci(g * n) };
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &loop_proj_def,
        &.{ base, base, mid, b, mid, mid, mid, mid, sc_t, fl_t, sc_t },
        &.{.{ .shape = &out_shape, .dt = out_dt }},
        .{ 128 * ((n + 127) / 128), g, (l + 3) / 4 },
        .{ 128, 1, 1 },
        &.{
            .{ .name = "OP", .v = 0 },
            .{ .name = "LAYOUT", .v = 2 },
            .{ .name = "GROUPED_W", .v = 1 },
            .{ .name = "TILE_M", .v = 4 },
        },
        &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt }, .{ .name = "OT", .dt = out_dt }, .{ .name = "FT", .dt = .float32 } },
        &outs,
    );
    return outs[0];
}

/// Fused 2-dispatch grouped LoRA (`loraDown` + `loraUpAddRowMajor`) emitting `[L, G * N]` directly.
pub fn loraAddRowMajor(s: S, base: A, x: A, pair: LoraPair) !A {
    const out_dt = pair.out_dtype orelse route.arrayDtype(base);
    if (!isFloatDtype(out_dt) or !isFloatDtype(route.arrayDtype(base)) or !isFloatDtype(route.arrayDtype(x))) {
        return core.refusing("loraAddRowMajor requires float16/bfloat16/float32 activation operands", error.TensorDtype);
    }
    if (!isFloatDtype(route.arrayDtype(pair.a_t)) or route.arrayDtype(pair.a_t) != route.arrayDtype(pair.b)) {
        return core.refusing("loraAddRowMajor requires matching float16/bfloat16/float32 adapter weights", error.TensorDtype);
    }
    const xsh = route.getShape(x);
    const bsh = route.getShape(base);
    const ash = route.getShape(pair.a_t);
    const pbsh = route.getShape(pair.b);
    if (xsh.len != 3 or bsh.len != 3 or ash.len != 3 or pbsh.len != 3) return error.TensorShape;
    if (xsh[0] <= 0 or xsh[1] <= 0 or xsh[2] <= 0 or bsh[2] <= 0 or ash[1] <= 0) return error.TensorShape;
    if (bsh[0] != xsh[0] or bsh[1] != xsh[1] or ash[0] != xsh[0] or pbsh[0] != xsh[0] or ash[2] != xsh[2] or pbsh[1] != ash[1] or pbsh[2] != bsh[2]) {
        return error.TensorShape;
    }

    const g: usize = @intCast(bsh[0]);
    const l: usize = @intCast(bsh[1]);
    const n: usize = @intCast(bsh[2]);
    if (pair.zero or pair.scale == 0.0) return transposeRowMajor(s, base, l, g * n, out_dt);

    const mid = try loraDown(s, x, pair.a_t);
    defer _ = route.mlx_array_free(mid);
    return loraUpAddRowMajor(s, base, mid, pair.b, pair.scale, pair.round, out_dt);
}

fn loraUpPairSwigluImpl(
    s: S,
    base_g: A,
    base_u: A,
    mid_g: A,
    mid_u: A,
    mg_stride: usize,
    mg_off: usize,
    mu_stride: usize,
    mu_off: usize,
    b_g: A,
    b_u: A,
    scale_g: f32,
    scale_u: f32,
    round_g: Round,
    round_u: Round,
    swiglu_limit: f32,
    out_dtype: types.DType,
) !A {
    const tg = route.arrayDtype(base_g);
    const tu = route.arrayDtype(base_u);
    const wg = route.arrayDtype(b_g);
    const wu = route.arrayDtype(b_u);
    if (!isFloatDtype(tg) or !isFloatDtype(tu) or !isFloatDtype(wg) or !isFloatDtype(wu) or !isFloatDtype(out_dtype)) {
        return core.refusing("loraUpPairSwiglu requires float16/bfloat16/float32 operands", error.TensorDtype);
    }
    try requireF32(mid_g);
    try requireF32(mid_u);

    const gsh = route.getShape(base_g);
    const ush = route.getShape(base_u);
    const bgsh = route.getShape(b_g);
    const bush = route.getShape(b_u);
    const mgsh = route.getShape(mid_g);
    const mush = route.getShape(mid_u);
    if (gsh.len != 2 or ush.len != 2 or bgsh.len != 2 or bush.len != 2 or mgsh.len != 2 or mush.len != 2) return error.TensorShape;
    if (gsh[0] <= 0 or gsh[1] <= 0 or bgsh[0] <= 0 or bush[0] <= 0) return error.TensorShape;
    if (ush[0] != gsh[0] or ush[1] != gsh[1] or bgsh[1] != gsh[1] or bush[1] != gsh[1]) return error.TensorShape;
    if (mgsh[0] != gsh[0] or mush[0] != gsh[0]) return error.TensorShape;
    const rg: usize = @intCast(bgsh[0]);
    const ru: usize = @intCast(bush[0]);
    if (mgsh[1] != ci(mg_stride) or mush[1] != ci(mu_stride)) return error.TensorShape;
    if (mg_off + rg > mg_stride or mu_off + ru > mu_stride) return error.TensorShape;

    const l: usize = @intCast(gsh[0]);
    const n: usize = @intCast(gsh[1]);
    const sg_t = try makeScalarF32(s, scale_g);
    defer _ = route.mlx_array_free(sg_t);
    const su_t = try makeScalarF32(s, scale_u);
    defer _ = route.mlx_array_free(su_t);
    const lim_t = try makeScalarF32(s, swiglu_limit);
    defer _ = route.mlx_array_free(lim_t);
    const flags: i32 = (if (round_g == .sushi) @as(i32, 1) else 0) | (if (round_u == .sushi) @as(i32, 2) else 0);
    const fl_t = try makeScalarI32(s, flags);
    defer _ = route.mlx_array_free(fl_t);
    const mgs_t = try makeScalarI32(s, ci(mg_stride));
    defer _ = route.mlx_array_free(mgs_t);
    const mgo_t = try makeScalarI32(s, ci(mg_off));
    defer _ = route.mlx_array_free(mgo_t);
    const mus_t = try makeScalarI32(s, ci(mu_stride));
    defer _ = route.mlx_array_free(mus_t);
    const muo_t = try makeScalarI32(s, ci(mu_off));
    defer _ = route.mlx_array_free(muo_t);

    const out_shape = [_]c_int{ ci(l), ci(n) };
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &lora_pair_swiglu_def,
        &.{ base_g, base_u, mid_g, mid_u, b_g, b_u, sg_t, su_t, lim_t, fl_t, mgs_t, mgo_t, mus_t, muo_t },
        &.{.{ .shape = &out_shape, .dt = out_dtype }},
        .{ 128 * ((n + 127) / 128), 1, (l + 3) / 4 },
        .{ 128, 1, 1 },
        &.{},
        &.{
            .{ .name = "TG", .dt = tg },
            .{ .name = "TU", .dt = tu },
            .{ .name = "WG", .dt = wg },
            .{ .name = "WU", .dt = wu },
            .{ .name = "OT", .dt = out_dtype },
        },
        &outs,
    );
    return outs[0];
}

/// Fused gate+up LoRA up-projection + `.trainer`/`.sushi` rounding + clamped SwiGLU in 1 dispatch.
/// Bit-exact to `2x loraUpAddInto(..., out_dtype) + clampedSwiglu(g, u, swiglu_limit) + astype(out_dtype)`.
pub fn loraUpPairSwiglu(
    s: S,
    base_g: A,
    base_u: A,
    mid_g: A,
    mid_u: A,
    b_g: A,
    b_u: A,
    scale_g: f32,
    scale_u: f32,
    round_g: Round,
    round_u: Round,
    swiglu_limit: f32,
    out_dtype: types.DType,
) !A {
    const mgsh = route.getShape(mid_g);
    const mush = route.getShape(mid_u);
    const bgsh = route.getShape(b_g);
    const bush = route.getShape(b_u);
    if (mgsh.len != 2 or mush.len != 2 or bgsh.len != 2 or bush.len != 2) return error.TensorShape;
    if (mgsh[1] <= 0 or mush[1] <= 0 or mgsh[1] != bgsh[0] or mush[1] != bush[0]) return error.TensorShape;
    return loraUpPairSwigluImpl(
        s,
        base_g,
        base_u,
        mid_g,
        mid_u,
        @intCast(mgsh[1]),
        0,
        @intCast(mush[1]),
        0,
        b_g,
        b_u,
        scale_g,
        scale_u,
        round_g,
        round_u,
        swiglu_limit,
        out_dtype,
    );
}

/// Zero-slice variant of `loraUpPairSwiglu` reading `mid[:, 0..r0]` (gate) and `mid[:, r0..r0+r1]` (up)
/// directly from a stacked `[L, r0 + r1]` f32 `mid` tensor with zero `mlx_slice` copies.
pub fn loraUpPairSwigluStacked(
    s: S,
    base_g: A,
    base_u: A,
    mid: A,
    r0: usize,
    b_g: A,
    b_u: A,
    scale_g: f32,
    scale_u: f32,
    round_g: Round,
    round_u: Round,
    swiglu_limit: f32,
    out_dtype: types.DType,
) !A {
    const msh = route.getShape(mid);
    const bgsh = route.getShape(b_g);
    const bush = route.getShape(b_u);
    if (msh.len != 2 or bgsh.len != 2 or bush.len != 2) return error.TensorShape;
    if (bgsh[0] <= 0 or bush[0] <= 0 or r0 != @as(usize, @intCast(bgsh[0]))) return error.TensorShape;
    const r_tot = r0 + @as(usize, @intCast(bush[0]));
    if (msh[1] != ci(r_tot)) return error.TensorShape;
    return loraUpPairSwigluImpl(
        s,
        base_g,
        base_u,
        mid,
        mid,
        r_tot,
        0,
        r_tot,
        r0,
        b_g,
        b_u,
        scale_g,
        scale_u,
        round_g,
        round_u,
        swiglu_limit,
        out_dtype,
    );
}

/// Fused LoRA up-add + RMSNorm (`[L, N]`) in 1 dispatch for `N <= 8192` (register-cached, 1 reduction
/// barrier), with clean fallback to `loraUpAdd + mlx_fast_rms_norm` for `N > 8192`.
pub fn loraUpAddRmsNorm(
    s: S,
    base: A,
    mid: A,
    b: A,
    scale: f32,
    round: Round,
    norm_w: A,
    eps: f32,
    out_dtype: types.DType,
) !A {
    const dt = route.arrayDtype(base);
    const wdt = route.arrayDtype(b);
    const nw_dt = route.arrayDtype(norm_w);
    if (!isFloatDtype(dt) or !isFloatDtype(wdt) or !isFloatDtype(nw_dt) or !isFloatDtype(out_dtype)) {
        return core.refusing("loraUpAddRmsNorm requires float16/bfloat16/float32 operands", error.TensorDtype);
    }
    try requireF32(mid);

    const bsh = route.getShape(base);
    const msh = route.getShape(mid);
    const wsh = route.getShape(b);
    const nsh = route.getShape(norm_w);
    if (bsh.len != 2 or msh.len != 2 or wsh.len != 2 or nsh.len != 1) return error.TensorShape;
    if (bsh[0] <= 0 or bsh[1] <= 0 or msh[1] <= 0) return error.TensorShape;
    if (msh[0] != bsh[0] or wsh[0] != msh[1] or wsh[1] != bsh[1] or nsh[0] != bsh[1]) return error.TensorShape;

    const l: usize = @intCast(bsh[0]);
    const n: usize = @intCast(bsh[1]);
    if (n > rmsnorm_fast_max_n) {
        const y = try loraUpAdd(s, base, mid, b, scale, round, out_dtype);
        defer _ = route.mlx_array_free(y);
        const normed = try opRmsNorm(s, y, norm_w, eps);
        if (route.arrayDtype(normed) == out_dtype) return normed;
        defer _ = route.mlx_array_free(normed);
        return opAstype(s, normed, out_dtype);
    }

    const sc_t = try makeScalarF32(s, scale);
    defer _ = route.mlx_array_free(sc_t);
    const fl_t = try makeScalarI32(s, if (round == .sushi) 1 else 0);
    defer _ = route.mlx_array_free(fl_t);
    const eps_t = try makeScalarF32(s, eps);
    defer _ = route.mlx_array_free(eps_t);

    const out_shape = [_]c_int{ ci(l), ci(n) };
    if (route.enabled and core.isStream(s) and core.isOurs(base) and core.isOurs(mid) and core.isOurs(b) and core.isOurs(norm_w) and l <= joined_rows_cap and n >= 512) {
        const ntg: usize = (n + 127) / 128;
        if (l <= core.counter_words and l * ntg <= core.counter_page_words - core.counter_words) {
            const ctr_shape = [_]c_int{core.counter_page_words};
            const scope = route.enter(s);
            defer scope.end();
            var outs: [2]A = undefined;
            try metal_def.launchCounted(
                s,
                &lora_up_rmsnorm_mt_def,
                &.{ base, mid, b, norm_w, sc_t, fl_t, eps_t },
                &.{
                    .{ .shape = &out_shape, .dt = out_dtype },
                    .{ .shape = &ctr_shape, .dt = .uint32 },
                },
                .{ 128 * ntg, l, 1 },
                .{ 128, 1, 1 },
                &.{.{ .name = "CTR_OFF", .v = core.counter_words }},
                &.{
                    .{ .name = "T", .dt = dt },
                    .{ .name = "WT", .dt = wdt },
                    .{ .name = "NW", .dt = nw_dt },
                    .{ .name = "OT", .dt = out_dtype },
                },
                &outs,
            );
            _ = route.mlx_array_free(outs[1]);
            return outs[0];
        }
    }

    const cap: c_int = if (n <= 2048) 8 else if (n <= 4096) 16 else 32;
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &lora_up_rmsnorm_def,
        &.{ base, mid, b, norm_w, sc_t, fl_t, eps_t },
        &.{.{ .shape = &out_shape, .dt = out_dtype }},
        .{ 256, l, 1 },
        .{ 256, 1, 1 },
        &.{.{ .name = "CAP", .v = cap }},
        &.{
            .{ .name = "T", .dt = dt },
            .{ .name = "WT", .dt = wdt },
            .{ .name = "NW", .dt = nw_dt },
            .{ .name = "OT", .dt = out_dtype },
        },
        &outs,
    );
    return outs[0];
}

fn validateExpand(expand: HcExpand, l: usize, n: usize) !usize {
    const xdt = route.arrayDtype(expand.x);
    if (!isFloatDtype(xdt)) return core.refusing("loraUpAddExpand requires float16/bfloat16/float32 expand stream", error.TensorDtype);
    try requireF32(expand.post);
    try requireF32(expand.comb);
    const xsh = route.getShape(expand.x);
    const psh = route.getShape(expand.post);
    const csh = route.getShape(expand.comb);
    if (xsh.len != 3 or psh.len != 2 or csh.len != 3) return error.TensorShape;
    if (xsh[0] != ci(l) or xsh[1] <= 0 or xsh[1] > ci(expand_max_hc) or xsh[2] != ci(n)) return error.TensorShape;
    if (psh[0] != ci(l) or psh[1] != xsh[1]) return error.TensorShape;
    if (csh[0] != ci(l) or csh[1] != xsh[1] or csh[2] != xsh[1]) return error.TensorShape;
    return @intCast(xsh[1]);
}

fn loraUpAddExpandDispatch(s: S, base: A, mid: A, b: A, scale: f32, round: Round, expand: HcExpand, l: usize, n: usize, hc: usize) !A {
    const dt = route.arrayDtype(base);
    const wdt = route.arrayDtype(b);
    const xdt = route.arrayDtype(expand.x);
    const sc_t = try makeScalarF32(s, scale);
    defer _ = route.mlx_array_free(sc_t);
    const fl_t = try makeScalarI32(s, if (round == .sushi) 1 else 0);
    defer _ = route.mlx_array_free(fl_t);

    const out_shape = [_]c_int{ ci(l), ci(hc), ci(n) };
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &lora_up_expand_def,
        &.{ base, mid, b, expand.x, expand.post, expand.comb, sc_t, fl_t },
        &.{.{ .shape = &out_shape, .dt = xdt }},
        .{ 128 * ((n + 127) / 128), 1, (l + 3) / 4 },
        .{ 128, 1, 1 },
        &.{.{ .name = "HC", .v = ci(hc) }},
        &.{
            .{ .name = "T", .dt = dt },
            .{ .name = "WT", .dt = wdt },
            .{ .name = "XT", .dt = xdt },
        },
        &outs,
    );
    return outs[0];
}

/// Fused LoRA up-add + hyper-connection stream expand (`[L, HC, N]`, `HC in 1..8`) in 1 dispatch.
/// Computes `y = loraUpAdd(base, mid, b, scale, round, dtype(expand.x))` in registers, then
/// `out[r, i, n] = cast<XT>(fma(post[r, i], y[r, n], sum_j fma(comb[r, j, i], x[r, j, n], acc)))`.
pub fn loraUpAddExpand(s: S, base: A, mid: A, b: A, scale: f32, round: Round, expand: HcExpand) !A {
    const dt = route.arrayDtype(base);
    const wdt = route.arrayDtype(b);
    if (!isFloatDtype(dt) or !isFloatDtype(wdt)) return core.refusing("loraUpAddExpand requires float16/bfloat16/float32 operands", error.TensorDtype);
    try requireF32(mid);

    const bsh = route.getShape(base);
    const msh = route.getShape(mid);
    const wsh = route.getShape(b);
    if (bsh.len != 2 or msh.len != 2 or wsh.len != 2) return error.TensorShape;
    if (bsh[0] <= 0 or bsh[1] <= 0 or msh[1] <= 0) return error.TensorShape;
    if (msh[0] != bsh[0] or wsh[0] != msh[1] or wsh[1] != bsh[1]) return error.TensorShape;

    const l: usize = @intCast(bsh[0]);
    const n: usize = @intCast(bsh[1]);
    const hc = try validateExpand(expand, l, n);
    return loraUpAddExpandDispatch(s, base, mid, b, scale, round, expand, l, n, hc);
}

/// Fused 2-dispatch LoRA (`loraDown` + `loraUpAddExpand`) with HC stream expand (`[L, HC, N]`).
/// When `pair.zero` or `pair.scale == 0.0`, skips `loraDown` and expands `base` directly in 1 dispatch.
pub fn loraAddExpand(s: S, base: A, x_in: A, pair: LoraPair, expand: HcExpand) !A {
    const dt = route.arrayDtype(base);
    const in_dt = route.arrayDtype(x_in);
    const xdt = route.arrayDtype(expand.x);
    if (!isFloatDtype(dt) or !isFloatDtype(in_dt) or !isFloatDtype(xdt)) {
        return core.refusing("loraAddExpand requires float16/bfloat16/float32 activation operands", error.TensorDtype);
    }
    if (pair.out_dtype) |odt| {
        if (odt != xdt) return core.refusing("loraAddExpand pair.out_dtype must match expand.x dtype", error.TensorDtype);
    }
    if (!isFloatDtype(route.arrayDtype(pair.a_t)) or route.arrayDtype(pair.a_t) != route.arrayDtype(pair.b)) {
        return core.refusing("loraAddExpand requires matching float16/bfloat16/float32 adapter weights", error.TensorDtype);
    }

    const xsh = route.getShape(x_in);
    const bsh = route.getShape(base);
    const ash = route.getShape(pair.a_t);
    const pbsh = route.getShape(pair.b);
    if (xsh.len != 2 or bsh.len != 2 or ash.len != 2 or pbsh.len != 2) return error.TensorShape;
    if (xsh[0] <= 0 or xsh[1] <= 0 or bsh[1] <= 0 or ash[0] <= 0) return error.TensorShape;
    if (bsh[0] != xsh[0] or ash[1] != xsh[1] or pbsh[0] != ash[0] or pbsh[1] != bsh[1]) return error.TensorShape;

    const l: usize = @intCast(bsh[0]);
    const n: usize = @intCast(bsh[1]);
    const hc = try validateExpand(expand, l, n);
    if (pair.zero or pair.scale == 0.0) {
        return loraUpAddExpandDispatch(s, base, expand.post, pair.b, 0.0, pair.round, expand, l, n, hc);
    }

    const mid = try loraDown(s, x_in, pair.a_t);
    defer _ = route.mlx_array_free(mid);
    return loraUpAddExpandDispatch(s, base, mid, pair.b, pair.scale, pair.round, expand, l, n, hc);
}

fn loraUpAddRopeImpl(
    s: S,
    base: A,
    mid: A,
    b: A,
    scale: f32,
    round: Round,
    freqs: A,
    pos: A,
    head_dim: usize,
    rope_dim: usize,
    out_dtype: ?types.DType,
    in_place: bool,
) !A {
    const dt = route.arrayDtype(base);
    const wdt = route.arrayDtype(b);
    const out_dt = out_dtype orelse dt;
    if (!isFloatDtype(dt) or !isFloatDtype(wdt) or !isFloatDtype(out_dt)) {
        return core.refusing("loraUpAddRope requires float16/bfloat16/float32 operands", error.TensorDtype);
    }
    try requireF32(mid);
    try requireF32(freqs);
    if (route.arrayDtype(pos) != .int32) {
        return core.refusing("loraUpAddRope requires int32 pos tensor", error.TensorDtype);
    }

    const bsh = route.getShape(base);
    const msh = route.getShape(mid);
    const wsh = route.getShape(b);
    const fsh = route.getShape(freqs);
    const psh = route.getShape(pos);
    if (bsh.len != 2 or msh.len != 2 or wsh.len != 2 or fsh.len != 1 or psh.len != 1) return error.TensorShape;
    if (bsh[0] <= 0 or bsh[1] <= 0 or msh[1] <= 0) return error.TensorShape;
    if (msh[0] != bsh[0] or wsh[0] != msh[1] or wsh[1] != bsh[1] or psh[0] != bsh[0]) return error.TensorShape;
    if (head_dim == 0 or head_dim % 2 != 0 or rope_dim == 0 or rope_dim % 2 != 0 or rope_dim > head_dim) return error.TensorShape;
    const l: usize = @intCast(bsh[0]);
    const n: usize = @intCast(bsh[1]);
    if (n % head_dim != 0 or fsh[0] != ci(rope_dim / 2)) return error.TensorShape;

    const sc_t = try makeScalarF32(s, scale);
    defer _ = route.mlx_array_free(sc_t);
    const fl_t = try makeScalarI32(s, if (round == .sushi) 1 else 0);
    defer _ = route.mlx_array_free(fl_t);
    const hd_t = try makeScalarI32(s, ci(head_dim));
    defer _ = route.mlx_array_free(hd_t);
    const rd_t = try makeScalarI32(s, ci(rope_dim));
    defer _ = route.mlx_array_free(rd_t);

    const into: ?A = if (in_place and canWriteInto(s, base, out_dt)) base else null;
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &lora_up_rope_def,
        &.{ base, mid, b, freqs, pos, sc_t, fl_t, hd_t, rd_t },
        &.{.{ .shape = bsh, .dt = out_dt, .into = into }},
        .{ 128 * ((n + 127) / 128), 1, (l + 3) / 4 },
        .{ 128, 1, 1 },
        &.{},
        &.{
            .{ .name = "T", .dt = dt },
            .{ .name = "WT", .dt = wdt },
            .{ .name = "OT", .dt = out_dt },
        },
        &outs,
    );
    return outs[0];
}

/// Fused 2D LoRA up-add + adjacent-pair tail-RoPE (`[L, H * head_dim]`) in 1 dispatch, bit-exact to
/// `loraUpAdd(..., out_dtype)` followed by `ropeTailInPlace` (fresh output).
pub fn loraUpAddRope(
    s: S,
    base: A,
    mid: A,
    b: A,
    scale: f32,
    round: Round,
    freqs: A,
    pos: A,
    head_dim: usize,
    rope_dim: usize,
    out_dtype: ?types.DType,
) !A {
    return loraUpAddRopeImpl(s, base, mid, b, scale, round, freqs, pos, head_dim, rope_dim, out_dtype, false);
}

/// In-place variant of `loraUpAddRope` writing directly over `base` when `out_dt == dtype(base)` and `base`
/// is a sole-owned row-contiguous Cooler tensor (0-B output allocation; safe because partner exchange stays in registers).
pub fn loraUpAddRopeInto(
    s: S,
    base: A,
    mid: A,
    b: A,
    scale: f32,
    round: Round,
    freqs: A,
    pos: A,
    head_dim: usize,
    rope_dim: usize,
    out_dtype: ?types.DType,
) !A {
    return loraUpAddRopeImpl(s, base, mid, b, scale, round, freqs, pos, head_dim, rope_dim, out_dtype, true);
}

// ── Public fused workspace entry ops ──

/// Single-pass vectorized `entry_norm_concat` emitting both `cat: [L, hc, 2*D]` (or `[L, 2*D]`)
/// and `stats: [L, hc, 3]` (`[rms_s, rms_a, s_scale]` in `.float32`).
/// Optional `norm_s_w`/`norm_a_w` MUST be `.float32`; `fallback_f32` avoids dummy allocation when null.
pub fn entryNormConcat(
    s: S,
    anchor: A,
    prev: A,
    norm_s_w: ?A,
    norm_a_w: ?A,
    out_dtype: types.DType,
    s_hat_mode: SHatMode,
    eps: f32,
    fallback_f32: ?A,
) !EntryNormResult {
    const dt = route.arrayDtype(anchor);
    if (!isFloatDtype(dt) or route.arrayDtype(prev) != dt or !isFloatDtype(out_dtype)) return core.refusing("entryNormConcat requires matching float16/bfloat16/float32 operands", error.TensorDtype);
    if (!sameShape(anchor, prev)) return error.TensorShape;
    const sh = try parseStreamShape(anchor);
    const ns_mode = try normWeightMode(norm_s_w, sh.hc, sh.d);
    const na_mode = try normWeightMode(norm_a_w, sh.hc, sh.d);

    const a3 = try asStream3(s, anchor, sh);
    defer _ = route.mlx_array_free(a3);
    const p3 = try asStream3(s, prev, sh);
    defer _ = route.mlx_array_free(p3);

    const fb: A = if (fallback_f32) |f| blk: {
        try requireF32(f);
        break :blk f;
    } else a3;
    const nsw = norm_s_w orelse fb;
    const naw = norm_a_w orelse fb;
    const nw_dt = route.arrayDtype(nsw);
    const naw_dt = route.arrayDtype(naw);

    const eps_t = try makeScalarF32(s, eps);
    defer _ = route.mlx_array_free(eps_t);
    const modes_u: u32 = ns_mode | (na_mode << 2) | (if (s_hat_mode == .mul_ref_rms) @as(u32, 16) else 0);
    const modes_t = try makeScalarI32(s, @bitCast(modes_u));
    defer _ = route.mlx_array_free(modes_t);

    const cat_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(2 * sh.d) };
    const stats_shape = [_]c_int{ ci(sh.l), ci(sh.hc), 3 };
    var outs: [2]A = undefined;
    try metal_def.launch(
        s,
        &entry_norm_concat_def,
        &.{ a3, p3, nsw, naw, eps_t, modes_t },
        &.{
            .{ .shape = &cat_shape, .dt = out_dtype },
            .{ .shape = &stats_shape, .dt = .float32 },
        },
        .{ 256, sh.hc, sh.l },
        .{ 256, 1, 1 },
        &.{},
        &.{
            .{ .name = "T", .dt = dt },
            .{ .name = "OT", .dt = out_dtype },
            .{ .name = "NSW", .dt = nw_dt },
            .{ .name = "NAW", .dt = naw_dt },
        },
        &outs,
    );
    if (!sh.was_2d) return .{ .cat = outs[0], .stats = outs[1] };
    errdefer _ = route.mlx_array_free(outs[1]);
    defer _ = route.mlx_array_free(outs[0]);
    const cat2 = try opReshape(s, outs[0], &.{ ci(sh.l), ci(2 * sh.d) });
    return .{ .cat = cat2, .stats = outs[1] };
}

/// Computes Stage 1 `acc: [L, hc, D]` (`.float32`) and `part_ss: [L, hc, n_tiles]` for
/// `v4` `delta_rms_match` via full-GPU `up_proj_ss` (`TILE_M = 1` for `L <= 32`, `TILE_M = 4`
/// for `L > 32`), preserving full `f32` `mid` and `f32` accumulation across every weight dtype
/// (zero down-casting, zero weight copy, zero transpose/contiguous copy).
fn deltaRmsStage1(
    s: S,
    mid: A,
    b: A,
    wdt: types.DType,
    grouped_b: bool,
    sh: Shape3,
) !struct { acc: A, part_ss: A } {
    const out_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(sh.d) };
    const n_tiles: usize = (sh.d + 127) / 128;
    const tile_m: usize = if (sh.l > joined_rows_cap) 4 else 1;
    const hc_t = try makeScalarI32(s, ci(sh.hc));
    defer _ = route.mlx_array_free(hc_t);
    const pss_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(n_tiles) };
    var st1: [2]A = undefined;
    try metal_def.launch(
        s,
        &up_proj_ss_def,
        &.{ mid, b, hc_t },
        &.{
            .{ .shape = &out_shape, .dt = .float32 },
            .{ .shape = &pss_shape, .dt = .float32 },
        },
        .{ 128 * n_tiles, sh.hc, (sh.l + tile_m - 1) / tile_m },
        .{ 128, 1, 1 },
        &.{
            .{ .name = "GROUPED_W", .v = @intFromBool(grouped_b) },
            .{ .name = "TILE_M", .v = ci(tile_m) },
        },
        &.{.{ .name = "WT", .dt = wdt }},
        &st1,
    );
    return .{ .acc = st1[0], .part_ss = st1[1] };
}

const EntryUpSpec = struct {
    dt: types.DType,
    wdt: types.DType,
    sh: Shape3,
    grouped_b: bool,
    flags: u32,
};

fn validateEntryUpMix(anchor: A, prev: A, stats: A, mid: A, e: EntryBuffers) !EntryUpSpec {
    const dt = route.arrayDtype(anchor);
    const wdt = route.arrayDtype(e.b);
    if (!isFloatDtype(dt) or route.arrayDtype(prev) != dt or !isFloatDtype(wdt)) return core.refusing("entryUpMix requires float16/bfloat16/float32 operands", error.TensorDtype);
    try requireF32(stats);
    try requireF32(mid);
    if (!sameShape(anchor, prev)) return error.TensorShape;
    const sh = try parseStreamShape(anchor);
    const gs_hc = try gatePerHc(e.gs, sh.hc, sh.d);
    const gm_hc = try gatePerHc(e.gm, sh.hc, sh.d);
    const norm_mode = try normWeightMode(e.norm_s_w, sh.hc, sh.d);

    const bsh = route.getShape(e.b);
    const msh = route.getShape(mid);
    const ssh = route.getShape(stats);
    if (msh.len != 3 or msh[0] != ci(sh.l) or (msh[1] != ci(sh.hc) and msh[1] != 1) or msh[2] <= 0) return error.TensorShape;
    if (ssh.len != 3 or ssh[0] != ci(sh.l) or ssh[1] != ci(sh.hc) or ssh[2] != 3) return error.TensorShape;
    const grouped_b = bsh.len == 3;
    if (grouped_b) {
        if (bsh[0] != ci(sh.hc) or bsh[1] != msh[2] or bsh[2] != ci(sh.d)) return error.TensorShape;
    } else if (bsh.len == 2) {
        if (bsh[0] != msh[2] or bsh[1] != ci(sh.d)) return error.TensorShape;
    } else return error.TensorShape;

    var flags: u32 = 0;
    if (e.s_hat_mode == .mul_ref_rms) flags |= 1;
    if (e.gs_is_tanh) flags |= 2;
    if (gs_hc) flags |= 4;
    if (gm_hc) flags |= 8;
    flags |= (norm_mode & 3) << 4;

    return .{ .dt = dt, .wdt = wdt, .sh = sh, .grouped_b = grouped_b, .flags = flags };
}

/// Fused workspace entry up-projection + mix (`mid @ b` + `T(af + g_s * (s_hat - af) + gm * delta)`)
/// using precomputed `stats: [L, hc, 3]`: zero `delta` DRAM buffer and zero RMS recomputation.
pub fn entryUpMix(s: S, anchor: A, prev: A, stats: A, mid: A, e: EntryBuffers) !A {
    const sp = try validateEntryUpMix(anchor, prev, stats, mid, e);
    const sh = sp.sh;
    const dt = sp.dt;
    const wdt = sp.wdt;

    const a3_owned: ?A = if (sh.was_2d) try opReshape(s, anchor, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (a3_owned) |a| {
        _ = route.mlx_array_free(a);
    };
    const a3: A = a3_owned orelse anchor;
    const p3_owned: ?A = if (sh.was_2d) try opReshape(s, prev, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (p3_owned) |p| {
        _ = route.mlx_array_free(p);
    };
    const p3: A = p3_owned orelse prev;

    const fl_t = try makeScalarI32(s, @bitCast(sp.flags));
    defer _ = route.mlx_array_free(fl_t);

    const out_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(sh.d) };
    var outs: [1]A = undefined;
    if (e.delta_rms_match) {
        const st1 = try deltaRmsStage1(s, mid, e.b, wdt, sp.grouped_b, sh);
        defer _ = route.mlx_array_free(st1.acc);
        defer _ = route.mlx_array_free(st1.part_ss);
        const eps_t = try makeScalarF32(s, e.eps);
        defer _ = route.mlx_array_free(eps_t);
        try metal_def.launch(
            s,
            &up_mix_rms_def,
            &.{ a3, p3, st1.acc, st1.part_ss, e.gs, e.gm, e.norm_s_w orelse e.gs, stats, fl_t, eps_t },
            &.{.{ .shape = &out_shape, .dt = dt }},
            .{ 256, sh.hc, sh.l },
            .{ 256, 1, 1 },
            &.{.{ .name = "MODE", .v = 0 }},
            &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = dt } },
            &outs,
        );
    } else {
        const sc_t = try makeScalarF32(s, 0.0);
        defer _ = route.mlx_array_free(sc_t);
        try metal_def.launch(
            s,
            &loop_proj_def,
            &.{ a3, p3, mid, e.b, e.gs, e.gm, e.norm_s_w orelse e.gs, stats, sc_t, fl_t, sc_t },
            &.{.{ .shape = &out_shape, .dt = dt }},
            .{ 128 * ((sh.d + 127) / 128), sh.hc, (sh.l + 3) / 4 },
            .{ 128, 1, 1 },
            &.{
                .{ .name = "OP", .v = 1 },
                .{ .name = "LAYOUT", .v = 1 },
                .{ .name = "GROUPED_W", .v = @intFromBool(sp.grouped_b) },
                .{ .name = "TILE_M", .v = 4 },
            },
            &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt }, .{ .name = "OT", .dt = dt }, .{ .name = "FT", .dt = .float32 } },
            &outs,
        );
    }
    if (!sh.was_2d) return outs[0];
    defer _ = route.mlx_array_free(outs[0]);
    return opReshape(s, outs[0], &.{ ci(sh.l), ci(sh.d) });
}

/// Direct-destination variant of `entryUpMix`: writes `L * hc * D` output elements directly into the start of
/// pre-allocated sole Cooler buffer `out` (`size(out) >= L * hc * D`, `dtype(out) == dtype(anchor)`) via
/// `metal_def.launchInPlace` using the exact same precompiled PSOs (zero intermediate allocation, zero GPU copy).
/// Returns `false` without mutating `out` when `s` is not the Cooler stream or `out` is not sole/row-contiguous.
pub fn entryUpMixInto(s: S, out: A, anchor: A, prev: A, stats: A, mid: A, e: EntryBuffers) !bool {
    const sp = try validateEntryUpMix(anchor, prev, stats, mid, e);
    const sh = sp.sh;
    const dt = sp.dt;
    const wdt = sp.wdt;
    const n_elems = sh.l * sh.hc * sh.d;
    if (out.ctx == null) return error.TensorShape;
    if (route.arrayDtype(out) != dt) return core.refusing("entryUpMixInto destination dtype must match anchor", error.TensorDtype);
    if (route.arraySize(out) < n_elems) return error.TensorShape;

    const a3_owned: ?A = if (sh.was_2d) try opReshape(s, anchor, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (a3_owned) |a| {
        _ = route.mlx_array_free(a);
    };
    const a3: A = a3_owned orelse anchor;
    const p3_owned: ?A = if (sh.was_2d) try opReshape(s, prev, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (p3_owned) |p| {
        _ = route.mlx_array_free(p);
    };
    const p3: A = p3_owned orelse prev;

    const out_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(sh.d) };
    if (!canWriteDest(s, out, n_elems, dt)) return false;
    const aliases_in = sharesStore(out, a3) or sharesStore(out, p3);
    if (aliases_in and !std.mem.eql(c_int, route.getShape(out), &out_shape)) return false;

    const fl_t = try makeScalarI32(s, @bitCast(sp.flags));
    defer _ = route.mlx_array_free(fl_t);

    if (e.delta_rms_match) {
        const st1 = try deltaRmsStage1(s, mid, e.b, wdt, sp.grouped_b, sh);
        defer _ = route.mlx_array_free(st1.acc);
        defer _ = route.mlx_array_free(st1.part_ss);
        const eps_t = try makeScalarF32(s, e.eps);
        defer _ = route.mlx_array_free(eps_t);
        const ins = [_]A{ a3, p3, st1.acc, st1.part_ss, e.gs, e.gm, e.norm_s_w orelse e.gs, stats, fl_t, eps_t };
        if (aliases_in) {
            var outs: [1]A = undefined;
            try metal_def.launch(
                s,
                &up_mix_rms_def,
                &ins,
                &.{.{ .shape = &out_shape, .dt = dt, .into = out }},
                .{ 256, sh.hc, sh.l },
                .{ 256, 1, 1 },
                &.{.{ .name = "MODE", .v = 0 }},
                &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = dt } },
                &outs,
            );
            _ = route.mlx_array_free(outs[0]);
            return true;
        }
        return metal_def.launchInPlace(
            s,
            &up_mix_rms_def,
            &ins,
            &.{.{ .shape = &out_shape, .dt = dt }},
            .{ 256, sh.hc, sh.l },
            .{ 256, 1, 1 },
            &.{.{ .name = "MODE", .v = 0 }},
            &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = dt } },
            &.{out},
        );
    }
    const sc_t = try makeScalarF32(s, 0.0);
    defer _ = route.mlx_array_free(sc_t);
    const ins = [_]A{ a3, p3, mid, e.b, e.gs, e.gm, e.norm_s_w orelse e.gs, stats, sc_t, fl_t, sc_t };
    const tmpls = [_]metal_def.Tmpl{
        .{ .name = "OP", .v = 1 },
        .{ .name = "LAYOUT", .v = 1 },
        .{ .name = "GROUPED_W", .v = @intFromBool(sp.grouped_b) },
        .{ .name = "TILE_M", .v = 4 },
    };
    const dts = [_]metal_def.TDtype{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt }, .{ .name = "OT", .dt = dt }, .{ .name = "FT", .dt = .float32 } };
    if (aliases_in) {
        var outs: [1]A = undefined;
        try metal_def.launch(
            s,
            &loop_proj_def,
            &ins,
            &.{.{ .shape = &out_shape, .dt = dt, .into = out }},
            .{ 128 * ((sh.d + 127) / 128), sh.hc, (sh.l + 3) / 4 },
            .{ 128, 1, 1 },
            &tmpls,
            &dts,
            &outs,
        );
        _ = route.mlx_array_free(outs[0]);
        return true;
    }
    return metal_def.launchInPlace(
        s,
        &loop_proj_def,
        &ins,
        &.{.{ .shape = &out_shape, .dt = dt }},
        .{ 128 * ((sh.d + 127) / 128), sh.hc, (sh.l + 3) / 4 },
        .{ 128, 1, 1 },
        &tmpls,
        &dts,
        &.{out},
    );
}

/// Fused 3-dispatch workspace entry: `entryNormConcat` -> `loraDownStream` -> `entryUpMix`.
/// Zero `delta` DRAM buffer, zero RMS recomputation, zero transposes, zero per-call weight casts.
pub fn entryApply(s: S, anchor: A, prev: A, e: EntryBuffers) !A {
    const act_dt = route.arrayDtype(anchor);
    const wdt = route.arrayDtype(e.a_t);
    if (!isFloatDtype(act_dt) or route.arrayDtype(prev) != act_dt) return core.refusing("entryApply requires matching float16/bfloat16/float32 streams", error.TensorDtype);
    if (!isFloatDtype(wdt) or route.arrayDtype(e.b) != wdt) return core.refusing("entryApply requires matching float16/bfloat16/float32 entry weights", error.TensorDtype);
    if (!sameShape(anchor, prev)) return error.TensorShape;
    try requireF32(e.gs);
    try requireF32(e.gm);
    const sh = try parseStreamShape(anchor);

    const a3_owned: ?A = if (sh.was_2d) try opReshape(s, anchor, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (a3_owned) |a| {
        _ = route.mlx_array_free(a);
    };
    const a3: A = a3_owned orelse anchor;
    const p3_owned: ?A = if (sh.was_2d) try opReshape(s, prev, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (p3_owned) |p| {
        _ = route.mlx_array_free(p);
    };
    const p3: A = p3_owned orelse prev;

    // Keep cat in wdt (f32 for f32 weights, bf16/f16 for native weights) so f32 weights
    // preserve exact f32 reference precision with a single round to activation dtype at the output.
    const cat_dt: types.DType = wdt;
    const norm = try entryNormConcat(s, a3, p3, e.norm_s_w, e.norm_a_w, cat_dt, e.s_hat_mode, e.eps, e.gs);
    defer norm.deinit();

    const mid = try loraDownStream(s, norm.cat, e.a_t);
    defer _ = route.mlx_array_free(mid);

    const out3 = try entryUpMix(s, a3, p3, norm.stats, mid, e);
    if (!sh.was_2d) return out3;
    defer _ = route.mlx_array_free(out3);
    return opReshape(s, out3, &.{ ci(sh.l), ci(sh.d) });
}

/// Direct-destination variant of `entryApply`: writes the final `[L, hc, D]` (or `[L, D]`) stream directly
/// into pre-allocated sole Cooler buffer `out` via `entryUpMixInto` (zero intermediate output allocation,
/// zero trailing GPU copy). Returns `false` before launching any dispatch if `out` is not eligible.
pub fn entryApplyInto(s: S, out: A, anchor: A, prev: A, e: EntryBuffers) !bool {
    const act_dt = route.arrayDtype(anchor);
    const wdt = route.arrayDtype(e.a_t);
    if (!isFloatDtype(act_dt) or route.arrayDtype(prev) != act_dt or out.ctx == null or route.arrayDtype(out) != act_dt)
        return core.refusing("entryApplyInto requires matching float16/bfloat16/float32 streams", error.TensorDtype);
    if (!isFloatDtype(wdt) or route.arrayDtype(e.b) != wdt)
        return core.refusing("entryApplyInto requires matching float16/bfloat16/float32 entry weights", error.TensorDtype);
    if (!sameShape(anchor, prev)) return error.TensorShape;
    try requireF32(e.gs);
    try requireF32(e.gm);
    const sh = try parseStreamShape(anchor);
    const n_elems = sh.l * sh.hc * sh.d;
    if (route.arraySize(out) < n_elems) return error.TensorShape;

    const a3_owned: ?A = if (sh.was_2d) try opReshape(s, anchor, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (a3_owned) |a| {
        _ = route.mlx_array_free(a);
    };
    const a3: A = a3_owned orelse anchor;
    const p3_owned: ?A = if (sh.was_2d) try opReshape(s, prev, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (p3_owned) |p| {
        _ = route.mlx_array_free(p);
    };
    const p3: A = p3_owned orelse prev;

    if (!canWriteDest(s, out, n_elems, act_dt)) return false;
    const out_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(sh.d) };
    if ((sharesStore(out, a3) or sharesStore(out, p3)) and !std.mem.eql(c_int, route.getShape(out), &out_shape)) return false;

    const cat_dt: types.DType = wdt;
    const norm = try entryNormConcat(s, a3, p3, e.norm_s_w, e.norm_a_w, cat_dt, e.s_hat_mode, e.eps, e.gs);
    defer norm.deinit();

    const mid = try loraDownStream(s, norm.cat, e.a_t);
    defer _ = route.mlx_array_free(mid);

    return entryUpMixInto(s, out, a3, p3, norm.stats, mid, e);
}

// ── Public fused cross-pass mixer ops ──

/// Single-pass vectorized zero-centered RMSNorm: `cast<out_dtype>((f32(x) / rms(f32(x))) * (1 + w))`.
pub fn rmsNormOnePlus(s: S, x: A, norm_w: ?A, out_dtype: types.DType, eps: f32, fallback_f32: ?A) !A {
    const dt = route.arrayDtype(x);
    if (!isFloatDtype(dt) or !isFloatDtype(out_dtype)) return core.refusing("rmsNormOnePlus requires float16/bfloat16/float32 operands", error.TensorDtype);
    const sh = try parseStreamShape(x);
    const norm_mode = try normWeightMode(norm_w, sh.hc, sh.d);

    const x3 = try asStream3(s, x, sh);
    defer _ = route.mlx_array_free(x3);

    const w_buf: A = if (norm_w) |w|
        w
    else if (fallback_f32) |f| blk: {
        try requireF32(f);
        break :blk f;
    } else x3;
    const w_dt = route.arrayDtype(w_buf);

    const eps_t = try makeScalarF32(s, eps);
    defer _ = route.mlx_array_free(eps_t);
    const zero_t = try makeScalarF32(s, 0.0);
    defer _ = route.mlx_array_free(zero_t);
    const mode_t = try makeScalarI32(s, @bitCast(norm_mode));
    defer _ = route.mlx_array_free(mode_t);

    const out_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(sh.d) };
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &loop_proj_def,
        &.{ x3, x3, w_buf, x3, w_buf, w_buf, w_buf, w_buf, zero_t, mode_t, eps_t },
        &.{.{ .shape = &out_shape, .dt = out_dtype }},
        .{ 256, sh.hc, sh.l },
        .{ 256, 1, 1 },
        &.{
            .{ .name = "OP", .v = 4 },
            .{ .name = "LAYOUT", .v = 1 },
            .{ .name = "GROUPED_W", .v = 0 },
            .{ .name = "TILE_M", .v = 1 },
        },
        &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = dt }, .{ .name = "OT", .dt = out_dtype }, .{ .name = "FT", .dt = w_dt } },
        &outs,
    );
    if (!sh.was_2d) return outs[0];
    defer _ = route.mlx_array_free(outs[0]);
    return opReshape(s, outs[0], &.{ ci(sh.l), ci(sh.d) });
}

fn crossUpMixImpl(s: S, h_cur: A, mid: A, b: A, one_plus_dk: A, gamma: A, in_place: bool, opts: CrossUpOpts) !A {
    const dt = route.arrayDtype(h_cur);
    const wdt = route.arrayDtype(b);
    if (!isFloatDtype(dt) or !isFloatDtype(wdt)) return core.refusing("crossUpMix requires float16/bfloat16/float32 operands", error.TensorDtype);
    try requireF32(mid);
    const sh = try parseStreamShape(h_cur);
    const dk_mode = try crossCoeffMode(one_plus_dk, sh.hc, sh.d);
    const gm_mode = try crossCoeffMode(gamma, sh.hc, sh.d);

    const msh = route.getShape(mid);
    if (msh.len != 3 or msh[0] != ci(sh.l) or (msh[1] != ci(sh.hc) and msh[1] != 1) or msh[2] <= 0) return error.TensorShape;
    const bsh = route.getShape(b);
    const grouped_b = bsh.len == 3;
    if (grouped_b) {
        if (bsh[0] != ci(sh.hc) or bsh[1] != msh[2] or bsh[2] != ci(sh.d)) return error.TensorShape;
    } else if (bsh.len == 2) {
        if (bsh[0] != msh[2] or bsh[1] != ci(sh.d)) return error.TensorShape;
    } else return error.TensorShape;

    // Evaluate in-place eligibility before creating any temporary views so sole-owned `h_cur`
    // keeps `store.refs == 1` when `!sh.was_2d`.
    const into: ?A = if (in_place and !sh.was_2d and canWriteInto(s, h_cur, dt)) h_cur else null;
    const h3_owned: ?A = if (sh.was_2d) try opReshape(s, h_cur, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (h3_owned) |h| {
        _ = route.mlx_array_free(h);
    };
    const h3: A = h3_owned orelse h_cur;

    const fl_t = try makeScalarI32(s, @bitCast(dk_mode | (gm_mode << 2)));
    defer _ = route.mlx_array_free(fl_t);

    const out_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(sh.d) };
    var outs: [1]A = undefined;
    if (opts.delta_rms_match) {
        const st1 = try deltaRmsStage1(s, mid, b, wdt, grouped_b, sh);
        defer _ = route.mlx_array_free(st1.acc);
        defer _ = route.mlx_array_free(st1.part_ss);
        const eps_t = try makeScalarF32(s, opts.eps);
        defer _ = route.mlx_array_free(eps_t);
        try metal_def.launch(
            s,
            &up_mix_rms_def,
            &.{ h3, h3, st1.acc, st1.part_ss, one_plus_dk, gamma, mid, mid, fl_t, eps_t },
            &.{.{ .shape = &out_shape, .dt = dt, .into = into }},
            .{ 256, sh.hc, sh.l },
            .{ 256, 1, 1 },
            &.{.{ .name = "MODE", .v = 1 }},
            &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = dt } },
            &outs,
        );
    } else {
        const sc_t = try makeScalarF32(s, 0.0);
        defer _ = route.mlx_array_free(sc_t);
        try metal_def.launch(
            s,
            &loop_proj_def,
            &.{ h3, h3, mid, b, one_plus_dk, gamma, mid, mid, sc_t, fl_t, sc_t },
            &.{.{ .shape = &out_shape, .dt = dt, .into = into }},
            .{ 128 * ((sh.d + 127) / 128), sh.hc, (sh.l + 3) / 4 },
            .{ 128, 1, 1 },
            &.{
                .{ .name = "OP", .v = 2 },
                .{ .name = "LAYOUT", .v = 1 },
                .{ .name = "GROUPED_W", .v = @intFromBool(grouped_b) },
                .{ .name = "TILE_M", .v = 4 },
            },
            &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt }, .{ .name = "OT", .dt = dt }, .{ .name = "FT", .dt = .float32 } },
            &outs,
        );
    }
    if (!sh.was_2d) return outs[0];
    defer _ = route.mlx_array_free(outs[0]);
    return opReshape(s, outs[0], &.{ ci(sh.l), ci(sh.d) });
}

/// Fused cross-pass up-projection + residual mix (`mid @ b` + `one_plus_dk * h_cur + gamma * delta`),
/// reusing `OP=2` so callers with flattened multi-stream down-projections pay zero extra kernels.
pub fn crossUpMix(s: S, h_cur: A, mid: A, b: A, one_plus_dk: A, gamma: A) !A {
    return crossUpMixImpl(s, h_cur, mid, b, one_plus_dk, gamma, false, .{});
}

/// Fused cross-pass up-projection + residual mix with optional `v4` `delta_rms_match`.
pub fn crossUpMixWith(s: S, h_cur: A, mid: A, b: A, one_plus_dk: A, gamma: A, opts: CrossUpOpts) !A {
    return crossUpMixImpl(s, h_cur, mid, b, one_plus_dk, gamma, false, opts);
}

/// Fused cross-pass up-projection + residual mix writing in place over `h_cur` when eligible.
pub fn crossUpMixInto(s: S, h_cur: A, mid: A, b: A, one_plus_dk: A, gamma: A) !A {
    return crossUpMixImpl(s, h_cur, mid, b, one_plus_dk, gamma, true, .{});
}

/// Fused cross-pass up-projection + residual mix with optional `v4` `delta_rms_match`, writing in place over `h_cur` when eligible.
pub fn crossUpMixIntoWith(s: S, h_cur: A, mid: A, b: A, one_plus_dk: A, gamma: A, opts: CrossUpOpts) !A {
    return crossUpMixImpl(s, h_cur, mid, b, one_plus_dk, gamma, true, opts);
}

fn crossMixImpl(s: S, h_cur: A, m_src: A, p: CrossMixBuffers, in_place: bool) !A {
    const dt = route.arrayDtype(h_cur);
    const wdt = route.arrayDtype(p.a_t);
    if (!isFloatDtype(dt) or route.arrayDtype(m_src) != dt) return core.refusing("crossMix requires matching float16/bfloat16/float32 streams", error.TensorDtype);
    if (!isFloatDtype(wdt) or route.arrayDtype(p.b) != wdt) return core.refusing("crossMix requires matching float16/bfloat16/float32 weights", error.TensorDtype);
    if (!sameShape(h_cur, m_src)) return error.TensorShape;
    const sh = try parseStreamShape(h_cur);

    const u_dt: types.DType = wdt;
    const u = blk: {
        const m3 = try asStream3(s, m_src, sh);
        defer _ = route.mlx_array_free(m3);
        break :blk try rmsNormOnePlus(s, m3, p.norm_w, u_dt, p.eps, p.one_plus_dk);
    };
    defer _ = route.mlx_array_free(u);

    const mid = try loraDownStream(s, u, p.a_t);
    defer _ = route.mlx_array_free(mid);

    return crossUpMixImpl(s, h_cur, mid, p.b, p.one_plus_dk, p.gamma, in_place, .{ .delta_rms_match = p.delta_rms_match, .eps = p.eps });
}

/// Fused 3-dispatch cross-pass residual mixer (`rmsNormOnePlus` -> `loraDownStream` -> `cross_up_mix`).
pub fn crossMix(s: S, h_cur: A, m_src: A, p: CrossMixBuffers) !A {
    return crossMixImpl(s, h_cur, m_src, p, false);
}

/// Fused 3-dispatch cross-pass residual mixer writing in place over `h_cur` when eligible (0-B output allocation).
pub fn crossMixInto(s: S, h_cur: A, m_src: A, p: CrossMixBuffers) !A {
    return crossMixImpl(s, h_cur, m_src, p, true);
}

// ── Public single-pass vectorized LoopCD-Hidden ──

/// LoopCD-Hidden with per-row `thinking_mask` (per-stream RMS, `eps = 1e-6`).
pub fn loopCdHidden(s: S, final_h: A, ref_h: A, omega: f32, thinking_mask: u32) !A {
    return loopCdHiddenMode(s, final_h, ref_h, omega, thinking_mask, .per_stream, 1e-6);
}

/// Direct-destination LoopCD-Hidden with per-row `thinking_mask` (per-stream RMS, `eps = 1e-6`).
pub fn loopCdHiddenInto(s: S, out: A, final_h: A, ref_h: A, omega: f32, thinking_mask: u32) !bool {
    return loopCdHiddenModeInto(s, out, final_h, ref_h, omega, thinking_mask, .per_stream, 1e-6);
}

/// LoopCD-Hidden with configurable RMS scope (`.per_stream` over `dim` or `.global` over `hc * dim`).
/// Short-circuits on host with 0 GPU dispatches when `omega == 0` or `thinking_mask == 0`.
pub fn loopCdHiddenMode(s: S, final_h: A, ref_h: A, omega: f32, thinking_mask: u32, rms_mode: CdRmsMode, eps: f32) !A {
    const dt = route.arrayDtype(final_h);
    if (!isFloatDtype(dt) or route.arrayDtype(ref_h) != dt) return core.refusing("loopCdHidden requires matching float16/bfloat16/float32 streams", error.TensorDtype);
    if (!sameShape(final_h, ref_h)) return error.TensorShape;
    const sh = try parseStreamShape(final_h);

    if (omega == 0.0 or thinking_mask == 0) return opShare(final_h);

    const s_dim: usize = if (rms_mode == .per_stream) sh.hc else 1;
    const w_dim: usize = if (rms_mode == .per_stream) sh.d else sh.hc * sh.d;
    const need_reshape = sh.was_2d or rms_mode != .per_stream;

    const f3_owned: ?A = if (need_reshape) try opReshape(s, final_h, &.{ ci(sh.l), ci(s_dim), ci(w_dim) }) else null;
    defer if (f3_owned) |f| {
        _ = route.mlx_array_free(f);
    };
    const f3: A = f3_owned orelse final_h;
    const r3_owned: ?A = if (need_reshape) try opReshape(s, ref_h, &.{ ci(sh.l), ci(s_dim), ci(w_dim) }) else null;
    defer if (r3_owned) |r| {
        _ = route.mlx_array_free(r);
    };
    const r3: A = r3_owned orelse ref_h;

    const eps_t = try makeScalarF32(s, eps);
    defer _ = route.mlx_array_free(eps_t);
    const omega_t = try makeScalarF32(s, omega);
    defer _ = route.mlx_array_free(omega_t);
    const mask_t = try makeScalarI32(s, @bitCast(thinking_mask));
    defer _ = route.mlx_array_free(mask_t);

    const out_shape = [_]c_int{ ci(sh.l), ci(s_dim), ci(w_dim) };
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &loop_proj_def,
        &.{ f3, r3, f3, f3, f3, f3, f3, f3, omega_t, mask_t, eps_t },
        &.{.{ .shape = &out_shape, .dt = dt }},
        .{ 256, s_dim, sh.l },
        .{ 256, 1, 1 },
        &.{
            .{ .name = "OP", .v = 5 },
            .{ .name = "LAYOUT", .v = 1 },
            .{ .name = "GROUPED_W", .v = 0 },
            .{ .name = "TILE_M", .v = 1 },
        },
        &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = dt }, .{ .name = "OT", .dt = dt }, .{ .name = "FT", .dt = dt } },
        &outs,
    );
    if (!need_reshape) return outs[0];
    defer _ = route.mlx_array_free(outs[0]);
    if (sh.was_2d) return opReshape(s, outs[0], &.{ ci(sh.l), ci(sh.d) });
    return opReshape(s, outs[0], &.{ ci(sh.l), ci(sh.hc), ci(sh.d) });
}

/// Direct-destination variant of `loopCdHiddenMode`: writes `L * hc * D` output elements directly into
/// pre-allocated sole Cooler buffer `out` via `metal_def.launchInPlace` using the exact same precompiled
/// `OP=5` PSO (zero intermediate allocation, zero trailing GPU copy). When `omega == 0` or `thinking_mask == 0`,
/// short-circuits with 0 dispatches if `out` aliases `final_h`, or copies `final_h` into `out` via `OP=5`.
pub fn loopCdHiddenModeInto(s: S, out: A, final_h: A, ref_h: A, omega: f32, thinking_mask: u32, rms_mode: CdRmsMode, eps: f32) !bool {
    const dt = route.arrayDtype(final_h);
    if (!isFloatDtype(dt) or route.arrayDtype(ref_h) != dt or out.ctx == null or route.arrayDtype(out) != dt)
        return core.refusing("loopCdHiddenInto requires matching float16/bfloat16/float32 streams", error.TensorDtype);
    if (!sameShape(final_h, ref_h)) return error.TensorShape;
    const sh = try parseStreamShape(final_h);
    const n_elems = sh.l * sh.hc * sh.d;
    if (route.arraySize(out) < n_elems) return error.TensorShape;

    if ((omega == 0.0 or thinking_mask == 0) and
        route.isStream(s) and route.isOurs(out) and route.isOurs(final_h))
    {
        const out_t = core.of(out);
        const fin_t = core.of(final_h);
        if (out_t.store == fin_t.store and out_t.offset == fin_t.offset and
            out_t.rowContiguous() and fin_t.rowContiguous() and
            !out_t.repeats() and !fin_t.repeats() and
            out_t.pending == null and fin_t.pending == null)
        {
            return true;
        }
    }

    const s_dim: usize = if (rms_mode == .per_stream) sh.hc else 1;
    const w_dim: usize = if (rms_mode == .per_stream) sh.d else sh.hc * sh.d;
    const need_reshape = sh.was_2d or rms_mode != .per_stream;

    const f3_owned: ?A = if (need_reshape) try opReshape(s, final_h, &.{ ci(sh.l), ci(s_dim), ci(w_dim) }) else null;
    defer if (f3_owned) |f| {
        _ = route.mlx_array_free(f);
    };
    const f3: A = f3_owned orelse final_h;
    const r3_owned: ?A = if (need_reshape) try opReshape(s, ref_h, &.{ ci(sh.l), ci(s_dim), ci(w_dim) }) else null;
    defer if (r3_owned) |r| {
        _ = route.mlx_array_free(r);
    };
    const r3: A = r3_owned orelse ref_h;

    const out_shape = [_]c_int{ ci(sh.l), ci(s_dim), ci(w_dim) };
    if (!canWriteDest(s, out, n_elems, dt)) return false;
    const aliases_in = sharesStore(out, f3) or sharesStore(out, r3);
    if (aliases_in and !std.mem.eql(c_int, route.getShape(out), &out_shape)) return false;

    const eps_t = try makeScalarF32(s, eps);
    defer _ = route.mlx_array_free(eps_t);
    const omega_t = try makeScalarF32(s, omega);
    defer _ = route.mlx_array_free(omega_t);
    const mask_t = try makeScalarI32(s, @bitCast(thinking_mask));
    defer _ = route.mlx_array_free(mask_t);

    const ins = [_]A{ f3, r3, f3, f3, f3, f3, f3, f3, omega_t, mask_t, eps_t };
    const tmpls = [_]metal_def.Tmpl{
        .{ .name = "OP", .v = 5 },
        .{ .name = "LAYOUT", .v = 1 },
        .{ .name = "GROUPED_W", .v = 0 },
        .{ .name = "TILE_M", .v = 1 },
    };
    const dts = [_]metal_def.TDtype{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = dt }, .{ .name = "OT", .dt = dt }, .{ .name = "FT", .dt = dt } };
    if (aliases_in) {
        var outs: [1]A = undefined;
        try metal_def.launch(
            s,
            &loop_proj_def,
            &ins,
            &.{.{ .shape = &out_shape, .dt = dt, .into = out }},
            .{ 256, s_dim, sh.l },
            .{ 256, 1, 1 },
            &tmpls,
            &dts,
            &outs,
        );
        _ = route.mlx_array_free(outs[0]);
        return true;
    }
    return metal_def.launchInPlace(
        s,
        &loop_proj_def,
        &ins,
        &.{.{ .shape = &out_shape, .dt = dt }},
        .{ 256, s_dim, sh.l },
        .{ 256, 1, 1 },
        &tmpls,
        &dts,
        &.{out},
    );
}

// ── Pipeline pre-warming (0 late pipelines after core.seal()) ──

/// Pre-warms every decode (`L <= 32`), wide prefill (`L > 32`, `TILE_M = 4` + native matmul),
/// in-place, 2D, stream, and grouped-3D loop PSO for activation `dtype` and both `f32` and
/// native-`dtype` weights so `0` late pipelines ever fire after `core.seal()`.
pub fn warmLoopPipelines(s: S, dtype: types.DType) !void {
    if (!isFloatDtype(dtype)) return core.refusing("warmLoopPipelines requires float16/bfloat16/float32 dtype", error.TensorDtype);
    const l_one: usize = 1;
    const l_dec: usize = 2;
    const l_pf: usize = 36;
    const hc: usize = 2;
    const d: usize = 16;
    const r: usize = 4;

    var buf_x: [l_pf * hc * d]f32 = @splat(0.25);
    var buf_g: [hc * d]f32 = @splat(0.1);
    var buf_w: [d]f32 = @splat(0.0);
    var buf_ea2: [r * 2 * d]f32 = @splat(0.05);
    var buf_ea3: [hc * r * 2 * d]f32 = @splat(0.05);
    var buf_eb2: [r * d]f32 = @splat(0.05);
    var buf_eb3: [hc * r * d]f32 = @splat(0.05);
    var buf_la2: [r * d]f32 = @splat(0.05);
    var buf_la3: [hc * r * d]f32 = @splat(0.05);

    const makeF32 = struct {
        fn f(st: S, data: []const f32, shape: []const c_int) !A {
            const host = route.enter(st);
            defer host.end();
            const a = route.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
            if (a.ctx == null) return error.HostArrayRefused;
            return a;
        }
    }.f;

    const x1_f32 = try makeF32(s, &buf_x, &.{ l_one, hc, d });
    defer _ = route.mlx_array_free(x1_f32);
    const xd_f32 = try makeF32(s, &buf_x, &.{ l_dec, hc, d });
    defer _ = route.mlx_array_free(xd_f32);
    const xp_f32 = try makeF32(s, &buf_x, &.{ l_pf, hc, d });
    defer _ = route.mlx_array_free(xp_f32);
    const g_f32 = try makeF32(s, &buf_g, &.{ hc, d });
    defer _ = route.mlx_array_free(g_f32);
    const w_f32 = try makeF32(s, &buf_w, &.{d});
    defer _ = route.mlx_array_free(w_f32);
    const ea2_f32 = try makeF32(s, &buf_ea2, &.{ r, 2 * d });
    defer _ = route.mlx_array_free(ea2_f32);
    const ea3_f32 = try makeF32(s, &buf_ea3, &.{ hc, r, 2 * d });
    defer _ = route.mlx_array_free(ea3_f32);
    const eb2_f32 = try makeF32(s, &buf_eb2, &.{ r, d });
    defer _ = route.mlx_array_free(eb2_f32);
    const eb3_f32 = try makeF32(s, &buf_eb3, &.{ hc, r, d });
    defer _ = route.mlx_array_free(eb3_f32);
    const la2_f32 = try makeF32(s, &buf_la2, &.{ r, d });
    defer _ = route.mlx_array_free(la2_f32);
    const la3_f32 = try makeF32(s, &buf_la3, &.{ hc, r, d });
    defer _ = route.mlx_array_free(la3_f32);

    const x1 = try opAstype(s, x1_f32, dtype);
    defer _ = route.mlx_array_free(x1);
    const xd = try opAstype(s, xd_f32, dtype);
    defer _ = route.mlx_array_free(xd);
    const xp = try opAstype(s, xp_f32, dtype);
    defer _ = route.mlx_array_free(xp);
    const x1_2_f32 = try makeF32(s, buf_x[0..d], &.{ 1, d });
    defer _ = route.mlx_array_free(x1_2_f32);
    const x1_2 = try opAstype(s, x1_2_f32, dtype);
    defer _ = route.mlx_array_free(x1_2);
    const xd2 = try opReshape(s, xd, &.{ l_dec * hc, d });
    defer _ = route.mlx_array_free(xd2);
    const xp2 = try opReshape(s, xp, &.{ l_pf * hc, d });
    defer _ = route.mlx_array_free(xp2);
    const x1_g = try opReshape(s, x1, &.{ hc, l_one, d });
    defer _ = route.mlx_array_free(x1_g);
    const xd_g = try opReshape(s, xd, &.{ hc, l_dec, d });
    defer _ = route.mlx_array_free(xd_g);
    const xp_g = try opReshape(s, xp, &.{ hc, l_pf, d });
    defer _ = route.mlx_array_free(xp_g);

    // Warm cd_hidden (OP=5).
    {
        const y = try loopCdHidden(s, xd, xd, 0.5, 0xFFFF_FFFF);
        _ = route.mlx_array_free(y);
    }

    // Warm both f32-weight and native-dtype-weight PSOs across decode/verify (L=1, L=2 -> TILE_M=1) and wide prefill (L=36 -> TILE_M=4 / NAX matmul).
    const w_dtypes: []const types.DType = if (dtype == .float32) &.{.float32} else &.{ .float32, dtype };
    for (w_dtypes) |wdt| {
        const ea2 = try opAstype(s, ea2_f32, wdt);
        defer _ = route.mlx_array_free(ea2);
        const ea3 = try opAstype(s, ea3_f32, wdt);
        defer _ = route.mlx_array_free(ea3);
        const eb2 = try opAstype(s, eb2_f32, wdt);
        defer _ = route.mlx_array_free(eb2);
        const eb3 = try opAstype(s, eb3_f32, wdt);
        defer _ = route.mlx_array_free(eb3);
        const la2 = try opAstype(s, la2_f32, wdt);
        defer _ = route.mlx_array_free(la2);
        const la3 = try opAstype(s, la3_f32, wdt);
        defer _ = route.mlx_array_free(la3);

        for ([_]A{ x1, xd, xp }) |xs| {
            // Entry 2D and grouped 3D (standard + v4 delta_rms_match).
            const e2 = try entryApply(s, xs, xs, .{ .gs = g_f32, .gm = g_f32, .a_t = ea2, .b = eb2 });
            _ = route.mlx_array_free(e2);
            const e3 = try entryApply(s, xs, xs, .{ .gs = g_f32, .gm = g_f32, .a_t = ea3, .b = eb3, .norm_s_w = w_f32, .norm_a_w = w_f32, .s_hat_mode = .mul_ref_rms, .gs_is_tanh = true });
            _ = route.mlx_array_free(e3);
            const e2_rms = try entryApply(s, xs, xs, .{ .gs = g_f32, .gm = g_f32, .a_t = ea2, .b = eb2, .delta_rms_match = true });
            _ = route.mlx_array_free(e2_rms);
            const e3_rms = try entryApply(s, xs, xs, .{ .gs = g_f32, .gm = g_f32, .a_t = ea3, .b = eb3, .norm_s_w = w_f32, .norm_a_w = w_f32, .s_hat_mode = .mul_ref_rms, .gs_is_tanh = true, .delta_rms_match = true });
            _ = route.mlx_array_free(e3_rms);
            // CrossMix 2D and grouped 3D (standard + v4 delta_rms_match).
            const c2 = try crossMix(s, xs, xs, .{ .a_t = la2, .b = eb2, .one_plus_dk = g_f32, .gamma = g_f32, .norm_w = w_f32 });
            _ = route.mlx_array_free(c2);
            const c3 = try crossMix(s, xs, xs, .{ .a_t = la3, .b = eb3, .one_plus_dk = g_f32, .gamma = g_f32, .norm_w = w_f32 });
            _ = route.mlx_array_free(c3);
            const c2_rms = try crossMix(s, xs, xs, .{ .a_t = la2, .b = eb2, .one_plus_dk = g_f32, .gamma = g_f32, .norm_w = w_f32, .delta_rms_match = true });
            _ = route.mlx_array_free(c2_rms);
            const c3_rms = try crossMix(s, xs, xs, .{ .a_t = la3, .b = eb3, .one_plus_dk = g_f32, .gamma = g_f32, .norm_w = w_f32, .delta_rms_match = true });
            _ = route.mlx_array_free(c3_rms);
            // Stream-layout 2D LoRA.
            const ls = try loraAdd(s, xs, xs, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .sushi });
            _ = route.mlx_array_free(ls);
        }
        // Warm mid_hc == 1 broadcast wide-prefill delta_rms_match (grouped NAX broadcast + 2D TILE_M=4 fallback).
        {
            const mid1_pf = try opZeros(s, &.{ l_pf, 1, r }, .float32);
            defer _ = route.mlx_array_free(mid1_pf);
            const c_bcast_g = try crossUpMixWith(s, xp, mid1_pf, eb3, g_f32, g_f32, .{ .delta_rms_match = true });
            _ = route.mlx_array_free(c_bcast_g);
            const c_bcast_2 = try crossUpMixWith(s, xp, mid1_pf, eb2, g_f32, g_f32, .{ .delta_rms_match = true });
            _ = route.mlx_array_free(c_bcast_2);
        }
        // 2D and grouped 3D LoRA (decode L<=32 TILE_M=1 + prefill L>32 TILE_M=4/matmul, trainer + sushi, fresh + in-place + f32->dtype trainer).
        for ([_]A{ x1_2, xd2, xp2 }) |x2| {
            const o1 = try loraAdd(s, x2, x2, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .trainer });
            _ = route.mlx_array_free(o1);
            const o2 = try loraAdd(s, x2, x2, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .sushi });
            _ = route.mlx_array_free(o2);
        }
        if (dtype != .float32) {
            const x2_f32 = try opReshape(s, xd_f32, &.{ l_dec * hc, d });
            defer _ = route.mlx_array_free(x2_f32);
            const xg_f32 = try opReshape(s, xd_f32, &.{ hc, l_dec, d });
            defer _ = route.mlx_array_free(xg_f32);
            const o_tr2 = try loraAdd(s, x2_f32, xd2, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .trainer, .out_dtype = dtype });
            _ = route.mlx_array_free(o_tr2);
            const o_trg = try loraAdd(s, xg_f32, xd_g, .{ .a_t = la3, .b = eb3, .scale = 0.5, .round = .trainer, .out_dtype = dtype });
            _ = route.mlx_array_free(o_trg);
        }
        for ([_]A{ x1_g, xd_g, xp_g }) |xg| {
            const o3 = try loraAdd(s, xg, xg, .{ .a_t = la3, .b = eb3, .scale = 0.5, .round = .trainer });
            _ = route.mlx_array_free(o3);
        }
        // Grouped row-major output (Opt #4a).
        {
            const o_rm = try loraAddRowMajor(s, xd_g, xd_g, .{ .a_t = la3, .b = eb3, .scale = 0.5, .round = .sushi });
            _ = route.mlx_array_free(o_rm);
        }
        // Fused gate+up LoRA + clamped SwiGLU (Opt #2) & LoRA up-add + tail-RoPE (Lever D).
        {
            const mid2 = try loraDown(s, xd2, la2);
            defer _ = route.mlx_array_free(mid2);
            const sw = try loraUpPairSwiglu(s, xd2, xd2, mid2, mid2, eb2, eb2, 0.5, 0.5, .sushi, .sushi, 7.0, dtype);
            _ = route.mlx_array_free(sw);
            const freqs_w = try makeF32(s, buf_w[0..4], &.{4});
            defer _ = route.mlx_array_free(freqs_w);
            const pos_w = blk_pos: {
                var pv: [l_dec * hc]i32 = undefined;
                for (&pv, 0..) |*v, i| v.* = @intCast(i);
                const host = route.enter(s);
                defer host.end();
                const shape_pos = [_]c_int{l_dec * hc};
                const a = route.mlx_array_new_data(&pv, &shape_pos, 1, .int32);
                if (a.ctx == null) return error.HostArrayRefused;
                break :blk_pos a;
            };
            defer _ = route.mlx_array_free(pos_w);
            const rp_su = try loraUpAddRope(s, xd2, mid2, eb2, 0.5, .sushi, freqs_w, pos_w, d, 8, dtype);
            _ = route.mlx_array_free(rp_su);
            if (dtype != .float32) {
                const x2_f32 = try opReshape(s, xd_f32, &.{ l_dec * hc, d });
                defer _ = route.mlx_array_free(x2_f32);
                const sw_tr = try loraUpPairSwiglu(s, x2_f32, x2_f32, mid2, mid2, eb2, eb2, 0.5, 0.5, .trainer, .trainer, 7.0, dtype);
                _ = route.mlx_array_free(sw_tr);
                const rp_tr = try loraUpAddRope(s, x2_f32, mid2, eb2, 0.5, .trainer, freqs_w, pos_w, d, 8, dtype);
                _ = route.mlx_array_free(rp_tr);
            }
            // Counted split-K loraDown (`sushi_loop_lora_down_splitk`, K >= 1024, L <= joined_rows_cap)
            // across all 4 valid (LAYOUT, GROUPED_W) pairs for both f32 and native-dtype weights.
            if (route.enabled and core.isStream(s)) {
                const x2_1k = try opZeros(s, &.{ 1, 1024 }, dtype);
                defer _ = route.mlx_array_free(x2_1k);
                const xs_1k = try opZeros(s, &.{ 1, hc, 1024 }, dtype);
                defer _ = route.mlx_array_free(xs_1k);
                const xg_1k = try opZeros(s, &.{ hc, 1, 1024 }, dtype);
                defer _ = route.mlx_array_free(xg_1k);
                const a2_1k = try opZeros(s, &.{ r, 1024 }, wdt);
                defer _ = route.mlx_array_free(a2_1k);
                const a3_1k = try opZeros(s, &.{ hc, r, 1024 }, wdt);
                defer _ = route.mlx_array_free(a3_1k);
                const d0 = try loraDown(s, x2_1k, a2_1k);
                _ = route.mlx_array_free(d0);
                const d1 = try loraDownStream(s, xs_1k, a2_1k);
                _ = route.mlx_array_free(d1);
                const d2 = try loraDownStream(s, xs_1k, a3_1k);
                _ = route.mlx_array_free(d2);
                const d3 = try loraDown(s, xg_1k, a3_1k);
                _ = route.mlx_array_free(d3);
                // `entryApply`/`entryApplyInto`/`crossMixImpl` keep normalized inputs in `wdt` (`.float32` on
                // f32-weight adapters), so warm `T = .float32, WT = .float32` split-K even when `dtype != .float32`.
                if (wdt == .float32 and dtype != .float32) {
                    const x2_1k_f32 = try opZeros(s, &.{ 1, 1024 }, .float32);
                    defer _ = route.mlx_array_free(x2_1k_f32);
                    const xs_1k_f32 = try opZeros(s, &.{ 1, hc, 1024 }, .float32);
                    defer _ = route.mlx_array_free(xs_1k_f32);
                    const xg_1k_f32 = try opZeros(s, &.{ hc, 1, 1024 }, .float32);
                    defer _ = route.mlx_array_free(xg_1k_f32);
                    const df0 = try loraDown(s, x2_1k_f32, a2_1k);
                    _ = route.mlx_array_free(df0);
                    const df1 = try loraDownStream(s, xs_1k_f32, a2_1k);
                    _ = route.mlx_array_free(df1);
                    const df2 = try loraDownStream(s, xs_1k_f32, a3_1k);
                    _ = route.mlx_array_free(df2);
                    const df3 = try loraDown(s, xg_1k_f32, a3_1k);
                    _ = route.mlx_array_free(df3);
                }
            }
            // Fused LoRA up-add + RMSNorm (Opt #3 + multi-TG counted P2-B):
            // - N=16 warms 1-TG CAP=8;
            // - L=1, N=512 warms multi-TG counted `sushi_loop_lora_up_rmsnorm_mt`;
            // - L=33 (L > joined_rows_cap), N=2064/4112 warms 1-TG CAP=16/32 fallback.
            const w_dt = try opAstype(s, w_f32, dtype);
            defer _ = route.mlx_array_free(w_dt);
            const nw_list: []const A = if (dtype == .float32) &.{w_f32} else &.{ w_dt, w_f32 };
            for (nw_list) |nw| {
                const rn = try loraUpAddRmsNorm(s, xd2, mid2, eb2, 0.5, .sushi, nw, 1e-6, dtype);
                _ = route.mlx_array_free(rn);
                if (dtype != .float32) {
                    const x2_f32 = try opReshape(s, xd_f32, &.{ l_dec * hc, d });
                    defer _ = route.mlx_array_free(x2_f32);
                    const rn_tr = try loraUpAddRmsNorm(s, x2_f32, mid2, eb2, 0.5, .trainer, nw, 1e-6, dtype);
                    _ = route.mlx_array_free(rn_tr);
                }
            }
            const rn_specs = [_]struct { l: c_int, n: c_int }{
                .{ .l = 1, .n = 512 },
                .{ .l = ci(joined_rows_cap + 1), .n = 2064 },
                .{ .l = ci(joined_rows_cap + 1), .n = 4112 },
            };
            for (rn_specs) |rs| {
                const wb = try opZeros(s, &.{ rs.l, rs.n }, dtype);
                defer _ = route.mlx_array_free(wb);
                const wm = try opZeros(s, &.{ rs.l, 1 }, .float32);
                defer _ = route.mlx_array_free(wm);
                const wbw = try opZeros(s, &.{ 1, rs.n }, wdt);
                defer _ = route.mlx_array_free(wbw);
                const wnw_dt = try opZeros(s, &.{rs.n}, dtype);
                defer _ = route.mlx_array_free(wnw_dt);
                const rn_w = try loraUpAddRmsNorm(s, wb, wm, wbw, 0.5, .sushi, wnw_dt, 1e-6, dtype);
                _ = route.mlx_array_free(rn_w);
                if (dtype != .float32) {
                    const wb_f32 = try opZeros(s, &.{ rs.l, rs.n }, .float32);
                    defer _ = route.mlx_array_free(wb_f32);
                    const wnw_f32 = try opZeros(s, &.{rs.n}, .float32);
                    defer _ = route.mlx_array_free(wnw_f32);
                    const rn_wf = try loraUpAddRmsNorm(s, wb, wm, wbw, 0.5, .sushi, wnw_f32, 1e-6, dtype);
                    _ = route.mlx_array_free(rn_wf);
                    const rn_wt = try loraUpAddRmsNorm(s, wb_f32, wm, wbw, 0.5, .trainer, wnw_dt, 1e-6, dtype);
                    _ = route.mlx_array_free(rn_wt);
                    const rn_wtf = try loraUpAddRmsNorm(s, wb_f32, wm, wbw, 0.5, .trainer, wnw_f32, 1e-6, dtype);
                    _ = route.mlx_array_free(rn_wtf);
                }
            }
        }
        // Fused LoRA + HC stream expand (Opt #4b) for hc = 2, 4.
        for ([_]c_int{ 2, 4 }) |ehc| {
            const ex_x = try opZeros(s, &.{ l_dec, ehc, d }, dtype);
            defer _ = route.mlx_array_free(ex_x);
            const ex_post = try opZeros(s, &.{ l_dec, ehc }, .float32);
            defer _ = route.mlx_array_free(ex_post);
            const ex_comb = try opZeros(s, &.{ l_dec, ehc, ehc }, .float32);
            defer _ = route.mlx_array_free(ex_comb);
            const ex_base = try opZeros(s, &.{ l_dec, d }, dtype);
            defer _ = route.mlx_array_free(ex_base);
            const ex: HcExpand = .{ .x = ex_x, .post = ex_post, .comb = ex_comb };
            const eo = try loraAddExpand(s, ex_base, ex_base, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .sushi }, ex);
            _ = route.mlx_array_free(eo);
            if (dtype != .float32) {
                const ex_base_f32 = try opZeros(s, &.{ l_dec, d }, .float32);
                defer _ = route.mlx_array_free(ex_base_f32);
                const eo_tr = try loraAddExpand(s, ex_base_f32, ex_base, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .trainer, .out_dtype = dtype }, ex);
                _ = route.mlx_array_free(eo_tr);
            }
        }
        // In-place warm on genuinely sole-owned buffers (never aliasing xd/xd2/xd_g).
        const ip2: A = blk: {
            const tmp = try makeF32(s, buf_x[0 .. l_dec * hc * d], &.{ l_dec * hc, d });
            if (dtype == .float32) break :blk tmp;
            defer _ = route.mlx_array_free(tmp);
            break :blk try opAstype(s, tmp, dtype);
        };
        defer _ = route.mlx_array_free(ip2);
        const o_ip = try loraAddInto(s, ip2, xd2, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .sushi });
        _ = route.mlx_array_free(o_ip);

        const ip3: A = blk: {
            const tmp = try makeF32(s, buf_x[0 .. l_dec * hc * d], &.{ l_dec, hc, d });
            if (dtype == .float32) break :blk tmp;
            defer _ = route.mlx_array_free(tmp);
            break :blk try opAstype(s, tmp, dtype);
        };
        defer _ = route.mlx_array_free(ip3);
        const c_ip = try crossMixInto(s, ip3, xd, .{ .a_t = la2, .b = eb2, .one_plus_dk = g_f32, .gamma = g_f32, .norm_w = w_f32 });
        _ = route.mlx_array_free(c_ip);
    }
}
