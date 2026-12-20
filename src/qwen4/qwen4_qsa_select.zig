//! Tier 1a QSA leaf: fused block scoring, top-k radix selection, score-sheet budget policy,
//! and pooled-key norm/RoPE kernels. Inside `src/qwen4/`, imports ONLY `qwen4_qsa_state.zig`.

const trunk_mod = @import("../trunk.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const moe_gqmv = @import("../moe_gqmv.zig");
const std = @import("std");
const mlx = @import("../mlx.zig");
const arm_trial = @import("../arm_trial.zig");
const mrope = @import("../mrope.zig");
const model_mod = @import("../model.zig");
const log = @import("../log.zig");
const testing = std.testing;
const OneShotBits = qwen4_qsa_state.OneShotBits;
const qsaWidthBucket = qwen4_qsa_state.qsaWidthBucket;
const qsaProbeBitEqual = qwen4_qsa_state.qsaProbeBitEqual;
const test_support = @import("../test_support.zig");
const expectError = @import("../test_expect.zig").expectError;
const testTrunk = test_support.testTrunk;
const attn256MaxDiff = test_support.attn256MaxDiff;
const attn256RandBf16 = test_support.attn256RandBf16;
const qsaArraysAllEqual = test_support.qsaArraysAllEqual;
const qwen4ReadF32 = test_support.qwen4ReadF32;
const testRandUniformBf16 = test_support.testRandUniformBf16;
const MoeDecodeDispatchArm = trunk_mod.MoeDecodeDispatchArm;
const QSA_SCORE_KERNEL_HEADER = trunk_mod.QSA_SCORE_KERNEL_HEADER;
const QsaCfgCache = trunk_mod.QsaCfgCache;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const Trunk = trunk_mod.Trunk;
const VqmmLane = trunk_mod.VqmmLane;
const diagEnvValueOn = trunk_mod.diagEnvValueOn;
const moeDecodeDispatchArm = trunk_mod.moeDecodeDispatchArm;
const qsaProbeAllFinite = trunk_mod.qsaProbeAllFinite;
const qsaProbeCorruptFirst = trunk_mod.qsaProbeCorruptFirst;
const qsaProbeLcgBf16 = trunk_mod.qsaProbeLcgBf16;
const qsaProbeMaxAbsDiff = trunk_mod.qsaProbeMaxAbsDiff;
const ssmFreeQsaState = qwen4_qsa_state.ssmFreeQsaState;
const verifyQmmNaxAvailable = trunk_mod.verifyQmmNaxAvailable;
const vqmmLaneFor = trunk_mod.vqmmLaneFor;
const yarnSpec = trunk_mod.yarnSpec;

// ── Fused QSA top-k block select (sushi_qsa_select) ──
//
// The composed arm is ~10 dependent dispatches per attention layer (~0.31 ms/layer at kv
// 62.7k); this kernel is one dispatch: one threadgroup per query row, an MSD radix select
// over the f32 score's monotone ordinal, then an index-ordered compaction. Semantics are
// `qsaChunkSelect`'s: top-K visible blocks per row, ties to the LOWER index (torch.topk),
// emitted ascending, INT_MAX past the row's count. The tie rule is exact where the composed
// arm's `b * 1e-7` bias only approximates it.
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

/// One threadgroup per query row. 1. MSD radix select over the 32-bit ordinal (the DIGITS
/// template picks 11/11/10-bit digits at prefill widths or four 8-bit digits at decode widths,
/// where each level's fixed cost, not the walk, is the bill) counting only visible blocks,
/// stopping early when a bin's count is exactly what is still needed. 2. Compaction: selected
/// iff `ord > T`, or `ord == T` with rank below `need_eq`; the output slot is the count of
/// selected elements with a smaller index (a simd prefix scan per chunk), so the output is
/// born sorted. 3. Rows with `bounds[row] <= K` are `0 .. bounds-1` then INT_MAX.
/// Threadgroup memory ~8.3 KiB at 2048 bins, ~1.3 KiB at 256.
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

// One radix-select body composed into three kernels (single row, row slice, merge) so a
// fix to the digit walk or the tie rule lands once; the kernels differ only in setup.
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

// Candidates arrive ascending by ORIGINAL index with SENTINEL slots skipped, never sorted
// in; that is what resolves a cross-slice tie at the K-th ordinal to the lowest index. Every
// simd reduction below runs in a uniform base-stepped loop: a divergent simd_sum is undefined.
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

/// Threads per row-threadgroup.
pub const QSA_SELECT_TG_DEFAULT: c_int = 1024;

// A row's threadgroup is a per-shape choice: the wide passes of a prefill chunk run more
// rows concurrently at 256 threads, a narrow pass wants 512, and the decode widths keep
// 1024 (the split kernels size their own slices). Outputs are identical at every width.
pub fn qsaSelectTgFor(rows: c_int) c_int {
    if (rows >= 256) return 256;
    if (rows >= 64) return 512;
    return QSA_SELECT_TG_DEFAULT;
}

/// Minimum pooled block count where a long-context NAX sheet widens to 512 threads a row
/// (~98K context at block size 4, where the f32 score sheet spills L2 and the DRAM walk, not
/// the row count, is the bill). Outputs are identical at every width.
pub const QSA_SELECT_COMPACT_MIN_NB: c_int = 24576;

/// The long-context sheet arm: only an 11-bit (prefill-width) NAX sheet past
/// `QSA_SELECT_COMPACT_MIN_NB` widens; decode widths keep the split kernels' own slices.
pub fn qsaSelectCompactFor(rows: c_int, nb: c_int, nax: bool) c_int {
    return if (nax and qsaSelectDigitBits(rows) != 8 and nb >= QSA_SELECT_COMPACT_MIN_NB) 1 else 0;
}

/// The width a sheet's rows take: a compacted long-context sheet of 64..1023 rows runs 512
/// threads so its DRAM walk stays saturated, every other shape keeps `qsaSelectTgFor`.
pub fn qsaSelectTgForSheet(rows: c_int, nb: c_int, nax: bool) c_int {
    if (qsaSelectCompactFor(rows, nb, nax) != 0 and rows >= 64 and rows < 1024) return 512;
    return qsaSelectTgFor(rows);
}

pub var qsa_select_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;

pub fn getQsaSelectKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_select_kernel_cached) |kk| return kk;
    const input_names = [_][*:0]const u8{ "scores", "bounds" };
    const output_names = [_][*:0]const u8{"ids"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_qsa_select",
        in_vec,
        out_vec,
        QSA_SELECT_KERNEL_SOURCE,
        QSA_SELECT_KERNEL_HEADER,
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_select_kernel_cached = kernel;
    return kernel;
}

pub fn getQsaSelectSplitLocalKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_select_split_local_kernel_cached) |kk| return kk;
    const input_names = [_][*:0]const u8{ "scores", "bounds" };
    const output_names = [_][*:0]const u8{"ids"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_qsa_select_split_local",
        in_vec,
        out_vec,
        QSA_SELECT_SPLIT_LOCAL_SOURCE,
        QSA_SELECT_KERNEL_HEADER,
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_select_split_local_kernel_cached = kernel;
    return kernel;
}

pub fn getQsaSelectSplitMergeKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_select_split_merge_kernel_cached) |kk| return kk;
    const input_names = [_][*:0]const u8{ "scores", "local_ids" };
    const output_names = [_][*:0]const u8{"ids"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_qsa_select_split_merge",
        in_vec,
        out_vec,
        QSA_SELECT_SPLIT_MERGE_SOURCE,
        QSA_SELECT_KERNEL_HEADER,
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_select_split_merge_kernel_cached = kernel;
    return kernel;
}

pub var qsa_select_engaged_bits: OneShotBits = .{};

pub var qsa_index_score_graphs: usize = 0;

pub var qsa_index_select_graphs: usize = 0;

/// Per-row first-not-fully-visible block index (`b < (p+1)/ratio`). `all_vis` is the caller's
/// own `qsaAllBlocksVisible` claim, honored verbatim so both arms answer the same question.
pub fn qsaVisibleBoundsHost(out: []i32, row0: c_int, rows: c_int, nb: c_int, ratio: c_int, all_vis: bool) void {
    const n: usize = @intCast(rows);
    var r: usize = 0;
    while (r < n) : (r += 1) {
        if (all_vis) {
            out[r] = nb;
            continue;
        }
        const p: c_int = row0 + @as(c_int, @intCast(r));
        const complete: c_int = if (p < 0) 0 else @divTrunc(p + 1, ratio);
        out[r] = @min(nb, complete);
    }
}

/// Fused replacement for the composed selection tail: f32 `[1, rows, nb]` scores + int32
/// `[rows]` bounds -> sorted int32 `[1, rows, kb]` selection. Null = declined.
pub fn qsaSelectTopBlocks(
    s: mlx.mlx_stream,
    scores: mlx.mlx_array,
    bounds: mlx.mlx_array,
    kb: c_int,
) !?mlx.mlx_array {
    if (!qsaSelectKernelEnabled()) return null;
    if (!mlx.streamIsGpu(s)) return null;
    if (scores.ctx == null or bounds.ctx == null) return null;
    if (mlx.mlx_array_dtype(scores) != .float32 or mlx.mlx_array_dtype(bounds) != .int32) return null;
    if (mlx.mlx_array_ndim(scores) != 3 or mlx.mlx_array_ndim(bounds) != 1) return null;
    const ssh = mlx.getShape(scores);
    const bsh = mlx.getShape(bounds);
    if (ssh[0] != 1) return null;
    const rows = ssh[1];
    const nb = ssh[2];
    if (rows <= 0 or nb <= 0 or bsh[0] != rows) return null;
    if (kb <= 0 or kb > nb) return null;
    if (@as(i64, rows) * nb < 8) return null;
    try makeSelectAhead(s, kb);

    qsa_select_used_split = false;
    if (qsaSelectSplitEnabled() and qsaSelectSplitServes(rows, nb, kb)) {
        if (try qsaSelectTopBlocksSplit(s, scores, bounds, kb, rows, nb)) |picks| {
            qsa_select_used_split = true;
            return picks;
        }
    } else try makeSplitAhead(s, kb);

    const kernel = getQsaSelectKernel() catch return null;
    const tg = qsaSelectTgForSheet(rows, nb, verifyQmmNaxAvailable());
    const digits = qsaSelectDigitBits(rows);
    const key = QsaSelectCfgKey{ .rows = rows, .k = kb, .tg = tg, .digits = digits };
    const sel_cfgs: [1]mlx.mlx_fast_metal_kernel_config = qsa_select_cfgs.get(key) orelse blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const o_shape = [_]c_int{ 1, rows, kb };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, tg, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "TGS", tg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "K", kb));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "DIGITS", digits));
        qsa_select_cfgs.put(key, .{config});
        break :blk .{config};
    };

    const inputs_arr = [_]mlx.mlx_array{ scores, bounds };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, sel_cfgs[0], s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    qsa_index_select_graphs += 1;
    if (qsa_select_engaged_bits.take(qsaWidthBucket(rows))) {
        log.info(
            "[qsa-select] engaged (S={d} nb={d} k={d} tg={d})\n",
            .{ rows, nb, kb, tg },
        );
    }
    return out;
}

pub const QSA_SELECT_SPLIT_MIN_NB: c_int = 24576;

pub const QSA_SELECT_SPLIT_MAX_ROWS: c_int = 15;

pub const QSA_SELECT_SPLIT_G: c_int = 16;

pub var qsa_select_digits_override: ?c_int = null;

pub fn qsaSelectDigitBits(rows: c_int) c_int {
    if (qsa_select_digits_override) |v| {
        if (v == 8 or v == 11) return v;
    }
    if (rows <= QSA_SELECT_SPLIT_MAX_ROWS) return 8;
    return 11;
}

pub var qsa_select_used_split: bool = false;

pub fn qsaSelectSplitServes(rows: c_int, nb: c_int, kb: c_int) bool {
    if (rows < 1 or rows > QSA_SELECT_SPLIT_MAX_ROWS) return false;
    if (nb < QSA_SELECT_SPLIT_MIN_NB) return false;
    if (kb <= 0 or kb > nb) return false;
    const span = std.math.mul(c_int, kb, QSA_SELECT_SPLIT_G) catch return false;
    const twice = std.math.mul(c_int, span, 2) catch return false;
    return twice <= nb;
}

pub var qsa_select_split_local_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;

/// The block budgets whose split pipelines the engine made ahead (`makeSplitAhead`).
var split_made: [8]c_int = @splat(0);

/// Before the seal, on the engine, a block budget's first select makes the select at every row class the selectors
/// pick (`qsaSelectTgFor`, `qsaSelectDigitBits`): a forward's rows, a chunk's remainder among them, take any count.
pub fn makeSelectAhead(s: mlx.mlx_stream, kb: c_int) anyerror!void {
    if (!qsaSelectKernelEnabled() or mlx.engine.sealed() or !mlx.engine.isStream(s)) return;
    if (@import("../tensor/plan/plan_api.zig").session.mode == .dry) return;
    const slot = for (&select_made) |*k| {
        if (k.* == kb) return;
        if (k.* == 0) break k;
    } else return;
    slot.* = kb;
    const nb = kb + 1;
    var class: [2]c_int = .{ 0, 0 };
    // Past every breakpoint of both selectors.
    var rows: c_int = 1;
    while (rows <= 4096) : (rows += 1) {
        const here = [2]c_int{ qsaSelectTgFor(rows), qsaSelectDigitBits(rows) };
        if (std.mem.eql(c_int, &here, &class)) continue;
        class = here;
        const n: usize = @intCast(rows * nb);
        const sheet = try std.heap.page_allocator.alloc(f32, n);
        defer std.heap.page_allocator.free(sheet);
        @memset(sheet, 0);
        const bound = try std.heap.page_allocator.alloc(i32, @intCast(rows));
        defer std.heap.page_allocator.free(bound);
        @memset(bound, nb);
        const mk = mlx.engine.makers(true);
        defer mk.end();
        const scores = try mlx.newData(sheet.ptr, &[_]c_int{ 1, rows, nb }, .float32);
        defer _ = mlx.mlx_array_free(scores);
        const bounds = try mlx.newData(bound.ptr, &[_]c_int{rows}, .int32);
        defer _ = mlx.mlx_array_free(bounds);
        if (try qsaSelectTopBlocks(s, scores, bounds, kb)) |picks| _ = mlx.mlx_array_free(picks);
    }
    // Note: long-context NAX sheets (256..1023 rows, nb >= QSA_SELECT_COMPACT_MIN_NB) widen to
    // TGS=512 with DIGITS=11, which the loop above already compiled at rows=64 with zero 75 MiB sheet alloc.
}

var select_made: [8]c_int = @splat(0);

fn makeSplitAhead(s: mlx.mlx_stream, kb: c_int) !void {
    if (!qsaSelectSplitEnabled() or mlx.engine.sealed() or !mlx.engine.isStream(s)) return;
    if (@import("../tensor/plan/plan_api.zig").session.mode == .dry) return;
    const slot = for (&split_made) |*k| {
        if (k.* == kb) return;
        if (k.* == 0) break k;
    } else return;
    slot.* = kb;
    const nb = @max(QSA_SELECT_SPLIT_MIN_NB, kb * QSA_SELECT_SPLIT_G * 2);
    const sheet = try std.heap.page_allocator.alloc(f32, @intCast(nb));
    defer std.heap.page_allocator.free(sheet);
    @memset(sheet, 0);
    const mk = mlx.engine.makers(true);
    defer mk.end();
    const scores = try mlx.newData(sheet.ptr, &[_]c_int{ 1, 1, nb }, .float32);
    defer _ = mlx.mlx_array_free(scores);
    var bound = [_]i32{nb};
    const bounds = try mlx.newData(&bound, &[_]c_int{1}, .int32);
    defer _ = mlx.mlx_array_free(bounds);
    if (try qsaSelectTopBlocksSplit(s, scores, bounds, kb, 1, nb)) |picks| _ = mlx.mlx_array_free(picks);
}

pub var qsa_select_split_merge_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;

pub var qsa_select_split_engaged_bits: OneShotBits = .{};

pub fn qsaSelectTopBlocksSplit(
    s: mlx.mlx_stream,
    scores: mlx.mlx_array,
    bounds: mlx.mlx_array,
    kb: c_int,
    rows: c_int,
    nb: c_int,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    const g = QSA_SELECT_SPLIT_G;
    const loc_count = std.math.mul(c_int, kb, g) catch return null;
    const local_kernel = getQsaSelectSplitLocalKernel() catch return null;
    const merge_kernel = getQsaSelectSplitMergeKernel() catch return null;
    const slice_tg: c_int = 512;
    const merge_tg: c_int = QSA_SELECT_TG_DEFAULT;
    const digits = qsaSelectDigitBits(rows);
    const key = QsaSelectSplitCfgKey{ .rows = rows, .k = kb, .slice_tg = slice_tg, .merge_tg = merge_tg, .digits = digits };
    const cfgs: [2]mlx.mlx_fast_metal_kernel_config = qsa_select_split_cfgs.get(key) orelse blk: {
        const local_cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(local_cfg);
        const local_shape = [_]c_int{ 1, rows, loc_count };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(local_cfg, &local_shape, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(local_cfg, slice_tg * g, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(local_cfg, slice_tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(local_cfg, "TGS", slice_tg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(local_cfg, "K", kb));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(local_cfg, "DIGITS", digits));
        const merge_cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(merge_cfg);
        const o_shape = [_]c_int{ 1, rows, kb };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(merge_cfg, &o_shape, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(merge_cfg, merge_tg, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(merge_cfg, merge_tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(merge_cfg, "TGS", merge_tg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(merge_cfg, "K", kb));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(merge_cfg, "DIGITS", digits));
        qsa_select_split_cfgs.put(key, .{ local_cfg, merge_cfg });
        break :blk .{ local_cfg, merge_cfg };
    };

    const local_in = [_]mlx.mlx_array{ scores, bounds };
    const local_in_vec = mlx.mlx_vector_array_new_data(&local_in, local_in.len);
    defer _ = mlx.mlx_vector_array_free(local_in_vec);
    var local_out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(local_out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&local_out_vec, local_kernel, local_in_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(local_out_vec) != 1) return error.MetalKernelBadOutputCount;
    var local_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(local_ids);
    try mlx.check(mlx.mlx_vector_array_get(&local_ids, local_out_vec, 0));

    const merge_in = [_]mlx.mlx_array{ scores, local_ids };
    const merge_in_vec = mlx.mlx_vector_array_new_data(&merge_in, merge_in.len);
    defer _ = mlx.mlx_vector_array_free(merge_in_vec);
    var merge_out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(merge_out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&merge_out_vec, merge_kernel, merge_in_vec, cfgs[1], s));
    if (mlx.mlx_vector_array_size(merge_out_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, merge_out_vec, 0));
    if (qsa_select_split_engaged_bits.take(qsaWidthBucket(rows))) {
        log.info(
            "[qsa-select] engaged (split G={d} S={d} nb={d} k={d} tg={d})\n",
            .{ g, rows, nb, kb, slice_tg },
        );
    }
    return out;
}

pub var qsa_dump_blocks_path_override: ?[]const u8 = null;

pub var qsa_dump_blocks_cached: ?[]const u8 = null;

pub var qsa_dump_blocks_read: bool = false;

pub fn qsaScoreFusedEligible(batch: c_int, n_idx: c_int, idx_hd: c_int, q_dt: mlx.mlx_dtype, pooled_dt: mlx.mlx_dtype) bool {
    return qsaScoreFusedActiveFor(batch, n_idx, idx_hd) and
        q_dt == .bfloat16 and pooled_dt == .bfloat16;
}

pub fn qsaScoreFusedEligibleFrom(q: mlx.mlx_array, pooled: mlx.mlx_array) bool {
    if (q.ctx == null or pooled.ctx == null) return false;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(pooled) != 3) return false;
    const qs = mlx.getShape(q);
    const ps = mlx.getShape(pooled);
    if (qs[2] <= 0 or ps[1] <= 0) return false;
    if (qs[3] != ps[2]) return false;
    return qsaScoreFusedEligible(qs[0], qs[1], qs[3], mlx.mlx_array_dtype(q), mlx.mlx_array_dtype(pooled));
}

pub fn qsaPooledRowContiguous(pooled: mlx.mlx_array) bool {
    if (mlx.mlx_array_ndim(pooled) != 3) return false;
    const ps = mlx.getShape(pooled);
    if (ps[0] != 1 or (ps[2] != 128 and ps[2] != 256)) return false;
    const st = mlx.mlx_array_strides(pooled);
    return st[2] == 1 and st[1] == ps[2];
}

pub fn qsaScoreFused(s: mlx.mlx_stream, q: mlx.mlx_array, pooled: mlx.mlx_array) !?mlx.mlx_array {
    try qsaScoreFusedArm(s);
    if (!qsaScoreFusedEligibleFrom(q, pooled)) return null;
    if (!mlx.streamIsGpu(s)) return null;
    if (!qsaPooledRowContiguous(pooled)) return null;
    return try qsaScoreFusedDispatch(s, q, pooled);
}

pub fn qsaScoreSheet(s: mlx.mlx_stream, q: mlx.mlx_array, pooled: mlx.mlx_array, k32t: mlx.mlx_array, fused: bool) !mlx.mlx_array {
    if (fused) {
        return (try qsaScoreFused(s, q, pooled)) orelse error.QsaScoreFusedDeclined;
    }
    if (k32t.ctx == null) return error.QsaScoreBankMissing;
    return qsaScoreSheetComposed(s, q, k32t);
}

pub fn qsaDumpBlocksPath() ?[]const u8 {
    if (qsa_dump_blocks_path_override) |p| {
        if (p.len == 0 or p[0] == '0') return null;
        return p;
    }
    if (qsa_dump_blocks_read) return qsa_dump_blocks_cached;
    qsa_dump_blocks_read = true;
    const raw = std.c.getenv("QWEN4_DUMP_QSA_BLOCKS") orelse return null;
    if (!diagEnvValueOn(raw)) return null;
    const s = std.mem.sliceTo(raw, 0);
    qsa_dump_blocks_cached = s;
    return s;
}

pub fn qsaDumpQsaBlocks(layer: u32, row0: c_int, rows: c_int, kb: c_int, blocks: mlx.mlx_array) void {
    const path = qsaDumpBlocksPath() orelse return;
    if (blocks.ctx == null) return;
    if (mlx.mlx_array_eval(blocks) != 0) return;
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    const s = mlx.gpuStream();
    if (mlx.mlx_contiguous(&contig, blocks, false, s) != 0) return;
    if (mlx.mlx_array_eval(contig) != 0) return;
    const data = mlx.mlx_array_data_int32(contig) orelse return;
    const n = mlx.mlx_array_size(contig);
    var path_z: [1024]u8 = undefined;
    if (path.len == 0 or path.len >= path_z.len) return;
    @memcpy(path_z[0..path.len], path);
    path_z[path.len] = 0;
    const fd = std.c.open(@ptrCast(&path_z), .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .APPEND = true,
    }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return;
    defer _ = std.c.close(fd);
    var hdr: [128]u8 = undefined;
    const header = std.fmt.bufPrint(&hdr, "layer={d} row0={d} rows={d} kb={d}\n", .{ layer, row0, rows, kb }) catch return;
    _ = std.c.write(fd, header.ptr, header.len);
    var buf: [32]u8 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const piece = if (i == 0)
            std.fmt.bufPrint(&buf, "{d}", .{data[i]}) catch return
        else
            std.fmt.bufPrint(&buf, " {d}", .{data[i]}) catch return;
        _ = std.c.write(fd, piece.ptr, piece.len);
    }
    _ = std.c.write(fd, "\n", 1);
}

// ── The composed selection arm (the kernel's reference) ──

/// Does every complete-block visibility check pass for every query row of a call starting at
/// cache position `offset`? Block `b` is complete at `p` iff `b*ratio + ratio - 1 <= p`, so
/// the whole sheet is all-true iff `offset >= nb*ratio-1`. Always true at decode width.
pub fn qsaAllBlocksVisible(offset: c_int, nb: c_int, ratio: c_int) bool {
    return offset >= nb * ratio - 1;
}

/// argpartition of the visibility-masked scores; a tiny index-ascending bias reproduces
/// torch.topk's lower-index-wins. A null-ctx `vis3` skips the mask op (all visible).
pub fn qsaTopBlocksOps(s: mlx.mlx_stream, scores: mlx.mlx_array, vis3: mlx.mlx_array, tie_bias: mlx.mlx_array, nb: c_int, block_topk: c_int) !mlx.mlx_array {
    var biased = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(biased);
    try mlx.check(mlx.mlx_subtract(&biased, scores, tie_bias, s));
    if (vis3.ctx == null) {
        var part_all = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(part_all);
        try mlx.check(mlx.mlx_argpartition_axis(&part_all, biased, nb - block_topk, -1, s));
        return part_all;
    }
    const neg_inf = try mlx.newFloat(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(neg_inf);
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    try mlx.check(mlx.mlx_where(&masked, vis3, biased, neg_inf, s));
    var part = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_argpartition_axis(&part, masked, nb - block_topk, -1, s));
    return part;
}

/// Sort a `[1, rows, kb]` pick list ascending, mapping rejected picks to INT_MAX first.
pub fn qsaSortWithInvisible(s: mlx.mlx_stream, top_idx: mlx.mlx_array, vis3: mlx.mlx_array, all_vis: bool) !mlx.mlx_array {
    var sorted = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sorted);
    if (all_vis) {
        try mlx.check(mlx.mlx_sort_axis(&sorted, top_idx, -1, s));
        return sorted;
    }
    const int_max = try mlx.newInt(std.math.maxInt(i32));
    defer _ = mlx.mlx_array_free(int_max);
    var picked_vis = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(picked_vis);
    try mlx.check(mlx.mlx_take_along_axis(&picked_vis, vis3, top_idx, -1, s));
    var sel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel);
    try mlx.check(mlx.mlx_where(&sel, picked_vis, top_idx, int_max, s));
    try mlx.check(mlx.mlx_sort_axis(&sorted, sel, -1, s));
    return sorted;
}

/// The composed arm the fused kernel replaces, end to end.
pub fn qsaSelectComposedOps(s: mlx.mlx_stream, scores: mlx.mlx_array, vis3: mlx.mlx_array, tie_bias: mlx.mlx_array, rows: c_int, nb: c_int, kb: c_int, block_topk: c_int, all_vis: bool) !mlx.mlx_array {
    const strides3 = [_]c_int{ 1, 1, 1 };
    const part = try qsaTopBlocksOps(s, scores, vis3, tie_bias, nb, block_topk);
    defer _ = mlx.mlx_array_free(part);
    var tail = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail);
    try mlx.check(mlx.mlx_slice(&tail, part, &[_]c_int{ 0, 0, nb - kb }, 3, &[_]c_int{ 1, rows, nb }, 3, &strides3, 3, s));
    var top_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top_idx);
    try mlx.check(mlx.mlx_astype(&top_idx, tail, .int32, s));
    return qsaSortWithInvisible(s, top_idx, vis3, all_vis);
}

// ── Score sheet budget and transient sizing policy ──

pub const QSA_SCORE_SHEET_BUDGET_MB_DEFAULT: u64 = 256;

/// Upper bound on the lever: a fat-fingered value must become a named 400, not a Metal OOM.
pub const QSA_SCORE_SHEET_BUDGET_MB_MAX: u64 = 4096;

var qsa_score_sheet_mb_cached: ?u64 = null;
/// Test seam: bypass the env read entirely.
pub var qsa_score_sheet_mb_override: ?u64 = null;
var qsa_score_sheet_logged: bool = false;

/// Resolve the raw env value to a megabyte count: absent/0 = default, above the cap clamps.
pub fn qsaScoreSheetMbFrom(raw: ?[]const u8) u64 {
    const text = raw orelse return QSA_SCORE_SHEET_BUDGET_MB_DEFAULT;
    if (text.len == 0) return QSA_SCORE_SHEET_BUDGET_MB_DEFAULT;
    const parsed = std.fmt.parseInt(u64, text, 10) catch return QSA_SCORE_SHEET_BUDGET_MB_DEFAULT;
    if (parsed == 0) return QSA_SCORE_SHEET_BUDGET_MB_DEFAULT;
    return @min(parsed, QSA_SCORE_SHEET_BUDGET_MB_MAX);
}

/// The live sheet budget in bytes. Read once, logged once when not the default.
pub fn qsaScoreSheetBudget() u64 {
    if (qsa_score_sheet_mb_override) |mb| return mb << 20;
    if (qsa_score_sheet_mb_cached) |mb| return mb << 20;
    const raw = std.c.getenv("SUSHI_QSA_SCORE_SHEET_MB");
    const mb = qsaScoreSheetMbFrom(if (raw) |r| std.mem.sliceTo(r, 0) else null);
    qsa_score_sheet_mb_cached = mb;
    if (mb != QSA_SCORE_SHEET_BUDGET_MB_DEFAULT and !qsa_score_sheet_logged) {
        qsa_score_sheet_logged = true;
        log.info("[qsa] score sheet budget: {d} MB (SUSHI_QSA_SCORE_SHEET_MB; default {d})\n", .{ mb, QSA_SCORE_SHEET_BUDGET_MB_DEFAULT });
    }
    return mb << 20;
}

pub fn qsaScoreRowsPerChunkFor(per_row: u64, rows: u64) u64 {
    if (per_row == 0) return rows;
    return @max(16, @min(rows, qsaScoreSheetBudget() / per_row));
}

/// The fused sheet's chunk of rows. Aligned down to the `.h4` threadgroup tile (128 rows) so a
/// sheet-budget remainder (e.g. 524 -> 512 at 512K, 273 -> 256 at 1M) never launches a
/// nearly-empty extra `.h4` row-group wave on every sub-chunk. Bit-identical selections.
pub fn qsaScoreRowsPerChunkFused(n_idx: u64, nb: u64, rows: u64, fused: bool) u64 {
    const per_row: u64 = if (fused) nb * 4 else n_idx * nb * 4;
    const raw = qsaScoreRowsPerChunkFor(per_row, rows);
    const tile: u64 = @intCast(qsaScoreRowsPerTg(.h4, qsaScoreNsg(.h4)));
    if (fused and raw < rows and raw >= tile) return (raw / tile) * tile;
    return raw;
}

/// Pooled block counts `nb < nb_max` where `qsaSelectBlocks`'s row-chunked score sheet
/// (`qsaScoreRowsPerChunkFused`) hits local sawtooth peaks that can exceed the deep `nb_max`
/// probe whenever `nb_max` lands in a chunk-step trough (for example, at `reach = 786432` with
/// `rows = 2048` and 256 MiB sheet budget, `nb_max = 196608` aligns `raw = 341` down to the
/// 128-row `.h4` tile `256` -> 192 MiB sheet, whereas interior depths like `pos = 159744`
/// (`nb = 40448`, `rows_per = 1536` -> 237 MiB) and `nb = 34952` (`rows_per = 1920` -> 256 MiB)
/// ask significantly more scratch).
///
/// Emits up to 4 deduplicated interior `nb` values strictly below `nb_max`:
/// 1. Unsplit ceiling (`rows_per == rows`, `parts.len == 1`, up to full sheet budget).
/// 2. First split ceiling (largest `rows_per < rows`, maximizing `q_chunk` copy + `sorted[0]` + full sheet).
/// 3. Multi-full-chunk ceiling (`rows_per <= rows / 2`, `>= 2` full chunks accumulating `parts` beside full sheet).
/// 4. Deepest sawtooth tooth strictly below `nb_max` (just before `nb_max`'s step-down).
pub fn qsaScorePeakBlocks(n_idx: u64, rows: u64, nb_max: u64, fused: bool, buf: *[4]u64) []const u64 {
    const per_cell: u64 = if (fused) 4 else n_idx * 4;
    if (per_cell == 0 or rows <= 16 or nb_max <= 1) return buf[0..0];
    const cap_cells = qsaScoreSheetBudget() / per_cell;
    if (cap_cells == 0) return buf[0..0];

    // Below the unsplit ceiling `rows_per == rows` is constant, so sheet size grows monotonically
    // up to `nb_max` (already probed at `reach - rows`).
    const nb_unsplit = cap_cells / rows;
    if (nb_max <= nb_unsplit) return buf[0..0];

    const tile: u64 = @intCast(qsaScoreRowsPerTg(.h4, qsaScoreNsg(.h4)));
    var len: usize = 0;
    const push = struct {
        fn add(out: *[4]u64, n: *usize, nb: u64, limit: u64) void {
            if (nb == 0 or nb >= limit) return;
            for (out[0..n.*]) |prev| if (prev == nb) return;
            if (n.* < out.len) {
                out[n.*] = nb;
                n.* += 1;
            }
        }
    }.add;

    // 1. Unsplit ceiling (`rows_per == rows`).
    push(buf, &len, nb_unsplit, nb_max);

    // 2. First split plateau right endpoint (largest split `rows_per < rows`).
    const nb_first_split = nb_unsplit + 1;
    if (nb_first_split < nb_max) {
        const k_hi = qsaScoreRowsPerChunkFused(n_idx, nb_first_split, rows, fused);
        if (k_hi > 0 and k_hi < rows) {
            push(buf, &len, cap_cells / k_hi, nb_max);
        }
    }

    // 3. Multi-full-chunk plateau right endpoint (`rows_per <= rows / 2`, `>= 2` full chunks).
    if (rows >= 32) {
        const half = rows / 2;
        const k_half: u64 = if (fused and half >= tile) (half / tile) * tile else half;
        if (k_half >= 16 and k_half < rows) {
            push(buf, &len, cap_cells / k_half, nb_max);
        }
    }

    // 4. Deepest sawtooth tooth strictly below `nb_max` (just before `nb_max`'s step-down).
    const k_max = qsaScoreRowsPerChunkFused(n_idx, nb_max, rows, fused);
    if (k_max < rows) {
        const k_prev: u64 = if (fused and k_max >= tile)
            @min(rows, k_max + tile)
        else
            @min(rows, k_max + 1);
        if (k_prev > 0) {
            push(buf, &len, cap_cells / k_prev, nb_max);
        }
    }

    return buf[0..len];
}

/// Prefill transient of the block-gathered QSA path for ONE live layer.
/// Composed: matmul out + relu per head + scores + argpartition temps + selection.
/// Fused: the [rows,nb] f32 sheet (×4 when the select kernel is off) + selection.
pub fn qsaPrefillTransientBytes(n_idx: u64, fwd: u64, kv: u64, ratio: u64, idx_hd: u64) u64 {
    return qsaPrefillTransientBytesFor(n_idx, fwd, kv, ratio, idx_hd, ratio *| 512);
}

pub fn qsaPrefillTransientBytesFor(n_idx: u64, fwd: u64, kv: u64, ratio: u64, idx_hd: u64, budget: u64) u64 {
    if (ratio == 0) return 0;
    const nb = kv / ratio;
    const block_topk = if (budget > 0) budget / ratio else 0;
    const selection = fwd *| @min(nb, block_topk) *| 4;
    const fused = qsaScoreFusedActiveFor(1, @intCast(n_idx), @intCast(idx_hd));
    const cells = qsaBilledSheetCells(n_idx, nb, fwd, fused);
    if (fused) {
        const select_mult: u64 = if (qsaSelectKernelEnabled()) 1 else 4;
        return cells *| 4 *| select_mult +| selection;
    }
    return cells *| 4 *| (n_idx *| 2 +| 4) +| selection;
}

/// The score sheet's cells (rows x blocks) as billed.
pub fn qsaBilledSheetCells(n_idx: u64, nb: u64, fwd: u64, fused: bool) u64 {
    const per_cell: u64 = if (fused) 4 else n_idx *| 4;
    if (per_cell == 0 or nb == 0) return fwd *| nb;
    return @max(16 *| nb, @min(fwd *| nb, qsaScoreSheetBudget() / per_cell));
}

/// The same select on the engine of our own, which chains the head weighting into the score.
pub fn qsaPrefillTransientBytesEngine(n_idx: u64, fwd: u64, kv: u64, ratio: u64, idx_hd: u64) u64 {
    return qsaPrefillTransientBytesEngineFor(n_idx, fwd, kv, ratio, idx_hd, ratio *| 512);
}

pub fn qsaPrefillTransientBytesEngineFor(n_idx: u64, fwd: u64, kv: u64, ratio: u64, idx_hd: u64, budget: u64) u64 {
    if (ratio == 0) return 0;
    const nb = kv / ratio;
    const block_topk = if (budget > 0) budget / ratio else 0;
    const selection = fwd *| @min(nb, block_topk) *| 4;
    const fused = qsaScoreFusedActiveFor(1, @intCast(n_idx), @intCast(idx_hd));
    const cells = qsaBilledSheetCells(n_idx, nb, fwd, fused);
    const sheet: u64 = if (fused) cells *| 4 else cells *| 4 *| (2 *| n_idx +| 1);
    return sheet +| selection;
}

// ── Pooled-key norm and composed RoPE helpers ──

/// Arm seam for the parity tests and the fwd-ubench A/B: false runs the composed chain.
pub var qsa_pool_rope_fused_override: ?bool = null;

pub fn qsaPoolRopeFusedEnabled() bool {
    return qsa_pool_rope_fused_override orelse true;
}

/// `rms_norm(bf16(mean_f32(kb4, axis 2)), w)` → `[B, nb, D]`.
pub fn qsaPoolNorm(self: *Trunk, kb4: mlx.mlx_array, norm_w: mlx.mlx_array) !mlx.mlx_array {
    var kb_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kb_f32);
    try mlx.check(mlx.mlx_astype(&kb_f32, kb4, .float32, self.s));
    var pooled_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pooled_f32);
    try mlx.check(mlx.mlx_mean_axis(&pooled_f32, kb_f32, 2, false, self.s));
    var pooled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pooled);
    try mlx.check(mlx.mlx_astype(&pooled, pooled_f32, .bfloat16, self.s));
    return self.rmsNorm(pooled, norm_w);
}

/// Scalar partial RoPE of the normed pooled keys `pn [B, nb, D]`, row i at cos/sin row i.
pub fn qsaPooledRopeComposed(self: *Trunk, pn: mlx.mlx_array, rope_dims: c_int, cosv: mlx.mlx_array, sinv: mlx.mlx_array) !mlx.mlx_array {
    const sh = mlx.getShape(pn);
    var pn4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pn4);
    try mlx.check(mlx.mlx_expand_dims(&pn4, pn, 1, self.s));
    const roped = try self.ropeApplyCosSin(pn4, rope_dims, cosv, sinv);
    defer _ = mlx.mlx_array_free(roped);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, roped, &[_]c_int{ sh[0], sh[1], sh[2] }, 3, self.s));
    return out;
}

/// Keyed on what the config reads: output `[1, rows, kb]`, grid `(tg, rows, 1)`, templates
/// TGS and K. `nb` is a runtime shape (it advances every `ratio` decode tokens).
pub const QsaSelectCfgKey = struct { rows: c_int, k: c_int, tg: c_int, digits: c_int };
pub var qsa_select_cfgs = QsaCfgCache(QsaSelectCfgKey, 1){};
pub fn qsaSelectCfgBuilds() usize {
    return qsa_select_cfgs.builds;
}

pub var qsa_select_kernel_override: ?bool = null;

/// Fused QSA block select; the override restores the argpartition chain.
pub fn qsaSelectKernelEnabled() bool {
    return qsa_select_kernel_override orelse true;
}

pub var qsa_select_split_override: ?bool = null;

pub fn qsaSelectSplitEnabled() bool {
    return qsa_select_split_override orelse true;
}

pub const QsaSelectSplitCfgKey = struct { rows: c_int, k: c_int, slice_tg: c_int, merge_tg: c_int, digits: c_int };
pub var qsa_select_split_cfgs = QsaCfgCache(QsaSelectSplitCfgKey, 2){};
pub fn qsaSelectSplitCfgBuilds() usize {
    return qsa_select_split_cfgs.builds;
}

pub const QsaScoreLayout = enum(u8) { base = 0, h4 = 1 };
pub const QsaScoreSimdArm = enum(u8) { warp = 0, tiled = 1 };

pub var qsa_score_fused_override: ?bool = null;
pub var qsa_score_probe_flip_override: bool = false;
pub var qsa_score_layout_override: ?QsaScoreLayout = null;
pub var qsa_score_simd_arm_override: ?QsaScoreSimdArm = null;
pub var qsa_score_tf32_override: ?bool = null;
var qsa_score_tf32_env: ?bool = null;
var qsa_score_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var qsa_score_kernel_builds: usize = 0;
var qsa_score_simd_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;

pub fn qsaScoreKernelBuilt() bool {
    return qsa_score_kernel_cached != null;
}

pub fn qsaScoreKernelBuilds() usize {
    return qsa_score_kernel_builds;
}

pub fn qsaScoreSimdKernelBuilt() bool {
    return qsa_score_simd_kernel_cached != null;
}

pub fn qsaScoreFusedEnabled() bool {
    return qsa_score_fused_override orelse true;
}

/// Pure config/env check (independent of runtime probe verdict) for envelope key hashing.
pub fn qsaScoreFusedConfigured() bool {
    return qsaScoreFusedEnabled() and qsaScoreTf32Enabled();
}

/// Separate per-side trials for NAX (`sushi_qsa_score`), narrow NAX decode (pure-SIMD warp arm
/// at S=1..4), and pure-SIMD (`sushi_qsa_score_simd`) so toggling `forceMatrix` in tests or
/// running across MLX/Cooler sides never conflates verdicts or leaks latched errors.
var qsa_score_nax_trial: arm_trial.Verdict = .{};
var qsa_score_nax_narrow_trial: arm_trial.Verdict = .{};
var qsa_score_simd_trial: arm_trial.Verdict = .{};

fn qsaScoreTrialPtr() *arm_trial.Verdict {
    return if (verifyQmmNaxAvailable()) &qsa_score_nax_trial else &qsa_score_simd_trial;
}

pub fn qsaScoreFusedActive() bool {
    if (!qsaScoreFusedEnabled()) return false;
    if (!qsaScoreTf32Enabled()) return false;
    return qsaScoreFusedProbeOk();
}

fn qsaScoreFusedProbeOk() bool {
    return qsaScoreTrialPtr().kept(arm_trial.making());
}

pub fn qsaScoreFusedProbeFailed() bool {
    return qsaScoreTrialPtr().declined(arm_trial.making());
}

pub fn qsaScoreFusedProbeReset() void {
    qsa_score_nax_trial.reset();
    qsa_score_nax_narrow_trial.reset();
    qsa_score_simd_trial.reset();
}

/// Probes the active fused score kernel (NAX `sushi_qsa_score` on G17+ or pure-SIMD `sushi_qsa_score_simd`
/// off-NAX) once a process per side (`s`: the load's stream or a forward's).
pub fn qsaScoreFusedArm(s: mlx.mlx_stream) !void {
    const side = arm_trial.sideOf(s);
    const trial = qsaScoreTrialPtr();
    if (trial.tried(side)) return;
    if (!qsaScoreFusedEnabled() or !qsaScoreTf32Enabled()) return;
    const is_nax = verifyQmmNaxAvailable();
    const ok = if (is_nax)
        try arm_trial.run(s, qwen4_qsa_state.probeTrial(qsaScoreFusedRunProbeNax), .{s})
    else
        try arm_trial.run(s, qwen4_qsa_state.probeTrial(qsaScoreFusedRunProbeSimd), .{s});
    trial.set(side, ok);
    if (is_nax and ok and !qsa_score_nax_narrow_trial.tried(side)) {
        // Narrow S=1..4 decode arm: probe through `arm_trial.run` so any MLX error is dropped cleanly
        // and the per-side verdict stays independent of the wide NAX verdict above.
        const narrow_ok = try arm_trial.run(s, qwen4_qsa_state.probeTrial(qsaScoreNaxNarrowProbe), .{s});
        qsa_score_nax_narrow_trial.set(side, narrow_ok);
    }
}

pub fn qsaScoreFusedActiveFor(batch: c_int, n_idx: c_int, idx_hd: c_int) bool {
    return qsaScoreFusedActive() and batch == 1 and n_idx == 4 and (idx_hd == 128 or idx_hd == 256);
}

fn qsaScoreTf32ValueOn(raw: []const u8) bool {
    var i: usize = 0;
    while (i < raw.len and std.ascii.isWhitespace(raw[i])) : (i += 1) {}
    if (i >= raw.len) return false;
    var sign: i32 = 1;
    if (raw[i] == '-') {
        sign = -1;
        i += 1;
    } else if (raw[i] == '+') {
        i += 1;
    }
    var val: i64 = 0;
    var any = false;
    while (i < raw.len) : (i += 1) {
        const c = raw[i];
        if (c < '0' or c > '9') break;
        any = true;
        val = val * 10 + @as(i64, c - '0');
    }
    if (!any) return false;
    return (if (sign < 0) -val else val) != 0;
}

fn qsaScoreTf32Enabled() bool {
    if (qsa_score_tf32_override) |v| return v;
    if (qsa_score_tf32_env) |v| return v;
    const v = blk: {
        const raw = std.c.getenv("MLX_ENABLE_TF32") orelse break :blk true;
        break :blk qsaScoreTf32ValueOn(std.mem.sliceTo(raw, 0));
    };
    qsa_score_tf32_env = v;
    return v;
}

fn qsaScoreLayoutFor(rows: c_int) QsaScoreLayout {
    if (qsa_score_layout_override) |v| return v;
    return if (rows >= 128) .h4 else .base;
}

fn qsaScoreNsg(layout: QsaScoreLayout) c_int {
    return if (layout == .h4) 8 else 4;
}

fn qsaScoreRowsPerTg(layout: QsaScoreLayout, nsg: c_int) c_int {
    return nsg * (if (layout == .h4) @as(c_int, 16) else 4);
}

pub const QSA_SCORE_SLAB_BLOCKS: c_int = 64;
/// The bf16 pooled-key tile of the pre-`3195a72f` score kernel: no longer read (the kernel now
/// stages Q and POOL as direct cooperative tensors), kept for the kernel contract's TG accounting.
pub const QSA_SCORE_TILE_STRIDE: c_int = QSA_SCORE_SLAB_BLOCKS + 4;

pub fn qsaScoreNslab(nb: c_int) u32 {
    return @intCast(@divTrunc(nb + QSA_SCORE_SLAB_BLOCKS - 1, QSA_SCORE_SLAB_BLOCKS));
}

pub fn qsaScoreNsh(nslab: u32) u32 {
    return @max(@as(u32, 1), nslab);
}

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

pub const QSA_SCORE_SIMD_TILED_MIN_ROWS: c_int = 16;

pub fn qsaScoreSimdArmFor(rows: c_int) QsaScoreSimdArm {
    if (qsa_score_simd_arm_override) |v| return v;
    return if (rows >= QSA_SCORE_SIMD_TILED_MIN_ROWS) .tiled else .warp;
}

/// Narrow NAX decode (#1655 concept): the `sushi_qsa_score` base layout tiles R_TG = 16 rows a
/// threadgroup (4 simdgroups x 4 rows), so an S=1..4 long-context decode step pads the wide NAX
/// matmul2d up to 16x and spends tensor-core rows on zeros. Route those rows onto the pure-SIMD
/// warp arm instead: it stages POOL once into FP32 registers with zero barriers and loops over the
/// few rows, which is strictly cheaper at decode widths for BOTH `qwen4_moe` (idx_hd 128) and
/// `qwen4_exp` (idx_hd 256). Gated by its own tolerance probe against the composed tf32 sheet so a
/// machine where the SIMD arm declines keeps the bit-exact NAX path.
pub const QSA_SCORE_NAX_NARROW_MAX_ROWS: c_int = 4;
pub var qsa_score_nax_narrow_override: ?bool = null;

pub fn qsaScoreNaxNarrowEnabled() bool {
    if (qsa_score_nax_narrow_override) |v| return v;
    // An explicit wide NAX layout pin (`.base` / `.h4`) takes precedence over the narrow pure-SIMD detour.
    if (qsa_score_layout_override != null) return false;
    return qsa_score_nax_narrow_trial.kept(arm_trial.making());
}

/// Whether a NAX fused-score launch of `rows` queries should take the narrow pure-SIMD path.
pub fn qsaScoreNaxNarrowServes(rows: c_int) bool {
    return rows >= 1 and rows <= QSA_SCORE_NAX_NARROW_MAX_ROWS and qsaScoreNaxNarrowEnabled();
}

/// Probe the narrow warp arm at its minimal corner widths (`1` and `4`, since `rows` is a runtime
/// argument rather than a PSO template arg), both index-head dims (moe 128 / exp 256), and odd
/// `nb=701` to pre-warm both warp PSOs and exercise tail lanes + unaligned scalar OUT stores.
fn qsaScoreNaxNarrowProbe(s: mlx.mlx_stream) bool {
    const widths = [_]c_int{ 1, QSA_SCORE_NAX_NARROW_MAX_ROWS };
    const dims = [_]c_int{ 128, 256 };
    for (dims) |idx_hd| {
        for (widths) |rows| {
            if (!qsaScoreFusedProbeLayoutSimd(s, rows, 701, idx_hd, .warp)) return false;
        }
    }
    return true;
}

/// Pure-Metal SIMD helpers for `sushi_qsa_score_simd` (zero MPP/NAX dependency):
/// Apple Silicon `simdgroup_float8x8` lane coordinates, exact bitwise BF16->F32 unpack,
/// register-resident 8x8 FP32 MMA, vectorized warp dots, and bank-conflict-free TG staging.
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

/// Pure-SIMD fused QSA block scorer for non-NAX Apple Silicon (M1-M4 / fallback), supporting
/// `KDIMVAL in {128, 256}` and arbitrary `NHVAL >= 1` (`NHVAL == 4` register-resident fast path).
/// - `ARM == 0` (`S = 1..15` decode/verify): 4 simdgroups (128t), 1 simdgroup per key block,
///   reads BF16 `POOL` once into FP32 registers and loops over all `rows`, 0 TG barriers.
/// - `ARM == 1` (`S >= 16` prefill): 8 simdgroups (256t, 4x2 grid) over `32 x 64` output tile,
///   `9.0 KiB` bank-conflict-free transposed BF16 `ktile[64 * 72]`, bitwise BF16->F32 unpack into
///   `simdgroup_float8x8` FP32 MMA, zero TG epilogue scratch.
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

const QsaScoreCfgKey = struct { nsg: c_int, rows: c_int, nb: c_int, layout: u8, idx_hd: c_int };
var qsa_score_cfgs = QsaCfgCache(QsaScoreCfgKey, 1){};
var qsa_score_engaged_bits: OneShotBits = .{};

const QsaScoreSimdCfgKey = struct { rows: c_int, nb: c_int, n_idx: c_int, idx_hd: c_int, arm: u8 };
var qsa_score_simd_cfgs = QsaCfgCache(QsaScoreSimdCfgKey, 1){};
var qsa_score_simd_engaged_bits: OneShotBits = .{};

fn getQsaScoreKernel() !mlx.mlx_fast_metal_kernel {
    if (!verifyQmmNaxAvailable()) return error.NaxUnavailable;
    if (qsa_score_kernel_cached) |kk| return kk;
    const input_names = [_][*:0]const u8{ "Q", "POOL" };
    const output_names = [_][*:0]const u8{"OUT"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_qsa_score",
        in_vec,
        out_vec,
        QSA_SCORE_KERNEL_SOURCE,
        QSA_SCORE_KERNEL_HEADER,
        // row-contiguous is load-bearing: q is an axis-2 slice whose parent head stride is
        // S*128; the copy is what makes Q_shape[2] the physical row stride the kernel indexes by
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_score_kernel_cached = kernel;
    qsa_score_kernel_builds += 1;
    return kernel;
}

fn getQsaScoreSimdKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_score_simd_kernel_cached) |kk| return kk;
    const input_names = [_][*:0]const u8{ "Q", "POOL" };
    const output_names = [_][*:0]const u8{"OUT"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_qsa_score_simd",
        in_vec,
        out_vec,
        QSA_SCORE_SIMD_KERNEL_SOURCE,
        QSA_SCORE_SIMD_KERNEL_HEADER,
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_score_simd_kernel_cached = kernel;
    return kernel;
}

pub fn qsaScoreSheetComposed(s: mlx.mlx_stream, q: mlx.mlx_array, k32t: mlx.mlx_array) !mlx.mlx_array {
    if (k32t.ctx == null) return error.QsaScoreBankMissing;
    var q32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q32);
    try mlx.check(mlx.mlx_astype(&q32, q, .float32, s));
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_matmul(&sc, q32, k32t, s));
    const zero = try mlx.newFloat(0.0);
    defer _ = mlx.mlx_array_free(zero);
    var relu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(relu);
    try mlx.check(mlx.mlx_maximum(&relu, sc, zero, s));
    var scores = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_sum_axis(&scores, relu, 1, false, s));
    return scores;
}

pub fn qsaScoreK32tFromPooled(s: mlx.mlx_stream, pooled: mlx.mlx_array) !mlx.mlx_array {
    const ps = mlx.getShape(pooled);
    var k4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k4);
    try mlx.check(mlx.mlx_reshape(&k4, pooled, &[_]c_int{ ps[0], 1, ps[1], ps[2] }, 4, s));
    const perm = [_]c_int{ 0, 1, 3, 2 };
    var kt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kt);
    try mlx.check(mlx.mlx_transpose_axes(&kt, k4, &perm, 4, s));
    var k32 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k32);
    try mlx.check(mlx.mlx_astype(&k32, kt, .float32, s));
    return k32;
}

fn qsaScoreFusedFillConfig(config: mlx.mlx_fast_metal_kernel_config, rows: c_int, nb: c_int, nsg: c_int, ngrp: c_int, nsh: c_int, layout: QsaScoreLayout, idx_hd: c_int) !void {
    const o_shape = [_]c_int{ 1, rows, nb };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, nsh * nsg * 32, ngrp, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSGVAL", nsg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "USEH4VAL", if (layout == .h4) 1 else 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "KDIMVAL", idx_hd));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "SLABVAL", QSA_SCORE_SLAB_BLOCKS));
}

fn qsaScoreSimdFillConfig(config: mlx.mlx_fast_metal_kernel_config, rows: c_int, nb: c_int, n_idx: c_int, idx_hd: c_int, arm: QsaScoreSimdArm) !void {
    const o_shape = [_]c_int{ 1, rows, nb };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 3, .float32));
    switch (arm) {
        .warp => {
            const ntg: c_int = @divTrunc(nb + 3, 4);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, ntg * 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 128, 1, 1));
        },
        .tiled => {
            const ng: c_int = @divTrunc(nb + 63, 64);
            const rg: c_int = @divTrunc(rows + 31, 32);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, ng * 256, rg, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1));
        },
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "ARM", @backingInt(arm)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NHVAL", n_idx));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "KDIMVAL", idx_hd));
}

pub fn qsaScoreSimdDispatchWithArm(s: mlx.mlx_stream, q: mlx.mlx_array, pooled: mlx.mlx_array, arm: QsaScoreSimdArm) !mlx.mlx_array {
    const qs = mlx.getShape(q);
    const ps = mlx.getShape(pooled);
    const n_idx = qs[1];
    const rows = qs[2];
    const idx_hd = qs[3];
    const nb = ps[1];
    const kernel = try getQsaScoreSimdKernel();
    const key = QsaScoreSimdCfgKey{
        .rows = rows,
        .nb = nb,
        .n_idx = n_idx,
        .idx_hd = idx_hd,
        .arm = @backingInt(arm),
    };
    const score_cfgs: [1]mlx.mlx_fast_metal_kernel_config = qsa_score_simd_cfgs.get(key) orelse blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        try qsaScoreSimdFillConfig(config, rows, nb, n_idx, idx_hd, arm);
        qsa_score_simd_cfgs.put(key, .{config});
        break :blk .{config};
    };
    const inputs_arr = [_]mlx.mlx_array{ q, pooled };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, score_cfgs[0], s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    if (qsa_score_simd_engaged_bits.take(qsaWidthBucket(rows))) {
        log.debug(
            "[qsa-score-simd] engaged (S={d} nb={d} nh={d} D={d} arm={s})\n",
            .{ rows, nb, n_idx, idx_hd, if (arm == .tiled) "tiled" else "warp" },
        );
    }
    return out;
}

pub fn qsaScoreSimdDispatch(s: mlx.mlx_stream, q: mlx.mlx_array, pooled: mlx.mlx_array) !mlx.mlx_array {
    const rows = mlx.getShape(q)[2];
    return qsaScoreSimdDispatchWithArm(s, q, pooled, qsaScoreSimdArmFor(rows));
}

fn qsaScoreFusedDispatchNax(s: mlx.mlx_stream, q: mlx.mlx_array, pooled: mlx.mlx_array) !mlx.mlx_array {
    const qs = mlx.getShape(q);
    const rows = qs[2];
    // S=1..4 decode: skip the 16-row wide NAX tile's padding and score on the pure-SIMD warp arm.
    if (qsaScoreNaxNarrowServes(rows)) return qsaScoreSimdDispatchWithArm(s, q, pooled, .warp);
    const ps = mlx.getShape(pooled);
    const idx_hd = qs[3];
    const nb = ps[1];
    const layout = qsaScoreLayoutFor(rows);
    const nsg = qsaScoreNsg(layout);
    const r_tg = qsaScoreRowsPerTg(layout, nsg);
    const ngrp: c_int = @divTrunc(rows + r_tg - 1, r_tg);
    const nslab: u32 = qsaScoreNslab(nb);
    const nsh: c_int = @intCast(qsaScoreNsh(nslab));
    const kernel = try getQsaScoreKernel();
    const key = QsaScoreCfgKey{
        .nsg = nsg,
        .rows = rows,
        .nb = nb,
        .layout = @backingInt(layout),
        .idx_hd = idx_hd,
    };
    const score_cfgs: [1]mlx.mlx_fast_metal_kernel_config = qsa_score_cfgs.get(key) orelse blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        try qsaScoreFusedFillConfig(config, rows, nb, nsg, ngrp, nsh, layout, idx_hd);
        qsa_score_cfgs.put(key, .{config});
        break :blk .{config};
    };
    const inputs_arr = [_]mlx.mlx_array{ q, pooled };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, score_cfgs[0], s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    if (qsa_score_engaged_bits.take(qsaWidthBucket(rows))) {
        log.debug(
            "[qsa-score] engaged (S={d} nb={d} D={d} layout={s} nsg={d} nsh={d})\n",
            .{ rows, nb, idx_hd, if (layout == .h4) "h4" else "base", nsg, nsh },
        );
    }
    return out;
}

pub fn qsaScoreFusedDispatch(s: mlx.mlx_stream, q: mlx.mlx_array, pooled: mlx.mlx_array) !mlx.mlx_array {
    if (verifyQmmNaxAvailable()) return qsaScoreFusedDispatchNax(s, q, pooled);
    return qsaScoreSimdDispatch(s, q, pooled);
}

fn qsaScoreFusedProbeLayoutNax(s: mlx.mlx_stream, rows: c_int, nb: c_int, idx_hd: c_int) bool {
    const q = qsaProbeLcgBf16(s, &[_]c_int{ 1, 4, rows, idx_hd }, 0x51C04E11) orelse return false;
    defer _ = mlx.mlx_array_free(q);
    const pooled = qsaProbeLcgBf16(s, &[_]c_int{ 1, nb, idx_hd }, 0xA5A55A5A) orelse return false;
    defer _ = mlx.mlx_array_free(pooled);
    const k32t = qsaScoreK32tFromPooled(s, pooled) catch return false;
    defer _ = mlx.mlx_array_free(k32t);
    const want = qsaScoreSheetComposed(s, q, k32t) catch return false;
    defer _ = mlx.mlx_array_free(want);
    var got = qsaScoreFusedDispatchNax(s, q, pooled) catch return false;
    defer _ = mlx.mlx_array_free(got);
    if (qsa_score_probe_flip_override) {
        const flipped = qsaProbeCorruptFirst(s, got) orelse return false;
        _ = mlx.mlx_array_free(got);
        got = flipped;
    }
    if (mlx.mlx_array_eval(got) != 0 or mlx.mlx_array_eval(want) != 0) return false;
    if (!qsaProbeBitEqual(s, got, want)) {
        log.info("[qsa-score] disabled: probe mismatch ({s} D={d})\n", .{ if (rows >= 128) "h4" else "base", idx_hd });
        return false;
    }
    return true;
}

const QSA_SCORE_SIMD_PROBE_MAX_ABS: f32 = 1e-4;

fn qsaScoreFusedProbeLayoutSimd(s: mlx.mlx_stream, rows: c_int, nb: c_int, idx_hd: c_int, arm: QsaScoreSimdArm) bool {
    const q = qsaProbeLcgBf16(s, &[_]c_int{ 1, 4, rows, idx_hd }, 0x51C04E11) orelse return false;
    defer _ = mlx.mlx_array_free(q);
    const pooled = qsaProbeLcgBf16(s, &[_]c_int{ 1, nb, idx_hd }, 0xA5A55A5A) orelse return false;
    defer _ = mlx.mlx_array_free(pooled);
    const k32t = qsaScoreK32tFromPooled(s, pooled) catch return false;
    defer _ = mlx.mlx_array_free(k32t);
    const want = qsaScoreSheetComposed(s, q, k32t) catch return false;
    defer _ = mlx.mlx_array_free(want);
    var got = qsaScoreSimdDispatchWithArm(s, q, pooled, arm) catch return false;
    defer _ = mlx.mlx_array_free(got);
    if (qsa_score_probe_flip_override) {
        const flipped = qsaProbeCorruptFirst(s, got) orelse return false;
        _ = mlx.mlx_array_free(got);
        got = flipped;
    }
    if (mlx.mlx_array_eval(got) != 0 or mlx.mlx_array_eval(want) != 0) return false;
    if (!qsaProbeAllFinite(s, got)) {
        log.info("[qsa-score-simd] disabled: probe non-finite ({s} D={d})\n", .{ if (arm == .tiled) "tiled" else "warp", idx_hd });
        return false;
    }
    const diff = qsaProbeMaxAbsDiff(s, got, want) orelse return false;
    if (diff > QSA_SCORE_SIMD_PROBE_MAX_ABS) {
        log.info("[qsa-score-simd] disabled: probe mismatch ({s} D={d} max_abs={e:.3})\n", .{ if (arm == .tiled) "tiled" else "warp", idx_hd, diff });
        return false;
    }
    return true;
}

fn qsaScoreFusedRunProbeNax(s: mlx.mlx_stream) bool {
    if (mlx.noGpuBackend()) {
        log.info("[qsa-score] disabled: no gpu\n", .{});
        return false;
    }
    if (!mlx.streamIsGpu(s)) {
        log.info("[qsa-score] disabled: not gpu stream\n", .{});
        return false;
    }
    _ = getQsaScoreKernel() catch |e| {
        log.info("[qsa-score] disabled: {s}\n", .{@errorName(e)});
        return false;
    };
    if (!qsaScoreFusedProbeLayoutNax(s, 16, 700, 128)) return false;
    if (!qsaScoreFusedProbeLayoutNax(s, 128, 700, 128)) return false;
    if (!qsaScoreFusedProbeLayoutNax(s, 16, 700, 256)) return false;
    if (!qsaScoreFusedProbeLayoutNax(s, 128, 700, 256)) return false;
    return true;
}

fn qsaScoreFusedRunProbeSimd(s: mlx.mlx_stream) bool {
    if (mlx.noGpuBackend()) {
        log.info("[qsa-score-simd] disabled: no gpu\n", .{});
        return false;
    }
    if (!mlx.streamIsGpu(s)) {
        log.info("[qsa-score-simd] disabled: not gpu stream\n", .{});
        return false;
    }
    _ = getQsaScoreSimdKernel() catch |e| {
        log.info("[qsa-score-simd] disabled: {s}\n", .{@errorName(e)});
        return false;
    };
    // Probe and pre-warm all 4 (arm x idx_hd) PSO specializations before Cooler seals.
    // Odd nb=701 exercises tail lanes and non-8-byte-aligned scalar OUT stores on both arms.
    if (!qsaScoreFusedProbeLayoutSimd(s, 4, 701, 128, .warp)) return false;
    if (!qsaScoreFusedProbeLayoutSimd(s, 32, 701, 128, .tiled)) return false;
    if (!qsaScoreFusedProbeLayoutSimd(s, 4, 701, 256, .warp)) return false;
    if (!qsaScoreFusedProbeLayoutSimd(s, 32, 701, 256, .tiled)) return false;
    return true;
}

pub fn qsaScoreRowsPerChunk(n_idx: u64, nb: u64, rows: u64, idx_hd: u64) u64 {
    return qsaScoreRowsPerChunkFused(n_idx, nb, rows, qsaScoreFusedActiveFor(1, @intCast(n_idx), @intCast(idx_hd)));
}

/// The QSA pooled-block RoPE tables, shared by every full-attention layer and across
/// forwards while the key holds. The key is the block position (`base`, `step`, `n`, dtype)
/// plus, on the M-RoPE arm, the position table compared by pointer and length; the pointer
/// is never dereferenced. The owner slot frees that table only after
/// `markQsaPooledRopeStale`, so a same-address table cannot hit. Connection threads write
/// only the atomic `stale`; the inference thread frees.
pub const QsaPooledRope = struct {
    base: c_int = 0,
    step: c_int = 0,
    n: c_int = 0,
    dtype: mlx.mlx_dtype = .float32,
    mrope: bool = false,
    mrope_pos: ?[]const i32 = null,
    mrope_total: usize = 0,
    mrope_delta: i32 = 0,
    mrope_base: usize = 0,
    cos: mlx.mlx_array = .{ .ctx = null },
    sin: mlx.mlx_array = .{ .ctx = null },
    /// Rebuild counter.
    builds: usize = 0,
    stale: std.atomic.Value(bool) = .init(false),

    pub fn deinit(self: *QsaPooledRope) void {
        if (self.cos.ctx != null) _ = mlx.mlx_array_free(self.cos);
        if (self.sin.ctx != null) _ = mlx.mlx_array_free(self.sin);
        self.cos = .{ .ctx = null };
        self.sin = .{ .ctx = null };
        self.mrope_pos = null;
        self.stale.store(false, .monotonic);
    }
};

/// The nb-keyed constants of the QSA block selection, built once per (nb, ratio) instead of
/// once per full-attention layer. A key mismatch rebuilds.
pub const QsaBlockConsts = struct {
    nb: c_int = 0,
    ratio: c_int = 0,
    /// int32 `[1, nb]`: the last cache position of each complete block.
    blk_end2: mlx.mlx_array = .{ .ctx = null },
    /// f32 `[nb]`: `b * 1e-7`, the index-descending bias reproducing torch.topk's lower-index-wins.
    tie_bias: mlx.mlx_array = .{ .ctx = null },
    /// Rebuild counter.
    builds: usize = 0,

    pub fn deinit(self: *QsaBlockConsts) void {
        if (self.blk_end2.ctx != null) _ = mlx.mlx_array_free(self.blk_end2);
        if (self.tie_bias.ctx != null) _ = mlx.mlx_array_free(self.tie_bias);
        self.blk_end2 = .{ .ctx = null };
        self.tie_bias = .{ .ctx = null };
        self.nb = 0;
        self.ratio = 0;
    }

    pub const Temp = struct {
        blk_end2: mlx.mlx_array,
        tie_bias: mlx.mlx_array,
        owned: bool,

        pub fn deinit(t: Temp) void {
            if (!t.owned) return;
            if (t.blk_end2.ctx != null) _ = mlx.mlx_array_free(t.blk_end2);
            if (t.tie_bias.ctx != null) _ = mlx.mlx_array_free(t.tie_bias);
        }
    };

    /// Returns `{ blk_end2, tie_bias }` cached when `transient == false`, or freshly built
    /// temporary arrays that `Temp.deinit` frees inside the current scope when `transient == true`.
    pub fn acquire(self: *QsaBlockConsts, s: mlx.mlx_stream, nb: c_int, ratio: c_int, transient: bool) !Temp {
        if (!transient) {
            try self.ensure(s, nb, ratio);
            return .{ .blk_end2 = self.blk_end2, .tie_bias = self.tie_bias, .owned = false };
        }
        var blk_end = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_end);
        try mlx.check(mlx.mlx_arange(&blk_end, @floatFromInt(ratio - 1), @floatFromInt(nb * ratio), @floatFromInt(ratio), .int32, s));
        var blk_end2 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(blk_end2);
        try mlx.check(mlx.mlx_reshape(&blk_end2, blk_end, &[_]c_int{ 1, nb }, 2, s));
        var blk_idx_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_idx_f);
        try mlx.check(mlx.mlx_arange(&blk_idx_f, 0, @floatFromInt(nb), 1.0, .float32, s));
        const tie_eps = try mlx.newFloat(1e-7);
        defer _ = mlx.mlx_array_free(tie_eps);
        var tie_bias = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tie_bias);
        try mlx.check(mlx.mlx_multiply(&tie_bias, blk_idx_f, tie_eps, s));
        return .{ .blk_end2 = blk_end2, .tie_bias = tie_bias, .owned = true };
    }

    /// After this returns, `blk_end2`/`tie_bias` are borrowed handles valid until the next `ensure` with a different key.
    pub fn ensure(self: *QsaBlockConsts, s: mlx.mlx_stream, nb: c_int, ratio: c_int) !void {
        if (self.blk_end2.ctx != null and self.nb == nb and self.ratio == ratio) return;
        self.deinit();
        errdefer self.deinit();
        var blk_end = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_end);
        try mlx.check(mlx.mlx_arange(&blk_end, @floatFromInt(ratio - 1), @floatFromInt(nb * ratio), @floatFromInt(ratio), .int32, s));
        self.blk_end2 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&self.blk_end2, blk_end, &[_]c_int{ 1, nb }, 2, s));
        var blk_idx_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_idx_f);
        try mlx.check(mlx.mlx_arange(&blk_idx_f, 0, @floatFromInt(nb), 1.0, .float32, s));
        const tie_eps = try mlx.newFloat(1e-7);
        defer _ = mlx.mlx_array_free(tie_eps);
        self.tie_bias = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&self.tie_bias, blk_idx_f, tie_eps, s));
        self.nb = nb;
        self.ratio = ratio;
        self.builds += 1;
    }
};

/// Fused launches since the fwd-ubench last zeroed it: an A/B arm's proof of engagement.
pub var qsa_pool_rope_dispatches: usize = 0;
/// Config builds whose template args changed; each new tuple is a pipeline compile.
var qsa_pool_rope_tpl_switches: usize = 0;

// Ported from upstream mlx-serve #556 (Samuel Reed). Mirrors each rounding of the composed chain:
//   mean = f32 sum in row order r = 0..R-1 times f32(1/R), then bf16 (MLX's order only while
//          R <= QSA_POOL_SERIAL_MAX_R);
//   norm = `rms_single_row` at D = 128: 32 lanes x 4 reads, simd_sum, precise rsqrt, w * T(x * inv);
//   rope = the bf16 cos/sin table, bf16(bf16(x*cos) + bf16(rot*sin)) as MLX's binary kernels round.
// One simdgroup per pooled row. For D=128 lane l owns 4l..4l+3; for D=256 lane l owns both halves
// (4l..4l+3 and 128+4l..128+4l+3) and adds `simd_sum(s0) + simd_sum(s1)` so the f32 reduction tree
// matches MLX's and Cooler's 64-thread `rms_single_row` bit-for-bit on every input.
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

/// Largest block ratio whose f32 block sum MLX folds in row order 0..R-1. The mean over axis 2 of
/// `[B, nb, R, D]` is `col_reduce_small` with threadgroup_y = min(8, R): up to 8 rows each y-thread
/// owns one row and lid.y 0 folds them in order; past 8 threads pre-sum rows y, y+8, ... or trees.
const QSA_POOL_SERIAL_MAX_R: c_int = 8;

var qsa_pool_rope_kernel: ?mlx.mlx_fast_metal_kernel = null;
var qsa_pool_rope_engaged: bool = false;
const QsaPoolRopeCfgKey = struct { tpl: [4]c_int, b: c_int, nb: c_int };
var qsa_pool_rope_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var qsa_pool_rope_cfg_key: QsaPoolRopeCfgKey = std.mem.zeroes(QsaPoolRopeCfgKey);

fn getQsaPoolRopeKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_pool_rope_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "kb", "norm_w", "cosv", "sinv", "eps", "inv_r", "nblk" };
    const output_names = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("sushi_qsa_pool_rope", in_vec, out_vec, QSA_POOL_ROPE_SOURCE, "", true, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_pool_rope_kernel = kernel;
    return kernel;
}

/// Pooled block keys in one launch: f32 block mean, bf16, rms_norm(w), then partial RoPE with the
/// bf16 cos/sin table `[nb, rope_dims]`. Null → the caller runs `qsaPoolNorm` + `qsaPooledRopeComposed`.
pub fn qsaPoolNormRopeFused(
    s: mlx.mlx_stream,
    kb4: mlx.mlx_array, // [B, nb, R, D] bf16
    norm_w: mlx.mlx_array, // [D] bf16
    eps: f32,
    cosv: mlx.mlx_array, // [nb, rope_dims] bf16
    sinv: mlx.mlx_array,
    rope_dims: c_int,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    const ksh = mlx.getShape(kb4);
    const wsh = mlx.getShape(norm_w);
    const csh = mlx.getShape(cosv);
    if (ksh.len != 4 or (ksh[3] != 128 and ksh[3] != 256) or ksh[1] < 1 or ksh[2] < 1 or ksh[2] > QSA_POOL_SERIAL_MAX_R) return null;
    const d = ksh[3];
    if (wsh.len != 1 or wsh[0] != d) return null;
    // rotate_half's partner must sit whole lanes away in chunk 0 (HALF % 4 == 0, RD <= 128), or full-width RD == 256.
    if (rope_dims <= 0 or rope_dims > d or @mod(rope_dims, 8) != 0) return null;
    if (d == 256 and rope_dims > 128 and rope_dims != 256) return null;
    if (csh.len != 2 or csh[0] != ksh[1] or csh[1] != rope_dims) return null;
    if (!std.mem.eql(c_int, csh, mlx.getShape(sinv))) return null;
    inline for (.{ kb4, norm_w, cosv, sinv }) |arr| {
        if (mlx.mlx_array_dtype(arr) != .bfloat16) return null;
    }
    const key = QsaPoolRopeCfgKey{ .tpl = .{ d, ksh[2], rope_dims, @divExact(rope_dims, 2) }, .b = ksh[0], .nb = ksh[1] };
    if (qsa_pool_rope_cfg == null or !std.meta.eql(qsa_pool_rope_cfg_key, key)) {
        if (qsa_pool_rope_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        qsa_pool_rope_cfg = null;
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const out_shape = [_]c_int{ ksh[0], ksh[1], d };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &out_shape, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 32, ksh[0] * ksh[1], 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
        for ([_][*:0]const u8{ "D", "R", "RD", "HALF" }, key.tpl) |n, v| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, n, v));
        if (!std.meta.eql(qsa_pool_rope_cfg_key.tpl, key.tpl)) qsa_pool_rope_tpl_switches += 1;
        qsa_pool_rope_cfg = config;
        qsa_pool_rope_cfg_key = key;
    }
    const kernel = try getQsaPoolRopeKernel();
    const eps_a = try mlx.newFloat(eps);
    defer _ = mlx.mlx_array_free(eps_a);
    // MLX's mean multiplies by NumberOfElements: f32(1.0 / n) computed in f64.
    const inv_r = try mlx.newFloat(@floatCast(1.0 / @as(f64, @floatFromInt(ksh[2]))));
    defer _ = mlx.mlx_array_free(inv_r);
    const nblk = try mlx.newInt(ksh[1]);
    defer _ = mlx.mlx_array_free(nblk);
    const inputs_arr = [_]mlx.mlx_array{ kb4, norm_w, cosv, sinv, eps_a, inv_r, nblk };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, qsa_pool_rope_cfg.?, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    qsa_pool_rope_dispatches += 1;
    if (!qsa_pool_rope_engaged) {
        qsa_pool_rope_engaged = true;
        log.info("[qsa] fused pooled-key upkeep engaged (blocks={d} ratio={d} D={d} rope={d})\n", .{ ksh[1], ksh[2], d, rope_dims });
    }
    return out;
}

/// Fused QSA indexer Q: slice leading `nh * HD` channels from `qk [1, S, stride]`,
/// per-head RMSNorm (`idx_q_norm [HD]`), transpose `[1, nh, S, HD]`, and partial RoPE
/// (with YaRN mscale already folded into `angles`). Single 32-thread simdgroup per (head, seq).
/// For HD=128 lane l owns 4l..4l+3; for HD=256 lane l owns both halves (4l..4l+3 and 128+4l..128+4l+3)
/// and adds `simd_sum(acc0) + simd_sum(acc1)` so the f32 reduction matches 64-thread `rms_single_row` bit-for-bit.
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

var idx_q_fused_kernel: ?mlx.mlx_fast_metal_kernel = null;
var idx_q_fused_engaged: bool = false;

fn getIdxQNormRopeKernel() !mlx.mlx_fast_metal_kernel {
    if (idx_q_fused_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "qk", "qw", "angles", "eps" };
    const output_names = [_][*:0]const u8{"oq"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_qsa_idx_q_norm_rope",
        in_vec,
        out_vec,
        IDX_Q_NORM_ROPE_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    idx_q_fused_kernel = kernel;
    return kernel;
}

const IdxQCfgKey = struct { nh: c_int, seq: c_int, hd: c_int, rd: c_int, dtype: mlx.mlx_dtype };
// Keep the four geometry slots independent for each decode/verify width.
var idx_q_fused_cfgs: [64]QsaCfgCache(IdxQCfgKey, 1) = @splat(.{});

pub fn cachedIdxQConfig(key: IdxQCfgKey) bool {
    if (key.seq < 1 or key.seq > idx_q_fused_cfgs.len) return false;
    return idx_q_fused_cfgs[@intCast(key.seq - 1)].get(key) != null;
}

pub fn fusedIdxQNormRopeApplies(
    s: mlx.mlx_stream,
    qk: mlx.mlx_array,
    q_norm_w: mlx.mlx_array,
    eps_arr: mlx.mlx_array,
    nh: c_int,
    seq: c_int,
    hd: c_int,
    rd: c_int,
) bool {
    if (!mlx.streamIsGpu(s) or nh < 1 or seq < 1) return false;
    if (hd != 128 and hd != 256) return false;
    if (rd != 32 and rd != 64 and rd != 128 and rd != 256) return false;
    if (rd > hd) return false;
    if (qk.ctx == null or q_norm_w.ctx == null or eps_arr.ctx == null) return false;
    const qsh = mlx.getShape(qk);
    if (qsh.len != 3 or qsh[0] != 1 or qsh[1] != seq or qsh[2] < nh * hd) return false;
    if (mlx.mlx_array_dtype(qk) != .bfloat16 or mlx.mlx_array_dtype(q_norm_w) != .bfloat16) return false;
    if (mlx.mlx_array_size(q_norm_w) != @as(usize, @intCast(hd))) return false;
    if (mlx.mlx_array_dtype(eps_arr) != .float32 or mlx.mlx_array_ndim(eps_arr) != 0) return false;
    return true;
}

pub fn fusedIdxQNormRope(
    s: mlx.mlx_stream,
    qk: mlx.mlx_array, // [1, S, stride] bf16 where stride >= nh * hd
    q_norm_w: mlx.mlx_array, // [hd] bf16
    angles: mlx.mlx_array, // [S * rd] f32
    eps_arr: mlx.mlx_array, // 0-dim f32 scalar
    nh: c_int,
    seq: c_int,
    hd: c_int,
    rd: c_int,
) !?mlx.mlx_array {
    if (!fusedIdxQNormRopeApplies(s, qk, q_norm_w, eps_arr, nh, seq, hd, rd)) return null;
    if (angles.ctx == null or mlx.mlx_array_dtype(angles) != .float32) return null;
    const ash = mlx.getShape(angles);
    if (ash.len != 1 or ash[0] != seq * rd) return null;
    const dt = mlx.mlx_array_dtype(qk);

    const key = IdxQCfgKey{ .nh = nh, .seq = seq, .hd = hd, .rd = rd, .dtype = dt };
    const kept = seq <= idx_q_fused_cfgs.len;
    const cfg = blk: {
        if (kept) {
            if (idx_q_fused_cfgs[@intCast(seq - 1)].get(key)) |hit| break :blk hit[0];
        }
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const oq_shape = [_]c_int{ 1, nh, seq, hd };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &oq_shape, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, nh * seq * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "HD", hd));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RD", rd));
        if (kept) idx_q_fused_cfgs[@intCast(seq - 1)].put(key, .{config});
        break :blk config;
    };
    defer if (!kept) {
        _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    };

    const kernel = try getIdxQNormRopeKernel();
    const ins = [_]mlx.mlx_array{ qk, q_norm_w, angles, eps_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, s));
    if (mlx.mlx_vector_array_size(ov) != 1) return error.MetalKernelBadOutputCount;
    var oq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(oq);
    try mlx.check(mlx.mlx_vector_array_get(&oq, ov, 0));
    if (!idx_q_fused_engaged) {
        idx_q_fused_engaged = true;
        log.info("[qsa] fused indexer Q norm+RoPE engaged: nh={d} S={d} hd={d} rd={d}\n", .{ nh, seq, hd, rd });
    }
    return oq;
}

/// Elements whose bits differ; bf16 and f16 widen to f32 exactly, so ±0 and NaN payloads count.
pub fn qsaPoolBitMismatches(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !usize {
    try testing.expectEqual(mlx.mlx_array_dtype(a), mlx.mlx_array_dtype(b));
    try testing.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
    var ac = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ac);
    var bc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bc);
    try mlx.check(mlx.mlx_contiguous(&ac, a, false, s));
    try mlx.check(mlx.mlx_contiguous(&bc, b, false, s));
    const ah = try qwen4ReadF32(testing.allocator, ac, s);
    defer testing.allocator.free(ah);
    const bh = try qwen4ReadF32(testing.allocator, bc, s);
    defer testing.allocator.free(bh);
    var bad: usize = 0;
    for (ah, bh) |x, y| bad += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
    return bad;
}

/// Raw index keys `[B, nb, ratio, 128]` with magnitudes spread over 10^lo..10^hi and random signs.
pub fn qsaPoolTestKeys(rnd: std.Random, b: c_int, nb: c_int, ratio: c_int, lo_exp: f32, hi_exp: f32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const shape = [_]c_int{ b, nb, ratio, 128 };
    const data = try testing.allocator.alloc(f32, @intCast(b * nb * ratio * 128));
    defer testing.allocator.free(data);
    for (data) |*x| {
        const mag = std.math.pow(f32, 10.0, lo_exp + (hi_exp - lo_exp) * rnd.float(f32));
        x.* = if (rnd.boolean()) mag else -mag;
    }
    const f = try mlx.newData(data.ptr, &shape, .float32);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f, dt, s));
    return out;
}

/// Keys `[1, nb, ratio, 128]` whose f32 block sums depend on the add order: even columns hold
/// 2^24, -2^24 half a block later and 1s, rotated per column and block; odd columns are noise.
fn qsaPoolCancelKeys(rnd: std.Random, nb: c_int, ratio: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const r: usize = @intCast(ratio);
    const data = try testing.allocator.alloc(f32, @as(usize, @intCast(nb)) * r * 128);
    defer testing.allocator.free(data);
    for (0..@intCast(nb)) |b| for (0..128) |c| for (0..r) |row| {
        const at = (b * r + row) * 128 + c;
        const p = (row + c / 2 + b) % r;
        data[at] = if (c % 2 == 1) rnd.float(f32) - 0.5 else if (r > 1 and p == 0) 16777216.0 else if (r > 1 and p == r / 2) -16777216.0 else 1.0;
    };
    const shape = [_]c_int{ 1, nb, ratio, 128 };
    const f = try mlx.newData(data.ptr, &shape, .float32);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, s));
    return out;
}

/// The served Flash-Next indexer: 4 x 128 index heads, ratio 4, rope theta 1e7 on 64 of 256 dims,
/// and (`yarn`) the packs' YaRN x4 over 262144 with its bf16 mscale on the cos/sin table.
pub const QsaPoolTestTrunk = struct {
    t: Trunk,
    inv: [32]f64,
    freqs: mlx.mlx_array,

    pub fn init(self: *QsaPoolTestTrunk, s: mlx.mlx_stream, yarn: bool) !void {
        const t = &self.t;
        t.s = s;
        t.allocator = testing.allocator;
        t.config = .{};
        // qwen4_exp's YaRN spans its partial rotary slice; the default model_type spans the whole head.
        t.config.model_type = "qwen4_exp";
        t.config.head_dim = 256;
        t.config.partial_rotary_factor = 0.25;
        t.config.rope_theta = 10_000_000.0;
        t.config.rms_norm_eps = 1e-6;
        t.config.indexer_n_heads = 4;
        t.config.indexer_head_dim = 128;
        t.config.indexer_compress_ratio = 4;
        t.config.indexer_budget = 1 << 30; // pool only: never reach the selection
        t.yarn = .{};
        t.fwd_gen = 0;
        t.cells = .{};
        t.arch_state.qwen4.qsa_pooled_rope = .{};
        self.freqs = .{ .ctx = null };
        if (!yarn) return;
        t.config.rope_yarn = true;
        t.config.yarn_factor = 4.0;
        t.config.yarn_orig_max_pos = 262_144;
        t.config.yarn_attention_factor = 0.1 * @log(@as(f32, 4.0)) + 1.0;
        yarnSpec(&t.config).invFreq(&self.inv);
        var den: [32]f32 = undefined;
        for (self.inv, 0..) |v, i| den[i] = @floatCast(1.0 / v);
        self.freqs = try mlx.newData(&den, &[_]c_int{32}, .float32);
        t.yarn.freqs = self.freqs;
        t.yarn.inv_freq = &self.inv;
    }

    pub fn deinit(self: *QsaPoolTestTrunk) void {
        self.t.arch_state.qwen4.qsa_pooled_rope.deinit();
        if (self.freqs.ctx != null) _ = mlx.mlx_array_free(self.freqs);
    }

    /// The indexer's table for `nb` blocks from `base`, as `qsaPooledCosSin` builds it on a text turn.
    fn cosSin(self: *QsaPoolTestTrunk, base: c_int, ratio: c_int, nb: c_int) !Trunk.MropeCosSin {
        const t = &self.t;
        return t.ropeCosSinFromFreqs(64, try t.ropeInvFreq(64, t.config.rope_theta), @floatFromInt(base), @floatFromInt(ratio), nb, .bfloat16);
    }

    /// Fused vs composed pooled keys for one block batch at `base`: the bit-mismatch count.
    fn case(self: *QsaPoolTestTrunk, kb4: mlx.mlx_array, norm_w: mlx.mlx_array, base: c_int) !usize {
        const t = &self.t;
        const sh = mlx.getShape(kb4);
        const cs = try self.cosSin(base, sh[2], sh[1]);
        defer _ = mlx.mlx_array_free(cs.cos);
        defer _ = mlx.mlx_array_free(cs.sin);
        const pn = try qsaPoolNorm(t, kb4, norm_w);
        defer _ = mlx.mlx_array_free(pn);
        const want = try qsaPooledRopeComposed(t, pn, 64, cs.cos, cs.sin);
        defer _ = mlx.mlx_array_free(want);
        const got = (try qsaPoolNormRopeFused(t.s, kb4, norm_w, t.config.rms_norm_eps, cs.cos, cs.sin, 64)) orelse return error.FusedDeclined;
        defer _ = mlx.mlx_array_free(got);
        try testing.expect(qsaProbeAllFinite(t.s, want));
        return qsaPoolBitMismatches(want, got, t.s);
    }
};

/// Random f32 score sheet (the reference's own dtype).
pub fn qsaRandScoresF32(rnd: std.Random, shape: []const c_int) !mlx.mlx_array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const data = try std.testing.allocator.alloc(f32, n);
    defer std.testing.allocator.free(data);
    // relu output: many exact zeros.
    for (data) |*x| {
        const v = rnd.float(f32) - 0.35;
        x.* = if (v > 0) v else 0.0;
    }
    return try mlx.newData(data.ptr, shape, .float32);
}

/// The `[1, rows, nb]` bool visibility sheet the composed arm masks with, free of a Trunk.
pub fn qsaVisSheetForTest(s: mlx.mlx_stream, row0: c_int, rows: c_int, nb: c_int, ratio: c_int) !mlx.mlx_array {
    var blk_end = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_end);
    try mlx.check(mlx.mlx_arange(&blk_end, @floatFromInt(ratio - 1), @floatFromInt(nb * ratio), @floatFromInt(ratio), .int32, s));
    var blk_end2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_end2);
    try mlx.check(mlx.mlx_reshape(&blk_end2, blk_end, &[_]c_int{ 1, nb }, 2, s));
    var pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos);
    try mlx.check(mlx.mlx_arange(&pos, @floatFromInt(row0), @floatFromInt(row0 + rows), 1.0, .int32, s));
    var pos2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos2);
    try mlx.check(mlx.mlx_reshape(&pos2, pos, &[_]c_int{ rows, 1 }, 2, s));
    var vis = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vis);
    try mlx.check(mlx.mlx_less_equal(&vis, blk_end2, pos2, s));
    var vis3 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(vis3);
    try mlx.check(mlx.mlx_expand_dims(&vis3, vis, 0, s));
    return vis3;
}

/// `QsaBlockConsts.tie_bias` without the cache: `b * 1e-7`.
pub fn qsaTieBiasForTest(s: mlx.mlx_stream, nb: c_int) !mlx.mlx_array {
    var idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx);
    try mlx.check(mlx.mlx_arange(&idx, 0, @floatFromInt(nb), 1.0, .float32, s));
    const eps = try mlx.newFloat(1e-7);
    defer _ = mlx.mlx_array_free(eps);
    var bias = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(bias);
    try mlx.check(mlx.mlx_multiply(&bias, idx, eps, s));
    return bias;
}

/// The reference both arms are measured against: per row, the top-`k` visible blocks by
/// (score descending, index ascending), emitted ascending with INT_MAX past the row's count.
fn qsaExactTopHost(alloc: std.mem.Allocator, scores: []const f32, rows: c_int, nb: c_int, bounds: []const i32, k: c_int) ![]i32 {
    const nbu: usize = @intCast(nb);
    const ku: usize = @intCast(k);
    const out = try alloc.alloc(i32, @as(usize, @intCast(rows)) * ku);
    errdefer alloc.free(out);
    const Cand = struct { v: f32, i: i32 };
    const total_rows: usize = @intCast(rows);
    const Ctx = struct {
        scores: []const f32,
        bounds: []const i32,
        out: []i32,
        heap: []Cand,
        nbu: usize,
        ku: usize,
        r0: usize,
        r1: usize,

        fn better(a: Cand, b: Cand) bool {
            const an = std.math.isNan(a.v);
            const bn = std.math.isNan(b.v);
            if (an != bn) return an;
            if (!an and a.v != b.v) return a.v > b.v;
            return a.i < b.i;
        }

        fn siftDown(heap: []Cand, start_in: usize) void {
            var start = start_in;
            const n = heap.len;
            while (true) {
                const l = 2 * start + 1;
                if (l >= n) break;
                var worst = start;
                if (better(heap[worst], heap[l])) worst = l;
                const rgt = l + 1;
                if (rgt < n and better(heap[worst], heap[rgt])) worst = rgt;
                if (worst == start) break;
                const tmp = heap[start];
                heap[start] = heap[worst];
                heap[worst] = tmp;
                start = worst;
            }
        }

        fn run(ctx: *const @This()) void {
            const heap = ctx.heap;
            var r = ctx.r0;
            while (r < ctx.r1) : (r += 1) {
                const vb: usize = @intCast(@max(ctx.bounds[r], 0));
                const base = r * ctx.ku;
                if (vb <= ctx.ku) {
                    for (0..vb) |i| {
                        ctx.out[base + i] = @intCast(i);
                    }
                    for (vb..ctx.ku) |i| {
                        ctx.out[base + i] = std.math.maxInt(i32);
                    }
                    continue;
                }
                for (0..ctx.ku) |i| {
                    heap[i] = .{ .v = ctx.scores[r * ctx.nbu + i], .i = @intCast(i) };
                }
                var s = ctx.ku / 2;
                while (s > 0) {
                    s -= 1;
                    siftDown(heap[0..ctx.ku], s);
                }
                for (ctx.ku..vb) |i| {
                    const c = Cand{ .v = ctx.scores[r * ctx.nbu + i], .i = @intCast(i) };
                    if (better(c, heap[0])) {
                        heap[0] = c;
                        siftDown(heap[0..ctx.ku], 0);
                    }
                }
                const dst = ctx.out[base..][0..ctx.ku];
                for (0..ctx.ku) |i| {
                    dst[i] = heap[i].i;
                }
                std.sort.pdq(i32, dst, {}, std.sort.asc(i32));
            }
        }
    };
    if (total_rows == 0 or ku == 0) return out;
    const n_threads: usize = if (total_rows >= 2 and total_rows * nbu >= 65536) 8 else 1;
    const n_active: usize = @min(n_threads, total_rows);
    const heaps = try alloc.alloc(Cand, n_active * ku);
    defer alloc.free(heaps);
    if (n_active <= 1) {
        const ctx = Ctx{
            .scores = scores,
            .bounds = bounds,
            .out = out,
            .heap = heaps[0..ku],
            .nbu = nbu,
            .ku = ku,
            .r0 = 0,
            .r1 = total_rows,
        };
        ctx.run();
        return out;
    }
    var ctxs: [8]Ctx = undefined;
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..n_active) |i| {
        const start = (total_rows * i) / n_active;
        const end = (total_rows * (i + 1)) / n_active;
        ctxs[i] = .{
            .scores = scores,
            .bounds = bounds,
            .out = out,
            .heap = heaps[i * ku ..][0..ku],
            .nbu = nbu,
            .ku = ku,
            .r0 = start,
            .r1 = end,
        };
    }
    for (0..n_active - 1) |i| {
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
            ctxs[i].run();
            continue;
        };
        spawned += 1;
    }
    ctxs[n_active - 1].run();
    for (threads[0..spawned]) |th| th.join();
    return out;
}

fn qsaExpectMatchesHost(got: mlx.mlx_array, want: []const i32, rows: c_int, k: c_int, who: []const u8) !void {
    const gs = mlx.getShape(got);
    try testing.expectEqual(@as(usize, 3), gs.len);
    try testing.expectEqual(@as(c_int, 1), gs[0]);
    try testing.expectEqual(rows, gs[1]);
    try testing.expectEqual(k, gs[2]);
    try testing.expectEqual(mlx.mlx_dtype.int32, mlx.mlx_array_dtype(got));
    try mlx.check(mlx.mlx_array_eval(got));
    const b = mlx.mlx_array_data_int32(got).?;
    const ku: usize = @intCast(k);
    for (want, 0..) |w, i| {
        if (w != b[i]) {
            std.debug.print(
                "[qsa-select] {s} differs from the exact reference at row {d} slot {d}: reference {d} got {d}\n",
                .{ who, i / ku, i % ku, w, b[i] },
            );
            return error.QsaSelectMismatch;
        }
    }
}

fn qsaIdsBitEqual(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !bool {
    var res = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(res);
    try mlx.check(mlx.mlx_array_equal(&res, a, b, false, s));
    try mlx.check(mlx.mlx_array_eval(res));
    var v: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&v, res));
    return v;
}

fn qsaSelectMakeSheet(kind: u8, buf: []f32, rnd: std.Random) void {
    switch (kind) {
        0 => {
            for (buf) |*v| v.* = rnd.float(f32) * 2.0 - 1.0;
        },
        1 => {
            for (buf) |*v| v.* = if (rnd.uintLessThan(u8, 5) == 0) rnd.float(f32) else 0.0;
        },
        2 => {
            @memset(buf, 0.0);
            const n = buf.len;
            const span = @min(n, 1024);
            for (0..span) |i| buf[i] = 5.0;
        },
        3 => {
            for (buf) |*v| v.* = rnd.float(f32);
            buf[0] = std.math.nan(f32);
            if (buf.len > 1) buf[1] = -0.0;
            if (buf.len > 2) buf[2] = 0.0;
        },
        else => {
            for (buf) |*v| v.* = if (rnd.uintLessThan(u8, 3) == 0) 0.0 else @as(f32, @floatFromInt(rnd.uintLessThan(u32, 9))) / 16.0;
        },
    }
}

test "qsa select on the engine before the seal makes the split's pipelines, so a long select after it compiles none" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    // A block budget no other test takes: its pipelines are this test's to make.
    const kb: c_int = 37;
    var narrow_host: [64]f32 = undefined;
    for (&narrow_host, 0..) |*v, i| v.* = @floatFromInt(i);
    {
        const mk = mlx.engine.makers(true);
        defer mk.end();
        const scores = mlx.mlx_array_new_data(&narrow_host, &[_]c_int{ 1, 1, 64 }, 3, .float32);
        defer _ = mlx.mlx_array_free(scores);
        var b = [_]i32{64};
        const bounds = mlx.mlx_array_new_data(&b, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(bounds);
        const picks = (try qsaSelectTopBlocks(s, scores, bounds, kb)) orelse return error.SelectKernelDeclined;
        _ = mlx.mlx_array_free(picks);
    }
    mlx.engine.seal(true);
    defer mlx.engine.seal(false);
    const late = mlx.engine.latePipelines();
    const nb: c_int = QSA_SELECT_SPLIT_MIN_NB;
    const wide_host = try testing.allocator.alloc(f32, @intCast(nb));
    defer testing.allocator.free(wide_host);
    for (wide_host, 0..) |*v, i| v.* = @floatFromInt(i % 977);
    const mk = mlx.engine.makers(true);
    defer mk.end();
    const scores = mlx.mlx_array_new_data(wide_host.ptr, &[_]c_int{ 1, 1, nb }, 3, .float32);
    defer _ = mlx.mlx_array_free(scores);
    var b = [_]i32{nb};
    const bounds = mlx.mlx_array_new_data(&b, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(bounds);
    const picks = (try qsaSelectTopBlocks(s, scores, bounds, kb)) orelse return error.SelectKernelDeclined;
    defer _ = mlx.mlx_array_free(picks);
    try testing.expect(qsa_select_used_split);
    try testing.expectEqual(late, mlx.engine.latePipelines());
}

test "qsa select before the seal, at the one row class a warm's wide chunk takes, makes every row class's, so a chunk's remainder of any width compiles none" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    // A block budget no other test takes: its pipelines are this test's to make.
    const kb: c_int = 41;
    const nb: c_int = kb * 3;
    {
        const rows: c_int = 300;
        const host = try testing.allocator.alloc(f32, @intCast(rows * nb));
        defer testing.allocator.free(host);
        for (host, 0..) |*v, i| v.* = @floatFromInt(i % 977);
        const bound = try testing.allocator.alloc(i32, @intCast(rows));
        defer testing.allocator.free(bound);
        @memset(bound, nb);
        const mk = mlx.engine.makers(true);
        defer mk.end();
        const scores = mlx.mlx_array_new_data(host.ptr, &[_]c_int{ 1, rows, nb }, 3, .float32);
        defer _ = mlx.mlx_array_free(scores);
        const bounds = mlx.mlx_array_new_data(bound.ptr, &[_]c_int{rows}, 1, .int32);
        defer _ = mlx.mlx_array_free(bounds);
        const picks = (try qsaSelectTopBlocks(s, scores, bounds, kb)) orelse return error.SelectKernelDeclined;
        _ = mlx.mlx_array_free(picks);
    }
    mlx.engine.seal(true);
    defer mlx.engine.seal(false);
    const late = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();
    errdefer std.debug.print("qsa select: after the seal, compiled:\n{f}", .{mlx.engine.late_names.snapshot()});
    for ([_]c_int{ 1, 15, 16, 63, 64, 241, 255, 256 }) |rows| {
        const host = try testing.allocator.alloc(f32, @intCast(rows * nb));
        defer testing.allocator.free(host);
        for (host, 0..) |*v, i| v.* = @floatFromInt(i % 977);
        const bound = try testing.allocator.alloc(i32, @intCast(rows));
        defer testing.allocator.free(bound);
        @memset(bound, nb);
        const mk = mlx.engine.makers(true);
        defer mk.end();
        const scores = mlx.mlx_array_new_data(host.ptr, &[_]c_int{ 1, rows, nb }, 3, .float32);
        defer _ = mlx.mlx_array_free(scores);
        const bounds = mlx.mlx_array_new_data(bound.ptr, &[_]c_int{rows}, 1, .int32);
        defer _ = mlx.mlx_array_free(bounds);
        const picks = (try qsaSelectTopBlocks(s, scores, bounds, kb)) orelse return error.SelectKernelDeclined;
        _ = mlx.mlx_array_free(picks);
    }
    try testing.expectEqual(late, mlx.engine.latePipelines());
}

test "MTP head row widths pick the verify lane, the MoE arm and the QSA score kernel" {
    const t = std.testing;
    try t.expectEqual(VqmmLane.none, vqmmLaneFor(1, 5120, 248320, false, 8));
    try t.expectEqual(VqmmLane.msg, vqmmLaneFor(2, 5120, 248320, false, 8));
    try t.expectEqual(VqmmLane.msg, vqmmLaneFor(4, 5120, 248320, false, 8));
    try t.expectEqual(VqmmLane.none, vqmmLaneFor(1, 5120, 17408, false, 8));
    try t.expectEqual(VqmmLane.splitk, vqmmLaneFor(2, 5120, 17408, false, 8));
    try t.expectEqual(VqmmLane.splitk, vqmmLaneFor(4, 5120, 17408, false, 8));
    try t.expectEqual(VqmmLane.none, vqmmLaneFor(8, 5120, 17408, false, 8));

    moe_gqmv.moe_rows_fused_override = true;
    defer moe_gqmv.moe_rows_fused_override = null;
    try t.expectEqual(MoeDecodeDispatchArm.gather_qmv, moeDecodeDispatchArm(1, 1, 10));
    try t.expectEqual(MoeDecodeDispatchArm.rows, moeDecodeDispatchArm(2, 1, 10));
    try t.expectEqual(MoeDecodeDispatchArm.rows, moeDecodeDispatchArm(4, 1, 10));
    moe_gqmv.moe_rows_fused_override = false;
    try t.expectEqual(MoeDecodeDispatchArm.sorted, moeDecodeDispatchArm(2, 1, 10));
    try t.expectEqual(MoeDecodeDispatchArm.sorted, moeDecodeDispatchArm(2, 2, 10));
    try t.expectEqual(MoeDecodeDispatchArm.sorted, moeDecodeDispatchArm(4, 2, 10));

    try t.expect(!qsaScoreFusedActiveFor(2, 4, 128));
    try t.expect(!qsaScoreFusedActiveFor(4, 4, 128));
    try t.expectEqual(qsaScoreFusedActive(), qsaScoreFusedActiveFor(1, 4, 128));
    try t.expectEqual(qsaScoreFusedActive(), qsaScoreFusedActiveFor(1, 4, 256));
    try t.expect(!qsaScoreFusedActiveFor(1, 4, 64));
}

test "qsa pooled keys: D=256 (Qwen4) fused kernel is bit-identical to the composed chain" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x256_0BE5);
    const rnd = prng.random();
    const norm_w = try testRandUniformBf16(rnd, &[_]c_int{256}, 0.25, 1.75, s);
    defer _ = mlx.mlx_array_free(norm_w);
    const eps: f32 = 1e-6;
    for ([_]c_int{ 64, 128, 256 }) |rope_dims| {
        for ([_][3]c_int{ .{ 1, 1, 4 }, .{ 1, 37, 4 }, .{ 2, 5, 4 }, .{ 1, 12, 8 } }) |dims| {
            const b = dims[0];
            const nb = dims[1];
            const r = dims[2];
            const kb4 = try testRandUniformBf16(rnd, &[_]c_int{ b, nb, r, 256 }, -16.0, 16.0, s);
            defer _ = mlx.mlx_array_free(kb4);
            const cosv = try testRandUniformBf16(rnd, &[_]c_int{ nb, rope_dims }, -1.0, 1.0, s);
            defer _ = mlx.mlx_array_free(cosv);
            const sinv = try testRandUniformBf16(rnd, &[_]c_int{ nb, rope_dims }, -1.0, 1.0, s);
            defer _ = mlx.mlx_array_free(sinv);

            // Composed reference: f32 mean -> bf16 -> rms_norm -> partial RoPE.
            var kb32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kb32);
            try mlx.check(mlx.mlx_astype(&kb32, kb4, .float32, s));
            var mean32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mean32);
            try mlx.check(mlx.mlx_mean_axis(&mean32, kb32, 2, false, s));
            var mean16 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mean16);
            try mlx.check(mlx.mlx_astype(&mean16, mean32, .bfloat16, s));
            var normed = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(normed);
            try mlx.check(mlx.mlx_fast_rms_norm(&normed, mean16, norm_w, eps, s));
            const half = @divExact(rope_dims, 2);
            var rot = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rot);
            try mlx.check(mlx.mlx_slice(&rot, normed, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ b, nb, rope_dims }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var pass = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pass);
            try mlx.check(mlx.mlx_slice(&pass, normed, &[_]c_int{ 0, 0, rope_dims }, 3, &[_]c_int{ b, nb, 256 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var x1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x1);
            try mlx.check(mlx.mlx_slice(&x1, rot, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ b, nb, half }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var x2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x2);
            try mlx.check(mlx.mlx_slice(&x2, rot, &[_]c_int{ 0, 0, half }, 3, &[_]c_int{ b, nb, rope_dims }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var nx2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nx2);
            try mlx.check(mlx.mlx_negative(&nx2, x2, s));
            const rot_parts = [_]mlx.mlx_array{ nx2, x1 };
            const rot_vec = mlx.mlx_vector_array_new_data(&rot_parts, 2);
            defer _ = mlx.mlx_vector_array_free(rot_vec);
            var rhalf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rhalf);
            try mlx.check(mlx.mlx_concatenate_axis(&rhalf, rot_vec, 2, s));
            var rc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rc);
            try mlx.check(mlx.mlx_multiply(&rc, rot, cosv, s));
            var rs = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rs);
            try mlx.check(mlx.mlx_multiply(&rs, rhalf, sinv, s));
            var roped = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(roped);
            try mlx.check(mlx.mlx_add(&roped, rc, rs, s));
            var want = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(want);
            if (rope_dims == 256) {
                try mlx.check(mlx.mlx_copy(&want, roped, s));
            } else {
                const out_parts = [_]mlx.mlx_array{ roped, pass };
                const out_vec = mlx.mlx_vector_array_new_data(&out_parts, 2);
                defer _ = mlx.mlx_vector_array_free(out_vec);
                try mlx.check(mlx.mlx_concatenate_axis(&want, out_vec, 2, s));
            }

            const got = (try qsaPoolNormRopeFused(s, kb4, norm_w, eps, cosv, sinv, rope_dims)) orelse return error.PoolRope256Declined;
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqual(@as(usize, 0), try qsaPoolBitMismatches(got, want, s));
        }
    }
}

test "qsa pooled keys: the fused kernel is bit-identical to the composed chain at the served geometry" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x1D8_0BE5);
    const rnd = prng.random();
    const norm_w = try testRandUniformBf16(rnd, &[_]c_int{128}, 0.25, 1.75, s);
    defer _ = mlx.mlx_array_free(norm_w);
    // { batch, blocks, base position, lo exp, hi exp }
    const cases = [_][5]f32{
        .{ 1, 1, 0, -1, 0.5 }, // first block: cos 1, sin 0
        .{ 1, 1, 2052, -1, 0.5 }, // decode just past the budget
        .{ 1, 2, 16000, -1, 0.5 }, // a 5-row verify completing two blocks
        .{ 1, 1, 262_148, -1, 0.5 }, // past YaRN's original window
        .{ 1, 1, 1_000_000, -1, 0.5 }, // 1M context
        .{ 1, 512, 0, -1, 0.5 }, // a 2048-token prefill chunk
        .{ 1, 37, 8196, -3, 4 }, // wide range: the f32 block sums round
        .{ 2, 5, 4096, -1, 0.5 }, // two rows
    };
    for ([_]bool{ true, false }) |yarn| {
        var tr: QsaPoolTestTrunk = undefined;
        try tr.init(s, yarn);
        defer tr.deinit();
        for (cases) |c| {
            const kb4 = try qsaPoolTestKeys(rnd, @intFromFloat(c[0]), @intFromFloat(c[1]), 4, c[3], c[4], .bfloat16, s);
            defer _ = mlx.mlx_array_free(kb4);
            try testing.expectEqual(@as(usize, 0), try tr.case(kb4, norm_w, @intFromFloat(c[2])));
        }
    }
}

// Bar: a strided view of the indexer projection (the live k_raw slice) reads the same bits as a packed array.
test "qsa pooled keys: the fused kernel reads a strided raw-key view bit-identically" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var tr: QsaPoolTestTrunk = undefined;
    try tr.init(s, true);
    defer tr.deinit();
    var prng = std.Random.DefaultPrng.init(0x5171_DE);
    const rnd = prng.random();
    const norm_w = try testRandUniformBf16(rnd, &[_]c_int{128}, 0.25, 1.75, s);
    defer _ = mlx.mlx_array_free(norm_w);
    const qk = try attn256RandBf16(rnd, &[_]c_int{ 1, 12, 5 * 128 }, s);
    defer _ = mlx.mlx_array_free(qk);
    var k_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_raw);
    try mlx.check(mlx.mlx_slice(&k_raw, qk, &[_]c_int{ 0, 0, 4 * 128 }, 3, &[_]c_int{ 1, 12, 5 * 128 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var kb4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kb4);
    try mlx.check(mlx.mlx_reshape(&kb4, k_raw, &[_]c_int{ 1, 3, 4, 128 }, 4, s));
    try testing.expectEqual(@as(usize, 0), try tr.case(kb4, norm_w, 2048));
}

// Bar: the kernel sums rows 0..R-1 in order, MLX's order while R <= 8; past 8 it declines.
test "qsa pooled keys: order-sensitive block sums match at ratios 1..8, and larger ratios decline" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var tr: QsaPoolTestTrunk = undefined;
    try tr.init(s, true);
    defer tr.deinit();
    var prng = std.Random.DefaultPrng.init(0xCA2CE1);
    const rnd = prng.random();
    const norm_w = try testRandUniformBf16(rnd, &[_]c_int{128}, 0.25, 1.75, s);
    defer _ = mlx.mlx_array_free(norm_w);
    for ([_]c_int{ 1, 2, 3, 4, 8 }) |ratio| {
        const kb4 = try qsaPoolCancelKeys(rnd, 9, ratio, s);
        defer _ = mlx.mlx_array_free(kb4);
        try testing.expectEqual(@as(usize, 0), try tr.case(kb4, norm_w, 4096));
        const wide = try qsaPoolTestKeys(rnd, 1, 5, ratio, -3, 4, .bfloat16, s);
        defer _ = mlx.mlx_array_free(wide);
        try testing.expectEqual(@as(usize, 0), try tr.case(wide, norm_w, 8192));
    }
    for ([_]c_int{ 9, 16, 32 }) |ratio| {
        const kb4 = try qsaPoolCancelKeys(rnd, 3, ratio, s);
        defer _ = mlx.mlx_array_free(kb4);
        const cs = try tr.cosSin(4096, ratio, 3);
        defer _ = mlx.mlx_array_free(cs.cos);
        defer _ = mlx.mlx_array_free(cs.sin);
        try testing.expect((try qsaPoolNormRopeFused(s, kb4, norm_w, 1e-6, cs.cos, cs.sin, 64)) == null);
    }
}

// Bar: only the shapes and dtypes the kernel mirrors engage; everything else keeps the chain.
test "qsa pooled keys: f16 and f32 operands, other head and rope widths, and a CPU stream decline" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var tr: QsaPoolTestTrunk = undefined;
    try tr.init(s, true);
    defer tr.deinit();
    var prng = std.Random.DefaultPrng.init(0xDEC1);
    const rnd = prng.random();
    const cs = try tr.cosSin(0, 4, 1);
    defer _ = mlx.mlx_array_free(cs.cos);
    defer _ = mlx.mlx_array_free(cs.sin);
    const kb4 = try qsaPoolTestKeys(rnd, 1, 1, 4, -1, 0.5, .bfloat16, s);
    defer _ = mlx.mlx_array_free(kb4);
    const w = try testRandUniformBf16(rnd, &[_]c_int{128}, 0.25, 1.75, s);
    defer _ = mlx.mlx_array_free(w);
    const got = (try qsaPoolNormRopeFused(s, kb4, w, 1e-6, cs.cos, cs.sin, 64)) orelse return error.FusedDeclined;
    _ = mlx.mlx_array_free(got);

    inline for (.{ .float16, .float32 }) |dt| {
        const kb_dt = try qsaPoolTestKeys(rnd, 1, 1, 4, -1, 0.5, dt, s);
        defer _ = mlx.mlx_array_free(kb_dt);
        var w_dt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_dt);
        try mlx.check(mlx.mlx_astype(&w_dt, w, dt, s));
        var cos_dt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cos_dt);
        try mlx.check(mlx.mlx_astype(&cos_dt, cs.cos, dt, s));
        var sin_dt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sin_dt);
        try mlx.check(mlx.mlx_astype(&sin_dt, cs.sin, dt, s));
        try testing.expect((try qsaPoolNormRopeFused(s, kb_dt, w, 1e-6, cs.cos, cs.sin, 64)) == null);
        try testing.expect((try qsaPoolNormRopeFused(s, kb4, w_dt, 1e-6, cs.cos, cs.sin, 64)) == null);
        try testing.expect((try qsaPoolNormRopeFused(s, kb4, w, 1e-6, cos_dt, sin_dt, 64)) == null);
        try testing.expect((try qsaPoolNormRopeFused(s, kb_dt, w_dt, 1e-6, cos_dt, sin_dt, 64)) == null);
    }

    const kb64 = try attn256RandBf16(rnd, &[_]c_int{ 1, 1, 4, 64 }, s);
    defer _ = mlx.mlx_array_free(kb64);
    const w64 = try testRandUniformBf16(rnd, &[_]c_int{64}, 0.25, 1.75, s);
    defer _ = mlx.mlx_array_free(w64);
    try testing.expect((try qsaPoolNormRopeFused(s, kb64, w64, 1e-6, cs.cos, cs.sin, 64)) == null);
    var cos60 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cos60);
    try mlx.check(mlx.mlx_slice(&cos60, cs.cos, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, 60 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try testing.expect((try qsaPoolNormRopeFused(s, kb4, w, 1e-6, cos60, cos60, 60)) == null);

    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const switches = qsa_pool_rope_tpl_switches;
    try testing.expect((try qsaPoolNormRopeFused(cpu, kb4, w, 1e-6, cs.cos, cs.sin, 64)) == null);
    try testing.expectEqual(switches, qsa_pool_rope_tpl_switches);
}

// Bar: the block count is a runtime input, so decode (1), verify (2) and prefill (512) share ONE pipeline.
test "qsa pooled keys: block counts 1, 2, 7 and 512 share one fused pipeline" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var tr: QsaPoolTestTrunk = undefined;
    try tr.init(s, true);
    defer tr.deinit();
    var prng = std.Random.DefaultPrng.init(0x919E);
    const rnd = prng.random();
    const norm_w = try testRandUniformBf16(rnd, &[_]c_int{128}, 0.25, 1.75, s);
    defer _ = mlx.mlx_array_free(norm_w);
    var after_first: ?usize = null;
    for ([_]c_int{ 1, 2, 7, 512, 1 }) |nb| {
        const kb4 = try qsaPoolTestKeys(rnd, 1, nb, 4, -1, 0.5, .bfloat16, s);
        defer _ = mlx.mlx_array_free(kb4);
        try testing.expectEqual(@as(usize, 0), try tr.case(kb4, norm_w, 4096));
        if (after_first == null) after_first = qsa_pool_rope_tpl_switches;
        try testing.expectEqual(after_first.?, qsa_pool_rope_tpl_switches);
    }
}

test "qsa boundary: past (block_topk+1)*ratio EVERY decode step reaches the all-visible skip" {
    // At decode width offset = kv-1 and nb = floor(kv/ratio), so the all-visible claim holds at
    // every kv and the skip is gated by `nb > block_topk` alone.
    const ratio: c_int = 4;
    const block_topk: c_int = 512; // budget 2048 / ratio
    const first: c_int = (block_topk + 1) * ratio; // 2052
    var kv: c_int = 1;
    while (kv <= 6000) : (kv += 1) {
        const nb = @divTrunc(kv, ratio);
        try std.testing.expect(qsaAllBlocksVisible(kv - 1, nb, ratio));
        try std.testing.expectEqual(kv >= first, nb > block_topk);
    }
    var kv2: c_int = 1;
    while (kv2 < first) : (kv2 += 1) {
        try std.testing.expect(!(@divTrunc(kv2, ratio) > block_topk));
    }
    // A prefill chunk's first row can sit far below the last complete block.
    try std.testing.expect(!qsaAllBlocksVisible(1028, @divTrunc(@as(c_int, 2052), ratio), ratio));
}

test "qsa visibility: decode width is ALWAYS all-visible; a prefill chunk's FIRST row decides" {
    const ratio: c_int = 4;
    // Decode (S == 1): all-visible for every ragged tail.
    var kv: c_int = 2049;
    while (kv <= 2400) : (kv += 1) {
        const nb = @divTrunc(kv, ratio);
        try testing.expect(qsaAllBlocksVisible(kv - 1, nb, ratio));
    }
    try testing.expect(qsaAllBlocksVisible(2051, 513, ratio));
    try testing.expect(!qsaAllBlocksVisible(2050, 513, ratio));
    try testing.expect(!qsaAllBlocksVisible(0, 513, ratio));
    try testing.expect(qsaAllBlocksVisible(0, 0, ratio));
}

test "qsa block constants: one build per nb, not one per full-attention layer" {
    // Twelve full-attention layers asked for the same nb-keyed aranges; `builds` is the meter.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var qc: QsaBlockConsts = .{};
    defer qc.deinit();

    try qc.ensure(s, 6, 4);
    try testing.expectEqual(@as(usize, 1), qc.builds);
    const first_end = qc.blk_end2.ctx;
    const first_bias = qc.tie_bias.ctx;
    for (0..11) |_| try qc.ensure(s, 6, 4); // layers 2..12 of the same forward
    try testing.expectEqual(@as(usize, 1), qc.builds);
    try testing.expect(qc.blk_end2.ctx == first_end);
    try testing.expect(qc.tie_bias.ctx == first_bias);

    var ends = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ends);
    try mlx.check(mlx.mlx_astype(&ends, qc.blk_end2, .float32, s));
    try mlx.check(mlx.mlx_array_eval(ends));
    const ev = mlx.mlx_array_data_float32(ends).?;
    for (0..6) |b| try testing.expectEqual(@as(f32, @floatFromInt(4 * b + 3)), ev[b]);
    try mlx.check(mlx.mlx_array_eval(qc.tie_bias));
    const bv = mlx.mlx_array_data_float32(qc.tie_bias).?;
    for (0..6) |b| try testing.expectEqual(@as(f32, @floatFromInt(b)) * 1e-7, bv[b]);

    try qc.ensure(s, 7, 4);
    try testing.expectEqual(@as(usize, 2), qc.builds);
    try testing.expectEqual(@as(c_int, 7), mlx.getShape(qc.blk_end2)[1]);
    try qc.ensure(s, 7, 8);
    try testing.expectEqual(@as(usize, 3), qc.builds);
}

test "qsaVisibleBoundsHost: the first NOT-fully-visible block per row" {
    var out: [6]i32 = undefined;
    qsaVisibleBoundsHost(&out, 0, 6, 700, 4, false);
    try testing.expectEqualSlices(i32, &[_]i32{ 0, 0, 0, 1, 1, 1 }, &out);
    qsaVisibleBoundsHost(&out, 2799, 6, 700, 4, false);
    try testing.expectEqualSlices(i32, &[_]i32{ 700, 700, 700, 700, 700, 700 }, &out);
    qsaVisibleBoundsHost(&out, 2044, 6, 700, 4, false);
    try testing.expectEqualSlices(i32, &[_]i32{ 511, 511, 511, 512, 512, 512 }, &out);
    qsaVisibleBoundsHost(&out, 4, 6, 24, 4, true);
    try testing.expectEqualSlices(i32, &[_]i32{ 24, 24, 24, 24, 24, 24 }, &out);
}

test "qsa select kernel: the fused radix-select IS the exact top-k with the split on and off, and so is the chain where its bias can resolve" {
    // Bit equality against `qsaExactTopHost` across the nb the arch reaches (700..262144), the
    // query widths it runs at and three visibility regimes. Scores are exact binary fractions
    // k/16 in [0, 0.5] plus forced zeros: the regime where the chain's bias is also exact, so
    // both arms can be held to the same bar.
    try mlx.requireGpu();
    const prev_split = qsa_select_split_override;
    defer qsa_select_split_override = prev_split;
    qsa_select_split_override = false;
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const ratio: c_int = 4;
    const k: c_int = 512;

    const cases = [_]struct { nb: c_int, rows: c_int }{
        .{ .nb = 700, .rows = 1 },
        .{ .nb = 700, .rows = 6 },
        .{ .nb = 700, .rows = 15 },
        .{ .nb = 700, .rows = 256 },
        .{ .nb = 2048, .rows = 1 },
        .{ .nb = 2048, .rows = 15 },
        .{ .nb = 2048, .rows = 256 },
        .{ .nb = 15675, .rows = 1 },
        .{ .nb = 15675, .rows = 6 },
        .{ .nb = 15675, .rows = 15 },
        .{ .nb = 15675, .rows = 256 },
        .{ .nb = 65536, .rows = 1 },
        .{ .nb = 65536, .rows = 15 },
        .{ .nb = 65536, .rows = 64 },
        .{ .nb = 262144, .rows = 1 },
        .{ .nb = 262144, .rows = 6 },
    };
    var prng = std.Random.DefaultPrng.init(0x9A50_C711);
    const rnd = prng.random();

    for (cases) |c| {
        const nbu: usize = @intCast(c.nb);
        const rowsu: usize = @intCast(c.rows);
        const buf = try ta.alloc(f32, rowsu * nbu);
        defer ta.free(buf);
        for (buf) |*v| v.* = if (rnd.uintLessThan(u8, 3) == 0)
            0.0
        else
            @as(f32, @floatFromInt(rnd.uintLessThan(u32, 9))) / 16.0;
        const sc_shape = [_]c_int{ 1, c.rows, c.nb };
        const scores = mlx.mlx_array_new_data(buf.ptr, &sc_shape, 3, .float32);
        defer _ = mlx.mlx_array_free(scores);

        const row0s = [_]c_int{ 0, 2044, 2000, c.nb * ratio };
        for (row0s) |row0| {
            const all_vis = qsaAllBlocksVisible(row0, c.nb, ratio);
            const bounds_host = try ta.alloc(i32, rowsu);
            defer ta.free(bounds_host);
            qsaVisibleBoundsHost(bounds_host, row0, c.rows, c.nb, ratio, all_vis);
            const want = try qsaExactTopHost(ta, buf, c.rows, c.nb, bounds_host, k);
            defer ta.free(want);

            const bounds = mlx.mlx_array_new_data(bounds_host.ptr, &[_]c_int{c.rows}, 1, .int32);
            defer _ = mlx.mlx_array_free(bounds);
            var vis3 = mlx.mlx_array{ .ctx = null };
            defer if (vis3.ctx != null) {
                _ = mlx.mlx_array_free(vis3);
            };
            if (!all_vis) vis3 = try qsaVisSheetForTest(s, row0, c.rows, c.nb, ratio);
            const bias = try qsaTieBiasForTest(s, c.nb);
            defer _ = mlx.mlx_array_free(bias);
            const chain = try qsaSelectComposedOps(s, scores, vis3, bias, c.rows, c.nb, k, k, all_vis);
            defer _ = mlx.mlx_array_free(chain);

            for ([_]bool{ false, true }) |split| {
                qsa_select_split_override = split;
                const got = (try qsaSelectTopBlocks(s, scores, bounds, k)) orelse return error.SelectKernelDeclined;
                defer _ = mlx.mlx_array_free(got);
                qsaExpectMatchesHost(got, want, c.rows, k, if (split) "the split-forced fused kernel" else "the fused kernel") catch |e| {
                    std.debug.print("[qsa-select] case nb={d} rows={d} row0={d} all_vis={}\n", .{ c.nb, c.rows, row0, all_vis });
                    return e;
                };
            }
            qsaExpectMatchesHost(chain, want, c.rows, k, "the composed chain") catch |e| {
                std.debug.print("[qsa-select] case nb={d} rows={d} row0={d} all_vis={}\n", .{ c.nb, c.rows, row0, all_vis });
                return e;
            };
        }
    }
}

test "qsa select kernel: past the bias's f32 resolution the chain's tie rule is UNSPECIFIED and the kernel's is not" {
    // The chain's `b * 1e-7` bias only survives rounding below |v| ~= 0.84 (one f32 ulp is
    // v * 2^-23); above it ties fall back to argpartition's arbitrary order. A relu sum over
    // four heads sits far above that, so this is the production regime.
    const eps: f32 = 1e-7;
    // Distinct biased values the chain can see across a 2048-block row: 4 at production
    // magnitude, every block at |v| <= 0.5. Pure f32 arithmetic.
    const Distinct = struct {
        fn count(v: f32, n: u32) usize {
            var seen: usize = 0;
            var prev: f32 = 0;
            var b: u32 = 0;
            while (b < n) : (b += 1) {
                const cur = v - @as(f32, @floatFromInt(b)) * eps;
                if (b == 0 or cur != prev) seen += 1;
                prev = cur;
            }
            return seen;
        }
    };
    try testing.expectEqual(@as(usize, 4), Distinct.count(625.0, 2048));
    try testing.expectEqual(@as(usize, 2048), Distinct.count(0.5, 2048));
    const big: f32 = 625.0;
    try testing.expectEqual(big - 1369 * eps, big - 1370 * eps);

    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const ratio: c_int = 4;
    const nb: c_int = 2048;
    const k: c_int = 512;
    const rows: c_int = 16;

    const nbu: usize = @intCast(nb);
    const buf = try ta.alloc(f32, @as(usize, @intCast(rows)) * nbu);
    defer ta.free(buf);
    var prng = std.Random.DefaultPrng.init(0x9A50_C711);
    const rnd = prng.random();
    for (buf) |*v| v.* = if (rnd.uintLessThan(u8, 3) == 0)
        0.0
    else
        @floatFromInt(rnd.uintLessThan(u32, 1000));

    const sc_shape = [_]c_int{ 1, rows, nb };
    const scores = mlx.mlx_array_new_data(buf.ptr, &sc_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(scores);
    const row0: c_int = nb * ratio;
    try testing.expect(qsaAllBlocksVisible(row0, nb, ratio));

    const bounds_host = try ta.alloc(i32, @intCast(rows));
    defer ta.free(bounds_host);
    @memset(bounds_host, nb);
    const want = try qsaExactTopHost(ta, buf, rows, nb, bounds_host, k);
    defer ta.free(want);
    const bounds = mlx.mlx_array_new_data(bounds_host.ptr, &[_]c_int{rows}, 1, .int32);
    defer _ = mlx.mlx_array_free(bounds);

    // The kernel is the reference at production magnitude.
    const got = (try qsaSelectTopBlocks(s, scores, bounds, k)) orelse return error.SelectKernelDeclined;
    defer _ = mlx.mlx_array_free(got);
    try qsaExpectMatchesHost(got, want, rows, k, "the fused kernel");

    // The chain may only ever be wrong about a tie: the bar is the selected score multiset per row.
    const none = mlx.mlx_array{ .ctx = null };
    const bias = try qsaTieBiasForTest(s, nb);
    defer _ = mlx.mlx_array_free(bias);
    const chain = try qsaSelectComposedOps(s, scores, none, bias, rows, nb, k, k, true);
    defer _ = mlx.mlx_array_free(chain);
    try mlx.check(mlx.mlx_array_eval(chain));
    const ch = mlx.mlx_array_data_int32(chain).?;
    const ku: usize = @intCast(k);
    const sw = try ta.alloc(f32, ku);
    defer ta.free(sw);
    const sc = try ta.alloc(f32, ku);
    defer ta.free(sc);
    var diffs: usize = 0;
    for (0..@intCast(rows)) |r| {
        for (0..ku) |i| {
            sw[i] = buf[r * nbu + @as(usize, @intCast(want[r * ku + i]))];
            sc[i] = buf[r * nbu + @as(usize, @intCast(ch[r * ku + i]))];
            if (want[r * ku + i] != ch[r * ku + i]) diffs += 1;
        }
        std.sort.pdq(f32, sw, {}, std.sort.asc(f32));
        std.sort.pdq(f32, sc, {}, std.sort.asc(f32));
        try testing.expectEqualSlices(f32, sw, sc);
    }
}

test "qsa select kernel: under 8 scores it declines and the composed chain picks the blocks the kernel picks from 8 up" {
    // MLX binds a custom kernel's input of fewer than 8 elements as `constant` (`max_constant_array_size` in
    // `metal_kernel.cpp`), where the kernel body reads `scores` as a device pointer: a tiny pack's short prompt.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const none = mlx.mlx_array{ .ctx = null };
    const k: c_int = 2;
    const all = [_]f32{ 3.0, 9.0, 1.0, 7.0, 0.0, 5.0, 8.0, 2.0 };
    for ([_]c_int{ 6, 7, 8 }) |nb| {
        const buf = all[0..@intCast(nb)];
        const scores = mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 1, 1, nb }, 3, .float32);
        defer _ = mlx.mlx_array_free(scores);
        const bounds_host = [_]i32{nb};
        const bounds = mlx.mlx_array_new_data(&bounds_host, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(bounds);
        const want = try qsaExactTopHost(ta, buf, 1, nb, &bounds_host, k);
        defer ta.free(want);
        const bias = try qsaTieBiasForTest(s, nb);
        defer _ = mlx.mlx_array_free(bias);
        const chain = try qsaSelectComposedOps(s, scores, none, bias, 1, nb, k, k, true);
        defer _ = mlx.mlx_array_free(chain);
        try qsaExpectMatchesHost(chain, want, 1, k, "the composed chain");
        const fused = try qsaSelectTopBlocks(s, scores, bounds, k);
        if (nb < 8) {
            try testing.expect(fused == null);
        } else {
            const got = fused orelse return error.SelectKernelDeclined;
            defer _ = mlx.mlx_array_free(got);
            try qsaExpectMatchesHost(got, want, 1, k, "the fused kernel at 8 blocks");
        }
    }
}

test "qsa select kernel: on a near-tie the exact rule and the bias trick DISAGREE, and the kernel takes the exact one" {
    // The bias is exact only on exact ties: at nb = 262144 it spans 0.026, so a genuinely higher
    // score loses to a lower-indexed rival. torch.topk and the kernel take the higher score.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const nb: c_int = 262144;
    const k: c_int = 512;
    const ratio: c_int = 4;
    const winner: usize = 200000;

    const buf = try ta.alloc(f32, @intCast(nb));
    defer ta.free(buf);
    @memset(buf, 0.0);
    for (1..512) |i| buf[i] = 1000.0;
    buf[0] = 10.0; //          biased: 10.000  (bias 0)
    buf[winner] = 10.005; //   biased:  9.985  (bias 0.02) — the bias flips it
    const sc_shape = [_]c_int{ 1, 1, nb };
    const scores = mlx.mlx_array_new_data(buf.ptr, &sc_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(scores);

    const row0: c_int = nb * ratio; // all-visible
    try testing.expect(qsaAllBlocksVisible(row0, nb, ratio));
    const none = mlx.mlx_array{ .ctx = null };
    const bias = try qsaTieBiasForTest(s, nb);
    defer _ = mlx.mlx_array_free(bias);
    const chain = try qsaSelectComposedOps(s, scores, none, bias, 1, nb, k, k, true);
    defer _ = mlx.mlx_array_free(chain);

    var bounds_host = [_]i32{nb};
    const bounds = mlx.mlx_array_new_data(&bounds_host, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(bounds);
    const fused = (try qsaSelectTopBlocks(s, scores, bounds, k)) orelse return error.SelectKernelDeclined;
    defer _ = mlx.mlx_array_free(fused);

    try mlx.check(mlx.mlx_array_eval(chain));
    try mlx.check(mlx.mlx_array_eval(fused));
    const ch = mlx.mlx_array_data_int32(chain).?;
    const fu = mlx.mlx_array_data_int32(fused).?;
    const H = struct {
        fn has(row: [*]const i32, n: usize, v: i32) bool {
            for (0..n) |i| if (row[i] == v) return true;
            return false;
        }
    };
    const ku: usize = @intCast(k);
    try testing.expect(H.has(fu, ku, @intCast(winner)));
    try testing.expect(!H.has(fu, ku, 0));
    try testing.expect(H.has(ch, ku, 0));
    try testing.expect(!H.has(ch, ku, @intCast(winner)));
    for (1..ku) |i| try testing.expect(fu[i] > fu[i - 1]);
}

test "qsa select kernel: the config is cached per FULL shape and rebuilt when rows or nb change" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const k: c_int = 8;

    const Run = struct {
        fn once(st: mlx.mlx_stream, alloc: std.mem.Allocator, rows: c_int, nb: c_int, kk: c_int) !void {
            const buf = try alloc.alloc(f32, @intCast(rows * nb));
            defer alloc.free(buf);
            for (buf, 0..) |*v, i| v.* = @floatFromInt(i % 97);
            const sh = [_]c_int{ 1, rows, nb };
            const sc = mlx.mlx_array_new_data(buf.ptr, &sh, 3, .float32);
            defer _ = mlx.mlx_array_free(sc);
            const bh = try alloc.alloc(i32, @intCast(rows));
            defer alloc.free(bh);
            @memset(bh, nb);
            const bd = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{rows}, 1, .int32);
            defer _ = mlx.mlx_array_free(bd);
            const out = (try qsaSelectTopBlocks(st, sc, bd, kk)) orelse return error.SelectKernelDeclined;
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
        }
    };

    // Normalize first: one global cache shared with every test in the file.
    try Run.once(s, ta, 4, 64, k);
    const base = qsaSelectCfgBuilds();
    for (0..3) |_| try Run.once(s, ta, 4, 64, k);
    try testing.expectEqual(base, qsaSelectCfgBuilds());
    // `nb` is a runtime shape, not a config input.
    try Run.once(s, ta, 4, 128, k);
    try Run.once(s, ta, 4, 517, k);
    try Run.once(s, ta, 4, 1027, k);
    try testing.expectEqual(base, qsaSelectCfgBuilds());
    try Run.once(s, ta, 9, 64, k);
    try testing.expectEqual(base + 1, qsaSelectCfgBuilds());
    try Run.once(s, ta, 4, 64, k);
    try testing.expectEqual(base + 1, qsaSelectCfgBuilds());
    try testing.expect(@TypeOf(qsa_select_cfgs).SLOTS == 4);
}

test "qsa select split: ids are identical to the single-threadgroup kernel" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const k: c_int = 512;
    const prev = qsa_select_split_override;
    defer qsa_select_split_override = prev;
    qsa_select_split_override = false;

    const nbs = [_]c_int{ 2048, 15675, 65536, 215000, 262144 };
    const row_counts = [_]c_int{ 1, 2, 4, 7, 15, 16 };
    var prng = std.Random.DefaultPrng.init(0x51E7_0A11);
    const rnd = prng.random();

    for (nbs) |nb| {
        for (row_counts) |rows| {
            if (nb >= 215000 and rows >= 16) continue;
            const nbu: usize = @intCast(nb);
            const rowsu: usize = @intCast(rows);
            const buf = try ta.alloc(f32, rowsu * nbu);
            defer ta.free(buf);
            const kind: u8 = 4;
            qsaSelectMakeSheet(kind, buf, rnd);
            const sc_shape = [_]c_int{ 1, rows, nb };
            const scores = mlx.mlx_array_new_data(buf.ptr, &sc_shape, 3, .float32);
            defer _ = mlx.mlx_array_free(scores);
            const bound_kinds = [_]i32{ nb, 0 };
            for (bound_kinds) |bv| {
                const bounds_host = try ta.alloc(i32, rowsu);
                defer ta.free(bounds_host);
                var r: usize = 0;
                while (r < rowsu) : (r += 1) {
                    const adj = bv + @as(i32, @intCast(r % 3)) - 1;
                    bounds_host[r] = @max(0, @min(nb, adj));
                }
                const bounds = mlx.mlx_array_new_data(bounds_host.ptr, &[_]c_int{rows}, 1, .int32);
                defer _ = mlx.mlx_array_free(bounds);
                const single = (try qsaSelectTopBlocks(s, scores, bounds, k)) orelse return error.SelectKernelDeclined;
                defer _ = mlx.mlx_array_free(single);
                const split = (try qsaSelectTopBlocksSplit(s, scores, bounds, k, rows, nb)) orelse return error.SelectKernelDeclined;
                defer _ = mlx.mlx_array_free(split);
                if (!try qsaIdsBitEqual(s, single, split)) {
                    std.debug.print("[qsa-select-split] mismatch nb={d} rows={d} kind={d} bound={d}\n", .{ nb, rows, kind, bv });
                    return error.QsaSelectSplitMismatch;
                }
            }
        }
    }

    {
        const nb: c_int = 65536;
        const rows: c_int = 1;
        const kk: c_int = 511;
        const buf = try ta.alloc(f32, @intCast(nb));
        defer ta.free(buf);
        qsaSelectMakeSheet(1, buf, rnd);
        const scores = mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 1, rows, nb }, 3, .float32);
        defer _ = mlx.mlx_array_free(scores);
        var bh = [_]i32{nb};
        const bounds = mlx.mlx_array_new_data(&bh, &[_]c_int{rows}, 1, .int32);
        defer _ = mlx.mlx_array_free(bounds);
        const single = (try qsaSelectTopBlocks(s, scores, bounds, kk)) orelse return error.SelectKernelDeclined;
        defer _ = mlx.mlx_array_free(single);
        const split = (try qsaSelectTopBlocksSplit(s, scores, bounds, kk, rows, nb)) orelse return error.SelectKernelDeclined;
        defer _ = mlx.mlx_array_free(split);
        if (!try qsaIdsBitEqual(s, single, split)) return error.QsaSelectSplitMismatch;
    }
}

test "qsa select split: declines above the width floor and below the nb floor" {
    const k: c_int = 512;
    try testing.expect(!qsaSelectSplitServes(16, 215000, k));
    try testing.expect(!qsaSelectSplitServes(32, 262144, k));
    try testing.expect(!qsaSelectSplitServes(1, 24575, k));
    try testing.expect(qsaSelectSplitServes(1, 24576, k));
    try testing.expect(qsaSelectSplitServes(1, 32768, k));
    try testing.expect(!qsaSelectSplitServes(15, 2048, k));
    try testing.expect(!qsaSelectSplitServes(0, 65536, k));
    try testing.expect(!qsaSelectSplitServes(-1, 65536, k));
    try testing.expect(!qsaSelectSplitServes(1, 65536, 0));
    try testing.expect(!qsaSelectSplitServes(1, 65536, 4096));
    try testing.expect(qsaSelectSplitServes(1, 65536, k));
    try testing.expect(qsaSelectSplitServes(15, 65536, k));
    try testing.expect(qsaSelectSplitServes(7, 215000, k));

    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const prev = qsa_select_split_override;
    defer qsa_select_split_override = prev;
    qsa_select_split_override = true;

    const Run = struct {
        fn once(st: mlx.mlx_stream, alloc: std.mem.Allocator, rows: c_int, nb: c_int) !void {
            const buf = try alloc.alloc(f32, @intCast(rows * nb));
            defer alloc.free(buf);
            for (buf, 0..) |*v, i| v.* = @floatFromInt(i % 97);
            const sh = [_]c_int{ 1, rows, nb };
            const sc = mlx.mlx_array_new_data(buf.ptr, &sh, 3, .float32);
            defer _ = mlx.mlx_array_free(sc);
            const bh = try alloc.alloc(i32, @intCast(rows));
            defer alloc.free(bh);
            @memset(bh, nb);
            const bd = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{rows}, 1, .int32);
            defer _ = mlx.mlx_array_free(bd);
            const out = (try qsaSelectTopBlocks(st, sc, bd, 8)) orelse return error.SelectKernelDeclined;
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
        }
    };

    try Run.once(s, ta, 16, 65536);
    try testing.expect(!qsa_select_used_split);
    try Run.once(s, ta, 1, 2048);
    try testing.expect(!qsa_select_used_split);
    try Run.once(s, ta, 1, 24576);
    try testing.expect(qsa_select_used_split);
}

test "qsa select split: kill switch off uses the single-threadgroup kernel" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const prev = qsa_select_split_override;
    defer qsa_select_split_override = prev;

    const Run = struct {
        fn once(st: mlx.mlx_stream, alloc: std.mem.Allocator, rows: c_int, nb: c_int) !void {
            const buf = try alloc.alloc(f32, @intCast(rows * nb));
            defer alloc.free(buf);
            for (buf, 0..) |*v, i| v.* = @floatFromInt(i % 97);
            const sh = [_]c_int{ 1, rows, nb };
            const sc = mlx.mlx_array_new_data(buf.ptr, &sh, 3, .float32);
            defer _ = mlx.mlx_array_free(sc);
            const bh = try alloc.alloc(i32, @intCast(rows));
            defer alloc.free(bh);
            @memset(bh, nb);
            const bd = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{rows}, 1, .int32);
            defer _ = mlx.mlx_array_free(bd);
            const out = (try qsaSelectTopBlocks(st, sc, bd, 512)) orelse return error.SelectKernelDeclined;
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
        }
    };

    qsa_select_split_override = false;
    try Run.once(s, ta, 1, 65536);
    try testing.expect(!qsa_select_used_split);

    qsa_select_split_override = true;
    try Run.once(s, ta, 1, 65536);
    try testing.expect(qsa_select_used_split);
}

test "qsa select split: the config is cached per FULL shape and rebuilt when rows change" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const prev = qsa_select_split_override;
    defer qsa_select_split_override = prev;
    qsa_select_split_override = true;
    const k: c_int = 512;

    const Run = struct {
        fn once(st: mlx.mlx_stream, alloc: std.mem.Allocator, rows: c_int, nb: c_int, kk: c_int) !void {
            const buf = try alloc.alloc(f32, @intCast(rows * nb));
            defer alloc.free(buf);
            for (buf, 0..) |*v, i| v.* = @floatFromInt(i % 97);
            const sh = [_]c_int{ 1, rows, nb };
            const sc = mlx.mlx_array_new_data(buf.ptr, &sh, 3, .float32);
            defer _ = mlx.mlx_array_free(sc);
            const bh = try alloc.alloc(i32, @intCast(rows));
            defer alloc.free(bh);
            @memset(bh, nb);
            const bd = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{rows}, 1, .int32);
            defer _ = mlx.mlx_array_free(bd);
            const out = (try qsaSelectTopBlocks(st, sc, bd, kk)) orelse return error.SelectKernelDeclined;
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
        }
    };

    try Run.once(s, ta, 1, 65536, k);
    try testing.expect(qsa_select_used_split);
    const base = qsaSelectSplitCfgBuilds();
    for (0..3) |_| try Run.once(s, ta, 1, 65536, k);
    try testing.expectEqual(base, qsaSelectSplitCfgBuilds());
    try Run.once(s, ta, 1, 131072, k);
    try testing.expectEqual(base, qsaSelectSplitCfgBuilds());
    try Run.once(s, ta, 2, 65536, k);
    try testing.expectEqual(base + 1, qsaSelectSplitCfgBuilds());
    try Run.once(s, ta, 1, 65536, k);
    try testing.expectEqual(base + 1, qsaSelectSplitCfgBuilds());
}

test "qsa select: the digit scheme is a pure function of rows" {
    const saved_digits = qsa_select_digits_override;
    defer qsa_select_digits_override = saved_digits;
    qsa_select_digits_override = null;
    try testing.expectEqual(@as(c_int, 8), qsaSelectDigitBits(1));
    try testing.expectEqual(@as(c_int, 8), qsaSelectDigitBits(7));
    try testing.expectEqual(@as(c_int, 8), qsaSelectDigitBits(15));
    try testing.expectEqual(@as(c_int, 11), qsaSelectDigitBits(16));
    try testing.expectEqual(@as(c_int, 11), qsaSelectDigitBits(256));
    try testing.expectEqual(@as(c_int, 11), qsaSelectDigitBits(4096));
    qsa_select_digits_override = 8;
    try testing.expectEqual(@as(c_int, 8), qsaSelectDigitBits(256));
    qsa_select_digits_override = 11;
    try testing.expectEqual(@as(c_int, 11), qsaSelectDigitBits(1));
    qsa_select_digits_override = null;

    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const prev_split = qsa_select_split_override;
    defer qsa_select_split_override = prev_split;
    qsa_select_split_override = false;
    const kk: c_int = 13;
    const rows: c_int = 5;
    const nb: c_int = 96;

    const Run = struct {
        fn once(st: mlx.mlx_stream, alloc: std.mem.Allocator, r: c_int, n: c_int, k: c_int) !void {
            const buf = try alloc.alloc(f32, @intCast(r * n));
            defer alloc.free(buf);
            for (buf, 0..) |*v, i| v.* = @floatFromInt(i % 97);
            const sh = [_]c_int{ 1, r, n };
            const sc = mlx.mlx_array_new_data(buf.ptr, &sh, 3, .float32);
            defer _ = mlx.mlx_array_free(sc);
            const bh = try alloc.alloc(i32, @intCast(r));
            defer alloc.free(bh);
            @memset(bh, n);
            const bd = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{r}, 1, .int32);
            defer _ = mlx.mlx_array_free(bd);
            const out = (try qsaSelectTopBlocks(st, sc, bd, k)) orelse return error.SelectKernelDeclined;
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
        }
    };

    qsa_select_digits_override = 11;
    try Run.once(s, ta, rows, nb, kk);
    const base = qsaSelectCfgBuilds();
    try Run.once(s, ta, rows, nb, kk);
    try testing.expectEqual(base, qsaSelectCfgBuilds());
    qsa_select_digits_override = 8;
    try Run.once(s, ta, rows, nb, kk);
    try testing.expectEqual(base + 1, qsaSelectCfgBuilds());
    try Run.once(s, ta, rows, nb, kk);
    try testing.expectEqual(base + 1, qsaSelectCfgBuilds());
}

test "qsa select: 8-bit digits are the exact top-k" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const saved_digits = qsa_select_digits_override;
    const saved_split = qsa_select_split_override;
    defer {
        qsa_select_digits_override = saved_digits;
        qsa_select_split_override = saved_split;
    }
    const k: c_int = 512;
    const nbs = [_]c_int{ 2048, 15675, 24576, 65536, 215000 };
    const row_counts = [_]c_int{ 1, 7, 15, 16, 256 };
    var prng = std.Random.DefaultPrng.init(0x8B17_D161);
    const rnd = prng.random();

    for (nbs) |nb| {
        for (row_counts) |rows| {
            if (nb < 215000 and rows == 7) continue;
            if (nb >= 215000 and rows >= 15) continue;
            if (nb >= 24576 and nb < 215000 and rows != 1 and rows != 15 and rows != 16) continue;
            if (nb >= 215000 and rows != 1 and rows != 7) continue;
            const nbu: usize = @intCast(nb);
            const rowsu: usize = @intCast(rows);
            const ku: usize = @intCast(k);
            const buf = try ta.alloc(f32, rowsu * nbu);
            defer ta.free(buf);
            var kind: u8 = 0;
            while (kind < 5) : (kind += 1) {
                if (nb >= 65536 and (kind == 1 or kind == 3)) continue;
                switch (kind) {
                    0 => {
                        for (buf) |*v| v.* = rnd.float(f32) * 2.0 - 1.0;
                    },
                    1 => {
                        for (buf) |*v| v.* = if (rnd.float(f32) < 0.60) 0.0 else rnd.float(f32) * 2.0 - 1.0;
                    },
                    2 => {
                        for (buf) |*v| v.* = if (rnd.float(f32) < 0.95) 0.0 else rnd.float(f32) * 2.0 - 1.0;
                    },
                    3 => {
                        for (buf) |*v| v.* = rnd.float(f32) * 0.5;
                        var r: usize = 0;
                        while (r < rowsu) : (r += 1) {
                            const row = buf[r * nbu ..][0..nbu];
                            var t: usize = 0;
                            while (t < ku + 400) : (t += 1) {
                                row[rnd.uintLessThan(usize, nbu)] = 3.0;
                            }
                            var h: usize = 0;
                            while (h < 50) : (h += 1) {
                                row[rnd.uintLessThan(usize, nbu)] = 9.0;
                            }
                        }
                    },
                    else => {
                        for (buf) |*v| v.* = rnd.float(f32);
                        var i: usize = 0;
                        while (i < buf.len) : (i += 1) {
                            const u = rnd.uintLessThan(u8, 100);
                            if (u < 2) buf[i] = std.math.nan(f32) else if (u < 32) buf[i] = -0.0 else if (u < 52) buf[i] = 0.0;
                        }
                    },
                }
                const sc_shape = [_]c_int{ 1, rows, nb };
                const scores = mlx.mlx_array_new_data(buf.ptr, &sc_shape, 3, .float32);
                defer _ = mlx.mlx_array_free(scores);
                const bound_kinds = [_]i32{ nb, @min(nb, k + 17), @divTrunc(k, 2) };
                for (bound_kinds[0..if (nb >= 65536) 2 else bound_kinds.len]) |bv| {
                    const bounds_host = try ta.alloc(i32, rowsu);
                    defer ta.free(bounds_host);
                    var r: usize = 0;
                    while (r < rowsu) : (r += 1) {
                        const adj = bv + @as(i32, @intCast(r % 3)) - 1;
                        bounds_host[r] = @max(0, @min(nb, adj));
                    }
                    const bounds = mlx.mlx_array_new_data(bounds_host.ptr, &[_]c_int{rows}, 1, .int32);
                    defer _ = mlx.mlx_array_free(bounds);

                    qsa_select_split_override = false;
                    qsa_select_digits_override = 11;
                    const ref11 = (try qsaSelectTopBlocks(s, scores, bounds, k)) orelse return error.SelectKernelDeclined;
                    defer _ = mlx.mlx_array_free(ref11);

                    qsa_select_digits_override = 8;
                    const single8 = (try qsaSelectTopBlocks(s, scores, bounds, k)) orelse return error.SelectKernelDeclined;
                    defer _ = mlx.mlx_array_free(single8);
                    if (!try qsaIdsBitEqual(s, ref11, single8)) {
                        std.debug.print("[qsa-select-8bit] single mismatch nb={d} rows={d} kind={d} bound={d}\n", .{ nb, rows, kind, bv });
                        return error.QsaSelect8BitMismatch;
                    }

                    if (rows <= QSA_SELECT_SPLIT_MAX_ROWS) {
                        const split8 = (try qsaSelectTopBlocksSplit(s, scores, bounds, k, rows, nb)) orelse return error.SelectKernelDeclined;
                        defer _ = mlx.mlx_array_free(split8);
                        if (!try qsaIdsBitEqual(s, ref11, split8)) {
                            std.debug.print("[qsa-select-8bit] split mismatch nb={d} rows={d} kind={d} bound={d}\n", .{ nb, rows, kind, bv });
                            return error.QsaSelect8BitMismatch;
                        }
                    }
                }
            }
        }
    }
}

test "qsa score kernel: fused score sheet is bit-identical to the composed chain" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    // A process whose GLM teacher capture ran has MLX's TF32 off for good: the fused kernel declines there.
    if (!qsaScoreTf32Enabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    qsa_score_fused_override = true;
    defer qsa_score_fused_override = null;
    defer qsa_score_layout_override = null;
    var prng = std.Random.DefaultPrng.init(0x51C0_4E11);
    const rnd = prng.random();

    const nbs = [_]c_int{ 700, 2048, 15675, 65536 };
    const rowss = [_]c_int{ 1, 2, 3, 8, 15, 16, 17, 31, 64, 128, 256 };
    const layouts = [_]QsaScoreLayout{ .base, .h4 };
    for ([_]c_int{ 128, 256 }) |idx_hd| {
        for (nbs) |nb| {
            const pooled = try attn256RandBf16(rnd, &[_]c_int{ 1, nb, idx_hd }, s);
            defer _ = mlx.mlx_array_free(pooled);
            try mlx.check(mlx.mlx_array_eval(pooled));
            const k32t = try qsaScoreK32tFromPooled(s, pooled);
            defer _ = mlx.mlx_array_free(k32t);
            for (rowss) |rows| {
                const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, rows, idx_hd }, s);
                defer _ = mlx.mlx_array_free(q);
                const want = try qsaScoreSheetComposed(s, q, k32t);
                defer _ = mlx.mlx_array_free(want);
                for (layouts) |layout| {
                    qsa_score_layout_override = layout;
                    const got = (try qsaScoreFused(s, q, pooled)) orelse return error.ScoreKernelDeclined;
                    defer _ = mlx.mlx_array_free(got);
                    try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got, want, s));
                }
            }
        }
    }

    {
        const extras = [_]struct { nb: c_int, rows: c_int }{
            .{ .nb = 262144, .rows = 1 },
            .{ .nb = 262144, .rows = 16 },
            .{ .nb = 262144, .rows = 64 },
            .{ .nb = 2048, .rows = 4096 },
        };
        // Hoist the shared nb = 262144 pooled/k32t setup once across all three rows cases.
        const big_nb: c_int = 262144;
        const big_pooled = try attn256RandBf16(rnd, &[_]c_int{ 1, big_nb, 128 }, s);
        defer _ = mlx.mlx_array_free(big_pooled);
        try mlx.check(mlx.mlx_array_eval(big_pooled));
        const big_k32t = try qsaScoreK32tFromPooled(s, big_pooled);
        defer _ = mlx.mlx_array_free(big_k32t);
        for (extras) |c| {
            const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, c.rows, 128 }, s);
            defer _ = mlx.mlx_array_free(q);
            const pooled = if (c.nb == big_nb) big_pooled else try attn256RandBf16(rnd, &[_]c_int{ 1, c.nb, 128 }, s);
            defer if (c.nb != big_nb) {
                _ = mlx.mlx_array_free(pooled);
            };
            if (c.nb != big_nb) try mlx.check(mlx.mlx_array_eval(pooled));
            const k32t = if (c.nb == big_nb) big_k32t else try qsaScoreK32tFromPooled(s, pooled);
            defer if (c.nb != big_nb) {
                _ = mlx.mlx_array_free(k32t);
            };
            const want = try qsaScoreSheetComposed(s, q, k32t);
            defer _ = mlx.mlx_array_free(want);
            for (layouts) |layout| {
                qsa_score_layout_override = layout;
                const got = (try qsaScoreFused(s, q, pooled)) orelse return error.ScoreKernelDeclined;
                defer _ = mlx.mlx_array_free(got);
                try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got, want, s));
            }
        }
    }

    {
        const parent_rows: c_int = 96;
        const rows: c_int = 40;
        const row0: c_int = 24;
        const nb: c_int = 2048;
        const parent = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, parent_rows, 128 }, s);
        defer _ = mlx.mlx_array_free(parent);
        var q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q);
        try mlx.check(mlx.mlx_slice(&q, parent, &[_]c_int{ 0, 0, row0, 0 }, 4, &[_]c_int{ 1, 4, row0 + rows, 128 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        const pooled = try attn256RandBf16(rnd, &[_]c_int{ 1, nb, 128 }, s);
        defer _ = mlx.mlx_array_free(pooled);
        try mlx.check(mlx.mlx_array_eval(pooled));
        const k32t = try qsaScoreK32tFromPooled(s, pooled);
        defer _ = mlx.mlx_array_free(k32t);
        const want = try qsaScoreSheetComposed(s, q, k32t);
        defer _ = mlx.mlx_array_free(want);
        for (layouts) |layout| {
            qsa_score_layout_override = layout;
            const got = (try qsaScoreFused(s, q, pooled)) orelse return error.ScoreKernelDeclined;
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got, want, s));
        }
    }

    {
        const nb: c_int = 2048;
        const cap: c_int = 3072;
        const rows: c_int = 16;
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, rows, 128 }, s);
        defer _ = mlx.mlx_array_free(q);
        const buf = try attn256RandBf16(rnd, &[_]c_int{ 1, cap, 128 }, s);
        defer _ = mlx.mlx_array_free(buf);
        var pooled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pooled);
        try mlx.check(mlx.mlx_slice(&pooled, buf, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, nb, 128 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try mlx.check(mlx.mlx_array_eval(pooled));
        const k32t = try qsaScoreK32tFromPooled(s, pooled);
        defer _ = mlx.mlx_array_free(k32t);
        const want = try qsaScoreSheetComposed(s, q, k32t);
        defer _ = mlx.mlx_array_free(want);
        for (layouts) |layout| {
            qsa_score_layout_override = layout;
            const got = (try qsaScoreFused(s, q, pooled)) orelse return error.ScoreKernelDeclined;
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got, want, s));
        }
    }

    {
        const nb: c_int = 2048;
        const cap: c_int = 3072;
        const rows: c_int = 16;
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, rows, 128 }, s);
        defer _ = mlx.mlx_array_free(q);
        const buf = try attn256RandBf16(rnd, &[_]c_int{ 1, cap, 128 }, s);
        defer _ = mlx.mlx_array_free(buf);
        var pooled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pooled);
        try mlx.check(mlx.mlx_slice(&pooled, buf, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, nb, 128 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try mlx.check(mlx.mlx_array_eval(pooled));
        var k4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k4);
        try mlx.check(mlx.mlx_reshape(&k4, buf, &[_]c_int{ 1, 1, cap, 128 }, 4, s));
        var kt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kt);
        try mlx.check(mlx.mlx_transpose_axes(&kt, k4, &[_]c_int{ 0, 1, 3, 2 }, 4, s));
        var k32full = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k32full);
        try mlx.check(mlx.mlx_astype(&k32full, kt, .float32, s));
        var k32t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k32t);
        try mlx.check(mlx.mlx_slice(&k32t, k32full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 1, 128, nb }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        const want = try qsaScoreSheetComposed(s, q, k32t);
        defer _ = mlx.mlx_array_free(want);
        for (layouts) |layout| {
            qsa_score_layout_override = layout;
            const got = (try qsaScoreFused(s, q, pooled)) orelse return error.ScoreKernelDeclined;
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got, want, s));
        }
    }
}

test "qsa score kernel: block ids through qsaSelectTopBlocks are identical on both arms" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    // A process whose GLM teacher capture ran has MLX's TF32 off for good: the fused kernel declines there.
    if (!qsaScoreTf32Enabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    qsa_score_fused_override = true;
    defer qsa_score_fused_override = null;
    qsa_score_layout_override = .h4;
    defer qsa_score_layout_override = null;
    var prng = std.Random.DefaultPrng.init(0xB10C_1D5);
    const rnd = prng.random();
    const nb: c_int = 2048;
    const rows: c_int = 16;
    const ratio: c_int = 4;
    const k: c_int = 512;
    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, rows, 128 }, s);
    defer _ = mlx.mlx_array_free(q);
    const pooled = try attn256RandBf16(rnd, &[_]c_int{ 1, nb, 128 }, s);
    defer _ = mlx.mlx_array_free(pooled);
    try mlx.check(mlx.mlx_array_eval(pooled));
    const k32t = try qsaScoreK32tFromPooled(s, pooled);
    defer _ = mlx.mlx_array_free(k32t);
    const composed = try qsaScoreSheetComposed(s, q, k32t);
    defer _ = mlx.mlx_array_free(composed);
    const fused = (try qsaScoreFused(s, q, pooled)) orelse return error.ScoreKernelDeclined;
    defer _ = mlx.mlx_array_free(fused);

    const row0s = [_]c_int{ 0, 2044, nb * ratio };
    for (row0s) |row0| {
        const all_vis = qsaAllBlocksVisible(row0, nb, ratio);
        const bounds_host = try ta.alloc(i32, @intCast(rows));
        defer ta.free(bounds_host);
        qsaVisibleBoundsHost(bounds_host, row0, rows, nb, ratio, all_vis);
        const bounds = mlx.mlx_array_new_data(bounds_host.ptr, &[_]c_int{rows}, 1, .int32);
        defer _ = mlx.mlx_array_free(bounds);
        const ids_c = (try qsaSelectTopBlocks(s, composed, bounds, k)) orelse return error.SelectKernelDeclined;
        defer _ = mlx.mlx_array_free(ids_c);
        const ids_f = (try qsaSelectTopBlocks(s, fused, bounds, k)) orelse return error.SelectKernelDeclined;
        defer _ = mlx.mlx_array_free(ids_f);
        try testing.expect(try qsaArraysAllEqual(ids_c, ids_f, s));
    }
}

test "qsa score kernel: NAX kernel is never built without NAX" {
    qsa_score_fused_override = true;
    defer qsa_score_fused_override = null;
    const saved_simd_trial = qsa_score_simd_trial;
    defer qsa_score_simd_trial = saved_simd_trial;
    qsa_score_simd_trial.reset();
    const no_nax = @import("sushi_exl3").device.forceMatrix(false);
    defer no_nax.end();
    const saved = qsa_score_kernel_cached;
    qsa_score_kernel_cached = null;
    defer qsa_score_kernel_cached = saved;
    try testing.expect(!qsaScoreFusedEligible(1, 4, 128, .bfloat16, .bfloat16));
    try testing.expect(!qsaScoreKernelBuilt());
    const builds = qsaScoreKernelBuilds();
    try expectError(error.NaxUnavailable, getQsaScoreKernel());
    try testing.expectEqual(builds, qsaScoreKernelBuilds());
    try testing.expect(!qsaScoreKernelBuilt());
}

test "qsa score fused: a probe mismatch latches the composed arm" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaScoreTf32Enabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const saved_override = qsa_score_fused_override;
    const saved_flip = qsa_score_probe_flip_override;
    defer {
        qsa_score_fused_override = saved_override;
        qsa_score_probe_flip_override = saved_flip;
        qsaScoreFusedProbeReset();
    }
    qsa_score_fused_override = true;
    qsa_score_probe_flip_override = true;
    qsaScoreFusedProbeReset();
    try qsaScoreFusedArm(mlx.gpuStream());
    try testing.expect(qsaScoreFusedProbeFailed());
    try testing.expect(!qsaScoreFusedActive());
    var prng = std.Random.DefaultPrng.init(0xF11);
    const q = try attn256RandBf16(prng.random(), &[_]c_int{ 1, 4, 2, 128 }, s);
    defer _ = mlx.mlx_array_free(q);
    const pooled = try attn256RandBf16(prng.random(), &[_]c_int{ 1, 64, 128 }, s);
    defer _ = mlx.mlx_array_free(pooled);
    try mlx.check(mlx.mlx_array_eval(pooled));
    try testing.expect((try qsaScoreFused(s, q, pooled)) == null);
    const k32t = try qsaScoreK32tFromPooled(s, pooled);
    defer _ = mlx.mlx_array_free(k32t);
    const composed = try qsaScoreSheetComposed(s, q, k32t);
    defer _ = mlx.mlx_array_free(composed);
    try testing.expect(composed.ctx != null);
}

test "qsa score fused: probe passes on this machine" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaScoreTf32Enabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const saved_override = qsa_score_fused_override;
    const saved_flip = qsa_score_probe_flip_override;
    defer {
        qsa_score_fused_override = saved_override;
        qsa_score_probe_flip_override = saved_flip;
        qsaScoreFusedProbeReset();
    }
    qsa_score_fused_override = true;
    qsa_score_probe_flip_override = false;
    qsaScoreFusedProbeReset();
    try qsaScoreFusedArm(mlx.gpuStream());
    try testing.expect(!qsaScoreFusedProbeFailed());
    try testing.expect(qsaScoreFusedActive());
}

test "qsa score fused: default on engages, the override declines" {
    const saved_override = qsa_score_fused_override;
    defer qsa_score_fused_override = saved_override;
    qsa_score_fused_override = null;
    try testing.expect(qsaScoreFusedEnabled());
    qsa_score_fused_override = false;
    try testing.expect(!qsaScoreFusedEnabled());
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xDEF0);
    const q = try attn256RandBf16(prng.random(), &[_]c_int{ 1, 4, 2, 128 }, s);
    defer _ = mlx.mlx_array_free(q);
    const pooled = try attn256RandBf16(prng.random(), &[_]c_int{ 1, 64, 128 }, s);
    defer _ = mlx.mlx_array_free(pooled);
    try mlx.check(mlx.mlx_array_eval(pooled));
    try testing.expect((try qsaScoreFused(s, q, pooled)) == null);
    qsa_score_fused_override = true;
    if (verifyQmmNaxAvailable() and qsaScoreTf32Enabled()) {
        const got = (try qsaScoreFused(s, q, pooled)) orelse return error.ScoreKernelDeclined;
        defer _ = mlx.mlx_array_free(got);
    }
}

test "qsa score kernel: TF32 off declines" {
    qsa_score_fused_override = true;
    defer qsa_score_fused_override = null;
    qsa_score_tf32_override = false;
    defer qsa_score_tf32_override = null;
    try testing.expect(!qsaScoreFusedEligible(1, 4, 128, .bfloat16, .bfloat16));
}

test "qsa score fused: the bill follows the predicate" {
    try mlx.requireGpu();
    const saved_fused = qsa_score_fused_override;
    const saved_sheet = qsa_score_sheet_mb_override;
    const saved_nax_trial = qsa_score_nax_trial;
    const saved_simd_trial = qsa_score_simd_trial;
    var matrix = @import("sushi_exl3").device.forceMatrix(false);
    defer {
        qsa_score_fused_override = saved_fused;
        matrix.end();
        qsa_score_sheet_mb_override = saved_sheet;
        qsa_score_nax_trial = saved_nax_trial;
        qsa_score_simd_trial = saved_simd_trial;
    }
    qsa_score_sheet_mb_override = QSA_SCORE_SHEET_BUDGET_MB_DEFAULT;
    const n_idx: u64 = 4;
    const fwd: u64 = 4096;
    const nb: u64 = 262144;
    const kv = nb * 4;
    const ratio: u64 = 4;

    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    cfg.num_hidden_layers = 48;
    cfg.full_attention_interval = 4;
    cfg.indexer_budget = 2048;
    cfg.indexer_n_heads = 4;
    cfg.indexer_head_dim = 128;
    cfg.indexer_compress_ratio = 4;

    var cfg_moe256 = cfg;
    cfg_moe256.model_type = "qwen4_moe";
    cfg_moe256.indexer_head_dim = 256;

    // Override off: composed arm bills 4x smaller row chunk and full FP32 score bank.
    qsa_score_fused_override = false;
    const composed_rows = qsaScoreRowsPerChunk(n_idx, nb, fwd, 128);
    const composed_bill = qsaPrefillTransientBytes(n_idx, fwd, kv, ratio, 128);
    const composed_bank = cfg.qsaScoreBankBytesPerToken();
    try testing.expectEqual(@as(u64, 64), composed_rows);
    try testing.expectEqual(@as(u64, 1_536), composed_bank);
    try testing.expectEqual(@as(u64, 3_072), cfg_moe256.qsaScoreBankBytesPerToken());

    // Non-NAX (`forceMatrix(false)`): once probed, `sushi_qsa_score_simd` activates and zeroes score_bank for HD=128 & HD=256.
    qsa_score_fused_override = true;
    qsa_score_simd_trial.reset();
    try qsaScoreFusedArm(mlx.gpuStream());
    if (qsaScoreTf32Enabled()) {
        try testing.expect(qsaScoreFusedActiveFor(1, 4, 128));
        try testing.expect(qsaScoreFusedActiveFor(1, 4, 256));
        const simd_rows = qsaScoreRowsPerChunk(n_idx, nb, fwd, 128);
        try testing.expectEqual(composed_rows * 4, simd_rows);
        try testing.expect(simd_rows >= 128);
        const simd_bill = qsaPrefillTransientBytes(n_idx, fwd, kv, ratio, 128);
        try testing.expectEqual(simd_rows * nb * 4 + fwd * @min(nb, 512) * 4, simd_bill);
        try testing.expectEqual(@as(u64, 0), cfg.qsaScoreBankBytesPerToken());
        try testing.expectEqual(@as(u64, 0), cfg_moe256.qsaScoreBankBytesPerToken());
    }

    // Native arm (NAX on G17+, SIMD otherwise): same fused bill and zero score_bank.
    matrix.end();
    matrix = @import("sushi_exl3").device.forceMatrix(null);
    try qsaScoreFusedArm(mlx.gpuStream());
    if (qsaScoreFusedActive()) {
        const fused_rows = qsaScoreRowsPerChunk(n_idx, nb, fwd, 128);
        try testing.expectEqual(composed_rows * 4, fused_rows);
        try testing.expect(fused_rows >= 128);
        const fused_bill = qsaPrefillTransientBytes(n_idx, fwd, kv, ratio, 128);
        try testing.expectEqual(fused_rows * nb * 4 + fwd * @min(nb, 512) * 4, fused_bill);
        try testing.expectEqual(@as(u64, 0), cfg.qsaScoreBankBytesPerToken());
        try testing.expectEqual(@as(u64, 0), cfg_moe256.qsaScoreBankBytesPerToken());
        const saved_sel = qsa_select_kernel_override;
        defer qsa_select_kernel_override = saved_sel;
        qsa_select_kernel_override = false;
        try testing.expectEqual(fused_rows * nb * 4 * 4 + fwd * @min(nb, 512) * 4, qsaPrefillTransientBytes(n_idx, fwd, kv, ratio, 128));
    }

    // Override off still restores composed bill cleanly on any device.
    qsa_score_fused_override = false;
    try testing.expectEqual(composed_rows, qsaScoreRowsPerChunk(n_idx, nb, fwd, 128));
    try testing.expectEqual(composed_bill, qsaPrefillTransientBytes(n_idx, fwd, kv, ratio, 128));
    try testing.expectEqual(composed_bank, cfg.qsaScoreBankBytesPerToken());
}

test "qsa score fused: sizing policy" {
    try testing.expect(qsaScoreTf32ValueOn("1"));
    try testing.expect(qsaScoreTf32ValueOn(" 1"));
    try testing.expect(!qsaScoreTf32ValueOn("0"));
    try testing.expect(!qsaScoreTf32ValueOn("00"));
    try testing.expect(!qsaScoreTf32ValueOn("false"));
    try testing.expect(!qsaScoreTf32ValueOn(" 0"));
    try testing.expect(!qsaScoreTf32ValueOn("0x0"));
    try testing.expectEqual(QsaScoreLayout.base, qsaScoreLayoutFor(1));
    try testing.expectEqual(QsaScoreLayout.base, qsaScoreLayoutFor(127));
    try testing.expectEqual(QsaScoreLayout.h4, qsaScoreLayoutFor(128));
    try testing.expectEqual(@as(c_int, 4), qsaScoreNsg(.base));
    try testing.expectEqual(@as(c_int, 8), qsaScoreNsg(.h4));
    try testing.expectEqual(@as(c_int, 16), qsaScoreRowsPerTg(.base, 4));
    try testing.expectEqual(@as(c_int, 128), qsaScoreRowsPerTg(.h4, 8));
    try testing.expectEqual(@as(u32, 1), qsaScoreNslab(1));
    try testing.expectEqual(@as(u32, 1), qsaScoreNslab(64));
    try testing.expectEqual(@as(u32, 2), qsaScoreNslab(65));
    try testing.expectEqual(@as(u32, 64), qsaScoreNsh(64));
    try testing.expectEqual(@as(u32, 1024), qsaScoreNsh(1024));
    const saved_fused = qsa_score_fused_override;
    const saved_sheet = qsa_score_sheet_mb_override;
    const matrix = @import("sushi_exl3").device.forceMatrix(null);
    defer {
        qsa_score_fused_override = saved_fused;
        matrix.end();
        qsa_score_sheet_mb_override = saved_sheet;
    }
    qsa_score_sheet_mb_override = QSA_SCORE_SHEET_BUDGET_MB_DEFAULT;
    const composed = qsaScoreRowsPerChunkFor(4 * 262144 * 4, 4096);
    const fused = qsaScoreRowsPerChunkFor(262144 * 4, 4096);
    try testing.expectEqual(composed * 4, fused);
    try testing.expect(fused >= 128);
}

test "qsa score fused: chunked NAX sheets align down to the 128-row h4 tile" {
    const saved_sheet = qsa_score_sheet_mb_override;
    const saved_fused = qsa_score_fused_override;
    defer {
        qsa_score_sheet_mb_override = saved_sheet;
        qsa_score_fused_override = saved_fused;
    }
    qsa_score_fused_override = true;
    qsa_score_sheet_mb_override = 256;
    // A sheet-budget remainder never launches a nearly-empty extra .h4 row-group wave.
    try testing.expectEqual(@as(u64, 512), qsaScoreRowsPerChunkFused(4, 128_000, 8192, true));
    try testing.expectEqual(@as(u64, 256), qsaScoreRowsPerChunkFused(4, 245_000, 8192, true));
    // Budget < 128 rows keeps the raw chunk (never rounds down to 0!).
    try testing.expectEqual(@as(u64, 67), qsaScoreRowsPerChunkFused(4, 1_000_000, 8192, true));
    try testing.expectEqual(@as(u64, 16), qsaScoreRowsPerChunkFused(4, 10_000_000, 8192, true));
    // A sheet that already fits the whole forward is not chunked at all.
    try testing.expectEqual(@as(u64, 8192), qsaScoreRowsPerChunkFused(4, 4096, 8192, true));
    // The composed arm keeps its raw chunk: its sheet is per-head, not the fused one.
    try testing.expectEqual(qsaScoreRowsPerChunkFor(4 * 128_000 * 4, 8192), qsaScoreRowsPerChunkFused(4, 128_000, 8192, false));
}

test "1165 qsa score fused: qsaScorePeakBlocks brackets every sawtooth peak across 1..nb_max" {
    const saved_sheet = qsa_score_sheet_mb_override;
    defer qsa_score_sheet_mb_override = saved_sheet;
    qsa_score_sheet_mb_override = 256;

    // Exact issue #1165 geometry: rows=2048, reach=786432 (nb_max=196608), ratio=4, fused=true.
    // At nb_max=196608, raw=341 aligns down to 256 -> 192 MiB sheet; at pos=159744 (kv=161792, nb=40448),
    // rows_per=1536 -> 237 MiB (+45 MiB larger), and the sawtooth peaks reach 256 MiB.
    const nb_786k: u64 = 786_432 / 4;
    const nb_160k: u64 = (159_744 + 2048) / 4;
    try testing.expectEqual(@as(u64, 256), qsaScoreRowsPerChunkFused(4, nb_786k, 2048, true));
    try testing.expectEqual(@as(u64, 1536), qsaScoreRowsPerChunkFused(4, nb_160k, 2048, true));
    try testing.expectEqual(@as(u64, 196_608 << 10), qsaScoreRowsPerChunkFused(4, nb_786k, 2048, true) * nb_786k * 4);
    try testing.expectEqual(@as(u64, 242_688 << 10), qsaScoreRowsPerChunkFused(4, nb_160k, 2048, true) * nb_160k * 4);

    var peak_buf: [4]u64 = undefined;
    const peaks = qsaScorePeakBlocks(4, 2048, nb_786k, true, &peak_buf);
    try testing.expectEqualSlices(u64, &.{ 32_768, 34_952, 65_536, 174_762 }, peaks);

    // Exhaustive sweep over representative (rows, reach, fused) pairs: the max sheet bytes over
    // `peaks U {nb_max}` must cover every interior `nb in 1..nb_max` and stay <= static bill.
    const Case = struct { rows: u64, reach: u64, fused: bool, budget_mb: u64 };
    const cases = [_]Case{
        .{ .rows = 2048, .reach = 128_000, .fused = true, .budget_mb = 256 },
        .{ .rows = 2048, .reach = 786_432, .fused = true, .budget_mb = 256 },
        .{ .rows = 1024, .reach = 786_432, .fused = true, .budget_mb = 256 },
        .{ .rows = 2048, .reach = 1_048_580, .fused = true, .budget_mb = 256 },
        .{ .rows = 2048, .reach = 1_500_000, .fused = true, .budget_mb = 256 },
        .{ .rows = 300, .reach = 1_500_000, .fused = true, .budget_mb = 256 },
        .{ .rows = 2048, .reach = 786_432, .fused = false, .budget_mb = 256 },
        .{ .rows = 2048, .reach = 24_576, .fused = true, .budget_mb = 4 },
        .{ .rows = 16, .reach = 786_432, .fused = true, .budget_mb = 256 },
    };
    for (cases) |c| {
        qsa_score_sheet_mb_override = c.budget_mb;
        const nb_max = c.reach / 4;
        const per_cell: u64 = if (c.fused) 4 else 4 * 4;
        const got_peaks = qsaScorePeakBlocks(4, c.rows, nb_max, c.fused, &peak_buf);
        if (c.rows <= 16 or c.rows * nb_max <= (c.budget_mb << 20) / per_cell) {
            try testing.expectEqual(@as(usize, 0), got_peaks.len);
        }
        var max_probed: u64 = qsaScoreRowsPerChunkFused(4, nb_max, c.rows, c.fused) * nb_max;
        for (got_peaks) |pnb| {
            try testing.expect(pnb > 0 and pnb < nb_max);
            const cells = qsaScoreRowsPerChunkFused(4, pnb, c.rows, c.fused) * pnb;
            if (cells > max_probed) max_probed = cells;
        }
        var max_all: u64 = 0;
        var nb: u64 = 1;
        while (nb <= nb_max) : (nb += 1) {
            const cells = qsaScoreRowsPerChunkFused(4, nb, c.rows, c.fused) * nb;
            if (cells > max_all) max_all = cells;
            // Static bill (`qsaBilledSheetCells`) must upper-bound every interior `nb`.
            try testing.expect(cells <= qsaBilledSheetCells(4, nb, c.rows, c.fused));
        }
        try testing.expectEqual(max_all, max_probed);
    }
}

test "qsa score/select policy: qwen4_moe (gqa 8) and qwen4_exp (gqa 12) land the same lever" {
    // Both models carry `indexer_n_heads = 4`, `indexer_head_dim = 128` and
    // `indexer_compress_ratio = 4`; gqa only reaches the gather, never the score sheet, so one
    // score-sheet chunk policy and one select width policy serve both.
    const saved_sheet = qsa_score_sheet_mb_override;
    defer qsa_score_sheet_mb_override = saved_sheet;
    qsa_score_sheet_mb_override = 256;
    // 256K context, block size 4 -> 65536 pooled blocks.
    const nb: u64 = 65536;
    for ([_]c_int{ 8, 12 }) |gqa| {
        try testing.expect(gqa == 8 or gqa == 12);
        // Fused chunk: 256 MB / (nb * 4 B) rows, aligned down to the 128-row `.h4` tile.
        try testing.expectEqual(@as(u64, 1024), qsaScoreRowsPerChunkFused(4, nb, 8192, true));
        // Long-context NAX sheet width: identical for both models at the same nb.
        const lc_rows: c_int = 256;
        try testing.expectEqual(@as(c_int, 512), qsaSelectTgForSheet(lc_rows, @intCast(nb), true));
        try testing.expectEqual(@as(c_int, 256), qsaSelectTgForSheet(lc_rows, @intCast(nb), false));
    }
}

test "qsa score fused: the argpartition decline arm consumes the fused sheet" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    // A process whose GLM teacher capture ran has MLX's TF32 off for good: the fused kernel declines there.
    if (!qsaScoreTf32Enabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    qsa_score_fused_override = true;
    defer qsa_score_fused_override = null;
    qsa_score_layout_override = .h4;
    defer qsa_score_layout_override = null;
    var prng = std.Random.DefaultPrng.init(0xA2B0);
    const rnd = prng.random();
    const nb: c_int = 2048;
    const rows: c_int = 16;
    const k: c_int = 512;
    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, rows, 128 }, s);
    defer _ = mlx.mlx_array_free(q);
    const pooled = try attn256RandBf16(rnd, &[_]c_int{ 1, nb, 128 }, s);
    defer _ = mlx.mlx_array_free(pooled);
    try mlx.check(mlx.mlx_array_eval(pooled));
    const fused = (try qsaScoreFused(s, q, pooled)) orelse return error.ScoreKernelDeclined;
    defer _ = mlx.mlx_array_free(fused);
    const bounds_host = try ta.alloc(i32, @intCast(rows));
    defer ta.free(bounds_host);
    qsaVisibleBoundsHost(bounds_host, nb * 4, rows, nb, 4, true);
    const bounds = mlx.mlx_array_new_data(bounds_host.ptr, &[_]c_int{rows}, 1, .int32);
    defer _ = mlx.mlx_array_free(bounds);
    const ids_k = (try qsaSelectTopBlocks(s, fused, bounds, k)) orelse return error.SelectKernelDeclined;
    defer _ = mlx.mlx_array_free(ids_k);
    const saved_sel = qsa_select_kernel_override;
    defer qsa_select_kernel_override = saved_sel;
    qsa_select_kernel_override = false;
    try testing.expect((try qsaSelectTopBlocks(s, fused, bounds, k)) == null);
    const bias = try qsaTieBiasForTest(s, nb);
    defer _ = mlx.mlx_array_free(bias);
    const vis = mlx.mlx_array{ .ctx = null };
    const ids_a = try qsaSelectComposedOps(s, fused, vis, bias, rows, nb, k, k, true);
    defer _ = mlx.mlx_array_free(ids_a);
    try testing.expect(try qsaArraysAllEqual(ids_k, ids_a, s));
}

test "qsa score fused: no bank is built under the fused arm" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var xfm = testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.allocator = testing.allocator;
    xfm.arch_state.qwen4.qsa_score_bank_builds = 0;
    var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qwen4_qsa_state.qsaAccelSlot(.{ .end_rows = test_request_end, .reserve_rows = 256 }) };
    defer ssmFreeQsaState(&entry);
    entry.qsa_ratio = 4;
    var prng = std.Random.DefaultPrng.init(0xBA11);
    const hd: c_int = 128;
    const nb: c_int = 32;
    const pooled = try attn256RandBf16(prng.random(), &[_]c_int{ 1, nb, hd }, s);
    defer _ = mlx.mlx_array_free(pooled);
    try qwen4_qsa_state.qsaAppendPooled(&xfm, &entry, pooled, 0);
    const saved_fused = qsa_score_fused_override;
    const saved_simd_trial = qsa_score_simd_trial;
    var matrix = @import("sushi_exl3").device.forceMatrix(false);
    defer {
        qsa_score_fused_override = saved_fused;
        qsa_score_simd_trial = saved_simd_trial;
        matrix.end();
    }
    qsa_score_fused_override = false;
    _ = try qwen4_qsa_state.qsaScoreOperand(&xfm, &entry, 1, nb, hd, false);
    const qa = qwen4_qsa_state.qsaAccel(&entry);
    try testing.expect(qa.score_bank.ctx != null);
    if (qa.score_bank.ctx != null) _ = mlx.mlx_array_free(qa.score_bank);
    qa.score_bank = .{ .ctx = null };
    qa.score_buf.deinit();
    qa.score_buf = .none;
    qa.score_blocks = 0;

    // Non-NAX SIMD fused arm: no FP32 score_bank is built.
    qsa_score_fused_override = true;
    try qsaScoreFusedArm(mlx.gpuStream());
    if (qsaScoreFusedActive()) {
        _ = try qwen4_qsa_state.qsaScoreOperand(&xfm, &entry, 1, nb, hd, true);
        try testing.expect(qwen4_qsa_state.qsaAccelConst(&entry).score_bank.ctx == null);
    }

    // Native arm (NAX on G17+, SIMD otherwise): no FP32 score_bank is built.
    matrix.end();
    matrix = @import("sushi_exl3").device.forceMatrix(null);
    try qsaScoreFusedArm(mlx.gpuStream());
    if (qsaScoreFusedActive()) {
        _ = try qwen4_qsa_state.qsaScoreOperand(&xfm, &entry, 1, nb, hd, true);
        try testing.expect(qwen4_qsa_state.qsaAccelConst(&entry).score_bank.ctx == null);
    }
}

test "qsa score fused: dump hook writes a parseable line" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    // A process whose GLM teacher capture ran has MLX's TF32 off for good: the fused kernel declines there.
    if (!qsaScoreTf32Enabled()) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    var file_buf: [1024]u8 = undefined;
    const path = try std.fmt.bufPrint(&file_buf, "{s}/qsa-blocks.txt", .{path_buf[0..root_len]});
    qsa_dump_blocks_path_override = path;
    defer qsa_dump_blocks_path_override = null;
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    qsa_score_fused_override = true;
    defer qsa_score_fused_override = null;
    var prng = std.Random.DefaultPrng.init(0xD00B);
    const rnd = prng.random();
    const nb: c_int = 64;
    const rows: c_int = 2;
    const k: c_int = 8;
    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, rows, 128 }, s);
    defer _ = mlx.mlx_array_free(q);
    const pooled = try attn256RandBf16(rnd, &[_]c_int{ 1, nb, 128 }, s);
    defer _ = mlx.mlx_array_free(pooled);
    try mlx.check(mlx.mlx_array_eval(pooled));
    const fused = (try qsaScoreFused(s, q, pooled)) orelse return error.ScoreKernelDeclined;
    defer _ = mlx.mlx_array_free(fused);
    const bounds_host = try ta.alloc(i32, @intCast(rows));
    defer ta.free(bounds_host);
    qsaVisibleBoundsHost(bounds_host, nb * 4, rows, nb, 4, true);
    const bounds = mlx.mlx_array_new_data(bounds_host.ptr, &[_]c_int{rows}, 1, .int32);
    defer _ = mlx.mlx_array_free(bounds);
    const ids = (try qsaSelectTopBlocks(s, fused, bounds, k)) orelse return error.SelectKernelDeclined;
    defer _ = mlx.mlx_array_free(ids);
    qsaDumpQsaBlocks(3, 12, rows, k, ids);
    const body = try tmp.dir.readFileAlloc(std.testing.io, "qsa-blocks.txt", ta, .limited(1 << 20));
    defer ta.free(body);
    try testing.expect(std.mem.startsWith(u8, body, "layer=3 row0=12 rows=2 kb=8\n"));
    try testing.expect(std.mem.indexOfScalar(u8, body, ' ') != null);
}

test "qsa select tg policy: a pure function of rows" {
    try testing.expectEqual(@as(c_int, 256), qsaSelectTgFor(4096));
    try testing.expectEqual(@as(c_int, 256), qsaSelectTgFor(1024));
    try testing.expectEqual(@as(c_int, 256), qsaSelectTgFor(256));
    try testing.expectEqual(@as(c_int, 512), qsaSelectTgFor(255));
    try testing.expectEqual(@as(c_int, 512), qsaSelectTgFor(64));
    try testing.expectEqual(@as(c_int, 1024), qsaSelectTgFor(63));
    try testing.expectEqual(@as(c_int, 1024), qsaSelectTgFor(16));
    try testing.expectEqual(@as(c_int, 1024), qsaSelectTgFor(1));
}

test "qsa select sheet width: a long-context NAX sheet widens to 512 threads" {
    // Compact mode and the 512-thread long-context width require both NAX and nb >= the floor.
    try testing.expectEqual(@as(c_int, 0), qsaSelectCompactFor(256, QSA_SELECT_COMPACT_MIN_NB - 1, true));
    try testing.expectEqual(@as(c_int, 1), qsaSelectCompactFor(256, QSA_SELECT_COMPACT_MIN_NB, true));
    try testing.expectEqual(@as(c_int, 0), qsaSelectCompactFor(256, QSA_SELECT_COMPACT_MIN_NB, false));
    // Decode widths (8-bit digits) keep the split kernels' own slices.
    try testing.expectEqual(@as(c_int, 0), qsaSelectCompactFor(8, 65536, true));
    try testing.expectEqual(@as(c_int, 256), qsaSelectTgForSheet(256, QSA_SELECT_COMPACT_MIN_NB - 1, true));
    try testing.expectEqual(@as(c_int, 512), qsaSelectTgForSheet(256, QSA_SELECT_COMPACT_MIN_NB, true));
    try testing.expectEqual(@as(c_int, 512), qsaSelectTgForSheet(512, QSA_SELECT_COMPACT_MIN_NB, true));
    try testing.expectEqual(@as(c_int, 512), qsaSelectTgForSheet(64, QSA_SELECT_COMPACT_MIN_NB, true));
    // Rows outside 64..1023 keep the row-count policy.
    try testing.expectEqual(@as(c_int, 256), qsaSelectTgForSheet(1024, QSA_SELECT_COMPACT_MIN_NB, true));
    try testing.expectEqual(@as(c_int, 256), qsaSelectTgForSheet(256, QSA_SELECT_COMPACT_MIN_NB, false));
    // Pre-warm invariant: makeSelectAhead warms rows=64 -> (tg=512, digits=11), covering widened long-context sheets.
    try testing.expectEqual(qsaSelectTgFor(64), qsaSelectTgForSheet(256, QSA_SELECT_COMPACT_MIN_NB, true));
    try testing.expectEqual(qsaSelectDigitBits(64), qsaSelectDigitBits(256));
}

fn qsaScoreHostRefF32(
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    pooled: mlx.mlx_array,
) ![]f32 {
    const qs = mlx.getShape(q);
    const ps = mlx.getShape(pooled);
    const nh: usize = @intCast(qs[1]);
    const rows: usize = @intCast(qs[2]);
    const kdim: usize = @intCast(qs[3]);
    const nb: usize = @intCast(ps[1]);
    const qf = try qwen4ReadF32(allocator, q, s);
    defer allocator.free(qf);
    const pf = try qwen4ReadF32(allocator, pooled, s);
    defer allocator.free(pf);
    const out = try allocator.alloc(f32, rows * nb);
    for (0..rows) |r| {
        for (0..nb) |b| {
            const p_row = pf[b * kdim ..][0..kdim];
            var acc: f32 = 0.0;
            for (0..nh) |h| {
                const q_row = qf[(h * rows + r) * kdim ..][0..kdim];
                var dot: f32 = 0.0;
                for (0..kdim) |d| dot += q_row[d] * p_row[d];
                if (dot > 0.0) acc += dot;
            }
            out[r * nb + b] = acc;
        }
    }
    return out;
}

test "qsa score narrow: S=1..4 decode routes off the wide NAX tile with parity at HD=128|256" {
    // Pure routing policy (qwen4_moe idx_hd=128 and qwen4_exp idx_hd=256 share this gate).
    try testing.expect(!qsaScoreNaxNarrowServes(0));
    try testing.expect(!qsaScoreNaxNarrowServes(5));
    try testing.expect(!qsaScoreNaxNarrowServes(16));
    const saved_en = qsa_score_nax_narrow_override;
    defer qsa_score_nax_narrow_override = saved_en;
    qsa_score_nax_narrow_override = false;
    try testing.expect(!qsaScoreNaxNarrowServes(1));
    try testing.expect(!qsaScoreNaxNarrowServes(4));
    qsa_score_nax_narrow_override = true;
    for ([_]c_int{ 1, 2, 3, 4 }) |r| try testing.expect(qsaScoreNaxNarrowServes(r));
    try testing.expect(!qsaScoreNaxNarrowServes(8));
    // Per-side verdict isolation: MLX side (0) and Cooler engine side (1) latch independently and reset together.
    qsa_score_nax_narrow_override = null;
    qsaScoreFusedProbeReset();
    defer qsaScoreFusedProbeReset();
    qsa_score_nax_narrow_trial.set(0, false);
    try testing.expect(!qsa_score_nax_narrow_trial.kept(0));
    try testing.expect(!qsa_score_nax_narrow_trial.tried(1));
    qsa_score_nax_narrow_trial.set(1, true);
    try testing.expect(qsa_score_nax_narrow_trial.kept(1) and !qsa_score_nax_narrow_trial.kept(0));
    qsaScoreFusedProbeReset();
    try testing.expect(!qsa_score_nax_narrow_trial.tried(0) and !qsa_score_nax_narrow_trial.tried(1));
    qsa_score_nax_narrow_override = true;

    try mlx.requireGpu();
    if (!qsaScoreTf32Enabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const saved_override = qsa_score_fused_override;
    const saved_arm = qsa_score_simd_arm_override;
    const saved_nax_kernel = qsa_score_kernel_cached;
    defer {
        qsa_score_fused_override = saved_override;
        qsa_score_simd_arm_override = saved_arm;
        qsa_score_kernel_cached = saved_nax_kernel;
    }
    qsa_score_fused_override = true;
    qsa_score_simd_arm_override = null;

    var prng = std.Random.DefaultPrng.init(0x9A7E_0165);
    const rnd = prng.random();
    const tol: f32 = 1e-4;
    for ([_]c_int{ 128, 256 }) |hd| {
        const pool = try attn256RandBf16(rnd, &[_]c_int{ 1, 131, hd }, s);
        defer _ = mlx.mlx_array_free(pool);
        try mlx.check(mlx.mlx_array_eval(pool));
        const builds_before = qsaScoreKernelBuilds();
        for ([_]c_int{ 1, 2, 3, 4 }) |rows| {
            const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, rows, hd }, s);
            defer _ = mlx.mlx_array_free(q);
            // Narrow dispatch must equal the pure-SIMD warp arm bit-exactly (same kernel, same cfg key)...
            const narrow = try qsaScoreFusedDispatch(s, q, pool);
            defer _ = mlx.mlx_array_free(narrow);
            const warp = try qsaScoreSimdDispatchWithArm(s, q, pool, .warp);
            defer _ = mlx.mlx_array_free(warp);
            try mlx.check(mlx.mlx_array_eval(narrow));
            try mlx.check(mlx.mlx_array_eval(warp));
            try testing.expect(qsaProbeBitEqual(s, narrow, warp));
            // ...and stay within the SIMD probe tolerance of the composed tf32 reference sheet.
            const k32t = try qsaScoreK32tFromPooled(s, pool);
            defer _ = mlx.mlx_array_free(k32t);
            const composed = try qsaScoreSheetComposed(s, q, k32t);
            defer _ = mlx.mlx_array_free(composed);
            try mlx.check(mlx.mlx_array_eval(composed));
            const diff = qsaProbeMaxAbsDiff(s, narrow, composed) orelse return error.ProbeFailed;
            try testing.expect(diff <= tol);
        }
        // Routing S=1..4 through the narrow arm never builds the wide NAX score kernel.
        try testing.expectEqual(builds_before, qsaScoreKernelBuilds());
    }
}

test "qsa score simd: arm policy, probe pass, and mismatch latch under forceMatrix(false)" {
    try testing.expectEqual(QsaScoreSimdArm.warp, qsaScoreSimdArmFor(1));
    try testing.expectEqual(QsaScoreSimdArm.warp, qsaScoreSimdArmFor(4));
    try testing.expectEqual(QsaScoreSimdArm.warp, qsaScoreSimdArmFor(8));
    try testing.expectEqual(QsaScoreSimdArm.warp, qsaScoreSimdArmFor(15));
    try testing.expectEqual(QsaScoreSimdArm.tiled, qsaScoreSimdArmFor(16));
    try testing.expectEqual(QsaScoreSimdArm.tiled, qsaScoreSimdArmFor(64));
    try testing.expectEqual(QsaScoreSimdArm.tiled, qsaScoreSimdArmFor(257));
    try testing.expectEqual(QsaScoreSimdArm.tiled, qsaScoreSimdArmFor(512));

    try mlx.requireGpu();
    if (!qsaScoreTf32Enabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;

    const saved_override = qsa_score_fused_override;
    const saved_flip = qsa_score_probe_flip_override;
    const saved_nax_trial = qsa_score_nax_trial;
    const saved_simd_trial = qsa_score_simd_trial;
    const saved_nax_kernel = qsa_score_kernel_cached;
    const no_nax = @import("sushi_exl3").device.forceMatrix(false);
    defer {
        no_nax.end();
        qsa_score_fused_override = saved_override;
        qsa_score_probe_flip_override = saved_flip;
        qsa_score_nax_trial = saved_nax_trial;
        qsa_score_simd_trial = saved_simd_trial;
        qsa_score_kernel_cached = saved_nax_kernel;
    }

    // Fresh non-NAX probe succeeds without ever building the NAX kernel, and activates HD=128 & HD=256.
    qsa_score_kernel_cached = null;
    const nax_builds0 = qsaScoreKernelBuilds();
    qsa_score_fused_override = true;
    qsa_score_probe_flip_override = false;
    qsa_score_simd_trial.reset();
    try qsaScoreFusedArm(s);
    try testing.expect(!qsaScoreFusedProbeFailed());
    try testing.expect(qsaScoreFusedActive());
    try testing.expect(qsaScoreFusedActiveFor(1, 4, 128));
    try testing.expect(qsaScoreFusedActiveFor(1, 4, 256));
    try testing.expect(!qsaScoreKernelBuilt());
    try testing.expectEqual(nax_builds0, qsaScoreKernelBuilds());
    try testing.expect(qsaScoreSimdKernelBuilt());

    var cfg128 = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    cfg128.num_hidden_layers = 48;
    cfg128.full_attention_interval = 4;
    cfg128.indexer_budget = 2048;
    cfg128.indexer_n_heads = 4;
    cfg128.indexer_head_dim = 128;
    cfg128.indexer_compress_ratio = 4;
    try testing.expectEqual(@as(u64, 0), cfg128.qsaScoreBankBytesPerToken());

    var cfg256 = cfg128;
    cfg256.model_type = "qwen4_moe";
    cfg256.indexer_head_dim = 256;
    try testing.expectEqual(@as(u64, 0), cfg256.qsaScoreBankBytesPerToken());

    // Probe mismatch latches declined on the SIMD side while leaving the NAX verdict untouched.
    qsa_score_probe_flip_override = true;
    qsa_score_simd_trial.reset();
    try qsaScoreFusedArm(s);
    try testing.expect(qsaScoreFusedProbeFailed());
    try testing.expect(!qsaScoreFusedActive());
    var prng = std.Random.DefaultPrng.init(0x511D);
    const q = try attn256RandBf16(prng.random(), &[_]c_int{ 1, 4, 4, 128 }, s);
    defer _ = mlx.mlx_array_free(q);
    const pooled = try attn256RandBf16(prng.random(), &[_]c_int{ 1, 64, 128 }, s);
    defer _ = mlx.mlx_array_free(pooled);
    try mlx.check(mlx.mlx_array_eval(pooled));
    try testing.expect((try qsaScoreFused(s, q, pooled)) == null);
    try testing.expectEqual(saved_nax_trial, qsa_score_nax_trial);
}

test "qsa score simd: FP32 parity vs host reference and composed across HD=128|256, S=1..512, nb=1..4096" {
    try mlx.requireGpu();
    if (!qsaScoreTf32Enabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const ta = testing.allocator;

    const saved_override = qsa_score_fused_override;
    const saved_arm = qsa_score_simd_arm_override;
    const saved_simd_trial = qsa_score_simd_trial;
    const no_nax = @import("sushi_exl3").device.forceMatrix(false);
    defer {
        no_nax.end();
        qsa_score_fused_override = saved_override;
        qsa_score_simd_arm_override = saved_arm;
        qsa_score_simd_trial = saved_simd_trial;
    }
    qsa_score_fused_override = true;
    qsa_score_simd_arm_override = null;

    var prng = std.Random.DefaultPrng.init(0x51CD_3C01);
    const rnd = prng.random();
    const tol: f32 = 1e-4;

    const Case = struct { rows: c_int, nb: c_int, check_host: bool };
    const cases = [_]Case{
        // Decode & verify widths (warp arm: S = 1, 4, 8, 15) + short/odd/tile-boundary nb.
        .{ .rows = 1, .nb = 1, .check_host = true },
        .{ .rows = 1, .nb = 17, .check_host = true },
        .{ .rows = 4, .nb = 64, .check_host = true },
        .{ .rows = 8, .nb = 513, .check_host = true },
        .{ .rows = 15, .nb = 1024, .check_host = false },
        // Prefill widths (tiled arm: S = 16, 64, 257, 512) + odd/non-multiple/long nb.
        .{ .rows = 16, .nb = 1, .check_host = true },
        .{ .rows = 16, .nb = 17, .check_host = true },
        .{ .rows = 64, .nb = 64, .check_host = true },
        .{ .rows = 64, .nb = 513, .check_host = false },
        .{ .rows = 257, .nb = 1024, .check_host = false },
        .{ .rows = 512, .nb = 4096, .check_host = false },
    };

    for ([_]c_int{ 128, 256 }) |hd| {
        // Reuse one large pooled buffer sliced down to each nb (exercises capacity-buffer slicing nb < cap too).
        const max_nb: c_int = 4096;
        const pool_full = try attn256RandBf16(rnd, &[_]c_int{ 1, max_nb, hd }, s);
        defer _ = mlx.mlx_array_free(pool_full);
        try mlx.check(mlx.mlx_array_eval(pool_full));

        const strides3 = [_]c_int{ 1, 1, 1 };
        for (cases) |c| {
            var pooled = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pooled);
            try mlx.check(mlx.mlx_slice(&pooled, pool_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, c.nb, hd }, 3, &strides3, 3, s));

            const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, c.rows, hd }, s);
            defer _ = mlx.mlx_array_free(q);

            const got = (try qsaScoreFused(s, q, pooled)) orelse return error.ScoreKernelDeclined;
            defer _ = mlx.mlx_array_free(got);
            const k32t = try qsaScoreK32tFromPooled(s, pooled);
            defer _ = mlx.mlx_array_free(k32t);
            const composed = try qsaScoreSheetComposed(s, q, k32t);
            defer _ = mlx.mlx_array_free(composed);

            try mlx.check(mlx.mlx_array_eval(got));
            try mlx.check(mlx.mlx_array_eval(composed));
            try testing.expect(qsaProbeAllFinite(s, got));
            const max_diff = qsaProbeMaxAbsDiff(s, got, composed) orelse return error.ProbeFailed;
            try testing.expect(max_diff <= tol);

            if (c.check_host) {
                const host_ref = try qsaScoreHostRefF32(ta, s, q, pooled);
                defer ta.free(host_ref);
                const got_f = try qwen4ReadF32(ta, got, s);
                defer ta.free(got_f);
                try testing.expectEqual(host_ref.len, got_f.len);
                for (host_ref, got_f) |r_v, g_v| {
                    try testing.expect(std.math.isFinite(g_v));
                    try testing.expect(@abs(r_v - g_v) <= tol);
                }
            }
        }

        // Sliced Q along axis-2 (non-contiguous parent head stride) must match composed.
        const q_parent = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, 80, hd }, s);
        defer _ = mlx.mlx_array_free(q_parent);
        var q_slice = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_slice);
        try mlx.check(mlx.mlx_slice(&q_slice, q_parent, &[_]c_int{ 0, 0, 17, 0 }, 4, &[_]c_int{ 1, 4, 52, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        var pool_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pool_sl);
        try mlx.check(mlx.mlx_slice(&pool_sl, pool_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 131, hd }, 3, &strides3, 3, s));
        const got_sl = (try qsaScoreFused(s, q_slice, pool_sl)) orelse return error.ScoreKernelDeclined;
        defer _ = mlx.mlx_array_free(got_sl);
        const k32t_sl = try qsaScoreK32tFromPooled(s, pool_sl);
        defer _ = mlx.mlx_array_free(k32t_sl);
        const comp_sl = try qsaScoreSheetComposed(s, q_slice, k32t_sl);
        defer _ = mlx.mlx_array_free(comp_sl);
        try mlx.check(mlx.mlx_array_eval(got_sl));
        try mlx.check(mlx.mlx_array_eval(comp_sl));
        const sl_diff = qsaProbeMaxAbsDiff(s, got_sl, comp_sl) orelse return error.ProbeFailed;
        try testing.expect(sl_diff <= tol);

        // Arbitrary n_idx (NHVAL != 4) on both warp and tiled arms.
        var pool_nh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pool_nh);
        try mlx.check(mlx.mlx_slice(&pool_nh, pool_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 73, hd }, 3, &strides3, 3, s));
        const k32t_nh = try qsaScoreK32tFromPooled(s, pool_nh);
        defer _ = mlx.mlx_array_free(k32t_nh);
        for ([_]c_int{ 2, 6, 8 }) |nh| {
            for ([_]struct { rows: c_int, arm: QsaScoreSimdArm }{
                .{ .rows = 5, .arm = .warp },
                .{ .rows = 35, .arm = .tiled },
            }) |arm_case| {
                const q_nh = try attn256RandBf16(rnd, &[_]c_int{ 1, nh, arm_case.rows, hd }, s);
                defer _ = mlx.mlx_array_free(q_nh);
                const got_nh = try qsaScoreSimdDispatchWithArm(s, q_nh, pool_nh, arm_case.arm);
                defer _ = mlx.mlx_array_free(got_nh);
                const comp_nh = try qsaScoreSheetComposed(s, q_nh, k32t_nh);
                defer _ = mlx.mlx_array_free(comp_nh);
                try mlx.check(mlx.mlx_array_eval(got_nh));
                try mlx.check(mlx.mlx_array_eval(comp_nh));
                try testing.expect(qsaProbeAllFinite(s, got_nh));
                const d_nh = qsaProbeMaxAbsDiff(s, got_nh, comp_nh) orelse return error.ProbeFailed;
                try testing.expect(d_nh <= tol);
            }
        }
    }
}

test "qsa score simd: causal top-k block ids match composed for HD=128 and HD=256" {
    try mlx.requireGpu();
    if (!qsaScoreTf32Enabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const ta = testing.allocator;

    const saved_override = qsa_score_fused_override;
    const saved_simd_trial = qsa_score_simd_trial;
    const no_nax = @import("sushi_exl3").device.forceMatrix(false);
    defer {
        no_nax.end();
        qsa_score_fused_override = saved_override;
        qsa_score_simd_trial = saved_simd_trial;
    }
    qsa_score_fused_override = true;

    var prng = std.Random.DefaultPrng.init(0xCA05_3C02);
    const rnd = prng.random();
    const nb: c_int = 769;
    const k: c_int = 256;
    const ratio: c_int = 4;

    for ([_]c_int{ 128, 256 }) |hd| {
        const pooled = try attn256RandBf16(rnd, &[_]c_int{ 1, nb, hd }, s);
        defer _ = mlx.mlx_array_free(pooled);
        try mlx.check(mlx.mlx_array_eval(pooled));
        const k32t = try qsaScoreK32tFromPooled(s, pooled);
        defer _ = mlx.mlx_array_free(k32t);

        for ([_]c_int{ 4, 64 }) |rows| {
            const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, rows, hd }, s);
            defer _ = mlx.mlx_array_free(q);
            const composed = try qsaScoreSheetComposed(s, q, k32t);
            defer _ = mlx.mlx_array_free(composed);
            const fused = (try qsaScoreFused(s, q, pooled)) orelse return error.ScoreKernelDeclined;
            defer _ = mlx.mlx_array_free(fused);

            for ([_]c_int{ 0, 1020, nb * ratio }) |row0| {
                const all_vis = qsaAllBlocksVisible(row0, nb, ratio);
                const bounds_host = try ta.alloc(i32, @intCast(rows));
                defer ta.free(bounds_host);
                qsaVisibleBoundsHost(bounds_host, row0, rows, nb, ratio, all_vis);
                const bounds = mlx.mlx_array_new_data(bounds_host.ptr, &[_]c_int{rows}, 1, .int32);
                defer _ = mlx.mlx_array_free(bounds);
                const ids_c = (try qsaSelectTopBlocks(s, composed, bounds, k)) orelse return error.SelectKernelDeclined;
                defer _ = mlx.mlx_array_free(ids_c);
                const ids_f = (try qsaSelectTopBlocks(s, fused, bounds, k)) orelse return error.SelectKernelDeclined;
                defer _ = mlx.mlx_array_free(ids_f);
                try testing.expect(try qsaArraysAllEqual(ids_c, ids_f, s));
            }
        }
    }
}

test "qsa score simd: Cooler sealed path compiles 0 late pipelines off-NAX" {
    try mlx.requireGpu();
    if (!qsaScoreTf32Enabled()) return error.SkipZigTest;
    const core = @import("../tensor/core.zig");
    const was_eng = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_eng);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const saved_override = qsa_score_fused_override;
    const saved_arm = qsa_score_simd_arm_override;
    const saved_simd_trial = qsa_score_simd_trial;
    const no_nax = @import("sushi_exl3").device.forceMatrix(false);
    defer {
        no_nax.end();
        qsa_score_fused_override = saved_override;
        qsa_score_simd_arm_override = saved_arm;
        qsa_score_simd_trial = saved_simd_trial;
    }
    qsa_score_fused_override = true;
    qsa_score_simd_arm_override = null;
    qsa_score_simd_trial.reset();

    // Load-time arm probes and warms all 4 (arm x idx_hd) PSO specializations before seal.
    try qsaScoreFusedArm(s);
    try testing.expect(qsaScoreFusedActiveFor(1, 4, 128));
    try testing.expect(qsaScoreFusedActiveFor(1, 4, 256));

    var prng = std.Random.DefaultPrng.init(0xC001_3C03);
    const rnd = prng.random();
    const nb: c_int = 257;
    const pool128 = try attn256RandBf16(rnd, &[_]c_int{ 1, nb, 128 }, s);
    defer _ = mlx.mlx_array_free(pool128);
    const pool256 = try attn256RandBf16(rnd, &[_]c_int{ 1, nb, 256 }, s);
    defer _ = mlx.mlx_array_free(pool256);
    try mlx.check(mlx.mlx_array_eval(pool128));
    try mlx.check(mlx.mlx_array_eval(pool256));

    const widths = [_]c_int{ 1, 4, 8, 15, 16, 64, 257 };
    var qs128: [widths.len]mlx.mlx_array = undefined;
    var qs256: [widths.len]mlx.mlx_array = undefined;
    var built: usize = 0;
    defer for (0..built) |i| {
        _ = mlx.mlx_array_free(qs128[i]);
        _ = mlx.mlx_array_free(qs256[i]);
    };
    for (widths, 0..) |w, i| {
        qs128[i] = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, w, 128 }, s);
        errdefer _ = mlx.mlx_array_free(qs128[i]);
        qs256[i] = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, w, 256 }, s);
        built += 1;
    }

    const was_sealed = core.sealed;
    core.sealed = true;
    defer {
        core.sealed = was_sealed;
        mlx.engine.late_names.clear();
    }
    const late0 = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();

    for (0..widths.len) |i| {
        const out128 = (try qsaScoreFused(s, qs128[i], pool128)) orelse return error.ScoreKernelDeclined;
        defer _ = mlx.mlx_array_free(out128);
        try mlx.check(mlx.mlx_array_eval(out128));
        const out256 = (try qsaScoreFused(s, qs256[i], pool256)) orelse return error.ScoreKernelDeclined;
        defer _ = mlx.mlx_array_free(out256);
        try mlx.check(mlx.mlx_array_eval(out256));
    }
    try testing.expectEqual(late0, mlx.engine.latePipelines());
}

test "qsa score kernel: BN=64 slab and vectorized I/O are bit-identical across unaligned nb, KDIM 128|256, and both layouts" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaScoreTf32Enabled()) return error.SkipZigTest;
    const saved_fused = qsa_score_fused_override;
    const saved_layout = qsa_score_layout_override;
    defer {
        qsa_score_fused_override = saved_fused;
        qsa_score_layout_override = saved_layout;
    }
    qsa_score_fused_override = true;

    var prng = std.Random.DefaultPrng.init(0xB464_F104);
    const rnd = prng.random();
    const nbs = [_]c_int{ 1, 2, 3, 4, 5, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 131 };
    const rowss = [_]c_int{ 3, 19 };
    const layouts = [_]QsaScoreLayout{ .base, .h4 };
    const strides3 = [_]c_int{ 1, 1, 1 };
    const max_nb: c_int = 131;
    const gs = mlx.gpuStream();

    for ([_]c_int{ 128, 256 }) |idx_hd| {
        const pool_full = try attn256RandBf16(rnd, &[_]c_int{ 1, max_nb, idx_hd }, gs);
        defer _ = mlx.mlx_array_free(pool_full);
        try mlx.check(mlx.mlx_array_eval(pool_full));
        const k32t_full = try qsaScoreK32tFromPooled(gs, pool_full);
        defer _ = mlx.mlx_array_free(k32t_full);

        for (rowss) |rows| {
            const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, rows, idx_hd }, gs);
            defer _ = mlx.mlx_array_free(q);
            try mlx.check(mlx.mlx_array_eval(q));
            // Compute the NAX-backed composed reference once at full width (131) so slicing [0..nb]
            // stays on MLX's NAX matmul path even for tiny nb < 8 where standalone matmul uses gemv.
            const want_full = try qsaScoreSheetComposed(gs, q, k32t_full);
            defer _ = mlx.mlx_array_free(want_full);
            try mlx.check(mlx.mlx_array_eval(want_full));

            for (nbs) |nb| {
                var pooled = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(pooled);
                try mlx.check(mlx.mlx_slice(&pooled, pool_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, nb, idx_hd }, 3, &strides3, 3, gs));
                var want = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(want);
                try mlx.check(mlx.mlx_slice(&want, want_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, rows, nb }, 3, &strides3, 3, gs));
                try mlx.check(mlx.mlx_array_eval(want));

                for (layouts) |layout| {
                    qsa_score_layout_override = layout;
                    const got = (try qsaScoreFused(gs, q, pooled)) orelse return error.ScoreKernelDeclined;
                    defer _ = mlx.mlx_array_free(got);
                    try mlx.check(mlx.mlx_array_eval(got));
                    try testing.expect(qsaProbeBitEqual(gs, got, want));
                }
            }

            // Read host f32 copies on the MLX stream before entering Cooler scope.
            const q_f32 = try qwen4ReadF32(testing.allocator, q, gs);
            defer testing.allocator.free(q_f32);
            const p_f32 = try qwen4ReadF32(testing.allocator, pool_full, gs);
            defer testing.allocator.free(p_f32);
            const w_f32 = try qwen4ReadF32(testing.allocator, want_full, gs);
            defer testing.allocator.free(w_f32);

            // Also verify Cooler `sushi.metallib` path matches the exact same bits on boundary/unaligned nb.
            const was_eng = mlx.engine.enabled;
            mlx.engine.enabled = true;
            defer test_support.restoreEngine(was_eng);
            const es = mlx.engine.stream();
            const scope = mlx.engine.enter(es);
            defer scope.end();

            const mk = mlx.engine.makers(true);
            defer mk.end();
            const q_e_f32 = try mlx.newData(q_f32.ptr, &[_]c_int{ 1, 4, rows, idx_hd }, .float32);
            defer _ = mlx.mlx_array_free(q_e_f32);
            var q_e = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_e);
            try mlx.check(mlx.mlx_astype(&q_e, q_e_f32, .bfloat16, es));
            const p_e_f32 = try mlx.newData(p_f32.ptr, &[_]c_int{ 1, max_nb, idx_hd }, .float32);
            defer _ = mlx.mlx_array_free(p_e_f32);
            var p_e_full = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(p_e_full);
            try mlx.check(mlx.mlx_astype(&p_e_full, p_e_f32, .bfloat16, es));
            try mlx.check(mlx.mlx_array_eval(q_e));
            try mlx.check(mlx.mlx_array_eval(p_e_full));

            for ([_]c_int{ 1, 3, 15, 63, 64, 65, 127, 128, 129 }) |nb| {
                var p_e = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(p_e);
                try mlx.check(mlx.mlx_slice(&p_e, p_e_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, nb, idx_hd }, 3, &strides3, 3, es));
                for (layouts) |layout| {
                    qsa_score_layout_override = layout;
                    const got_e = (try qsaScoreFused(es, q_e, p_e)) orelse return error.ScoreKernelDeclined;
                    defer _ = mlx.mlx_array_free(got_e);
                    const got_f32 = try qwen4ReadF32(testing.allocator, got_e, es);
                    defer testing.allocator.free(got_f32);
                    const nbu: usize = @intCast(nb);
                    const max_nbu: usize = @intCast(max_nb);
                    for (0..@intCast(rows)) |r| {
                        for (0..nbu) |c_idx| {
                            const g_bits: u32 = @bitCast(got_f32[r * nbu + c_idx]);
                            const w_bits: u32 = @bitCast(w_f32[r * max_nbu + c_idx]);
                            try testing.expectEqual(w_bits, g_bits);
                        }
                    }
                }
            }
        }
    }
}

test "qsa select kernel: float4 walks and popcount compaction are bit-exact across unaligned nb, n_vis tails, ties at chunk boundaries, and merge path" {
    try mlx.requireGpu();
    const ta = testing.allocator;
    const saved_split = qsa_select_split_override;
    const saved_digits = qsa_select_digits_override;
    defer {
        qsa_select_split_override = saved_split;
        qsa_select_digits_override = saved_digits;
    }

    var prng = std.Random.DefaultPrng.init(0xF104_71E5);
    const rnd = prng.random();

    // 1. Unaligned nb (nb % 4 != 0, including small nb < 16 and slab-boundary nb) with rows
    //    starting at every offset mod 4, unaligned n_vis tails, and dense ties straddling float4
    //    and thread boundaries (including -0.0 == +0.0).
    const cases = [_]struct { nb: c_int, rows: c_int, k: c_int }{
        .{ .nb = 9, .rows = 7, .k = 5 },
        .{ .nb = 10, .rows = 5, .k = 4 },
        .{ .nb = 11, .rows = 7, .k = 6 },
        .{ .nb = 13, .rows = 7, .k = 5 },
        .{ .nb = 15, .rows = 5, .k = 7 },
        .{ .nb = 63, .rows = 7, .k = 19 },
        .{ .nb = 65, .rows = 7, .k = 21 },
        .{ .nb = 127, .rows = 5, .k = 33 },
        .{ .nb = 129, .rows = 7, .k = 35 },
        .{ .nb = 1031, .rows = 5, .k = 67 },
    };

    const Prepared = struct { buf: []f32, bounds: []i32, want: []i32 };
    var prep: [cases.len]Prepared = undefined;
    var prep_made: usize = 0;
    defer for (prep[0..prep_made]) |p| {
        ta.free(p.buf);
        ta.free(p.bounds);
        ta.free(p.want);
    };

    for (cases, 0..) |c, ci| {
        const nbu: usize = @intCast(c.nb);
        const rowsu: usize = @intCast(c.rows);
        const buf = try ta.alloc(f32, rowsu * nbu);
        errdefer ta.free(buf);
        const bounds_host = try ta.alloc(i32, rowsu);
        errdefer ta.free(bounds_host);

        for (0..rowsu) |r| {
            const row = buf[r * nbu ..][0..nbu];
            // Construct ties straddling every 4-element boundary (2,3,4,5 / 6,7,8,9 / ...)
            // plus signed zeros (-0.0 vs +0.0) and a handful of higher winners.
            for (row, 0..) |*v, j| {
                v.* = switch (j % 5) {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 1.5,
                    3 => 1.5,
                    else => @as(f32, @floatFromInt(rnd.uintLessThan(u32, 4))) * 0.5,
                };
            }
            // Force a tie at the K-th cutoff straddling index 3|4 and a later float4 boundary.
            if (nbu >= 8) {
                row[2] = 4.0;
                row[3] = 4.0;
                row[4] = 4.0;
                row[5] = 4.0;
            }
            // Vary visible bounds across all residues mod 4 (including <= k and full nb).
            bounds_host[r] = switch (r % 5) {
                0 => c.nb,
                1 => @max(1, c.nb - 1),
                2 => @max(1, c.nb - 2),
                3 => @min(c.nb, c.k + 3),
                else => @max(0, c.k - 1),
            };
        }

        const want = try qsaExactTopHost(ta, buf, c.rows, c.nb, bounds_host, c.k);
        prep[ci] = .{ .buf = buf, .bounds = bounds_host, .want = want };
        prep_made += 1;
    }

    // 2. NaN + signed-zero + cross-slice tie parity between single (SEL_CONTIG=1) and split/merge (SEL_CONTIG=0).
    const part2_rows: c_int = 5;
    const part2_nb: c_int = 2051; // unaligned nb % 4 == 3
    const part2_k: c_int = 65; // unaligned k % 4 == 1
    const part2_buf = try ta.alloc(f32, @intCast(part2_rows * part2_nb));
    defer ta.free(part2_buf);
    for (part2_buf, 0..) |*v, i| {
        v.* = switch (i % 7) {
            0 => std.math.nan(f32),
            1 => -0.0,
            2 => 0.0,
            3 => 2.5,
            else => @as(f32, @floatFromInt(i % 11)) * 0.25,
        };
    }
    const part2_bounds_host = [_]i32{ part2_nb, part2_nb - 1, part2_nb - 2, part2_nb - 3, 259 };

    // Verify both MLX JIT (`gpuStream`) and Cooler `sushi.metallib` (`engine.stream`).
    for ([_]bool{ false, true }) |use_cooler| {
        const was_eng = mlx.engine.enabled;
        mlx.engine.enabled = use_cooler;
        defer test_support.restoreEngine(was_eng);
        const s = if (use_cooler) mlx.engine.stream() else mlx.gpuStream();
        const scope = if (use_cooler) mlx.engine.enter(s) else null;
        defer if (scope) |sc| sc.end();

        const mk = if (use_cooler) mlx.engine.makers(true) else null;
        defer if (mk) |m| m.end();

        var outs: [cases.len * 4]mlx.mlx_array = undefined;
        var out_meta: [cases.len * 4]struct { ci: usize, is_split: bool } = undefined;
        var n_outs: usize = 0;
        defer for (outs[0..n_outs]) |arr| {
            _ = mlx.mlx_array_free(arr);
        };

        for (cases, 0..) |c, ci| {
            const scores = mlx.mlx_array_new_data(prep[ci].buf.ptr, &[_]c_int{ 1, c.rows, c.nb }, 3, .float32);
            defer _ = mlx.mlx_array_free(scores);
            const bounds = mlx.mlx_array_new_data(prep[ci].bounds.ptr, &[_]c_int{c.rows}, 1, .int32);
            defer _ = mlx.mlx_array_free(bounds);

            for ([_]c_int{ 8, 11 }) |digits| {
                qsa_select_digits_override = digits;
                qsa_select_split_override = false;
                const single = (try qsaSelectTopBlocks(s, scores, bounds, c.k)) orelse return error.SelectKernelDeclined;
                outs[n_outs] = single;
                out_meta[n_outs] = .{ .ci = ci, .is_split = false };
                n_outs += 1;

                // Exercise both slice (SEL_CONTIG=1) and merge (SEL_CONTIG=0) directly on unaligned nb/bounds.
                const split = (try qsaSelectTopBlocksSplit(s, scores, bounds, c.k, c.rows, c.nb)) orelse return error.SelectKernelDeclined;
                outs[n_outs] = split;
                out_meta[n_outs] = .{ .ci = ci, .is_split = true };
                n_outs += 1;
            }
        }

        const ev = mlx.mlx_vector_array_new_data(&outs, n_outs);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        for (out_meta[0..n_outs], outs[0..n_outs]) |m, arr| {
            try qsaExpectMatchesHost(arr, prep[m.ci].want, cases[m.ci].rows, cases[m.ci].k, if (m.is_split) "split slice+merge select" else "single float4 select");
        }

        // 2. NaN + signed-zero + cross-slice tie parity between single (SEL_CONTIG=1) and split/merge (SEL_CONTIG=0).
        {
            const rows: c_int = part2_rows;
            const nb: c_int = part2_nb;
            const k: c_int = part2_k;
            const scores = mlx.mlx_array_new_data(part2_buf.ptr, &[_]c_int{ 1, rows, nb }, 3, .float32);
            defer _ = mlx.mlx_array_free(scores);
            const bounds = mlx.mlx_array_new_data(&part2_bounds_host, &[_]c_int{rows}, 1, .int32);
            defer _ = mlx.mlx_array_free(bounds);

            qsa_select_split_override = false;
            qsa_select_digits_override = 11;
            const single11 = (try qsaSelectTopBlocks(s, scores, bounds, k)) orelse return error.SelectKernelDeclined;
            defer _ = mlx.mlx_array_free(single11);
            qsa_select_digits_override = 8;
            const single8 = (try qsaSelectTopBlocks(s, scores, bounds, k)) orelse return error.SelectKernelDeclined;
            defer _ = mlx.mlx_array_free(single8);
            const split8 = (try qsaSelectTopBlocksSplit(s, scores, bounds, k, rows, nb)) orelse return error.SelectKernelDeclined;
            defer _ = mlx.mlx_array_free(split8);
            try testing.expect(try qsaIdsBitEqual(s, single11, single8));
            try testing.expect(try qsaIdsBitEqual(s, single11, split8));
        }
    }
}

/// A unit test's cache stands for one request whose end lies past every row the test writes: the +25% policy alone
/// sizes its grows (`KVCache.heldRows`).
const test_request_end: usize = 1 << 20;
