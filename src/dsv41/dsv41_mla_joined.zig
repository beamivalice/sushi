//! Joined-row MLA decode helpers and custom Metal kernels for DeepSeek-V4.1:
//! - Zero-copy strided-destination `attnDecodeSpan` (SIMD + NAX, single-split + split-K merge,
//!   unpacked + packed FP4) writing each segment directly into a shared `[og, total_rows, H/og*D]`
//!   (or `[total_rows, H, D]`) buffer via `bindOutDisjoint`, eliminating per-layer `concat` copies
//!   and inter-segment output barriers.
//! - Batched in-place KV window ring writer (`kvRowRingBatchInPlace`) collapsing up to 8 requests'
//!   `kvRowRingInPlace` launches into a single Cooler `launchInPlace` dispatch with full per-ring
//!   CoW/alias/dependency tracking (chunked ceil(n/8) for n>8, so B=32/64 slots stay one booking per
//!   8-ring chunk with full upfront validation).
//!
//! Unpacked split-K NAX joins two to four segments with a common partition
//! into one split and one merge. The indexer still produces per-slot picks.
//! Up to 64 rows share one destination across MS4 chunks and fallback spans.
//!
//! Leaf helper below `dsv41_mla.zig`: imports only `dsv41_kernels.zig`, `dsv41_qat.zig`,
//! `dsv41_scope.zig`, `metal_def.zig`, `nax_gate.zig`, and `mlx.zig`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const kernels = @import("dsv41_kernels.zig");
const nax_gate = @import("../nax_gate.zig");
const metal_def = @import("../metal_def.zig");
const expectError = @import("../test_expect.zig").expectError;

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const dim = sc_mod.dim;
const ci = sc_mod.ci;

const Tmpl = metal_def.Tmpl;
const TDtype = metal_def.TDtype;
const OutSpec = metal_def.OutSpec;
const Def = metal_def.Def;
const Grid = metal_def.Grid;

/// Maximum distinct request window rings written by one `dsv41_kv_row_ring_ip_batch` dispatch.
/// 6 inputs + 8 ring outputs = 14 Metal buffer slots (well below `metal.max_buffer_slots = 31`
/// and `kernel.max_outputs = 12`).
pub const KV_RING_BATCH_MAX: usize = 8;

/// Replaces a unique substring in a comptime Metal source string, failing compilation if the
/// needle moves or matches more than once so span/batch kernels stay bit-identical to upstream.
fn replaceExact(comptime haystack: [:0]const u8, comptime needle: []const u8, comptime replacement: []const u8) [:0]const u8 {
    @setEvalBranchQuota(200_000);
    const idx = std.mem.indexOf(u8, haystack, needle) orelse @compileError("dsv41_mla_joined: needle not found in Metal source");
    if (std.mem.indexOfPos(u8, haystack, idx + needle.len, needle) != null) @compileError("dsv41_mla_joined: needle matched more than once in Metal source");
    return haystack[0..idx] ++ replacement ++ haystack[idx + needle.len ..];
}

// ── strided-destination decode attention kernels ─────────────────────────
// `meta = {p0, total_rows, K, window, cap, nc, ratio, row_off}` (8 int32s):
// `meta[1]` is the destination plane's `total_rows` and `meta[7]` is this segment's starting row
// offset `row_off`, so every segment writes its disjoint `[row_off, row_off + L)` slice directly
// into `[OG, total_rows, H/OG * D]` (or `[total_rows, H, D]` when `OG == 0`).

pub const ATTN_DEC_SPAN_SOURCE: [:0]const u8 = replaceExact(
    kernels.ATTN_DEC_SOURCE,
    "out[dsv41_head_at(i, h, H, meta[1], OG) * D + d] = ov;",
    "out[dsv41_head_at(meta[7] + i, h, H, meta[1], OG) * D + d] = ov;",
);

pub const ATTN_DEC_PACKED_SPAN_SOURCE: [:0]const u8 = replaceExact(
    kernels.ATTN_DEC_PACKED_SOURCE,
    "out[dsv41_head_at(i, h, H, meta[1], OG) * D + d] = ov;",
    "out[dsv41_head_at(meta[7] + i, h, H, meta[1], OG) * D + d] = ov;",
);

pub const ATTN_MERGE_SPAN_SOURCE: [:0]const u8 = replaceExact(
    kernels.ATTN_MERGE_SOURCE,
    "*(device metal::vec<OT, 2>*)(out + dsv41_head_at(i, h, H, meta[1], OG) * D + c0) = metal::vec<OT, 2>(OT(v0), OT(v1));",
    "*(device metal::vec<OT, 2>*)(out + dsv41_head_at(meta[7] + i, h, H, meta[1], OG) * D + c0) = metal::vec<OT, 2>(OT(v0), OT(v1));",
);

// Q and all three partials use the joined row l. Only the pick list is
// indexed by the slot-local row. Each cache is a separate buffer binding.
pub const ATTN_SPLIT_NAX_MS4_SOURCE = blk: {
    const joined = replaceExact(kernels.ATTN_SPLIT_NAX_SOURCE, "const int p0 = meta[0],",
        \\const auto meta = rows + l * 9;
        \\const int stream = meta[7] & 3;
        \\const auto ring = stream == 0 ? ring0 : stream == 1 ? ring1 : stream == 2 ? ring2 : ring3;
        \\const auto comp = stream == 0 ? comp0 : stream == 1 ? comp1 : stream == 2 ? comp2 : comp3;
        \\const auto topk = stream == 0 ? topk0 : stream == 1 ? topk1 : stream == 2 ? topk2 : topk3;
        \\const int p0 = meta[0] - l,
    );
    const picks = replaceExact(joined, "topk[size_t(l) * K + t - nw]", "pick_row[t - nw]");
    // Flatten only the tile loop so the NAX helpers inline and AIR can scalarize
    // the address-taken Q, KV, score, probability and output fragments.
    const tiles = replaceExact(picks, "for (int t0 = t_lo;",
        \\const auto pick_row = topk + size_t(meta[8]) * K;
        \\auto run_tiles = [&]() __attribute__((flatten, always_inline)) {
        \\for (int t0 = t_lo;
    );
    break :blk replaceExact(tiles, "if (sub == 0) {",
        \\};
        \\run_tiles();
        \\if (sub == 0) {
    );
};

pub fn mergeMs4Source(comptime source: [:0]const u8) [:0]const u8 {
    return replaceExact(replaceExact(source, "meta[0] + i", "meta[i * 9]"), "meta[7] + i", "(meta[7] >> 2) + i");
}

pub const ATTN_DEC_NAX_SPAN_SOURCE: [:0]const u8 = replaceExact(
    kernels.ATTN_DEC_NAX_SOURCE,
    "device OT* dst_head = out + dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + cc0;",
    "device OT* dst_head = out + dsv41_head_at(meta[7] + l, head, H, meta[1], OG) * D + d0 + cc0;",
);

pub const ATTN_DEC_NAX_PACKED_SPAN_SOURCE: [:0]const u8 = replaceExact(
    kernels.ATTN_DEC_NAX_PACKED_SOURCE,
    "device OT* dst_head = out + dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + cc0;",
    "device OT* dst_head = out + dsv41_head_at(meta[7] + l, head, H, meta[1], OG) * D + d0 + cc0;",
);

pub const ATTN_DEC_SMAT_SPAN_SOURCE: [:0]const u8 = replaceExact(
    kernels.ATTN_DEC_SMAT_SOURCE,
    "const size_t dst_off = dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + fn;",
    "const size_t dst_off = dsv41_head_at(meta[7] + l, head, H, meta[1], OG) * D + d0 + fn;",
);

pub const ATTN_DEC_SMAT_PACKED_SPAN_SOURCE: [:0]const u8 = replaceExact(
    kernels.ATTN_DEC_SMAT_PACKED_SOURCE,
    "const size_t dst_off = dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + fn;",
    "const size_t dst_off = dsv41_head_at(meta[7] + l, head, H, meta[1], OG) * D + d0 + fn;",
);

/// Maximum `L * K` entries handled by the single-TG bitonic deduplicator (`dsv41_topk_dedup`)
/// and the 2-bit-per-key threadgroup visibility mask (`MASK_CAP` = 4096 keys = 1 KB TG memory).
pub const DEDUP_MAX_KEYS: usize = 4096;
/// Upper bound on compressed store rows `nc` for 12-bit position packing `(uint(c) << 12) | idx`
/// inside `dsv41_topk_dedup` (`(1 << 20) - 1`, guaranteeing packed values never collide with `0xFFFFFFFFu`).
pub const DEDUP_MAX_NC: usize = (1 << 20) - 1;
/// Query-tile size for multi-query KV-sharing NAX span attention (`dsv41_attn_dec_nax[_packed]_span_mq`).
/// With `NSG = D / 32` (`DS = 32, QS = 1, OF = 2`), `QB = 2` keeps register pressure at ~70 regs/thread
/// (zero spilling) while yielding 64 full 512-thread TGs across 64 cores on 8x4 joined verify.
pub const MQ_Q_TILE: usize = 2;

/// Single-threadgroup (`256` threads) deduplicator for a slot's `topk[L, K]` compressed picks
/// (`N = L * K <= 4096`, `nc < 2^20`): for `nc <= 65536` uses a 16 KiB TG bitset + prefix scan
/// (4 barriers for `nc <= 8192`, `2 + 2 * ceil(nc / 8192)` up to 18 barriers at `nc = 65536`),
/// falling back to in-TG bitonic sort of packed `(uint(c) << 12) | idx` for `nc > 65536`;
/// emits sorted unique compressed row ids `u_ids[0..U-1]` (`-1` past `U`), exact per-entry compact
/// remapping `remap[L, K]` (`u in 0..U-1`, or `-1`), and `u_count[0] = U` with zero host sync.
pub const TOPK_DEDUP_SOURCE: [:0]const u8 =
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int N = topk_shape[0] * topk_shape[1];
    \\const int nc = meta[0];
    \\if (N <= 0) {
    \\  if (tid == 0) u_count[0] = 0;
    \\  return;
    \\}
    \\threadgroup uint tg_kv[4096];
    \\threadgroup uint tg_sg_tot[8];
    \\if (nc <= 65536) {
    \\  const int words = (nc > 0) ? ((nc + 31) >> 5) : 0;
    \\  threadgroup metal::atomic_uint* bits = (threadgroup metal::atomic_uint*)tg_kv;
    \\  threadgroup uint* wbase = tg_kv + 2048;
    \\  for (int w = int(tid); w < words; w += 256) {
    \\    metal::atomic_store_explicit(&bits[w], 0u, metal::memory_order_relaxed);
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = int(tid); i < N; i += 256) {
    \\    const int c = topk[i];
    \\    if (c >= 0 && c < nc) {
    \\      metal::atomic_fetch_or_explicit(&bits[c >> 5], 1u << uint(c & 31), metal::memory_order_relaxed);
    \\    } else {
    \\      remap[i] = -1;
    \\    }
    \\    u_ids[i] = -1;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  uint running = 0u;
    \\  for (int base = 0; base < words; base += 256) {
    \\    const int w = base + int(tid);
    \\    const uint mask = (w < words) ? metal::atomic_load_explicit(&bits[w], metal::memory_order_relaxed) : 0u;
    \\    const uint pc = metal::popcount(mask);
    \\    const uint s_incl = metal::simd_prefix_inclusive_sum(pc);
    \\    if (lane == 31) tg_sg_tot[sg] = s_incl;
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    uint sg_off = 0u;
    \\    uint chunk_tot = 0u;
    \\    #pragma clang loop unroll(full)
    \\    for (uint g = 0; g < 8u; ++g) {
    \\      const uint t = tg_sg_tot[g];
    \\      if (g < sg) sg_off += t;
    \\      chunk_tot += t;
    \\    }
    \\    if (w < words) {
    \\      const uint w_off = running + sg_off + s_incl - pc;
    \\      wbase[w] = w_off;
    \\      uint m = mask;
    \\      uint out_u = w_off;
    \\      while (m != 0u) {
    \\        const uint b = metal::ctz(m);
    \\        u_ids[out_u] = (w << 5) | int(b);
    \\        out_u++;
    \\        m &= m - 1u;
    \\      }
    \\    }
    \\    running += chunk_tot;
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\  for (int i = int(tid); i < N; i += 256) {
    \\    const int c = topk[i];
    \\    if (c >= 0 && c < nc) {
    \\      const uint w = uint(c) >> 5;
    \\      const uint b = uint(c) & 31u;
    \\      const uint mask = metal::atomic_load_explicit(&bits[w], metal::memory_order_relaxed);
    \\      const uint below = (b == 0u) ? 0u : (mask & ((1u << b) - 1u));
    \\      remap[i] = int(wbase[w] + metal::popcount(below));
    \\    }
    \\  }
    \\  if (tid == 0) u_count[0] = int(running);
    \\  return;
    \\}
    \\int P = 1;
    \\while (P < N) P <<= 1;
    \\for (int i = int(tid); i < P; i += 256) {
    \\  uint v = 0xFFFFFFFFu;
    \\  if (i < N) {
    \\    const int c = topk[i];
    \\    if (c >= 0 && c < nc) {
    \\      v = (uint(c) << 12) | uint(i);
    \\    } else {
    \\      remap[i] = -1;
    \\    }
    \\    u_ids[i] = -1;
    \\  }
    \\  tg_kv[i] = v;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\for (int k = 2; k <= P; k <<= 1) {
    \\  for (int j = k >> 1; j > 0; j >>= 1) {
    \\    for (int p = int(tid); p < (P >> 1); p += 256) {
    \\      const int i = ((p & ~(j - 1)) << 1) | (p & (j - 1));
    \\      const int ixj = i | j;
    \\      const uint a = tg_kv[i];
    \\      const uint b = tg_kv[ixj];
    \\      const bool asc = ((i & k) == 0);
    \\      if (asc ? (a > b) : (a < b)) {
    \\        tg_kv[i] = b;
    \\        tg_kv[ixj] = a;
    \\      }
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\uint running = 0u;
    \\for (int base = 0; base < N; base += 256) {
    \\  const int i = base + int(tid);
    \\  uint h = 0u;
    \\  if (i < N) {
    \\    const uint kv = tg_kv[i];
    \\    if (kv != 0xFFFFFFFFu) {
    \\      h = (i == 0 || (kv >> 12) != (tg_kv[i - 1] >> 12)) ? 1u : 0u;
    \\    }
    \\  }
    \\  const uint s_incl = metal::simd_prefix_inclusive_sum(h);
    \\  if (lane == 31) tg_sg_tot[sg] = s_incl;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  uint sg_off = 0u;
    \\  uint chunk_tot = 0u;
    \\  #pragma clang loop unroll(full)
    \\  for (uint g = 0; g < 8u; ++g) {
    \\    const uint t = tg_sg_tot[g];
    \\    if (g < sg) sg_off += t;
    \\    chunk_tot += t;
    \\  }
    \\  if (i < N) {
    \\    const uint kv = tg_kv[i];
    \\    if (kv != 0xFFFFFFFFu) {
    \\      const uint u = running + sg_off + s_incl - 1u;
    \\      if (h != 0u) u_ids[u] = int(kv >> 12);
    \\      remap[kv & 0xFFFu] = int(u);
    \\    }
    \\  }
    \\  running += chunk_tot;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\if (tid == 0) u_count[0] = int(running);
;

/// Unpacks only the `u_count[0]` unique FP4 rows listed in `u_ids[0..u_count-1]` into `y[0..u_count-1, :]`
/// (exact bit-identical FP4 arithmetic to `qat_mod.UNPACK_PICKS_SOURCE`); threads for `r >= u_count[0]`
/// exit immediately without touching DRAM.
pub const UNPACK_PICKS_UNIQUE_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint hw = uint(codes_shape[1]);
    \\const uint w = hw * 2u;
    \\const uint per_row = hw / 4u;
    \\const uint u_n = uint(u_count[0]);
    \\const uint i = thread_position_in_grid.x;
    \\const uint r = i / per_row;
    \\if (r >= u_n) {
    \\  if (u_n == 0u && r == 0u) {
    \\    device T* yp = y + (i - r * per_row) * 8u;
    \\    for (uint j = 0; j < 8u; ++j) yp[j] = static_cast<T>(0.0f);
    \\  }
    \\  return;
    \\}
    \\const uint q = i - r * per_row;
    \\const int t = u_ids[r];
    \\const uint src = uint(metal::max(t, 0));
    \\const uint c0 = q * 8u;
    \\const float s = scale_of(uint(scales[src * (w / uint(G)) + c0 / uint(G)]), MODE);
    \\const device uchar* cp = codes + src * hw + q * 4u;
    \\device T* yp = y + r * w + c0;
    \\for (uint j = 0; j < 4u; ++j) {
    \\  const uint byte = uint(cp[j]);
    \\  const float lo = E2M1[byte & 7u] * s, hi = E2M1[(byte >> 4) & 7u] * s;
    \\  yp[2u * j] = static_cast<T>((byte & 8u) ? -lo : lo);
    \\  yp[2u * j + 1u] = static_cast<T>((byte & 128u) ? -hi : hi);
    \\}
;

const ATTN_MQ_APPLY_Q =
    \\      float s[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    \\      sushi_nax_mma<16, 32>(s, kf[0], qt[qi]);
    \\      *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0)) * SP_STRIDE + int(nc0)) = float4(s[0], s[1], s[2], s[3]);
    \\      *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0) + 8) * SP_STRIDE + int(nc0)) = float4(s[4], s[5], s[6], s[7]);
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      float a = 0.0f;
    \\      if (NSG == 16) {
    \\        const int g0 = rhalf * 8;
    \\        #pragma clang loop unroll(full)
    \\        for (int g = 0; g < 8; ++g) a += sp[((g0 + g) * KT + sub) * SP_STRIDE + hh];
    \\        a += metal::simd_shuffle_xor(a, ushort(16));
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (int g = 0; g < NSG; ++g) a += sp[(g * KT + sub) * SP_STRIDE + hh];
    \\      }
    \\      const float v_raw = a * scale;
    \\      const float v = (valid_key && metal::isfinite(v_raw)) ? v_raw : -INFINITY;
    \\      float tmax = v;
    \\      for (int off = 8; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
    \\      const float mn = metal::max(m[qi], tmax);
    \\      const float corr = (m[qi] > -INFINITY) ? metal::exp2(m[qi] - mn) : 0.0f;
    \\      const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
    \\      const T hi = T(p);
    \\      float psum = p;
    \\      if (rhalf == 0) {
    \\        t_ph[hh * PH_STRIDE + sub] = hi;
    \\        t_pl[hh * PH_STRIDE + sub] = T(p - float(hi));
    \\      }
    \\      for (int off = 8; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
    \\      lsum[qi] = lsum[qi] * corr + psum;
    \\      m[qi] = mn;
    \\      if (rhalf == 0 && sub == 0) cr[hh] = corr;
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8];
    \\      #pragma clang loop unroll(full)
    \\      for (int f = 0; f < 2; ++f) {
    \\        o[qi][f * 8 + 0] *= cr0; o[qi][f * 8 + 1] *= cr0; o[qi][f * 8 + 2] *= cr0; o[qi][f * 8 + 3] *= cr0;
    \\        o[qi][f * 8 + 4] *= cr1; o[qi][f * 8 + 5] *= cr1; o[qi][f * 8 + 6] *= cr1; o[qi][f * 8 + 7] *= cr1;
    \\      }
    \\      const metal::vec<T, 4> ah0 = *(const threadgroup metal::vec<T, 4>*)(t_ph + int(nr0) * PH_STRIDE + int(nc0));
    \\      const metal::vec<T, 4> ah1 = *(const threadgroup metal::vec<T, 4>*)(t_ph + (int(nr0) + 8) * PH_STRIDE + int(nc0));
    \\      const metal::vec<T, 4> al0 = *(const threadgroup metal::vec<T, 4>*)(t_pl + int(nr0) * PH_STRIDE + int(nc0));
    \\      const metal::vec<T, 4> al1 = *(const threadgroup metal::vec<T, 4>*)(t_pl + (int(nr0) + 8) * PH_STRIDE + int(nc0));
    \\      const T ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
    \\      const T al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
    \\      sushi_nax_mma<32, 16>(o[qi], al, kf[0]);
    \\      sushi_nax_mma<32, 16>(o[qi], ah, kf[0]);
;

/// Multi-query KV-sharing NAX span decode attention (`QB = 2`, `HB = 16`, `KT = 16`, `NSG = D / 32`,
/// `DS = 32`, `QS = 1`, `OF = 2`, single-split `eff_splits == 1`):
/// - Phase 1 shares the union sliding window `[max(0, p0 + q0 - window + 1) .. p0 + q0 + qb_act - 1]`
///   across `qb_act <= QB` draft queries with exact per-query causal position masking (`lo_q <= p <= pos_q`).
/// - Phase 2 builds a 2-bit-per-key threadgroup visibility mask (`1 KB` for `nc <= 4096`) when compressed
///   keys fit and have no intra-row duplicates, loading each active 16-key tile ONCE for both queries
///   (and seamlessly falling back to per-query compressed scanning for `nc > 4096` or intra-row duplicates).
/// - Epilogue preserves exact `attn_sink`, per-query inverse tail RoPE at `p0 + q0 + qi`, optional FP8 QAT,
///   and strided grouped destination writes via `dsv41_head_at(meta[7] + ql, ...)`.
fn attnDecNaxSpanMqSource(comptime packed_comp: bool) [:0]const u8 {
    const load_comp = if (packed_comp) kernels.ATTN_NAX_LOAD_FP4 else kernels.ATTN_NAX_LOAD_ROWS;
    return
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int seg_L = q_shape[0];
    \\const int H = q_shape[1];
    \\const int q0 = int(threadgroup_position_in_grid.y) * QB;
    \\const int qb_act = metal::min(QB, seg_L - q0);
    \\if (qb_act <= 0) return;
    \\const int h0 = int(threadgroup_position_in_grid.x) * HB;
    \\const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5], ratio = meta[6];
    \\const auto keys = ring;
    \\constexpr int NT = NSG * 32, SP_STRIDE = HB + 4, PH_STRIDE = KT + 4;
    \\constexpr int DS = 32, QS = 1, QS_CAP = 1;
    \\constexpr int MASK_CAP = 4096, MASK_WORDS = MASK_CAP / 16;
    \\const int d0 = int(sg) * DS;
    \\threadgroup float sp[NSG * KT * SP_STRIDE];
    \\threadgroup T t_ph[HB * PH_STRIDE], t_pl[HB * PH_STRIDE];
    \\threadgroup float cr[HB], rl[QB][HB];
    \\threadgroup metal::atomic_uint tg_mask[MASK_WORDS];
    \\threadgroup metal::atomic_uint tg_flags;
    \\threadgroup metal::atomic_uint tg_max_u;
    \\const int hh = (NSG == 16) ? int(tid >> 5) : int(tid >> 4);
    \\const int rhalf = (NSG == 16) ? int((tid >> 4) & 1u) : 0;
    \\const int sub = int(tid & 15u);
    \\constexpr float LOG2E = 1.4426950408889634f;
    \\const float scale = scal[0] * LOG2E;
    \\const float sink_raw = float(sink[h0 + hh]) * LOG2E;
    \\const bool sink_fin = metal::isfinite(sink_raw);
    \\const float sink_val = sink_fin ? sink_raw : -INFINITY;
    \\const float sink_l = sink_fin ? 1.0f : 0.0f;
    \\float m[QB], lsum[QB];
    \\T qt[QB][16];
    \\float o[QB][16];
    \\#pragma clang loop unroll(full)
    \\for (int qi = 0; qi < QB; ++qi) {
    \\  m[qi] = sink_val;
    \\  lsum[qi] = sink_l;
    \\  const int ql = metal::min(q0 + qi, seg_L - 1);
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 16; ++i) {
    \\    qt[qi][i] = q[(size_t(ql) * H + h0 + sushi_nax_c(lane, i % 8)) * D + d0 + (i / 8) * 16 + sushi_nax_r(lane, i % 8)];
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 16; ++i) o[qi][i] = 0.0f;
    \\}
    \\const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
    \\// Phase 1: shared sliding window across `qb_act` queries with exact causal position masking.
    \\const int win_lo = metal::max(0, p0 + q0 - window + 1);
    \\const int win_hi = p0 + q0 + qb_act - 1;
    \\const int nw_union = (window > 0 && win_hi >= win_lo) ? (win_hi - win_lo + 1) : 0;
    \\for (int t0 = 0; t0 < nw_union; t0 += KT) {
    \\  const int t_r0 = t0 + int(nr0), t_r1 = t_r0 + 8;
    \\  const auto row0 = (t_r0 < nw_union) ? (ring + size_t((win_lo + t_r0) % cap) * D) : nullptr;
    \\  const auto row1 = (t_r1 < nw_union) ? (ring + size_t((win_lo + t_r1) % cap) * D) : nullptr;
    \\  T kf[1][16];
    \\  {
    \\    const int kd = d0 + int(nc0);
    \\    const auto zero = metal::vec<T, 4>(T(0));
    \\    const auto k0 = row0 ? dsv41_ld4(row0 + kd) : zero;
    \\    const auto k1 = row1 ? dsv41_ld4(row1 + kd) : zero;
    \\    const auto k2 = row0 ? dsv41_ld4(row0 + kd + 16) : zero;
    \\    const auto k3 = row1 ? dsv41_ld4(row1 + kd + 16) : zero;
    \\    kf[0][0] = k0[0]; kf[0][1] = k0[1]; kf[0][2] = k0[2]; kf[0][3] = k0[3];
    \\    kf[0][4] = k1[0]; kf[0][5] = k1[1]; kf[0][6] = k1[2]; kf[0][7] = k1[3];
    \\    kf[0][8] = k2[0]; kf[0][9] = k2[1]; kf[0][10] = k2[2]; kf[0][11] = k2[3];
    \\    kf[0][12] = k3[0]; kf[0][13] = k3[1]; kf[0][14] = k3[2]; kf[0][15] = k3[3];
    \\  }
    \\  const int key_pos = win_lo + t0 + sub;
    \\  const bool in_union = (t0 + sub) < nw_union;
    \\  #pragma clang loop unroll(full)
    \\  for (int qi = 0; qi < QB; ++qi) {
    \\    if (qi >= qb_act) break;
    \\    const int q_pos = p0 + q0 + qi;
    \\    const int q_lo = metal::max(0, q_pos - window + 1);
    \\    const bool valid_key = in_union && (key_pos >= q_lo) && (key_pos <= q_pos);
    \\    {
    ++ "\n" ++ ATTN_MQ_APPLY_Q ++ "\n" ++
        \\    }
        \\  }
        \\}
        \\// Phase 2: shared compressed KV via compact 2-bit-per-key mask (`nc <= 4096`, no intra-row dups),
        \\// with automatic per-query fallback for `nc > 4096` or intra-row duplicates.
        \\if (K > 0 && nc > 0) {
        \\  bool use_union = false;
        \\  int u_end = 0;
        \\  if (nc <= MASK_CAP) {
        \\    if (tid < uint(MASK_WORDS)) metal::atomic_store_explicit(&tg_mask[tid], 0u, metal::memory_order_relaxed);
        \\    if (tid == 0) {
        \\      metal::atomic_store_explicit(&tg_flags, 0u, metal::memory_order_relaxed);
        \\      metal::atomic_store_explicit(&tg_max_u, 0u, metal::memory_order_relaxed);
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    uint local_max = 0u;
        \\    uint local_dup = 0u;
        \\    for (int qi = 0; qi < qb_act; ++qi) {
        \\      const int ql = q0 + qi;
        \\      const int Ki = ratio > 0 ? metal::min(K, (p0 + ql + 1) / ratio) : K;
        \\      for (int k = int(tid); k < Ki; k += NT) {
        \\        const int c = topk[size_t(ql) * K + k];
        \\        if (c >= 0 && c < nc) {
        \\          const uint u = uint(c);
        \\          const uint bit = 1u << ((u & 15u) * 2u + uint(qi));
        \\          const uint prev = metal::atomic_fetch_or_explicit(&tg_mask[u >> 4], bit, metal::memory_order_relaxed);
        \\          if ((prev & bit) != 0u) local_dup = 1u;
        \\          local_max = metal::max(local_max, u + 1u);
        \\        }
        \\      }
        \\    }
        \\    local_max = metal::simd_max(local_max);
        \\    local_dup = metal::simd_max(local_dup);
        \\    if (lane == 0) {
        \\      if (local_max > 0u) metal::atomic_fetch_max_explicit(&tg_max_u, local_max, metal::memory_order_relaxed);
        \\      if (local_dup != 0u) metal::atomic_fetch_or_explicit(&tg_flags, 1u, metal::memory_order_relaxed);
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    u_end = int(metal::atomic_load_explicit(&tg_max_u, metal::memory_order_relaxed));
        \\    use_union = (metal::atomic_load_explicit(&tg_flags, metal::memory_order_relaxed) == 0u);
        \\  }
        \\  if (use_union) {
        \\    for (int u0 = 0; u0 < u_end; u0 += KT) {
        \\      const uint w = metal::atomic_load_explicit(&tg_mask[u0 >> 4], metal::memory_order_relaxed);
        \\      if (w == 0u) continue;
        \\      auto source_row = [&](int j) {
        \\        const uint bits = (w >> (uint(j) * 2u)) & 3u;
        \\        return bits != 0u ? (-2 - (u0 + j)) : -1;
        \\      };
    ++ "\n" ++ load_comp ++ "\n" ++
        \\      #pragma clang loop unroll(full)
        \\      for (int qi = 0; qi < QB; ++qi) {
        \\        if (qi >= qb_act) break;
        \\        const uint q_word_mask = (qi == 0) ? 0x55555555u : 0xAAAAAAAAu;
        \\        if ((w & q_word_mask) == 0u) continue;
        \\        const bool valid_key = (((w >> (uint(sub) * 2u + uint(qi))) & 1u) != 0u);
        \\        {
    ++ "\n" ++ ATTN_MQ_APPLY_Q ++ "\n" ++
        \\        }
        \\      }
        \\    }
        \\  } else {
        \\    #pragma clang loop unroll(full)
        \\    for (int qi = 0; qi < QB; ++qi) {
        \\      if (qi >= qb_act) break;
        \\      const int ql = q0 + qi;
        \\      const int Ki = ratio > 0 ? metal::min(K, (p0 + ql + 1) / ratio) : K;
        \\      for (int t0 = 0; t0 < Ki; t0 += KT) {
        \\        const int t = t0 + int(lane % KT);
        \\        int row_source = -1;
        \\        if (t < Ki) {
        \\          const int c = topk[size_t(ql) * K + t];
        \\          if (c >= 0 && c < nc) row_source = -2 - c;
        \\        }
        \\        if (!metal::simd_any(row_source != -1)) continue;
        \\        auto source_row = [&](int j) { return metal::simd_shuffle(row_source, ushort(j)); };
    ++ "\n" ++ load_comp ++ "\n" ++
        \\        const bool valid_key = (source_row(sub) != -1);
        \\        {
    ++ "\n" ++ ATTN_MQ_APPLY_Q ++ "\n" ++
        \\        }
        \\      }
        \\    }
        \\  }
        \\}
        \\// Epilogue: normalize by sink-seeded `lsum`, apply per-query inverse tail RoPE & optional FP8 QAT, store strided.
        \\if (rhalf == 0 && sub == 0) {
        \\  #pragma clang loop unroll(full)
        \\  for (int qi = 0; qi < QB; ++qi) rl[qi][hh] = (lsum[qi] > 0.0f) ? (1.0f / lsum[qi]) : 0.0f;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const int cc0 = sushi_nax_c(lane, 0);
        \\#pragma clang loop unroll(full)
        \\for (int qi = 0; qi < QB; ++qi) {
        \\  if (qi >= qb_act) break;
        \\  const int ql = q0 + qi;
        \\  const int q_pos = p0 + ql;
        \\  #pragma clang loop unroll(full)
        \\  for (int hs = 0; hs < 2; ++hs) {
        \\    const int row = sushi_nax_r(lane, hs * 4);
        \\    const float inv = rl[qi][row];
        \\    const int head = h0 + row;
        \\    float v[2][4];
        \\    #pragma clang loop unroll(full)
        \\    for (int f = 0; f < 2; ++f) {
        \\      #pragma clang loop unroll(full)
        \\      for (int j = 0; j < 4; ++j) v[f][j] = float(OT(o[qi][f * 8 + hs * 4 + j] * inv));
        \\      #pragma clang loop unroll(full)
        \\      for (int p = 0; p < 2; ++p) {
        \\        const int c = d0 + f * 16 + cc0 + p * 2;
        \\        if (RD > 0 && c >= D - RD) dsv41_rope_pair<OT>(v[f][p * 2], v[f][p * 2 + 1], q_pos, freqs[(c - (D - RD)) / 2]);
        \\      }
        \\    }
        \\    if (QAT) {
        \\      float amax = 0.0f;
        \\      #pragma clang loop unroll(full)
        \\      for (int f = 0; f < 2; ++f)
        \\        #pragma clang loop unroll(full)
        \\        for (int j = 0; j < 4; ++j) amax = metal::max(amax, metal::abs(v[f][j]));
        \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
        \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
        \\      const float sc = qat_scale<0>(amax);
        \\      #pragma clang loop unroll(full)
        \\      for (int f = 0; f < 2; ++f)
        \\        #pragma clang loop unroll(full)
        \\        for (int j = 0; j < 4; ++j) v[f][j] = float(static_cast<OT>(qat_round<0>(v[f][j], sc)));
        \\    }
        \\    device OT* dst_head = out + dsv41_head_at(meta[7] + ql, head, H, meta[1], OG) * D + d0 + cc0;
        \\    #pragma clang loop unroll(full)
        \\    for (int f = 0; f < 2; ++f) {
        \\      *(device metal::vec<OT, 4>*)(dst_head + f * 16) = metal::vec<OT, 4>(OT(v[f][0]), OT(v[f][1]), OT(v[f][2]), OT(v[f][3]));
        \\    }
        \\  }
        \\}
    ;
}

pub const ATTN_DEC_NAX_SPAN_MQ_SOURCE: [:0]const u8 = attnDecNaxSpanMqSource(false);
pub const ATTN_DEC_NAX_PACKED_SPAN_MQ_SOURCE: [:0]const u8 = attnDecNaxSpanMqSource(true);

/// Multi-segment in-place KV window ring writer: writes all `L` rows across up to 8 distinct request
/// window rings (`r0..r7`) in one `launchInPlace` dispatch. `meta` holds `[seg_0, cap_0, seg_1, cap_1, ...]`
/// (`2 * L` int32s), where `seg_l` is in `0..n-1` (`n <= 8`) and `cap_l` is that ring's row capacity.
pub const KV_ROW_RING_IP_BATCH_SOURCE: [:0]const u8 = replaceExact(kernels.KV_ROW_RING_IP_SOURCE,
    \\const int cap = meta[0];
    \\threadgroup float local_sums[32], inv_s[1];
    \\const device T* x = kx;
    \\device T* out = rout + ptrdiff_t(int(pos[l]) % cap - l) * D;
,
    \\const int seg = meta[l * 2];
    \\const int cap = meta[l * 2 + 1];
    \\threadgroup float local_sums[32], inv_s[1];
    \\const device T* x = kx;
    \\device T* rout = r0;
    \\switch (seg) {
    \\  case 1: rout = r1; break;
    \\  case 2: rout = r2; break;
    \\  case 3: rout = r3; break;
    \\  case 4: rout = r4; break;
    \\  case 5: rout = r5; break;
    \\  case 6: rout = r6; break;
    \\  case 7: rout = r7; break;
    \\  default: break;
    \\}
    \\device T* out = rout + ptrdiff_t(int(pos[l]) % cap - l) * D;
);

// Split-K phase 1 defs reuse the existing precompiled `dsv41_attn_split*` entries in `sushi.metallib`.
var attn_split_def = Def{ .name = "dsv41_attn_split", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = kernels.ATTN_SPLIT_SOURCE };
var attn_split_packed_def = Def{ .name = "dsv41_attn_split_packed", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = kernels.ATTN_SPLIT_PACKED_SOURCE, .header = qat_mod.PACK_HEADER };
var attn_split_nax_def = Def{ .name = "dsv41_attn_split_nax", .ins = &.{ "q", "ring", "comp", "topk", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = kernels.ATTN_SPLIT_NAX_SOURCE, .header = kernels.ATTN_NAX_HEADER };
var attn_split_nax_ms4_def = Def{ .name = "dsv41_attn_split_nax_ms4", .ins = &.{ "q", "ring0", "comp0", "topk0", "ring1", "comp1", "topk1", "ring2", "comp2", "topk2", "ring3", "comp3", "topk3", "rows", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = ATTN_SPLIT_NAX_MS4_SOURCE, .header = kernels.ATTN_NAX_HEADER };
var attn_split_nax_packed_def = Def{ .name = "dsv41_attn_split_nax_packed", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = kernels.ATTN_SPLIT_NAX_PACKED_SOURCE, .header = kernels.ATTN_NAX_HEADER ++ "\n" ++ kernels.ATTN_NAX_FP4_PACK_HEADER };
var attn_split_smat_def = Def{ .name = "dsv41_attn_split_smat", .ins = &.{ "q", "ring", "comp", "topk", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = kernels.ATTN_SPLIT_SMAT_SOURCE, .header = kernels.ATTN_DEC_SMAT_HEADER };
var attn_split_smat_packed_def = Def{ .name = "dsv41_attn_split_smat_packed", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = kernels.ATTN_SPLIT_SMAT_PACKED_SOURCE, .header = kernels.ATTN_DEC_SMAT_HEADER ++ "\n" ++ qat_mod.PACK_HEADER };

// Strided-destination output defs registered in `src/dsv41/metallib.zig`.
var attn_dec_span_def = Def{ .name = "dsv41_attn_decode_span", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_SPAN_SOURCE, .header = kernels.HEADS_HEADER };
var attn_dec_packed_span_def = Def{ .name = "dsv41_attn_decode_packed_span", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_PACKED_SPAN_SOURCE, .header = kernels.HEADS_HEADER ++ "\n" ++ qat_mod.PACK_HEADER };
var attn_merge_span_def = Def{ .name = "dsv41_attn_merge_span", .ins = &.{ "pacc", "pm", "pl", "sink", "meta", "freqs" }, .outs = &.{"out"}, .source = ATTN_MERGE_SPAN_SOURCE, .header = kernels.HEADS_HEADER };
var attn_merge_span_ms4_def = Def{ .name = "dsv41_attn_merge_span_ms4", .ins = &.{ "pacc", "pm", "pl", "sink", "meta", "freqs" }, .outs = &.{"out"}, .source = mergeMs4Source(ATTN_MERGE_SPAN_SOURCE), .header = kernels.HEADS_HEADER };
var attn_dec_nax_span_def = Def{ .name = "dsv41_attn_dec_nax_span", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_NAX_SPAN_SOURCE, .header = kernels.ATTN_DEC_NAX_EPI_HEADER };
var attn_dec_nax_packed_span_def = Def{ .name = "dsv41_attn_dec_nax_packed_span", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_NAX_PACKED_SPAN_SOURCE, .header = kernels.ATTN_DEC_NAX_EPI_HEADER ++ "\n" ++ kernels.ATTN_NAX_FP4_PACK_HEADER };
var attn_dec_nax_span_mq_def = Def{ .name = "dsv41_attn_dec_nax_span_mq", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_NAX_SPAN_MQ_SOURCE, .header = kernels.ATTN_DEC_NAX_EPI_HEADER };
var attn_dec_nax_packed_span_mq_def = Def{ .name = "dsv41_attn_dec_nax_packed_span_mq", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_NAX_PACKED_SPAN_MQ_SOURCE, .header = kernels.ATTN_DEC_NAX_EPI_HEADER ++ "\n" ++ kernels.ATTN_NAX_FP4_PACK_HEADER };
var attn_dec_smat_span_def = Def{ .name = "dsv41_attn_dec_smat_span", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_SMAT_SPAN_SOURCE, .header = kernels.ATTN_DEC_SMAT_EPI_HEADER };
var attn_dec_smat_packed_span_def = Def{ .name = "dsv41_attn_dec_smat_packed_span", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_SMAT_PACKED_SPAN_SOURCE, .header = kernels.ATTN_DEC_SMAT_EPI_HEADER ++ "\n" ++ qat_mod.PACK_HEADER };
var topk_dedup_def = Def{ .name = "dsv41_topk_dedup", .ins = &.{ "topk", "meta" }, .outs = &.{ "u_ids", "remap", "u_count" }, .source = TOPK_DEDUP_SOURCE };
var unpack_picks_unique_def = Def{ .name = "dsv41_unpack_picks_unique", .ins = &.{ "codes", "scales", "u_ids", "u_count" }, .outs = &.{"y"}, .source = UNPACK_PICKS_UNIQUE_SOURCE, .header = qat_mod.PACK_HEADER };

var kv_row_ring_ip_batch_def = Def{
    .name = "dsv41_kv_row_ring_ip_batch",
    .ins = &.{ "kx", "w", "freqs", "pos", "eps", "meta" },
    .outs = &.{ "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7" },
    .source = KV_ROW_RING_IP_BATCH_SOURCE,
    .header = qat_mod.QAT_HEADER,
};

const attn_dec_nsg = 8;

fn keepAll(sc: *Scope, xs: []A) !void {
    for (xs, 0..) |x, i| {
        _ = sc.keep(x) catch |e| {
            for (xs[i + 1 ..]) |rest| _ = mlx.mlx_array_free(rest);
            return e;
        };
    }
}

fn launch(sc: *Scope, def: *Def, inputs: []const A, outs: []const OutSpec, grid: Grid, tg: Grid, ints: []const Tmpl, dts: []const TDtype, result: []A) !void {
    try metal_def.launch(sc.s, def, inputs, outs, grid, tg, ints, dts, result);
    try keepAll(sc, result);
}

fn f32Const(sc: *Scope, vals: []const f32) !A {
    return sc.floats(vals, &.{ci(vals.len)});
}

/// Destination descriptor for zero-copy strided `attnDecodeSpan` writes across joined segments.
/// `into` is `none` on the very first sub-launch (allocating `[og, rows, H/og*D]` or `[rows, H, D]`
/// via `launchDisjoint`), and the shared output array on every subsequent segment/sub-launch
/// (`launchInto`, bound `bindOutDisjoint` so all segments run concurrently with zero `concat`).
pub const SpanDst = struct {
    into: A,
    first: usize,
    rows: usize,
};

/// Single-stream verify row ceiling (`slot_row_cap = 6`): at or below this total row count,
/// split-K stays 100% identical to solo `kernels.attnDecode` (zero `1x` single-stream regression).
pub const SOLO_SPLIT_ROWS_MAX: usize = 6;
/// Target concurrent threadgroups across all joined segments (saturates 64-core Apple Silicon GPUs
/// without over-splitting and writing redundant `f32` `pacc` partials).
pub const TARGET_CONCURRENT_TGS = mla_plan.TARGET_CONCURRENT_TGS;
/// Very-long KV threshold (`>= 16k` attended keys/row) where high-concurrency joined batches retain
/// 2-way split-K to halve per-threadgroup sequential scan latency.
pub const LONG_KV_SPLIT_MIN_LEN: usize = 16_384;

/// Concurrency-aware effective split-K count for a joined MLA decode row attending `k_len` keys
/// within a joined batch of `total_rows` active rows and `heads` query heads.
/// - At `total_rows <= 6` (`1x` single-stream / small batches): 100% identical to solo
///   `kernels.attnDecode` (`eff_splits = 1` at `k_len <= 160`, `4..16` on NAX `H=64`, `attnSplits` on SIMD).
/// - At higher concurrency (`total_rows > 6`): caps split-K to `ceil(64 / (total_rows * tgs_per_row))`
///   with a floor of `2` only at very long KV (`k_len >= 16384`), eliminating `pacc` partial
///   write+read traffic and `attn_merge_span` dispatches when active rows already saturate the GPU.
pub fn effectiveSplits(k_len: usize, total_rows: usize, heads: usize, use_nax: bool) usize {
    const raw: usize = if (use_nax) kernels.attnNaxSplits(k_len) else kernels.attnSplits(k_len);
    if (raw <= 1) return 1;
    const tgs_per_row: usize = if (use_nax) @max(@as(usize, 1), heads / 16) else @max(@as(usize, 1), heads);
    if (total_rows <= SOLO_SPLIT_ROWS_MAX) {
        return if (use_nax)
            @max(raw, @min(@as(usize, 16), (@as(usize, 16) + tgs_per_row - 1) / tgs_per_row))
        else
            raw;
    }
    const active_tgs = total_rows *| tgs_per_row;
    const occ_cap: usize = if (active_tgs >= TARGET_CONCURRENT_TGS)
        1
    else
        (TARGET_CONCURRENT_TGS + active_tgs - 1) / active_tgs;
    const long_kv_cap: usize = if (k_len >= LONG_KV_SPLIT_MIN_LEN) 2 else 1;
    return @min(raw, @max(occ_cap, long_kv_cap));
}

fn rowSplits(a: kernels.DecodeArgs, K: usize, r: usize, total_rows: usize, heads: usize, use_nax: bool) usize {
    const k_len = a.window + if (a.ratio > 0) @min(K, (a.p0 + r + 1) / a.ratio) else K;
    return effectiveSplits(k_len, total_rows, heads, use_nax);
}

pub const SpanSlot = struct { args: kernels.DecodeArgs, first: usize };
const mla_plan = @import("dsv41_mla_plan.zig");
const BatchPlan = mla_plan.BatchPlan;
const batchSplits = mla_plan.batchSplits;
pub const max_batch_rows = mla_plan.max_batch_rows;
pub const max_joined_rows = mla_plan.max_joined_rows;

/// Same layer, disjoint views of q. MS4 partitions each row's own causal
/// range using a shared split count, which can change the reduction order.
pub fn decodeBatch(sc: *Scope, q: A, slots: []const SpanSlot) !A {
    const shape = mlx.shapeOf(q, 3) catch return error.TensorShape;
    const L: usize = @intCast(shape[0]);
    if (slots.len < 2 or slots.len > L or L > max_joined_rows) return error.TensorShape;
    var plan: BatchPlan = .{};
    for (slots, 0..) |slot, i| {
        const a = slot.args;
        const query = mlx.shapeOf(a.q, 3) catch return error.TensorShape;
        if (query[1] != shape[1] or query[2] != shape[2] or a.groups != slots[0].args.groups or a.out_dt != slots[0].args.out_dt) return error.TensorShape;
        var pick_rows: ?usize = null;
        if (a.topk.ctx != null) {
            const picks = mlx.shapeOf(a.topk, 2) catch return error.TensorShape;
            if (picks[1] > 0) {
                if (a.comp.ctx == null) return error.TensorShape;
                pick_rows = @intCast(picks[0]);
            }
        }
        try plan.add(i, slot.first, @intCast(query[0]), L, pick_rows);
    }
    try plan.validate(slots.len, L);
    // Preserve the original cache bindings and skip repacking a single dispatch.
    if (slots.len <= 4 and L <= max_batch_rows)
        return decodeChunk(sc, q, slots, L, .{ .into = sc_mod.none, .first = 0, .rows = L });

    var into = sc_mod.none;
    var first: usize = 0;
    while (first < L) {
        const end = plan.end(first, L);
        var chunk: [4]SpanSlot = undefined;
        var count: usize = 0;
        var row = first;
        while (row < end) : (row += plan.widths[row]) {
            chunk[count] = slots[plan.index[row]];
            count += 1;
        }
        const dst: SpanDst = .{ .into = into, .first = first, .rows = L };
        into = if (count == 1) try attnDecodeSpan(sc, chunk[0].args, dst) else try decodeChunk(sc, q, chunk[0..count], end - first, dst);
        first = end;
    }
    return into;
}

fn decodeChunk(sc: *Scope, q: A, slots: []const SpanSlot, L: usize, dst: SpanDst) !A {
    const H = dim(q, 1);
    const D = dim(q, 2);
    var max_splits: usize = 1;
    // Apply the four-slot occupancy cap once, after collecting uncapped requests.
    const sizing_rows = if (slots.len == 4) 1 else L;
    const ref = slots[0].args;
    const compatible = blk: {
        if (!kernels.attnDecodeNaxFits(H, D, mlx.mlx_array_dtype(q), mlx.mlx_array_dtype(ref.ring), false, 0)) break :blk false;
        for (slots) |slot| {
            const a = slot.args;
            if (!a.nax or a.mixes != null or a.comp_scales.ctx != null) break :blk false;
            if (mlx.mlx_array_dtype(a.q) != .bfloat16 or mlx.mlx_array_dtype(a.ring) != .bfloat16) break :blk false;
            if (a.window == 0) break :blk false;
            if (a.groups != ref.groups or a.rd != ref.rd or a.qat_fp8 != ref.qat_fp8 or a.out_dt != ref.out_dt or a.scale != ref.scale or a.sink.ctx != ref.sink.ctx) break :blk false;
            if (a.rd > 0 and a.freqs.ctx != ref.freqs.ctx) break :blk false;
            const K = if (a.topk.ctx != null) dim(a.topk, 1) else 0;
            if (a.apart and dim(a.q, 0) > 1 and a.ratio > 0 and K > 0) break :blk false;
            for (0..dim(a.q, 0)) |r| {
                max_splits = @max(max_splits, rowSplits(a, K, r, sizing_rows, H, true));
            }
        }
        break :blk true;
    };
    if (compatible and max_splits > 1) {
        const splits = batchSplits(max_splits, slots.len, L, H);
        const queries = if (L == dst.rows) q else try sc.slice(q, 0, dst.first, dst.first + L);
        const out = try launchBatch(sc, queries, slots, splits, dst);
        for (slots) |slot| {
            if (slot.args.groups > 0) if (slot.args.grouped) |g| {
                g.* = true;
            };
        }
        return out;
    }
    var into = dst.into;
    for (slots) |slot| {
        into = try attnDecodeSpan(sc, slot.args, .{ .into = into, .first = slot.first, .rows = dst.rows });
    }
    return into;
}

fn launchBatch(sc: *Scope, q: A, slots: []const SpanSlot, splits: usize, dst: SpanDst) !A {
    const L = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    const a = slots[0].args;
    const og = a.groups;
    if (a.rd > D or a.rd % 2 != 0 or (og > 0 and H % og != 0)) return error.TensorShape;

    var rows: [max_batch_rows * 9]i32 = undefined;
    var inputs: [15]A = undefined;
    inputs[0] = q;
    for (slots, 0..) |slot, i| {
        const b = slot.args;
        const K = if (b.topk.ctx != null) dim(b.topk, 1) else 0;
        const nc = if (K > 0) dim(b.comp, 0) else 0;
        for (0..dim(b.q, 0)) |r| {
            // Keep the nine-word ABI. The low two bits select the cache,
            // the upper bits give the merge its global destination offset.
            rows[(slot.first - dst.first + r) * 9 ..][0..9].* = .{ ci(b.p0 + r), ci(dst.rows), ci(K), ci(b.window), ci(dim(b.ring, 0)), ci(nc), ci(b.ratio), ci(dst.first * 4 + i), ci(r) };
        }
        inputs[1 + 3 * i] = b.ring;
        inputs[2 + 3 * i] = if (K == 0) b.ring else if (mlx.mlx_array_dtype(b.comp) == .bfloat16) b.comp else try sc.astype(b.comp, .bfloat16);
    }
    const meta = try sc.ints(rows[0 .. L * 9], &.{ ci(L), 9 });
    for (slots, 0..) |slot, i| {
        const ids = slot.args.topk;
        inputs[3 + 3 * i] = if (ids.ctx == null or dim(ids, 1) == 0) meta else if (mlx.mlx_array_dtype(ids) == .int32) ids else try sc.astype(ids, .int32);
    }
    for (slots.len..4) |i| @memcpy(inputs[1 + 3 * i ..][0..3], inputs[1..4]);
    inputs[13] = meta;
    inputs[14] = try f32Const(sc, &.{a.scale});
    var parts: [3]A = undefined;
    try launch(sc, &attn_split_nax_ms4_def, &inputs, &.{
        .{ .shape = &.{ ci(L), ci(H), ci(splits), ci(D) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(splits) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(splits) }, .dt = .float32 },
    }, .{ H / 16 * 256, L, splits }, .{ 256, 1, 1 }, &.{
        .{ .name = "D", .v = ci(D) }, .{ .name = "HB", .v = 16 }, .{ .name = "NSG", .v = 8 }, .{ .name = "KT", .v = 16 },
    }, &.{.{ .name = "T", .dt = .bfloat16 }}, &parts);

    const shape: [3]c_int = if (og > 0) .{ ci(og), ci(dst.rows), ci(H / og * D) } else .{ ci(dst.rows), ci(H), ci(D) };
    const freqs = if (a.rd > 0) a.freqs else try sc.zeros(&.{1}, .float32);
    var o: [1]A = undefined;
    try launch(sc, &attn_merge_span_ms4_def, &.{ parts[0], parts[1], parts[2], a.sink, meta, freqs }, &.{.{ .shape = &shape, .dt = a.out_dt, .into = dst.into }}, .{ D / 2, H, L }, .{ D / 2, 1, 1 }, &.{
        .{ .name = "D", .v = ci(D) }, .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) },
    }, &.{.{ .name = "OT", .dt = a.out_dt }}, &o);
    return o[0];
}

/// `kernels.attnDecode` writing directly into rows `[dst.first, dst.first + L)` of a shared
/// `[og, dst.rows, H/og * D]` (when `a.groups > 0`) or `[dst.rows, H, D]` output tensor on the
/// Cooler engine stream. Handles intra-segment split-count boundaries without dropping `og` or
/// running an intermediate `concat`.
pub fn attnDecodeSpan(sc: *Scope, a: kernels.DecodeArgs, dst: SpanDst) !A {
    if (!mlx.engine.isStream(sc.s)) return error.TensorUnsupported;
    if (a.mixes != null) return error.TensorUnsupported;
    const L = dim(a.q, 0);
    if (L == 0 or dst.rows == 0 or dst.first > dst.rows or L > dst.rows - dst.first) return error.TensorShape;
    const H = dim(a.q, 1);
    const K = if (a.topk.ctx != null) dim(a.topk, 1) else 0;
    const packed_comp = K > 0 and a.comp_scales.ctx != null;
    const use_nax = a.nax and kernels.attnDecodeNaxFits(H, dim(a.q, 2), mlx.mlx_array_dtype(a.q), mlx.mlx_array_dtype(a.ring), packed_comp, a.pack_group);
    const use_smat = !a.nax and kernels.attnDecodeSmatFits(H, dim(a.q, 2), mlx.mlx_array_dtype(a.q), mlx.mlx_array_dtype(a.ring), packed_comp, a.pack_group);
    const use_mat = use_nax or use_smat;

    var cur_into = dst.into;
    var r0: usize = 0;
    while (r0 < L) {
        const s0 = rowSplits(a, K, r0, dst.rows, H, use_mat);
        var r1 = r0 + 1;
        while (r1 < L and rowSplits(a, K, r1, dst.rows, H, use_mat) == s0 and !(a.apart and a.ratio > 0 and K > 0 and r1 == 1)) r1 += 1;
        var g = a;
        if (r0 > 0 or r1 < L) {
            g.q = try sc.slice(a.q, 0, r0, r1);
            if (K > 0) g.topk = try sc.slice(a.topk, 0, r0, r1);
            g.p0 = a.p0 + r0;
        }
        const out = try attnDecodeSpanSplit(sc, g, s0, .{ .into = cur_into, .first = dst.first + r0, .rows = dst.rows });
        if (cur_into.ctx == null) cur_into = out;
        r0 = r1;
    }
    if (a.groups > 0) if (a.grouped) |g| {
        g.* = true;
    };
    return cur_into;
}

fn attnDecodeSpanSplit(sc: *Scope, a: kernels.DecodeArgs, splits: usize, dst: SpanDst) !A {
    const L = dim(a.q, 0);
    const H = dim(a.q, 1);
    const D = dim(a.q, 2);
    const K = if (a.topk.ctx != null) dim(a.topk, 1) else 0;
    const kt = mlx.mlx_array_dtype(a.ring);
    const packed_comp = K > 0 and a.comp_scales.ctx != null;
    if (!kernels.attnDecodeFits(D)) return error.TensorShape;
    if (a.rd > D or a.rd % 2 != 0) return error.TensorShape;
    if (packed_comp and !kernels.attnDecodePackedFits(D, a.pack_group)) return error.TensorShape;
    const og = a.groups;
    if (og > 0 and H % og != 0) return error.TensorShape;
    const nc: usize = if (K == 0) 0 else if (packed_comp and a.comp_n > 0) a.comp_n else dim(a.comp, 0);
    const meta_v = [_]i32{ ci(a.p0), ci(dst.rows), ci(K), ci(a.window), ci(dim(a.ring, 0)), ci(nc), ci(a.ratio), ci(dst.first) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const scal = try f32Const(sc, &.{a.scale});
    const comp = if (K > 0 and !packed_comp) try sc.astype(a.comp, kt) else a.ring;
    const ids = if (K > 0) try sc.astype(a.topk, .int32) else meta;
    const freqs = if (a.rd > 0) a.freqs else try sc.zeros(&.{1}, .float32);
    const out_shape: [3]c_int = if (og > 0) .{ ci(og), ci(dst.rows), ci(H / og * D) } else .{ ci(dst.rows), ci(H), ci(D) };
    const out_spec = [_]OutSpec{.{ .shape = &out_shape, .dt = a.out_dt, .into = dst.into }};

    if (a.nax and kernels.attnDecodeNaxFits(H, D, mlx.mlx_array_dtype(a.q), kt, packed_comp, a.pack_group)) {
        return attnDecodeNaxSpanSplit(sc, a, splits, L, H, D, dst.rows, kt, packed_comp, comp, ids, meta, scal, freqs, og, &out_spec);
    }
    if (!a.nax and kernels.attnDecodeSmatFits(H, D, mlx.mlx_array_dtype(a.q), kt, packed_comp, a.pack_group)) {
        return attnDecodeSmatSpanSplit(sc, a, splits, L, H, D, kt, packed_comp, comp, ids, meta, scal, freqs, og, &out_spec);
    }

    const grid: Grid = .{ H * attn_dec_nsg * 32, L, splits };
    const tg: Grid = .{ attn_dec_nsg * 32, 1, 1 };
    const common = [_]Tmpl{ .{ .name = "D", .v = ci(D) }, .{ .name = "NSG", .v = attn_dec_nsg } };
    const pack_tm = [_]Tmpl{ .{ .name = "G", .v = ci(a.pack_group) }, .{ .name = "MODE", .v = qat_mod.packMode(a.pack_mode) } };
    if (splits == 1) {
        const tm = common ++ [_]Tmpl{ .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) } };
        const dts: []const TDtype = &.{ .{ .name = "KT", .dt = kt }, .{ .name = "OT", .dt = a.out_dt } };
        var o: [1]A = undefined;
        if (packed_comp) {
            try launch(sc, &attn_dec_packed_span_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, freqs }, &out_spec, grid, tg, &(tm ++ pack_tm), dts, &o);
        } else {
            try launch(sc, &attn_dec_span_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs }, &out_spec, grid, tg, &tm, dts, &o);
        }
        return o[0];
    }
    const part_outs = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(H), ci(splits), ci(D) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(splits) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(splits) }, .dt = .float32 },
    };
    var parts: [3]A = undefined;
    if (packed_comp) {
        try launch(sc, &attn_split_packed_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal }, &part_outs, grid, tg, &(common ++ pack_tm), &.{.{ .name = "KT", .dt = kt }}, &parts);
    } else {
        try launch(sc, &attn_split_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal }, &part_outs, grid, tg, &common, &.{.{ .name = "KT", .dt = kt }}, &parts);
    }
    var o: [1]A = undefined;
    const merge_tg = (D / 2 + 31) / 32 * 32;
    try launch(sc, &attn_merge_span_def, &.{ parts[0], parts[1], parts[2], a.sink, meta, freqs }, &out_spec, .{ merge_tg, H, L }, .{ merge_tg, 1, 1 }, &.{
        .{ .name = "D", .v = ci(D) }, .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) },
    }, &.{.{ .name = "OT", .dt = a.out_dt }}, &o);
    return o[0];
}

/// Whether multi-query KV-sharing NAX span attention (`dsv41_attn_dec_nax[_packed]_span_mq`, `QB = 2`,
/// `NSG = D / 32`) serves this joined segment: requires single-split (`eff_splits == 1`), multi-row slot
/// (`L >= 2`), joined concurrency (`total_rows > SOLO_SPLIT_ROWS_MAX` so `1x` single-stream stays 100%
/// untouched), and `D ∈ {256, 512}`.
pub fn attnDecodeNaxSpanMqFits(
    L: usize,
    H: usize,
    D: usize,
    total_rows: usize,
    eff_splits: usize,
    q_dt: mlx.mlx_dtype,
    ring_dt: mlx.mlx_dtype,
    packed_comp: bool,
    pack_group: usize,
) bool {
    if (eff_splits != 1 or L < 2 or total_rows <= SOLO_SPLIT_ROWS_MAX) return false;
    if (D != 256 and D != 512) return false;
    return kernels.attnDecodeNaxFits(H, D, q_dt, ring_dt, packed_comp, pack_group);
}

fn attnDecodeNaxSpanSplit(
    sc: *Scope,
    a: kernels.DecodeArgs,
    splits: usize,
    L: usize,
    H: usize,
    D: usize,
    total_rows: usize,
    kt: mlx.mlx_dtype,
    packed_comp: bool,
    comp: A,
    ids: A,
    meta: A,
    scal: A,
    freqs: A,
    og: usize,
    out_spec: []const OutSpec,
) !A {
    const hb: usize = 16;
    const tile_k: usize = 16;
    if (D == 0 or D % (8 * 32) != 0 or D > 512 or H == 0 or H % hb != 0) return error.TensorShape;
    const head_blocks = H / hb;
    const eff_splits: usize = @max(@as(usize, 1), splits);
    const pack_tm = [_]Tmpl{ .{ .name = "G", .v = ci(a.pack_group) }, .{ .name = "MODE", .v = qat_mod.packMode(a.pack_mode) } };
    if (attnDecodeNaxSpanMqFits(L, H, D, total_rows, eff_splits, mlx.mlx_array_dtype(a.q), kt, packed_comp, a.pack_group)) {
        const mq_nsg: usize = D / 32;
        const qb: usize = MQ_Q_TILE;
        const q_tiles: usize = (L + qb - 1) / qb;
        const mq_grid: Grid = .{ head_blocks * mq_nsg * 32, q_tiles, 1 };
        const mq_tg: Grid = .{ mq_nsg * 32, 1, 1 };
        const mq_tm = [_]Tmpl{
            .{ .name = "D", .v = ci(D) },
            .{ .name = "HB", .v = ci(hb) },
            .{ .name = "NSG", .v = ci(mq_nsg) },
            .{ .name = "KT", .v = ci(tile_k) },
            .{ .name = "QB", .v = ci(qb) },
            .{ .name = "RD", .v = ci(a.rd) },
            .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) },
            .{ .name = "OG", .v = ci(og) },
        };
        const dts: []const TDtype = &.{ .{ .name = "T", .dt = kt }, .{ .name = "OT", .dt = a.out_dt } };
        var o: [1]A = undefined;
        if (packed_comp) {
            try launch(sc, &attn_dec_nax_packed_span_mq_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, freqs }, out_spec, mq_grid, mq_tg, &(mq_tm ++ pack_tm), dts, &o);
        } else {
            try launch(sc, &attn_dec_nax_span_mq_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs }, out_spec, mq_grid, mq_tg, &mq_tm, dts, &o);
        }
        return o[0];
    }
    const nsg: usize = 8;
    const grid: Grid = .{ head_blocks * nsg * 32, L, eff_splits };
    const tg: Grid = .{ nsg * 32, 1, 1 };
    const common = [_]Tmpl{ .{ .name = "D", .v = ci(D) }, .{ .name = "HB", .v = ci(hb) }, .{ .name = "NSG", .v = ci(nsg) }, .{ .name = "KT", .v = ci(tile_k) } };
    if (eff_splits == 1) {
        const tm = common ++ [_]Tmpl{ .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) } };
        const dts: []const TDtype = &.{ .{ .name = "T", .dt = kt }, .{ .name = "OT", .dt = a.out_dt } };
        var o: [1]A = undefined;
        if (packed_comp) {
            try launch(sc, &attn_dec_nax_packed_span_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, freqs }, out_spec, grid, tg, &(tm ++ pack_tm), dts, &o);
        } else {
            try launch(sc, &attn_dec_nax_span_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs }, out_spec, grid, tg, &tm, dts, &o);
        }
        return o[0];
    }
    const part_outs = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits), ci(D) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits) }, .dt = .float32 },
    };
    var parts: [3]A = undefined;
    if (packed_comp) {
        try launch(sc, &attn_split_nax_packed_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, meta, scal }, &part_outs, grid, tg, &(common ++ pack_tm), &.{.{ .name = "T", .dt = kt }}, &parts);
    } else {
        try launch(sc, &attn_split_nax_def, &.{ a.q, a.ring, comp, ids, meta, scal }, &part_outs, grid, tg, &common, &.{.{ .name = "T", .dt = kt }}, &parts);
    }
    var o: [1]A = undefined;
    const merge_tg = (D / 2 + 31) / 32 * 32;
    try launch(sc, &attn_merge_span_def, &.{ parts[0], parts[1], parts[2], a.sink, meta, freqs }, out_spec, .{ merge_tg, H, L }, .{ merge_tg, 1, 1 }, &.{
        .{ .name = "D", .v = ci(D) }, .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) },
    }, &.{.{ .name = "OT", .dt = a.out_dt }}, &o);
    return o[0];
}

fn attnDecodeSmatSpanSplit(
    sc: *Scope,
    a: kernels.DecodeArgs,
    splits: usize,
    L: usize,
    H: usize,
    D: usize,
    kt: mlx.mlx_dtype,
    packed_comp: bool,
    comp: A,
    ids: A,
    meta: A,
    scal: A,
    freqs: A,
    og: usize,
    out_spec: []const OutSpec,
) !A {
    const hb: usize = 16;
    const nsg: usize = 8;
    const tile_k: usize = 16;
    if (D == 0 or D % (nsg * 32) != 0 or D > 512 or H == 0 or H % hb != 0) return error.TensorShape;
    const head_blocks = H / hb;
    const eff_splits: usize = @max(@as(usize, 1), splits);
    const grid: Grid = .{ head_blocks * nsg * 32, L, eff_splits };
    const tg: Grid = .{ nsg * 32, 1, 1 };
    const common = [_]Tmpl{ .{ .name = "D", .v = ci(D) }, .{ .name = "HB", .v = ci(hb) }, .{ .name = "NSG", .v = ci(nsg) }, .{ .name = "KT", .v = ci(tile_k) } };
    const pack_tm = [_]Tmpl{ .{ .name = "G", .v = ci(a.pack_group) }, .{ .name = "MODE", .v = qat_mod.packMode(a.pack_mode) } };
    if (eff_splits == 1) {
        const tm = common ++ [_]Tmpl{ .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) } };
        const dts: []const TDtype = &.{ .{ .name = "T", .dt = kt }, .{ .name = "OT", .dt = a.out_dt } };
        var o: [1]A = undefined;
        if (packed_comp) {
            try launch(sc, &attn_dec_smat_packed_span_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, freqs }, out_spec, grid, tg, &(tm ++ pack_tm), dts, &o);
        } else {
            try launch(sc, &attn_dec_smat_span_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs }, out_spec, grid, tg, &tm, dts, &o);
        }
        return o[0];
    }
    const part_outs = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits), ci(D) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits) }, .dt = .float32 },
    };
    var parts: [3]A = undefined;
    if (packed_comp) {
        try launch(sc, &attn_split_smat_packed_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, meta, scal }, &part_outs, grid, tg, &(common ++ pack_tm), &.{.{ .name = "T", .dt = kt }}, &parts);
    } else {
        try launch(sc, &attn_split_smat_def, &.{ a.q, a.ring, comp, ids, meta, scal }, &part_outs, grid, tg, &common, &.{.{ .name = "T", .dt = kt }}, &parts);
    }
    var o: [1]A = undefined;
    const merge_tg = (D / 2 + 31) / 32 * 32;
    try launch(sc, &attn_merge_span_def, &.{ parts[0], parts[1], parts[2], a.sink, meta, freqs }, out_spec, .{ merge_tg, H, L }, .{ merge_tg, 1, 1 }, &.{
        .{ .name = "D", .v = ci(D) }, .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) },
    }, &.{.{ .name = "OT", .dt = a.out_dt }}, &o);
    return o[0];
}

// ── slot-union compressed KV deduplication & unique unpack ───────────────

/// Whether `unpackPicksDedup` can deduplicate `topk[L, K]` across a multi-row verify slot (`L >= 2`)
/// and unpack only the `U <= L * K` unique compressed rows on the Cooler engine stream.
pub fn unpackPicksDedupFits(L: usize, K: usize, nc: usize, width: usize, group: usize, dt: mlx.mlx_dtype) bool {
    if (L < 2 or K == 0 or nc == 0 or nc >= DEDUP_MAX_NC) return false;
    const n = std.math.mul(usize, L, K) catch return false;
    if (n == 0 or n > DEDUP_MAX_KEYS) return false;
    if (width == 0 or width % 8 != 0 or group == 0 or group % 8 != 0 or width % group != 0) return false;
    return dt == .bfloat16 or dt == .float32;
}

/// Deduplicates a slot's `topk[L, K]` (`int32`) across its `L >= 2` draft rows on GPU (`dsv41_topk_dedup`)
/// and unpacks ONLY the `U` unique compressed rows (`dsv41_unpack_picks_unique`) into `[L * K, D]` with
/// exact compact remapped `ids[L, K]` (`u in 0..U-1`, or `-1`). Output shapes match `qat_mod.unpackPicks`
/// (`[L * K, D]` + `[L, K]`) so `Shared` / `PassFixed` caches and all attention paths consume them directly,
/// while cutting `unpackPicks` writes ~3.4x and packing unique rows into `0..U-1` for `attn_dec_nax_span_mq`.
pub fn unpackPicksDedup(
    sc: *Scope,
    codes: A,
    scales: A,
    topk: A,
    nc: usize,
    mode: qat_mod.Qat,
    group: usize,
    dt: mlx.mlx_dtype,
) !qat_mod.UnpackedPicks {
    if (!mlx.engine.isStream(sc.s)) return error.TensorUnsupported;
    const L = dim(topk, 0);
    const K = dim(topk, 1);
    const w = dim(codes, 1) * 2;
    if (!unpackPicksDedupFits(L, K, nc, w, group, dt)) return error.TensorShape;
    const n = L * K;
    const meta = try sc.ints(&.{ci(nc)}, &.{1});
    var dedup: [3]A = undefined;
    try launch(sc, &topk_dedup_def, &.{ topk, meta }, &.{
        .{ .shape = &.{ci(n)}, .dt = .int32 },
        .{ .shape = &.{ ci(L), ci(K) }, .dt = .int32 },
        .{ .shape = &.{1}, .dt = .int32 },
    }, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &dedup);

    var unpacked: [1]A = undefined;
    try launch(sc, &unpack_picks_unique_def, &.{ codes, scales, dedup[0], dedup[2] }, &.{
        .{ .shape = &.{ ci(n), ci(w) }, .dt = dt },
    }, .{ @max(n * w / 8, 1), 1, 1 }, .{ 256, 1, 1 }, &.{
        .{ .name = "G", .v = ci(group) },
        .{ .name = "MODE", .v = qat_mod.packMode(mode) },
    }, &.{.{ .name = "T", .dt = dt }}, &unpacked);

    return .{ .rows = unpacked[0], .ids = dedup[1] };
}

/// Precompiles `dsv41_topk_dedup` and `dsv41_unpack_picks_unique` before `core.seal()` so both `1x`
/// verify (`serves_rows == false`) and joined verify hit 0 late PSOs.
pub fn warmDedupPipelines(gpa: std.mem.Allocator, s: mlx.mlx_stream, head_dim: usize, act: mlx.mlx_dtype) !void {
    if (!mlx.engine.isStream(s)) return;
    if (!unpackPicksDedupFits(2, 1, 1, head_dim, 16, act)) return;
    var sc = Scope.plain(gpa, s);
    defer sc.deinit();
    const codes = try sc.zeros(&.{ 1, ci(head_dim / 2) }, .uint8);
    const scales = try sc.zeros(&.{ 1, ci(head_dim / 16) }, .uint8);
    const topk = try sc.ints(&.{ 0, 0 }, &.{ 2, 1 });
    const u = try unpackPicksDedup(&sc, codes, scales, topk, 1, .fp4_e4m3, 16, act);
    try sc_mod.evalAll(&.{ u.rows, u.ids });
}

// ── batched in-place KV ring writer ──────────────────────────────────────

/// Per-segment target for `kvRowRingBatchInPlace`.
pub const RingTarget = struct {
    ring: A,
    cap: usize,
    row: usize,
    rows: usize,
};

/// Writes `kvRow(kv)` directly into up to `KV_RING_BATCH_MAX` (8) distinct request window rings
/// in a single `launchInPlace` dispatch (chunks into ceil(n / 8) dispatches if `n > 8`).
/// Returns false when off the engine stream, any target is ineligible or aliased, or `targets.len < 2`,
/// allowing the caller to fall back cleanly to per-segment `kvRowRingInPlace`.
pub fn kvRowRingBatchInPlace(
    sc: *Scope,
    kv: A,
    w: A,
    freqs: A,
    pos: A,
    rd: usize,
    eps: f32,
    qat: bool,
    targets: []const RingTarget,
) !bool {
    if (!mlx.engine.isStream(sc.s)) return false;
    if (kv.ctx == null or w.ctx == null or freqs.ctx == null or pos.ctx == null) return false;
    if (!mlx.engine.isOurs(kv) or !mlx.engine.isOurs(w) or !mlx.engine.isOurs(freqs) or !mlx.engine.isOurs(pos)) return false;
    if (targets.len < 2) return false;
    const kv_sh = mlx.getShape(kv);
    const w_sh = mlx.getShape(w);
    const pos_sh = mlx.getShape(pos);
    const freqs_sh = mlx.getShape(freqs);
    if (kv_sh.len != 2 or w_sh.len != 1 or pos_sh.len != 1) return false;
    const L = dim(kv, 0);
    const D = dim(kv, 1);
    if (L == 0 or dim(w, 0) != D or dim(pos, 0) != L or mlx.mlx_array_dtype(pos) != .int32) return false;
    if (mlx.mlx_array_dtype(freqs) != .float32 or (rd > 0 and (freqs_sh.len != 1 or dim(freqs, 0) < rd / 2))) return false;
    if (!kernels.kvRowFits(D) or D % 8 != 0 or rd > D or rd % 2 != 0) return false;
    const dt = mlx.mlx_array_dtype(kv);
    if (mlx.mlx_array_dtype(w) != dt) return false;

    // Validate every target upfront before issuing any write so a partial failure never leaves
    // some rings updated while returning false, and verify exact disjoint coverage of `0..L`.
    const covered = try sc.a.alloc(bool, L);
    defer sc.a.free(covered);
    @memset(covered, false);
    var total_rows: usize = 0;
    for (targets, 0..) |t, i| {
        if (t.cap == 0 or t.rows == 0 or t.rows > t.cap) return false;
        if (t.row > L or t.rows > L - t.row) return false;
        if (!mlx.engine.isOurs(t.ring) or mlx.mlx_array_dtype(t.ring) != dt) return false;
        const rsh = mlx.getShape(t.ring);
        if (rsh.len != 2 or @as(usize, @intCast(rsh[0])) != t.cap or @as(usize, @intCast(rsh[1])) != D) return false;
        // Require distinct ring handles across the entire batch (no two segments targeting the same State).
        for (targets[0..i]) |prev| if (prev.ring.ctx == t.ring.ctx) return false;
        for (t.row..t.row + t.rows) |r| {
            if (covered[r]) return false;
            covered[r] = true;
        }
        total_rows += t.rows;
    }
    if (total_rows != L) return false;

    // For multi-chunk batches (`targets.len > 8`), require contiguous increasing segment row slices
    // so every chunk slices `kv` and `pos` cleanly.
    if (targets.len > KV_RING_BATCH_MAX) {
        var cursor: usize = 0;
        for (targets) |t| {
            if (t.row != cursor) return false;
            cursor += t.rows;
        }
    }

    const eps_a = try f32Const(sc, &.{eps});
    if (!mlx.engine.isOurs(eps_a)) return false;
    const tg = ((D + 3) / 4 + 31) / 32 * 32;
    const tm = [_]Tmpl{
        .{ .name = "RD", .v = ci(rd) },
        .{ .name = "D", .v = ci(D) },
        .{ .name = "QAT", .v = @intFromBool(qat) },
    };
    const dts = [_]TDtype{.{ .name = "T", .dt = dt }};

    // Pre-prepare and validate ALL chunks (slices, metadata buffers, output descriptors) BEFORE
    // mutating any ring in place so a failure in chunk 1+ can never leave chunk 0's rings mutated.
    const PreparedChunk = struct {
        is_single: bool,
        kv_chunk: A,
        pos_chunk: A,
        meta: A,
        chunk_rows: usize,
        single_ring: A,
        single_cap: usize,
        dsts: [KV_RING_BATCH_MAX]A,
        shapes: [KV_RING_BATCH_MAX][2]c_int,
    };
    const n_chunks = (targets.len + KV_RING_BATCH_MAX - 1) / KV_RING_BATCH_MAX;
    const chunks = try sc.a.alloc(PreparedChunk, n_chunks);
    defer sc.a.free(chunks);

    var seg0: usize = 0;
    var chunk_i: usize = 0;
    while (seg0 < targets.len) : (chunk_i += 1) {
        const rem = targets.len - seg0;
        if (rem == 1) {
            const t = targets[seg0];
            const kv_sub = try sc.slice(kv, 0, t.row, t.row + t.rows);
            const pos_sub = try sc.slice(pos, 0, t.row, t.row + t.rows);
            if (!mlx.engine.isOurs(kv_sub) or !mlx.engine.isOurs(pos_sub)) return false;
            chunks[chunk_i] = .{
                .is_single = true,
                .kv_chunk = kv_sub,
                .pos_chunk = pos_sub,
                .meta = sc_mod.none,
                .chunk_rows = t.rows,
                .single_ring = t.ring,
                .single_cap = t.cap,
                .dsts = undefined,
                .shapes = undefined,
            };
            seg0 += 1;
            continue;
        }
        const b = @min(KV_RING_BATCH_MAX, rem);
        const batch = targets[seg0 .. seg0 + b];
        const whole = (seg0 == 0 and b == targets.len);
        const row_base: usize = if (whole) 0 else batch[0].row;
        var chunk_rows: usize = 0;
        for (batch) |t| chunk_rows += t.rows;
        if (chunk_rows == 0 or row_base > L or chunk_rows > L - row_base) return false;

        const kv_chunk = if (whole) kv else try sc.slice(kv, 0, row_base, row_base + chunk_rows);
        const pos_chunk = if (whole) pos else try sc.slice(pos, 0, row_base, row_base + chunk_rows);

        const meta_host = try sc.a.alloc(i32, chunk_rows * 2);
        defer sc.a.free(meta_host);
        @memset(meta_host, 0);
        for (batch, 0..) |t, bi| {
            const rel0 = t.row - row_base;
            for (0..t.rows) |r| {
                meta_host[(rel0 + r) * 2] = @intCast(bi);
                meta_host[(rel0 + r) * 2 + 1] = ci(t.cap);
            }
        }
        const meta = try sc.ints(meta_host, &.{ci(meta_host.len)});
        if (!mlx.engine.isOurs(kv_chunk) or !mlx.engine.isOurs(pos_chunk) or !mlx.engine.isOurs(meta)) return false;

        // Pad unused ring output slots `b..7` with `batch[0].ring` (never indexed by the kernel since
        // `seg < b`). Because `batch[0].ring` is the same Cooler `*Tensor` handle, `launchInPlace`'s
        // sole/CoW check and `bindOut` hash-set insertions remain idempotent and one single PSO serves
        // all `b ∈ 2..8` with zero D97 late pipelines.
        var dsts: [KV_RING_BATCH_MAX]A = undefined;
        var shapes: [KV_RING_BATCH_MAX][2]c_int = undefined;
        for (0..KV_RING_BATCH_MAX) |slot| {
            const src = if (slot < b) batch[slot] else batch[0];
            dsts[slot] = src.ring;
            shapes[slot] = .{ ci(src.cap), ci(D) };
        }
        chunks[chunk_i] = .{
            .is_single = false,
            .kv_chunk = kv_chunk,
            .pos_chunk = pos_chunk,
            .meta = meta,
            .chunk_rows = chunk_rows,
            .single_ring = sc_mod.none,
            .single_cap = 0,
            .dsts = dsts,
            .shapes = shapes,
        };
        seg0 += b;
    }

    // All chunks validated and prepared; execute in-place writes.
    for (chunks, 0..) |*ch, idx| {
        if (ch.is_single) {
            if (!try kernels.kvRowRingInPlace(sc, ch.kv_chunk, w, freqs, ch.pos_chunk, rd, eps, qat, ch.single_ring, ch.single_cap)) {
                return if (idx == 0) false else error.TensorUnsupported;
            }
            continue;
        }
        var outs: [KV_RING_BATCH_MAX]OutSpec = undefined;
        for (0..KV_RING_BATCH_MAX) |slot| {
            outs[slot] = .{ .shape = &ch.shapes[slot], .dt = dt };
        }
        if (!try metal_def.launchInPlace(sc.s, &kv_row_ring_ip_batch_def, &.{ ch.kv_chunk, w, freqs, ch.pos_chunk, eps_a, ch.meta }, &outs, .{ tg, ch.chunk_rows, 1 }, .{ tg, 1, 1 }, &tm, &dts, &ch.dsts)) {
            return if (idx == 0) false else error.TensorUnsupported;
        }
    }
    return true;
}

/// Geometry and dtype specification for prewarming every `dsv41_mla_joined` Metal PSO before `core.seal()`.
pub const WarmSpec = struct {
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    o_groups: usize,
    act: mlx.mlx_dtype,
    sink_dt: mlx.mlx_dtype,
    qat_on: bool,
    attn_nax: bool,
};

/// Precompiles every joined MLA span, multi-query KV-share, compressed-KV dedup/unpack, and batched-ring
/// Metal pipeline for `spec` before `core.seal()`:
/// - unpacked single-split (`dsv41_attn_dec_nax_span` or `dsv41_attn_decode_span`), split-K
///   (`dsv41_attn_split[_nax]` + `dsv41_attn_merge_span`), and multi-query (`dsv41_attn_dec_nax_span_mq`),
/// - packed FP4 (`fp4_e4m3`, `G = 16`) single-split, split-K, and multi-query (`*_packed_span[_mq]`),
/// - `dsv41_topk_dedup` + `dsv41_unpack_picks_unique`, and
/// - `dsv41_kv_row_ring_ip_batch`.
/// Covers `--no-dspark`, `p.joined == 2`, off-plan wide runs, `--loop` short windows, and `--adaptive-tp` `o_groups`.
pub fn warmSpanPipelines(gpa: std.mem.Allocator, s: mlx.mlx_stream, spec: WarmSpec) !void {
    if (!mlx.engine.isStream(s)) return;
    const H = spec.heads;
    const D = spec.head_dim;
    const rd = spec.rope_dim;
    if (H == 0 or rd == 0 or !kernels.attnDecodeFits(D) or rd > D or rd % 2 != 0) return;
    if (spec.act != .bfloat16 and spec.act != .float32) return;
    if (spec.sink_dt != .bfloat16 and spec.sink_dt != .float32) return;

    var sc = Scope.plain(gpa, s);
    defer sc.deinit();

    const og: usize = if (spec.o_groups > 0 and H % spec.o_groups == 0) spec.o_groups else 0;
    const L: usize = 2;
    const cap: usize = 4;
    const q = try sc.zeros(&.{ ci(L), ci(H), ci(D) }, spec.act);
    const ring = try sc.zeros(&.{ ci(cap), ci(D) }, spec.act);
    const sink = try sc.zeros(&.{ 1, ci(H), 1 }, spec.sink_dt);
    const freqs = if (rd > 0) try sc.zeros(&.{ci(rd / 2)}, .float32) else sc_mod.none;

    const base_args: kernels.DecodeArgs = .{
        .q = q,
        .ring = ring,
        .sink = sink,
        .p0 = 0,
        .window = 2,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
        .freqs = freqs,
        .rd = rd,
        .qat_fp8 = spec.qat_on,
        .out_dt = spec.act,
        .groups = og,
        .nax = spec.attn_nax,
    };

    var ev: [12]A = @splat(sc_mod.none);
    var n_ev: usize = 0;

    // 1. Unpacked single-Q (`splits == 1`), split-K (`splits == 2`), and multi-Q (`total_rows > 6`).
    const dst_solo: SpanDst = .{ .into = sc_mod.none, .first = 0, .rows = L };
    ev[n_ev] = try attnDecodeSpanSplit(&sc, base_args, 1, dst_solo);
    n_ev += 1;
    ev[n_ev] = try attnDecodeSpanSplit(&sc, base_args, 2, dst_solo);
    n_ev += 1;
    if (spec.attn_nax and kernels.attnDecodeNaxFits(H, D, spec.act, spec.act, false, 0)) {
        var one = base_args;
        one.q = try sc.slice(q, 0, 0, 1);
        ev[n_ev] = try launchBatch(&sc, q, &.{ .{ .args = one, .first = 0 }, .{ .args = one, .first = 1 } }, 2, dst_solo);
        n_ev += 1;
    }
    const mq_rows: usize = SOLO_SPLIT_ROWS_MAX + L;
    if (spec.attn_nax and attnDecodeNaxSpanMqFits(L, H, D, mq_rows, 1, spec.act, spec.act, false, 0)) {
        ev[n_ev] = try attnDecodeSpanSplit(&sc, base_args, 1, .{ .into = sc_mod.none, .first = 0, .rows = mq_rows });
        n_ev += 1;
    }

    // 2. Packed FP4 (`fp4_e4m3`, `G = 16`) single-Q, split-K, and multi-Q + dedup/unpack_unique.
    const pack_group: usize = 16;
    if (D >= 64 and D % 64 == 0 and kernels.attnDecodePackedFits(D, pack_group)) {
        const ccodes = try sc.zeros(&.{ 1, ci(D / 2) }, .uint8);
        const cscales = try sc.zeros(&.{ 1, ci(D / pack_group) }, .uint8);
        const topk = try sc.ints(&.{ 0, 0 }, &.{ ci(L), 1 });
        var pk_args = base_args;
        pk_args.comp = ccodes;
        pk_args.comp_scales = cscales;
        pk_args.comp_n = 1;
        pk_args.pack_mode = .fp4_e4m3;
        pk_args.pack_group = pack_group;
        pk_args.topk = topk;
        ev[n_ev] = try attnDecodeSpanSplit(&sc, pk_args, 1, dst_solo);
        n_ev += 1;
        ev[n_ev] = try attnDecodeSpanSplit(&sc, pk_args, 2, dst_solo);
        n_ev += 1;
        if (spec.attn_nax and attnDecodeNaxSpanMqFits(L, H, D, mq_rows, 1, spec.act, spec.act, true, pack_group)) {
            ev[n_ev] = try attnDecodeSpanSplit(&sc, pk_args, 1, .{ .into = sc_mod.none, .first = 0, .rows = mq_rows });
            n_ev += 1;
        }
        if (unpackPicksDedupFits(L, 1, 1, D, pack_group, spec.act)) {
            const u = try unpackPicksDedup(&sc, ccodes, cscales, topk, 1, .fp4_e4m3, pack_group, spec.act);
            ev[n_ev] = u.rows;
            n_ev += 1;
            ev[n_ev] = u.ids;
            n_ev += 1;
        }
    }

    // 3. Batched in-place KV window ring writer.
    if (kernels.kvRowFits(D) and D % 8 == 0) {
        const kv = try sc.zeros(&.{ ci(L), ci(D) }, spec.act);
        const w = try sc.zeros(&.{ci(D)}, spec.act);
        const pos = try sc.ints(&.{ 0, 0 }, &.{ci(L)});
        const r0 = try sc.zeros(&.{ ci(cap), ci(D) }, spec.act);
        const r1 = try sc.zeros(&.{ ci(cap), ci(D) }, spec.act);
        const fr_kv = if (rd > 0) freqs else try sc.zeros(&.{1}, .float32);
        const targets = [_]RingTarget{
            .{ .ring = r0, .cap = cap, .row = 0, .rows = 1 },
            .{ .ring = r1, .cap = cap, .row = 1, .rows = 1 },
        };
        if (try kvRowRingBatchInPlace(&sc, kv, w, fr_kv, pos, rd, 1e-6, spec.qat_on, &targets)) {
            ev[n_ev] = r0;
            n_ev += 1;
            ev[n_ev] = r1;
            n_ev += 1;
        }
    }
    try sc_mod.evalAll(ev[0..n_ev]);
}

// ── Tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

test "dsv41_mla_joined: comptime Metal source derivations contain expected span/batch patches" {
    try testing.expect(std.mem.indexOf(u8, ATTN_DEC_SPAN_SOURCE, "dsv41_head_at(meta[7] + i, h, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, ATTN_DEC_PACKED_SPAN_SOURCE, "dsv41_head_at(meta[7] + i, h, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, ATTN_MERGE_SPAN_SOURCE, "dsv41_head_at(meta[7] + i, h, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, ATTN_DEC_NAX_SPAN_SOURCE, "dsv41_head_at(meta[7] + l, head, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, ATTN_DEC_NAX_PACKED_SPAN_SOURCE, "dsv41_head_at(meta[7] + l, head, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, ATTN_DEC_SMAT_SPAN_SOURCE, "dsv41_head_at(meta[7] + l, head, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, ATTN_DEC_SMAT_PACKED_SPAN_SOURCE, "dsv41_head_at(meta[7] + l, head, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, ATTN_DEC_NAX_SPAN_MQ_SOURCE, "dsv41_head_at(meta[7] + ql, head, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, ATTN_DEC_NAX_PACKED_SPAN_MQ_SOURCE, "dsv41_e2m1_half4") != null);
    try testing.expect(std.mem.indexOf(u8, TOPK_DEDUP_SOURCE, "simd_prefix_inclusive_sum") != null);
    try testing.expect(std.mem.indexOf(u8, UNPACK_PICKS_UNIQUE_SOURCE, "if (r >= u_n) {") != null);
    try testing.expect(std.mem.indexOf(u8, UNPACK_PICKS_UNIQUE_SOURCE, "if (u_n == 0u && r == 0u)") != null);
    try testing.expect(std.mem.indexOf(u8, KV_ROW_RING_IP_BATCH_SOURCE, "const int seg = meta[l * 2];") != null);
    try testing.expect(std.mem.indexOf(u8, KV_ROW_RING_IP_BATCH_SOURCE, "case 7: rout = r7; break;") != null);
}

test "dsv41_mla_joined: attnDecodeNaxSpanMqFits & unpackPicksDedupFits enforce 1x guardrails and geometry bounds" {
    // 1x single-stream & L == 1 guardrails: never engage MQ when total_rows <= 6, L < 2, or eff_splits > 1.
    try testing.expect(!attnDecodeNaxSpanMqFits(1, 64, 512, 32, 1, .bfloat16, .bfloat16, false, 0));
    try testing.expect(!attnDecodeNaxSpanMqFits(4, 64, 512, 6, 1, .bfloat16, .bfloat16, false, 0));
    try testing.expect(!attnDecodeNaxSpanMqFits(4, 64, 512, 32, 2, .bfloat16, .bfloat16, false, 0));
    try testing.expect(!attnDecodeNaxSpanMqFits(4, 64, 128, 32, 1, .bfloat16, .bfloat16, false, 0));
    try testing.expect(!attnDecodeNaxSpanMqFits(4, 64, 512, 32, 1, .float32, .float32, false, 0));

    // unpackPicksDedupFits bounds: L >= 2, L*K <= 4096, nc < 2^20, width % 8 == 0, group % 8 == 0.
    try testing.expect(!unpackPicksDedupFits(1, 512, 1024, 512, 16, .bfloat16));
    try testing.expect(unpackPicksDedupFits(2, 512, 1024, 512, 16, .bfloat16));
    try testing.expect(unpackPicksDedupFits(6, 512, 65536, 512, 16, .bfloat16));
    try testing.expect(unpackPicksDedupFits(8, 512, DEDUP_MAX_NC - 1, 512, 16, .float32));
    try testing.expect(!unpackPicksDedupFits(8, 512, DEDUP_MAX_NC, 512, 16, .bfloat16));
    try testing.expect(!unpackPicksDedupFits(9, 512, 1024, 512, 16, .bfloat16));
    try testing.expect(!unpackPicksDedupFits(2, 2049, 1024, 512, 16, .bfloat16));
    try testing.expect(!unpackPicksDedupFits(2, 512, 1024, 512, 16, .float16));
}

test "dsv41_mla_joined: effectiveSplits pins concurrency cap across total_rows x k_len (NAX + SIMD)" {
    const H: usize = 64;
    const rows_grid = [_]usize{ 1, 4, 6, 8, 16, 24, 32 };
    const klen_grid = [_]usize{ 512, 4096, 32768, 131072 };

    // NAX (H = 64 -> head_blocks = 4):
    // - total_rows <= 6: 100% unchanged vs solo (4 at k_len=512, 16 at k_len>=4096).
    // - total_rows = 8: capped to 2 splits (64 TGs across 64 cores, 2x less pacc traffic).
    // - total_rows >= 16: capped to 1 split for k_len < 16k (0 pacc, 0 merge) and 2 for k_len >= 16k.
    const want_nax = [rows_grid.len][klen_grid.len]usize{
        .{ 4, 16, 16, 16 }, // total_rows = 1
        .{ 4, 16, 16, 16 }, // total_rows = 4
        .{ 4, 16, 16, 16 }, // total_rows = 6
        .{ 2, 2, 2, 2 }, // total_rows = 8
        .{ 1, 1, 2, 2 }, // total_rows = 16
        .{ 1, 1, 2, 2 }, // total_rows = 24
        .{ 1, 1, 2, 2 }, // total_rows = 32
    };
    // SIMD (H = 64 -> 64 TGs/row):
    // - total_rows <= 6: 100% unchanged vs solo (`attnSplits`: 3 at 512, 8 at >= 4096).
    // - total_rows >= 8: 512+ TGs already saturate GPU -> 1 split for k_len < 16k, 2 for k_len >= 16k.
    const want_simd = [rows_grid.len][klen_grid.len]usize{
        .{ 3, 8, 8, 8 }, // total_rows = 1
        .{ 3, 8, 8, 8 }, // total_rows = 4
        .{ 3, 8, 8, 8 }, // total_rows = 6
        .{ 1, 1, 2, 2 }, // total_rows = 8
        .{ 1, 1, 2, 2 }, // total_rows = 16
        .{ 1, 1, 2, 2 }, // total_rows = 24
        .{ 1, 1, 2, 2 }, // total_rows = 32
    };

    for (rows_grid, 0..) |tr, ri| {
        for (klen_grid, 0..) |kl, ki| {
            try testing.expectEqual(want_nax[ri][ki], effectiveSplits(kl, tr, H, true));
            try testing.expectEqual(want_simd[ri][ki], effectiveSplits(kl, tr, H, false));
        }
    }

    // DSv4.1 live window-only (128) & sparse (128 + 512 = 640) layers, tiny context (64), and 16k boundary.
    try testing.expectEqual(@as(usize, 1), effectiveSplits(64, 1, H, true));
    try testing.expectEqual(@as(usize, 1), effectiveSplits(64, 32, H, true));
    try testing.expectEqual(@as(usize, 1), effectiveSplits(128, 1, H, true));
    try testing.expectEqual(@as(usize, 4), effectiveSplits(640, 6, H, true));
    try testing.expectEqual(@as(usize, 1), effectiveSplits(128, 8, H, true));
    try testing.expectEqual(@as(usize, 2), effectiveSplits(640, 8, H, true));
    try testing.expectEqual(@as(usize, 1), effectiveSplits(128, 16, H, true));
    try testing.expectEqual(@as(usize, 1), effectiveSplits(640, 32, H, true));
    try testing.expectEqual(@as(usize, 1), effectiveSplits(LONG_KV_SPLIT_MIN_LEN - 1, 16, H, true));
    try testing.expectEqual(@as(usize, 2), effectiveSplits(LONG_KV_SPLIT_MIN_LEN, 16, H, true));
}

test "dsv41_mla_joined: effectiveSplits preserves exact 1x solo guardrail and TP head-slice occupancy" {
    // 1x single-stream guardrail: total_rows <= 6 must match solo kernels.attnDecode across head counts.
    for ([_]usize{ 16, 32, 64 }) |heads| {
        const hb = heads / 16;
        for ([_]usize{ 1, 2, 4, 6 }) |tr| {
            for ([_]usize{ 64, 128, 512, 640, 4096, 32768, 131072 }) |kl| {
                const raw_nax = kernels.attnNaxSplits(kl);
                const solo_nax = if (raw_nax > 1) @max(raw_nax, @min(@as(usize, 16), (@as(usize, 16) + hb - 1) / hb)) else raw_nax;
                try testing.expectEqual(solo_nax, effectiveSplits(kl, tr, heads, true));
                try testing.expectEqual(kernels.attnSplits(kl), effectiveSplits(kl, tr, heads, false));
            }
        }
    }

    // Narrow-head TP=2 slice (H = 32 -> head_blocks = 2): scales splits down smoothly to keep >= 64 TGs.
    try testing.expectEqual(@as(usize, 4), effectiveSplits(640, 8, 32, true));
    try testing.expectEqual(@as(usize, 2), effectiveSplits(640, 16, 32, true));
    try testing.expectEqual(@as(usize, 1), effectiveSplits(640, 32, 32, true));
    try testing.expectEqual(@as(usize, 2), effectiveSplits(32768, 32, 32, true));
}

test "dsv41_mla_joined: metallib catalog resolves all 6 span and batch specs and rejects OOB" {
    const catalog = @import("../metallib_catalog.zig");
    var res: catalog.Resolved = undefined;

    const dec_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "comp", .dtype = .bfloat16 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    const dec_targs = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
        .{ .name = "OG", .value = .{ .int = 8 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_decode_span", &dec_ins, &.{.bfloat16}, &dec_targs, &res));

    var dec_bad = dec_targs;
    dec_bad[0].value = .{ .int = 544 };
    try testing.expect(!catalog.resolve("dsv41_attn_decode_span", &dec_ins, &.{.bfloat16}, &dec_bad, &res));

    const dec_pk_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "ccodes", .dtype = .uint8 },
        .{ .name = "cscales", .dtype = .uint8 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    const dec_pk_targs = dec_targs ++ [_]catalog.RuntimeTarg{
        .{ .name = "G", .value = .{ .int = 16 } },
        .{ .name = "MODE", .value = .{ .int = 2 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_decode_packed_span", &dec_pk_ins, &.{.bfloat16}, &dec_pk_targs, &res));

    const merge_ins = [_]catalog.RuntimeInput{
        .{ .name = "pacc", .dtype = .float32 },
        .{ .name = "pm", .dtype = .float32 },
        .{ .name = "pl", .dtype = .float32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    const merge_targs = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
        .{ .name = "OG", .value = .{ .int = 8 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_merge_span", &merge_ins, &.{.bfloat16}, &merge_targs, &res));
    try testing.expect(catalog.resolve("dsv41_attn_merge_span_ms4", &merge_ins, &.{.bfloat16}, &merge_targs, &res));
    var merge_bf_sink = merge_ins;
    merge_bf_sink[3].dtype = .bfloat16;
    var merge_f32_out = merge_targs;
    merge_f32_out[4].value = .{ .dtype = .float32 };
    try testing.expect(catalog.resolve("dsv41_attn_merge_span_ms4", &merge_bf_sink, &.{.float32}, &merge_f32_out, &res));

    const ms4_split_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring0", .dtype = .bfloat16 },
        .{ .name = "comp0", .dtype = .bfloat16 },
        .{ .name = "topk0", .dtype = .int32 },
        .{ .name = "ring1", .dtype = .bfloat16 },
        .{ .name = "comp1", .dtype = .bfloat16 },
        .{ .name = "topk1", .dtype = .int32 },
        .{ .name = "ring2", .dtype = .bfloat16 },
        .{ .name = "comp2", .dtype = .bfloat16 },
        .{ .name = "topk2", .dtype = .int32 },
        .{ .name = "ring3", .dtype = .bfloat16 },
        .{ .name = "comp3", .dtype = .bfloat16 },
        .{ .name = "topk3", .dtype = .int32 },
        .{ .name = "rows", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
    };
    for ([_]i32{ 256, 512 }) |d_ms4| {
        const ms4_targs = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = d_ms4 } },
            .{ .name = "HB", .value = .{ .int = 16 } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .int = 16 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expect(catalog.resolve("dsv41_attn_split_nax_ms4", &ms4_split_ins, &.{ .float32, .float32, .float32 }, &ms4_targs, &res));
    }
    const ms4_bad_targs = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 544 } },
        .{ .name = "HB", .value = .{ .int = 16 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .int = 16 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    try testing.expect(!catalog.resolve("dsv41_attn_split_nax_ms4", &ms4_split_ins, &.{ .float32, .float32, .float32 }, &ms4_bad_targs, &res));

    const nax_targs = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "HB", .value = .{ .int = 16 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .int = 16 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
        .{ .name = "OG", .value = .{ .int = 8 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_dec_nax_span", &dec_ins, &.{.bfloat16}, &nax_targs, &res));

    const nax_pk_targs = nax_targs ++ [_]catalog.RuntimeTarg{
        .{ .name = "G", .value = .{ .int = 16 } },
        .{ .name = "MODE", .value = .{ .int = 2 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_dec_nax_packed_span", &dec_pk_ins, &.{.bfloat16}, &nax_pk_targs, &res));
    try testing.expect(catalog.resolve("dsv41_attn_dec_smat_span", &dec_ins, &.{.bfloat16}, &nax_targs, &res));
    try testing.expect(catalog.resolve("dsv41_attn_dec_smat_packed_span", &dec_pk_ins, &.{.bfloat16}, &nax_pk_targs, &res));

    // Multi-query NAX span specs (`D=512, NSG=16` and `D=256, NSG=8`), plus mismatched NSG rejection.
    const nax_mq_512 = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "HB", .value = .{ .int = 16 } },
        .{ .name = "NSG", .value = .{ .int = 16 } },
        .{ .name = "KT", .value = .{ .int = 16 } },
        .{ .name = "QB", .value = .{ .int = 2 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
        .{ .name = "OG", .value = .{ .int = 8 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_dec_nax_span_mq", &dec_ins, &.{.bfloat16}, &nax_mq_512, &res));
    const nax_mq_pk_512 = nax_mq_512 ++ [_]catalog.RuntimeTarg{
        .{ .name = "G", .value = .{ .int = 16 } },
        .{ .name = "MODE", .value = .{ .int = 2 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_dec_nax_packed_span_mq", &dec_pk_ins, &.{.bfloat16}, &nax_mq_pk_512, &res));

    var nax_mq_256 = nax_mq_512;
    nax_mq_256[0].value = .{ .int = 256 };
    nax_mq_256[2].value = .{ .int = 8 };
    try testing.expect(catalog.resolve("dsv41_attn_dec_nax_span_mq", &dec_ins, &.{.bfloat16}, &nax_mq_256, &res));

    var nax_mq_bad = nax_mq_512;
    nax_mq_bad[2].value = .{ .int = 8 }; // D=512 requires NSG=16
    try testing.expect(!catalog.resolve("dsv41_attn_dec_nax_span_mq", &dec_ins, &.{.bfloat16}, &nax_mq_bad, &res));

    const dedup_ins = [_]catalog.RuntimeInput{
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "meta", .dtype = .int32 },
    };
    try testing.expect(catalog.resolve("dsv41_topk_dedup", &dedup_ins, &.{ .int32, .int32, .int32 }, &.{}, &res));

    const upk_u_ins = [_]catalog.RuntimeInput{
        .{ .name = "codes", .dtype = .uint8 },
        .{ .name = "scales", .dtype = .uint8 },
        .{ .name = "u_ids", .dtype = .int32 },
        .{ .name = "u_count", .dtype = .int32 },
    };
    const upk_u_targs = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "G", .value = .{ .int = 16 } },
        .{ .name = "MODE", .value = .{ .int = 2 } },
    };
    try testing.expect(catalog.resolve("dsv41_unpack_picks_unique", &upk_u_ins, &.{.bfloat16}, &upk_u_targs, &res));

    const kv_ins = [_]catalog.RuntimeInput{
        .{ .name = "kx", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "freqs", .dtype = .float32 },
        .{ .name = "pos", .dtype = .int32 },
        .{ .name = "eps", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
    };
    const kv_outs = [_]catalog.Dtype{ .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16 };
    const kv_targs = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
    };
    try testing.expect(catalog.resolve("dsv41_kv_row_ring_ip_batch", &kv_ins, &kv_outs, &kv_targs, &res));
}

fn makeBf16(sc: *Scope, rnd: std.Random, shape: []const c_int, spread: f32) !A {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try sc.a.alloc(f32, n);
    defer sc.a.free(v);
    for (v) |*x| x.* = (rnd.float(f32) * 2.0 - 1.0) * spread;
    return sc.astype(try sc.floats(v, shape), .bfloat16);
}

fn makeF32(sc: *Scope, rnd: std.Random, shape: []const c_int, spread: f32) !A {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try sc.a.alloc(f32, n);
    defer sc.a.free(v);
    for (v) |*x| x.* = (rnd.float(f32) * 2.0 - 1.0) * spread;
    return sc.floats(v, shape);
}

test "dsv41_mla_joined: attnDecodeSpan matches per-segment attnDecode + concat bit-identically (SIMD + NAX, single + split-K)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0x9100);
    const rnd = prng.random();

    const H: usize = 32;
    const D: usize = 256;
    const rd: usize = 64;
    const og: usize = 4;
    const window: usize = 64;
    const cap: usize = 80;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const seg_rows = [_]usize{ 1, 2, 2, 1 };
    const seg_p0s = [_]usize{ 5, 40, 120, 200 };
    const total_rows: usize = 6;

    const sink = try makeF32(&sc, rnd, &.{ 1, H, 1 }, 0.5);
    const freqs = try makeF32(&sc, rnd, &.{rd / 2}, 0.05);
    const q_all = try makeBf16(&sc, rnd, &.{ total_rows, H, D }, 0.5);

    var rings: [seg_rows.len]A = undefined;
    var comps: [seg_rows.len]A = undefined;
    var topks: [seg_rows.len]A = undefined;
    for (0..seg_rows.len) |i| {
        rings[i] = try makeBf16(&sc, rnd, &.{ cap, D }, 0.5);
        // Segment 0 has K=0 (window-only, splits=1); segments 1..3 have K=200 (exercises split-K merge).
        const K: usize = if (i == 0) 0 else 200;
        comps[i] = if (K > 0) try makeBf16(&sc, rnd, &.{ 240, D }, 0.5) else sc_mod.none;
        if (K > 0) {
            const p = try sc.a.alloc(i32, seg_rows[i] * K);
            defer sc.a.free(p);
            for (p, 0..) |*v, j| v.* = if (j % 17 == 0) -1 else @intCast((j * 7 + i * 13) % 240);
            topks[i] = try sc.ints(p, &.{ ci(seg_rows[i]), ci(K) });
        } else {
            topks[i] = sc_mod.none;
        }
    }

    const modes = [_]bool{ false, nax_gate.verifyQmmNaxAvailable() };
    for (modes) |use_nax| {
        for ([_]usize{ og, 0 }) |groups| {
            var ref_parts: [seg_rows.len]A = undefined;
            var span_out: A = sc_mod.none;
            var row_off: usize = 0;
            for (0..seg_rows.len) |i| {
                const q_i = try sc.slice(q_all, 0, row_off, row_off + seg_rows[i]);
                var grouped_ref = false;
                var grouped_span = false;
                const args: kernels.DecodeArgs = .{
                    .q = q_i,
                    .ring = rings[i],
                    .comp = comps[i],
                    .topk = topks[i],
                    .sink = sink,
                    .p0 = seg_p0s[i],
                    .window = window,
                    .scale = scale,
                    .freqs = freqs,
                    .rd = rd,
                    .qat_fp8 = true,
                    .out_dt = .bfloat16,
                    .groups = groups,
                    .grouped = &grouped_ref,
                    .nax = use_nax,
                };
                ref_parts[i] = try kernels.attnDecode(&sc, args);
                try testing.expectEqual(groups > 0, grouped_ref);

                var span_args = args;
                span_args.grouped = &grouped_span;
                const out = try attnDecodeSpan(&sc, span_args, .{ .into = span_out, .first = row_off, .rows = total_rows });
                try testing.expectEqual(groups > 0, grouped_span);
                if (span_out.ctx == null) span_out = out;
                row_off += seg_rows[i];
            }
            const ref_cat = try sc.concat(&ref_parts, if (groups > 0) 1 else 0);
            const got_f = try sc_mod.hostF32(try sc.astype(span_out, .float32));
            const ref_f = try sc_mod.hostF32(try sc.astype(ref_cat, .float32));
            try testing.expectEqualSlices(f32, ref_f, got_f);
        }
    }

    if (nax_gate.verifyQmmNaxAvailable()) {
        // Reverse the bindings independently of the output rows. Four-slot MS4
        // caps splits to `batchSplits(8, 4, 6, 32) == 6`, so compare bit-identically
        // against the matching 6-split span and numerically against the 8-split span.
        const ms4_splits = batchSplits(8, 4, total_rows, H);
        try testing.expectEqual(@as(usize, 6), ms4_splits);
        var slots: [4]SpanSlot = undefined;
        var solo_exact = sc_mod.none;
        var solo_default = sc_mod.none;
        var first: usize = 0;
        for (seg_rows, 0..) |n, i| {
            const args: kernels.DecodeArgs = .{
                .q = try sc.slice(q_all, 0, first, first + n),
                .ring = rings[i],
                .comp = if (i == 0) rings[1] else comps[i],
                .topk = if (i == 0) try sc.ints(&.{ 4, 8, 13, -1, 5, 20, 35, 1, 2, 6, 9, 21, 0, 7, 11, 16, 18 }, &.{ 1, 17 }) else topks[i],
                .sink = sink,
                .p0 = seg_p0s[i],
                .window = window,
                .scale = scale,
                .freqs = freqs,
                .rd = rd,
                .qat_fp8 = true,
                .out_dt = .bfloat16,
                .groups = og,
                .nax = true,
            };
            slots[3 - i] = .{ .args = args, .first = first };
            solo_exact = try attnDecodeSpanSplit(&sc, args, ms4_splits, .{ .into = solo_exact, .first = first, .rows = total_rows });
            solo_default = try attnDecodeSpan(&sc, args, .{ .into = solo_default, .first = first, .rows = total_rows });
            first += n;
        }
        const batch = try decodeBatch(&sc, q_all, &slots);
        const got = try sc_mod.hostF32(try sc.astype(batch, .float32));
        const ref_exact = try sc_mod.hostF32(try sc.astype(solo_exact, .float32));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_exact), std.mem.sliceAsBytes(got));
        const ref_default = try sc_mod.hostF32(try sc.astype(solo_default, .float32));
        var peak: f64 = 1e-6;
        var max_diff: f64 = 0.0;
        for (ref_default, got) |a_val, b_val| {
            try testing.expect(!std.math.isNan(b_val) and !std.math.isInf(b_val));
            peak = @max(peak, @abs(@as(f64, a_val)));
            max_diff = @max(max_diff, @abs(@as(f64, a_val) - @as(f64, b_val)));
        }
        try testing.expect(max_diff / peak <= 0.015);
    }

    // Opt-in non-NAX SMAT (`attn_smat_override = true` on `device.simdOnly()`): solo `attnDecode`
    // and joined `attnDecodeSpan` must execute SMAT identically (bit-exact across single + split-K, unpacked + packed).
    {
        const device = @import("sushi_device");
        const simd_prof = device.withProfile(device.simdOnly());
        defer simd_prof.end();
        const prev_smat = kernels.attn_smat_override;
        kernels.attn_smat_override = true;
        defer kernels.attn_smat_override = prev_smat;

        try testing.expect(kernels.attnDecodeSmatFits(H, D, .bfloat16, .bfloat16, false, 0));
        try testing.expect(kernels.attnDecodeSmatFits(H, D, .bfloat16, .bfloat16, true, 16));

        var p_codes: [seg_rows.len]A = undefined;
        var p_scales: [seg_rows.len]A = undefined;
        for (0..seg_rows.len) |i| {
            if (comps[i].ctx != null) {
                const pk = try qat_mod.packFp4(&sc, comps[i], .fp4_e4m3, 16);
                p_codes[i] = pk.codes;
                p_scales[i] = pk.scales;
            } else {
                p_codes[i] = sc_mod.none;
                p_scales[i] = sc_mod.none;
            }
        }
        for ([_]bool{ false, true }) |packed_mode| {
            for ([_]usize{ og, 0 }) |groups| {
                var ref_parts: [seg_rows.len]A = undefined;
                var span_out: A = sc_mod.none;
                var row_off: usize = 0;
                for (0..seg_rows.len) |i| {
                    const q_i = try sc.slice(q_all, 0, row_off, row_off + seg_rows[i]);
                    const args: kernels.DecodeArgs = .{
                        .q = q_i,
                        .ring = rings[i],
                        .comp = if (packed_mode) p_codes[i] else comps[i],
                        .comp_scales = if (packed_mode) p_scales[i] else sc_mod.none,
                        .pack_mode = .fp4_e4m3,
                        .pack_group = if (packed_mode) 16 else 0,
                        .topk = topks[i],
                        .sink = sink,
                        .p0 = seg_p0s[i],
                        .window = window,
                        .scale = scale,
                        .freqs = freqs,
                        .rd = rd,
                        .qat_fp8 = true,
                        .out_dt = .bfloat16,
                        .groups = groups,
                        .nax = false,
                    };
                    ref_parts[i] = try kernels.attnDecode(&sc, args);
                    const out = try attnDecodeSpan(&sc, args, .{ .into = span_out, .first = row_off, .rows = total_rows });
                    if (span_out.ctx == null) span_out = out;
                    row_off += seg_rows[i];
                }
                const ref_cat = try sc.concat(&ref_parts, if (groups > 0) 1 else 0);
                const got_f = try sc_mod.hostF32(try sc.astype(span_out, .float32));
                const ref_f = try sc_mod.hostF32(try sc.astype(ref_cat, .float32));
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_f), std.mem.sliceAsBytes(got_f));
            }
        }
    }
}

test "dsv41_mla_joined: kvRowRingBatchInPlace matches per-segment kvRowRingInPlace across n=2,5,8" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0x9500);
    const rnd = prng.random();

    const D: usize = 512;
    const rd: usize = 64;
    const eps: f32 = 1e-6;
    const w = try makeBf16(&sc, rnd, &.{D}, 0.5);
    const freqs = try makeF32(&sc, rnd, &.{rd / 2}, 0.05);

    for ([_]usize{ 2, 5, 8 }) |n| {
        const seg_w = [_]usize{ 1, 3, 2, 1, 4, 2, 1, 3 };
        const seg_cap = [_]usize{ 32, 48, 32, 64, 32, 40, 32, 48 };
        const seg_p0 = [_]usize{ 0, 46, 31, 63, 129, 39, 10, 95 };
        var total_rows: usize = 0;
        for (0..n) |i| total_rows += seg_w[i];

        const kv_all = try makeBf16(&sc, rnd, &.{ ci(total_rows), ci(D) }, 0.5);
        var pos_host: [32]i32 = undefined;
        var row_off: usize = 0;
        for (0..n) |i| {
            for (0..seg_w[i]) |r| pos_host[row_off + r] = @intCast(seg_p0[i] + r);
            row_off += seg_w[i];
        }
        const pos_all = try sc.ints(pos_host[0..total_rows], &.{ci(total_rows)});

        var ref_rings: [8]A = undefined;
        var got_rings: [8]A = undefined;
        var targets: [8]RingTarget = undefined;
        row_off = 0;
        for (0..n) |i| {
            const init_r = try makeBf16(&sc, rnd, &.{ ci(seg_cap[i]), D }, 0.5);
            ref_rings[i] = try sc.contiguous(init_r);
            got_rings[i] = try sc.contiguous(init_r);
            targets[i] = .{ .ring = got_rings[i], .cap = seg_cap[i], .row = row_off, .rows = seg_w[i] };

            const ok_ref = try kernels.kvRowRingInPlace(
                &sc,
                try sc.slice(kv_all, 0, row_off, row_off + seg_w[i]),
                w,
                freqs,
                try sc.slice(pos_all, 0, row_off, row_off + seg_w[i]),
                rd,
                eps,
                true,
                ref_rings[i],
                seg_cap[i],
            );
            try testing.expect(ok_ref);
            row_off += seg_w[i];
        }

        const ok_batch = try kvRowRingBatchInPlace(&sc, kv_all, w, freqs, pos_all, rd, eps, true, targets[0..n]);
        try testing.expect(ok_batch);

        for (0..n) |i| {
            const rf = try sc_mod.hostF32(try sc.astype(ref_rings[i], .float32));
            const gf = try sc_mod.hostF32(try sc.astype(got_rings[i], .float32));
            try testing.expectEqualSlices(f32, rf, gf);
        }
    }
}

test "dsv41_mla_joined: denseF32x stays width-exact up to L=32 (JOINED_NARROW_ROWS)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0x9800);
    const rnd = prng.random();
    const K: usize = 512;
    const N: usize = 32;
    const w = try makeBf16(&sc, rnd, &.{ ci(N), ci(K) }, 0.2);
    for ([_]usize{ 17, 24, 32 }) |L| {
        const x = try makeBf16(&sc, rnd, &.{ ci(L), ci(K) }, 1.0);
        const batch_f = try sc_mod.hostF32(try sc.astype(try kernels.denseF32x(&sc, x, w), .float32));
        for ([_]usize{ 0, L / 2, L - 1 }) |r| {
            const solo_f = try sc_mod.hostF32(try sc.astype(try kernels.denseF32x(&sc, try sc.slice(x, 0, r, r + 1), w), .float32));
            try testing.expectEqualSlices(f32, solo_f, batch_f[r * N ..][0..N]);
        }
    }
}

test "dsv41_mla_joined: warmSpanPipelines precompiles single-split, split-K merge, and batched KV ring PSOs" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();

    const spec: WarmSpec = .{
        .heads = 32,
        .head_dim = 256,
        .rope_dim = 64,
        .o_groups = 4,
        .act = .bfloat16,
        .sink_dt = .float32,
        .qat_on = true,
        .attn_nax = nax_gate.verifyQmmNaxAvailable(),
    };
    try warmSpanPipelines(testing.allocator, s, spec);
    const after_warm = core.pipelines;

    // A second warm and direct launches across splits=1, splits=2, and n=3 batched ring write must compile 0 new PSOs.
    try warmSpanPipelines(testing.allocator, s, spec);
    try testing.expectEqual(after_warm, core.pipelines);

    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const q = try sc.zeros(&.{ 3, 32, 256 }, .bfloat16);
    const ring = try sc.zeros(&.{ 96, 256 }, .bfloat16);
    const sink = try sc.zeros(&.{ 1, 32, 1 }, .float32);
    const freqs = try sc.zeros(&.{32}, .float32);
    const args: kernels.DecodeArgs = .{
        .q = q,
        .ring = ring,
        .sink = sink,
        .p0 = 0,
        .window = 4,
        .scale = 1.0 / 16.0,
        .freqs = freqs,
        .rd = 64,
        .qat_fp8 = true,
        .out_dt = .bfloat16,
        .groups = 4,
        .nax = spec.attn_nax,
    };
    if (spec.attn_nax) {
        var slots: [3]SpanSlot = undefined;
        for (&slots, 0..) |*slot, i| {
            var one = args;
            one.q = try sc.slice(q, 0, i, i + 1);
            if (i == 2) one.window = 96;
            slot.* = .{ .args = one, .first = i };
        }
        const batch = try decodeBatch(&sc, q, &slots);
        try sc_mod.evalAll(&.{batch});
        try testing.expectEqual(after_warm, core.pipelines);
    }
    const o1 = try attnDecodeSpanSplit(&sc, args, 1, .{ .into = sc_mod.none, .first = 0, .rows = 3 });
    const o2 = try attnDecodeSpanSplit(&sc, args, 2, .{ .into = sc_mod.none, .first = 0, .rows = 3 });
    const o_mq = try attnDecodeSpanSplit(&sc, args, 1, .{ .into = sc_mod.none, .first = 0, .rows = 16 });
    const ccodes = try sc.zeros(&.{ 4, 128 }, .uint8);
    const cscales = try sc.zeros(&.{ 4, 16 }, .uint8);
    const topk = try sc.ints(&.{ 0, 1, 1, 2, 2, 3 }, &.{ 3, 2 });
    var pk_args = args;
    pk_args.comp = ccodes;
    pk_args.comp_scales = cscales;
    pk_args.comp_n = 4;
    pk_args.pack_mode = .fp4_e4m3;
    pk_args.pack_group = 16;
    pk_args.topk = topk;
    const p1 = try attnDecodeSpanSplit(&sc, pk_args, 1, .{ .into = sc_mod.none, .first = 0, .rows = 3 });
    const p2 = try attnDecodeSpanSplit(&sc, pk_args, 2, .{ .into = sc_mod.none, .first = 0, .rows = 3 });
    const p_mq = try attnDecodeSpanSplit(&sc, pk_args, 1, .{ .into = sc_mod.none, .first = 0, .rows = 16 });
    const upk = try unpackPicksDedup(&sc, ccodes, cscales, topk, 4, .fp4_e4m3, 16, .bfloat16);
    const kv = try sc.zeros(&.{ 3, 256 }, .bfloat16);
    const w = try sc.zeros(&.{256}, .bfloat16);
    const pos = try sc.ints(&.{ 0, 1, 2 }, &.{3});
    const r0 = try sc.zeros(&.{ 8, 256 }, .bfloat16);
    const r1 = try sc.zeros(&.{ 8, 256 }, .bfloat16);
    const r2 = try sc.zeros(&.{ 8, 256 }, .bfloat16);
    const targets = [_]RingTarget{
        .{ .ring = r0, .cap = 8, .row = 0, .rows = 1 },
        .{ .ring = r1, .cap = 8, .row = 1, .rows = 1 },
        .{ .ring = r2, .cap = 8, .row = 2, .rows = 1 },
    };
    try testing.expect(try kvRowRingBatchInPlace(&sc, kv, w, freqs, pos, 64, 1e-6, true, &targets));
    try sc_mod.evalAll(&.{ o1, o2, o_mq, p1, p2, p_mq, upk.rows, upk.ids, r0, r1, r2 });
    try testing.expectEqual(after_warm, core.pipelines);
}

test "dsv41_mla_joined: unpackPicksDedup matches qat.unpackPicks bit-identically across L=2..6, overlaps, holes, and OOB" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0x9a10);
    const rnd = prng.random();
    const nc: usize = 320;
    const D: usize = 512;
    const raw = try qat_mod.qat(&sc, try makeBf16(&sc, rnd, &.{ ci(nc), ci(D) }, 2.0), .fp4_e4m3, 16);
    const pk = try qat_mod.packFp4(&sc, raw, .fp4_e4m3, 16);

    for ([_]usize{ 2, 3, 4, 5, 6 }) |L| {
        const K: usize = 128;
        const host_ids = try sc.a.alloc(i32, L * K);
        defer sc.a.free(host_ids);
        // Heavy cross-row overlap (~85%), plus holes (-1) and an all-hole row when L==5.
        for (0..L) |l| {
            for (0..K) |k| {
                if (L == 5 and l == 3) {
                    host_ids[l * K + k] = -1;
                } else if (k % 19 == 0) {
                    host_ids[l * K + k] = -1;
                } else if (k < 108) {
                    host_ids[l * K + k] = @intCast((k * 3) % nc);
                } else {
                    host_ids[l * K + k] = @intCast((k * 3 + l * 7) % nc);
                }
            }
        }
        const topk = try sc.ints(host_ids, &.{ ci(L), ci(K) });
        const ref = try qat_mod.unpackPicks(&sc, pk.codes, pk.scales, topk, .fp4_e4m3, 16, .bfloat16);
        const got = try unpackPicksDedup(&sc, pk.codes, pk.scales, topk, nc, .fp4_e4m3, 16, .bfloat16);

        const ref_rows = try sc_mod.hostF32(try sc.astype(ref.rows, .float32));
        const got_rows = try sc_mod.hostF32(try sc.astype(got.rows, .float32));
        const ref_ids = try sc_mod.hostI32(ref.ids);
        const got_ids = try sc_mod.hostI32(got.ids);

        var max_u: i32 = -1;
        for (0..L * K) |idx| {
            if (ref_ids[idx] < 0) {
                try testing.expectEqual(@as(i32, -1), got_ids[idx]);
                continue;
            }
            const ri: usize = @intCast(ref_ids[idx]);
            const gi: usize = @intCast(got_ids[idx]);
            if (got_ids[idx] > max_u) max_u = got_ids[idx];
            try testing.expectEqualSlices(f32, ref_rows[ri * D ..][0..D], got_rows[gi * D ..][0..D]);
        }
        // Verify deduplication actually compacted unique rows well below L * K.
        try testing.expect(@as(usize, @intCast(max_u + 1)) < L * K);
    }

    // Explicit OOB picks (`c >= nc`) must clamp to -1 without reading past `nc`, while valid ids stay exact.
    const oob_host = [_]i32{ 0, @intCast(nc), -1, @intCast(nc - 1), @intCast(nc + 7), 0, @intCast(nc - 1), -5 };
    const topk_oob = try sc.ints(&oob_host, &.{ 2, 4 });
    const got_oob = try unpackPicksDedup(&sc, pk.codes, pk.scales, topk_oob, nc, .fp4_e4m3, 16, .bfloat16);
    const oob_ids = try sc_mod.hostI32(got_oob.ids);
    try testing.expectEqual(@as(i32, 0), oob_ids[0]);
    try testing.expectEqual(@as(i32, -1), oob_ids[1]);
    try testing.expectEqual(@as(i32, -1), oob_ids[2]);
    try testing.expectEqual(@as(i32, 1), oob_ids[3]);
    try testing.expectEqual(@as(i32, -1), oob_ids[4]);
    try testing.expectEqual(@as(i32, 0), oob_ids[5]);
    try testing.expectEqual(@as(i32, 1), oob_ids[6]);
    try testing.expectEqual(@as(i32, -1), oob_ids[7]);
    const raw_f = try sc_mod.hostF32(try sc.astype(raw, .float32));
    const oob_rows = try sc_mod.hostF32(try sc.astype(got_oob.rows, .float32));
    try testing.expectEqualSlices(f32, raw_f[0..D], oob_rows[0..D]);
    try testing.expectEqualSlices(f32, raw_f[(nc - 1) * D ..][0..D], oob_rows[D .. 2 * D]);

    // All-invalid (`U == 0`) tensor: every remapped id must be -1 and row 0 must be zeroed (finite 0.0).
    const all_neg: [3 * 32]i32 = @splat(-1);
    const topk_empty = try sc.ints(&all_neg, &.{ 3, 32 });
    const got_empty = try unpackPicksDedup(&sc, pk.codes, pk.scales, topk_empty, nc, .fp4_e4m3, 16, .bfloat16);
    const empty_ids = try sc_mod.hostI32(got_empty.ids);
    for (empty_ids) |v| try testing.expectEqual(@as(i32, -1), v);
    const empty_row0 = try sc_mod.hostF32(try sc.astype(try sc.slice(got_empty.rows, 0, 0, 1), .float32));
    for (empty_row0) |v| try testing.expectEqual(@as(f32, 0.0), v);
}

test "dsv41_mla_joined: topk_dedup bitset multi-chunk (nc>8192), boundary nc=65536, nc=0, and nc=65537 bitonic parity" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const runDedup = struct {
        fn run(scope: *Scope, host_topk: []const i32, L: usize, K: usize, nc: usize) !struct {
            u_ids: []i32,
            remap: []i32,
            u_count: i32,
        } {
            const n = L * K;
            const topk = try scope.ints(host_topk, &.{ ci(L), ci(K) });
            const meta = try scope.ints(&.{ci(nc)}, &.{1});
            var out: [3]A = undefined;
            try launch(scope, &topk_dedup_def, &.{ topk, meta }, &.{
                .{ .shape = &.{ci(n)}, .dt = .int32 },
                .{ .shape = &.{ ci(L), ci(K) }, .dt = .int32 },
                .{ .shape = &.{1}, .dt = .int32 },
            }, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &out);
            const u_ids_raw = try sc_mod.hostI32(out[0]);
            const remap_raw = try sc_mod.hostI32(out[1]);
            const u_cnt_raw = try sc_mod.hostI32(out[2]);
            const u_ids = try scope.a.dupe(i32, u_ids_raw);
            errdefer scope.a.free(u_ids);
            const remap = try scope.a.dupe(i32, remap_raw);
            return .{ .u_ids = u_ids, .remap = remap, .u_count = u_cnt_raw[0] };
        }

        fn verifyAgainstRef(a: std.mem.Allocator, host_topk: []const i32, nc: usize, u_ids: []const i32, remap: []const i32, u_count: i32) !void {
            var uniq = std.ArrayList(i32).empty;
            defer uniq.deinit(a);
            for (host_topk) |c| {
                if (c < 0 or @as(usize, @intCast(c)) >= nc) continue;
                var seen = false;
                for (uniq.items) |u| {
                    if (u == c) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) try uniq.append(a, c);
            }
            std.mem.sort(i32, uniq.items, {}, std.sort.asc(i32));
            try testing.expectEqual(@as(i32, @intCast(uniq.items.len)), u_count);
            for (0..uniq.items.len) |i| try testing.expectEqual(uniq.items[i], u_ids[i]);
            for (uniq.items.len..u_ids.len) |i| try testing.expectEqual(@as(i32, -1), u_ids[i]);
            for (host_topk, 0..) |c, i| {
                if (c < 0 or @as(usize, @intCast(c)) >= nc) {
                    try testing.expectEqual(@as(i32, -1), remap[i]);
                } else {
                    const pos = std.sort.binarySearch(i32, uniq.items, c, struct {
                        fn cmp(key: i32, item: i32) std.math.Order {
                            return std.math.order(key, item);
                        }
                    }.cmp).?;
                    try testing.expectEqual(@as(i32, @intCast(pos)), remap[i]);
                }
            }
        }
    };

    const L: usize = 4;
    const K: usize = 64;
    const N = L * K;

    // 1. nc = 0: every pick is OOB -> u_count == 0, all remap == -1, all u_ids == -1.
    {
        var ids: [N]i32 = undefined;
        for (&ids, 0..) |*v, i| v.* = if (i % 3 == 0) -1 else @intCast(i);
        const got = try runDedup.run(&sc, &ids, L, K, 0);
        defer sc.a.free(got.u_ids);
        defer sc.a.free(got.remap);
        try runDedup.verifyAgainstRef(sc.a, &ids, 0, got.u_ids, got.remap, got.u_count);
    }

    // 2. Multi-chunk bitset (nc = 20000 > 8192, spanning 3 chunks: 0..8191, 8192..16383, 16384..19999).
    {
        var ids: [N]i32 = undefined;
        const probes = [_]i32{ 0, 31, 32, 8191, 8192, 8193, 16383, 16384, 19999, 20000, -1, 12345, 8192, 0 };
        for (&ids, 0..) |*v, i| {
            v.* = if (i < probes.len) probes[i] else @intCast((i * 197 + 17) % 20000);
        }
        const got = try runDedup.run(&sc, &ids, L, K, 20000);
        defer sc.a.free(got.u_ids);
        defer sc.a.free(got.remap);
        try runDedup.verifyAgainstRef(sc.a, &ids, 20000, got.u_ids, got.remap, got.u_count);
    }

    // 3. Exact boundary nc = 65536 (hits word 2047 / bit 31 = 65535 and wbase[2047] at tg_kv[4095])
    //    plus direct bit-exact parity against nc = 65537 bitonic fallback.
    {
        var ids: [N]i32 = undefined;
        const edge = [_]i32{ 0, 1, 31, 32, 8191, 8192, 16383, 16384, 32767, 32768, 65503, 65504, 65534, 65535, 65535, -1, 65536, 65537 };
        for (&ids, 0..) |*v, i| {
            v.* = if (i < edge.len) edge[i] else @intCast((i * 1009 + 7) % 65536);
        }
        const got_65536 = try runDedup.run(&sc, &ids, L, K, 65536);
        defer sc.a.free(got_65536.u_ids);
        defer sc.a.free(got_65536.remap);
        try runDedup.verifyAgainstRef(sc.a, &ids, 65536, got_65536.u_ids, got_65536.remap, got_65536.u_count);

        // nc = 65537 uses bitonic fallback: 65536 is now valid, 65537 is OOB.
        const got_65537 = try runDedup.run(&sc, &ids, L, K, 65537);
        defer sc.a.free(got_65537.u_ids);
        defer sc.a.free(got_65537.remap);
        try runDedup.verifyAgainstRef(sc.a, &ids, 65537, got_65537.u_ids, got_65537.remap, got_65537.u_count);

        // With all valid ids < 65536, bitset (nc=65536) and bitonic fallback (nc=65537) must match bit-identically.
        var shared_ids = ids;
        for (&shared_ids) |*v| {
            if (v.* == 65536) v.* = 65535;
        }
        const bset = try runDedup.run(&sc, &shared_ids, L, K, 65536);
        defer sc.a.free(bset.u_ids);
        defer sc.a.free(bset.remap);
        const bton = try runDedup.run(&sc, &shared_ids, L, K, 65537);
        defer sc.a.free(bton.u_ids);
        defer sc.a.free(bton.remap);
        try testing.expectEqual(bset.u_count, bton.u_count);
        try testing.expectEqualSlices(i32, bset.u_ids, bton.u_ids);
        try testing.expectEqualSlices(i32, bset.remap, bton.remap);
    }
}

test "dsv41_mla_joined: attnDecodeSpan MQ KV-sharing matches single-Q attnDecode across L=1..6, causal tails, sink, RoPE, QAT, unpacked + packed FP4" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0x9b20);
    const rnd = prng.random();

    // Use H = 64 for both D = 256 (NSG = 8) and D = 512 (NSG = 16) so active_tgs = 21 * 4 = 84 >= 64
    // guarantees `effectiveSplits == 1` and exercises every MQ branch (odd L=3/5, dup fallback, nc > 4096) on both NSG=8 and NSG=16.
    const Geos = [_]struct { H: usize, D: usize, og: usize }{
        .{ .H = 64, .D = 256, .og = 8 },
        .{ .H = 64, .D = 512, .og = 8 },
    };
    // Mixed slot lengths L = 1..6 -> total_rows = 21 > SOLO_SPLIT_ROWS_MAX (6) -> eff_splits == 1 -> MQ active for L >= 2!
    const seg_rows = [_]usize{ 1, 2, 3, 4, 5, 6 };
    const seg_p0s = [_]usize{ 5, 10, 62, 140, 260, 500 };
    const seg_ratios = [_]usize{ 0, 2, 2, 1, 1, 2 };
    const total_rows: usize = 21;
    const window: usize = 64;
    const cap: usize = 80;
    const rd: usize = 64;

    for (Geos) |geo| {
        const H = geo.H;
        const D = geo.D;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        const sink = try makeF32(&sc, rnd, &.{ 1, ci(H), 1 }, 1.5);
        const freqs = try makeF32(&sc, rnd, &.{rd / 2}, 0.05);
        const q_all = try makeBf16(&sc, rnd, &.{ total_rows, ci(H), ci(D) }, 0.5);

        var rings: [seg_rows.len]A = undefined;
        var comps_unp: [seg_rows.len]A = undefined;
        var topks_unp: [seg_rows.len]A = undefined;
        var pk_codes: [seg_rows.len]A = undefined;
        var pk_scales: [seg_rows.len]A = undefined;
        var topks_pk: [seg_rows.len]A = undefined;
        var comp_ns: [seg_rows.len]usize = undefined;

        for (0..seg_rows.len) |i| {
            rings[i] = try makeBf16(&sc, rnd, &.{ cap, ci(D) }, 0.5);
            // Seg 0: K=0 (window-only); Seg 1..4: nc=256 (<=4096 union path; Seg 3 injects intra-row dup to test fallback);
            // Seg 5: nc=4200 (>4096 fallback path for packed FP4, compact dedup for unpacked).
            const K: usize = if (i == 0) 0 else 96;
            const nc: usize = if (i == 0) 0 else if (i == 5) 4200 else 256;
            comp_ns[i] = nc;
            if (K == 0) {
                comps_unp[i] = sc_mod.none;
                topks_unp[i] = sc_mod.none;
                pk_codes[i] = sc_mod.none;
                pk_scales[i] = sc_mod.none;
                topks_pk[i] = sc_mod.none;
                continue;
            }
            const raw_c = try qat_mod.qat(&sc, try makeBf16(&sc, rnd, &.{ ci(nc), ci(D) }, 0.5), .fp4_e4m3, 16);
            const pk = try qat_mod.packFp4(&sc, raw_c, .fp4_e4m3, 16);
            pk_codes[i] = pk.codes;
            pk_scales[i] = pk.scales;

            const p = try sc.a.alloc(i32, seg_rows[i] * K);
            defer sc.a.free(p);
            for (0..seg_rows[i]) |l| {
                for (0..K) |k| {
                    if (k % 23 == 0) {
                        p[l * K + k] = -1;
                    } else if (i == 3 and k == 5) {
                        // Deliberate intra-row duplicate to verify MQ automatic duplicate fallback.
                        p[l * K + k] = p[l * K + 1];
                    } else {
                        const base_id = (k * 2 + (if (k >= 80) l * 3 else 0)) % nc;
                        p[l * K + k] = @intCast(base_id);
                    }
                }
            }
            topks_pk[i] = try sc.ints(p, &.{ ci(seg_rows[i]), ci(K) });
            if (seg_rows[i] >= 2 and i != 3) {
                const ded = try unpackPicksDedup(&sc, pk.codes, pk.scales, topks_pk[i], nc, .fp4_e4m3, 16, .bfloat16);
                comps_unp[i] = ded.rows;
                topks_unp[i] = ded.ids;
            } else {
                comps_unp[i] = raw_c;
                topks_unp[i] = topks_pk[i];
            }
        }

        var got_arrs: [8]A = undefined;
        var ref_arrs: [8]A = undefined;
        var ev_arrs: [16]A = undefined;
        var combo_idx: usize = 0;
        for ([_]bool{ false, true }) |packed_mode| {
            for ([_]bool{ true, false }) |qat_fp8| {
                for ([_]usize{ geo.og, 0 }) |groups| {
                    var ref_parts: [seg_rows.len]A = undefined;
                    var span_out: A = sc_mod.none;
                    var row_off: usize = 0;
                    for (0..seg_rows.len) |i| {
                        const q_i = try sc.slice(q_all, 0, row_off, row_off + seg_rows[i]);
                        const args: kernels.DecodeArgs = .{
                            .q = q_i,
                            .ring = rings[i],
                            .comp = if (packed_mode and comp_ns[i] > 0) pk_codes[i] else comps_unp[i],
                            .comp_scales = if (packed_mode and comp_ns[i] > 0) pk_scales[i] else sc_mod.none,
                            .comp_n = if (packed_mode) comp_ns[i] else 0,
                            .pack_mode = .fp4_e4m3,
                            .pack_group = if (packed_mode and comp_ns[i] > 0) 16 else 0,
                            .topk = if (packed_mode) topks_pk[i] else topks_unp[i],
                            .sink = sink,
                            .p0 = seg_p0s[i],
                            .window = window,
                            .scale = scale,
                            .freqs = freqs,
                            .rd = rd,
                            .qat_fp8 = qat_fp8,
                            .out_dt = .bfloat16,
                            .ratio = seg_ratios[i],
                            .groups = groups,
                            .nax = true,
                        };
                        ref_parts[i] = try kernels.attnDecode(&sc, args);
                        const out = try attnDecodeSpan(&sc, args, .{ .into = span_out, .first = row_off, .rows = total_rows });
                        if (span_out.ctx == null) span_out = out;
                        row_off += seg_rows[i];
                    }
                    const ref_cat = try sc.concat(&ref_parts, if (groups > 0) 1 else 0);
                    got_arrs[combo_idx] = try sc.astype(span_out, .float32);
                    ref_arrs[combo_idx] = try sc.astype(ref_cat, .float32);
                    ev_arrs[combo_idx] = got_arrs[combo_idx];
                    ev_arrs[8 + combo_idx] = ref_arrs[combo_idx];
                    combo_idx += 1;
                }
            }
        }
        const ev_vec = mlx.mlx_vector_array_new_data(&ev_arrs, ev_arrs.len);
        defer _ = mlx.mlx_vector_array_free(ev_vec);
        try mlx.check(mlx.mlx_eval(ev_vec));
        for (0..8) |idx| {
            const got_f = try sc_mod.hostF32(got_arrs[idx]);
            const ref_f = try sc_mod.hostF32(ref_arrs[idx]);
            try testing.expectEqual(ref_f.len, got_f.len);
            var peak: f64 = 1e-6;
            var max_err: f64 = 0.0;
            for (ref_f, got_f) |r, g| {
                try testing.expect(!std.math.isNan(g) and !std.math.isInf(g));
                peak = @max(peak, @abs(@as(f64, r)));
                max_err = @max(max_err, @abs(@as(f64, r) - @as(f64, g)));
            }
            // BF16 outputs differ at most ~1 BF16 ULP from tile-boundary / NSG reduction order.
            try testing.expect(max_err / peak <= 0.015);
        }
    }
}

test "dsv41_mla_joined: kvRowRingBatchInPlace handles n=9,10 multi-chunk writes and rejects invalid chunk 1 without mutating chunk 0" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0x9c30);
    const rnd = prng.random();
    const D: usize = 256;
    const rd: usize = 64;
    const eps: f32 = 1e-6;
    const w = try makeBf16(&sc, rnd, &.{D}, 0.5);
    const freqs = try makeF32(&sc, rnd, &.{rd / 2}, 0.05);

    // 1. Valid multi-chunk batches: n = 9 (8 + tail 1) and n = 10 (8 + 2).
    for ([_]usize{ 9, 10 }) |n| {
        const seg_w = [_]usize{ 1, 2, 1, 3, 2, 1, 2, 1, 2, 3 };
        const seg_cap = [_]usize{ 32, 32, 48, 32, 40, 32, 32, 48, 32, 32 };
        var total_rows: usize = 0;
        for (0..n) |i| total_rows += seg_w[i];

        const kv_all = try makeBf16(&sc, rnd, &.{ ci(total_rows), ci(D) }, 0.5);
        var pos_host: [32]i32 = undefined;
        var row_off: usize = 0;
        for (0..n) |i| {
            for (0..seg_w[i]) |r| pos_host[row_off + r] = @intCast(i * 11 + r);
            row_off += seg_w[i];
        }
        const pos_all = try sc.ints(pos_host[0..total_rows], &.{ci(total_rows)});

        var ref_rings: [10]A = undefined;
        var got_rings: [10]A = undefined;
        var targets: [10]RingTarget = undefined;
        row_off = 0;
        for (0..n) |i| {
            const init_r = try makeBf16(&sc, rnd, &.{ ci(seg_cap[i]), D }, 0.5);
            ref_rings[i] = try sc.contiguous(init_r);
            got_rings[i] = try sc.contiguous(init_r);
            targets[i] = .{ .ring = got_rings[i], .cap = seg_cap[i], .row = row_off, .rows = seg_w[i] };
            try testing.expect(try kernels.kvRowRingInPlace(
                &sc,
                try sc.slice(kv_all, 0, row_off, row_off + seg_w[i]),
                w,
                freqs,
                try sc.slice(pos_all, 0, row_off, row_off + seg_w[i]),
                rd,
                eps,
                true,
                ref_rings[i],
                seg_cap[i],
            ));
            row_off += seg_w[i];
        }
        try testing.expect(try kvRowRingBatchInPlace(&sc, kv_all, w, freqs, pos_all, rd, eps, true, targets[0..n]));
        for (0..n) |i| {
            const rf = try sc_mod.hostF32(try sc.astype(ref_rings[i], .float32));
            const gf = try sc_mod.hostF32(try sc.astype(got_rings[i], .float32));
            try testing.expectEqualSlices(f32, rf, gf);
        }
    }

    // 2. Invalid chunk 1 (wrong ring dtype on segment 9, and non-contiguous segment order on targets.len > 8):
    //    both must return false AND leave all chunk-0 rings bit-identically unmutated.
    const kv10 = try makeBf16(&sc, rnd, &.{ 10, D }, 0.5);
    const pos10 = try sc.ints(&.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }, &.{10});
    var orig_rings: [10]A = undefined;
    var test_rings: [10]A = undefined;
    var bad_targets: [10]RingTarget = undefined;
    for (0..10) |i| {
        const init_r = try makeBf16(&sc, rnd, &.{ 16, D }, 0.5);
        orig_rings[i] = try sc.contiguous(init_r);
        test_rings[i] = try sc.contiguous(init_r);
        bad_targets[i] = .{ .ring = test_rings[i], .cap = 16, .row = i, .rows = 1 };
    }
    // 2a. Segment 9 has wrong dtype (float32 vs bfloat16).
    var bad_dtype = bad_targets;
    bad_dtype[9].ring = try makeF32(&sc, rnd, &.{ 16, D }, 0.5);
    try testing.expect(!try kvRowRingBatchInPlace(&sc, kv10, w, freqs, pos10, rd, eps, true, &bad_dtype));
    for (0..9) |i| {
        const of = try sc_mod.hostF32(try sc.astype(orig_rings[i], .float32));
        const tf = try sc_mod.hostF32(try sc.astype(test_rings[i], .float32));
        try testing.expectEqualSlices(f32, of, tf);
    }
    // 2b. Non-contiguous segment order in chunk 1 (swap segments 8 and 9).
    var bad_order = bad_targets;
    bad_order[8].row = 9;
    bad_order[9].row = 8;
    try testing.expect(!try kvRowRingBatchInPlace(&sc, kv10, w, freqs, pos10, rd, eps, true, &bad_order));
    for (0..10) |i| {
        const of = try sc_mod.hostF32(try sc.astype(orig_rings[i], .float32));
        const tf = try sc_mod.hostF32(try sc.astype(test_rings[i], .float32));
        try testing.expectEqualSlices(f32, of, tf);
    }
}

test "dsv41_mla_joined: 64-slot joined decode B=32,64 attnDecodeSpan matches per-slot attnDecode (packed sparse DSA)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(0x64_32);
    const rnd = prng.random();
    const H: usize = 32;
    const D: usize = 256;
    const rd: usize = 64;
    const window: usize = 64;
    const cap: usize = 80;
    const K: usize = 200;
    const nc: usize = 240;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const sink = try makeF32(&sc, rnd, &.{ 1, H, 1 }, 0.5);
    const freqs = try makeF32(&sc, rnd, &.{rd / 2}, 0.05);
    // B=32 and B=64 single-row slots (plain joined decode) + a multi-row tail segment past 32 slots.
    for ([_]usize{ 32, 64 }) |B| {
        const total_rows: usize = B;
        const q_all = try makeBf16(&sc, rnd, &.{ ci(total_rows), H, D }, 0.5);
        const rings = try sc.a.alloc(A, B);
        defer sc.a.free(rings);
        const comps = try sc.a.alloc(A, B);
        defer sc.a.free(comps);
        const topks = try sc.a.alloc(A, B);
        defer sc.a.free(topks);
        for (0..B) |i| {
            rings[i] = try makeBf16(&sc, rnd, &.{ cap, D }, 0.5);
            comps[i] = try makeBf16(&sc, rnd, &.{ nc, D }, 0.5);
            const p = try sc.a.alloc(i32, K);
            defer sc.a.free(p);
            for (p, 0..) |*v, j| v.* = if (j % 17 == 0) -1 else @intCast((j * 7 + i * 13) % nc);
            topks[i] = try sc.ints(p, &.{ 1, ci(K) });
        }
        for ([_]bool{ false, nax_gate.verifyQmmNaxAvailable() }) |use_nax| {
            for ([_]usize{ 4, 0 }) |groups| {
                var ref_parts = try sc.a.alloc(A, B);
                defer sc.a.free(ref_parts);
                var span_out: A = sc_mod.none;
                for (0..B) |i| {
                    var grouped_ref = false;
                    var grouped_span = false;
                    const args: kernels.DecodeArgs = .{
                        .q = try sc.slice(q_all, 0, i, i + 1),
                        .ring = rings[i],
                        .comp = comps[i],
                        .topk = topks[i],
                        .sink = sink,
                        .p0 = 5 + i * 3,
                        .window = window,
                        .scale = scale,
                        .freqs = freqs,
                        .rd = rd,
                        .qat_fp8 = true,
                        .out_dt = .bfloat16,
                        .groups = groups,
                        .grouped = &grouped_ref,
                        .nax = use_nax,
                    };
                    ref_parts[i] = try kernels.attnDecode(&sc, args);
                    try testing.expectEqual(groups > 0, grouped_ref);
                    var span_args = args;
                    span_args.grouped = &grouped_span;
                    const out = try attnDecodeSpan(&sc, span_args, .{ .into = span_out, .first = i, .rows = total_rows });
                    try testing.expectEqual(groups > 0, grouped_span);
                    if (span_out.ctx == null) span_out = out;
                }
                const ref_cat = try sc.concat(ref_parts, if (groups > 0) 1 else 0);
                const got_f = try sc_mod.hostF32(try sc.astype(span_out, .float32));
                const ref_f = try sc_mod.hostF32(try sc.astype(ref_cat, .float32));
                try testing.expectEqual(ref_f.len, got_f.len);
                var peak: f64 = 1e-6;
                var max_err: f64 = 0.0;
                for (ref_f, got_f) |r, g| {
                    try testing.expect(!std.math.isNan(g) and !std.math.isInf(g));
                    peak = @max(peak, @abs(@as(f64, r)));
                    max_err = @max(max_err, @abs(@as(f64, r) - @as(f64, g)));
                }
                if (!use_nax) {
                    try testing.expectEqualSlices(f32, ref_f, got_f);
                } else {
                    // Solo `B=1` NAX uses split-K (`splits > 1`) while wide `B=32/64` NAX uses `splits = 1`;
                    // BF16 reduction order differs by <= 4e-3 while non-NAX above is bit-identical.
                    try testing.expect(max_err <= 5e-3);
                }
            }
        }
    }
}

test "dsv41_mla_joined: kvRowRingBatchInPlace B=32,64 joined slots matches per-slot kvRowRingInPlace" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(0x64_33);
    const rnd = prng.random();
    const D: usize = 256;
    const rd: usize = 64;
    const eps: f32 = 1e-6;
    const w = try makeBf16(&sc, rnd, &.{D}, 0.5);
    const freqs = try makeF32(&sc, rnd, &.{rd / 2}, 0.05);
    for ([_]usize{ 32, 64 }) |B| {
        const cap: usize = 32;
        const kv_all = try makeBf16(&sc, rnd, &.{ ci(B), D }, 0.5);
        const pos_host = try sc.a.alloc(i32, B);
        defer sc.a.free(pos_host);
        for (pos_host, 0..) |*v, i| v.* = @intCast(i * 7);
        const pos_all = try sc.ints(pos_host, &.{ci(B)});
        const ref_rings = try sc.a.alloc(A, B);
        defer sc.a.free(ref_rings);
        const got_rings = try sc.a.alloc(A, B);
        defer sc.a.free(got_rings);
        const targets = try sc.a.alloc(RingTarget, B);
        defer sc.a.free(targets);
        for (0..B) |i| {
            const init_r = try makeBf16(&sc, rnd, &.{ ci(cap), D }, 0.5);
            ref_rings[i] = try sc.contiguous(init_r);
            got_rings[i] = try sc.contiguous(init_r);
            targets[i] = .{ .ring = got_rings[i], .cap = cap, .row = i, .rows = 1 };
            try testing.expect(try kernels.kvRowRingInPlace(
                &sc,
                try sc.slice(kv_all, 0, i, i + 1),
                w,
                freqs,
                try sc.slice(pos_all, 0, i, i + 1),
                rd,
                eps,
                true,
                ref_rings[i],
                cap,
            ));
        }
        try testing.expect(try kvRowRingBatchInPlace(&sc, kv_all, w, freqs, pos_all, rd, eps, true, targets));
        for (0..B) |i| {
            const rf = try sc_mod.hostF32(try sc.astype(ref_rings[i], .float32));
            const gf = try sc_mod.hostF32(try sc.astype(got_rings[i], .float32));
            try testing.expectEqualSlices(f32, rf, gf);
        }
    }
}

test "dsv41_mla_joined: decodeBatch ms4 matches attnDecodeSpan across n=1..4, D=512, mixed window/ratio/K=0, and fallbacks" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0x7c12);
    const rnd = prng.random();
    const H: usize = 64;
    const D: usize = 512;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const sink = try makeF32(&sc, rnd, &.{ 1, H, 1 }, 0.5);
    const sink_alt = try makeF32(&sc, rnd, &.{ 1, H, 1 }, 0.5);
    const freqs = try makeF32(&sc, rnd, &.{32}, 0.05);

    // 1. n_slots = 1 is rejected cleanly by decodeBatch.
    {
        const q1 = try makeBf16(&sc, rnd, &.{ 1, H, D }, 0.5);
        const r1 = try makeBf16(&sc, rnd, &.{ 64, D }, 0.5);
        const a1: kernels.DecodeArgs = .{
            .q = q1,
            .ring = r1,
            .sink = sink,
            .p0 = 10,
            .window = 64,
            .scale = scale,
            .freqs = freqs,
            .rd = 64,
            .out_dt = .bfloat16,
            .nax = true,
        };
        try expectError(error.TensorShape, decodeBatch(&sc, q1, &.{.{ .args = a1, .first = 0 }}));
    }

    // 2. n_slots = 2, 3, 4 on D=512 H=64 with mixed windows, ratios, caps, K=0 vs K>0, unpacked + deduped FP4 picks,
    //    grouped (OG=8) and ungrouped (OG=0), RD=64 and RD=0, QAT=true and false.
    const cfg_cases = [_]struct { n: usize, og: usize, rd: usize, qat: bool }{
        .{ .n = 2, .og = 8, .rd = 64, .qat = true },
        .{ .n = 3, .og = 0, .rd = 0, .qat = false },
        .{ .n = 4, .og = 8, .rd = 64, .qat = true },
    };
    const slot_rows = [_]usize{ 1, 2, 1, 1 };
    const slot_p0 = [_]usize{ 200, 180, 160, 210 };
    const slot_win = [_]usize{ 164, 96, 128, 112 };
    const slot_cap = [_]usize{ 176, 110, 144, 128 };
    const slot_ratio = [_]usize{ 0, 2, 4, 1 };
    const slot_k = [_]usize{ 0, 140, 120, 96 };
    const slot_nc = [_]usize{ 0, 160, 140, 150 };

    for (cfg_cases) |cc| {
        var total_rows: usize = 0;
        for (slot_rows[0..cc.n]) |nr| total_rows += nr;
        const q_all = try makeBf16(&sc, rnd, &.{ ci(total_rows), H, D }, 0.5);

        var slots: [4]SpanSlot = undefined;
        var grouped_flags: [4]bool = @splat(false);
        var solo = sc_mod.none;
        var first: usize = 0;
        for (0..cc.n) |i| {
            const nr = slot_rows[i];
            const ring = try makeBf16(&sc, rnd, &.{ ci(slot_cap[i]), D }, 0.5);
            var comp = sc_mod.none;
            var topk = sc_mod.none;
            if (slot_k[i] > 0) {
                const raw_c = try qat_mod.qat(&sc, try makeBf16(&sc, rnd, &.{ ci(slot_nc[i]), D }, 0.5), .fp4_e4m3, 16);
                const p = try sc.a.alloc(i32, nr * slot_k[i]);
                defer sc.a.free(p);
                for (p, 0..) |*v, j| v.* = if (j % 13 == 0) -1 else @intCast((j * 5 + i * 11) % slot_nc[i]);
                const raw_topk = try sc.ints(p, &.{ ci(nr), ci(slot_k[i]) });
                if (i == 1 and nr >= 2) {
                    // Exercise packed FP4 -> unpackPicksDedup feeding decodeBatch.
                    const pk = try qat_mod.packFp4(&sc, raw_c, .fp4_e4m3, 16);
                    const ded = try unpackPicksDedup(&sc, pk.codes, pk.scales, raw_topk, slot_nc[i], .fp4_e4m3, 16, .bfloat16);
                    comp = ded.rows;
                    topk = ded.ids;
                } else {
                    comp = raw_c;
                    topk = raw_topk;
                }
            }
            const args: kernels.DecodeArgs = .{
                .q = try sc.slice(q_all, 0, first, first + nr),
                .ring = ring,
                .comp = comp,
                .topk = topk,
                .sink = sink,
                .p0 = slot_p0[i],
                .window = slot_win[i],
                .scale = scale,
                .freqs = if (cc.rd > 0) freqs else sc_mod.none,
                .rd = cc.rd,
                .qat_fp8 = cc.qat,
                .out_dt = .bfloat16,
                .ratio = slot_ratio[i],
                .groups = cc.og,
                .grouped = &grouped_flags[i],
                .nax = true,
            };
            slots[cc.n - 1 - i] = .{ .args = args, .first = first };
            const dst = SpanDst{ .into = solo, .first = first, .rows = total_rows };
            solo = if (cc.n == 4) try attnDecodeSpanSplit(&sc, args, 4, dst) else try attnDecodeSpan(&sc, args, dst);
            first += nr;
        }
        for (slots[0..cc.n]) |sl| {
            const k_cnt = if (sl.args.topk.ctx != null) dim(sl.args.topk, 1) else 0;
            for (0..dim(sl.args.q, 0)) |rr| {
                try testing.expectEqual(@as(usize, 4), rowSplits(sl.args, k_cnt, rr, total_rows, H, true));
            }
        }
        const got_arr = try decodeBatch(&sc, q_all, slots[0..cc.n]);
        for (0..cc.n) |i| try testing.expectEqual(cc.og > 0, grouped_flags[i]);
        const got_f = try sc_mod.hostF32(try sc.astype(got_arr, .float32));
        const solo_f = try sc_mod.hostF32(try sc.astype(solo, .float32));
        try testing.expectEqualSlices(f32, solo_f, got_f);
    }

    // 3. Mixed splits and fallback safety: splits==1, packed FP4, !nax, and mismatched slot sink.
    {
        const q2 = try makeBf16(&sc, rnd, &.{ 2, H, D }, 0.5);
        const r0 = try makeBf16(&sc, rnd, &.{ 64, D }, 0.5);
        const r1 = try makeBf16(&sc, rnd, &.{ 128, D }, 0.5);
        const c1 = try makeBf16(&sc, rnd, &.{ 160, D }, 0.5);
        const p_host = try sc.a.alloc(i32, 120);
        defer sc.a.free(p_host);
        for (p_host, 0..) |*v, j| v.* = @intCast((j * 3) % 160);
        const t1 = try sc.ints(p_host, &.{ 1, 120 });
        const pk_raw = try qat_mod.qat(&sc, c1, .fp4_e4m3, 16);
        const pk = try qat_mod.packFp4(&sc, pk_raw, .fp4_e4m3, 16);

        const base0: kernels.DecodeArgs = .{
            .q = try sc.slice(q2, 0, 0, 1),
            .ring = r0,
            .sink = sink,
            .p0 = 30,
            .window = 32,
            .scale = scale,
            .freqs = freqs,
            .rd = 64,
            .qat_fp8 = true,
            .out_dt = .bfloat16,
            .groups = 8,
            .nax = true,
        };
        const base1: kernels.DecodeArgs = .{
            .q = try sc.slice(q2, 0, 1, 2),
            .ring = r1,
            .comp = c1,
            .topk = t1,
            .sink = sink,
            .p0 = 150,
            .window = 100,
            .scale = scale,
            .freqs = freqs,
            .rd = 64,
            .qat_fp8 = true,
            .out_dt = .bfloat16,
            .groups = 8,
            .nax = true,
        };

        // 3a. splits == 1 (short window, K = 0).
        const a0 = base0;
        var a1 = base0;
        a1.q = try sc.slice(q2, 0, 1, 2);
        try checkBatchMatchesSpan(&sc, q2, &.{ .{ .args = a0, .first = 0 }, .{ .args = a1, .first = 1 } });

        // 3b. Mixed splits across slots (row 0 splits=1 vs row 1 splits=4).
        // Match the partition exactly: a single-pass sink and a split merge round differently.
        const mixed = [_]SpanSlot{ .{ .args = base0, .first = 0 }, .{ .args = base1, .first = 1 } };
        const first = try attnDecodeSpanSplit(&sc, base0, 4, .{ .into = sc_mod.none, .first = 0, .rows = 2 });
        const ref = try attnDecodeSpan(&sc, base1, .{ .into = first, .first = 1, .rows = 2 });
        const got = try decodeBatch(&sc, q2, &mixed);
        const expected = try sc_mod.hostF32(try sc.astype(ref, .float32));
        const actual = try sc_mod.hostF32(try sc.astype(got, .float32));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(actual));

        // Single live key (p0=0 -> nw=1, K=0) paired with a 4-split peer leaves
        // 3 empty splits in MS4; verify bit-identical merge with zero NaNs.
        var single_key = base0;
        single_key.p0 = 0;
        const single_first = try attnDecodeSpanSplit(&sc, single_key, 4, .{ .into = sc_mod.none, .first = 0, .rows = 2 });
        const single_ref = try attnDecodeSpan(&sc, base1, .{ .into = single_first, .first = 1, .rows = 2 });
        const single_got = try decodeBatch(&sc, q2, &.{ .{ .args = single_key, .first = 0 }, .{ .args = base1, .first = 1 } });
        const single_exp = try sc_mod.hostF32(try sc.astype(single_ref, .float32));
        const single_act = try sc_mod.hostF32(try sc.astype(single_got, .float32));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(single_exp), std.mem.sliceAsBytes(single_act));
        for (single_act) |v| try testing.expect(!std.math.isNan(v));

        // 4-slot multi-row verify (4x4 = 16 rows > SOLO_SPLIT_ROWS_MAX) uses MS4
        // with splits=2 instead of falling back to 4 separate span_mq launches.
        {
            const v_rows: usize = 16;
            const q16 = try makeBf16(&sc, rnd, &.{ v_rows, H, D }, 0.5);
            var v_slots: [4]SpanSlot = undefined;
            var v_exact = sc_mod.none;
            var v_mq = sc_mod.none;
            for (0..4) |si| {
                const f = si * 4;
                const vr = try makeBf16(&sc, rnd, &.{ 128, D }, 0.5);
                const vc = try makeBf16(&sc, rnd, &.{ 160, D }, 0.5);
                const vp = try sc.a.alloc(i32, 4 * 96);
                defer sc.a.free(vp);
                for (vp, 0..) |*v, j| v.* = if (j % 11 == 0) -1 else @intCast((j * 7 + si * 19) % 160);
                const vt = try sc.ints(vp, &.{ 4, 96 });
                const va: kernels.DecodeArgs = .{
                    .q = try sc.slice(q16, 0, f, f + 4),
                    .ring = vr,
                    .comp = vc,
                    .topk = vt,
                    .sink = sink,
                    .p0 = 150 + si * 7,
                    .window = 96,
                    .scale = scale,
                    .freqs = freqs,
                    .rd = 64,
                    .qat_fp8 = true,
                    .out_dt = .bfloat16,
                    .groups = 8,
                    .nax = true,
                };
                v_slots[si] = .{ .args = va, .first = f };
                v_exact = try attnDecodeSpanSplit(&sc, va, 2, .{ .into = v_exact, .first = f, .rows = v_rows });
                v_mq = try attnDecodeSpan(&sc, va, .{ .into = v_mq, .first = f, .rows = v_rows });
            }
            try testing.expectEqual(@as(usize, 1), rowSplits(v_slots[0].args, 96, 0, v_rows, H, true));
            const v_got = try decodeBatch(&sc, q16, &v_slots);
            const v_got_f = try sc_mod.hostF32(try sc.astype(v_got, .float32));
            const v_exact_f = try sc_mod.hostF32(try sc.astype(v_exact, .float32));
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(v_exact_f), std.mem.sliceAsBytes(v_got_f));
            const v_mq_f = try sc_mod.hostF32(try sc.astype(v_mq, .float32));
            var v_peak: f64 = 1e-6;
            var v_max_diff: f64 = 0.0;
            for (v_mq_f, v_got_f) |a_val, b_val| {
                try testing.expect(!std.math.isNan(b_val) and !std.math.isInf(b_val));
                v_peak = @max(v_peak, @abs(@as(f64, a_val)));
                v_max_diff = @max(v_max_diff, @abs(@as(f64, a_val) - @as(f64, b_val)));
            }
            // With qat_fp8=true (3 mantissa bits), 1 FP8 rounding quantum near peak/2 is ~peak/16.
            try testing.expect(v_max_diff / v_peak <= 0.0625);
        }

        // Native 4 vs 5 splits: 16 live keys give chunk=4 in both, so the
        // extra empty partition must preserve even the original span bits.
        var four = base0;
        four.p0 = 15;
        four.window = 161;
        four.ring = try makeBf16(&sc, rnd, &.{ 161, D }, 0.5);
        var five = base1;
        five.window = 521;
        five.ring = try makeBf16(&sc, rnd, &.{ 521, D }, 0.5);
        five.p0 = 520;
        try testing.expectEqual(@as(usize, 4), rowSplits(four, 0, 0, 2, H, true));
        try testing.expectEqual(@as(usize, 5), rowSplits(five, 120, 0, 2, H, true));
        try checkBatchMatchesSpan(&sc, q2, &.{ .{ .args = four, .first = 0 }, .{ .args = five, .first = 1 } });

        // 3c. Packed FP4 comp_scales != null.
        var pk0 = base1;
        pk0.q = base0.q;
        pk0.comp = pk.codes;
        pk0.comp_scales = pk.scales;
        pk0.comp_n = 160;
        pk0.pack_mode = .fp4_e4m3;
        pk0.pack_group = 16;
        try checkBatchMatchesSpan(&sc, q2, &.{ .{ .args = pk0, .first = 0 }, .{ .args = base1, .first = 1 } });

        // 3d. !nax and mismatched sink across slots.
        var simd0 = base0;
        simd0.nax = false;
        var simd1 = base1;
        simd1.nax = false;
        try checkBatchMatchesSpan(&sc, q2, &.{ .{ .args = simd0, .first = 0 }, .{ .args = simd1, .first = 1 } });

        var other = base1;
        other.qat_fp8 = false;
        try checkBatchMatchesSpan(&sc, q2, &.{ .{ .args = base0, .first = 0 }, .{ .args = other, .first = 1 } });
        other = base1;
        other.freqs = try makeF32(&sc, rnd, &.{32}, 0.05);
        try checkBatchMatchesSpan(&sc, q2, &.{ .{ .args = base0, .first = 0 }, .{ .args = other, .first = 1 } });
        other = base1;
        other.ring = try sc.astype(other.ring, .float32);
        try checkBatchMatchesSpan(&sc, q2, &.{ .{ .args = base0, .first = 0 }, .{ .args = other, .first = 1 } });

        var ms_sink0 = base1;
        ms_sink0.q = base0.q;
        var ms_sink1 = base1;
        ms_sink1.sink = sink_alt;
        try checkBatchMatchesSpan(&sc, q2, &.{ .{ .args = ms_sink0, .first = 0 }, .{ .args = ms_sink1, .first = 1 } });
    }
}

fn checkBatchMatchesSpan(sc: *Scope, q: A, slots: []const SpanSlot) !void {
    const L = dim(q, 0);
    var ref = sc_mod.none;
    for (slots) |slot| ref = try attnDecodeSpan(sc, slot.args, .{ .into = ref, .first = slot.first, .rows = L });
    const got = try decodeBatch(sc, q, slots);
    const ref_f = try sc_mod.hostF32(try sc.astype(ref, .float32));
    const got_f = try sc_mod.hostF32(try sc.astype(got, .float32));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_f), std.mem.sliceAsBytes(got_f));
}

test "dsv41_mla_joined: MS4 4x8 and 8x8 QAT FP8 match two-split spans byte-for-byte with one live key" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(0x6488);
    const rnd = prng.random();
    const H = 32;
    const D = 512;
    const sink = try makeF32(&sc, rnd, &.{ 1, H, 1 }, 0.5);
    const freqs = try makeF32(&sc, rnd, &.{32}, 0.05);
    const q = try makeBf16(&sc, rnd, &.{ 64, H, D }, 0.5);
    var slots: [8]SpanSlot = undefined;
    for (0..8) |i| {
        const first = i * 8;
        const short = i % 4 == 0;
        var args: kernels.DecodeArgs = .{
            .q = try sc.slice(q, 0, first, first + 8),
            .ring = try makeBf16(&sc, rnd, &.{ 168, D }, 0.5),
            .sink = sink,
            .p0 = if (short) 0 else 180 + i * 7,
            .window = if (short) 1 else 160,
            .scale = 1.0 / @sqrt(@as(f32, D)),
            .freqs = freqs,
            .rd = 64,
            .qat_fp8 = true,
            .out_dt = .bfloat16,
            .groups = 8,
            .nax = true,
        };
        if (!short) {
            args.comp = try makeBf16(&sc, rnd, &.{ 32, D }, 0.5);
            var ids: [8 * 16]i32 = undefined;
            for (&ids, 0..) |*id, j| id.* = @intCast((j * 3 + i) % 32);
            args.topk = try sc.ints(&ids, &.{ 8, 16 });
        }
        try testing.expectEqual(@as(usize, if (short) 1 else 8), rowSplits(args, if (short) 0 else 16, 0, 1, H, true));
        slots[7 - i] = .{ .first = first, .args = args };
    }
    var invalid = slots;
    invalid[0].args.topk = try sc.slice(slots[0].args.topk, 0, 0, 7);
    try expectError(error.TensorShape, decodeBatch(&sc, q, &invalid));
    invalid[0] = slots[0];
    invalid[0].args.out_dt = .float32;
    try expectError(error.TensorShape, decodeBatch(&sc, q, &invalid));
    invalid[0] = slots[0];
    invalid[0].args.groups = 0;
    try expectError(error.TensorShape, decodeBatch(&sc, q, &invalid));
    for ([_]usize{ 4, 5, 8 }) |count| {
        const rows = count * 8;
        const batch = slots[8 - count ..];
        var ref = sc_mod.none;
        for (batch) |slot| {
            const dst: SpanDst = .{ .into = ref, .first = slot.first, .rows = rows };
            ref = if (count == 5 and slot.first == 32) try attnDecodeSpan(&sc, slot.args, dst) else try attnDecodeSpanSplit(&sc, slot.args, 2, dst);
        }
        const got = try decodeBatch(&sc, try sc.slice(q, 0, 0, rows), batch);
        const expected = try sc_mod.hostF32(try sc.astype(ref, .float32));
        const actual = try sc_mod.hostF32(try sc.astype(got, .float32));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(actual));
        for (actual) |v| try testing.expect(std.math.isFinite(v));
    }
}
