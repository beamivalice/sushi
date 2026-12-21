//! The sparse-select kernels Sushi Cooler's archs share: the indexer's relu-weighted scores over cached keys (one
//! thread a key, or a matrix tile for a wide block) and the top-k of each row (one threadgroup a row, or split in
//! chunks and merged; ties to the lower index). Each launch takes a stream and returns an array the caller frees.
const std = @import("std");
const mlx = @import("mlx.zig");
const metal_def = @import("metal_def.zig");
const metal_keys = @import("metal_keys.zig");
const nax_gate = @import("nax_gate.zig");
const log = @import("log.zig");

const A = mlx.mlx_array;
const Def = metal_def.Def;
const OutSpec = metal_def.OutSpec;
const Tmpl = metal_def.Tmpl;
const launch = metal_def.launch;

fn dim(x: A, axis: usize) usize {
    return @intCast(mlx.getShape(x)[axis]);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn ints(vals: []const i32) !A {
    return mlx.newData(vals.ptr, &.{ci(vals.len)}, .int32);
}

/// The K largest of each row of `x` [L, n] f32 (K <= n), ascending with ties to the lower index: 11+11+10-bit
/// radix select with threadgroup candidate compaction (direct ascending emission when n <= K per
/// proof/dsv41-route/SparseSelectSoundness.lean: full_scan; no-op when K == 0 or n <= 0). A variant defines `n`, `xr`, `ELEM(i)`, and `EMIT(p, i)`.
pub const TOPK_BODY =
    \\constexpr uint _TK_CAND_BIG = 1920u;
    \\threadgroup uint _tk_raw[2048u + _TK_CAND_BIG];
    \\threadgroup atomic_uint _tk_gt[32], _tk_eq[32], _tk_cand_n;
    \\threadgroup uint _tk_sel[4], _tk_sg_tot[32];
    \\const uint K = uint(kk[0]);
    \\if (K == 0u || n <= 0) {
    \\} else if (n <= int(K)) {
    \\  for (int _tk_i = int(tid); _tk_i < n; _tk_i += TG) EMIT(uint(_tk_i), _tk_i);
    \\} else {
    \\  const int _tk_nsg = TG / 32;
    \\  const int _tk_sc = (((n + _tk_nsg - 1) / _tk_nsg) + 31) & ~31;
    \\  const int _tk_s0 = int(sg) * _tk_sc, _tk_s1 = metal::min(n, _tk_s0 + _tk_sc);
    \\  auto _tk_add_bin = [&](threadgroup atomic_uint* _tk_h, bool m, uint b) {
    \\    const uint m_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(m)));
    \\    if (m_mask != 0u) {
    \\      const uint lead0 = metal::ctz(m_mask);
    \\      const uint b0 = metal::simd_broadcast(b, ushort(lead0));
    \\      const uint h0 = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(m && b == b0)));
    \\      if (lane == lead0) atomic_fetch_add_explicit(&_tk_h[b0], metal::popcount(h0), metal::memory_order_relaxed);
    \\      const uint rem = m_mask & ~h0;
    \\      if (rem != 0u) {
    \\        const uint lead1 = metal::ctz(rem);
    \\        const uint b1 = metal::simd_broadcast(b, ushort(lead1));
    \\        const uint h1 = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(((rem & (1u << lane)) != 0u) && b == b1)));
    \\        if (lane == lead1) atomic_fetch_add_explicit(&_tk_h[b1], metal::popcount(h1), metal::memory_order_relaxed);
    \\        if (((rem & ~h1) & (1u << lane)) != 0u) atomic_fetch_add_explicit(&_tk_h[b], 1u, metal::memory_order_relaxed);
    \\      }
    \\    }
    \\  };
    \\  auto _tk_pick_bin = [&](threadgroup atomic_uint* _tk_h, uint nbins, uint shift, uint prefix_in, uint krem_in) {
    \\    const uint b_per_lane = (nbins + uint(TG) - 1u) / uint(TG);
    \\    const uint b_per_sg = b_per_lane * 32u;
    \\    const uint sg_base = uint(sg) * b_per_sg;
    \\    uint l_tot = 0u;
    \\    for (uint j = 0u; j < b_per_lane; ++j) {
    \\      const uint off = sg_base + lane * b_per_lane + j;
    \\      if (off < nbins) l_tot += atomic_load_explicit(&_tk_h[(nbins - 1u) - off], metal::memory_order_relaxed);
    \\    }
    \\    const uint sg_sum = metal::simd_sum(l_tot);
    \\    if (lane == 0u) _tk_sg_tot[sg] = sg_sum;
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    const uint g_val = lane < uint(_tk_nsg) ? _tk_sg_tot[lane] : 0u;
    \\    const uint g_before = metal::simd_prefix_exclusive_sum(g_val);
    \\    const uint sg_before = metal::simd_broadcast(g_before, ushort(sg));
    \\    if (sg_before < krem_in && sg_before + sg_sum >= krem_in) {
    \\      const uint l_before = sg_before + metal::simd_prefix_exclusive_sum(l_tot);
    \\      if (l_before < krem_in && l_before + l_tot >= krem_in) {
    \\        uint acc = l_before;
    \\        uint j = 0u, cj = 0u;
    \\        for (; j < b_per_lane; ++j) {
    \\          const uint off = sg_base + lane * b_per_lane + j;
    \\          if (off >= nbins) break;
    \\          cj = atomic_load_explicit(&_tk_h[(nbins - 1u) - off], metal::memory_order_relaxed);
    \\          if (acc + cj >= krem_in) break;
    \\          acc += cj;
    \\        }
    \\        _tk_sel[0] = prefix_in | (((nbins - 1u) - (sg_base + lane * b_per_lane + j)) << shift);
    \\        _tk_sel[1] = krem_in - acc;
    \\        _tk_sel[2] = (acc + cj == krem_in) ? 1u : 0u;
    \\        _tk_sel[3] = cj;
    \\      }
    \\    }
    \\    if (tid == 0u) atomic_store_explicit(&_tk_cand_n, 0u, metal::memory_order_relaxed);
    \\  };
    \\#define _TK_COUNT_EMIT(KEY_AT, COUNTS_READY) do { \
    \\  uint _tk_sg_gt = 0u, _tk_sg_eq = 0u; \
    \\  if (!(COUNTS_READY)) { \
    \\    for (int _tk_base = _tk_s0; _tk_base < _tk_s1; _tk_base += 32) { \
    \\      const int _tk_i = _tk_base + int(lane); \
    \\      const bool _tk_v = _tk_i < _tk_s1; \
    \\      const uint _tk_k = _tk_v ? (KEY_AT) : 0u; \
    \\      const bool _tk_is_gt = _tk_v && (_tk_exact ? (_tk_k >= _tk_prefix) : (_tk_k > _tk_prefix)); \
    \\      const bool _tk_is_eq = _tk_v && !_tk_exact && (_tk_k == _tk_prefix); \
    \\      _tk_sg_gt += metal::popcount(uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_gt)))); \
    \\      _tk_sg_eq += metal::popcount(uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_eq)))); \
    \\    } \
    \\    if (lane == 0u) { \
    \\      atomic_store_explicit(&_tk_gt[sg], _tk_sg_gt, metal::memory_order_relaxed); \
    \\      atomic_store_explicit(&_tk_eq[sg], _tk_sg_eq, metal::memory_order_relaxed); \
    \\    } \
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup); \
    \\  } else { \
    \\    _tk_sg_gt = atomic_load_explicit(&_tk_gt[sg], metal::memory_order_relaxed); \
    \\    _tk_sg_eq = atomic_load_explicit(&_tk_eq[sg], metal::memory_order_relaxed); \
    \\  } \
    \\  uint _tk_eq_before = 0u, _tk_pos = 0u; \
    \\  for (uint _tk_g = 0u; _tk_g < sg; ++_tk_g) { \
    \\    const uint _tk_geq = atomic_load_explicit(&_tk_eq[_tk_g], metal::memory_order_relaxed); \
    \\    const uint _tk_gtake = _tk_eq_before >= _tk_krem ? 0u : metal::min(_tk_geq, _tk_krem - _tk_eq_before); \
    \\    _tk_eq_before += _tk_geq; \
    \\    _tk_pos += atomic_load_explicit(&_tk_gt[_tk_g], metal::memory_order_relaxed) + _tk_gtake; \
    \\  } \
    \\  const uint _tk_take_sg = _tk_eq_before >= _tk_krem ? 0u : metal::min(_tk_sg_eq, _tk_krem - _tk_eq_before); \
    \\  if (_tk_sg_gt + _tk_take_sg > 0u) { \
    \\    uint _tk_taken = 0u; \
    \\    for (int _tk_base = _tk_s0; _tk_base < _tk_s1; _tk_base += 32) { \
    \\      const int _tk_i = _tk_base + int(lane); \
    \\      const bool _tk_v = _tk_i < _tk_s1; \
    \\      const uint _tk_k = _tk_v ? (KEY_AT) : 0u; \
    \\      const bool _tk_is_gt = _tk_v && (_tk_exact ? (_tk_k >= _tk_prefix) : (_tk_k > _tk_prefix)); \
    \\      const bool _tk_is_eq = _tk_v && !_tk_exact && (_tk_k == _tk_prefix); \
    \\      const uint _tk_eq_m = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_eq))); \
    \\      const uint _tk_eq_bl = metal::popcount(_tk_eq_m & ((1u << lane) - 1u)); \
    \\      const bool _tk_take_me = _tk_is_eq && (_tk_taken + _tk_eq_bl < _tk_take_sg); \
    \\      const bool _tk_pick = _tk_is_gt || _tk_take_me; \
    \\      const uint _tk_pk_m = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_pick))); \
    \\      if (_tk_pick) { \
    \\        const uint _tk_off = metal::popcount(_tk_pk_m & ((1u << lane) - 1u)); \
    \\        EMIT(_tk_pos + _tk_off, _tk_i); \
    \\      } \
    \\      _tk_pos += metal::popcount(_tk_pk_m); \
    \\      _tk_taken += metal::popcount(_tk_eq_m); \
    \\    } \
    \\  } \
    \\} while (false)
    \\  uint _tk_prefix = 0u, _tk_krem = K, _tk_cnt = 0u;
    \\  bool _tk_exact = false;
    \\  if (n <= 2048) {
    \\    // Single global read: cache all n keys in TG `_tk_cand` (8 KiB) and run 10+10+10+2-bit radix passes
    \\    // in `_tk_hist` (1024 bins = 4 KiB) from TG SRAM.
    \\    threadgroup uint* _tk_cand = _tk_raw;
    \\    threadgroup atomic_uint* _tk_hist = reinterpret_cast<threadgroup atomic_uint*>(_tk_raw + 2048u);
    \\    for (uint _tk_b = tid; _tk_b < 1024u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
    \\      const int _tk_i = _tk_base + int(lane);
    \\      const bool _tk_v = _tk_i < n;
    \\      const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
    \\      if (_tk_v) _tk_cand[_tk_i] = _tk_k;
    \\      _tk_add_bin(_tk_hist, _tk_v, _tk_k >> 22);
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    _tk_pick_bin(_tk_hist, 1024u, 22u, _tk_prefix, _tk_krem);
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
    \\    if (!_tk_exact) {
    \\      for (uint _tk_b = tid; _tk_b < 1024u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
    \\        const int _tk_i = _tk_base + int(lane);
    \\        const bool _tk_v = _tk_i < n;
    \\        const uint _tk_k = _tk_v ? _tk_cand[_tk_i] : 0u;
    \\        _tk_add_bin(_tk_hist, _tk_v && ((_tk_k & 0xFFC00000u) == _tk_prefix), (_tk_k >> 12) & 1023u);
    \\      }
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      _tk_pick_bin(_tk_hist, 1024u, 12u, _tk_prefix, _tk_krem);
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
    \\    }
    \\    if (!_tk_exact) {
    \\      for (uint _tk_b = tid; _tk_b < 1024u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
    \\        const int _tk_i = _tk_base + int(lane);
    \\        const bool _tk_v = _tk_i < n;
    \\        const uint _tk_k = _tk_v ? _tk_cand[_tk_i] : 0u;
    \\        _tk_add_bin(_tk_hist, _tk_v && ((_tk_k & 0xFFFFF000u) == _tk_prefix), (_tk_k >> 2) & 1023u);
    \\      }
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      _tk_pick_bin(_tk_hist, 1024u, 2u, _tk_prefix, _tk_krem);
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
    \\    }
    \\    if (!_tk_exact) {
    \\      for (uint _tk_b = tid; _tk_b < 4u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
    \\        const int _tk_i = _tk_base + int(lane);
    \\        const bool _tk_v = _tk_i < n;
    \\        const uint _tk_k = _tk_v ? _tk_cand[_tk_i] : 0u;
    \\        _tk_add_bin(_tk_hist, _tk_v && ((_tk_k & 0xFFFFFFFCu) == _tk_prefix), _tk_k & 3u);
    \\      }
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      _tk_pick_bin(_tk_hist, 4u, 0u, _tk_prefix, _tk_krem);
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
    \\    }
    \\    _TK_COUNT_EMIT(_tk_cand[_tk_i], false);
    \\  } else {
    \\    threadgroup atomic_uint* _tk_hist = reinterpret_cast<threadgroup atomic_uint*>(_tk_raw);
    \\    threadgroup uint* _tk_cand = _tk_raw + 2048u;
    \\    for (uint _tk_b = tid; _tk_b < 2048u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\#if TOPK_HAS_F4
    \\    if (((reinterpret_cast<size_t>(xr) & 15u) == 0u) && n >= 4) {
    \\      const int _tk_n4 = n >> 2;
    \\      for (int _tk_base4 = int(sg) * 32; _tk_base4 < _tk_n4; _tk_base4 += TG) {
    \\        const int _tk_i4 = _tk_base4 + int(lane);
    \\        const bool _tk_v4 = _tk_i4 < _tk_n4;
    \\        const float4 _tk_f4 = _tk_v4 ? sushi_load_f4(xr, _tk_i4) : float4(0.0f);
    \\        _tk_add_bin(_tk_hist, _tk_v4, sushi_key(_tk_f4.x) >> 21);
    \\        _tk_add_bin(_tk_hist, _tk_v4, sushi_key(_tk_f4.y) >> 21);
    \\        _tk_add_bin(_tk_hist, _tk_v4, sushi_key(_tk_f4.z) >> 21);
    \\        _tk_add_bin(_tk_hist, _tk_v4, sushi_key(_tk_f4.w) >> 21);
    \\      }
    \\      const int _tk_tail0 = _tk_n4 << 2;
    \\      if (_tk_tail0 < n) {
    \\        const int _tk_i = _tk_tail0 + int(tid);
    \\        const bool _tk_v = _tk_i < n;
    \\        const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
    \\        _tk_add_bin(_tk_hist, _tk_v, _tk_k >> 21);
    \\      }
    \\    } else
    \\#endif
    \\    {
    \\      for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
    \\        const int _tk_i = _tk_base + int(lane);
    \\        const bool _tk_v = _tk_i < n;
    \\        const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
    \\        _tk_add_bin(_tk_hist, _tk_v, _tk_k >> 21);
    \\      }
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    _tk_pick_bin(_tk_hist, 2048u, 21u, _tk_prefix, _tk_krem);
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u; _tk_cnt = _tk_sel[3];
    \\    bool _tk_counts_ready = false;
    \\    if (!_tk_exact && _tk_cnt <= _TK_CAND_BIG) {
    \\      uint _tk_gt_hi = 0u;
    \\      for (int _tk_base = _tk_s0; _tk_base < _tk_s1; _tk_base += 32) {
    \\        const int _tk_i = _tk_base + int(lane);
    \\        const bool _tk_v = _tk_i < _tk_s1;
    \\        const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
    \\        const uint _tk_hi = _tk_k & 0xFFE00000u;
    \\        const bool _tk_is_gt_hi = _tk_v && (_tk_hi > _tk_prefix);
    \\        const bool _tk_is_eq_hi = _tk_v && (_tk_hi == _tk_prefix);
    \\        _tk_gt_hi += metal::popcount(uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_gt_hi))));
    \\        const uint _tk_eq_m = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_eq_hi)));
    \\        if (_tk_eq_m != 0u) {
    \\          uint _tk_slot = 0u;
    \\          if (lane == 0u) _tk_slot = atomic_fetch_add_explicit(&_tk_cand_n, metal::popcount(_tk_eq_m), metal::memory_order_relaxed);
    \\          _tk_slot = metal::simd_broadcast(_tk_slot, ushort(0));
    \\          if (_tk_is_eq_hi) {
    \\            const uint _tk_off = metal::popcount(_tk_eq_m & ((1u << lane) - 1u));
    \\            _tk_cand[_tk_slot + _tk_off] = (sg << 21) | (_tk_k & 0x1FFFFFu);
    \\          }
    \\        }
    \\      }
    \\      if (lane == 0u) {
    \\        atomic_store_explicit(&_tk_gt[sg], _tk_gt_hi, metal::memory_order_relaxed);
    \\        atomic_store_explicit(&_tk_eq[sg], 0u, metal::memory_order_relaxed);
    \\      }
    \\      for (uint _tk_b = tid; _tk_b < 2048u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      for (uint _tk_idx = tid; _tk_idx < _tk_cnt; _tk_idx += uint(TG)) {
    \\        atomic_fetch_add_explicit(&_tk_hist[(_tk_cand[_tk_idx] >> 10) & 2047u], 1u, metal::memory_order_relaxed);
    \\      }
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      _tk_pick_bin(_tk_hist, 2048u, 10u, _tk_prefix, _tk_krem);
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
    \\      if (!_tk_exact) {
    \\        for (uint _tk_b = tid; _tk_b < 1024u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
    \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\        const uint _tk_pmid = (_tk_prefix >> 10) & 2047u;
    \\        for (uint _tk_idx = tid; _tk_idx < _tk_cnt; _tk_idx += uint(TG)) {
    \\          const uint _tk_e = _tk_cand[_tk_idx];
    \\          if (((_tk_e >> 10) & 2047u) == _tk_pmid) atomic_fetch_add_explicit(&_tk_hist[_tk_e & 1023u], 1u, metal::memory_order_relaxed);
    \\        }
    \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\        _tk_pick_bin(_tk_hist, 1024u, 0u, _tk_prefix, _tk_krem);
    \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\        _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
    \\      }
    \\      const uint _tk_plo21 = _tk_prefix & 0x1FFFFFu;
    \\      for (uint _tk_idx = tid; _tk_idx < _tk_cnt; _tk_idx += uint(TG)) {
    \\        const uint _tk_e = _tk_cand[_tk_idx];
    \\        const uint _tk_csg = _tk_e >> 21;
    \\        const uint _tk_clo = _tk_e & 0x1FFFFFu;
    \\        if (_tk_exact ? (_tk_clo >= _tk_plo21) : (_tk_clo > _tk_plo21)) atomic_fetch_add_explicit(&_tk_gt[_tk_csg], 1u, metal::memory_order_relaxed);
    \\        else if (!_tk_exact && _tk_clo == _tk_plo21) atomic_fetch_add_explicit(&_tk_eq[_tk_csg], 1u, metal::memory_order_relaxed);
    \\      }
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      _tk_counts_ready = true;
    \\    } else if (!_tk_exact) {
    \\      for (uint _tk_b = tid; _tk_b < 2048u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
    \\        const int _tk_i = _tk_base + int(lane);
    \\        const bool _tk_v = _tk_i < n;
    \\        const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
    \\        _tk_add_bin(_tk_hist, _tk_v && ((_tk_k & 0xFFE00000u) == _tk_prefix), (_tk_k >> 10) & 2047u);
    \\      }
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      _tk_pick_bin(_tk_hist, 2048u, 10u, _tk_prefix, _tk_krem);
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u; _tk_cnt = _tk_sel[3];
    \\      if (!_tk_exact && _tk_cnt <= _TK_CAND_BIG) {
    \\        uint _tk_gt_hi = 0u;
    \\        for (int _tk_base = _tk_s0; _tk_base < _tk_s1; _tk_base += 32) {
    \\          const int _tk_i = _tk_base + int(lane);
    \\          const bool _tk_v = _tk_i < _tk_s1;
    \\          const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
    \\          const uint _tk_hi = _tk_k & 0xFFFFFC00u;
    \\          const bool _tk_is_gt_hi = _tk_v && (_tk_hi > _tk_prefix);
    \\          const bool _tk_is_eq_hi = _tk_v && (_tk_hi == _tk_prefix);
    \\          _tk_gt_hi += metal::popcount(uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_gt_hi))));
    \\          const uint _tk_eq_m = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_eq_hi)));
    \\          if (_tk_eq_m != 0u) {
    \\            uint _tk_slot = 0u;
    \\            if (lane == 0u) _tk_slot = atomic_fetch_add_explicit(&_tk_cand_n, metal::popcount(_tk_eq_m), metal::memory_order_relaxed);
    \\            _tk_slot = metal::simd_broadcast(_tk_slot, ushort(0));
    \\            if (_tk_is_eq_hi) {
    \\              const uint _tk_off = metal::popcount(_tk_eq_m & ((1u << lane) - 1u));
    \\              _tk_cand[_tk_slot + _tk_off] = (sg << 10) | (_tk_k & 1023u);
    \\            }
    \\          }
    \\        }
    \\        if (lane == 0u) {
    \\          atomic_store_explicit(&_tk_gt[sg], _tk_gt_hi, metal::memory_order_relaxed);
    \\          atomic_store_explicit(&_tk_eq[sg], 0u, metal::memory_order_relaxed);
    \\        }
    \\        for (uint _tk_b = tid; _tk_b < 1024u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
    \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\        for (uint _tk_idx = tid; _tk_idx < _tk_cnt; _tk_idx += uint(TG)) {
    \\          atomic_fetch_add_explicit(&_tk_hist[_tk_cand[_tk_idx] & 1023u], 1u, metal::memory_order_relaxed);
    \\        }
    \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\        _tk_pick_bin(_tk_hist, 1024u, 0u, _tk_prefix, _tk_krem);
    \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\        _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
    \\        const uint _tk_plo10 = _tk_prefix & 1023u;
    \\        for (uint _tk_idx = tid; _tk_idx < _tk_cnt; _tk_idx += uint(TG)) {
    \\          const uint _tk_e = _tk_cand[_tk_idx];
    \\          const uint _tk_csg = _tk_e >> 10;
    \\          const uint _tk_clo = _tk_e & 1023u;
    \\          if (_tk_exact ? (_tk_clo >= _tk_plo10) : (_tk_clo > _tk_plo10)) atomic_fetch_add_explicit(&_tk_gt[_tk_csg], 1u, metal::memory_order_relaxed);
    \\          else if (!_tk_exact && _tk_clo == _tk_plo10) atomic_fetch_add_explicit(&_tk_eq[_tk_csg], 1u, metal::memory_order_relaxed);
    \\        }
    \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\        _tk_counts_ready = true;
    \\      } else if (!_tk_exact) {
    \\        for (uint _tk_b = tid; _tk_b < 1024u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
    \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\        for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
    \\          const int _tk_i = _tk_base + int(lane);
    \\          const bool _tk_v = _tk_i < n;
    \\          const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
    \\          _tk_add_bin(_tk_hist, _tk_v && ((_tk_k & 0xFFFFFC00u) == _tk_prefix), _tk_k & 1023u);
    \\        }
    \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\        _tk_pick_bin(_tk_hist, 1024u, 0u, _tk_prefix, _tk_krem);
    \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\        _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
    \\      }
    \\    }
    \\    _TK_COUNT_EMIT(ELEM(_tk_i), _tk_counts_ready);
    \\  }
    \\#undef _TK_COUNT_EMIT
    \\}
;

pub const TOPK_PRE =
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
;

pub const TOPK_SOURCE = TOPK_PRE ++
    \\const int l = threadgroup_position_in_grid.y, n = x_shape[1];
    \\const auto xr = x + size_t(l) * n;
    \\#define TOPK_HAS_F4 1
    \\#define ELEM(i) sushi_key(xr[i])
    \\#define EMIT(p, i) out[size_t(l) * K + (p)] = (i)
    \\
++ TOPK_BODY;

/// Chunk g of G of each row: its K picks as row indices, `[L, G * K]`; kk = {K, G}.
pub const TOPK_CHUNK_SOURCE = TOPK_PRE ++
    \\const int l = threadgroup_position_in_grid.y, g = threadgroup_position_in_grid.x, G = kk[1], N = x_shape[1];
    \\const size_t c0 = size_t(N) * g / G;
    \\const int n = int(size_t(N) * (g + 1) / G - c0);
    \\const auto xr = x + size_t(l) * N + c0;
    \\#define TOPK_HAS_F4 1
    \\#define ELEM(i) sushi_key(xr[i])
    \\#define EMIT(p, i) out[(size_t(l) * G + g) * kk[0] + (p)] = int(c0) + (i)
    \\
++ TOPK_BODY;

/// `TOPK_SOURCE` that writes -1 for a pick not under its row's length `lens[l]`.
pub const TOPK_BELOW_SOURCE = TOPK_PRE ++
    \\const int l = threadgroup_position_in_grid.y, n = x_shape[1];
    \\const auto xr = x + size_t(l) * n;
    \\#define TOPK_HAS_F4 1
    \\#define ELEM(i) sushi_key(xr[i])
    \\#define EMIT(p, i) out[size_t(l) * K + (p)] = (int(i) < lens[l] ? int(i) : -1)
    \\
++ TOPK_BODY;

/// The K largest of each row of `x` among its candidate indices `ids` `[L, C]` (ascending).
pub const TOPK_MERGE_SOURCE = TOPK_PRE ++
    \\const int l = threadgroup_position_in_grid.y, n = ids_shape[1];
    \\const auto xr = x + size_t(l) * x_shape[1];
    \\const auto ir = ids + size_t(l) * n;
    \\#define TOPK_HAS_F4 0
    \\#define ELEM(i) sushi_key(xr[ir[i]])
    \\#define EMIT(p, i) out[size_t(l) * kk[0] + (p)] = ir[i]
    \\
++ TOPK_BODY;

pub const TOPK_HEADER = metal_keys.HEADER ++
    \\inline uint sushi_key(float f) { return sushi_float_key_nan_high(f); }
    \\inline float4 sushi_load_f4(const device float* p, int i) { return reinterpret_cast<const device float4*>(p)[i]; }
    \\inline float4 sushi_load_f4(const constant float* p, int i) { return reinterpret_cast<const constant float4*>(p)[i]; }
;

/// The indexer's scores `[L, nb]`: sum over heads of weight * relu(q_h . k_n), a weight being its projection times
/// `wsc`, keys read in their cached dtype, -inf past the groups row l's query sees ((p0 + l + 1) / ratio).
/// meta = {p0, ratio}.
pub const IDX_SCORE_FIRST =
    \\const int n = thread_position_in_grid.x, l = thread_position_in_grid.y;
    \\const uint tid = thread_index_in_threadgroup, tgn = threads_per_threadgroup.x;
;

pub const IDX_SCORE_SECOND =
    \\#ifdef SUSHI_METALLIB
    \\constexpr int IH_CAP = 64;
    \\threadgroup float qs[QS_CAP];
    \\#else
    \\constexpr int IH_CAP = IH;
    \\threadgroup float qs[IH * IHD];
    \\#endif
    \\for (uint k = tid; k < uint(IH * IHD); k += tgn) qs[k] = float(q[l * IH * IHD + k]);
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (n >= nb) return;
    \\float dots[IH_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; dots[h] = 0.0f; }
;

pub const IDX_SCORE_DOT =
    \\for (int j = 0; j < IHD; ++j) {
    \\  const float kv = KEY(j);
    \\  #pragma clang loop unroll(full)
    \\  for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; dots[h] += qs[h * IHD + j] * kv; }
    \\}
    \\float s = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; s += (float(w[l * IH + h]) * wsc[0]) * metal::max(dots[h], 0.0f); }
;

pub const IDX_SCORE_TAIL =
    \\const int seen = (meta[0] + l + 1) / meta[1];
    \\scores[size_t(l) * nb + n] = n < seen ? s : -INFINITY;
;

pub const IDX_SCORE_LAST = IDX_SCORE_DOT ++ IDX_SCORE_TAIL;

pub const IDX_SCORE_SOURCE: [:0]const u8 = IDX_SCORE_FIRST ++
    \\const int nb = keys_shape[0];
    \\
++ IDX_SCORE_SECOND ++
    \\const device KT* kr = keys + size_t(n) * IHD;
    \\#define KEY(j) float(kr[j])
    \\
++ IDX_SCORE_LAST;

/// `IDX_SCORE_SOURCE` for a wide block: one 256-thread threadgroup scores 8 query rows across two padded
/// `KT / 2` key sub-tiles, reducing heads directly from `thread_elements()` with no reduction barriers.
/// Unseen tiles write -inf without compute; `q` is in keys' dtype and `meta = {p0, ratio, key offset}`.
pub const IDX_TILE_SOURCE =
    \\const int L = q_shape[0], nb = keys_shape[0];
    \\const int l0 = int(threadgroup_position_in_grid.y) * 8;
    \\const int n0 = int(threadgroup_position_in_grid.x) * KT;
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int l = l0 + int(sg);
    \\const int l_max = metal::min(l0 + 7, L - 1);
    \\const int max_seen = (meta[0] + l_max + 1) / meta[1] - meta[2];
    \\const int end = metal::min(nb, n0 + KT);
    \\if (n0 >= max_seen) {
    \\  for (int rr = l0; rr <= l_max; ++rr)
    \\    for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    \\  return;
    \\}
    \\const int seen = l < L ? ((meta[0] + l + 1) / meta[1] - meta[2]) : 0;
    \\#ifdef SUSHI_METALLIB
    \\constexpr int IHD_CAP = 128;
    \\#else
    \\constexpr int IHD_CAP = IHD;
    \\#endif
    \\constexpr int KSTEP = KT / 2;
    \\constexpr int CK = KSTEP / 8;
    \\constexpr int PAD = 4;
    \\const int RT = IH / 8, C4 = IHD / 4, KS = IHD + PAD, CS4 = C4 + 1;
    \\using T4 = metal::vec<T, 4>;
    \\alignas(T4) threadgroup T kt[KSTEP * (IHD_CAP + PAD)];
    \\const ushort qid = lane >> 2;
    \\const int fm = int((qid & 4u) | ((lane >> 1) & 3u));
    \\const int fn = int(((qid & 2u) << 1) | ((lane & 1u) << 1));
    \\const float wsc_v = wsc[0];
    \\float w_reg[8];
    \\if (l < L) {
    \\  const size_t wb = size_t(l) * IH;
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r >= RT) break;
    \\    w_reg[r] = float(w[wb + size_t(r * 8 + fm)]) * wsc_v;
    \\  }
    \\}
    \\const device T* qr = (l < L) ? (q + size_t(l) * IH * IHD) : nullptr;
    \\const uint total_t4 = uint(KSTEP * C4);
    \\for (int step = 0; step < 2; ++step) {
    \\  const int ns = n0 + step * KSTEP;
    \\  if (ns >= nb) break;
    \\  if (ns >= max_seen) {
    \\    const int send = metal::min(nb, ns + KSTEP);
    \\    for (int rr = l0; rr <= l_max; ++rr)
    \\      for (int n = ns + int(tid); n < send; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    \\    break;
    \\  }
    \\  for (uint i = tid; i < total_t4; i += 256) {
    \\    const int row = int(i / uint(C4));
    \\    const int col4 = int(i % uint(C4));
    \\    const int n = ns + row;
    \\    ((threadgroup T4*)kt)[row * CS4 + col4] = n < nb ? ((const device T4*)keys)[size_t(n) * C4 + col4] : T4(0);
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (l < L) {
    \\    if (ns >= seen) {
    \\      const int send = metal::min(nb, ns + KSTEP);
    \\      for (int n = ns + int(lane); n < send; n += 32) scores[size_t(l) * nb + n] = -INFINITY;
    \\    } else {
    \\      float s0[CK], s1[CK];
    \\      #pragma clang loop unroll(full)
    \\      for (int c = 0; c < CK; ++c) { s0[c] = 0.0f; s1[c] = 0.0f; }
    \\      #pragma clang loop unroll(full)
    \\      for (int r0 = 0; r0 < 8; r0 += 4) {
    \\        if (r0 >= RT) break;
    \\        metal::simdgroup_matrix<float, 8, 8> acc[4][CK];
    \\        #pragma clang loop unroll(full)
    \\        for (int r = 0; r < 4; ++r) {
    \\          if (r0 + r >= RT) break;
    \\          #pragma clang loop unroll(full)
    \\          for (int c = 0; c < CK; ++c) acc[r][c] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        }
    \\        #pragma clang loop unroll_count(2)
    \\        for (int d = 0; d < IHD; d += 8) {
    \\          metal::simdgroup_matrix<T, 8, 8> a[4], b[CK];
    \\          #pragma clang loop unroll(full)
    \\          for (int r = 0; r < 4; ++r) {
    \\            if (r0 + r >= RT) break;
    \\            metal::simdgroup_load(a[r], qr + (r0 + r) * 8 * IHD + d, IHD);
    \\          }
    \\          #pragma clang loop unroll(full)
    \\          for (int c = 0; c < CK; ++c) {
    \\            metal::simdgroup_load(b[c], kt + c * 8 * KS + d, KS, metal::ulong2(0, 0), true);
    \\          }
    \\          #pragma clang loop unroll(full)
    \\          for (int r = 0; r < 4; ++r) {
    \\            if (r0 + r >= RT) break;
    \\            #pragma clang loop unroll(full)
    \\            for (int c = 0; c < CK; ++c) metal::simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
    \\          }
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (int r = 0; r < 4; ++r) {
    \\          if (r0 + r >= RT) break;
    \\          const float w_head = w_reg[r0 + r];
    \\          #pragma clang loop unroll(full)
    \\          for (int c = 0; c < CK; ++c) {
    \\            const auto e = acc[r][c].thread_elements();
    \\            s0[c] += metal::max(e[0], 0.0f) * w_head;
    \\            s1[c] += metal::max(e[1], 0.0f) * w_head;
    \\          }
    \\        }
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (int c = 0; c < CK; ++c) {
    \\        s0[c] += metal::simd_shuffle_xor(s0[c], ushort(2));
    \\        s0[c] += metal::simd_shuffle_xor(s0[c], ushort(4));
    \\        s0[c] += metal::simd_shuffle_xor(s0[c], ushort(16));
    \\        s1[c] += metal::simd_shuffle_xor(s1[c], ushort(2));
    \\        s1[c] += metal::simd_shuffle_xor(s1[c], ushort(4));
    \\        s1[c] += metal::simd_shuffle_xor(s1[c], ushort(16));
    \\      }
    \\      if (fm == 0) {
    \\        #pragma clang loop unroll(full)
    \\        for (int c = 0; c < CK; ++c) {
    \\          const int n_even = ns + c * 8 + fn;
    \\          if (n_even < nb) scores[size_t(l) * nb + n_even] = n_even < seen ? s0[c] : -INFINITY;
    \\          if (n_even + 1 < nb) scores[size_t(l) * nb + n_even + 1] = (n_even + 1) < seen ? s1[c] : -INFINITY;
    \\        }
    \\      }
    \\    }
    \\  }
    \\  if (step == 0) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
;

var topk_def = Def{ .name = "sushi_topk", .ins = &.{ "x", "kk" }, .outs = &.{"out"}, .source = TOPK_SOURCE, .header = TOPK_HEADER };
var topk_below_def = Def{ .name = "sushi_topk_below", .ins = &.{ "x", "kk", "lens" }, .outs = &.{"out"}, .source = TOPK_BELOW_SOURCE, .header = TOPK_HEADER };
var topk_chunk_def = Def{ .name = "sushi_topk_chunk", .ins = &.{ "x", "kk" }, .outs = &.{"out"}, .source = TOPK_CHUNK_SOURCE, .header = TOPK_HEADER };
var topk_merge_def = Def{ .name = "sushi_topk_merge", .ins = &.{ "x", "ids", "kk" }, .outs = &.{"out"}, .source = TOPK_MERGE_SOURCE, .header = TOPK_HEADER };
var idx_score_def = Def{ .name = "sushi_index_scores", .ins = &.{ "q", "keys", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_SCORE_SOURCE };
var idx_tile_def = Def{ .name = "sushi_index_tile", .ins = &.{ "q", "keys", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_TILE_SOURCE };

/// `IDX_TILE_SOURCE` on the matrix units (`sushi_nax_mma<16, 32>`) for IH=32, IHD=128, bf16 operands: 8 query rows
/// per threadgroup (1 per simdgroup) share each cooperatively loaded 32-key tile in transposed threadgroup memory,
/// keeping every query head in registers across IT=4 steps (128 keys) and reducing all 32 heads via 3 register
/// shuffles with zero threadgroup scratch and zero reduction barriers.
pub const IDX_TILE_NAX_SOURCE =
    \\using B4 = metal::vec<bfloat, 4>;
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int L = q_shape[0], nb = keys_shape[0];
    \\const int l0 = threadgroup_position_in_grid.y * 8;
    \\const int l = l0 + int(sg);
    \\const int l_max = metal::min(l0 + 7, L - 1);
    \\const int tile0 = threadgroup_position_in_grid.x * (IT * 32);
    \\const int max_seen = (meta[0] + l_max + 1) / meta[1] - meta[2];
    \\if (tile0 >= max_seen) {
    \\  const int end = metal::min(nb, tile0 + IT * 32);
    \\  for (int rr = l0; rr <= l_max; ++rr)
    \\    for (int n = tile0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    \\  return;
    \\}
    \\const int seen = l < L ? ((meta[0] + l + 1) / meta[1] - meta[2]) : 0;
    \\const short r0 = sushi_nax_r(lane, 0), cb = sushi_nax_c(lane, 0);
    \\bfloat a[4][2][16];
    \\float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    \\if (l < L) {
    \\  const float sc = wsc[0];
    \\  const size_t wb = size_t(l) * 32;
    \\  w0 = float(w[wb + r0]) * sc;
    \\  w1 = float(w[wb + r0 + 8]) * sc;
    \\  w2 = float(w[wb + r0 + 16]) * sc;
    \\  w3 = float(w[wb + r0 + 24]) * sc;
    \\  const device bfloat* qr = q + size_t(l) * 32 * 128;
    \\  #pragma clang loop unroll(full)
    \\  for (int hh = 0; hh < 2; ++hh) {
    \\    const device bfloat* qh0 = qr + (hh * 16 + r0) * 128;
    \\    const device bfloat* qh1 = qr + (hh * 16 + r0 + 8) * 128;
    \\    #pragma clang loop unroll(full)
    \\    for (int g = 0; g < 4; ++g) {
    \\      const B4 v0 = *(const device B4*)(qh0 + g * 32 + cb);
    \\      const B4 v1 = *(const device B4*)(qh1 + g * 32 + cb);
    \\      const B4 v2 = *(const device B4*)(qh0 + g * 32 + 16 + cb);
    \\      const B4 v3 = *(const device B4*)(qh1 + g * 32 + 16 + cb);
    \\      a[g][hh][0] = v0[0]; a[g][hh][1] = v0[1]; a[g][hh][2] = v0[2]; a[g][hh][3] = v0[3];
    \\      a[g][hh][4] = v1[0]; a[g][hh][5] = v1[1]; a[g][hh][6] = v1[2]; a[g][hh][7] = v1[3];
    \\      a[g][hh][8] = v2[0]; a[g][hh][9] = v2[1]; a[g][hh][10] = v2[2]; a[g][hh][11] = v2[3];
    \\      a[g][hh][12] = v3[0]; a[g][hh][13] = v3[1]; a[g][hh][14] = v3[2]; a[g][hh][15] = v3[3];
    \\    }
    \\  }
    \\}
    \\// Each 8-channel by 16-key panel is 32 B4s in NAX lane order.
    \\// Rotate the four-key groups across chunks on the staging side.
    \\threadgroup B4 kt[16 * 2 * 32];
    \\const int chunk = int(tid) & 7;
    \\const int k_local = (int(tid) >> 3) ^ (chunk * 4);
    \\const int c_chunk = chunk * 16;
    \\const int panel = chunk * 4 + (k_local >> 4);
    \\const int group_lane = ((k_local >> 2) & 1) | (k_local & 8);
    \\for (int it = 0; it < IT; ++it) {
    \\  const int n0 = tile0 + it * 32;
    \\  if (n0 >= nb) break;
    \\  if (n0 >= max_seen) {
    \\    const int end = metal::min(nb, tile0 + IT * 32);
    \\    for (int rr = l0; rr <= l_max; ++rr)
    \\      for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    \\    break;
    \\  }
    \\  const int kn = n0 + k_local;
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < 4; ++v) {
    \\    B4 vals = B4(bfloat(0.0f));
    \\    if (kn < nb) vals = *(const device B4*)(keys + size_t(kn) * 128 + c_chunk + v * 4);
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      const int dst = (panel + (v >> 1) * 2) * 32 + (v & 1) * 16 + j * 2 + group_lane;
    \\      ((threadgroup bfloat*)kt)[dst * 4 + (k_local & 3)] = vals[j];
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (l < L) {
    \\    #pragma clang loop unroll(full)
    \\    for (int u = 0; u < 2; ++u) {
    \\      float c0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    \\      float c1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    \\      #pragma clang loop unroll(full)
    \\      for (int g = 0; g < 4; ++g) {
    \\        bfloat b[16];
    \\        const int base = (g * 8 + u) * 32 + lane;
    \\        const B4 b0 = kt[base];
    \\        const B4 b1 = kt[base + 64];
    \\        const B4 b2 = kt[base + 128];
    \\        const B4 b3 = kt[base + 192];
    \\        b[0] = b0[0]; b[1] = b0[1]; b[2] = b0[2]; b[3] = b0[3];
    \\        b[4] = b1[0]; b[5] = b1[1]; b[6] = b1[2]; b[7] = b1[3];
    \\        b[8] = b2[0]; b[9] = b2[1]; b[10] = b2[2]; b[11] = b2[3];
    \\        b[12] = b3[0]; b[13] = b3[1]; b[14] = b3[2]; b[15] = b3[3];
    \\        sushi_nax_mma<16, 32>(c0, a[g][0], b);
    \\        sushi_nax_mma<16, 32>(c1, a[g][1], b);
    \\      }
    \\      float s[4];
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) {
    \\        float acc = metal::max(c0[j], 0.0f) * w0
    \\                  + metal::max(c0[4 + j], 0.0f) * w1
    \\                  + metal::max(c1[j], 0.0f) * w2
    \\                  + metal::max(c1[4 + j], 0.0f) * w3;
    \\        acc += metal::simd_shuffle_xor(acc, ushort(2));
    \\        acc += metal::simd_shuffle_xor(acc, ushort(4));
    \\        acc += metal::simd_shuffle_xor(acc, ushort(16));
    \\        s[j] = acc;
    \\      }
    \\      if (r0 == 0) {
    \\        #pragma clang loop unroll(full)
    \\        for (int j = 0; j < 4; ++j) {
    \\          const int n = n0 + u * 16 + int(cb) + j;
    \\          if (n < nb) scores[size_t(l) * nb + n] = n < seen ? s[j] : -INFINITY;
    \\        }
    \\      }
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
;
var idx_tile_nax_def = Def{ .name = "sushi_index_tile_nax", .ins = &.{ "q", "keys", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_TILE_NAX_SOURCE, .header = metal_def.NAX_HEADER };

/// Threads a top-k threadgroup runs; `probeTopk` halves it where the GPU caps a kernel lower.
pub var topk_tg: usize = 1024;

/// Launches the top-k kernels (one threadgroup a row, chunked and merged, cut at each row's length) at `topk_tg`
/// threads, halving it until they run: Metal grants them fewer than 1024 threads a group on some GPUs (M1, M2). Every
/// arch whose forward launches one runs this at its load, before a plan records a launch; all four are launched, so
/// the width is the GPU's, whichever arch loads first.
pub fn probeTopk(s: mlx.mlx_stream) !void {
    defer mlx.expected_refusal = null;
    const widest = topk_tg;
    while (true) {
        // The floor's refusal is the load's error, logged as one.
        mlx.expected_refusal = if (topk_tg > 32) "Thread group size" else null;
        probeTopkOnce(s) catch |e| {
            if (e != error.MlxError or topk_tg <= 32 or !mlx.takeErrorIf("Thread group size")) return e;
            topk_tg /= 2;
            continue;
        };
        if (topk_tg < widest) log.info("[engine] top-k kernels run {d} threads a group on this GPU (widest {d})\n", .{ topk_tg, widest });
        return;
    }
}

fn probeTopkOnce(s: mlx.mlx_stream) !void {
    const host = mlx.engine.enter(s);
    defer host.end();
    const zeros: [64]f32 = @splat(0);
    const x = try mlx.newData(&zeros, &.{ 1, 64 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const lens = try mlx.newData(&[_]i32{64}, &.{ 1, 1 }, .int32);
    defer _ = mlx.mlx_array_free(lens);
    var outs: [3]A = undefined;
    var made: usize = 0;
    defer for (outs[0..made]) |o| {
        _ = mlx.mlx_array_free(o);
    };
    outs[0] = try topkIndicesSplit(s, x, 4, 1);
    made = 1;
    outs[1] = try topkIndicesSplit(s, x, 4, 2);
    made = 2;
    outs[2] = try topkIndicesBelow(s, x, 1, 4, lens);
    made = 3;
    const vec = mlx.mlx_vector_array_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

/// Chunks a row of `n` scores splits into for its top-k. Past these sizes one threadgroup a row leaves the GPU idle;
/// below them, or at a wide k, the merge costs what the split saves (`sushi-ubench run dsv41.topk`).
pub fn topkSplits(rows: usize, n: usize, k: usize) usize {
    if (rows > topk_split_rows) return 1;
    if (k <= topk_split_max_k) {
        if (n >= (if (rows == 1) topk_split_min_n_one_row else topk_split_min_n)) return topk_splits;
        if (rows == 1 and n >= 32768) return @max(@as(usize, 2), @min(@as(usize, 8), n / 4096));
        return 1;
    }
    if (rows == 1 and k <= 2048 and n >= 16384) {
        const s = @min(@as(usize, 4), n / k);
        return if (s >= 2) s else 1;
    }
    return 1;
}

const topk_split_rows = 16;
const topk_split_max_k = 512;
pub const topk_split_min_n_one_row: usize = 131072;
pub const topk_split_min_n: usize = 262144;
pub const topk_splits: usize = 8;

/// The indices of the `k` largest of each row of `x` `[L, n]` (f32), ascending, ties to the lower index.
pub fn topkIndices(s: mlx.mlx_stream, x: A, k: usize) !A {
    return topkIndicesSplit(s, x, k, topkSplits(dim(x, 0), dim(x, 1), k));
}

/// `topkIndices` of `x` `[rows, n]`, which `topkSplits` leaves in one threadgroup a row, with every pick not under its
/// row's `lens[row]` (int32 `[rows, 1]`) given as -1, in the one launch.
pub fn topkIndicesBelow(s: mlx.mlx_stream, x: A, rows: usize, k: usize, lens: A) !A {
    const kk = try ints(&.{@intCast(k)});
    defer _ = mlx.mlx_array_free(kk);
    var o: [1]A = undefined;
    try launch(s, &topk_below_def, &.{ x, kk, lens }, &.{.{ .shape = &.{ ci(rows), ci(k) }, .dt = .int32 }}, .{ topk_tg, rows, 1 }, .{ topk_tg, 1, 1 }, &.{.{ .name = "TG", .v = ci(topk_tg) }}, &.{}, &o);
    return o[0];
}

/// `topkIndices` over `splits` chunks of each row (1: one threadgroup a row); each chunk holds at least `k` scores.
pub fn topkIndicesSplit(s: mlx.mlx_stream, x: A, k: usize, splits: usize) !A {
    const L = dim(x, 0);
    var o: [1]A = undefined;
    const tmpl: []const Tmpl = &.{.{ .name = "TG", .v = ci(topk_tg) }};
    const spec: []const OutSpec = &.{.{ .shape = &.{ ci(L), ci(k) }, .dt = .int32 }};
    // k rides in a buffer: as a template arg every index width up to index_topk was its own Metal compile.
    const kk = try ints(&.{@intCast(k)});
    defer _ = mlx.mlx_array_free(kk);
    if (splits <= 1) {
        try launch(s, &topk_def, &.{ x, kk }, spec, .{ topk_tg, L, 1 }, .{ topk_tg, 1, 1 }, tmpl, &.{}, &o);
        return o[0];
    }
    const ks = try ints(&.{ @intCast(k), @intCast(splits) });
    defer _ = mlx.mlx_array_free(ks);
    var cand: [1]A = undefined;
    try launch(s, &topk_chunk_def, &.{ x, ks }, &.{.{ .shape = &.{ ci(L), ci(splits * k) }, .dt = .int32 }}, .{ topk_tg * splits, L, 1 }, .{ topk_tg, 1, 1 }, tmpl, &.{}, &cand);
    defer _ = mlx.mlx_array_free(cand[0]);
    try launch(s, &topk_merge_def, &.{ x, cand[0], kk }, spec, .{ topk_tg, L, 1 }, .{ topk_tg, 1, 1 }, tmpl, &.{}, &o);
    return o[0];
}

/// Keys one threadgroup of `indexScoresTile` scores for keys of `dt`: a slice scored at an offset must start on one.
pub fn indexKeyTile(dt: mlx.mlx_dtype) usize {
    return if (dt == .float32) 32 else 64;
}

/// Whether `indexScoresTile` serves `ih` heads of `ihd` channels (the matrix tiles need multiples of 8).
pub fn indexTileFits(ih: usize, ihd: usize, nb: usize) bool {
    return nb > 0 and ih >= 8 and ih <= 64 and ih % 8 == 0 and ihd >= 8 and ihd <= 128 and ihd % 8 == 0;
}

/// Threadgroup SRAM bucket for `sushi_index_scores` (`qs[QS_CAP]`), keeping Hy4 at 8 KiB and DS41/GLM-5 at 16 KiB.
pub fn indexScoresQsCap(ih: usize, ihd: usize) usize {
    const elems = ih * ihd;
    return if (elems <= 2048) 2048 else if (elems <= 4096) 4096 else 8192;
}

/// Scores `[L, nb]` of `q` `[L, IH, IHD]` (f32) against `keys` `[nb, IHD]`, one thread a key: the decode arm. `w`
/// `[L, IH]` are the head weights, times `wscale`; a key past the groups row l sees, `(p0 + l + 1) / ratio`, is -inf.
pub fn indexScores(s: mlx.mlx_stream, q: A, keys: A, w: A, wscale: f32, p0: i32, ratio: usize) !A {
    const L = dim(q, 0);
    const ih = dim(q, 1);
    const ihd = dim(q, 2);
    if (ih == 0 or ih > 64 or ihd == 0 or ihd > 128 or ih * ihd > 8192) return error.UnsupportedIndexGeometry;
    const nb = dim(keys, 0);
    const meta = try ints(&.{ p0, @intCast(ratio) });
    defer _ = mlx.mlx_array_free(meta);
    const wsc = try mlx.newData(&[_]f32{wscale}, &.{1}, .float32);
    defer _ = mlx.mlx_array_free(wsc);
    const tg: usize = 256;
    var o: [1]A = undefined;
    try launch(s, &idx_score_def, &.{ q, keys, w, meta, wsc }, &.{.{ .shape = &.{ ci(L), ci(nb) }, .dt = .float32 }}, .{ (nb + tg - 1) / tg * tg, L, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "QS_CAP", .v = ci(indexScoresQsCap(ih, ihd)) }, .{ .name = "IH", .v = ci(ih) }, .{ .name = "IHD", .v = ci(ihd) },
    }, &.{.{ .name = "KT", .dt = mlx.mlx_array_dtype(keys) }}, &o);
    return o[0];
}

/// `indexScores` for a wide block on 8x8 matrix ops; `q` in the keys' dtype. `keys` are the list's rows from `key0`
/// on, a multiple of the kernel's key tile, so a slice scores the bits the whole list's columns would.
pub fn indexScoresTile(s: mlx.mlx_stream, q: A, keys: A, w: A, wscale: f32, p0: i32, ratio: usize, key0: usize) !A {
    const L = dim(q, 0);
    const ih = dim(q, 1);
    const ihd = dim(keys, 1);
    const nb = dim(keys, 0);
    if (!indexTileFits(ih, ihd, nb)) return error.UnsupportedIndexGeometry;
    const dt = mlx.mlx_array_dtype(keys);
    const kt = indexKeyTile(dt);
    std.debug.assert(key0 % kt == 0 and mlx.mlx_array_dtype(q) == dt);
    const meta = try ints(&.{ p0, @intCast(ratio), @intCast(key0) });
    defer _ = mlx.mlx_array_free(meta);
    const wsc = try mlx.newData(&[_]f32{wscale}, &.{1}, .float32);
    defer _ = mlx.mlx_array_free(wsc);
    var o: [1]A = undefined;
    if (dt == .bfloat16 and ih == 32 and ihd == 128 and mlx.engine.isStream(s) and nax_gate.verifyQmmNaxAvailable()) {
        const it: usize = 4;
        const step = it * 32;
        try launch(s, &idx_tile_nax_def, &.{ q, keys, w, meta, wsc }, &.{.{ .shape = &.{ ci(L), ci(nb) }, .dt = .float32 }}, .{ (nb + step - 1) / step * 256, (L + 7) / 8, 1 }, .{ 256, 1, 1 }, &.{
            .{ .name = "IT", .v = ci(it) },
        }, &.{}, &o);
        return o[0];
    }
    try launch(s, &idx_tile_def, &.{ q, keys, w, meta, wsc }, &.{.{ .shape = &.{ ci(L), ci(nb) }, .dt = .float32 }}, .{ (nb + kt - 1) / kt * 256, (L + 7) / 8, 1 }, .{ 256, 1, 1 }, &.{
        .{ .name = "IH", .v = ci(ih) }, .{ .name = "IHD", .v = ci(ihd) }, .{ .name = "KT", .v = ci(kt) },
    }, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}
