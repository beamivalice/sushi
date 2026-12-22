//! Sparse top-k & index-score MSL kernel sources (src/sparse_select.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.
const metal_keys = @import("../../metal_keys.zig");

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

pub const TOPK_BELOW_SOURCE = TOPK_PRE ++
    \\const int l = threadgroup_position_in_grid.y, n = x_shape[1];
    \\const auto xr = x + size_t(l) * n;
    \\#define TOPK_HAS_F4 1
    \\#define ELEM(i) sushi_key(xr[i])
    \\#define EMIT(p, i) out[size_t(l) * K + (p)] = (int(i) < lens[l] ? int(i) : -1)
    \\
++ TOPK_BODY;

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
