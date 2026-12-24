//! Affine KV-cache quantization MSL kernel sources (src/kv_quant.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

pub const APPEND_AFFINE_SOURCE: [:0]const u8 =
    \\const uint tid = thread_position_in_grid.x;
    \\const uint row_flat = thread_position_in_grid.y;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint g_global = tid >> 5;
    \\
    \\const uint H = uint(src_k_shape[1]);
    \\const uint S = uint(src_k_shape[2]);
    \\const uint k_dim = uint(src_k_shape[3]);
    \\const uint v_dim = uint(src_v_shape[3]);
    \\const uint k_groups = k_dim / uint(GS);
    \\const uint v_groups = v_dim / uint(GS);
    \\
    \\const uint s_idx = row_flat % S;
    \\const uint bh = row_flat / S;
    \\const uint h_idx = bh % H;
    \\const uint b_idx = bh / H;
    \\
    \\const uint dst_off = uint(meta[0]);
    \\const uint dst_cap = uint(meta[1]);
    \\const uint dst_t = dst_off + s_idx;
    \\
    \\const bool is_v = g_global >= k_groups;
    \\const uint g = is_v ? (g_global - k_groups) : g_global;
    \\const uint n_groups = is_v ? v_groups : k_groups;
    \\const uint dim = is_v ? v_dim : k_dim;
    \\if (g >= n_groups) return;
    \\
    \\const size_t src_base = is_v
    \\    ? (size_t(b_idx) * size_t(src_v_strides[0]) + size_t(h_idx) * size_t(src_v_strides[1]) + size_t(s_idx) * size_t(src_v_strides[2]))
    \\    : (size_t(b_idx) * size_t(src_k_strides[0]) + size_t(h_idx) * size_t(src_k_strides[1]) + size_t(s_idx) * size_t(src_k_strides[2]));
    \\const device T* src_row = (is_v ? src_v : src_k) + src_base;
    \\
    \\constexpr float eps = 1e-7f;
    \\const float n_bins = float((1 << BITS) - 1);
    \\const int vpr = GS / 32;
    \\const size_t in_off = size_t(g) * size_t(GS) + size_t(lane) * size_t(vpr);
    \\
    \\float w_thread[4];
    \\float w_min = metal::numeric_limits<float>::infinity();
    \\float w_max = 0.0f;
    \\for (int i = 0; i < vpr; ++i) {
    \\  float val = float(src_row[in_off + size_t(i)]);
    \\  w_thread[i] = val;
    \\  w_min = min(w_min, val);
    \\  w_max = max(w_max, val);
    \\}
    \\w_min = simd_min(w_min);
    \\w_max = simd_max(w_max);
    \\
    \\const bool bounds_finite = metal::isfinite(w_min) && metal::isfinite(w_max) && (w_min <= w_max);
    \\float scale = eps;
    \\float bias = 0.0f;
    \\if (bounds_finite) {
    \\  const float raw_range = w_max - w_min;
    \\  const float span = metal::isfinite(raw_range) ? (raw_range / n_bins) : (w_max / n_bins - w_min / n_bins);
    \\  scale = max(span, eps);
    \\  bool side = abs(w_min) > abs(w_max);
    \\  scale = side ? scale : -scale;
    \\  float edge = side ? w_min : w_max;
    \\  float q0 = round(edge / scale);
    \\  bool at_zero = (q0 == 0.0f);
    \\  if (at_zero) {
    \\    bias = 0.0f;
    \\  } else {
    \\    bias = edge;
    \\    if (metal::isfinite(q0)) {
    \\      const float refined = edge / q0;
    \\      if (metal::isfinite(refined) && refined != 0.0f) scale = refined;
    \\    }
    \\  }
    \\}
    \\
    \\const size_t dst_row_idx = (size_t(b_idx) * size_t(H) + size_t(h_idx)) * size_t(dst_cap) + size_t(dst_t);
    \\device T* sc_dst = is_v ? v_sc : k_sc;
    \\device T* bi_dst = is_v ? v_bi : k_bi;
    \\if (lane == 0u) {
    \\  const size_t sg_idx = dst_row_idx * size_t(n_groups) + size_t(g);
    \\  sc_dst[sg_idx] = static_cast<T>(scale);
    \\  bi_dst[sg_idx] = static_cast<T>(bias);
    \\}
    \\
    \\uint8_t q_val[4];
    \\for (int i = 0; i < vpr; ++i) {
    \\  const float v = w_thread[i];
    \\  if (!metal::isfinite(v)) {
    \\    q_val[i] = 0u;
    \\    continue;
    \\  }
    \\  const float diff = v - bias;
    \\  const float ratio = metal::isfinite(diff) ? (diff / scale) : (v / scale - bias / scale);
    \\  const float qf = metal::isfinite(ratio) ? metal::clamp(round(ratio), 0.0f, n_bins) : 0.0f;
    \\  q_val[i] = static_cast<uint8_t>(qf);
    \\}
    \\
    \\const size_t row_words = (size_t(dim) * size_t(BITS)) / 32;
    \\const size_t g_words = (size_t(GS) * size_t(BITS)) / 32;
    \\device uint32_t* q_u32 = (is_v ? v_q : k_q) + dst_row_idx * row_words + size_t(g) * g_words;
    \\if (BITS == 8) {
    \\  if (GS == 32) {
    \\    uint32_t b0 = uint32_t(q_val[0]);
    \\    uint32_t h0 = b0 | (simd_shuffle_down(b0, 1) << 8);
    \\    uint32_t h1 = simd_shuffle_down(h0, 2);
    \\    if ((lane & 3u) == 0u) q_u32[lane >> 2] = h0 | (h1 << 16);
    \\  } else if (GS == 64) {
    \\    uint32_t h0 = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 8);
    \\    uint32_t h1 = simd_shuffle_down(h0, 1);
    \\    if ((lane & 1u) == 0u) q_u32[lane >> 1] = h0 | (h1 << 16);
    \\  } else {
    \\    q_u32[lane] = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 8) | (uint32_t(q_val[2]) << 16) | (uint32_t(q_val[3]) << 24);
    \\  }
    \\} else if (BITS == 4) {
    \\  if (GS == 32) {
    \\    uint32_t n0 = uint32_t(q_val[0]);
    \\    uint32_t b0 = n0 | (simd_shuffle_down(n0, 1) << 4);
    \\    uint32_t h0 = b0 | (simd_shuffle_down(b0, 2) << 8);
    \\    uint32_t h1 = simd_shuffle_down(h0, 4);
    \\    if ((lane & 7u) == 0u) q_u32[lane >> 3] = h0 | (h1 << 16);
    \\  } else if (GS == 64) {
    \\    uint32_t b0 = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 4);
    \\    uint32_t h0 = b0 | (simd_shuffle_down(b0, 1) << 8);
    \\    uint32_t h1 = simd_shuffle_down(h0, 2);
    \\    if ((lane & 3u) == 0u) q_u32[lane >> 2] = h0 | (h1 << 16);
    \\  } else {
    \\    uint32_t h0 = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 4) | (uint32_t(q_val[2]) << 8) | (uint32_t(q_val[3]) << 12);
    \\    uint32_t h1 = simd_shuffle_down(h0, 1);
    \\    if ((lane & 1u) == 0u) q_u32[lane >> 1] = h0 | (h1 << 16);
    \\  }
    \\} else {
    \\  device uint8_t* g_out = reinterpret_cast<device uint8_t*>(q_u32);
    \\  if (GS == 32) {
    \\    uint32_t a0 = uint32_t(q_val[0]);
    \\    uint32_t a12 = a0 | (simd_shuffle_down(a0, 1) << 6);
    \\    uint32_t p = a12 | (simd_shuffle_down(a12, 2) << 12);
    \\    if ((lane & 3u) == 0u) {
    \\      size_t o = size_t(lane >> 2) * 3;
    \\      g_out[o] = p & 0xffu;
    \\      g_out[o + 1] = (p >> 8) & 0xffu;
    \\      g_out[o + 2] = (p >> 16) & 0xffu;
    \\    }
    \\  } else if (GS == 64) {
    \\    uint32_t a12 = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 6);
    \\    uint32_t p = a12 | (simd_shuffle_down(a12, 1) << 12);
    \\    if ((lane & 1u) == 0u) {
    \\      size_t o = size_t(lane >> 1) * 3;
    \\      g_out[o] = p & 0xffu;
    \\      g_out[o + 1] = (p >> 8) & 0xffu;
    \\      g_out[o + 2] = (p >> 16) & 0xffu;
    \\    }
    \\  } else {
    \\    uint32_t p = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 6) | (uint32_t(q_val[2]) << 12) | (uint32_t(q_val[3]) << 18);
    \\    size_t o = size_t(lane) * 3;
    \\    g_out[o] = p & 0xffu;
    \\    g_out[o + 1] = (p >> 8) & 0xffu;
    \\    g_out[o + 2] = (p >> 16) & 0xffu;
    \\  }
    \\}
;

pub const APPEND_SYM_I8_SOURCE: [:0]const u8 =
    \\const uint tid = thread_position_in_grid.x;
    \\const uint row_flat = thread_position_in_grid.y;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint g_global = tid >> 5;
    \\
    \\const uint H = uint(src_k_shape[1]);
    \\const uint S = uint(src_k_shape[2]);
    \\const uint k_dim = uint(src_k_shape[3]);
    \\const uint v_dim = uint(src_v_shape[3]);
    \\const uint k_groups = k_dim / uint(GS);
    \\const uint v_groups = v_dim / uint(GS);
    \\
    \\const uint s_idx = row_flat % S;
    \\const uint bh = row_flat / S;
    \\const uint h_idx = bh % H;
    \\const uint b_idx = bh / H;
    \\
    \\const uint dst_off = uint(meta[0]);
    \\const uint dst_cap = uint(meta[1]);
    \\const uint dst_t = dst_off + s_idx;
    \\
    \\const bool is_v = g_global >= k_groups;
    \\const uint g = is_v ? (g_global - k_groups) : g_global;
    \\const uint n_groups = is_v ? v_groups : k_groups;
    \\const uint dim = is_v ? v_dim : k_dim;
    \\if (g >= n_groups) return;
    \\
    \\const size_t src_base = is_v
    \\    ? (size_t(b_idx) * size_t(src_v_strides[0]) + size_t(h_idx) * size_t(src_v_strides[1]) + size_t(s_idx) * size_t(src_v_strides[2]))
    \\    : (size_t(b_idx) * size_t(src_k_strides[0]) + size_t(h_idx) * size_t(src_k_strides[1]) + size_t(s_idx) * size_t(src_k_strides[2]));
    \\const device T* src_row = (is_v ? src_v : src_k) + src_base;
    \\
    \\const bool active = (GS == 16) ? (lane < 16u) : true;
    \\const int vpr = (GS == 16) ? 1 : (GS / 32);
    \\const size_t in_off = size_t(g) * size_t(GS) + size_t(lane) * size_t(vpr);
    \\
    \\float w_thread[4];
    \\float peak = 0.0f;
    \\if (active) {
    \\  for (int i = 0; i < vpr; ++i) {
    \\    float val = float(src_row[in_off + size_t(i)]);
    \\    w_thread[i] = val;
    \\    if (metal::isfinite(val)) peak = max(peak, abs(val));
    \\  }
    \\}
    \\peak = simd_max(peak);
    \\
    \\half sc_h = half(0.0f);
    \\float sc = 0.0f;
    \\if (peak > 0.0f) {
    \\  const float raw = min(precise::divide(peak, 127.0f), 65504.0f);
    \\  sc_h = static_cast<half>(raw);
    \\  sc = float(sc_h);
    \\  if (sc == 0.0f) {
    \\    sc_h = as_type<half>(ushort(1u));
    \\    sc = float(sc_h);
    \\  }
    \\}
    \\
    \\const size_t dst_row_idx = (size_t(b_idx) * size_t(H) + size_t(h_idx)) * size_t(dst_cap) + size_t(dst_t);
    \\if (lane == 0u) {
    \\  device half* sc_dst = is_v ? v_sc : k_sc;
    \\  sc_dst[dst_row_idx * size_t(n_groups) + size_t(g)] = sc_h;
    \\}
    \\
    \\uint8_t q_val[4] = { 0u, 0u, 0u, 0u };
    \\if (active) {
    \\  for (int i = 0; i < vpr; ++i) {
    \\    const float v = w_thread[i];
    \\    if (!metal::isfinite(v) || sc == 0.0f) {
    \\      q_val[i] = 0u;
    \\    } else {
    \\      const int qi = static_cast<int>(metal::clamp(rint(precise::divide(v, sc)), -127.0f, 127.0f));
    \\      q_val[i] = static_cast<uint8_t>(static_cast<int8_t>(qi));
    \\    }
    \\  }
    \\}
    \\
    \\const size_t row_words = size_t(dim) / 4;
    \\const size_t g_words = size_t(GS) / 4;
    \\device uint32_t* q_u32 = (is_v ? v_q : k_q) + dst_row_idx * row_words + size_t(g) * g_words;
    \\if (GS == 16 || GS == 32) {
    \\  uint32_t b0 = uint32_t(q_val[0]);
    \\  uint32_t h0 = b0 | (simd_shuffle_down(b0, 1) << 8);
    \\  uint32_t h1 = simd_shuffle_down(h0, 2);
    \\  if (active && (lane & 3u) == 0u) q_u32[lane >> 2] = h0 | (h1 << 16);
    \\} else if (GS == 64) {
    \\  uint32_t h0 = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 8);
    \\  uint32_t h1 = simd_shuffle_down(h0, 1);
    \\  if ((lane & 1u) == 0u) q_u32[lane >> 1] = h0 | (h1 << 16);
    \\} else {
    \\  q_u32[lane] = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 8) | (uint32_t(q_val[2]) << 16) | (uint32_t(q_val[3]) << 24);
    \\}
;

pub const QUANTIZE_SYM_I8_SOURCE: [:0]const u8 =
    \\const uint tid = thread_position_in_grid.x;
    \\const uint row = thread_position_in_grid.y;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint g = tid >> 5;
    \\const uint dim = uint(x_shape[1]);
    \\const uint n_groups = dim / uint(GS);
    \\if (g >= n_groups) return;
    \\
    \\const device T* src_row = x + size_t(row) * size_t(dim);
    \\const bool active = (GS == 16) ? (lane < 16u) : true;
    \\const int vpr = (GS == 16) ? 1 : (GS / 32);
    \\const size_t in_off = size_t(g) * size_t(GS) + size_t(lane) * size_t(vpr);
    \\
    \\float w_thread[4];
    \\float peak = 0.0f;
    \\if (active) {
    \\  for (int i = 0; i < vpr; ++i) {
    \\    float val = float(src_row[in_off + size_t(i)]);
    \\    w_thread[i] = val;
    \\    if (metal::isfinite(val)) peak = max(peak, abs(val));
    \\  }
    \\}
    \\peak = simd_max(peak);
    \\
    \\half sc_h = half(0.0f);
    \\float sc = 0.0f;
    \\if (peak > 0.0f) {
    \\  const float raw = min(precise::divide(peak, 127.0f), 65504.0f);
    \\  sc_h = static_cast<half>(raw);
    \\  sc = float(sc_h);
    \\  if (sc == 0.0f) {
    \\    sc_h = as_type<half>(ushort(1u));
    \\    sc = float(sc_h);
    \\  }
    \\}
    \\
    \\if (lane == 0u) sc_out[size_t(row) * size_t(n_groups) + size_t(g)] = sc_h;
    \\
    \\uint8_t q_val[4] = { 0u, 0u, 0u, 0u };
    \\if (active) {
    \\  for (int i = 0; i < vpr; ++i) {
    \\    const float v = w_thread[i];
    \\    if (!metal::isfinite(v) || sc == 0.0f) {
    \\      q_val[i] = 0u;
    \\    } else {
    \\      const int qi = static_cast<int>(metal::clamp(rint(precise::divide(v, sc)), -127.0f, 127.0f));
    \\      q_val[i] = static_cast<uint8_t>(static_cast<int8_t>(qi));
    \\    }
    \\  }
    \\}
    \\
    \\const size_t row_words = size_t(dim) / 4;
    \\const size_t g_words = size_t(GS) / 4;
    \\device uint32_t* q_u32 = q_out + size_t(row) * row_words + size_t(g) * g_words;
    \\if (GS == 16 || GS == 32) {
    \\  uint32_t b0 = uint32_t(q_val[0]);
    \\  uint32_t h0 = b0 | (simd_shuffle_down(b0, 1) << 8);
    \\  uint32_t h1 = simd_shuffle_down(h0, 2);
    \\  if (active && (lane & 3u) == 0u) q_u32[lane >> 2] = h0 | (h1 << 16);
    \\} else if (GS == 64) {
    \\  uint32_t h0 = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 8);
    \\  uint32_t h1 = simd_shuffle_down(h0, 1);
    \\  if ((lane & 1u) == 0u) q_u32[lane >> 1] = h0 | (h1 << 16);
    \\} else {
    \\  q_u32[lane] = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 8) | (uint32_t(q_val[2]) << 16) | (uint32_t(q_val[3]) << 24);
    \\}
;

pub const DEQUANTIZE_SYM_I8_SOURCE: [:0]const u8 =
    \\const uint w = thread_position_in_grid.x;
    \\const uint row = thread_position_in_grid.y;
    \\const uint words = uint(q_shape[1]);
    \\if (w >= words) return;
    \\const uint n_groups = uint(sc_shape[1]);
    \\const uint g = (w * 4u) / uint(GS);
    \\const float scale_raw = float(sc[size_t(row) * size_t(n_groups) + size_t(g)]);
    \\const float scale = isfinite(scale_raw) ? scale_raw : 0.0f;
    \\const float limit = metal::is_same<T, half>::value ? 65504.0f : (127.0f * 65504.0f);
    \\const char4 b = as_type<char4>(q[size_t(row) * size_t(words) + size_t(w)]);
    \\device T* dst = out + size_t(row) * size_t(words) * 4u + size_t(w) * 4u;
    \\dst[0] = static_cast<T>(clamp(float(b.x) * scale, -limit, limit));
    \\dst[1] = static_cast<T>(clamp(float(b.y) * scale, -limit, limit));
    \\dst[2] = static_cast<T>(clamp(float(b.z) * scale, -limit, limit));
    \\dst[3] = static_cast<T>(clamp(float(b.w) * scale, -limit, limit));
;
