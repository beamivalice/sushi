// KV-cache quantization backend.
//
// This module owns the storage / dispatch contract between the cache
// (`KVCache` in `kv_cache.zig`) and the attention call sites. SDPA always
// reads dense `[B, H, T, head_dim]` tensors via `KVCache.denseView` — what the
// cache buffers actually hold is decided here.
//
// One non-trivial scheme: affine group-wise quantization at 4, 6 or 8 bits,
// mathematically identical to mlx-c's `mlx_quantize` weight path. The buffers
// grow to 3 arrays per K and V (q, scales, biases); attention is unchanged
// because `denseView` calls `dequantizeAffine` before returning.
//
// Adding a scheme: one `Scheme` variant, a quantize/dequantize pair here,
// one arm each in `KVCache.update` (write) and `KVCache.denseView` (read).
// SDPA call sites never change; the cache contract holds. The fused
// quantized-attention kernels key on the affine triple (`trunk.zig`).

const std = @import("std");
const mlx = @import("mlx.zig");
const kv_quant_config = @import("kv_quant_config.zig");
const expectError = @import("test_expect.zig").expectError;

pub const Scheme = kv_quant_config.Scheme;
pub const KVQuantConfig = kv_quant_config.KVQuantConfig;
pub const packedWords = kv_quant_config.packedWords;
pub const unpackedDim = kv_quant_config.unpackedDim;
pub const KvCacheChoice = kv_quant_config.KvCacheChoice;

/// One quantized K or V triple. Layout for input shape `[..., D]`:
///   q      : `[..., D * bits / 32]` uint32   (packed)
///   scales : `[..., D / group_size]` bf16
///   biases : `[..., D / group_size]` bf16
///
/// Owns its three array handles. Caller frees via `deinit`.
pub const QuantizedKV = struct {
    q: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,

    pub fn deinit(self: *QuantizedKV) void {
        _ = mlx.mlx_array_free(self.q);
        _ = mlx.mlx_array_free(self.scales);
        _ = mlx.mlx_array_free(self.biases);
        self.q = mlx.mlx_array_new();
        self.scales = mlx.mlx_array_new();
        self.biases = mlx.mlx_array_new();
    }
};

/// Affine quantize `dense_x` group-wise along the last axis. Returns a
/// `QuantizedKV` triple owned by the caller. Caller's input `dense_x` is
/// not consumed (refcount semantics — the caller still owns it).
pub fn quantizeAffine(
    s: mlx.mlx_stream,
    dense_x: mlx.mlx_array,
    group_size: u32,
    bits: u8,
) !QuantizedKV {
    var vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);

    try mlx.check(mlx.mlx_quantize(
        &vec,
        dense_x,
        mlx.mlx_optional_int.some(@intCast(group_size)),
        mlx.mlx_optional_int.some(@intCast(bits)),
        "affine",
        .{}, // global_scale (null)
        s,
    ));

    // mlx-c convention: the vector contains [q, scales, biases] in that order.
    // Mirror the unpack pattern used elsewhere when consuming a
    // `mlx_vector_array` (e.g. concatenate fan-out).
    const n = mlx.mlx_vector_array_size(vec);
    if (n != 3) return error.UnexpectedQuantizeOutput;

    var out: QuantizedKV = .{
        .q = mlx.mlx_array_new(),
        .scales = mlx.mlx_array_new(),
        .biases = mlx.mlx_array_new(),
    };
    errdefer out.deinit();

    try mlx.check(mlx.mlx_vector_array_get(&out.q, vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.scales, vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.biases, vec, 2));
    return out;
}

/// Affine dequantize a `(q, scales, biases)` triple to the scales dtype. Caller
/// owns the returned array.
pub fn dequantizeAffine(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,
    group_size: u32,
    bits: u8,
) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_dequantize(
        &out,
        q,
        scales,
        biases,
        mlx.mlx_optional_int.some(@intCast(group_size)),
        mlx.mlx_optional_int.some(@intCast(bits)),
        "affine",
        .{}, // global_scale (null)
        .{ .value = mlx.mlx_array_dtype(scales), .has_value = true },
        s,
    ));
    return out;
}

/// Fused paired K+V affine quantize-and-append Metal kernel (`sushi_kv_quant_append`).
/// Reads strided 4D `[B, H, S, K_dim]` and `[B, H, S, V_dim]` inputs (last stride == 1) and writes
/// bit-identical affine-quantized codes, scales, and biases directly into `[B, H, dst_cap, ...]`
/// cache buffers at sequence offset `meta[0]` (`dst_cap = meta[1]`).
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

var append_affine_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getAppendAffineKernel() !mlx.mlx_fast_metal_kernel {
    if (append_affine_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "src_k", "src_v", "meta" };
    const outs = [_][*:0]const u8{ "k_q", "k_sc", "k_bi", "v_q", "v_sc", "v_bi" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    // `ensure_row_contiguous = false`: reads transposed [B, H, S, D] directly via `_strides` with zero copy.
    const k = mlx.mlx_fast_metal_kernel_new("sushi_kv_quant_append", iv, ov, APPEND_AFFINE_SOURCE, "", false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    append_affine_kernel = k;
    return k;
}

const AppendCfgKey = struct {
    dtype: mlx.mlx_dtype,
    bits: u8,
    gs: u32,
    total_groups: c_int,
    row_count: c_int,
};

const AppendCfgCache = struct {
    const cap = 32;
    keys: [cap]AppendCfgKey = undefined,
    cfgs: [cap]mlx.mlx_fast_metal_kernel_config = undefined,
    len: usize = 0,
    next: usize = 0,

    fn get(self: *AppendCfgCache, key: AppendCfgKey) ?mlx.mlx_fast_metal_kernel_config {
        for (self.keys[0..self.len], self.cfgs[0..self.len]) |k, c| {
            if (std.meta.eql(k, key)) return c;
        }
        return null;
    }

    fn put(self: *AppendCfgCache, key: AppendCfgKey, cfg: mlx.mlx_fast_metal_kernel_config) void {
        if (self.len < cap) {
            self.keys[self.len] = key;
            self.cfgs[self.len] = cfg;
            self.len += 1;
        } else {
            _ = mlx.mlx_fast_metal_kernel_config_free(self.cfgs[self.next]);
            self.keys[self.next] = key;
            self.cfgs[self.next] = cfg;
            self.next = (self.next + 1) % cap;
        }
    }
};

var append_affine_cfgs: AppendCfgCache = .{};

/// True when `appendAffineInPlace` can quantize and write `new_k` and `new_v` directly into the
/// engine KV cache buffers in a single dispatch (replacing contiguous copies + 2 quantizes + 6 slice updates).
pub fn appendAffineApplies(
    s: mlx.mlx_stream,
    new_k: mlx.mlx_array,
    new_v: mlx.mlx_array,
    group_size: u32,
    bits: u8,
) bool {
    if (!mlx.engine.enabled or !mlx.engine.isStream(s)) return false;
    if (!mlx.engine.isOurs(new_k) or !mlx.engine.isOurs(new_v)) return false;
    if (!KVQuantConfig.supportedBits(bits)) return false;
    if (group_size != 32 and group_size != 64 and group_size != 128) return false;
    const dt = mlx.mlx_array_dtype(new_k);
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return false;
    if (mlx.mlx_array_dtype(new_v) != dt) return false;
    if (mlx.mlx_array_ndim(new_k) != 4 or mlx.mlx_array_ndim(new_v) != 4) return false;
    const ks = mlx.getShape(new_k);
    const vs = mlx.getShape(new_v);
    if (ks[0] <= 0 or ks[1] <= 0 or ks[2] <= 0 or ks[3] <= 0 or vs[3] <= 0) return false;
    if (vs[0] != ks[0] or vs[1] != ks[1] or vs[2] != ks[2]) return false;
    const gs: c_int = @intCast(group_size);
    if (@rem(ks[3], gs) != 0 or @rem(vs[3], gs) != 0) return false;
    // `group_fills_words` (`proof/sdpa-kvq/KvQuantBitLayout.lean`): whole-group divisibility
    // for gs in {32, 64, 128} implies word alignment for Q4/Q8 without multiplying `D * bits`.
    if (bits != 4 and bits != 8) {
        if (@rem(@as(i64, ks[3]) * @as(i64, bits), 32) != 0 or @rem(@as(i64, vs[3]) * @as(i64, bits), 32) != 0) return false;
    }
    const total_groups_i64 = @as(i64, @divExact(ks[3], gs)) + @as(i64, @divExact(vs[3], gs));
    if (total_groups_i64 * 32 > std.math.maxInt(c_int)) return false;
    const kst = mlx.mlx_array_strides(new_k);
    const vst = mlx.mlx_array_strides(new_v);
    if (kst[3] != 1 or vst[3] != 1) return false;
    const max_i64: usize = @intCast(std.math.maxInt(i64));
    if (kst[0] > max_i64 or kst[1] > max_i64 or kst[2] > max_i64 or vst[0] > max_i64 or vst[1] > max_i64 or vst[2] > max_i64) return false;
    const rows_i64 = @as(i64, ks[0]) * @as(i64, ks[1]) * @as(i64, ks[2]);
    if (rows_i64 <= 0 or rows_i64 > std.math.maxInt(c_int)) return false;
    return true;
}

/// Quantizes `new_k` and `new_v` and writes all 6 affine outputs directly into `dsts`
/// (`{ k_q, k_sc, k_bi, v_q, v_sc, v_bi }`) at sequence offset `offset` (buffer capacity `dst_cap`).
pub fn appendAffineInPlace(
    s: mlx.mlx_stream,
    new_k: mlx.mlx_array,
    new_v: mlx.mlx_array,
    dsts: *const [6]mlx.mlx_array,
    offset: usize,
    dst_cap: usize,
    group_size: u32,
    bits: u8,
) !void {
    const scope = mlx.engine.enter(s);
    defer scope.end();
    if (!appendAffineApplies(s, new_k, new_v, group_size, bits)) {
        mlx.engine.setRefusal("kv_quant.appendAffineInPlace: an append whose keys and values do not fit the affine kernel");
        return error.TensorUnsupported;
    }
    const dt = mlx.mlx_array_dtype(new_k);
    const ks = mlx.getShape(new_k);
    const vs = mlx.getShape(new_v);
    const new_len: usize = @intCast(ks[2]);
    if (dst_cap > std.math.maxInt(i32) or offset > dst_cap or new_len > dst_cap - offset) return error.TensorShape;
    const gs: c_int = @intCast(group_size);
    const k_groups = @divExact(ks[3], gs);
    const v_groups = @divExact(vs[3], gs);
    const cap_c: c_int = @intCast(dst_cap);
    const exp_last = [6]c_int{ packedWords(ks[3], bits), k_groups, k_groups, packedWords(vs[3], bits), v_groups, v_groups };
    const exp_dt = [6]mlx.mlx_dtype{ .uint32, dt, dt, .uint32, dt, dt };
    for (dsts, 0..) |d, i| {
        if (!mlx.engine.isOurs(d)) {
            mlx.engine.setRefusal("kv_quant.appendAffineInPlace: an affine destination that is not an engine tensor");
            return error.TensorUnsupported;
        }
        if (mlx.mlx_array_ndim(d) != 4) return error.TensorShape;
        if (mlx.mlx_array_dtype(d) != exp_dt[i]) return error.TensorDtype;
        const sh = mlx.getShape(d);
        if (sh[0] != ks[0] or sh[1] != ks[1] or sh[2] != cap_c or sh[3] != exp_last[i]) return error.TensorShape;
    }
    const total_groups = k_groups + v_groups;
    const row_count: c_int = ks[0] * ks[1] * ks[2];
    const key: AppendCfgKey = .{
        .dtype = dt,
        .bits = bits,
        .gs = group_size,
        .total_groups = total_groups,
        .row_count = row_count,
    };
    const cfg = append_affine_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const dummy = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dummy, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dummy, 1, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dummy, 1, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dummy, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dummy, 1, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dummy, 1, dt));
        const gx: c_int = total_groups * 32;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, gx, row_count, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, @min(gx, 256), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BITS", @intCast(bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GS", gs));
        append_affine_cfgs.put(key, c);
        break :blk c;
    };
    const mv = [_]i32{ @intCast(offset), @intCast(dst_cap) };
    const meta = try mlx.newData(&mv, &.{2}, .int32);
    defer _ = mlx.mlx_array_free(meta);
    const ins = [_]mlx.mlx_array{ new_k, new_v, meta };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    try mlx.check(mlx.kernelApplyInPlace(try getAppendAffineKernel(), iv, cfg, s, dsts) orelse {
        mlx.engine.setRefusal("kv_quant.appendAffineInPlace: the affine append kernel refused its destinations");
        return error.TensorUnsupported;
    });
}

// ── Tests ──

const testing = std.testing;

/// Build a `[1, 1, 8, head_dim]` bf16 tensor whose values vary smoothly per
/// position so quantization error is non-trivial but bounded.
fn buildSmoothBf16(s: mlx.mlx_stream, head_dim: c_int) !mlx.mlx_array {
    const T: usize = 8;
    const D: usize = @intCast(head_dim);
    const buf = try testing.allocator.alloc(f32, T * D);
    defer testing.allocator.free(buf);
    for (0..T) |t| {
        for (0..D) |d| {
            // Range roughly [-1, 1]; smooth so adjacent group elements are
            // close (best case for affine), with some variation across groups.
            const fi: f32 = @floatFromInt(t * D + d);
            const denom: f32 = @floatFromInt(T * D);
            buf[t * D + d] = (fi / denom) * 2.0 - 1.0;
        }
    }
    const shape = [_]c_int{ 1, 1, @intCast(T), head_dim };
    const f32_arr = try mlx.newData(buf.ptr, &shape, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var bf16_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(bf16_arr);
    try mlx.check(mlx.mlx_astype(&bf16_arr, f32_arr, .bfloat16, s));
    return bf16_arr;
}

/// Read a flat float32 host buffer for a small array (eval-and-copy via
/// `mlx_astype` to float32 then reshape to 1D).
fn readF32Flat(s: mlx.mlx_stream, arr: mlx.mlx_array, allocator: std.mem.Allocator) ![]f32 {
    var f32_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32_view);
    try mlx.check(mlx.mlx_astype(&f32_view, arr, .float32, s));

    const n: c_int = @intCast(mlx.mlx_array_size(f32_view));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    {
        const sh = [_]c_int{n};
        try mlx.check(mlx.mlx_reshape(&flat, f32_view, &sh, 1, s));
    }
    {
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        _ = mlx.mlx_vector_array_append_value(ev, flat);
        try mlx.check(mlx.mlx_eval(ev));
    }
    const ptr = mlx.mlx_array_data_float32(flat) orelse return error.NullData;
    const out = try allocator.alloc(f32, @intCast(n));
    @memcpy(out, ptr[0..@intCast(n)]);
    return out;
}

test "quantizeAffine + dequantizeAffine round-trip at 4 bits" {
    const s = mlx.gpuStream();
    const src = try buildSmoothBf16(s, 256);
    defer _ = mlx.mlx_array_free(src);

    var qkv = try quantizeAffine(s, src, 64, 4);
    defer qkv.deinit();

    // Shape sanity: q is [..., D * bits / 32] = [..., 256 * 4 / 32] = [..., 32]
    const q_shape = mlx.getShape(qkv.q);
    try testing.expectEqual(@as(c_int, 32), q_shape[q_shape.len - 1]);
    // scales/biases last dim = D / group_size = 256 / 64 = 4
    const sc_shape = mlx.getShape(qkv.scales);
    try testing.expectEqual(@as(c_int, 4), sc_shape[sc_shape.len - 1]);

    const deq = try dequantizeAffine(s, qkv.q, qkv.scales, qkv.biases, 64, 4);
    defer _ = mlx.mlx_array_free(deq);

    const orig = try readF32Flat(s, src, testing.allocator);
    defer testing.allocator.free(orig);
    const got = try readF32Flat(s, deq, testing.allocator);
    defer testing.allocator.free(got);

    try testing.expectEqual(orig.len, got.len);
    var max_err: f32 = 0;
    for (orig, got) |o, g| {
        try testing.expect(!std.math.isNan(g));
        const e = @abs(o - g);
        if (e > max_err) max_err = e;
    }
    // 4-bit affine on smooth data with group=64: empirical ceiling well under 0.05.
    try testing.expect(max_err < 0.05);
}

test "quantizeAffine + dequantizeAffine round-trip at 8 bits" {
    const s = mlx.gpuStream();
    const src = try buildSmoothBf16(s, 256);
    defer _ = mlx.mlx_array_free(src);

    var qkv = try quantizeAffine(s, src, 64, 8);
    defer qkv.deinit();

    // Shape: q = [..., 256 * 8 / 32] = [..., 64]
    const q_shape = mlx.getShape(qkv.q);
    try testing.expectEqual(@as(c_int, 64), q_shape[q_shape.len - 1]);

    const deq = try dequantizeAffine(s, qkv.q, qkv.scales, qkv.biases, 64, 8);
    defer _ = mlx.mlx_array_free(deq);

    const orig = try readF32Flat(s, src, testing.allocator);
    defer testing.allocator.free(orig);
    const got = try readF32Flat(s, deq, testing.allocator);
    defer testing.allocator.free(got);

    var max_err: f32 = 0;
    for (orig, got) |o, g| {
        try testing.expect(!std.math.isNan(g));
        const e = @abs(o - g);
        if (e > max_err) max_err = e;
    }
    // 8-bit affine: ~256x finer steps than 4-bit; expect < 0.005 on smooth data.
    try testing.expect(max_err < 0.01);
}

test "kv6 is a first-class wire value: parsed, named and served by GLM's latent backend" {
    const t = std.testing;
    const six = KVQuantConfig.affine(6);
    try t.expectEqual(six, KVQuantConfig.fromJsonValue(.{ .string = "6" }).?);
    try t.expectEqual(six, KVQuantConfig.fromJsonValue(.{ .integer = 6 }).?);
    try t.expectEqual(@as(?KVQuantConfig, null), KVQuantConfig.fromJsonValue(.{ .string = "5" }));
    try t.expectEqual(@as(?KVQuantConfig, null), KVQuantConfig.fromJsonValue(.{ .integer = 7 }));
    try t.expectEqualStrings("6", six.wireName());
    try t.expectEqualStrings("kv6", (KvCacheChoice{ .config = six, .source = .default }).label());
    // Every wire name parses back to its own config.
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(4), six, KVQuantConfig.affine(8) }) |c| {
        try t.expectEqual(c, KVQuantConfig.fromJsonValue(.{ .string = c.wireName() }).?);
    }
}

fn roundTripRms(bits: u8) !f64 {
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x6b76);
    const rnd = prng.random();
    const n = 64 * 256;
    const host = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(host);
    for (host) |*v| v.* = rnd.floatNorm(f32) * 3.0;
    const shape = [_]c_int{ 64, 256 };
    const f32_arr = try mlx.newData(host.ptr, &shape, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var src = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(src);
    try mlx.check(mlx.mlx_astype(&src, f32_arr, .bfloat16, s));

    var qkv = try quantizeAffine(s, src, 64, bits);
    defer qkv.deinit();
    try testing.expectEqual(@as(c_int, 8) * bits, mlx.getShape(qkv.q)[1]);
    const deq = try dequantizeAffine(s, qkv.q, qkv.scales, qkv.biases, 64, bits);
    defer _ = mlx.mlx_array_free(deq);

    const orig = try readF32Flat(s, src, testing.allocator);
    defer testing.allocator.free(orig);
    const got = try readF32Flat(s, deq, testing.allocator);
    defer testing.allocator.free(got);
    var sum: f64 = 0;
    for (orig, got) |o, g| sum += (o - g) * (o - g);
    return @sqrt(sum / n);
}

test "kv6 round-trip error sits between kv4 and kv8" {
    const e4 = try roundTripRms(4);
    const e6 = try roundTripRms(6);
    const e8 = try roundTripRms(8);
    // Step size shrinks 4x per two bits; bf16 scales put a floor under kv8.
    try testing.expect(e6 < e4 / 3.0);
    try testing.expect(e6 > e8 * 2.0);
}

test "a load's KV choice: --kv-quant > setting > the kv8 default, each named by its source" {
    const t = std.testing;
    try t.expectEqual(KVQuantConfig.affine(8), KVQuantConfig.engine_default);
    const unflagged = KvCacheChoice.resolve(null, null);
    try t.expectEqual(KVQuantConfig.affine(8), unflagged.config);
    try t.expectEqualStrings("kv8", unflagged.label());
    try t.expectEqualStrings("default", unflagged.sourceName());
    const flagged = KvCacheChoice.resolve(KVQuantConfig.affine(4), null);
    try t.expectEqualStrings("kv4", flagged.label());
    try t.expectEqualStrings("--kv-quant", flagged.sourceName());
    const flag_wins = KvCacheChoice.resolve(KVQuantConfig.affine(4), KVQuantConfig.dense);
    try t.expectEqual(KVQuantConfig.affine(4), flag_wins.config);
    try t.expectEqualStrings("--kv-quant", flag_wins.sourceName());
    const set = KvCacheChoice.resolve(null, KVQuantConfig.dense);
    try t.expectEqual(KVQuantConfig.dense, set.config);
    try t.expectEqualStrings("off", set.label());
    try t.expectEqualStrings("model-settings.json", set.sourceName());
}

test "KVQuantConfig.affine builds a sane config" {
    const c4 = KVQuantConfig.affine(4);
    try testing.expectEqual(Scheme.affine, c4.scheme);
    try testing.expectEqual(@as(u8, 4), c4.bits);
    try testing.expectEqual(@as(u32, 64), c4.group_size);

    const c8 = KVQuantConfig.affine(8);
    try testing.expectEqual(@as(u8, 8), c8.bits);

    const cd = KVQuantConfig.dense;
    try testing.expectEqual(Scheme.off, cd.scheme);
}

test "every model, GLM included, defaults to kv8 and 16 selects BF16" {
    const choice = KvCacheChoice.resolve(null, null);
    try std.testing.expectEqual(KVQuantConfig.affine(8), choice.config);
    try std.testing.expectEqualStrings("default", choice.sourceName());
    try std.testing.expectEqual(KVQuantConfig.dense, KVQuantConfig.fromJsonValue(.{ .string = "16" }).?);
    try std.testing.expectEqual(KVQuantConfig.dense, KVQuantConfig.fromJsonValue(.{ .integer = 16 }).?);
    try std.testing.expectEqual(KVQuantConfig.dense, KvCacheChoice.resolve(KVQuantConfig.fromJsonValue(.{ .string = "16" }).?, null).config);
}

test "appendAffineInPlace: bit-exact parity with quantizeAffine + slice_update across bits 4/6/8, gs 32/64/128, strided and asymmetric K/V" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const ta = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xAFFE_9012);
    const rnd = prng.random();

    const Cases = struct {
        batch: c_int = 1,
        bits: u8,
        gs: u32,
        dt: mlx.mlx_dtype,
        k_dim: c_int,
        v_dim: c_int,
        seq: c_int,
        strided: bool,
    };
    const cases = [_]Cases{
        .{ .bits = 8, .gs = 64, .dt = .bfloat16, .k_dim = 256, .v_dim = 256, .seq = 1, .strided = false },
        .{ .bits = 8, .gs = 64, .dt = .bfloat16, .k_dim = 256, .v_dim = 256, .seq = 4, .strided = true },
        .{ .batch = 2, .bits = 8, .gs = 64, .dt = .bfloat16, .k_dim = 256, .v_dim = 256, .seq = 3, .strided = true },
        .{ .bits = 4, .gs = 64, .dt = .bfloat16, .k_dim = 256, .v_dim = 256, .seq = 4, .strided = true },
        .{ .bits = 6, .gs = 64, .dt = .bfloat16, .k_dim = 256, .v_dim = 256, .seq = 3, .strided = true },
        .{ .bits = 8, .gs = 32, .dt = .bfloat16, .k_dim = 192, .v_dim = 128, .seq = 2, .strided = true },
        .{ .bits = 4, .gs = 32, .dt = .float16, .k_dim = 128, .v_dim = 128, .seq = 3, .strided = true },
        .{ .bits = 6, .gs = 32, .dt = .bfloat16, .k_dim = 192, .v_dim = 128, .seq = 2, .strided = false },
        .{ .bits = 8, .gs = 128, .dt = .float32, .k_dim = 256, .v_dim = 256, .seq = 2, .strided = true },
        .{ .bits = 4, .gs = 128, .dt = .bfloat16, .k_dim = 256, .v_dim = 128, .seq = 2, .strided = true },
        .{ .bits = 6, .gs = 128, .dt = .bfloat16, .k_dim = 256, .v_dim = 256, .seq = 2, .strided = false },
    };

    const H: c_int = 2;
    const cap: c_int = 16;
    const off: c_int = 5;

    const readBytes = struct {
        fn run(a: std.mem.Allocator, arr: mlx.mlx_array, st: mlx.mlx_stream) ![]u8 {
            var c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_contiguous(&c, arr, false, st));
            try mlx.check(mlx.mlx_array_eval(c));
            const nbytes = mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c);
            const raw: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(c) orelse return error.NullData);
            return a.dupe(u8, raw[0..nbytes]);
        }
    }.run;

    for (cases) |c| {
        const makeInput = struct {
            fn run(alloc: std.mem.Allocator, r: std.Random, b: c_int, h: c_int, seq: c_int, d: c_int, dt: mlx.mlx_dtype, strided: bool, st: mlx.mlx_stream) !mlx.mlx_array {
                const n: usize = @intCast(b * h * seq * d);
                const buf = try alloc.alloc(f32, n);
                defer alloc.free(buf);
                for (buf, 0..) |*v, idx| {
                    // Exercise all-negative, all-positive, all-zero, and mixed-sign groups.
                    const grp = idx / 32;
                    v.* = switch (grp % 4) {
                        0 => -5.0 - r.float(f32) * 3.0, // strictly negative (tests w_max = 0)
                        1 => 2.0 + r.float(f32) * 4.0, // strictly positive
                        2 => 0.0, // exact zeros (tests eps floor)
                        else => (r.float(f32) - 0.5) * 12.0,
                    };
                }
                if (strided) {
                    const sh = [_]c_int{ b, seq, h, d };
                    const f32_a = try mlx.newData(buf.ptr, &sh, .float32);
                    defer _ = mlx.mlx_array_free(f32_a);
                    var cast = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(cast);
                    try mlx.check(mlx.mlx_astype(&cast, f32_a, dt, st));
                    var tr = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(tr);
                    const perm = [_]c_int{ 0, 2, 1, 3 };
                    try mlx.check(mlx.mlx_transpose_axes(&tr, cast, &perm, 4, st));
                    return tr;
                }
                const sh = [_]c_int{ b, h, seq, d };
                const f32_a = try mlx.newData(buf.ptr, &sh, .float32);
                defer _ = mlx.mlx_array_free(f32_a);
                var cast = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(cast);
                try mlx.check(mlx.mlx_astype(&cast, f32_a, dt, st));
                return cast;
            }
        }.run;

        const B = c.batch;
        const new_k = try makeInput(ta, rnd, B, H, c.seq, c.k_dim, c.dt, c.strided, s);
        defer _ = mlx.mlx_array_free(new_k);
        const new_v = try makeInput(ta, rnd, B, H, c.seq, c.v_dim, c.dt, c.strided, s);
        defer _ = mlx.mlx_array_free(new_v);
        try testing.expect(appendAffineApplies(s, new_k, new_v, c.gs, c.bits));

        const kw = packedWords(c.k_dim, c.bits);
        const vw = packedWords(c.v_dim, c.bits);
        const kg = @divExact(c.k_dim, @as(c_int, @intCast(c.gs)));
        const vg = @divExact(c.v_dim, @as(c_int, @intCast(c.gs)));

        const shapes = [6][4]c_int{
            .{ B, H, cap, kw }, .{ B, H, cap, kg }, .{ B, H, cap, kg },
            .{ B, H, cap, vw }, .{ B, H, cap, vg }, .{ B, H, cap, vg },
        };
        const dtypes = [6]mlx.mlx_dtype{ .uint32, c.dt, c.dt, .uint32, c.dt, c.dt };

        var dsts: [6]mlx.mlx_array = undefined;
        var refs: [6]mlx.mlx_array = undefined;
        for (0..6) |i| {
            dsts[i] = mlx.mlx_array_new();
            refs[i] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&dsts[i], &shapes[i], 4, dtypes[i], s));
            try mlx.check(mlx.mlx_ones(&refs[i], &shapes[i], 4, dtypes[i], s));
        }
        defer for (0..6) |i| {
            _ = mlx.mlx_array_free(dsts[i]);
            _ = mlx.mlx_array_free(refs[i]);
        };

        // Reference: quantizeAffine + slice_update into refs at offset `off`.
        var kq_ref = try quantizeAffine(s, new_k, c.gs, c.bits);
        defer kq_ref.deinit();
        var vq_ref = try quantizeAffine(s, new_v, c.gs, c.bits);
        defer vq_ref.deinit();
        const ref_parts = [6]mlx.mlx_array{ kq_ref.q, kq_ref.scales, kq_ref.biases, vq_ref.q, vq_ref.scales, vq_ref.biases };
        for (0..6) |i| {
            const start = [_]c_int{ 0, 0, off, 0 };
            const stop = [_]c_int{ B, H, off + c.seq, shapes[i][3] };
            const strides = [_]c_int{ 1, 1, 1, 1 };
            var upd = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice_update(&upd, refs[i], ref_parts[i], &start, 4, &stop, 4, &strides, 4, s));
            _ = mlx.mlx_array_free(refs[i]);
            refs[i] = upd;
        }

        // Fused in-place: 1 single dispatch, 0 copies.
        const d0 = mlx.engine.stats().dispatches;
        try appendAffineInPlace(s, new_k, new_v, &dsts, @intCast(off), @intCast(cap), c.gs, c.bits);
        try testing.expectEqual(@as(u64, 1), mlx.engine.stats().dispatches - d0);

        for (0..6) |i| {
            const got_b = try readBytes(ta, dsts[i], s);
            defer ta.free(got_b);
            const ref_b = try readBytes(ta, refs[i], s);
            defer ta.free(ref_b);
            try testing.expectEqualSlices(u8, ref_b, got_b);
        }

        // Validation guards: OOB offset and mismatched destination dtype must fail safely.
        if (B == 1 and c.bits == 8 and c.gs == 64 and c.seq == 4) {
            try expectError(error.TensorShape, appendAffineInPlace(s, new_k, new_v, &dsts, @intCast(cap - 1), @intCast(cap), c.gs, c.bits));
            var bad_dsts = dsts;
            bad_dsts[1] = dsts[0]; // uint32 in bfloat16 scale slot
            try expectError(error.TensorDtype, appendAffineInPlace(s, new_k, new_v, &bad_dsts, @intCast(off), @intCast(cap), c.gs, c.bits));
        }
    }
}

test "kv_quant: packedWords/unpackedDim and KVCache.rowBytes avoid c_int overflow and reject ragged preallocation (proof/sdpa-kvq/KvQuantBitLayout.lean: packed_stride4, packed_stride8, group_fills_words, ragged_loss)" {
    // 2^28 * 8 = 2^31 overflows signed 32-bit c_int; packed_stride4/8 and i64 widening stay exact.
    try testing.expectEqual(@as(c_int, 67_108_864), packedWords(268_435_456, 8));
    try testing.expectEqual(@as(c_int, 33_554_432), packedWords(268_435_456, 4));
    try testing.expectEqual(@as(c_int, 100_663_296), packedWords(536_870_912, 6));
    try testing.expectEqual(@as(c_int, 268_435_456), unpackedDim(67_108_864, 8));
    try testing.expectEqual(@as(c_int, 268_435_456), unpackedDim(33_554_432, 4));
    try testing.expectEqual(@as(c_int, 536_870_912), unpackedDim(100_663_296, 6));

    // B * heads * last = 65536 * 512 * 64 = 2^31 overflows c_int unless widened to u64 before multiply.
    const kv_cache = @import("kv_cache.zig");
    try testing.expectEqual(@as(u64, 65536) * 512 * 64 * 2, kv_cache.KVCache.rowBytes(65536, 512, 64, .bfloat16));

    // Cold preallocation validates D % group_size == 0 before any @divExact or GPU allocation.
    var cache = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.affine(8));
    defer cache.deinit();
    cache.bound(16);
    const dummy_stream: mlx.mlx_stream = .{ .ctx = null };
    try expectError(error.TensorShape, cache.preallocateGlobalLayer(0, 1, 2, 65, 64, .bfloat16, dummy_stream));
    try expectError(error.TensorShape, cache.preallocateGlobalLayer(0, 1, 2, 64, 96, .bfloat16, dummy_stream));
}

test "appendAffineInPlace: constant 2^110, opposite +-2^127, and NaN groups stay finite (proof/sdpa-kvq/KvAffine.lean: scale_nonzero, code_range)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const gs: u32 = 64;
    const bits: u8 = 8;
    const dim: c_int = 192; // 3 groups of 64
    const big_const: f32 = std.math.ldexp(@as(f32, 1.0), 110);
    const max_ext: f32 = std.math.ldexp(@as(f32, 1.0), 127);

    var vals: [192]f32 = undefined;
    for (0..64) |i| vals[i] = big_const; // Group 0: constant 2^110 (overflows q0 = edge / -eps)
    for (64..128) |i| vals[i] = if (i % 2 == 0) -max_ext else max_ext; // Group 1: +-2^127 (overflows w_max - w_min)
    for (128..192) |i| vals[i] = 0.0; // Group 2: zeros with one NaN
    vals[131] = std.math.nan(f32);

    const x = try mlx.newData(&vals, &.{ 1, 1, 1, dim }, .float32);
    defer _ = mlx.mlx_array_free(x);
    try testing.expect(appendAffineApplies(s, x, x, gs, bits));

    const kw = packedWords(dim, bits);
    const kg = @divExact(dim, @as(c_int, @intCast(gs)));
    const shapes = [6][4]c_int{
        .{ 1, 1, 1, kw }, .{ 1, 1, 1, kg }, .{ 1, 1, 1, kg },
        .{ 1, 1, 1, kw }, .{ 1, 1, 1, kg }, .{ 1, 1, 1, kg },
    };
    const dtypes = [6]mlx.mlx_dtype{ .uint32, .float32, .float32, .uint32, .float32, .float32 };
    var dsts: [6]mlx.mlx_array = undefined;
    for (0..6) |i| {
        dsts[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&dsts[i], &shapes[i], 4, dtypes[i], s));
    }
    defer for (0..6) |i| {
        _ = mlx.mlx_array_free(dsts[i]);
    };

    try appendAffineInPlace(s, x, x, &dsts, 0, 1, gs, bits);

    // Scales must be finite and nonzero; biases must be finite.
    try mlx.check(mlx.mlx_array_eval(dsts[1]));
    try mlx.check(mlx.mlx_array_eval(dsts[2]));
    const sc = mlx.mlx_array_data_float32(dsts[1]) orelse return error.NullData;
    const bi = mlx.mlx_array_data_float32(dsts[2]) orelse return error.NullData;
    for (0..3) |g| {
        try testing.expect(std.math.isFinite(sc[g]) and sc[g] != 0.0);
        try testing.expect(std.math.isFinite(bi[g]));
    }

    // Dequantized values across all 3 groups must be finite; constant 2^110 group reconstructs exactly.
    const deq = try dequantizeAffine(s, dsts[0], dsts[1], dsts[2], gs, bits);
    defer _ = mlx.mlx_array_free(deq);
    try mlx.check(mlx.mlx_array_eval(deq));
    const out = mlx.mlx_array_data_float32(deq) orelse return error.NullData;
    for (0..192) |i| {
        try testing.expect(std.math.isFinite(out[i]));
    }
    for (0..64) |i| {
        try testing.expectEqual(big_const, out[i]);
    }
}

test "splithunt: KVCache.preallocateGlobalLayer rejects unsupported group_size that truncates packedWords to 0" {
    try mlx.requireGpu();
    const kv_cache = @import("kv_cache.zig");
    var cache = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, .{
        .scheme = .affine,
        .bits = 4,
        .group_size = 4, // unsupported group_size: k_dim=4 % 4 == 0, bits==4 skips %32 check -> packedWords(4, 4) == 0!
    });
    defer cache.deinit();
    cache.bound(16);
    try expectError(error.TensorShape, cache.preallocateGlobalLayer(0, 1, 2, 4, 4, .bfloat16, mlx.gpuStream()));
}

test "splithunt2: quantizeAffine on engine stream (affine_fc.h) keeps constant 2^110 and +-2^127 groups finite (parity with appendAffineInPlace / KvAffine.lean)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const gs: u32 = 64;
    const bits: u8 = 8;
    const dim: c_int = 128; // 2 groups of 64
    const big_const: f32 = std.math.ldexp(@as(f32, 1.0), 110);
    const max_ext: f32 = std.math.ldexp(@as(f32, 1.0), 127);

    var vals: [128]f32 = undefined;
    for (0..64) |i| vals[i] = big_const; // Group 0: constant 2^110 (overflows q0 = edge / -eps)
    for (64..128) |i| vals[i] = if (i % 2 == 0) -max_ext else max_ext; // Group 1: +-2^127 (overflows w_max - w_min)

    const x = try mlx.newData(&vals, &.{ 1, 1, 1, dim }, .float32);
    defer _ = mlx.mlx_array_free(x);

    var qkv = try quantizeAffine(s, x, gs, bits);
    defer qkv.deinit();
    try mlx.check(mlx.mlx_array_eval(qkv.scales));
    try mlx.check(mlx.mlx_array_eval(qkv.biases));
    const sc = mlx.mlx_array_data_float32(qkv.scales) orelse return error.NullData;
    const bi = mlx.mlx_array_data_float32(qkv.biases) orelse return error.NullData;
    for (0..2) |g| {
        try testing.expect(std.math.isFinite(sc[g]) and sc[g] != 0.0);
        try testing.expect(std.math.isFinite(bi[g]));
    }
    const deq = try dequantizeAffine(s, qkv.q, qkv.scales, qkv.biases, gs, bits);
    defer _ = mlx.mlx_array_free(deq);
    try mlx.check(mlx.mlx_array_eval(deq));
    const out = mlx.mlx_array_data_float32(deq) orelse return error.NullData;
    for (0..128) |i| try testing.expect(std.math.isFinite(out[i]));
}
