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
const settings_resolve = @import("settings_resolve.zig");

/// KV-cache storage scheme.
///   * `off`      — dense bf16.
///   * `affine`   — group-wise affine quant via `mlx_quantize`/`mlx_dequantize`.
pub const Scheme = enum { off, affine };

/// Configuration for the cache's storage backend. Stored on `KVCache.config`
/// and switched on at every read/write boundary.
pub const KVQuantConfig = struct {
    scheme: Scheme,
    /// Affine: 4, 6 or 8. Ignored when `scheme == .off`.
    bits: u8,
    /// Affine group size — number of consecutive elements that share one
    /// scale+bias pair along the last axis. mlx-c convention is 64 for
    /// 4-, 6- and 8-bit weights; we match that.
    group_size: u32,

    pub const dense: KVQuantConfig = .{ .scheme = .off, .bits = 0, .group_size = 0 };
    /// What a load stores at when neither `--kv-quant` nor `model-settings.json` names a scheme.
    pub const engine_default: KVQuantConfig = .{ .scheme = .affine, .bits = 8, .group_size = 64 };

    /// Affine widths the cache stores and every packed reader serves.
    pub fn supportedBits(bits: u8) bool {
        return bits == 4 or bits == 6 or bits == 8;
    }

    pub fn affine(bits: u8) KVQuantConfig {
        std.debug.assert(supportedBits(bits));
        return .{ .scheme = .affine, .bits = bits, .group_size = 64 };
    }

    pub fn isQuant(self: KVQuantConfig) bool {
        return self.scheme != .off;
    }

    /// The wire vocabulary shared by the per-request `kv_quant` body field and
    /// `model-settings.json`: "off"/0/16 (BF16), "4", "6", "8". Null = unrecognized.
    pub fn fromJsonValue(v: std.json.Value) ?KVQuantConfig {
        switch (v) {
            .string => |s| {
                if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "16")) return dense;
                if (std.mem.eql(u8, s, "4")) return affine(4);
                if (std.mem.eql(u8, s, "6")) return affine(6);
                if (std.mem.eql(u8, s, "8")) return affine(8);
                return null;
            },
            .integer => |i| {
                if (i == 0 or i == 16) return dense;
                if (i == 4) return affine(4);
                if (i == 6) return affine(6);
                if (i == 8) return affine(8);
                return null;
            },
            else => return null,
        }
    }

    /// The same vocabulary, for reporting (`/v1/models` `meta.kv_quant`).
    pub fn wireName(self: KVQuantConfig) []const u8 {
        return switch (self.scheme) {
            .off => "off",
            .affine => switch (self.bits) {
                4 => "4",
                6 => "6",
                else => "8",
            },
        };
    }
};

/// uint32 words one row of `dim` values packs into; a layout that rounds is never a cache's.
pub fn packedWords(dim: c_int, bits: u8) c_int {
    return @divTrunc(dim * @as(c_int, bits), 32);
}

/// Values a packed row of `words` uint32 words holds; the inverse of `packedWords`.
pub fn unpackedDim(words: c_int, bits: u8) c_int {
    return @divTrunc(words * 32, @as(c_int, bits));
}

/// The KV scheme a load stores at, with its provenance: `--kv-quant` > per-model setting >
/// `KVQuantConfig.engine_default`. A request's own `kv_quant` outranks all of them.
pub const KvCacheChoice = struct {
    config: KVQuantConfig,
    source: settings_resolve.Source,

    pub fn resolve(flag: ?KVQuantConfig, file: ?KVQuantConfig) KvCacheChoice {
        const p = settings_resolve.resolve(KVQuantConfig, flag, file, KVQuantConfig.engine_default);
        return .{ .config = p.value, .source = p.source };
    }

    pub fn label(self: KvCacheChoice) []const u8 {
        return switch (self.config.scheme) {
            .off => "off",
            .affine => switch (self.config.bits) {
                4 => "kv4",
                6 => "kv6",
                else => "kv8",
            },
        };
    }

    pub fn sourceName(self: KvCacheChoice) []const u8 {
        return settings_resolve.sourceLabel(self.source, "--kv-quant");
    }
};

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
    \\float scale = max((w_max - w_min) / n_bins, eps);
    \\bool side = abs(w_min) > abs(w_max);
    \\scale = side ? scale : -scale;
    \\float edge = side ? w_min : w_max;
    \\float q0 = round(edge / scale);
    \\bool at_zero = q0 == 0.0f;
    \\scale = at_zero ? scale : edge / q0;
    \\float bias = at_zero ? 0.0f : edge;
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
    \\  q_val[i] = static_cast<uint8_t>(min(round((w_thread[i] - bias) / scale), n_bins));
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
    if (@rem(ks[3] * @as(c_int, bits), 32) != 0 or @rem(vs[3] * @as(c_int, bits), 32) != 0) return false;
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
    if (!appendAffineApplies(s, new_k, new_v, group_size, bits)) return error.TensorUnsupported;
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
        if (!mlx.engine.isOurs(d)) return error.TensorUnsupported;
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
    try mlx.check(mlx.kernelApplyInPlace(try getAppendAffineKernel(), iv, cfg, s, dsts) orelse return error.TensorUnsupported);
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
    const core = @import("tensor/core.zig");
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
        const d0 = core.stats().dispatches;
        try appendAffineInPlace(s, new_k, new_v, &dsts, @intCast(off), @intCast(cap), c.gs, c.bits);
        try testing.expectEqual(@as(u64, 1), core.stats().dispatches - d0);

        for (0..6) |i| {
            const got_b = try readBytes(ta, dsts[i], s);
            defer ta.free(got_b);
            const ref_b = try readBytes(ta, refs[i], s);
            defer ta.free(ref_b);
            try testing.expectEqualSlices(u8, ref_b, got_b);
        }

        // Validation guards: OOB offset and mismatched destination dtype must fail safely.
        if (B == 1 and c.bits == 8 and c.gs == 64 and c.seq == 4) {
            try testing.expectError(error.TensorShape, appendAffineInPlace(s, new_k, new_v, &dsts, @intCast(cap - 1), @intCast(cap), c.gs, c.bits));
            var bad_dsts = dsts;
            bad_dsts[1] = dsts[0]; // uint32 in bfloat16 scale slot
            try testing.expectError(error.TensorDtype, appendAffineInPlace(s, new_k, new_v, &bad_dsts, @intCast(off), @intCast(cap), c.gs, c.bits));
        }
    }
}
