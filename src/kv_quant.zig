// KV-cache quantization backend.
//
// This module owns the storage / dispatch contract between the cache
// (`KVCache` in `kv_cache.zig`) and the attention call sites. SDPA always
// reads dense `[B, H, T, head_dim]` tensors via `KVCache.denseView` — what the
// cache buffers actually hold is decided here.
//
// Symmetric KV8 uses FP16 scales. Only affine caches have bias planes.

const std = @import("std");
const msl = @import("kernels/msl/kv_quant.zig");
const mlx = @import("tensor.zig");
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
pub const APPEND_AFFINE_SOURCE = msl.APPEND_AFFINE_SOURCE;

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
    if (!mlx.engine.isEnabled() or !mlx.engine.isStream(s)) return false;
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

// ── Symmetric INT8 (`sym_i8`, default gs=16, fp16 scales, zero bias) ──

/// One symmetric INT8 K or V pair. Layout for input shape `[..., D]`:
///   q      : `[..., D / 4]` uint32 (4 signed `int8_t` bytes per word, little-endian)
///   scales : `[..., D / group_size]` float16 (`half`)
/// Zero bias buffer is allocated.
pub const QuantizedSymI8 = struct {
    q: mlx.mlx_array,
    scales: mlx.mlx_array,

    pub fn deinit(self: *QuantizedSymI8) void {
        _ = mlx.mlx_array_free(self.q);
        _ = mlx.mlx_array_free(self.scales);
        self.q = mlx.mlx_array_new();
        self.scales = mlx.mlx_array_new();
    }
};

pub const APPEND_SYM_I8_SOURCE = msl.APPEND_SYM_I8_SOURCE;
pub const QUANTIZE_SYM_I8_SOURCE = msl.QUANTIZE_SYM_I8_SOURCE;
pub const DEQUANTIZE_SYM_I8_SOURCE = msl.DEQUANTIZE_SYM_I8_SOURCE;

var append_sym_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var quantize_sym_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dequantize_sym_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getAppendSymI8Kernel() !mlx.mlx_fast_metal_kernel {
    if (append_sym_i8_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "src_k", "src_v", "meta" };
    const outs = [_][*:0]const u8{ "k_q", "k_sc", "v_q", "v_sc" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_kv_sym_i8_append", iv, ov, APPEND_SYM_I8_SOURCE, "", false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    append_sym_i8_kernel = k;
    return k;
}

fn getQuantizeSymI8Kernel() !mlx.mlx_fast_metal_kernel {
    if (quantize_sym_i8_kernel) |k| return k;
    const ins = [_][*:0]const u8{"x"};
    const outs = [_][*:0]const u8{ "q_out", "sc_out" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_kv_sym_i8_quantize", iv, ov, QUANTIZE_SYM_I8_SOURCE, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    quantize_sym_i8_kernel = k;
    return k;
}

fn getDequantizeSymI8Kernel() !mlx.mlx_fast_metal_kernel {
    if (dequantize_sym_i8_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "q", "sc" };
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_kv_sym_i8_dequantize", iv, ov, DEQUANTIZE_SYM_I8_SOURCE, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    dequantize_sym_i8_kernel = k;
    return k;
}

var append_sym_i8_cfgs: AppendCfgCache = .{};
var quantize_sym_i8_cfgs: AppendCfgCache = .{};
var dequantize_sym_i8_cfgs: AppendCfgCache = .{};

/// True when `appendSymI8InPlace` can quantize and write `new_k` and `new_v` directly into the
/// 4 engine KV cache buffers (`{k_q, k_sc, v_q, v_sc}`) in a single dispatch.
pub fn appendSymI8Applies(
    s: mlx.mlx_stream,
    new_k: mlx.mlx_array,
    new_v: mlx.mlx_array,
    group_size: u32,
) bool {
    if (!mlx.engine.isEnabled() or !mlx.engine.isStream(s)) return false;
    if (!mlx.engine.isOurs(new_k) or !mlx.engine.isOurs(new_v)) return false;
    if (group_size != 16 and group_size != 32 and group_size != 64 and group_size != 128) return false;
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

/// Quantizes `new_k` and `new_v` with symmetric signed INT8 and writes `{k_q, k_sc, v_q, v_sc}`
/// directly into `dsts` at sequence offset `offset` (buffer capacity `dst_cap`).
pub fn appendSymI8InPlace(
    s: mlx.mlx_stream,
    new_k: mlx.mlx_array,
    new_v: mlx.mlx_array,
    dsts: *const [4]mlx.mlx_array,
    offset: usize,
    dst_cap: usize,
    group_size: u32,
) !void {
    const scope = mlx.engine.enter(s);
    defer scope.end();
    if (!appendSymI8Applies(s, new_k, new_v, group_size)) {
        mlx.engine.setRefusal("kv_quant.appendSymI8InPlace: keys and values do not fit the sym_i8 kernel");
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
    const exp_last = [4]c_int{ packedWords(ks[3], 8), k_groups, packedWords(vs[3], 8), v_groups };
    const exp_dt = [4]mlx.mlx_dtype{ .uint32, .float16, .uint32, .float16 };
    for (dsts, 0..) |d, i| {
        if (!mlx.engine.isOurs(d)) {
            mlx.engine.setRefusal("kv_quant.appendSymI8InPlace: destination is not an engine tensor");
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
        .bits = 8,
        .gs = group_size,
        .total_groups = total_groups,
        .row_count = row_count,
    };
    const cfg = append_sym_i8_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const dummy = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dummy, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dummy, 1, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dummy, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &dummy, 1, .float16));
        const gx: c_int = total_groups * 32;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, gx, row_count, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, @min(gx, 256), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GS", gs));
        append_sym_i8_cfgs.put(key, c);
        break :blk c;
    };
    const mv = [_]i32{ @intCast(offset), @intCast(dst_cap) };
    const meta = try mlx.newData(&mv, &.{2}, .int32);
    defer _ = mlx.mlx_array_free(meta);
    const ins = [_]mlx.mlx_array{ new_k, new_v, meta };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    try mlx.check(mlx.kernelApplyInPlace(try getAppendSymI8Kernel(), iv, cfg, s, dsts) orelse {
        mlx.engine.setRefusal("kv_quant.appendSymI8InPlace: the sym_i8 append kernel refused its destinations");
        return error.TensorUnsupported;
    });
}

/// Symmetric signed INT8 quantize `dense_x` group-wise along the last axis (`q` uint32 + `scales` float16).
pub fn quantizeSymI8(
    s: mlx.mlx_stream,
    dense_x: mlx.mlx_array,
    group_size: u32,
) !QuantizedSymI8 {
    if (group_size != 16 and group_size != 32 and group_size != 64 and group_size != 128) return error.TensorShape;
    const ndim = mlx.mlx_array_ndim(dense_x);
    if (ndim < 1 or ndim > 8) return error.TensorShape;
    const sh = mlx.getShape(dense_x);
    const dim = sh[ndim - 1];
    const gs: c_int = @intCast(group_size);
    if (dim <= 0 or @rem(dim, gs) != 0) return error.TensorShape;
    const dt = mlx.mlx_array_dtype(dense_x);
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return error.TensorDtype;

    var rows: c_int = 1;
    for (sh[0 .. ndim - 1]) |d| rows *= d;
    if (rows <= 0) return error.TensorShape;
    const words = packedWords(dim, 8);
    const groups = @divExact(dim, gs);

    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const flat_sh = [_]c_int{ rows, dim };
    try mlx.check(mlx.mlx_reshape(&flat, dense_x, &flat_sh, 2, s));

    const key: AppendCfgKey = .{
        .dtype = dt,
        .bits = 8,
        .gs = group_size,
        .total_groups = groups,
        .row_count = rows,
    };
    const cfg = quantize_sym_i8_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const q_sh = [_]c_int{ rows, words };
        const sc_sh = [_]c_int{ rows, groups };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sc_sh, 2, .float16));
        const gx: c_int = groups * 32;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, gx, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, @min(gx, 256), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GS", gs));
        quantize_sym_i8_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_]mlx.mlx_array{flat};
    const iv = mlx.mlx_vector_array_new_data(&ins, 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try getQuantizeSymI8Kernel(), iv, cfg, s));
    if (mlx.mlx_vector_array_size(ov) != 2) return error.UnexpectedQuantizeOutput;

    var q_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_2d);
    var sc_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_2d);
    try mlx.check(mlx.mlx_vector_array_get(&q_2d, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc_2d, ov, 1));

    var out_q_sh: [8]c_int = undefined;
    var out_sc_sh: [8]c_int = undefined;
    for (0..ndim - 1) |i| {
        out_q_sh[i] = sh[i];
        out_sc_sh[i] = sh[i];
    }
    out_q_sh[ndim - 1] = words;
    out_sc_sh[ndim - 1] = groups;

    var out: QuantizedSymI8 = .{
        .q = mlx.mlx_array_new(),
        .scales = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_reshape(&out.q, q_2d, &out_q_sh, ndim, s));
    try mlx.check(mlx.mlx_reshape(&out.scales, sc_2d, &out_sc_sh, ndim, s));
    return out;
}

/// Symmetric signed INT8 dequantize `(q, scales)` to `out_dtype`. Caller owns the returned array.
pub fn dequantizeSymI8(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    scales: mlx.mlx_array,
    group_size: u32,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    if (group_size != 16 and group_size != 32 and group_size != 64 and group_size != 128) return error.TensorShape;
    const ndim = mlx.mlx_array_ndim(q);
    if (ndim < 1 or ndim > 8 or mlx.mlx_array_ndim(scales) != ndim) return error.TensorShape;
    if (out_dtype != .bfloat16 and out_dtype != .float16 and out_dtype != .float32) return error.TensorDtype;
    if (mlx.mlx_array_dtype(q) != .uint32 or mlx.mlx_array_dtype(scales) != .float16) return error.TensorDtype;
    const qs = mlx.getShape(q);
    const scs = mlx.getShape(scales);
    const gs: c_int = @intCast(group_size);
    const words = qs[ndim - 1];
    const dim = unpackedDim(words, 8);
    if (dim <= 0 or @rem(dim, gs) != 0 or scs[ndim - 1] != @divExact(dim, gs)) return error.TensorShape;
    var rows: c_int = 1;
    for (0..ndim - 1) |i| {
        if (qs[i] != scs[i]) return error.TensorShape;
        rows *= qs[i];
    }
    if (rows <= 0) return error.TensorShape;

    var q_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_2d);
    var sc_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_2d);
    try mlx.check(mlx.mlx_reshape(&q_2d, q, &.{ rows, words }, 2, s));
    try mlx.check(mlx.mlx_reshape(&sc_2d, scales, &.{ rows, scs[ndim - 1] }, 2, s));

    const key: AppendCfgKey = .{
        .dtype = out_dtype,
        .bits = 8,
        .gs = group_size,
        .total_groups = words,
        .row_count = rows,
    };
    const cfg = dequantize_sym_i8_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_sh = [_]c_int{ rows, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 2, out_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, words, rows, 1));
        const tg_x = @min(words, 128);
        const tg_y = @min(rows, @divTrunc(256, tg_x));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, tg_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GS", gs));
        dequantize_sym_i8_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_]mlx.mlx_array{ q_2d, sc_2d };
    const iv = mlx.mlx_vector_array_new_data(&ins, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try getDequantizeSymI8Kernel(), iv, cfg, s));
    if (mlx.mlx_vector_array_size(ov) != 1) return error.UnexpectedQuantizeOutput;

    var out_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_2d);
    try mlx.check(mlx.mlx_vector_array_get(&out_2d, ov, 0));

    var out_sh: [8]c_int = undefined;
    for (0..ndim - 1) |i| out_sh[i] = qs[i];
    out_sh[ndim - 1] = dim;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, out_2d, &out_sh, ndim, s));
    return out;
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
    // Every wire name parses back to its config (8 -> sym_i8 gs=16, affine8 -> affine(8) gs=64).
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(4), six, KVQuantConfig.affine(8), KVQuantConfig.symI8() }) |c| {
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

test "a load's KV choice: --kv-quant > setting > the kv8 (sym_i8) default, each named by its source" {
    const t = std.testing;
    try t.expectEqual(KVQuantConfig.symI8(), KVQuantConfig.engine_default);
    const unflagged = KvCacheChoice.resolve(null, null);
    try t.expectEqual(KVQuantConfig.symI8(), unflagged.config);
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

test "KVQuantConfig.affine and symI8 build sane configs" {
    const c4 = KVQuantConfig.affine(4);
    try testing.expectEqual(Scheme.affine, c4.scheme);
    try testing.expectEqual(@as(u8, 4), c4.bits);
    try testing.expectEqual(@as(u32, 64), c4.group_size);
    try testing.expectEqual(@as(usize, 6), c4.bufferCount());

    const c8a = KVQuantConfig.affine(8);
    try testing.expectEqual(@as(u8, 8), c8a.bits);

    const c8 = KVQuantConfig.symI8();
    try testing.expectEqual(Scheme.sym_i8, c8.scheme);
    try testing.expectEqual(@as(u8, 8), c8.bits);
    try testing.expectEqual(@as(u32, 16), c8.group_size);
    try testing.expect(!c8.hasBiases());
    try testing.expectEqual(@as(usize, 4), c8.bufferCount());

    const cd = KVQuantConfig.dense;
    try testing.expectEqual(Scheme.off, cd.scheme);
    try testing.expectEqual(@as(usize, 2), cd.bufferCount());
}

test "every model, GLM included, defaults to kv8 and 16 selects BF16" {
    const choice = KvCacheChoice.resolve(null, null);
    try std.testing.expectEqual(KVQuantConfig.symI8(), choice.config);
    try std.testing.expectEqualStrings("default", choice.sourceName());
    try std.testing.expectEqual(KVQuantConfig.dense, KVQuantConfig.fromJsonValue(.{ .string = "16" }).?);
    try std.testing.expectEqual(KVQuantConfig.dense, KVQuantConfig.fromJsonValue(.{ .integer = 16 }).?);
    try std.testing.expectEqual(KVQuantConfig.dense, KvCacheChoice.resolve(KVQuantConfig.fromJsonValue(.{ .string = "16" }).?, null).config);
}

test "appendAffineInPlace: bit-exact parity with quantizeAffine + slice_update across bits 4/6/8, gs 32/64/128, strided and asymmetric K/V" {
    try mlx.requireGpu();
    const was = mlx.engine.isEnabled();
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
}

test "appendAffineInPlace: constant 2^110, opposite +-2^127, and NaN groups stay finite (proof/sdpa-kvq/KvAffine.lean: scale_nonzero, code_range)" {
    try mlx.requireGpu();
    const was = mlx.engine.isEnabled();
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

test "splithunt2: quantizeAffine on engine stream (affine_fc.h) keeps constant 2^110 and +-2^127 groups finite (parity with appendAffineInPlace / KvAffine.lean)" {
    try mlx.requireGpu();
    const was = mlx.engine.isEnabled();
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

test "quantizeSymI8 + dequantizeSymI8 round-trip at gs=16 (D=256 and D=192) with finite extremes" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    for ([_]c_int{ 256, 192 }) |dim| {
        const src = try buildSmoothBf16(s, dim);
        defer _ = mlx.mlx_array_free(src);

        var qkv = try quantizeSymI8(s, src, 16);
        defer qkv.deinit();

        try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(qkv.q));
        try testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(qkv.scales));
        const qs = mlx.getShape(qkv.q);
        const scs = mlx.getShape(qkv.scales);
        try testing.expectEqual(@divExact(dim, 4), qs[qs.len - 1]);
        try testing.expectEqual(@divExact(dim, 16), scs[scs.len - 1]);

        const deq = try dequantizeSymI8(s, qkv.q, qkv.scales, 16, .bfloat16);
        defer _ = mlx.mlx_array_free(deq);

        const orig = try readF32Flat(s, src, testing.allocator);
        defer testing.allocator.free(orig);
        const got = try readF32Flat(s, deq, testing.allocator);
        defer testing.allocator.free(got);
        try testing.expectEqual(orig.len, got.len);
        var max_err: f32 = 0;
        for (orig, got) |o, g| {
            try testing.expect(std.math.isFinite(g));
            max_err = @max(max_err, @abs(o - g));
        }
        try testing.expect(max_err < 0.02);
    }

    // Extreme values (2^110, 0, NaN) stay finite with non-zero scale on non-zero groups.
    var vals: [80]f32 = @splat(0);
    for (0..16) |i| vals[i] = std.math.ldexp(@as(f32, 1.0), 110);
    for (16..32) |i| vals[i] = 0.0;
    for (32..48) |i| vals[i] = if (i == 35) std.math.nan(f32) else 1.5;
    vals[36] = std.math.inf(f32);
    vals[37] = -std.math.inf(f32);
    vals[48] = 0x1p-24;
    vals[49] = 0x1p-30;
    // At this stored scale, multiplying by the rounded reciprocal moves 62.5 above the tie.
    const scale: f32 = 1.044921875;
    vals[64] = 127 * scale;
    vals[65] = 62.5 * scale;
    vals[66] = -62.5 * scale;
    const ext = try mlx.newData(&vals, &.{ 1, 1, 1, vals.len }, .float32);
    defer _ = mlx.mlx_array_free(ext);
    var qe = try quantizeSymI8(s, ext, 16);
    defer qe.deinit();
    const de = try dequantizeSymI8(s, qe.q, qe.scales, 16, .float32);
    defer _ = mlx.mlx_array_free(de);
    const out = try readF32Flat(s, de, testing.allocator);
    defer testing.allocator.free(out);
    try testing.expectEqual(@as(f32, 127 * 65504), out[0]);
    for ([_]usize{ 16, 35, 36, 37, 49 }) |i| try testing.expectEqual(@as(f32, 0), out[i]);
    try testing.expectEqual(@as(f32, 0x1p-24), out[48]);
    try testing.expectEqual(62 * scale, out[65]);
    try testing.expectEqual(-62 * scale, out[66]);
    for (out) |v| try testing.expect(std.math.isFinite(v));
}

test "dequantizeSymI8 sanitizes non-finite fp16 scales to zero" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const q_words: [4]u32 = @splat(0x01010101); // int8 value +1 everywhere
    const q = try mlx.newData(&q_words, &.{ 1, 1, 1, 4 }, .uint32);
    defer _ = mlx.mlx_array_free(q);
    // fp16 bit patterns: +Inf = 0x7c00, -Inf = 0xfc00, NaN = 0x7e00, finite 1.0 = 0x3c00
    // Test each non-finite scale in its own row (gs=16, D=16 -> 4 u32 words, 1 scale/row).
    const q_rows = [_]u32{
        0x01010101, 0x01010101, 0x01010101, 0x01010101,
        0x01010101, 0x01010101, 0x01010101, 0x01010101,
        0x01010101, 0x01010101, 0x01010101, 0x01010101,
        0x01010101, 0x01010101, 0x01010101, 0x01010101,
    };
    const qr = try mlx.newData(&q_rows, &.{ 1, 1, 4, 4 }, .uint32);
    defer _ = mlx.mlx_array_free(qr);
    const sc_bits = [_]u16{ 0x7e00, 0x7c00, 0xfc00, 0x3c00 };
    const sc = try mlx.newData(&sc_bits, &.{ 1, 1, 4, 1 }, .float16);
    defer _ = mlx.mlx_array_free(sc);
    const de = try dequantizeSymI8(s, qr, sc, 16, .float32);
    defer _ = mlx.mlx_array_free(de);
    const out = try readF32Flat(s, de, testing.allocator);
    defer testing.allocator.free(out);
    for (out[0..48]) |v| try testing.expectEqual(@as(f32, 0.0), v);
    for (out[48..64]) |v| try testing.expectEqual(@as(f32, 1.0), v);
}
