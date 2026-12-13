//! Tier 0 attention kernel leaf for Flash-Next (`qwen4_exp`): fused QK-norm+RoPE Metal kernels
//! (`sushi_qk_norm_rope`, `sushi_qk_norm_rope_256`) and hd-256 SDPA split/force-fused helpers.
//! Imports only shared `src/` modules — never any sibling `src/qwen4/*.zig`.

const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");
const linear_mod = @import("../linear.zig");
const affine_int8 = @import("../affine_int8_nax.zig");
const fp8_int8 = @import("../fp8_int8_nax.zig");
const nax_gate = @import("../nax_gate.zig");
const hc_prefill = @import("../hc_prefill.zig");
const sdpa_split = @import("../sdpa_split.zig");

const PreQuantPlan = linear_mod.PreQuantPlan;
const PreQuantActivation = linear_mod.PreQuantActivation;

const FUSED256_MIN_Q_LEN = trunk_mod.FUSED256_MIN_Q_LEN;
const QsaCfgCache = trunk_mod.QsaCfgCache;
const log = trunk_mod.log;
const naxSdpaPreferred = trunk_mod.naxSdpaPreferred;
const sliceAttentionSeq = trunk_mod.sliceAttentionSeq;

/// force_fused is legal only where MLX has a fused kernel for the shape:
/// hd 256 (<= 128 fuses on its own, 192 is not ours), more than 8 query
/// rows (<= 8 is the vector kernel and its q*gqa <= 32 wall makes
/// force_fused THROW), q <= k (the full kernel's causal precondition).
pub fn sdpaForceFusedFor(preferred: bool, q_len: c_int, k_len: c_int, head_dim: c_int) bool {
    return preferred and head_dim == 256 and q_len > 8 and q_len <= k_len;
}

pub fn sdpaForceFused(q: mlx.mlx_array, k: mlx.mlx_array) bool {
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4) return false;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    if (!sdpaForceFusedFor(true, qs[2], ks[2], qs[3])) return false;
    if (!naxSdpaPreferred()) return false;
    if (!nax_sdpa_dispatch_logged) {
        nax_sdpa_dispatch_logged = true;
        log.info("[nax-sdpa] force_fused dispatch engaged: qL={d} kL={d} Hq={d} Hkv={d} hd={d}\n", .{ qs[2], ks[2], qs[1], ks[1], qs[3] });
    }
    return true;
}
var nax_sdpa_dispatch_logged = false;

/// One engagement log per verify width (2..9): the first engagement is usually the
/// warmup's own short prefill (kL==qL) — a per-width line witnesses the split at
/// REAL verify shapes in an A/B arm's log.
var sdpa_split_logged: [8]bool = @splat(false);

fn sdpaTickBoundary(length: c_int) bool {
    return switch (length) {
        1024, 1025, 4096, 8193, 16384, 32769, 65536, 65537 => true,
        else => false,
    };
}

var sdpa_tick_identical_logged = false;

// Each group must retain the decode tick's one/two-pass kernel and split count.
fn sdpaTickIdenticalGroups(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, scale: f32) !mlx.mlx_array {
    const width = mlx.getShape(q)[2];
    const kv_len = mlx.getShape(k)[2];
    var parts: [9]mlx.mlx_array = undefined;
    var count: usize = 0;
    defer for (parts[0..count]) |part| {
        _ = mlx.mlx_array_free(part);
    };
    var start: c_int = 0;
    while (start < width) {
        var end = @min(start + 2, width);
        const first_kv = kv_len - width + start + 1;
        if (end - start == 2 and sdpaTickBoundary(first_kv + 1)) end = start + 1;
        const end_kv = kv_len - width + end;
        const qr = try sliceAttentionSeq(s, q, start, end);
        defer _ = mlx.mlx_array_free(qr);
        const kr = try sliceAttentionSeq(s, k, 0, end_kv);
        defer _ = mlx.mlx_array_free(kr);
        const vr = try sliceAttentionSeq(s, v, 0, end_kv);
        defer _ = mlx.mlx_array_free(vr);
        parts[count] = mlx.mlx_array_new();
        count += 1;
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&parts[count - 1], qr, kr, vr, scale, if (end - start == 1) "" else "causal", .{ .ctx = null }, .{ .ctx = null }, false, s));
        start = end;
    }
    const vec = mlx.mlx_vector_array_new_data(&parts, count);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 2, s));
    if (!sdpa_tick_identical_logged) {
        sdpa_tick_identical_logged = true;
        log.info("[sdpa-split] row-identical causal arm engaged: qL={d} kL={d} GQA=12\n", .{ width, kv_len });
    }
    return out;
}

pub fn splitCausalSdpa(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
) !?mlx.mlx_array {
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    if (qs[3] != 256 or ks[3] != 256 or vs[3] != 256) return null;
    if (qs[0] != 1 or ks[0] != 1 or vs[0] != 1) return null;
    if (ks[2] < qs[2] or ks[2] != vs[2] or ks[1] != vs[1]) return null;
    if (ks[1] > 0 and qs[1] == 12 * ks[1] and qs[2] >= 2 and qs[2] <= 9 and mlx.streamIsGpu(s)) {
        return try sdpaTickIdenticalGroups(s, q, k, v, scale);
    }
    const plan = sdpa_split.planCausalSplit(qs[0], qs[1], ks[1], qs[2], ks[2], qs[3]) orelse return null;

    const qL = qs[2];
    const kL = ks[2];
    const strides = [_]c_int{ 1, 1, 1, 1 };
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);

    var parts: [sdpa_split.SPLIT_MAX_Q_LEN]mlx.mlx_array = undefined;
    var count: usize = 0;
    defer for (parts[0..count]) |part| {
        _ = mlx.mlx_array_free(part);
    };

    for (plan.slice()) |ch| {
        var q_g = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_g);
        try mlx.check(mlx.mlx_slice(&q_g, q, &[_]c_int{ 0, 0, ch.r0, 0 }, 4, &[_]c_int{ 1, qs[1], ch.r1, 256 }, 4, &strides, 4, s));

        var k_g = mlx.mlx_array{ .ctx = null };
        defer if (k_g.ctx != null) {
            _ = mlx.mlx_array_free(k_g);
        };
        var v_g = mlx.mlx_array{ .ctx = null };
        defer if (v_g.ctx != null) {
            _ = mlx.mlx_array_free(v_g);
        };
        const k_use = if (ch.k_end < kL) blk: {
            k_g = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&k_g, k, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, ks[1], ch.k_end, 256 }, 4, &strides, 4, s));
            break :blk k_g;
        } else k;
        const v_use = if (ch.k_end < kL) blk: {
            v_g = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&v_g, v, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, ks[1], ch.k_end, 256 }, 4, &strides, 4, s));
            break :blk v_g;
        } else v;

        const mask_mode: [*:0]const u8 = if (ch.causal) "causal" else "";
        parts[count] = mlx.mlx_array_new();
        count += 1;
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&parts[count - 1], q_g, k_use, v_use, scale, mask_mode, none_mask, .{ .ctx = null }, false, s));
    }

    const vec = mlx.mlx_vector_array_new_data(&parts, count);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 2, s));

    const log_idx: usize = @intCast(qL - 2);
    if (!sdpa_split_logged[log_idx]) {
        sdpa_split_logged[log_idx] = true;
        log.info("[sdpa-split] engaged: qL={d} kL={d} Hq={d} Hkv={d} rows/group={d}\n", .{ qL, kL, qs[1], ks[1], plan.group });
    }
    return out;
}

var sdpa_mask_split_logged = false;

/// Returns the vector-kernel row group size `min(8, floor(32 / gqa))` when an hd-256
/// array-masked verify block (`2 <= q_len < FUSED256_MIN_Q_LEN`) exceeds `sdpa_vector`'s
/// `(q_len <= 8, q_len * gqa <= 32)` envelope, or `null` when a single vector dispatch
/// already serves (`q_len <= group`), when `gqa > 32`, or outside the split envelope.
pub fn maskedSplitGroup(batch: c_int, hq: c_int, hkv: c_int, q_len: c_int, head_dim: c_int) ?c_int {
    if (batch != 1 or head_dim != 256) return null;
    if (hq <= 0 or hkv <= 0 or @rem(hq, hkv) != 0) return null;
    if (q_len < 2 or q_len >= FUSED256_MIN_Q_LEN) return null;
    const gqa: c_int = @divExact(hq, hkv);
    if (gqa > sdpa_split.VECTOR_MAX_Q_GQA) return null;
    const group: c_int = @min(sdpa_split.VECTOR_MAX_ROWS, @divTrunc(sdpa_split.VECTOR_MAX_Q_GQA, gqa));
    if (q_len <= group) return null;
    return group;
}

/// Array-mask verify widths on hd 256 (qwen4_exp QSA past the budget): MLX's
/// vector kernel serves `qL <= 8` and `qL * gqa <= 32` rows, anything wider
/// (`S >= 3` at `gqa = 12` and every array-masked `qL` 9..15) is the unfused
/// fallback. Rows are independent under a per-row mask, so slice the block into
/// vector-sized row groups.
pub fn splitMaskedSdpa256(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    mask: mlx.mlx_array,
) !?mlx.mlx_array {
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4 or mlx.mlx_array_ndim(mask) != 4) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const ms = mlx.getShape(mask);
    if (ks[0] != 1 or vs[0] != 1 or ks[3] != 256 or vs[3] != 256) return null;
    if (vs[1] != ks[1] or vs[2] != ks[2] or ks[2] <= 0) return null;
    if (ms[0] != 1 or ms[1] != 1 or ms[2] != qs[2] or ms[3] != ks[2]) return null;
    const group = maskedSplitGroup(qs[0], qs[1], ks[1], qs[2], qs[3]) orelse return null;
    const qL = qs[2];
    const gqa: c_int = @divExact(qs[1], ks[1]);

    var parts = std.ArrayList(mlx.mlx_array).empty;
    defer {
        for (parts.items) |a| _ = mlx.mlx_array_free(a);
        parts.deinit(std.heap.c_allocator);
    }
    const strides = [_]c_int{ 1, 1, 1, 1 };
    var r0: c_int = 0;
    while (r0 < qL) : (r0 += group) {
        const r1: c_int = @min(r0 + group, qL);
        var q_g = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_g);
        var m_g = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(m_g);
        try mlx.check(mlx.mlx_slice(&q_g, q, &[_]c_int{ 0, 0, r0, 0 }, 4, &[_]c_int{ 1, qs[1], r1, 256 }, 4, &strides, 4, s));
        try mlx.check(mlx.mlx_slice(&m_g, mask, &[_]c_int{ 0, 0, r0, 0 }, 4, &[_]c_int{ 1, 1, r1, ms[3] }, 4, &strides, 4, s));
        var o_g = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(o_g);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o_g, q_g, k, v, scale, "array", m_g, .{ .ctx = null }, false, s));
        try parts.append(std.heap.c_allocator, o_g);
    }
    const vec = mlx.mlx_vector_array_new_data(parts.items.ptr, parts.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 2, s));
    if (!sdpa_mask_split_logged) {
        sdpa_mask_split_logged = true;
        log.info("[sdpa-split] masked arm engaged: qL={d} kL={d} gqa={d} rows/group={d}\n", .{ qL, ks[2], gqa, group });
    }
    return out;
}

var qk_fused_kernel: ?mlx.mlx_fast_metal_kernel = null;
var qk_fused_engaged: bool = false;

// The RMS half mirrors `rms_single_row` at axis 128 / N_READS 4 / one
// simdgroup (lane l owns [4l, 4l+4), f32 squares in index order, `simd_sum`,
// `precise::rsqrt`); the T(x*inv) rounding inside the w-multiply is the value
// the separate kernel would have written and the rotation would have read
// back. The rotation mirrors `rope_single_impl<T, false>`: pair p couples
// elements p and p+RD/2, partner values arrive by simd_shuffle (RD/8 lanes
// apart), f32 arithmetic, one T rounding — then the optional mscale multiply
// reproduces the composed path's separate broadcast multiply (one more T
// rounding, table value 1.0 on the pass-through tail).
pub const QK_NORM_ROPE_SOURCE =
    \\constexpr uint HD = 128;
    \\uint head = threadgroup_position_in_grid.x;
    \\uint lane = thread_position_in_threadgroup.x;
    \\bool is_q = head < uint(HQ);
    \\const device T* src = is_q ? (q + head * HD) : (k + (head - uint(HQ)) * HD);
    \\const device T* w = is_q ? qw : kw;
    \\device T* dst = is_q ? (oq + head * HD) : (ok + (head - uint(HQ)) * HD);
    \\uint base = lane * 4;
    \\float acc = 0.0f;
    \\for (uint i = 0; i < 4; ++i) {
    \\    float v = float(src[base + i]);
    \\    acc += v * v;
    \\}
    \\acc = simd_sum(acc);
    \\float inv = metal::precise::rsqrt(acc / float(HD) + float(eps));
    \\T nrm[4];
    \\for (uint i = 0; i < 4; ++i) {
    \\    nrm[i] = w[base + i] * T(float(src[base + i]) * inv);
    \\}
    \\const uint half_rd = uint(RD) / 2;
    \\float partner[4];
    \\for (uint i = 0; i < 4; ++i) {
    \\    partner[i] = simd_shuffle(float(nrm[i]), lane ^ (half_rd / 4));
    \\}
    \\for (uint i = 0; i < 4; ++i) {
    \\    uint j = base + i;
    \\    T r;
    \\    if (j < half_rd) {
    \\        r = T(float(nrm[i]) * angles[j] - partner[i] * angles[half_rd + j]);
    \\    } else if (j < uint(RD)) {
    \\        r = T(partner[i] * angles[j] + float(nrm[i]) * angles[j - half_rd]);
    \\    } else {
    \\        r = nrm[i];
    \\    }
    \\    if (SCALED != 0) {
    \\        r = r * ms[j];
    \\    }
    \\    dst[j] = r;
    \\}
;

fn getQkNormRopeKernel() !mlx.mlx_fast_metal_kernel {
    if (qk_fused_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "q", "k", "qw", "kw", "angles", "ms", "eps" };
    const output_names = [_][*:0]const u8{ "oq", "ok" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_qk_norm_rope",
        in_vec,
        out_vec,
        QK_NORM_ROPE_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qk_fused_kernel = kernel;
    return kernel;
}

const QkFusedCfgKey = struct { hq: c_int, hk: c_int, rd: c_int, scaled: bool, dtype: mlx.mlx_dtype };
var qk_fused_cfgs = QsaCfgCache(QkFusedCfgKey, 1){};

/// One fused dispatch: per-head RMSNorm + RoPE (+ optional mscale) for q AND
/// k, emitting the transposed [1,H,1,128] layout attention consumes (at L==1
/// that is the flat buffer relabeled, so the transposes vanish too).
/// `angles` is the [RD] f32 cos|sin row from `ropeAngleRow`. Null → caller
/// keeps the composed chain.
pub fn fusedQkNormRope(
    s: mlx.mlx_stream,
    q_flat: mlx.mlx_array, // [1, 1, HQ*128]
    k_flat: mlx.mlx_array, // [1, 1, HK*128]
    q_norm_w: mlx.mlx_array,
    k_norm_w: mlx.mlx_array,
    angles: mlx.mlx_array,
    ms: ?mlx.mlx_array, // bf16 [128] mscale table, null = unscaled
    eps_arr: mlx.mlx_array, // 0-dim f32 SCALAR (binds `constant float&`; a [1] array binds a pointer and the kernel fails to compile)
    hq: c_int,
    hk: c_int,
    rd: c_int,
) !?[2]mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(q_flat);
    if (dt != .bfloat16 or mlx.mlx_array_dtype(k_flat) != .bfloat16) return null;
    // rd=32 is a partial-rotary geometry (0.25 x 128); the
    // shuffle mapping (lane ^ (half_rd/4)) is exact for all three widths.
    if (rd != 32 and rd != 64 and rd != 128) return null;
    if (q_norm_w.ctx == null or k_norm_w.ctx == null) return null;

    const key = QkFusedCfgKey{ .hq = hq, .hk = hk, .rd = rd, .scaled = ms != null, .dtype = dt };
    const qk_fused_cfg = blk: {
        if (qk_fused_cfgs.get(key)) |hit| break :blk hit[0];
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const oq_shape = [_]c_int{ 1, hq, 1, 128 };
        const ok_shape = [_]c_int{ 1, hk, 1, 128 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &oq_shape, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ok_shape, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, (hq + hk) * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "HQ", hq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RD", rd));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "SCALED", if (ms != null) 1 else 0));
        qk_fused_cfgs.put(key, .{config});
        break :blk config;
    };

    const kernel = try getQkNormRopeKernel();
    // The unscaled variant never reads `ms` (SCALED == 0 guards the index),
    // but the input slot must be bound — the norm weight stands in.
    const inputs_arr = [_]mlx.mlx_array{ q_flat, k_flat, q_norm_w, k_norm_w, angles, ms orelse q_norm_w, eps_arr };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, qk_fused_cfg, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 2) return error.MetalKernelBadOutputCount;
    var oq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(oq);
    var ok = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ok);
    try mlx.check(mlx.mlx_vector_array_get(&oq, outputs_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&ok, outputs_vec, 1));
    if (!qk_fused_engaged) {
        qk_fused_engaged = true;
        log.info("[attn] fused QK-norm+RoPE engaged: hq={d} hk={d} rd={d} scaled={}\n", .{ hq, hk, rd, ms != null });
    }
    return .{ oq, ok };
}

pub const QK_NORM_ROPE_256_SOURCE =
    \\constexpr uint HD = 256;
    \\const uint half_rd = uint(RD) / 2;
    \\uint S = uint(q_shape[1]);
    \\uint q_stride = uint(q_shape[3]);
    \\uint row = threadgroup_position_in_grid.x;
    \\uint tid = thread_position_in_threadgroup.x;
    \\uint simd_lane = thread_index_in_simdgroup;
    \\uint simd_group = simdgroup_index_in_threadgroup;
    \\uint q_rows = uint(HQ) * S;
    \\bool is_q = row < q_rows;
    \\uint local_row = is_q ? row : row - q_rows;
    \\uint head = local_row / S;
    \\uint seq = local_row % S;
    \\// Inputs are row-contiguous [1, S, H, 256] or packed q+gate [1, S, HQ, 512]; outputs head-major [1, H, S, 256].
    \\const device T* src = is_q ? (q + (size_t)(seq * uint(HQ) + head) * (size_t)q_stride)
    \\                           : (k + (size_t)(seq * uint(HK) + head) * (size_t)HD);
    \\const device T* w = is_q ? qw : kw;
    \\device T* dst = is_q ? (oq + local_row * HD) : (ok + local_row * HD);
    \\uint base = tid * 4;
    \\threadgroup float local_sums[32];
    \\threadgroup float local_inv[1];
    \\threadgroup T nrm[HD];
    \\float acc = 0.0f;
    \\for (uint i = 0; i < 4; ++i) {
    \\    float v = float(src[base + i]);
    \\    acc += v * v;
    \\}
    \\acc = simd_sum(acc);
    \\if (simd_group == 0) {
    \\    local_sums[simd_lane] = 0.0f;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (simd_lane == 0) {
    \\    local_sums[simd_group] = acc;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (simd_group == 0) {
    \\    acc = simd_sum(local_sums[simd_lane]);
    \\    if (simd_lane == 0) {
    \\        local_inv[0] = metal::precise::rsqrt(acc / float(HD) + float(eps));
    \\    }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float inv = local_inv[0];
    \\for (uint i = 0; i < 4; ++i) {
    \\    nrm[base + i] = w[base + i] * T(float(src[base + i]) * inv);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const device float* arow = angles + seq * uint(RD);
    \\for (uint i = 0; i < 4; ++i) {
    \\    uint j = base + i;
    \\    T r;
    \\    if (j < half_rd) {
    \\        r = T(float(nrm[j]) * arow[j] - float(nrm[j + half_rd]) * arow[half_rd + j]);
    \\    } else if (j < uint(RD)) {
    \\        r = T(float(nrm[j - half_rd]) * arow[j] + float(nrm[j]) * arow[j - half_rd]);
    \\    } else {
    \\        r = nrm[j];
    \\    }
    \\    dst[j] = r;
    \\}
;

var qk256_fused_kernel: ?mlx.mlx_fast_metal_kernel = null;
var qk256_fused_engaged: bool = false;

fn getQkNormRope256Kernel() !mlx.mlx_fast_metal_kernel {
    if (qk256_fused_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "q", "k", "qw", "kw", "angles", "eps" };
    const output_names = [_][*:0]const u8{ "oq", "ok" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_qk_norm_rope_256",
        in_vec,
        out_vec,
        QK_NORM_ROPE_256_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qk256_fused_kernel = kernel;
    return kernel;
}

const Qk256CfgKey = struct { hq: c_int, hk: c_int, seq: c_int, rd: c_int, dtype: mlx.mlx_dtype };
// Keep the four geometry slots independent for each decode/verify width.
var qk256_fused_cfgs: [64]QsaCfgCache(Qk256CfgKey, 1) = @splat(.{});

pub fn cachedQk256Config(key: Qk256CfgKey) bool {
    if (key.seq < 1 or key.seq > qk256_fused_cfgs.len) return false;
    return qk256_fused_cfgs[@intCast(key.seq - 1)].get(key) != null;
}

/// One fused dispatch for hd-256 heads: per-head RMSNorm +
/// partial RoPE for q AND k, emitting the transposed [1,H,S,256] layout.
/// `angles` is the [S*RD] f32 table from `ropeAngleRows` (row p = position
/// offset+p). Null → caller keeps the composed chain.
pub fn fusedQkNormRope256(
    s: mlx.mlx_stream,
    q_in: mlx.mlx_array, // [1, S, HQ, 256] or packed q+gate [1, S, HQ, 512]
    k_in: mlx.mlx_array, // [1, S, HK, 256]
    q_norm_w: mlx.mlx_array,
    k_norm_w: mlx.mlx_array,
    angles: mlx.mlx_array,
    eps_arr: mlx.mlx_array, // 0-dim f32 scalar
    hq: c_int,
    hk: c_int,
    seq: c_int,
    rd: c_int,
) !?[2]mlx.mlx_array {
    if (seq < 1) return null;
    const q_sh = mlx.getShape(q_in);
    if (q_sh.len != 4 or q_sh[0] != 1 or q_sh[1] != seq or q_sh[2] != hq or (q_sh[3] != 256 and q_sh[3] != 512)) return null;
    const dt = mlx.mlx_array_dtype(q_in);
    if (dt != .bfloat16 or mlx.mlx_array_dtype(k_in) != .bfloat16) return null;
    // The shuffle-free staged rotation is exact for any even rd <= 256 whose
    // pair partner stays inside the row; the served geometry is rd=64
    // (partial factor 0.25 x 256).
    if (rd != 32 and rd != 64 and rd != 128) return null;
    if (q_norm_w.ctx == null or k_norm_w.ctx == null) return null;

    // One pipeline serves every width (the kernel reads S from q's shape); a config is kept for decode widths only.
    const key = Qk256CfgKey{ .hq = hq, .hk = hk, .seq = seq, .rd = rd, .dtype = dt };
    const kept = seq <= qk256_fused_cfgs.len;
    const qk256_fused_cfg = blk: {
        if (kept) {
            if (qk256_fused_cfgs[@intCast(seq - 1)].get(key)) |hit| break :blk hit[0];
        }
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const oq_shape = [_]c_int{ 1, hq, seq, 256 };
        const ok_shape = [_]c_int{ 1, hk, seq, 256 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &oq_shape, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ok_shape, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, (hq + hk) * seq * 64, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 64, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "HQ", hq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "HK", hk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RD", rd));
        if (kept) qk256_fused_cfgs[@intCast(seq - 1)].put(key, .{config});
        break :blk config;
    };
    defer if (!kept) {
        _ = mlx.mlx_fast_metal_kernel_config_free(qk256_fused_cfg);
    };

    const kernel = try getQkNormRope256Kernel();
    const inputs_arr = [_]mlx.mlx_array{ q_in, k_in, q_norm_w, k_norm_w, angles, eps_arr };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, qk256_fused_cfg, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 2) return error.MetalKernelBadOutputCount;
    var oq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(oq);
    var ok = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ok);
    try mlx.check(mlx.mlx_vector_array_get(&oq, outputs_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&ok, outputs_vec, 1));
    if (!qk256_fused_engaged) {
        qk256_fused_engaged = true;
        log.info("[attn] fused QK-norm+RoPE (hd-256) engaged: hq={d} hk={d} S={d} rd={d}\n", .{ hq, hk, seq, rd });
    }
    return .{ oq, ok };
}

/// Fused attention output transpose + optional sigmoid output gate -> symmetric `int8`
/// (`GS in {32, 64, 128}`, `WITH_QSUM in {0, 1}`, `GATED in {0, 1, 2}`):
/// - `GATED == 0`: transpose `[B, H, S, D]` -> `[B*S, H*D]` and quantize directly.
/// - `GATED == 1`: apply `attn * sigtab[gate]` with standalone `[B, S, H, D]` gate.
/// - `GATED == 2`: apply `attn * sigtab[q_gate[..., D..2*D]]` directly from packed `[B, S, H, 2*D]`,
///   avoiding strided split/transpose copies, the `[B, S, H*D]` BF16 buffer, and standalone `quantizeRows`.
pub const ATTN_GATE_INT8_HEADER: [:0]const u8 = affine_int8.QUANT_HEADER ++ fp8_int8.QUANT_HEADER;

pub const ATTN_GATE_INT8_SOURCE: [:0]const u8 =
    \\const int B = attn_shape[0];
    \\const int S = attn_shape[2];
    \\const int M = B * S;
    \\const int K = H * D;
    \\const int RPAD = int(threads_per_grid.y);
    \\const int KG = (GS == 128) ? (K >> 7) : ((GS == 64) ? (K >> 6) : (K >> 5));
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int k = int(thread_position_in_grid.x) * 8;
    \\const int row = int(thread_position_in_grid.y);
    \\const bool valid = k < K;
    \\vec<T, 8> v = vec<T, 8>(0);
    \\if (valid && row < M) {
    \\  const int b = (B == 1) ? 0 : (row / S);
    \\  const int s = (B == 1) ? row : (row - b * S);
    \\  const int h = k / D;
    \\  const int d = k - h * D;
    \\  const int64_t a_off = ((int64_t(b) * H + h) * S + s) * D + d;
    \\  const vec<T, 8> av = *(const device vec<T, 8>*)(attn + a_off);
    \\  if (GATED == 0) {
    \\    v = av;
    \\  } else {
    \\    const int64_t g_off = (GATED == 2)
    \\        ? ((int64_t(row) * H + h) * (2 * D) + D + d)
    \\        : ((int64_t(row) * H + h) * D + d);
    \\    const vec<T, 8> gv = *(const device vec<T, 8>*)(gate_in + g_off);
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; j++) {
    \\      const T sig = sigtab[as_type<ushort>(gv[j])];
    \\      v[j] = T(float(av[j]) * float(sig));
    \\    }
    \\  }
    \\}
    \\if (WITH_QSUM != 0) {
    \\  affine_int8_quantize_vec8<T>(v, valid, k, row, K, KG, GS, simd_lid, xq, xs);
    \\} else {
    \\  fp8_int8_quantize_vec8<T>(v, valid, k, row, 0, K, RPAD, KG, GS, simd_lid, xq, xs);
    \\}
;

pub var attn_gate_int8_calls: u64 = 0;

var attn_gate_int8_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getAttnGateInt8Kernel() !mlx.mlx_fast_metal_kernel {
    if (attn_gate_int8_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "attn", "gate_in", "sigtab" };
    const output_names = [_][*:0]const u8{ "xq", "xs" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("sushi_qwen4_attn_gate_int8", in_vec, out_vec, ATTN_GATE_INT8_SOURCE, ATTN_GATE_INT8_HEADER, true, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    attn_gate_int8_kernel = kernel;
    return kernel;
}

/// Fused `[B, H, S, D]` transpose (+ optional sigmoid output gate) -> `PreQuantActivation` `(xq, xs)`
/// for `fa.o`. When `gated` is true, prefers packed `q_gate_r` (`[B, S, H, 2*D]`) if supplied to avoid
/// copying a strided split `gate` view; otherwise reads `gate` (`[B, S, H, D]`). Returns null when ineligible.
const AttnGateInt8CfgKey = struct {
    rpad: c_int,
    k: c_int,
    kg: c_int,
    tx: c_int,
    heads: c_int,
    hd: c_int,
    gate_mode: c_int,
    gs_c: c_int,
    with_qsum: bool,
};
var attn_gate_int8_cfgs = QsaCfgCache(AttnGateInt8CfgKey, 1){};

fn getAttnGateInt8Cfg(key: AttnGateInt8CfgKey) !mlx.mlx_fast_metal_kernel_config {
    if (attn_gate_int8_cfgs.get(key)) |hit| return hit[0];
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    if (key.with_qsum) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ key.rpad, key.k }, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ key.rpad, 2 * key.kg }, 2, .float32));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, key.rpad, key.k }, 3, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, key.rpad, key.kg }, 3, .float32));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, key.tx, key.rpad, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(key.tx, 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ints = .{
        .{ "H", key.heads },
        .{ "D", key.hd },
        .{ "GATED", key.gate_mode },
        .{ "GS", key.gs_c },
        .{ "WITH_QSUM", @as(c_int, @intFromBool(key.with_qsum)) },
    };
    inline for (ints) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    attn_gate_int8_cfgs.put(key, .{cfg});
    return cfg;
}

pub fn attnGatePreQuant(
    s: mlx.mlx_stream,
    attn_out: mlx.mlx_array,
    gate: mlx.mlx_array,
    q_gate_r: ?mlx.mlx_array,
    gated: bool,
    plan: PreQuantPlan,
) !?PreQuantActivation {
    if (plan == .none or !mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (attn_out.ctx == null or mlx.mlx_array_dtype(attn_out) != .bfloat16) return null;
    const ash = mlx.getShape(attn_out);
    if (ash.len != 4 or ash[0] <= 0 or ash[1] <= 0 or ash[2] <= 0 or ash[3] <= 0) return null;
    const batch = ash[0];
    const heads = ash[1];
    const seq = ash[2];
    const hd = ash[3];
    if (@mod(hd, 8) != 0) return null;
    const k = std.math.mul(c_int, heads, hd) catch return null;
    const gs: u32 = switch (plan) {
        .none => return null,
        .affine_g64 => 64,
        .affine_g128, .fp8_block_g128 => 128,
        .mxfp8_g32 => 32,
    };
    const gs_c: c_int = @intCast(gs);
    if (@mod(k, gs_c) != 0) return null;

    var gate_mode: c_int = 0;
    var gate_in: mlx.mlx_array = attn_out;
    if (gated) {
        if (q_gate_r) |qg| {
            if (qg.ctx != null and mlx.mlx_array_dtype(qg) == .bfloat16) {
                const qgsh = mlx.getShape(qg);
                if (qgsh.len == 4 and qgsh[0] == batch and qgsh[1] == seq and qgsh[2] == heads and qgsh[3] == hd * 2) {
                    gate_mode = 2;
                    gate_in = qg;
                }
            }
        }
        if (gate_mode == 0) {
            if (gate.ctx == null or mlx.mlx_array_dtype(gate) != .bfloat16) return null;
            const gsh = mlx.getShape(gate);
            if (gsh.len != 4 or gsh[0] != batch or gsh[1] != seq or gsh[2] != heads or gsh[3] != hd) return null;
            gate_mode = 1;
            gate_in = gate;
        }
    }

    const total_rows = std.math.mul(c_int, batch, seq) catch return null;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, total_rows) + 63, 64) * 64) orelse return null;
    const with_qsum = plan == .affine_g64 or plan == .affine_g128;
    const kg: c_int = @divExact(k, gs_c);
    const tx: c_int = std.math.cast(c_int, @divTrunc(@as(i64, @divExact(k, 8)) + 31, 32) * 32) orelse return null;

    const cfg = try getAttnGateInt8Cfg(.{
        .rpad = rpad,
        .k = k,
        .kg = kg,
        .tx = tx,
        .heads = heads,
        .hd = hd,
        .gate_mode = gate_mode,
        .gs_c = gs_c,
        .with_qsum = with_qsum,
    });

    const kernel = try getAttnGateInt8Kernel();
    const sigtab = if (gate_mode != 0) try hc_prefill.sigmoidTable(s) else attn_out;
    const inputs_arr = [_]mlx.mlx_array{ attn_out, gate_in, sigtab };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfg, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 2) return error.MetalKernelBadOutputCount;
    var xq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(xq);
    var xs = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(xs);
    try mlx.check(mlx.mlx_vector_array_get(&xq, outputs_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&xs, outputs_vec, 1));
    attn_gate_int8_calls +%= 1;
    return if (with_qsum)
        .{ .affine = .{ .xq = xq, .xs = xs, .rows = total_rows, .k = k, .rpad = rpad, .dtype = .bfloat16, .group_size = gs } }
    else
        .{ .fp8 = .{ .xq = xq, .xs = xs, .batch = 1, .rows = total_rows, .k = k, .rpad = rpad, .dtype = .bfloat16, .group_size = gs } };
}
