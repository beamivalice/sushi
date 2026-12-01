//! Tier 0 attention kernel leaf for Flash-Next (`qwen4_exp`): fused QK-norm+RoPE Metal kernels
//! (`sushi_qk_norm_rope`, `sushi_qk_norm_rope_256`) and hd-256 SDPA split/force-fused helpers.
//! Imports only shared `src/` modules — never any sibling `src/qwen4/*.zig`.

const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");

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
    if (!naxSdpaPreferred()) return false;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4) return false;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const on = sdpaForceFusedFor(true, qs[2], ks[2], qs[3]);
    if (on and !nax_sdpa_dispatch_logged) {
        nax_sdpa_dispatch_logged = true;
        log.info("[nax-sdpa] force_fused dispatch engaged: qL={d} kL={d} Hq={d} Hkv={d} hd={d}\n", .{ qs[2], ks[2], qs[1], ks[1], qs[3] });
    }
    return on;
}
var nax_sdpa_dispatch_logged = false;

/// One engagement log per width (6..9): the first engagement is usually the
/// warmup's own 8-token prefill (kL==qL==8) — a per-width line is what
/// witnesses the split at REAL verify shapes in an A/B arm's log.
var sdpa_split_logged: [4]bool = .{ false, false, false, false };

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
    if (qs[2] < 6 or qs[2] > 9) return null;

    const qL = qs[2];
    const kL = ks[2];
    const split: c_int = 5;
    const k_split: c_int = kL - (qL - split);
    const strides = [_]c_int{ 1, 1, 1, 1 };

    // Chunk A: rows 0..<5 vs keys[0 .. kL-(qL-5)] — row i's bottom-right
    // causal window is exactly the one a width-5 round at this offset gets.
    var q_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_a);
    var k_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_a);
    var v_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_a);
    const zero4 = [_]c_int{ 0, 0, 0, 0 };
    const qa_stop = [_]c_int{ 1, qs[1], split, 256 };
    const ka_stop = [_]c_int{ 1, ks[1], k_split, 256 };
    try mlx.check(mlx.mlx_slice(&q_a, q, &zero4, 4, &qa_stop, 4, &strides, 4, s));
    try mlx.check(mlx.mlx_slice(&k_a, k, &zero4, 4, &ka_stop, 4, &strides, 4, s));
    try mlx.check(mlx.mlx_slice(&v_a, v, &zero4, 4, &ka_stop, 4, &strides, 4, s));

    // Chunk B: rows 5.. vs the full keys — the follow-up width-(qL-5) round.
    var q_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_b);
    const qb_start = [_]c_int{ 0, 0, split, 0 };
    const qb_stop = [_]c_int{ 1, qs[1], qL, 256 };
    try mlx.check(mlx.mlx_slice(&q_b, q, &qb_start, 4, &qb_stop, 4, &strides, 4, s));

    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);
    var out_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_a);
    var out_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_b);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out_a, q_a, k_a, v_a, scale, "causal", none_mask, .{ .ctx = null }, false, s));
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out_b, q_b, k, v, scale, "causal", none_mask, .{ .ctx = null }, false, s));

    const parts = [_]mlx.mlx_array{ out_a, out_b };
    const vec = mlx.mlx_vector_array_new_data(&parts, parts.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 2, s));

    const log_idx: usize = @intCast(qL - 6);
    if (!sdpa_split_logged[log_idx]) {
        sdpa_split_logged[log_idx] = true;
        log.info("[sdpa-split] engaged: qL={d} kL={d} Hq={d} Hkv={d}\n", .{ qL, kL, qs[1], ks[1] });
    }
    return out;
}

var sdpa_mask_split_logged = false;

/// Array-mask verify widths on hd 256 (qwen4_exp QSA past the budget): MLX's
/// vector kernel serves `qL * gqa <= 32` rows, anything wider (S >= 3 at
/// gqa 12) and every array-masked qL 9..15 is the unfused fallback. Rows are
/// independent under a per-row mask, so slice the block into vector-sized row
/// groups.
pub fn splitMaskedSdpa256(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    mask: mlx.mlx_array,
) !?mlx.mlx_array {
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(mask) != 4) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const ms = mlx.getShape(mask);
    if (qs[3] != 256 or ks[3] != 256) return null;
    if (qs[0] != 1 or ks[0] != 1 or ms[0] != 1 or ms[1] != 1 or ms[2] != qs[2] or ms[3] != ks[2]) return null;
    const qL = qs[2];
    if (qL < 2 or qL >= FUSED256_MIN_Q_LEN) return null;
    const gqa: c_int = @divTrunc(qs[1], ks[1]);
    if (qL * gqa <= 32) return null;
    const group: c_int = @max(1, @divTrunc(32, gqa));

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
var qk256_fused_cfgs = QsaCfgCache(Qk256CfgKey, 1){};

/// One fused dispatch for hd-256 heads at S in 1..16: per-head RMSNorm +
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
    const kept = seq <= 32;
    const qk256_fused_cfg = blk: {
        if (qk256_fused_cfgs.get(key)) |hit| break :blk hit[0];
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
        if (kept) qk256_fused_cfgs.put(key, .{config});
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
