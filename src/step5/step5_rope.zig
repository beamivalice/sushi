//! Step-5-Preview QK-Norm + NeoX half-split partial RoPE kernels with exact BF16 barriers & Llama3 scaling.
//!
//! Reference math (verified from `Step-5-Preview-BF16/inference/{model,kernel}.py`):
//! - Per-head `q_norm` & `k_norm`: zero-centered `Step5RMSNorm` (`1 + w`, F32 weight) -> **BF16 barrier**.
//! - RoPE frequencies: `inv_freq = 1 / theta^(2i / rotary_span)` with optional `llama3` scaling (`factor`, `low`, `high`, `orig`).
//! - `cos` and `sin` are computed in FP32 and **rounded to BF16** before FP32 rotation, matching `build_rope_cache(..., dtype=bfloat16)`!
//! - NeoX half-split pairs `(d, d + half)` for `d in 0..half-1` (`half = rotary_span / 2`); dims `[2*half .. head_dim)` pass through untouched.
//! - Rotation: `rot0 = bf16(v0 * cos - v1 * sin)`, `rot1 = bf16(v0 * sin + v1 * cos)`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const Arr = mlx.mlx_array;
const Kcfg = @import("step5_norm.zig").Kcfg;

pub const RopeScaling = struct {
    factor: f64 = 1.0,
    low_freq_factor: f64 = 1.0,
    high_freq_factor: f64 = 32.0,
    original_max_position_embeddings: f64 = 1048576.0,
};

/// Computes Step-5's `[rotary_span / 2]` FP32 `inv_freq` table, matching `kernel.py:1798-1831`.
pub fn computeInvFreq(gpa: std.mem.Allocator, rotary_span: usize, theta: f64, scaling: ?RopeScaling) ![]f32 {
    if (rotary_span == 0 or rotary_span % 2 != 0) return error.Step5RopeSpan;
    const half = rotary_span / 2;
    const out = try gpa.alloc(f32, half);
    const span_f: f64 = @floatFromInt(rotary_span);
    for (0..half) |i| {
        const exp = @as(f64, @floatFromInt(2 * i)) / span_f;
        var inv: f64 = 1.0 / std.math.pow(f64, theta, exp);
        if (scaling) |sc| {
            const low_wavelen = sc.original_max_position_embeddings / sc.low_freq_factor;
            const high_wavelen = sc.original_max_position_embeddings / sc.high_freq_factor;
            const wavelen = 2.0 * std.math.pi / inv;
            const scaled = if (wavelen > low_wavelen) inv / sc.factor else inv;
            if (wavelen >= high_wavelen and wavelen <= low_wavelen) {
                const smooth = (sc.original_max_position_embeddings / wavelen - sc.low_freq_factor) /
                    (sc.high_freq_factor - sc.low_freq_factor);
                inv = (1.0 - smooth) * scaled / sc.factor + smooth * scaled;
            } else {
                inv = scaled;
            }
        }
        out[i] = @floatCast(inv);
    }
    return out;
}

/// Allocates a device `[rotary_span / 2]` FP32 `inv_freq` array (caller frees).
pub fn buildInvFreqArray(gpa: std.mem.Allocator, rotary_span: usize, theta: f64, scaling: ?RopeScaling) !Arr {
    const vals = try computeInvFreq(gpa, rotary_span, theta, scaling);
    defer gpa.free(vals);
    return mlx.newData(vals.ptr, &.{@intCast(vals.len)}, .float32);
}

// ── Fused Packed QKV Split + QK-Norm + NeoX Partial RoPE (`sushi_step5_qknorm_rope`) ─────────────

pub const max_head_dim: c_int = 256;

/// One 64-thread threadgroup per `(token, head)` across `HQ + 2*HKV` heads:
/// - `ph < HQ`: Q head -> zero-centered RMSNorm -> BF16 barrier -> NeoX partial RoPE (BF16 cos/sin) -> `q_out [T, HQ, D]`.
/// - `HQ <= ph < HQ + HKV`: K head -> same -> `k_out [T, HKV, D]`.
/// - `ph >= HQ + HKV`: V head -> bit-exact BF16 copy -> `v_out [T, HKV, D]`.
pub const qknorm_rope_source: [:0]const u8 =
    \\constexpr uint TG = 64u;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint ph = threadgroup_position_in_grid.x;
    \\const uint t = threadgroup_position_in_grid.y;
    \\const uint total_heads = uint(HQ) + 2u * uint(HKV);
    \\const device bfloat16_t* src = qkv + (size_t(t) * size_t(total_heads) + size_t(ph)) * size_t(D);
    \\if (ph >= uint(HQ + HKV)) {
    \\  const uint vh = ph - uint(HQ + HKV);
    \\  device bfloat16_t* dst = v_out + (size_t(t) * size_t(HKV) + size_t(vh)) * size_t(D);
    \\  for (uint c = tid; c < uint(D); c += TG) dst[c] = src[c];
    \\  return;
    \\}
    \\const bool is_q = ph < uint(HQ);
    \\const device float* nw = is_q ? q_w : k_w;
    \\device bfloat16_t* dst = is_q
    \\    ? (q_out + (size_t(t) * size_t(HQ) + size_t(ph)) * size_t(D))
    \\    : (k_out + (size_t(t) * size_t(HKV) + size_t(ph - uint(HQ))) * size_t(D));
    \\threadgroup float sg_sum[2];
    \\threadgroup bfloat16_t norm_buf[256];
    \\float acc = 0.0f;
    \\for (uint c = tid; c < uint(D); c += TG) {
    \\  const float v = static_cast<float>(src[c]);
    \\  acc += v * v;
    \\}
    \\acc = metal::simd_sum(acc);
    \\if (thread_index_in_simdgroup == 0u) sg_sum[simdgroup_index_in_threadgroup] = acc;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float total_sq = sg_sum[0] + sg_sum[1];
    \\const float inv_rms = metal::precise::rsqrt(total_sq / static_cast<float>(D) + as_type<float>(EPS));
    \\for (uint c = tid; c < uint(D); c += TG) {
    \\  const float v = static_cast<float>(src[c]);
    \\  norm_buf[c] = static_cast<bfloat16_t>((v * inv_rms) * (nw[c] + 1.0f));
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float p = static_cast<float>(PER_ROW ? pos[t] : (pos[0] + int(t)));
    \\for (uint i = tid; i < uint(HALF); i += TG) {
    \\  const float angle = p * inv_freq[i];
    \\  const float cos_v = static_cast<float>(static_cast<bfloat16_t>(metal::precise::cos(angle)));
    \\  const float sin_v = static_cast<float>(static_cast<bfloat16_t>(metal::precise::sin(angle)));
    \\  const float v0 = static_cast<float>(norm_buf[i]);
    \\  const float v1 = static_cast<float>(norm_buf[i + uint(HALF)]);
    \\  dst[i] = static_cast<bfloat16_t>(v0 * cos_v - v1 * sin_v);
    \\  dst[i + uint(HALF)] = static_cast<bfloat16_t>(v0 * sin_v + v1 * cos_v);
    \\}
    \\for (uint c = 2u * uint(HALF) + tid; c < uint(D); c += TG) {
    \\  dst[c] = norm_buf[c];
    \\}
;

var qknorm_rope_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getQkNormRopeKernel() !mlx.mlx_fast_metal_kernel {
    if (qknorm_rope_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "qkv", "q_w", "k_w", "inv_freq", "pos" };
    const outs = [_][*:0]const u8{ "q_out", "k_out", "v_out" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_qknorm_rope", iv, ov, qknorm_rope_source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    qknorm_rope_kernel = k;
    return k;
}

const QkKey = struct { t: c_int, hq: c_int, hkv: c_int, d: c_int, half: c_int, eps: c_int, per_row: bool };
var qk_cfgs: Kcfg.Cache(QkKey) = .{};

fn buildQk(k: QkKey) !Kcfg.Config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ k.t, k.hq, k.d }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ k.t, k.hkv, k.d }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ k.t, k.hkv, k.d }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, (k.hq + 2 * k.hkv) * 64, k.t, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 64, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HQ", k.hq));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HKV", k.hkv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", k.d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HALF", k.half));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EPS", k.eps));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "PER_ROW", k.per_row));
    return cfg;
}

pub const QkvOut = struct { q: Arr, k: Arr, v: Arr };

pub fn qknormRopeApplies(s: mlx.mlx_stream, qkv: Arr, hq: c_int, hkv: c_int, d: c_int, half: c_int) bool {
    const sh = mlx.getShape(qkv);
    return mlx.streamIsGpu(s) and sh.len == 2 and sh[0] > 0 and d > 0 and d <= max_head_dim and
        half > 0 and 2 * half <= d and hq > 0 and hkv > 0 and
        sh[1] == (hq + 2 * hkv) * d and mlx.mlx_array_dtype(qkv) == .bfloat16;
}

/// Fused packed QKV split + per-head `Step5RMSNorm` (`1 + w`) + BF16 barrier + partial NeoX RoPE + V copy.
pub fn qknormRope(
    s: mlx.mlx_stream,
    qkv: Arr,
    q_w: Arr,
    k_w: Arr,
    inv_freq: Arr,
    pos0: c_int,
    hq: c_int,
    hkv: c_int,
    d: c_int,
    half: c_int,
    eps: f32,
) !QkvOut {
    const pv = [_]i32{pos0};
    return qknormRopeWith(s, qkv, q_w, k_w, inv_freq, &pv, hq, hkv, d, half, eps, false);
}

pub fn qknormRopePerRow(
    s: mlx.mlx_stream,
    qkv: Arr,
    q_w: Arr,
    k_w: Arr,
    inv_freq: Arr,
    positions: []const c_int,
    hq: c_int,
    hkv: c_int,
    d: c_int,
    half: c_int,
    eps: f32,
) !QkvOut {
    return qknormRopeWith(s, qkv, q_w, k_w, inv_freq, positions, hq, hkv, d, half, eps, true);
}

fn qknormRopeWith(
    s: mlx.mlx_stream,
    qkv: Arr,
    q_w: Arr,
    k_w: Arr,
    inv_freq: Arr,
    positions: []const c_int,
    hq: c_int,
    hkv: c_int,
    d: c_int,
    half: c_int,
    eps: f32,
    per_row: bool,
) !QkvOut {
    const sh = mlx.getShape(qkv);
    if (d <= 0 or d > max_head_dim or 2 * half > d) return error.Step5RopeShape;
    if (per_row and positions.len != @as(usize, @intCast(sh[0]))) return error.Step5RopePositionsLen;
    const kern = try getQkNormRopeKernel();
    const cfg = try qk_cfgs.get(.{
        .t = sh[0],
        .hq = hq,
        .hkv = hkv,
        .d = d,
        .half = half,
        .eps = Kcfg.bits(eps),
        .per_row = per_row,
    }, buildQk);
    const pos = try mlx.newData(positions.ptr, &.{@intCast(positions.len)}, .int32);
    defer _ = mlx.mlx_array_free(pos);
    const ins = [_]Arr{ qkv, q_w, k_w, inv_freq, pos };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var q_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q_out);
    try mlx.check(mlx.mlx_vector_array_get(&q_out, ov, 0));
    var k_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k_out);
    try mlx.check(mlx.mlx_vector_array_get(&k_out, ov, 1));
    var v_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v_out);
    try mlx.check(mlx.mlx_vector_array_get(&v_out, ov, 2));
    return .{ .q = q_out, .k = k_out, .v = v_out };
}

// ── Separate Head Norm + NeoX Partial RoPE (`sushi_step5_head_norm_rope`) ────────────────────────

/// Single-tensor `[T, H * D]` BF16 -> `[T, H, D]` BF16 zero-centered RMSNorm + BF16 barrier + NeoX partial RoPE.
/// Used when Q and K come from separate projections (e.g. STQ trunk banks).
pub const head_norm_rope_source: [:0]const u8 =
    \\constexpr uint TG = 64u;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint h = threadgroup_position_in_grid.x;
    \\const uint t = threadgroup_position_in_grid.y;
    \\const size_t off = (size_t(t) * size_t(NH) + size_t(h)) * size_t(D);
    \\const device bfloat16_t* src = x + off;
    \\device bfloat16_t* dst = out + off;
    \\threadgroup float sg_sum[2];
    \\threadgroup bfloat16_t norm_buf[256];
    \\float acc = 0.0f;
    \\for (uint c = tid; c < uint(D); c += TG) {
    \\  const float v = static_cast<float>(src[c]);
    \\  acc += v * v;
    \\}
    \\acc = metal::simd_sum(acc);
    \\if (thread_index_in_simdgroup == 0u) sg_sum[simdgroup_index_in_threadgroup] = acc;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float inv_rms = metal::precise::rsqrt((sg_sum[0] + sg_sum[1]) / static_cast<float>(D) + as_type<float>(EPS));
    \\for (uint c = tid; c < uint(D); c += TG) {
    \\  const float v = static_cast<float>(src[c]);
    \\  norm_buf[c] = static_cast<bfloat16_t>((v * inv_rms) * (nw[c] + 1.0f));
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float p = static_cast<float>(PER_ROW ? pos[t] : (pos[0] + int(t)));
    \\for (uint i = tid; i < uint(HALF); i += TG) {
    \\  const float angle = p * inv_freq[i];
    \\  const float cos_v = static_cast<float>(static_cast<bfloat16_t>(metal::precise::cos(angle)));
    \\  const float sin_v = static_cast<float>(static_cast<bfloat16_t>(metal::precise::sin(angle)));
    \\  const float v0 = static_cast<float>(norm_buf[i]);
    \\  const float v1 = static_cast<float>(norm_buf[i + uint(HALF)]);
    \\  dst[i] = static_cast<bfloat16_t>(v0 * cos_v - v1 * sin_v);
    \\  dst[i + uint(HALF)] = static_cast<bfloat16_t>(v0 * sin_v + v1 * cos_v);
    \\}
    \\for (uint c = 2u * uint(HALF) + tid; c < uint(D); c += TG) {
    \\  dst[c] = norm_buf[c];
    \\}
;

var head_nr_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getHeadNrKernel() !mlx.mlx_fast_metal_kernel {
    if (head_nr_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "x", "nw", "inv_freq", "pos" };
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_head_norm_rope", iv, ov, head_norm_rope_source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    head_nr_kernel = k;
    return k;
}

const HeadNrKey = struct { t: c_int, nh: c_int, d: c_int, half: c_int, eps: c_int, per_row: bool };
var head_nr_cfgs: Kcfg.Cache(HeadNrKey) = .{};

fn buildHeadNr(k: HeadNrKey) !Kcfg.Config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ k.t, k.nh, k.d }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, k.nh * 64, k.t, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 64, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NH", k.nh));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", k.d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HALF", k.half));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EPS", k.eps));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "PER_ROW", k.per_row));
    return cfg;
}

pub fn headNormRope(s: mlx.mlx_stream, x: Arr, nw: Arr, inv_freq: Arr, positions: []const c_int, per_row: bool, nh: c_int, d: c_int, half: c_int, eps: f32) !Arr {
    const sh = mlx.getShape(x);
    if (d <= 0 or d > max_head_dim or 2 * half > d) return error.Step5RopeShape;
    const kern = try getHeadNrKernel();
    const cfg = try head_nr_cfgs.get(.{
        .t = sh[0],
        .nh = nh,
        .d = d,
        .half = half,
        .eps = Kcfg.bits(eps),
        .per_row = per_row,
    }, buildHeadNr);
    const pos = try mlx.newData(positions.ptr, &.{@intCast(positions.len)}, .int32);
    defer _ = mlx.mlx_array_free(pos);
    const ins = [_]Arr{ x, nw, inv_freq, pos };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    return @bitCast((bits +% 0x7FFF +% lsb) & 0xFFFF_0000);
}

test "step5 rope: packed QK-Norm + NeoX partial RoPE matches f64 reference for both sliding (192/192) and full (64/192)" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    const t: usize = 3;
    const hq: usize = 4;
    const hkv: usize = 2;
    const d: usize = 192;
    const total_h = hq + 2 * hkv;
    var prng = std.Random.DefaultPrng.init(99);
    const rnd = prng.random();

    var qkv_f: [t * total_h * d]f32 = undefined;
    var qw_f: [d]f32 = undefined;
    var kw_f: [d]f32 = undefined;
    for (&qkv_f) |*v| v.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 1.5));
    for (&qw_f) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.2);
    for (&kw_f) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.2);

    const qkv_f32 = try mlx.newData(&qkv_f, &.{ @intCast(t), @intCast(total_h * d) }, .float32);
    defer _ = mlx.mlx_array_free(qkv_f32);
    var qkv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qkv);
    try mlx.check(mlx.mlx_astype(&qkv, qkv_f32, .bfloat16, s));
    const qw = try mlx.newData(&qw_f, &.{@intCast(d)}, .float32);
    defer _ = mlx.mlx_array_free(qw);
    const kw = try mlx.newData(&kw_f, &.{@intCast(d)}, .float32);
    defer _ = mlx.mlx_array_free(kw);

    for ([_]struct { span: usize, theta: f64 }{ .{ .span = 192, .theta = 10000.0 }, .{ .span = 64, .theta = 10000000.0 } }) |cfg| {
        const inv = try computeInvFreq(testing.allocator, cfg.span, cfg.theta, .{});
        defer testing.allocator.free(inv);
        const inv_arr = try mlx.newData(inv.ptr, &.{@intCast(inv.len)}, .float32);
        defer _ = mlx.mlx_array_free(inv_arr);

        const pos0: c_int = 37;
        const out = try qknormRope(s, qkv, qw, kw, inv_arr, pos0, hq, hkv, d, @intCast(cfg.span / 2), 1e-5);
        defer {
            _ = mlx.mlx_array_free(out.q);
            _ = mlx.mlx_array_free(out.k);
            _ = mlx.mlx_array_free(out.v);
        }
        var qf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qf);
        try mlx.check(mlx.mlx_astype(&qf, out.q, .float32, s));
        var vf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vf);
        try mlx.check(mlx.mlx_astype(&vf, out.v, .float32, s));
        try mlx.check(mlx.mlx_array_eval(qf));
        try mlx.check(mlx.mlx_array_eval(vf));
        const q_got = (mlx.mlx_array_data_float32(qf) orelse return error.HostRead)[0 .. t * hq * d];
        const v_got = (mlx.mlx_array_data_float32(vf) orelse return error.HostRead)[0 .. t * hkv * d];

        // Verify V is bit-exact copy
        for (0..t) |ti| for (0..hkv) |hi| for (0..d) |ci| {
            const want_v = qkv_f[(ti * total_h + hq + hkv + hi) * d + ci];
            try testing.expectEqual(want_v, v_got[(ti * hkv + hi) * d + ci]);
        };
        // Verify Q norm -> BF16 barrier -> NeoX partial RoPE -> BF16
        const half = cfg.span / 2;
        for (0..t) |ti| for (0..hq) |hi| {
            const base = (ti * total_h + hi) * d;
            var sq: f64 = 0;
            for (0..d) |ci| sq += @as(f64, qkv_f[base + ci]) * @as(f64, qkv_f[base + ci]);
            const inv_r = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(d)) + 1e-5);
            var nb: [d]f32 = undefined;
            for (0..d) |ci| nb[ci] = bf16Round(@floatCast(@as(f64, qkv_f[base + ci]) * inv_r * (@as(f64, qw_f[ci]) + 1.0)));
            const pf: f64 = @floatFromInt(pos0 + @as(c_int, @intCast(ti)));
            for (0..half) |i| {
                const ang = pf * @as(f64, inv[i]);
                const cv = bf16Round(@floatCast(@cos(ang)));
                const sv = bf16Round(@floatCast(@sin(ang)));
                const r0 = bf16Round(nb[i] * cv - nb[i + half] * sv);
                const r1 = bf16Round(nb[i] * sv + nb[i + half] * cv);
                try testing.expectApproxEqAbs(r0, q_got[(ti * hq + hi) * d + i], 2e-2);
                try testing.expectApproxEqAbs(r1, q_got[(ti * hq + hi) * d + i + half], 2e-2);
            }
            for (2 * half..d) |ci| {
                try testing.expectApproxEqAbs(nb[ci], q_got[(ti * hq + hi) * d + ci], 1e-2);
            }
        };
    }
}
