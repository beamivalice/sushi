//! Step-5-Preview vision tower (`perception_encoder`), spatial downsamplers, and multimodal projector.
//!
//! Matches `inference/vision_encoder.py` and `Step5ForConditionalGeneration._encode_images` /
//! `get_multimodal_embeddings` (`inference/model.py:2368-2424`):
//! - Patch embedding: `conv1` (`14x14`, stride `14`, no bias)
//! - Learned absolute `positional_embedding` with PyTorch `bilinear` (`align_corners=False`) resample
//! - Optional `ln_pre`, `N` `resblocks` (`ln_1` -> QKV `in_proj` -> interleaved 2D RoPE `[freqs_w, freqs_h]`
//!   with BF16-rounded frequencies -> non-causal SDPA -> `out_proj` -> `ls_1.gamma` -> residual;
//!   `ln_2` -> `c_fc` -> `quick_gelu` (`x * sigmoid(1.702 * x)`) -> `c_proj` -> `ls_2.gamma` -> residual)
//! - `vit_downsampler1` (`Conv2d(D, 2D, 3, s=2, p=1)`) -> `vit_downsampler2` (`Conv2d(2D, 4D, 3, s=2, p=1)`)
//! - `vit_large_projector` (`4D -> text_hidden`, optional bias)
//! - `getMultimodalEmbeddings`: crops flattened before each overview image.
const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const step5_config = @import("step5_config.zig");
const step5_census = @import("step5_census.zig");
const Kcfg = @import("step5_norm.zig").Kcfg;
const Arr = mlx.mlx_array;

/// Crop patch grid side for a vision tower of `base_grid = image_size / patch_size`:
/// `36` (`504x504` -> `81` tokens) on release (`52`), `base / 2` on tiny (`8 -> 4`), else `base`.
pub fn cropGrid(base_grid: u32) u32 {
    return if (base_grid >= 52) 36 else if (base_grid >= 4) base_grid / 2 else base_grid;
}

/// Test seam: toggle custom Metal kernels vs stock-op reference path on GPU streams.
pub var kernels_on: bool = true;

/// Query chunk size for chunked non-causal self-attention so peak score memory stays bounded.
pub const attn_query_rows: u32 = 256;

// ── Custom Metal Kernels ─────────────────────────────────────────────────────────────────────────

/// Fused QKV split `[B * N, 3 * D]` -> `Q, K, V [B, H, N, HD]` with interleaved 2D RoPE (`[freqs_w, freqs_h]`)
/// matching `EncoderRope2D` (`vision_encoder.py:59-173`) including BF16 rounding of `freqs`, `cos`, and `sin`.
pub const rope2d_source: [:0]const u8 =
    \\const uint B = uint(meta[0]);
    \\const uint N = uint(meta[1]);
    \\const uint GRID_W = uint(meta[2]);
    \\const uint x_idx = thread_position_in_grid.x;
    \\const uint tok_g = thread_position_in_grid.y;
    \\const uint half_hd = uint(HD >> 1);
    \\const uint total_pairs = uint(H) * half_hd;
    \\if (x_idx >= total_pairs || tok_g >= B * N) return;
    \\const uint h = x_idx / half_hd;
    \\const uint pair = x_idx - h * half_hd;
    \\const uint b = tok_g / N;
    \\const uint tok = tok_g - b * N;
    \\const uint D = uint(H) * uint(HD);
    \\const uint d0 = pair * 2u;
    \\const uint d1 = d0 + 1u;
    \\const size_t row_off = (size_t)tok_g * (size_t)(3u * D);
    \\const size_t hd_off = (size_t)h * (size_t)HD;
    \\#ifdef SUSHI_METALLIB
    \\const float q0 = sushi_fc_ld(qkv, row_off + hd_off + d0, T_DT);
    \\const float q1 = sushi_fc_ld(qkv, row_off + hd_off + d1, T_DT);
    \\const float k0 = sushi_fc_ld(qkv, row_off + (size_t)D + hd_off + d0, T_DT);
    \\const float k1 = sushi_fc_ld(qkv, row_off + (size_t)D + hd_off + d1, T_DT);
    \\const float v0 = sushi_fc_ld(qkv, row_off + (size_t)(2u * D) + hd_off + d0, T_DT);
    \\const float v1 = sushi_fc_ld(qkv, row_off + (size_t)(2u * D) + hd_off + d1, T_DT);
    \\float oq0 = sushi_fc_round(q0, T_DT);
    \\float oq1 = sushi_fc_round(q1, T_DT);
    \\float ok0 = sushi_fc_round(k0, T_DT);
    \\float ok1 = sushi_fc_round(k1, T_DT);
    \\#else
    \\const device T* row = qkv + row_off;
    \\const float q0 = static_cast<float>(row[hd_off + d0]);
    \\const float q1 = static_cast<float>(row[hd_off + d1]);
    \\const float k0 = static_cast<float>(row[(size_t)D + hd_off + d0]);
    \\const float k1 = static_cast<float>(row[(size_t)D + hd_off + d1]);
    \\const T v0 = row[(size_t)(2u * D) + hd_off + d0];
    \\const T v1 = row[(size_t)(2u * D) + hd_off + d1];
    \\T oq0 = static_cast<T>(q0);
    \\T oq1 = static_cast<T>(q1);
    \\T ok0 = static_cast<T>(k0);
    \\T ok1 = static_cast<T>(k1);
    \\#endif
    \\if (USE_ROPE && (!USE_CLS || tok > 0u)) {
    \\  const uint pos_idx = USE_CLS ? (tok - 1u) : tok;
    \\  const uint r = pos_idx / GRID_W + (USE_CLS ? 1u : 0u);
    \\  const uint c = pos_idx - (pos_idx / GRID_W) * GRID_W + (USE_CLS ? 1u : 0u);
    \\  const uint quarter = half_hd >> 1;
    \\  const float coord = (pair < quarter) ? static_cast<float>(c) : static_cast<float>(r);
    \\  const uint fi = (pair < quarter) ? pair : (pair - quarter);
    \\#ifdef SUSHI_METALLIB
    \\  const float angle = sushi_fc_round(coord * inv_freq[fi], T_DT);
    \\  const float cf = sushi_fc_round(metal::cos(angle), T_DT);
    \\  const float sf = sushi_fc_round(metal::sin(angle), T_DT);
    \\  oq0 = sushi_fc_round(sushi_fc_round(q0 * cf, T_DT) + sushi_fc_round(-q1 * sf, T_DT), T_DT);
    \\  oq1 = sushi_fc_round(sushi_fc_round(q1 * cf, T_DT) + sushi_fc_round(q0 * sf, T_DT), T_DT);
    \\  ok0 = sushi_fc_round(sushi_fc_round(k0 * cf, T_DT) + sushi_fc_round(-k1 * sf, T_DT), T_DT);
    \\  ok1 = sushi_fc_round(sushi_fc_round(k1 * cf, T_DT) + sushi_fc_round(k0 * sf, T_DT), T_DT);
    \\#else
    \\  const float angle = static_cast<float>(static_cast<T>(coord * inv_freq[fi]));
    \\  const float cf = static_cast<float>(static_cast<T>(metal::cos(angle)));
    \\  const float sf = static_cast<float>(static_cast<T>(metal::sin(angle)));
    \\  oq0 = static_cast<T>(static_cast<float>(static_cast<T>(q0 * cf)) + static_cast<float>(static_cast<T>(-q1 * sf)));
    \\  oq1 = static_cast<T>(static_cast<float>(static_cast<T>(q1 * cf)) + static_cast<float>(static_cast<T>(q0 * sf)));
    \\  ok0 = static_cast<T>(static_cast<float>(static_cast<T>(k0 * cf)) + static_cast<float>(static_cast<T>(-k1 * sf)));
    \\  ok1 = static_cast<T>(static_cast<float>(static_cast<T>(k1 * cf)) + static_cast<float>(static_cast<T>(k0 * sf)));
    \\#endif
    \\}
    \\const size_t out_off = (((size_t)b * (size_t)H + (size_t)h) * (size_t)N + (size_t)tok) * (size_t)HD;
    \\#ifdef SUSHI_METALLIB
    \\sushi_fc_st(q_out, out_off + d0, oq0, T_DT);
    \\sushi_fc_st(q_out, out_off + d1, oq1, T_DT);
    \\sushi_fc_st(k_out, out_off + d0, ok0, T_DT);
    \\sushi_fc_st(k_out, out_off + d1, ok1, T_DT);
    \\sushi_fc_st(v_out, out_off + d0, v0, T_DT);
    \\sushi_fc_st(v_out, out_off + d1, v1, T_DT);
    \\#else
    \\q_out[out_off + d0] = oq0;
    \\q_out[out_off + d1] = oq1;
    \\k_out[out_off + d0] = ok0;
    \\k_out[out_off + d1] = ok1;
    \\v_out[out_off + d0] = v0;
    \\v_out[out_off + d1] = v1;
    \\#endif
;

var rope2d_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getRope2dKernel() !mlx.mlx_fast_metal_kernel {
    if (rope2d_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "qkv", "inv_freq", "meta" };
    const outs = [_][*:0]const u8{ "q_out", "k_out", "v_out" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_vit_rope2d", iv, ov, rope2d_source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    rope2d_kernel = k;
    return k;
}

/// Elementwise QuickGELU: `x * sigmoid(1.702 * x)` matching HuggingFace `QuickGELUActivation`.
pub const quick_gelu_source: [:0]const u8 =
    \\const uint idx = thread_position_in_grid.x;
    \\if (idx >= uint(meta[0])) return;
    \\#ifdef SUSHI_METALLIB
    \\const float xf = sushi_fc_ld(x, idx, T_DT);
    \\const float sx = sushi_fc_round(1.702f * xf, T_DT);
    \\const float sg = sushi_fc_round(1.0f / (1.0f + metal::precise::exp(-sx)), T_DT);
    \\sushi_fc_st(out, idx, xf * sg, T_DT);
    \\#else
    \\const float xf = static_cast<float>(x[idx]);
    \\const float sx = static_cast<float>(static_cast<T>(1.702f * xf));
    \\const float sg = static_cast<float>(static_cast<T>(1.0f / (1.0f + metal::precise::exp(-sx))));
    \\out[idx] = static_cast<T>(xf * sg);
    \\#endif
;

var quick_gelu_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getQuickGeluKernel() !mlx.mlx_fast_metal_kernel {
    if (quick_gelu_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "x", "meta" };
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_quick_gelu", iv, ov, quick_gelu_source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    quick_gelu_kernel = k;
    return k;
}

/// `im2col` for `Conv2d(..., kernel=3, stride=2, padding=1)` on NHWC `[B, H_in, W_in, C]` ->
/// `[B * H_out * W_out, C * 9]` in `[C, kh, kw]` column order (zero transpose on OIHW weight!).
pub const im2col_source: [:0]const u8 =
    \\const int B = meta[0];
    \\const int H_IN = meta[1];
    \\const int W_IN = meta[2];
    \\const uint col = thread_position_in_grid.x;
    \\const uint row = thread_position_in_grid.y;
    \\const uint h_out = uint((H_IN + 1) >> 1);
    \\const uint w_out = uint((W_IN + 1) >> 1);
    \\const uint total_rows = uint(B) * h_out * w_out;
    \\const uint total_cols = uint(C) * 9u;
    \\if (col >= total_cols || row >= total_rows) return;
    \\const uint hw_out = h_out * w_out;
    \\const uint b = row / hw_out;
    \\const uint rem = row - b * hw_out;
    \\const uint oh = rem / w_out;
    \\const uint ow = rem - oh * w_out;
    \\const uint c = col / 9u;
    \\const uint k = col - c * 9u;
    \\const int kh = int(k / 3u);
    \\const int kw = int(k - uint(kh) * 3u);
    \\const int ih = int(oh) * 2 + kh - 1;
    \\const int iw = int(ow) * 2 + kw - 1;
    \\#ifdef SUSHI_METALLIB
    \\float val = 0.0f;
    \\if (ih >= 0 && ih < H_IN && iw >= 0 && iw < W_IN) {
    \\  val = sushi_fc_ld(x, (((size_t)b * (size_t)H_IN + (size_t)ih) * (size_t)W_IN + (size_t)iw) * (size_t)C + (size_t)c, T_DT);
    \\}
    \\sushi_fc_st(out, (size_t)row * (size_t)total_cols + (size_t)col, val, T_DT);
    \\#else
    \\T val = static_cast<T>(0.0f);
    \\if (ih >= 0 && ih < H_IN && iw >= 0 && iw < W_IN) {
    \\  val = x[(((size_t)b * (size_t)H_IN + (size_t)ih) * (size_t)W_IN + (size_t)iw) * (size_t)C + (size_t)c];
    \\}
    \\out[(size_t)row * (size_t)total_cols + (size_t)col] = val;
    \\#endif
;

var im2col_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getIm2colKernel() !mlx.mlx_fast_metal_kernel {
    if (im2col_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "x", "meta" };
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_im2col_3x3_s2_p1", iv, ov, im2col_source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    im2col_kernel = k;
    return k;
}

// ── Kernel Launchers ─────────────────────────────────────────────────────────────────────────────

const Rope2dKey = struct {
    engine: bool,
    b: c_int,
    n: c_int,
    h: c_int,
    hd: c_int,
    use_rope: bool,
    use_cls: bool,
    dt: mlx.mlx_dtype,
};
var rope2d_cfgs: Kcfg.Cache(Rope2dKey) = .{};

fn buildRope2d(k: Rope2dKey) !Kcfg.Config {
    const pairs = k.h * @divExact(k.hd, 2);
    const tg: c_int = 256;
    const gx = @divFloor(pairs + tg - 1, tg) * tg;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ k.b, k.h, k.n, k.hd };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 4, k.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 4, k.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 4, k.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, k.b * k.n, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", k.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", k.h));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HD", k.hd));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "USE_ROPE", k.use_rope));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "USE_CLS", k.use_cls));
    return cfg;
}

pub fn splitQkvRope2dGpu(
    s: mlx.mlx_stream,
    qkv: Arr,
    inv_freq: Arr,
    b: c_int,
    n: c_int,
    grid_w: c_int,
    h: c_int,
    hd: c_int,
    use_rope: bool,
    use_cls: bool,
) !struct { q: Arr, k: Arr, v: Arr } {
    const dt = mlx.mlx_array_dtype(qkv);
    if (dt != .bfloat16 and dt != .float32) return error.Step5VisionOperand;
    const cfg = try rope2d_cfgs.get(.{
        .engine = mlx.engine.enabled,
        .b = b,
        .n = n,
        .h = h,
        .hd = hd,
        .use_rope = use_rope,
        .use_cls = use_cls,
        .dt = dt,
    }, buildRope2d);
    const mv = [_]i32{ b, n, grid_w };
    const meta = try mlx.newData(&mv, &.{3}, .int32);
    defer _ = mlx.mlx_array_free(meta);
    const inputs = [_]Arr{ qkv, inv_freq, meta };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs, try getRope2dKernel(), iv, cfg, s));
    var q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q);
    var k = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k);
    var v = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_vector_array_get(&q, outputs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&k, outputs, 1));
    try mlx.check(mlx.mlx_vector_array_get(&v, outputs, 2));
    return .{ .q = q, .k = k, .v = v };
}

pub fn quickGeluGpu(s: mlx.mlx_stream, x: Arr) !Arr {
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float32) return error.Step5VisionOperand;
    const shape = mlx.getShape(x);
    const total: c_int = @intCast(mlx.mlx_array_size(x));
    const tg: c_int = 256;
    const gx = @divFloor(total + tg - 1, tg) * tg;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, shape.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const mv = [_]i32{total};
    const meta = try mlx.newData(&mv, &.{1}, .int32);
    defer _ = mlx.mlx_array_free(meta);
    const inputs = [_]Arr{ x, meta };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs, try getQuickGeluKernel(), iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs, 0));
    return out;
}

const Im2colKey = struct {
    engine: bool,
    b: c_int,
    h_in: c_int,
    w_in: c_int,
    c: c_int,
    dt: mlx.mlx_dtype,
};
var im2col_cfgs: Kcfg.Cache(Im2colKey) = .{};

fn buildIm2col(k: Im2colKey) !Kcfg.Config {
    const h_out = @divFloor(k.h_in + 1, 2);
    const w_out = @divFloor(k.w_in + 1, 2);
    const rows = k.b * h_out * w_out;
    const cols = k.c * 9;
    const tg: c_int = 256;
    const gx = @divFloor(cols + tg - 1, tg) * tg;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, cols }, 2, k.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", k.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "C", k.c));
    return cfg;
}

pub fn im2col3x3S2P1Gpu(s: mlx.mlx_stream, x_nhwc: Arr, b: c_int, h_in: c_int, w_in: c_int, c: c_int) !Arr {
    const dt = mlx.mlx_array_dtype(x_nhwc);
    if (dt != .bfloat16 and dt != .float32) return error.Step5VisionOperand;
    const cfg = try im2col_cfgs.get(.{ .engine = mlx.engine.enabled, .b = b, .h_in = h_in, .w_in = w_in, .c = c, .dt = dt }, buildIm2col);
    const mv = [_]i32{ b, h_in, w_in };
    const meta = try mlx.newData(&mv, &.{3}, .int32);
    defer _ = mlx.mlx_array_free(meta);
    const inputs = [_]Arr{ x_nhwc, meta };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs, try getIm2colKernel(), iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs, 0));
    return out;
}

// ── Tower Structures & Loader ────────────────────────────────────────────────────────────────────

const Lin = struct {
    w: Arr,
    affine: ?struct { scales: Arr, biases: Arr, bits: u32, group: u32 } = null,
};

const Block = struct {
    ln1_w: Arr,
    ln1_b: Arr,
    in_proj: Lin,
    in_proj_b: Arr,
    out_proj: Lin,
    out_proj_b: Arr,
    ls1_gamma: ?Arr,
    ln2_w: Arr,
    ln2_b: Arr,
    c_fc: Lin,
    c_fc_b: Arr,
    c_proj: Lin,
    c_proj_b: Arr,
    ls2_gamma: ?Arr,
};

/// Optional debug stage captures for oracle verification (owned by caller's `Ops` arena).
pub const Stages = struct {
    ln_pre: ?Arr = null,
    blocks: []Arr = &.{},
    vision_out: ?Arr = null,
    /// `[B, 2*D, H1, W1]` NCHW (matching PyTorch `vit_downsampler1` output).
    down1_out: ?Arr = null,
    /// `[B, 4*D, H2, W2]` NCHW (matching PyTorch `vit_downsampler2` output).
    down2_out: ?Arr = null,
};

pub const Tower = struct {
    gpa: std.mem.Allocator,
    v: step5_config.VisionConfig,
    conv1_w: Arr,
    pos: ?Arr,
    class_embed: ?Arr,
    ln_pre_w: ?Arr,
    ln_pre_b: ?Arr,
    ln_post_w: ?Arr,
    ln_post_b: ?Arr,
    blocks: []Block,
    down1_w: Lin,
    down1_b: Arr,
    down2_w: Lin,
    down2_b: Arr,
    proj: Lin,
    proj_b: ?Arr,
    /// Precomputed 1D `inv_freq` `[head_dim / 4]` FP32 for `EncoderRope2D`.
    inv_freq: Arr,
    attn_rows: u32 = attn_query_rows,

    pub fn init(gpa: std.mem.Allocator, v: step5_config.VisionConfig, w: *const model_weights.Weights) !Tower {
        const blocks = try gpa.alloc(Block, v.layers);
        errdefer gpa.free(blocks);
        const pfx = "vision_model.transformer.resblocks.{d}.";
        for (blocks, 0..) |*b, i| {
            b.* = .{
                .ln1_w = try getReq(w, pfx ++ "ln_1.weight", .{i}),
                .ln1_b = try getReq(w, pfx ++ "ln_1.bias", .{i}),
                .in_proj = try loadMatrix(v, w, pfx ++ "attn.in_proj_weight", .{i}),
                .in_proj_b = try getReq(w, pfx ++ "attn.in_proj_bias", .{i}),
                .out_proj = try loadMatrix(v, w, pfx ++ "attn.out_proj.weight", .{i}),
                .out_proj_b = try getReq(w, pfx ++ "attn.out_proj.bias", .{i}),
                .ls1_gamma = if (v.ls_init_value > 0) try getReq(w, pfx ++ "ls_1.gamma", .{i}) else getOpt(w, pfx ++ "ls_1.gamma", .{i}),
                .ln2_w = try getReq(w, pfx ++ "ln_2.weight", .{i}),
                .ln2_b = try getReq(w, pfx ++ "ln_2.bias", .{i}),
                .c_fc = try loadMatrix(v, w, pfx ++ "mlp.c_fc.weight", .{i}),
                .c_fc_b = try getReq(w, pfx ++ "mlp.c_fc.bias", .{i}),
                .c_proj = try loadMatrix(v, w, pfx ++ "mlp.c_proj.weight", .{i}),
                .c_proj_b = try getReq(w, pfx ++ "mlp.c_proj.bias", .{i}),
                .ls2_gamma = if (v.ls_init_value > 0) try getReq(w, pfx ++ "ls_2.gamma", .{i}) else getOpt(w, pfx ++ "ls_2.gamma", .{i}),
            };
        }

        const hd = v.headDim();
        const half_hd = hd / 2;
        const quarter = @max(hd / 4, 1);
        const inv_host = try gpa.alloc(f32, quarter);
        defer gpa.free(inv_host);
        for (0..quarter) |j| {
            const exp = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(half_hd));
            inv_host[j] = @floatCast(1.0 / std.math.pow(f64, v.rope_theta, exp));
        }
        const inv_freq = try mlx.newData(inv_host.ptr, &[_]c_int{@intCast(quarter)}, .float32);
        errdefer _ = mlx.mlx_array_free(inv_freq);

        return .{
            .gpa = gpa,
            .v = v,
            .conv1_w = try getReq(w, "vision_model.conv1.weight", .{}),
            .pos = if (v.use_abs_posemb) try getReq(w, "vision_model.positional_embedding", .{}) else null,
            .class_embed = if (v.use_cls_token) try getReq(w, "vision_model.class_embedding", .{}) else null,
            .ln_pre_w = if (v.use_ln_pre) try getReq(w, "vision_model.ln_pre.weight", .{}) else null,
            .ln_pre_b = if (v.use_ln_pre) try getReq(w, "vision_model.ln_pre.bias", .{}) else null,
            .ln_post_w = if (v.use_ln_post) try getReq(w, "vision_model.ln_post.weight", .{}) else null,
            .ln_post_b = if (v.use_ln_post) try getReq(w, "vision_model.ln_post.bias", .{}) else null,
            .blocks = blocks,
            .down1_w = try loadMatrix(v, w, "vision_model.vit_downsampler1.weight", .{}),
            .down1_b = try getReq(w, "vision_model.vit_downsampler1.bias", .{}),
            .down2_w = try loadMatrix(v, w, "vision_model.vit_downsampler2.weight", .{}),
            .down2_b = try getReq(w, "vision_model.vit_downsampler2.bias", .{}),
            .proj = try loadMatrix(v, w, "vit_large_projector.weight", .{}),
            .proj_b = if (v.projector_bias) try getReq(w, "vit_large_projector.bias", .{}) else getOpt(w, "vit_large_projector.bias", .{}),
            .inv_freq = inv_freq,
        };
    }

    pub fn deinit(self: *Tower) void {
        _ = mlx.mlx_array_free(self.inv_freq);
        self.gpa.free(self.blocks);
    }

    /// Encodes a batch of images `pixel_values` `[B, C, H, W]` (any float dtype, cast to BF16) through
    /// `vision_model` -> `vit_downsampler1` -> `vit_downsampler2` -> `vit_large_projector`.
    /// Returns `[B, H2 * W2, out_hidden]` BF16.
    pub fn encodeImages(self: *const Tower, o: *Ops, pixel_values: Arr, stages: ?*Stages) !Arr {
        const ps = mlx.getShape(pixel_values);
        if (ps.len != 4 or ps[0] <= 0 or ps[1] != @as(c_int, @intCast(self.v.num_channels))) return error.Step5VisionShape;
        const b = ps[0];
        const height = ps[2];
        const width = ps[3];
        const patch: c_int = @intCast(self.v.patch_size);
        if (height < patch or width < patch or @rem(height, patch) != 0 or @rem(width, patch) != 0) return error.Step5VisionShape;
        const gh = @divExact(height, patch);
        const gw = @divExact(width, patch);
        const n_patch = gh * gw;
        const d: c_int = @intCast(self.v.width);
        const c_in: c_int = @intCast(self.v.num_channels);

        // 1. Patch embedding (`conv1`: [B, C, Gh, P, Gw, P] -> [B * Gh * Gw, C * P * P] @ conv1_w^T).
        const px_bf = try o.cast(pixel_values, .bfloat16);
        const patches_6d = try o.reshape(px_bf, &.{ b, c_in, gh, patch, gw, patch });
        const patches_2d = try o.contiguous(try o.reshape(
            try o.transpose(patches_6d, &.{ 0, 2, 4, 1, 3, 5 }),
            &.{ b * n_patch, c_in * patch * patch },
        ));
        const conv1_2d = try o.reshape(self.conv1_w, &.{ d, c_in * patch * patch });
        var x = try o.reshape(try o.binary(.mm, patches_2d, try o.transpose(conv1_2d, &.{ 1, 0 })), &.{ b, n_patch, d });

        var n_seq = n_patch;
        if (self.class_embed) |ce| {
            const cls = try o.broadcast(try o.reshape(try o.cast(ce, .bfloat16), &.{ 1, 1, d }), &.{ b, 1, d });
            x = try o.concat(&.{ cls, x }, 1);
            n_seq += 1;
        }

        // 2. Absolute positional embedding (bilinear resample when grid != base_grid).
        if (self.pos) |pos_table| {
            const pos_emb = try self.sampleAbsPosemb(o, pos_table, @intCast(gh), @intCast(gw));
            x = try o.binary(.add, x, pos_emb);
        }

        // 3. `ln_pre`.
        if (self.ln_pre_w) |lw| {
            x = try o.layerNorm(x, lw, self.ln_pre_b.?, self.v.layer_norm_eps);
        }
        if (stages) |st| st.ln_pre = x;

        // 4. Vision transformer blocks (scoped per block to keep peak scratch bounded across 47 layers).
        for (self.blocks, 0..) |*blk, idx| {
            var bo: Ops = .{ .s = o.s };
            defer bo.deinit();
            const next = try self.forwardBlock(&bo, x, blk, b, n_seq, gh, gw);
            x = try o.own(try bo.result(next));
            if (stages) |st| if (idx < st.blocks.len) {
                st.blocks[idx] = x;
            };
        }

        // 5. Optional `ln_post` and drop CLS token.
        if (self.ln_post_w) |lw| {
            x = try o.layerNorm(x, lw, self.ln_post_b.?, self.v.layer_norm_eps);
        }
        if (self.v.use_cls_token) {
            x = try o.slice(x, 1, 1, n_seq);
        }
        if (stages) |st| st.vision_out = x;

        // 6. Spatial downsamplers (Conv2d 3x3 stride=2 pad=1) directly on NHWC [B, Gh, Gw, D].
        const h1 = @divFloor(gh + 1, 2);
        const w1 = @divFloor(gw + 1, 2);
        const d1 = try self.conv3x3S2P1(o, x, self.down1_w, self.down1_b, b, gh, gw, d, 2 * d);
        if (stages) |st| {
            const d1_4d = try o.reshape(d1, &.{ b, h1, w1, 2 * d });
            st.down1_out = try o.transpose(d1_4d, &.{ 0, 3, 1, 2 });
        }

        const h2 = @divFloor(h1 + 1, 2);
        const w2 = @divFloor(w1 + 1, 2);
        const d2 = try self.conv3x3S2P1(o, d1, self.down2_w, self.down2_b, b, h1, w1, 2 * d, 4 * d);
        if (stages) |st| {
            const d2_4d = try o.reshape(d2, &.{ b, h2, w2, 4 * d });
            st.down2_out = try o.transpose(d2_4d, &.{ 0, 3, 1, 2 });
        }

        // 7. `vit_large_projector` [B * H2 * W2, 4*D] -> [B, H2 * W2, out_hidden].
        const flat = try o.reshape(d2, &.{ b * h2 * w2, 4 * d });
        const projected = try applyLinear(o, flat, self.proj, self.proj_b);
        return o.reshape(projected, &.{ b, h2 * w2, @intCast(self.v.out_hidden) });
    }

    /// Output soft-token rows for one `(grid_h, grid_w)` image after two stride-2 3x3 downsamplers.
    pub fn rowsOf(grid_h: u32, grid_w: u32) usize {
        const h1 = (grid_h + 1) / 2;
        const w1 = (grid_w + 1) / 2;
        const h2 = (h1 + 1) / 2;
        const w2 = (w1 + 1) / 2;
        return @as(usize, h2) * w2;
    }

    /// Encodes one image from host CHW f32 bytes `[1, C, grid_h * patch, grid_w * patch]` -> `[1, rows, out_hidden]` BF16.
    pub fn encodeHost(self: *const Tower, o: *Ops, pixels: []const u8, grid_h: u32, grid_w: u32) !Arr {
        const h: usize = @as(usize, grid_h) * self.v.patch_size;
        const w: usize = @as(usize, grid_w) * self.v.patch_size;
        const c: usize = self.v.num_channels;
        const need = c * h * w * @sizeOf(f32);
        if (pixels.len != need) return error.Step5VisionShape;
        const pv = blk: {
            const scope = mlx.engine.enter(o.s);
            defer scope.end();
            break :blk try mlx.newData(pixels.ptr, &[_]c_int{ 1, @intCast(c), @intCast(h), @intCast(w) }, .float32);
        };
        defer _ = mlx.mlx_array_free(pv);
        return self.encodeImages(o, pv, null);
    }

    /// Formats the warm pipeline marker key, distinguishing BF16 vs affine quantization `(bits, group)`.
    pub fn warmMarkerKey(v: step5_config.VisionConfig, affine_quant: ?step5_config.VisionQuant, buf: []u8) ![]const u8 {
        if (affine_quant) |q| {
            return std.fmt.bufPrint(buf, "step5/q{d}g{d}/{d}.{d}.{d}.{d}.{d}.{d}/w1", .{
                q.bits,
                q.group,
                v.width,
                v.heads,
                v.mlp_inter,
                v.patch_size,
                v.image_size,
                v.out_hidden,
            }) catch return error.Step5VisionKey;
        }
        return std.fmt.bufPrint(buf, "step5/bf16/{d}.{d}.{d}.{d}.{d}.{d}/w1", .{
            v.width,
            v.heads,
            v.mlp_inter,
            v.patch_size,
            v.image_size,
            v.out_hidden,
        }) catch return error.Step5VisionKey;
    }

    /// Warms vision tower Metal pipelines on the engine stream before seal (1 block at overview and crop grids)
    /// so image requests after seal compile zero late pipelines.
    pub fn warmEngine(self: *const Tower) !void {
        if (self.blocks.len == 0) return;
        const v = self.v;
        const base = v.baseGrid();
        var key_buf: [128]u8 = undefined;
        const affine_q: ?step5_config.VisionQuant = if (self.blocks[0].in_proj.affine) |q|
            .{ .bits = q.bits, .group = q.group }
        else
            null;
        const key = try warmMarkerKey(v, affine_q, &key_buf);
        if (mlx.engine.pipeline_registry.takeMarker(key)) {
            @import("../log.zig").info("[vision] engine tower: pipelines made from the manifest, no warm\n", .{});
            return;
        }
        const making = @import("../arch/handle.zig").making(true).?;
        defer making.end();
        const io_util = @import("../io_util.zig");
        var clock = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
        const made_before = mlx.engine.pipelinesMade().count;
        var one = self.*;
        one.blocks = self.blocks[0..1];
        const es = mlx.engine.stream();
        const crop_grid = cropGrid(base);
        var grids: [2]u32 = .{ base, crop_grid };
        const n_grids: usize = if (crop_grid != base and crop_grid > 0) 2 else 1;
        for (grids[0..n_grids]) |g| {
            const side: usize = @as(usize, g) * v.patch_size;
            const n_floats = @as(usize, v.num_channels) * side * side;
            const zeros = try self.gpa.alloc(f32, n_floats);
            defer self.gpa.free(zeros);
            @memset(zeros, 0);
            mlx.engine.room(&.{n_floats * @sizeOf(f32)});
            var o: Ops = .{ .s = es };
            defer o.deinit();
            const out = try one.encodeHost(&o, std.mem.sliceAsBytes(zeros), g, g);
            try mlx.check(mlx.mlx_array_eval(out));
        }
        mlx.engine.trim();
        @import("../log.zig").info("[vision] step5 engine tower warmed: {d} pipelines, {d} ms\n", .{ mlx.engine.pipelinesMade().count - made_before, clock.read() / std.time.ns_per_ms });
        mlx.engine.pipeline_registry.recordMarker("vision tower", key);
        @import("../arch/cooler_pipelines.zig").rewriteLate();
    }

    /// Encodes overview images and optional crop images, returning flat `[total_image_tokens, out_hidden]` BF16
    /// with each image's crops placed immediately BEFORE its overview (`model.py:2381-2424`).
    pub fn getMultimodalEmbeddings(
        self: *const Tower,
        o: *Ops,
        overview_pixels: Arr,
        crop_pixels: ?Arr,
        num_patches: ?[]const u32,
    ) !Arr {
        const ov_shape = mlx.getShape(overview_pixels);
        const n_ov: usize = @intCast(ov_shape[0]);
        if (num_patches) |np| if (np.len != n_ov) return error.Step5VisionShape;

        var total_crops: usize = 0;
        if (num_patches) |np| {
            for (np) |c| total_crops += c;
        }
        if (crop_pixels) |cp| {
            if (@as(usize, @intCast(mlx.getShape(cp)[0])) != total_crops) return error.Step5VisionShape;
        } else if (total_crops != 0) {
            return error.Step5VisionShape;
        }

        const overview = try self.encodeImages(o, overview_pixels, null);
        const crops: ?Arr = if (crop_pixels) |cp| (if (total_crops > 0) try self.encodeImages(o, cp, null) else null) else null;

        const out_h: c_int = @intCast(self.v.out_hidden);
        var parts: std.ArrayList(Arr) = .empty;
        defer parts.deinit(self.gpa);
        var offset: c_int = 0;
        for (0..n_ov) |i| {
            const count: c_int = if (num_patches) |np| @intCast(np[i]) else 0;
            if (count > 0) {
                const c_slice = try o.slice(crops.?, 0, offset, offset + count);
                const cs = mlx.getShape(c_slice);
                try parts.append(self.gpa, try o.reshape(c_slice, &.{ cs[0] * cs[1], out_h }));
                offset += count;
            }
            const ov_i = try o.slice(overview, 0, @intCast(i), @intCast(i + 1));
            const os = mlx.getShape(ov_i);
            try parts.append(self.gpa, try o.reshape(ov_i, &.{ os[1], out_h }));
        }
        if (parts.items.len == 1) return parts.items[0];
        return o.concat(parts.items, 0);
    }

    fn forwardBlock(
        self: *const Tower,
        o: *Ops,
        x: Arr,
        blk: *const Block,
        b: c_int,
        n_seq: c_int,
        gh: c_int,
        gw: c_int,
    ) !Arr {
        const d: c_int = @intCast(self.v.width);
        const h: c_int = @intCast(self.v.heads);
        const hd: c_int = @intCast(self.v.headDim());
        const use_gpu = kernels_on and mlx.streamIsGpu(o.s);

        // Attention sublayer.
        const h1 = try o.layerNorm(x, blk.ln1_w, blk.ln1_b, self.v.layer_norm_eps);
        const h1_2d = try o.reshape(h1, &.{ b * n_seq, d });
        const qkv = try applyLinear(o, h1_2d, blk.in_proj, blk.in_proj_b);

        var q: Arr = undefined;
        var k: Arr = undefined;
        var v_arr: Arr = undefined;
        if (use_gpu) {
            const r = try splitQkvRope2dGpu(
                o.s,
                try o.contiguous(qkv),
                self.inv_freq,
                b,
                n_seq,
                gw,
                h,
                hd,
                self.v.use_rope2d,
                self.v.use_cls_token,
            );
            q = try o.own(r.q);
            k = try o.own(r.k);
            v_arr = try o.own(r.v);
        } else {
            const r = try self.splitQkvRope2dRef(o, qkv, b, n_seq, gh, gw, h, hd);
            q = r.q;
            k = r.k;
            v_arr = r.v;
        }

        // Chunked non-causal SDPA in FP32 scores -> BF16 weights -> BF16 context.
        const scale = try o.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hd))), .float32);
        const kt_f32 = try o.transpose(try o.cast(k, .float32), &.{ 0, 1, 3, 2 });
        const rows: c_int = @intCast(@min(self.attn_rows, @as(u32, @intCast(n_seq))));
        const chunks: usize = @intCast(@divFloor(n_seq + rows - 1, rows));
        const out_chunks = try self.gpa.alloc(Arr, chunks);
        defer self.gpa.free(out_chunks);
        for (out_chunks, 0..) |*oc, ci| {
            const r0: c_int = @as(c_int, @intCast(ci)) * rows;
            const r1 = @min(n_seq, r0 + rows);
            const q_f32 = try o.cast(try o.slice(q, 2, r0, r1), .float32);
            const scores = try o.binary(.mul, try o.binary(.mm, q_f32, kt_f32), scale);
            const probs = try o.cast(try o.softmax(scores, 3), .bfloat16);
            oc.* = try o.binary(.mm, probs, v_arr);
        }
        const ctx = if (chunks == 1) out_chunks[0] else try o.concat(out_chunks, 2);
        const attn_flat = try o.reshape(try o.transpose(ctx, &.{ 0, 2, 1, 3 }), &.{ b * n_seq, d });
        var attn_out = try o.reshape(try applyLinear(o, attn_flat, blk.out_proj, blk.out_proj_b), &.{ b, n_seq, d });
        if (blk.ls1_gamma) |g1| attn_out = try o.binary(.mul, attn_out, g1);
        const y = try o.binary(.add, x, attn_out);

        // MLP sublayer.
        const h2 = try o.layerNorm(y, blk.ln2_w, blk.ln2_b, self.v.layer_norm_eps);
        const fc1 = try applyLinear(o, try o.reshape(h2, &.{ b * n_seq, d }), blk.c_fc, blk.c_fc_b);
        const act = if (use_gpu)
            try o.own(try quickGeluGpu(o.s, try o.contiguous(fc1)))
        else
            try quickGeluRef(o, fc1);
        var mlp_out = try o.reshape(try applyLinear(o, act, blk.c_proj, blk.c_proj_b), &.{ b, n_seq, d });
        if (blk.ls2_gamma) |g2| mlp_out = try o.binary(.mul, mlp_out, g2);
        return o.binary(.add, y, mlp_out);
    }

    /// PyTorch `F.interpolate(mode="bilinear", align_corners=False)` on `positional_embedding`.
    fn sampleAbsPosemb(self: *const Tower, o: *Ops, pos_table: Arr, gh: u32, gw: u32) !Arr {
        const base = self.v.baseGrid();
        const d: c_int = @intCast(self.v.width);
        if (gh == base and gw == base) {
            const total: c_int = @intCast(base * base + @intFromBool(self.v.use_cls_token));
            return o.reshape(pos_table, &.{ 1, total, d });
        }
        const cls_off: c_int = @intFromBool(self.v.use_cls_token);
        const grid_pos = if (self.v.use_cls_token)
            try o.slice(pos_table, 0, 1, @intCast(base * base + 1))
        else
            pos_table;
        const pos_f32 = try o.cast(grid_pos, .float32);

        const n_dst = gh * gw;
        const idx00 = try self.gpa.alloc(u32, n_dst);
        defer self.gpa.free(idx00);
        const idx01 = try self.gpa.alloc(u32, n_dst);
        defer self.gpa.free(idx01);
        const idx10 = try self.gpa.alloc(u32, n_dst);
        defer self.gpa.free(idx10);
        const idx11 = try self.gpa.alloc(u32, n_dst);
        defer self.gpa.free(idx11);
        const w00 = try self.gpa.alloc(f32, n_dst);
        defer self.gpa.free(w00);
        const w01 = try self.gpa.alloc(f32, n_dst);
        defer self.gpa.free(w01);
        const w10 = try self.gpa.alloc(f32, n_dst);
        defer self.gpa.free(w10);
        const w11 = try self.gpa.alloc(f32, n_dst);
        defer self.gpa.free(w11);

        try fillAbsPosembGrid(self.gpa, base, gh, gw, idx00, idx01, idx10, idx11, w00, w01, w10, w11);
        const n_c: c_int = @intCast(n_dst);
        const t00 = try o.binary(.mul, try o.take(pos_f32, try o.own(try mlx.newData(idx00.ptr, &[_]c_int{n_c}, .uint32)), 0), try o.own(try mlx.newData(w00.ptr, &[_]c_int{ n_c, 1 }, .float32)));
        const t01 = try o.binary(.mul, try o.take(pos_f32, try o.own(try mlx.newData(idx01.ptr, &[_]c_int{n_c}, .uint32)), 0), try o.own(try mlx.newData(w01.ptr, &[_]c_int{ n_c, 1 }, .float32)));
        const t10 = try o.binary(.mul, try o.take(pos_f32, try o.own(try mlx.newData(idx10.ptr, &[_]c_int{n_c}, .uint32)), 0), try o.own(try mlx.newData(w10.ptr, &[_]c_int{ n_c, 1 }, .float32)));
        const t11 = try o.binary(.mul, try o.take(pos_f32, try o.own(try mlx.newData(idx11.ptr, &[_]c_int{n_c}, .uint32)), 0), try o.own(try mlx.newData(w11.ptr, &[_]c_int{ n_c, 1 }, .float32)));
        var resampled = try o.cast(try o.binary(.add, try o.binary(.add, t00, t01), try o.binary(.add, t10, t11)), .bfloat16);
        if (self.v.use_cls_token) {
            const cls_pos = try o.slice(pos_table, 0, 0, 1);
            resampled = try o.concat(&.{ cls_pos, resampled }, 0);
        }
        return o.reshape(resampled, &.{ 1, n_c + cls_off, d });
    }

    fn fillAbsPosembGrid(
        gpa: std.mem.Allocator,
        base: u32,
        gh: u32,
        gw: u32,
        idx00: []u32,
        idx01: []u32,
        idx10: []u32,
        idx11: []u32,
        w00: []f32,
        w01: []f32,
        w10: []f32,
        w11: []f32,
    ) !void {
        if (gh == 0 or gw == 0) return;
        const cw0 = try gpa.alloc(u32, gw);
        defer gpa.free(cw0);
        const cw1 = try gpa.alloc(u32, gw);
        defer gpa.free(cw1);
        const cwx = try gpa.alloc(f32, gw);
        defer gpa.free(cwx);
        const cwx0 = try gpa.alloc(f32, gw);
        defer gpa.free(cwx0);

        const scale_h = @as(f64, @floatFromInt(base)) / @as(f64, @floatFromInt(gh));
        const scale_w = @as(f64, @floatFromInt(base)) / @as(f64, @floatFromInt(gw));
        const max_src = @as(f64, @floatFromInt(base - 1));
        for (0..gw) |c| {
            const src_w = std.math.clamp(scale_w * (@as(f64, @floatFromInt(c)) + 0.5) - 0.5, 0.0, max_src);
            const w0_idx: u32 = @intFromFloat(@floor(src_w));
            cw0[c] = w0_idx;
            cw1[c] = @min(w0_idx + 1, base - 1);
            const wx: f32 = @floatCast(src_w - @as(f64, @floatFromInt(w0_idx)));
            cwx[c] = wx;
            cwx0[c] = 1.0 - wx;
        }

        const V8u = @Vector(8, u32);
        const V8f = @Vector(8, f32);
        for (0..gh) |r| {
            const src_h = std.math.clamp(scale_h * (@as(f64, @floatFromInt(r)) + 0.5) - 0.5, 0.0, max_src);
            const h0: u32 = @intFromFloat(@floor(src_h));
            const h1: u32 = @min(h0 + 1, base - 1);
            const wy: f32 = @floatCast(src_h - @as(f64, @floatFromInt(h0)));
            const wy0 = 1.0 - wy;
            const h0b = h0 * base;
            const h1b = h1 * base;
            const h0bv: V8u = @splat(h0b);
            const h1bv: V8u = @splat(h1b);
            const wyv: V8f = @splat(wy);
            const wy0v: V8f = @splat(wy0);
            const row = r * gw;
            var c: usize = 0;
            while (c + 8 <= gw) : (c += 8) {
                const w0v: V8u = cw0[c..][0..8].*;
                const w1v: V8u = cw1[c..][0..8].*;
                const wxv: V8f = cwx[c..][0..8].*;
                const wx0v: V8f = cwx0[c..][0..8].*;
                idx00[row + c ..][0..8].* = h0bv + w0v;
                idx01[row + c ..][0..8].* = h0bv + w1v;
                idx10[row + c ..][0..8].* = h1bv + w0v;
                idx11[row + c ..][0..8].* = h1bv + w1v;
                w00[row + c ..][0..8].* = wy0v * wx0v;
                w01[row + c ..][0..8].* = wy0v * wxv;
                w10[row + c ..][0..8].* = wyv * wx0v;
                w11[row + c ..][0..8].* = wyv * wxv;
            }
            while (c < gw) : (c += 1) {
                const k = row + c;
                idx00[k] = h0b + cw0[c];
                idx01[k] = h0b + cw1[c];
                idx10[k] = h1b + cw0[c];
                idx11[k] = h1b + cw1[c];
                w00[k] = wy0 * cwx0[c];
                w01[k] = wy0 * cwx[c];
                w10[k] = wy * cwx0[c];
                w11[k] = wy * cwx[c];
            }
        }
    }

    fn conv3x3S2P1(
        self: *const Tower,
        o: *Ops,
        x_nhwc: Arr,
        w_lin: Lin,
        bias: Arr,
        b: c_int,
        h_in: c_int,
        w_in: c_int,
        c_in: c_int,
        c_out: c_int,
    ) !Arr {
        const use_gpu = kernels_on and mlx.streamIsGpu(o.s);
        const h_out = @divFloor(h_in + 1, 2);
        const w_out = @divFloor(w_in + 1, 2);
        const cols = if (use_gpu)
            try o.own(try im2col3x3S2P1Gpu(o.s, try o.contiguous(x_nhwc), b, h_in, w_in, c_in))
        else
            try self.im2colRef(o, x_nhwc, b, h_in, w_in, c_in);
        const out = if (w_lin.affine != null)
            try applyLinear(o, cols, w_lin, bias)
        else blk: {
            const w_2d = try o.reshape(w_lin.w, &.{ c_out, c_in * 9 });
            const mm = try o.binary(.mm, cols, try o.transpose(w_2d, &.{ 1, 0 }));
            break :blk try o.binary(.add, mm, bias);
        };
        return o.reshape(out, &.{ b, h_out * w_out, c_out });
    }

    fn im2colRef(self: *const Tower, o: *Ops, x_nhwc: Arr, b: c_int, h_in: c_int, w_in: c_int, c_in: c_int) !Arr {
        const h_out = @divFloor(h_in + 1, 2);
        const w_out = @divFloor(w_in + 1, 2);
        const x4 = try o.reshape(x_nhwc, &.{ b, h_in, w_in, c_in });
        // Zero-pad spatial dims by 1 on each side: [B, H_in + 2, W_in + 2, C].
        const z_h = try o.zeros(&.{ b, 1, w_in, c_in }, .bfloat16);
        const pad_h = try o.concat(&.{ z_h, x4, z_h }, 1);
        const z_w = try o.zeros(&.{ b, h_in + 2, 1, c_in }, .bfloat16);
        const padded = try o.concat(&.{ z_w, pad_h, z_w }, 2);
        const hw_p = (h_in + 2) * (w_in + 2);
        const flat = try o.reshape(padded, &.{ b * hw_p, c_in });

        const rows: usize = @intCast(b * h_out * w_out);
        var tap_cols: [9]Arr = undefined;
        for (0..9) |k| {
            const kh: c_int = @intCast(k / 3);
            const kw: c_int = @intCast(k % 3);
            const idx = try self.gpa.alloc(u32, rows);
            defer self.gpa.free(idx);
            var p: usize = 0;
            for (0..@as(usize, @intCast(b))) |bi| {
                for (0..@as(usize, @intCast(h_out))) |oh| {
                    for (0..@as(usize, @intCast(w_out))) |ow| {
                        const ih = @as(c_int, @intCast(oh)) * 2 + kh;
                        const iw = @as(c_int, @intCast(ow)) * 2 + kw;
                        idx[p] = @intCast(@as(c_int, @intCast(bi)) * hw_p + ih * (w_in + 2) + iw);
                        p += 1;
                    }
                }
            }
            const gathered = try o.take(flat, try o.own(try mlx.newData(idx.ptr, &[_]c_int{@intCast(rows)}, .uint32)), 0);
            tap_cols[k] = try o.reshape(gathered, &.{ @intCast(rows), c_in, 1 });
        }
        return o.reshape(try o.concat(&tap_cols, 2), &.{ @intCast(rows), c_in * 9 });
    }

    fn splitQkvRope2dRef(
        self: *const Tower,
        o: *Ops,
        qkv: Arr,
        b: c_int,
        n_seq: c_int,
        gh: c_int,
        gw: c_int,
        h: c_int,
        hd: c_int,
    ) !struct { q: Arr, k: Arr, v: Arr } {
        const d = h * hd;
        const qkv3 = try o.reshape(qkv, &.{ b, n_seq, 3 * d });
        var q = try o.transpose(try o.reshape(try o.slice(qkv3, 2, 0, d), &.{ b, n_seq, h, hd }), &.{ 0, 2, 1, 3 });
        var k = try o.transpose(try o.reshape(try o.slice(qkv3, 2, d, 2 * d), &.{ b, n_seq, h, hd }), &.{ 0, 2, 1, 3 });
        const v_arr = try o.transpose(try o.reshape(try o.slice(qkv3, 2, 2 * d, 3 * d), &.{ b, n_seq, h, hd }), &.{ 0, 2, 1, 3 });
        if (!self.v.use_rope2d) return .{ .q = q, .k = k, .v = v_arr };

        const quarter: usize = @intCast(@divExact(hd, 4));
        const half_hd: usize = @intCast(@divExact(hd, 2));
        const total = @as(usize, @intCast(n_seq)) * @as(usize, @intCast(hd));
        const cos_host = try self.gpa.alloc(f32, total);
        defer self.gpa.free(cos_host);
        const sin_host = try self.gpa.alloc(f32, total);
        defer self.gpa.free(sin_host);
        @memset(cos_host, 1.0);
        @memset(sin_host, 0.0);
        const cls_off: usize = @intFromBool(self.v.use_cls_token);
        for (0..@as(usize, @intCast(gh))) |r| {
            for (0..@as(usize, @intCast(gw))) |c| {
                const tok = cls_off + r * @as(usize, @intCast(gw)) + c;
                const row_f: f64 = @floatFromInt(r + cls_off);
                const col_f: f64 = @floatFromInt(c + cls_off);
                const base = tok * @as(usize, @intCast(hd));
                for (0..quarter) |j| {
                    const inv = 1.0 / std.math.pow(f64, self.v.rope_theta, @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(half_hd)));
                    const fw = bf16Round(@floatCast(col_f * inv));
                    const fh = bf16Round(@floatCast(row_f * inv));
                    const cw = bf16Round(@cos(fw));
                    const sw = bf16Round(@sin(fw));
                    const ch = bf16Round(@cos(fh));
                    const sh = bf16Round(@sin(fh));
                    cos_host[base + 2 * j] = cw;
                    cos_host[base + 2 * j + 1] = cw;
                    sin_host[base + 2 * j] = sw;
                    sin_host[base + 2 * j + 1] = sw;
                    cos_host[base + half_hd + 2 * j] = ch;
                    cos_host[base + half_hd + 2 * j + 1] = ch;
                    sin_host[base + half_hd + 2 * j] = sh;
                    sin_host[base + half_hd + 2 * j + 1] = sh;
                }
            }
        }
        const cf = try o.cast(try o.own(try mlx.newData(cos_host.ptr, &[_]c_int{ 1, 1, n_seq, hd }, .float32)), .bfloat16);
        const sf = try o.cast(try o.own(try mlx.newData(sin_host.ptr, &[_]c_int{ 1, 1, n_seq, hd }, .float32)), .bfloat16);
        q = try applyInterleavedRopeRef(o, q, cf, sf);
        k = try applyInterleavedRopeRef(o, k, cf, sf);
        return .{ .q = q, .k = k, .v = v_arr };
    }
};

fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    return @bitCast((bits +% 0x7FFF +% lsb) & 0xFFFF_0000);
}

fn applyInterleavedRopeRef(o: *Ops, x: Arr, cf: Arr, sf: Arr) !Arr {
    const s = mlx.getShape(x);
    const pairs = try o.reshape(x, &.{ s[0], s[1], s[2], @divExact(s[3], 2), 2 });
    const x1 = try o.slice(pairs, 4, 0, 1);
    const x2 = try o.slice(pairs, 4, 1, 2);
    const neg_x2 = try o.unary(.negative, x2);
    const rot = try o.reshape(try o.concat(&.{ neg_x2, x1 }, 4), s);
    return o.binary(.add, try o.binary(.mul, x, cf), try o.binary(.mul, rot, sf));
}

fn quickGeluRef(o: *Ops, x: Arr) !Arr {
    const k = try o.scalar(1.702, mlx.mlx_array_dtype(x));
    return o.binary(.mul, x, try o.unary(.sigmoid, try o.binary(.mul, k, x)));
}

fn applyLinear(o: *Ops, x: Arr, lin: Lin, bias: ?Arr) !Arr {
    const prod = if (lin.affine) |q| blk: {
        const out = try o.slot();
        try mlx.check(mlx.mlx_quantized_matmul(
            out,
            x,
            lin.w,
            q.scales,
            q.biases,
            true,
            mlx.mlx_optional_int.some(@intCast(q.group)),
            mlx.mlx_optional_int.some(@intCast(q.bits)),
            "affine",
            o.s,
        ));
        break :blk out.*;
    } else try o.binary(.mm, x, try o.transpose(lin.w, &.{ 1, 0 }));
    return if (bias) |b| o.binary(.add, prod, b) else prod;
}

fn missingWeight(name: []const u8) error{MissingWeight} {
    if (!@import("builtin").is_test) log.err("step5: missing vision tensor {s}\n", .{name});
    return error.MissingWeight;
}

fn getReq(w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !Arr {
    var buf: [160]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return error.Step5VisionName;
    return w.get(name) orelse return missingWeight(name);
}

fn getOpt(w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) ?Arr {
    var buf: [160]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return null;
    return w.get(name);
}

fn loadMatrix(v: step5_config.VisionConfig, w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !Lin {
    var buf: [160]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return error.Step5VisionName;
    const arr = w.get(name) orelse return missingWeight(name);
    const q = v.quant orelse return .{ .w = arr };
    if (!step5_census.isVisionAffine(v, name)) return .{ .w = arr };
    const stem = if (std.mem.endsWith(u8, name, ".weight")) name[0 .. name.len - 7] else name;
    var sbuf: [168]u8 = undefined;
    var bbuf: [168]u8 = undefined;
    const sname = std.fmt.bufPrint(&sbuf, "{s}.scales", .{stem}) catch return error.Step5VisionName;
    const bname = std.fmt.bufPrint(&bbuf, "{s}.biases", .{stem}) catch return error.Step5VisionName;
    const scales = w.get(sname) orelse return missingWeight(sname);
    const biases = w.get(bname) orelse return missingWeight(bname);
    return .{ .w = arr, .affine = .{ .scales = scales, .biases = biases, .bits = q.bits, .group = q.group } };
}

fn putDummyWeight(w: *model_weights.Weights, name: []const u8) !void {
    try w.map.ensureUnusedCapacity(1);
    const key = try w.allocator.dupe(u8, name);
    w.map.putAssumeCapacity(key, mlx.mlx_array_new());
}

fn buildDummyVisionWeights(allocator: std.mem.Allocator, v: step5_config.VisionConfig, include_ls: bool, include_affine: bool) !model_weights.Weights {
    var w = model_weights.Weights.init(allocator);
    errdefer w.deinit();
    const top = [_][]const u8{
        "vision_model.conv1.weight",
        "vision_model.positional_embedding",
        "vision_model.ln_pre.weight",
        "vision_model.ln_pre.bias",
        "vision_model.vit_downsampler1.weight",
        "vision_model.vit_downsampler1.bias",
        "vision_model.vit_downsampler2.weight",
        "vision_model.vit_downsampler2.bias",
        "vit_large_projector.weight",
    };
    for (top) |name| try putDummyWeight(&w, name);
    var buf: [168]u8 = undefined;
    for (0..v.layers) |i| {
        const blk_names = [_][]const u8{
            "ln_1.weight",          "ln_1.bias",
            "attn.in_proj_weight",  "attn.in_proj_bias",
            "attn.out_proj.weight", "attn.out_proj.bias",
            "ln_2.weight",          "ln_2.bias",
            "mlp.c_fc.weight",      "mlp.c_fc.bias",
            "mlp.c_proj.weight",    "mlp.c_proj.bias",
        };
        for (blk_names) |leaf| {
            try putDummyWeight(&w, try std.fmt.bufPrint(&buf, "vision_model.transformer.resblocks.{d}.{s}", .{ i, leaf }));
        }
        if (include_ls) {
            try putDummyWeight(&w, try std.fmt.bufPrint(&buf, "vision_model.transformer.resblocks.{d}.ls_1.gamma", .{i}));
            try putDummyWeight(&w, try std.fmt.bufPrint(&buf, "vision_model.transformer.resblocks.{d}.ls_2.gamma", .{i}));
        }
    }
    if (include_affine) {
        const affine_top = [_][]const u8{
            "vision_model.vit_downsampler1.weight",
            "vision_model.vit_downsampler2.weight",
            "vit_large_projector.weight",
        };
        for (affine_top) |name| {
            if (!step5_census.isVisionAffine(v, name)) continue;
            const stem = if (std.mem.endsWith(u8, name, ".weight")) name[0 .. name.len - 7] else name;
            try putDummyWeight(&w, try std.fmt.bufPrint(&buf, "{s}.scales", .{stem}));
            try putDummyWeight(&w, try std.fmt.bufPrint(&buf, "{s}.biases", .{stem}));
        }
        for (0..v.layers) |i| {
            const leaves = [_][]const u8{ "attn.in_proj_weight", "attn.out_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight" };
            for (leaves) |leaf| {
                var nbuf: [160]u8 = undefined;
                const name = try std.fmt.bufPrint(&nbuf, "vision_model.transformer.resblocks.{d}.{s}", .{ i, leaf });
                if (!step5_census.isVisionAffine(v, name)) continue;
                const stem = if (std.mem.endsWith(u8, name, ".weight")) name[0 .. name.len - 7] else name;
                try putDummyWeight(&w, try std.fmt.bufPrint(&buf, "{s}.scales", .{stem}));
                try putDummyWeight(&w, try std.fmt.bufPrint(&buf, "{s}.biases", .{stem}));
            }
        }
    }
    return w;
}

test "step5 vision: rowsOf and cropGrid cover release and tiny geometries" {
    const testing = std.testing;
    try testing.expectEqual(@as(u32, 36), cropGrid(52));
    try testing.expectEqual(@as(u32, 4), cropGrid(8));
    try testing.expectEqual(@as(u32, 2), cropGrid(2));
    try testing.expectEqual(@as(usize, 169), Tower.rowsOf(52, 52));
    try testing.expectEqual(@as(usize, 81), Tower.rowsOf(36, 36));
    try testing.expectEqual(@as(usize, 4), Tower.rowsOf(8, 8));
    try testing.expectEqual(@as(usize, 1), Tower.rowsOf(4, 4));
}

test "step5 vision: Tower.init refuses missing affine scales/biases and required LayerScale gammas" {
    const testing = std.testing;
    const a = testing.allocator;
    const base_v: step5_config.VisionConfig = .{
        .image_size = 16,
        .patch_size = 4,
        .width = 32,
        .layers = 1,
        .heads = 2,
        .mlp_inter = 64,
        .ls_init_value = 0.1,
        .out_hidden = 32,
    };

    // 1. Complete BF16 weights with LayerScale load cleanly.
    {
        var w = try buildDummyVisionWeights(a, base_v, true, false);
        defer w.deinit();
        var t = try Tower.init(a, base_v, &w);
        defer t.deinit();
        try testing.expect(t.blocks[0].ls1_gamma != null);
        try testing.expect(t.blocks[0].ls2_gamma != null);
        try testing.expect(t.blocks[0].in_proj.affine == null);
    }

    // 2. Missing ls_1.gamma or ls_2.gamma is refused when ls_init_value > 0, allowed when ls_init_value == 0.
    for ([_][]const u8{
        "vision_model.transformer.resblocks.0.ls_1.gamma",
        "vision_model.transformer.resblocks.0.ls_2.gamma",
    }) |drop_key| {
        var w = try buildDummyVisionWeights(a, base_v, true, false);
        defer w.deinit();
        w.drop(drop_key);
        try testing.expectError(error.MissingWeight, Tower.init(a, base_v, &w));
    }
    {
        var no_ls = base_v;
        no_ls.ls_init_value = 0.0;
        var w = try buildDummyVisionWeights(a, no_ls, false, false);
        defer w.deinit();
        var t = try Tower.init(a, no_ls, &w);
        defer t.deinit();
        try testing.expect(t.blocks[0].ls1_gamma == null);
        try testing.expect(t.blocks[0].ls2_gamma == null);
    }

    // 3. Affine vision_quant requires .scales and .biases on every census.isVisionAffine matrix.
    var qv = base_v;
    qv.quant = .{ .bits = 8, .group = 32 };
    {
        var w = try buildDummyVisionWeights(a, qv, true, true);
        defer w.deinit();
        var t = try Tower.init(a, qv, &w);
        defer t.deinit();
        try testing.expect(t.blocks[0].in_proj.affine != null);
        try testing.expect(t.blocks[0].out_proj.affine != null);
        try testing.expect(t.blocks[0].c_fc.affine != null);
        try testing.expect(t.blocks[0].c_proj.affine != null);
        try testing.expect(t.down1_w.affine != null);
        try testing.expect(t.down2_w.affine != null);
        try testing.expect(t.proj.affine != null);
    }
    for ([_][]const u8{
        "vision_model.transformer.resblocks.0.attn.in_proj_weight.scales",
        "vision_model.transformer.resblocks.0.attn.in_proj_weight.biases",
        "vision_model.transformer.resblocks.0.mlp.c_fc.scales",
        "vision_model.vit_downsampler1.biases",
        "vit_large_projector.scales",
    }) |drop_key| {
        var w = try buildDummyVisionWeights(a, qv, true, true);
        defer w.deinit();
        w.drop(drop_key);
        try testing.expectError(error.MissingWeight, Tower.init(a, qv, &w));
    }

    // 4. A kept-BF16 matrix (input dim not divisible by visionGroup) stays dense under vision_quant.
    var kept_v = qv;
    kept_v.mlp_inter = 48; // 48 % 32 != 0 -> c_proj.weight is NOT affine per census.isVisionAffine.
    {
        try testing.expect(!step5_census.isVisionAffine(kept_v, "vision_model.transformer.resblocks.0.mlp.c_proj.weight"));
        try testing.expect(step5_census.isVisionAffine(kept_v, "vision_model.transformer.resblocks.0.mlp.c_fc.weight"));
        var w = try buildDummyVisionWeights(a, kept_v, true, true);
        defer w.deinit();
        var t = try Tower.init(a, kept_v, &w);
        defer t.deinit();
        try testing.expect(t.blocks[0].c_proj.affine == null);
        try testing.expect(t.blocks[0].c_fc.affine != null);
    }
}

test "step5 vision: fillAbsPosembGrid SIMD matches scalar bit-for-bit across empty, sub-vector, exact, and odd widths" {
    const testing = std.testing;
    const a = testing.allocator;
    const scalar = struct {
        fn run(base: u32, gh: u32, gw: u32, idx00: []u32, idx01: []u32, idx10: []u32, idx11: []u32, w00: []f32, w01: []f32, w10: []f32, w11: []f32) void {
            if (gh == 0 or gw == 0) return;
            const scale_h = @as(f64, @floatFromInt(base)) / @as(f64, @floatFromInt(gh));
            const scale_w = @as(f64, @floatFromInt(base)) / @as(f64, @floatFromInt(gw));
            const max_src = @as(f64, @floatFromInt(base - 1));
            for (0..gh) |r| {
                const src_h = std.math.clamp(scale_h * (@as(f64, @floatFromInt(r)) + 0.5) - 0.5, 0.0, max_src);
                const h0: u32 = @intFromFloat(@floor(src_h));
                const h1: u32 = @min(h0 + 1, base - 1);
                const wy: f32 = @floatCast(src_h - @as(f64, @floatFromInt(h0)));
                const wy0 = 1.0 - wy;
                for (0..gw) |c| {
                    const src_w = std.math.clamp(scale_w * (@as(f64, @floatFromInt(c)) + 0.5) - 0.5, 0.0, max_src);
                    const w0_idx: u32 = @intFromFloat(@floor(src_w));
                    const w1_idx: u32 = @min(w0_idx + 1, base - 1);
                    const wx: f32 = @floatCast(src_w - @as(f64, @floatFromInt(w0_idx)));
                    const wx0 = 1.0 - wx;
                    const k = r * gw + c;
                    idx00[k] = h0 * base + w0_idx;
                    idx01[k] = h0 * base + w1_idx;
                    idx10[k] = h1 * base + w0_idx;
                    idx11[k] = h1 * base + w1_idx;
                    w00[k] = wy0 * wx0;
                    w01[k] = wy0 * wx;
                    w10[k] = wy * wx0;
                    w11[k] = wy * wx;
                }
            }
        }
    }.run;

    const Case = struct { base: u32, gh: u32, gw: u32 };
    const cases = [_]Case{
        .{ .base = 16, .gh = 0, .gw = 8 },
        .{ .base = 16, .gh = 1, .gw = 1 },
        .{ .base = 16, .gh = 3, .gw = 7 }, // sub-vector gw
        .{ .base = 16, .gh = 8, .gw = 8 }, // exact 8
        .{ .base = 36, .gh = 11, .gw = 17 }, // 2x8 + 1 tail
        .{ .base = 36, .gh = 24, .gw = 31 }, // 3x8 + 7 tail
    };
    for (cases) |c| {
        const n = @as(usize, c.gh) * c.gw;
        var wi: [4][]u32 = undefined;
        var ww: [4][]f32 = undefined;
        var gi: [4][]u32 = undefined;
        var gw_arr: [4][]f32 = undefined;
        inline for (0..4) |k| {
            wi[k] = try a.alloc(u32, n);
            ww[k] = try a.alloc(f32, n);
            gi[k] = try a.alloc(u32, n);
            gw_arr[k] = try a.alloc(f32, n);
        }
        defer inline for (0..4) |k| {
            a.free(wi[k]);
            a.free(ww[k]);
            a.free(gi[k]);
            a.free(gw_arr[k]);
        };
        scalar(c.base, c.gh, c.gw, wi[0], wi[1], wi[2], wi[3], ww[0], ww[1], ww[2], ww[3]);
        try Tower.fillAbsPosembGrid(a, c.base, c.gh, c.gw, gi[0], gi[1], gi[2], gi[3], gw_arr[0], gw_arr[1], gw_arr[2], gw_arr[3]);
        inline for (0..4) |k| {
            try testing.expectEqualSlices(u32, wi[k], gi[k]);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ww[k]), std.mem.sliceAsBytes(gw_arr[k]));
        }
    }
}
