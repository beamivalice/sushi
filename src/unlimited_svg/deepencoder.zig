//! Native MLX implementation of `baidu/Unlimited-SVG` DeepEncoder:
//!   SAM ViT-B (12L, 768d, 12h, window=14 + global blocks {2,5,8,11} with decomposed 2D rel_pos)
//!   -> neck (Conv1x1 -> LN2d -> Conv3x3 -> LN2d -> net_2 s=2 -> net_3 s=2 -> 32x32x1024)
//!   -> CLIP-L (24L, 1024d, 16h, quick_gelu, consuming SAM 32x32 features directly as patch_embeds)
//!   -> concat [CLIP[:, 1:], SAM_flat] (1024 x 2048)
//!   -> linear projector (2048 -> 1280) + per-row image_newline + trailing view_seperator
//!   = [1, 1057, 1280] BF16 visual embeddings.
//!
//! Key invariants (locked in unlimited-svg-design.md):
//! - Checkpoint stores 1024-scale positional embeddings (`sam_pos_embed [1,64,64,768]`,
//!   global `rel_pos_h/w [127,64]`, `clip_pos_embed [257,1024]`). We upsample ONCE at model
//!   load in FP32 (`64->128` bicubic antialias, `127->255` linear, `16->32` bicubic antialias)
//!   and pre-index `Rh/Rw` into `[G, G, 64]` tables -> zero runtime interpolation.
//! - SAM global blocks `{2,5,8,11}` have `128x128 = 16,384` tokens; materializing the full
//!   `[1, 12, 16384, 16384]` bias costs 6.0 GiB BF16. We Q-tile SDPA (`Q_ROWS = 4` -> `Q_TILE = 512`,
//!   192 MiB transient bias slice) and `mlx.eval` each tile + block boundary.
const std = @import("std");
const mlx = @import("../mlx.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const vision_common = @import("../vision_common.zig");
const cfg_mod = @import("unlimited_svg_config.zig");

const Arr = mlx.mlx_array;
const nil = Arr{ .ctx = null };

fn freeArr(a: *Arr) void {
    if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
        a.* = nil;
    }
}

fn retainWeight(weights: *const model_weights.Weights, key: []const u8) !Arr {
    const src = weights.get(key) orelse return error.MissingVisionWeights;
    return Ops.share(src);
}

/// Zero-copy transposed view of a contiguous `[out, in]` weight matrix (`[in, out]`, stride-1 along `in`).
fn retainLinearT(weights: *const model_weights.Weights, key: []const u8, s: mlx.mlx_stream) !Arr {
    const src = weights.get(key) orelse return error.MissingVisionWeights;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_transpose_axes(&out, src, &[_]c_int{ 1, 0 }, 2, s));
    return out;
}

// Compiled fused GELU & QuickGELU for SAM (12L) and CLIP-L (24L) MLPs.
var exact_gelu_compiled: ?mlx.mlx_closure = null;
var quick_gelu_compiled: ?mlx.mlx_closure = null;

fn exactGeluBody(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    if (mlx.mlx_vector_array_get(&x, input, 0) != 0) return -1;
    const s = mlx.gpuStream();
    const dt = mlx.mlx_array_dtype(x);
    const inv_s2_f = mlx.newFloat(0.7071067811865475) catch return -1;
    defer _ = mlx.mlx_array_free(inv_s2_f);
    const half_f = mlx.newFloat(0.5) catch return -1;
    defer _ = mlx.mlx_array_free(half_f);
    const one_f = mlx.newFloat(1.0) catch return -1;
    defer _ = mlx.mlx_array_free(one_f);
    var inv_s2 = mlx.mlx_array_new();
    var half = mlx.mlx_array_new();
    var one = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inv_s2);
    defer _ = mlx.mlx_array_free(half);
    defer _ = mlx.mlx_array_free(one);
    if (mlx.mlx_astype(&inv_s2, inv_s2_f, dt, s) != 0) return -1;
    if (mlx.mlx_astype(&half, half_f, dt, s) != 0) return -1;
    if (mlx.mlx_astype(&one, one_f, dt, s) != 0) return -1;
    var scaled = mlx.mlx_array_new();
    var e = mlx.mlx_array_new();
    var ep1 = mlx.mlx_array_new();
    var gate = mlx.mlx_array_new();
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    defer _ = mlx.mlx_array_free(e);
    defer _ = mlx.mlx_array_free(ep1);
    defer _ = mlx.mlx_array_free(gate);
    defer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_multiply(&scaled, x, inv_s2, s) != 0) return -1;
    if (mlx.mlx_erf(&e, scaled, s) != 0) return -1;
    if (mlx.mlx_add(&ep1, one, e, s) != 0) return -1;
    if (mlx.mlx_multiply(&gate, half, ep1, s) != 0) return -1;
    if (mlx.mlx_multiply(&out, x, gate, s) != 0) return -1;
    res.* = mlx.mlx_vector_array_new_data(&[_]Arr{out}, 1);
    return 0;
}

fn quickGeluBody(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    if (mlx.mlx_vector_array_get(&x, input, 0) != 0) return -1;
    const s = mlx.gpuStream();
    const dt = mlx.mlx_array_dtype(x);
    const c_f = mlx.newFloat(1.702) catch return -1;
    defer _ = mlx.mlx_array_free(c_f);
    var c = mlx.mlx_array_new();
    var cx = mlx.mlx_array_new();
    var sig = mlx.mlx_array_new();
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    defer _ = mlx.mlx_array_free(cx);
    defer _ = mlx.mlx_array_free(sig);
    defer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_astype(&c, c_f, dt, s) != 0) return -1;
    if (mlx.mlx_multiply(&cx, c, x, s) != 0) return -1;
    if (mlx.mlx_sigmoid(&sig, cx, s) != 0) return -1;
    if (mlx.mlx_multiply(&out, x, sig, s) != 0) return -1;
    res.* = mlx.mlx_vector_array_new_data(&[_]Arr{out}, 1);
    return 0;
}

/// Converts PyTorch OIHW Conv2d weight `[out_c, in_c, kH, kW]` to MLX OHWI `[out_c, kH, kW, in_c]`.
fn retainConvOhwi(weights: *const model_weights.Weights, key: []const u8, s: mlx.mlx_stream) !Arr {
    const src = weights.get(key) orelse return error.MissingVisionWeights;
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_transpose_axes(&out, src, &[_]c_int{ 0, 2, 3, 1 }, 4, s));
    var cont = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cont);
    try mlx.check(mlx.mlx_contiguous(&cont, out, false, s));
    try mlx.check(mlx.mlx_array_eval(cont));
    return cont;
}

/// Copies an MLX array (any float dtype) to a host f32 slice (caller frees).
fn copyToHostF32(allocator: std.mem.Allocator, arr: Arr, s: mlx.mlx_stream) ![]f32 {
    var f32_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32_arr);
    try mlx.check(mlx.mlx_astype(&f32_arr, arr, .float32, s));
    var cont = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cont);
    try mlx.check(mlx.mlx_contiguous(&cont, f32_arr, false, s));
    try mlx.check(mlx.mlx_array_eval(cont));
    const n = mlx.mlx_array_size(cont);
    const src = mlx.mlx_array_data_float32(cont) orelse return error.UnreadableWeight;
    const out = try allocator.alloc(f32, n);
    @memcpy(out, src[0..n]);
    return out;
}

/// Separable FP32 bicubic antialias (`align_corners=False`, Keys `a=-0.5`) matching PyTorch's
/// `F.interpolate(..., size=(dst_g, dst_g), mode='bicubic', antialias=True, align_corners=False)`.
/// Input/output layout: `[src_g, src_g, C]` -> `[dst_g, dst_g, C]`.
fn resampleBicubic2dF32(
    allocator: std.mem.Allocator,
    src: []const f32,
    src_g: usize,
    dst_g: usize,
    chans: usize,
) ![]f32 {
    if (src_g == dst_g) return try allocator.dupe(f32, src);
    const mat = try allocator.alloc(f32, dst_g * src_g);
    defer allocator.free(mat);
    try vision_common.resampleWeightMatrix(allocator, mat, src_g, dst_g, .bicubic);

    // Horizontal pass: [src_g, src_g, C] -> [src_g, dst_g, C]
    const tmp = try allocator.alloc(f32, src_g * dst_g * chans);
    defer allocator.free(tmp);
    @memset(tmp, 0);
    for (0..src_g) |y| {
        for (0..dst_g) |dx| {
            const wrow = mat[dx * src_g ..][0..src_g];
            const dst_px = tmp[(y * dst_g + dx) * chans ..][0..chans];
            for (0..src_g) |sx| {
                const w = wrow[sx];
                if (w == 0) continue;
                const src_px = src[(y * src_g + sx) * chans ..][0..chans];
                for (0..chans) |c| dst_px[c] += w * src_px[c];
            }
        }
    }

    // Vertical pass: [src_g, dst_g, C] -> [dst_g, dst_g, C]
    const out = try allocator.alloc(f32, dst_g * dst_g * chans);
    errdefer allocator.free(out);
    @memset(out, 0);
    for (0..dst_g) |dy| {
        const wrow = mat[dy * src_g ..][0..src_g];
        for (0..src_g) |sy| {
            const w = wrow[sy];
            if (w == 0) continue;
            for (0..dst_g) |dx| {
                const src_px = tmp[(sy * dst_g + dx) * chans ..][0..chans];
                const dst_px = out[(dy * dst_g + dx) * chans ..][0..chans];
                for (0..chans) |c| dst_px[c] += w * src_px[c];
            }
        }
    }
    return out;
}

/// 1D linear interpolation (`align_corners=False`) matching PyTorch's
/// `F.interpolate(x, size=dst_len, mode='linear')`. Layout: `[src_len, C]` -> `[dst_len, C]`.
fn resampleLinear1dF32(
    allocator: std.mem.Allocator,
    src: []const f32,
    src_len: usize,
    dst_len: usize,
    chans: usize,
) ![]f32 {
    if (src_len == dst_len) return try allocator.dupe(f32, src);
    const out = try allocator.alloc(f32, dst_len * chans);
    errdefer allocator.free(out);
    const scale = @as(f64, @floatFromInt(src_len)) / @as(f64, @floatFromInt(dst_len));
    for (0..dst_len) |i| {
        var pos = (@as(f64, @floatFromInt(i)) + 0.5) * scale - 0.5;
        if (pos < 0.0) pos = 0.0;
        const max_pos: f64 = @floatFromInt(src_len - 1);
        if (pos > max_pos) pos = max_pos;
        const idx0: usize = @intFromFloat(@floor(pos));
        const idx1: usize = @min(idx0 + 1, src_len - 1);
        const t: f32 = @floatCast(pos - @as(f64, @floatFromInt(idx0)));
        const one_m_t: f32 = 1.0 - t;
        const p0 = src[idx0 * chans ..][0..chans];
        const p1 = src[idx1 * chans ..][0..chans];
        const dst_px = out[i * chans ..][0..chans];
        for (0..chans) |c| dst_px[c] = one_m_t * p0[c] + t * p1[c];
    }
    return out;
}

/// Uploads host f32 buffer as BF16 MLX array of `shape`.
fn uploadBf16(data: []const f32, shape: []const c_int, s: mlx.mlx_stream) !Arr {
    const f32_arr = try mlx.newData(data.ptr, shape, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var bf = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&bf, f32_arr, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(bf));
    return bf;
}

/// Builds pre-indexed transposed `R_T` of shape `[G, head_dim, G]` BF16 from raw `rel_pos [L, head_dim]`,
/// upsampling `L -> 2*G - 1` via linear interpolation if needed.
/// `R_T[q, c, k] = rel_pos_resized[(q - k) + (G - 1), c]`.
fn buildRelPosTransposed(
    allocator: std.mem.Allocator,
    raw_arr: Arr,
    grid_g: usize,
    head_dim: usize,
    s: mlx.mlx_stream,
) !Arr {
    const raw_shape = mlx.getShape(raw_arr);
    const src_len: usize = @intCast(raw_shape[0]);
    const dst_len: usize = 2 * grid_g - 1;
    const raw_f32 = try copyToHostF32(allocator, raw_arr, s);
    defer allocator.free(raw_f32);
    const resized = try resampleLinear1dF32(allocator, raw_f32, src_len, dst_len, head_dim);
    defer allocator.free(resized);

    // Pre-index into `[G, head_dim, G]` so runtime matmul is `r_q @ R_T` with zero gather/transpose!
    const table = try allocator.alloc(f32, grid_g * head_dim * grid_g);
    defer allocator.free(table);
    for (0..grid_g) |q| {
        for (0..grid_g) |k| {
            const rel_idx: usize = q + (grid_g - 1) - k;
            const vec = resized[rel_idx * head_dim ..][0..head_dim];
            for (0..head_dim) |c| {
                table[(q * head_dim + c) * grid_g + k] = vec[c];
            }
        }
    }
    const g_i: c_int = @intCast(grid_g);
    const d_i: c_int = @intCast(head_dim);
    return uploadBf16(table, &[_]c_int{ g_i, d_i, g_i }, s);
}

const SamBlockWeights = struct {
    norm1_w: Arr = nil,
    norm1_b: Arr = nil,
    qkv_w: Arr = nil, // transposed [768, 2304]
    qkv_b: Arr = nil, // [2304]
    proj_w: Arr = nil, // transposed [768, 768]
    proj_b: Arr = nil, // [768]
    /// Pre-indexed transposed relative position tables `[G, 64, G]` BF16 (`G=14` windowed, `G=128` global).
    rh_t: Arr = nil,
    rw_t: Arr = nil,
    norm2_w: Arr = nil,
    norm2_b: Arr = nil,
    lin1_w: Arr = nil, // transposed [768, 3072]
    lin1_b: Arr = nil, // [3072]
    lin2_w: Arr = nil, // transposed [3072, 768]
    lin2_b: Arr = nil, // [768]
    is_global: bool = false,

    fn deinit(self: *SamBlockWeights) void {
        freeArr(&self.norm1_w);
        freeArr(&self.norm1_b);
        freeArr(&self.qkv_w);
        freeArr(&self.qkv_b);
        freeArr(&self.proj_w);
        freeArr(&self.proj_b);
        freeArr(&self.rh_t);
        freeArr(&self.rw_t);
        freeArr(&self.norm2_w);
        freeArr(&self.norm2_b);
        freeArr(&self.lin1_w);
        freeArr(&self.lin1_b);
        freeArr(&self.lin2_w);
        freeArr(&self.lin2_b);
    }
};

const ClipBlockWeights = struct {
    ln1_w: Arr = nil,
    ln1_b: Arr = nil,
    qkv_w: Arr = nil, // transposed [1024, 3072]
    qkv_b: Arr = nil, // [3072]
    out_w: Arr = nil, // transposed [1024, 1024]
    out_b: Arr = nil, // [1024]
    ln2_w: Arr = nil,
    ln2_b: Arr = nil,
    fc1_w: Arr = nil, // transposed [1024, 4096]
    fc1_b: Arr = nil, // [4096]
    fc2_w: Arr = nil, // transposed [4096, 1024]
    fc2_b: Arr = nil, // [1024]

    fn deinit(self: *ClipBlockWeights) void {
        freeArr(&self.ln1_w);
        freeArr(&self.ln1_b);
        freeArr(&self.qkv_w);
        freeArr(&self.qkv_b);
        freeArr(&self.out_w);
        freeArr(&self.out_b);
        freeArr(&self.ln2_w);
        freeArr(&self.ln2_b);
        freeArr(&self.fc1_w);
        freeArr(&self.fc1_b);
        freeArr(&self.fc2_w);
        freeArr(&self.fc2_b);
    }
};

pub const DeepEncoder = struct {
    allocator: std.mem.Allocator,
    cfg: cfg_mod.Config,
    s: mlx.mlx_stream,

    // SAM ViT-B
    sam_patch_w: Arr = nil, // OHWI [768, 16, 16, 3]
    sam_patch_b: Arr = nil, // [768]
    sam_pos_embed: Arr = nil, // upsampled [1, 128, 128, 768] BF16
    sam_blocks: []SamBlockWeights = &.{},
    neck0_w: Arr = nil, // OHWI [256, 1, 1, 768]
    neck1_w: Arr = nil, // [256]
    neck1_b: Arr = nil, // [256]
    neck2_w: Arr = nil, // OHWI [256, 3, 3, 256]
    neck3_w: Arr = nil, // [256]
    neck3_b: Arr = nil, // [256]
    net2_w: Arr = nil, // OHWI [512, 3, 3, 256]
    net3_w: Arr = nil, // OHWI [1024, 3, 3, 512]

    // CLIP-L
    clip_class_emb: Arr = nil, // [1, 1, 1024]
    clip_pos_embed: Arr = nil, // upsampled [1, 1025, 1024] BF16
    clip_pre_ln_w: Arr = nil,
    clip_pre_ln_b: Arr = nil,
    clip_blocks: []ClipBlockWeights = &.{},

    // Projector + layout tokens
    proj_w: Arr = nil, // transposed [2048, 1280]
    proj_b: Arr = nil, // [1280]
    image_newline: Arr = nil, // [1, 1, 1280]
    view_seperator: Arr = nil, // [1, 1280]

    /// Global SAM SDPA query row tile size (`16` rows * `128` cols = `2048` queries -> 768 MiB BF16 bias,
    /// only 8 NAX-accelerated SDPA tiles per global block!).
    pub const GLOBAL_Q_ROWS: usize = 16;

    pub fn init(allocator: std.mem.Allocator, cfg: cfg_mod.Config, weights: *const model_weights.Weights, s: mlx.mlx_stream) !DeepEncoder {
        var self = DeepEncoder{
            .allocator = allocator,
            .cfg = cfg,
            .s = s,
        };
        errdefer self.deinit();

        const sam_grid: usize = cfg.samGrid(); // 128
        const feat_grid: usize = cfg.featGrid(); // 32
        const sam_head_dim: usize = cfg.sam_embed_dim / cfg.sam_num_heads; // 64
        var key_buf: [160]u8 = undefined;

        // 1. SAM patch_embed + load-time upsampled pos_embed [1, 64, 64, 768] -> [1, 128, 128, 768]
        self.sam_patch_w = try retainConvOhwi(weights, "model.sam_model.patch_embed.proj.weight", s);
        self.sam_patch_b = try retainWeight(weights, "model.sam_model.patch_embed.proj.bias");
        {
            const raw_pos = weights.get("model.sam_model.pos_embed") orelse return error.MissingVisionWeights;
            const sh = mlx.getShape(raw_pos);
            const src_g: usize = @intCast(sh[1]);
            const dim: usize = @intCast(sh[3]);
            const raw_f32 = try copyToHostF32(allocator, raw_pos, s);
            defer allocator.free(raw_f32);
            const up = try resampleBicubic2dF32(allocator, raw_f32, src_g, sam_grid, dim);
            defer allocator.free(up);
            self.sam_pos_embed = try uploadBf16(up, &[_]c_int{ 1, @intCast(sam_grid), @intCast(sam_grid), @intCast(dim) }, s);
        }

        // 2. SAM blocks
        self.sam_blocks = try allocator.alloc(SamBlockWeights, cfg.sam_depth);
        @memset(self.sam_blocks, .{});
        for (0..cfg.sam_depth) |i| {
            const b = &self.sam_blocks[i];
            b.is_global = cfg.isSamGlobal(@intCast(i));
            b.norm1_w = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.norm1.weight", .{i}) catch unreachable);
            b.norm1_b = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.norm1.bias", .{i}) catch unreachable);
            b.qkv_w = try retainLinearT(weights, std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.attn.qkv.weight", .{i}) catch unreachable, s);
            b.qkv_b = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.attn.qkv.bias", .{i}) catch unreachable);
            b.proj_w = try retainLinearT(weights, std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.attn.proj.weight", .{i}) catch unreachable, s);
            b.proj_b = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.attn.proj.bias", .{i}) catch unreachable);
            const rel_g: usize = if (b.is_global) sam_grid else cfg.sam_window_size;
            const raw_rh = weights.get(std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.attn.rel_pos_h", .{i}) catch unreachable) orelse return error.MissingVisionWeights;
            const raw_rw = weights.get(std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.attn.rel_pos_w", .{i}) catch unreachable) orelse return error.MissingVisionWeights;
            b.rh_t = try buildRelPosTransposed(allocator, raw_rh, rel_g, sam_head_dim, s);
            b.rw_t = try buildRelPosTransposed(allocator, raw_rw, rel_g, sam_head_dim, s);
            b.norm2_w = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.norm2.weight", .{i}) catch unreachable);
            b.norm2_b = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.norm2.bias", .{i}) catch unreachable);
            b.lin1_w = try retainLinearT(weights, std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.mlp.lin1.weight", .{i}) catch unreachable, s);
            b.lin1_b = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.mlp.lin1.bias", .{i}) catch unreachable);
            b.lin2_w = try retainLinearT(weights, std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.mlp.lin2.weight", .{i}) catch unreachable, s);
            b.lin2_b = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.sam_model.blocks.{d}.mlp.lin2.bias", .{i}) catch unreachable);
        }

        // 3. SAM neck + stride-2 downsamplers
        self.neck0_w = try retainConvOhwi(weights, "model.sam_model.neck.0.weight", s);
        self.neck1_w = try retainWeight(weights, "model.sam_model.neck.1.weight");
        self.neck1_b = try retainWeight(weights, "model.sam_model.neck.1.bias");
        self.neck2_w = try retainConvOhwi(weights, "model.sam_model.neck.2.weight", s);
        self.neck3_w = try retainWeight(weights, "model.sam_model.neck.3.weight");
        self.neck3_b = try retainWeight(weights, "model.sam_model.neck.3.bias");
        self.net2_w = try retainConvOhwi(weights, "model.sam_model.net_2.weight", s);
        self.net3_w = try retainConvOhwi(weights, "model.sam_model.net_3.weight", s);

        // 4. CLIP-L embeddings + load-time upsampled pos_embed [257, 1024] -> [1, 1025, 1024]
        {
            const ce = weights.get("model.vision_model.embeddings.class_embedding") orelse return error.MissingVisionWeights;
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_reshape(&out, ce, &[_]c_int{ 1, 1, @intCast(cfg.clip_embed_dim) }, 3, s));
            try mlx.check(mlx.mlx_array_eval(out));
            self.clip_class_emb = out;
        }
        {
            const raw_pos = weights.get("model.vision_model.embeddings.position_embedding.weight") orelse return error.MissingVisionWeights;
            const dim: usize = cfg.clip_embed_dim;
            const raw_f32 = try copyToHostF32(allocator, raw_pos, s);
            defer allocator.free(raw_f32);
            const src_g: usize = cfg.clip_pretrain_grid; // 16
            if (raw_f32.len != (src_g * src_g + 1) * dim) return error.InvalidVisionPosEmbed;
            const up_grid = try resampleBicubic2dF32(allocator, raw_f32[dim..], src_g, feat_grid, dim);
            defer allocator.free(up_grid);
            const combined = try allocator.alloc(f32, (feat_grid * feat_grid + 1) * dim);
            defer allocator.free(combined);
            @memcpy(combined[0..dim], raw_f32[0..dim]);
            @memcpy(combined[dim..], up_grid);
            self.clip_pos_embed = try uploadBf16(combined, &[_]c_int{ 1, @intCast(feat_grid * feat_grid + 1), @intCast(dim) }, s);
        }
        self.clip_pre_ln_w = try retainWeight(weights, "model.vision_model.pre_layrnorm.weight");
        self.clip_pre_ln_b = try retainWeight(weights, "model.vision_model.pre_layrnorm.bias");

        // 5. CLIP-L transformer layers
        self.clip_blocks = try allocator.alloc(ClipBlockWeights, cfg.clip_depth);
        @memset(self.clip_blocks, .{});
        for (0..cfg.clip_depth) |i| {
            const b = &self.clip_blocks[i];
            b.ln1_w = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.vision_model.transformer.layers.{d}.layer_norm1.weight", .{i}) catch unreachable);
            b.ln1_b = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.vision_model.transformer.layers.{d}.layer_norm1.bias", .{i}) catch unreachable);
            b.qkv_w = try retainLinearT(weights, std.fmt.bufPrint(&key_buf, "model.vision_model.transformer.layers.{d}.self_attn.qkv_proj.weight", .{i}) catch unreachable, s);
            b.qkv_b = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.vision_model.transformer.layers.{d}.self_attn.qkv_proj.bias", .{i}) catch unreachable);
            b.out_w = try retainLinearT(weights, std.fmt.bufPrint(&key_buf, "model.vision_model.transformer.layers.{d}.self_attn.out_proj.weight", .{i}) catch unreachable, s);
            b.out_b = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.vision_model.transformer.layers.{d}.self_attn.out_proj.bias", .{i}) catch unreachable);
            b.ln2_w = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.vision_model.transformer.layers.{d}.layer_norm2.weight", .{i}) catch unreachable);
            b.ln2_b = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.vision_model.transformer.layers.{d}.layer_norm2.bias", .{i}) catch unreachable);
            b.fc1_w = try retainLinearT(weights, std.fmt.bufPrint(&key_buf, "model.vision_model.transformer.layers.{d}.mlp.fc1.weight", .{i}) catch unreachable, s);
            b.fc1_b = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.vision_model.transformer.layers.{d}.mlp.fc1.bias", .{i}) catch unreachable);
            b.fc2_w = try retainLinearT(weights, std.fmt.bufPrint(&key_buf, "model.vision_model.transformer.layers.{d}.mlp.fc2.weight", .{i}) catch unreachable, s);
            b.fc2_b = try retainWeight(weights, std.fmt.bufPrint(&key_buf, "model.vision_model.transformer.layers.{d}.mlp.fc2.bias", .{i}) catch unreachable);
        }

        // 6. Linear projector + 2D newline/separator embeddings
        self.proj_w = try retainLinearT(weights, "model.projector.layers.weight", s);
        self.proj_b = try retainWeight(weights, "model.projector.layers.bias");
        {
            const nl = weights.get("model.image_newline") orelse return error.MissingVisionWeights;
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_reshape(&out, nl, &[_]c_int{ 1, 1, @intCast(cfg.hidden_size) }, 3, s));
            try mlx.check(mlx.mlx_array_eval(out));
            self.image_newline = out;
        }
        {
            const vs = weights.get("model.view_seperator") orelse return error.MissingVisionWeights;
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_reshape(&out, vs, &[_]c_int{ 1, @intCast(cfg.hidden_size) }, 2, s));
            try mlx.check(mlx.mlx_array_eval(out));
            self.view_seperator = out;
        }

        return self;
    }

    pub fn deinit(self: *DeepEncoder) void {
        freeArr(&self.sam_patch_w);
        freeArr(&self.sam_patch_b);
        freeArr(&self.sam_pos_embed);
        for (self.sam_blocks) |*b| b.deinit();
        if (self.sam_blocks.len > 0) self.allocator.free(self.sam_blocks);
        self.sam_blocks = &.{};
        freeArr(&self.neck0_w);
        freeArr(&self.neck1_w);
        freeArr(&self.neck1_b);
        freeArr(&self.neck2_w);
        freeArr(&self.neck3_w);
        freeArr(&self.neck3_b);
        freeArr(&self.net2_w);
        freeArr(&self.net3_w);
        freeArr(&self.clip_class_emb);
        freeArr(&self.clip_pos_embed);
        freeArr(&self.clip_pre_ln_w);
        freeArr(&self.clip_pre_ln_b);
        for (self.clip_blocks) |*b| b.deinit();
        if (self.clip_blocks.len > 0) self.allocator.free(self.clip_blocks);
        self.clip_blocks = &.{};
        freeArr(&self.proj_w);
        freeArr(&self.proj_b);
        freeArr(&self.image_newline);
        freeArr(&self.view_seperator);
    }

    fn linearBias(o: *Ops, x: Arr, wt: Arr, b: Arr) !Arr {
        return o.binary(.add, try o.binary(.mm, x, wt), b);
    }

    fn exactGelu(o: *Ops, x: Arr) !Arr {
        if (mlx.streamIsGpu(o.s)) {
            if (exact_gelu_compiled == null) {
                const raw = mlx.mlx_closure_new_func_payload(&exactGeluBody, null, null);
                defer _ = mlx.mlx_closure_free(raw);
                var comp = mlx.mlx_closure{ .ctx = null };
                if (mlx.mlx_compile(&comp, raw, true) == 0 and comp.ctx != null) exact_gelu_compiled = comp;
            }
            if (exact_gelu_compiled) |c| {
                const iv = mlx.mlx_vector_array_new_data(&[_]Arr{x}, 1);
                defer _ = mlx.mlx_vector_array_free(iv);
                var ov = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(ov);
                if (mlx.mlx_closure_apply(&ov, c, iv) == 0) {
                    var out = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
                    return o.own(out);
                }
            }
        }
        const dt = mlx.mlx_array_dtype(x);
        const inv_sqrt2 = try o.scalar(0.7071067811865475, dt);
        const half = try o.scalar(0.5, dt);
        const one = try o.scalar(1.0, dt);
        const scaled = try o.binary(.mul, x, inv_sqrt2);
        const erf_out = try o.slot();
        try mlx.check(mlx.mlx_erf(erf_out, scaled, o.s));
        const gate = try o.binary(.mul, half, try o.binary(.add, one, erf_out.*));
        return o.binary(.mul, x, gate);
    }

    fn quickGelu(o: *Ops, x: Arr) !Arr {
        if (mlx.streamIsGpu(o.s)) {
            if (quick_gelu_compiled == null) {
                const raw = mlx.mlx_closure_new_func_payload(&quickGeluBody, null, null);
                defer _ = mlx.mlx_closure_free(raw);
                var comp = mlx.mlx_closure{ .ctx = null };
                if (mlx.mlx_compile(&comp, raw, true) == 0 and comp.ctx != null) quick_gelu_compiled = comp;
            }
            if (quick_gelu_compiled) |c| {
                const iv = mlx.mlx_vector_array_new_data(&[_]Arr{x}, 1);
                defer _ = mlx.mlx_vector_array_free(iv);
                var ov = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(ov);
                if (mlx.mlx_closure_apply(&ov, c, iv) == 0) {
                    var out = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
                    return o.own(out);
                }
            }
        }
        const dt = mlx.mlx_array_dtype(x);
        const c = try o.scalar(1.702, dt);
        return o.binary(.mul, x, try o.unary(.sigmoid, try o.binary(.mul, c, x)));
    }

    fn conv2dOp(o: *Ops, x: Arr, w_ohwi: Arr, stride: c_int, pad: c_int) !Arr {
        const out = try o.slot();
        try mlx.check(mlx.mlx_conv2d(out, x, w_ohwi, stride, stride, pad, pad, 1, 1, 1, o.s));
        return out.*;
    }

    fn sdpaOp(o: *Ops, q: Arr, k: Arr, v: Arr, scale: f32, bias: ?Arr) !Arr {
        const out = try o.slot();
        if (bias) |b| {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(out, q, k, v, scale, "array", b, nil, false, o.s));
        } else {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(out, q, k, v, scale, "", nil, nil, false, o.s));
        }
        return out.*;
    }

    /// Runs one SAM block (window-14 or Q-tiled global) on MLX NAX SDPA, pipelining without unnecessary syncs.
    fn runSamBlock(self: *const DeepEncoder, x_in: Arr, blk: *const SamBlockWeights, sync_boundary: bool) !Arr {
        const g: c_int = @intCast(self.cfg.samGrid()); // 128
        const dim: c_int = @intCast(self.cfg.sam_embed_dim); // 768
        const heads: c_int = @intCast(self.cfg.sam_num_heads); // 12
        const hd: c_int = @divExact(dim, heads); // 64
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        if (!blk.is_global) {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const h_norm = try o.layerNorm(x_in, blk.norm1_w, blk.norm1_b, 1e-6);
            const ws: c_int = @intCast(self.cfg.sam_window_size); // 14
            const pad_hw: c_int = @mod(ws - @mod(g, ws), ws); // 12
            const gp: c_int = g + pad_hw; // 140
            const nw_side: c_int = @divExact(gp, ws); // 10
            const n_win: c_int = nw_side * nw_side; // 100
            const w_tok: c_int = ws * ws; // 196

            const padded = if (pad_hw > 0) pad_blk: {
                const zero = try o.scalar(0.0, .bfloat16);
                const axes = [_]c_int{ 1, 2 };
                const lo = [_]c_int{ 0, 0 };
                const hi = [_]c_int{ pad_hw, pad_hw };
                const p = try o.slot();
                try mlx.check(mlx.mlx_pad(p, h_norm, &axes, 2, &lo, 2, &hi, 2, zero, "constant", o.s));
                break :pad_blk p.*;
            } else h_norm;
            const part = try o.reshape(
                try o.transpose(
                    try o.reshape(padded, &.{ nw_side, ws, nw_side, ws, dim }),
                    &.{ 0, 2, 1, 3, 4 },
                ),
                &.{ n_win, w_tok, dim },
            );

            const qkv = try linearBias(&o, part, blk.qkv_w, blk.qkv_b);
            const q = try o.transpose(try o.reshape(try o.slice(qkv, 2, 0, dim), &.{ n_win, w_tok, heads, hd }), &.{ 0, 2, 1, 3 });
            const k = try o.transpose(try o.reshape(try o.slice(qkv, 2, dim, 2 * dim), &.{ n_win, w_tok, heads, hd }), &.{ 0, 2, 1, 3 });
            const v = try o.transpose(try o.reshape(try o.slice(qkv, 2, 2 * dim, 3 * dim), &.{ n_win, w_tok, heads, hd }), &.{ 0, 2, 1, 3 });

            const bh: c_int = n_win * heads;
            const r_q = try o.reshape(q, &.{ bh, ws, ws, hd });
            const rq_h = try o.reshape(try o.transpose(r_q, &.{ 1, 0, 2, 3 }), &.{ ws, bh * ws, hd });
            const rel_h_mm = try o.reshape(try o.binary(.mm, rq_h, blk.rh_t), &.{ ws, bh, ws, ws });
            const rel_h = try o.reshape(try o.transpose(rel_h_mm, &.{ 1, 0, 2, 3 }), &.{ n_win, heads, w_tok, ws, 1 });
            const rq_w = try o.reshape(try o.transpose(r_q, &.{ 2, 0, 1, 3 }), &.{ ws, bh * ws, hd });
            const rel_w_mm = try o.reshape(try o.binary(.mm, rq_w, blk.rw_t), &.{ ws, bh, ws, ws });
            const rel_w = try o.reshape(try o.transpose(rel_w_mm, &.{ 1, 2, 0, 3 }), &.{ n_win, heads, w_tok, 1, ws });
            const bias = try o.reshape(try o.binary(.add, rel_h, rel_w), &.{ n_win, heads, w_tok, w_tok });

            const attn_raw = try sdpaOp(&o, q, k, v, scale, bias);
            const attn_cat = try o.reshape(try o.transpose(attn_raw, &.{ 0, 2, 1, 3 }), &.{ n_win, ws, ws, dim });
            const attn_proj = try linearBias(&o, attn_cat, blk.proj_w, blk.proj_b);

            const unpart = try o.reshape(
                try o.transpose(try o.reshape(attn_proj, &.{ nw_side, nw_side, ws, ws, dim }), &.{ 0, 2, 1, 3, 4 }),
                &.{ 1, gp, gp, dim },
            );
            const unpad = if (pad_hw > 0) try o.slice(try o.slice(unpart, 1, 0, g), 2, 0, g) else unpart;

            const h1 = try o.binary(.add, x_in, unpad);
            const h2 = try o.layerNorm(h1, blk.norm2_w, blk.norm2_b, 1e-6);
            const mlp_mid = try exactGelu(&o, try linearBias(&o, h2, blk.lin1_w, blk.lin1_b));
            const mlp_out = try linearBias(&o, mlp_mid, blk.lin2_w, blk.lin2_b);
            const res = try o.result(try o.binary(.add, h1, mlp_out));
            errdefer _ = mlx.mlx_array_free(res);
            if (sync_boundary) try mlx.check(mlx.mlx_array_eval(res));
            return res;
        }

        // Global block (`i in {2, 5, 8, 11}`): Q-tiled NAX SDPA (`GLOBAL_Q_ROWS = 8`, 16 tiles)
        // with precomputed full `rel_h` & `rel_w` (96 MiB total) and async GPU pipelining!
        const n_tok: c_int = g * g; // 16384
        var q_all: Arr = nil;
        var k_all: Arr = nil;
        var v_all: Arr = nil;
        var rel_h_all: Arr = nil;
        var rel_w_all: Arr = nil;
        defer freeArr(&q_all);
        defer freeArr(&k_all);
        defer freeArr(&v_all);
        defer freeArr(&rel_h_all);
        defer freeArr(&rel_w_all);
        {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const h_norm = try o.layerNorm(x_in, blk.norm1_w, blk.norm1_b, 1e-6);
            const qkv = try linearBias(&o, try o.reshape(h_norm, &.{ 1, n_tok, dim }), blk.qkv_w, blk.qkv_b);
            const q = try o.transpose(try o.reshape(try o.slice(qkv, 2, 0, dim), &.{ 1, n_tok, heads, hd }), &.{ 0, 2, 1, 3 });
            const k = try o.transpose(try o.reshape(try o.slice(qkv, 2, dim, 2 * dim), &.{ 1, n_tok, heads, hd }), &.{ 0, 2, 1, 3 });
            const v = try o.transpose(try o.reshape(try o.slice(qkv, 2, 2 * dim, 3 * dim), &.{ 1, n_tok, heads, hd }), &.{ 0, 2, 1, 3 });
            const r_q = try o.reshape(q, &.{ heads, g, g, hd });
            const rq_h = try o.reshape(try o.transpose(r_q, &.{ 1, 0, 2, 3 }), &.{ g, heads * g, hd });
            const rel_h_mm = try o.reshape(try o.binary(.mm, rq_h, blk.rh_t), &.{ g, heads, g, g });
            const rh = try o.reshape(try o.transpose(rel_h_mm, &.{ 1, 0, 2, 3 }), &.{ 1, heads, n_tok, g });
            const rq_w = try o.reshape(try o.transpose(r_q, &.{ 2, 0, 1, 3 }), &.{ g, heads * g, hd });
            const rel_w_mm = try o.reshape(try o.binary(.mm, rq_w, blk.rw_t), &.{ g, heads, g, g });
            const rw = try o.reshape(try o.transpose(rel_w_mm, &.{ 1, 2, 0, 3 }), &.{ 1, heads, n_tok, g });
            q_all = try o.result(q);
            k_all = try o.result(k);
            v_all = try o.result(v);
            rel_h_all = try o.result(rh);
            rel_w_all = try o.result(rw);
            const ev = mlx.mlx_vector_array_new_data(&[_]Arr{ q_all, k_all, v_all, rel_h_all, rel_w_all }, 5);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_async_eval(ev));
        }

        const q_rows_max: usize = GLOBAL_Q_ROWS;
        const g_u: usize = @intCast(g);
        const n_chunks = (g_u + q_rows_max - 1) / q_rows_max;
        const tiles = try self.allocator.alloc(Arr, n_chunks);
        @memset(tiles, nil);
        defer {
            for (tiles) |*t| freeArr(t);
            self.allocator.free(tiles);
        }

        var row0: usize = 0;
        var ci: usize = 0;
        while (row0 < g_u) : ({
            row0 += q_rows_max;
            ci += 1;
        }) {
            const rows_here: c_int = @intCast(@min(q_rows_max, g_u - row0));
            const tok0: c_int = @intCast(row0 * g_u);
            const tok_len: c_int = rows_here * g;
            var o: Ops = .{ .s = self.s };
            defer o.deinit();

            const q_tile = try o.slice(q_all, 2, tok0, tok0 + tok_len);
            const rh_tile = try o.reshape(try o.slice(rel_h_all, 2, tok0, tok0 + tok_len), &.{ 1, heads, tok_len, g, 1 });
            const rw_tile = try o.reshape(try o.slice(rel_w_all, 2, tok0, tok0 + tok_len), &.{ 1, heads, tok_len, 1, g });
            const bias_tile = try o.reshape(try o.binary(.add, rh_tile, rw_tile), &.{ 1, heads, tok_len, n_tok });
            const out_tile = try o.result(try sdpaOp(&o, q_tile, k_all, v_all, scale, bias_tile));
            errdefer _ = mlx.mlx_array_free(out_tile);
            // Async-eval each tile (and sync every 2nd tile to cap transient bias memory at <= 768 MiB
            // while keeping the Metal command queue continuously saturated with zero GPU idle bubbles!).
            if ((ci & 1) == 1 or ci + 1 == n_chunks) {
                try mlx.check(mlx.mlx_array_eval(out_tile));
            } else {
                const ev = mlx.mlx_vector_array_new_data(&[_]Arr{out_tile}, 1);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_async_eval(ev));
            }
            tiles[ci] = out_tile;
        }

        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const attn_full = try o.concat(tiles, 2);
        const attn_hw = try o.reshape(try o.transpose(attn_full, &.{ 0, 2, 1, 3 }), &.{ 1, g, g, dim });
        const attn_proj = try linearBias(&o, attn_hw, blk.proj_w, blk.proj_b);
        const h1 = try o.binary(.add, x_in, attn_proj);
        const h2 = try o.layerNorm(h1, blk.norm2_w, blk.norm2_b, 1e-6);
        const mlp_mid = try exactGelu(&o, try linearBias(&o, h2, blk.lin1_w, blk.lin1_b));
        const mlp_out = try linearBias(&o, mlp_mid, blk.lin2_w, blk.lin2_b);
        const res = try o.result(try o.binary(.add, h1, mlp_out));
        errdefer _ = mlx.mlx_array_free(res);
        try mlx.check(mlx.mlx_array_eval(res));
        return res;
    }

    /// Runs full DeepEncoder on NHWC float32 or bfloat16 image `[1, 2048, 2048, 3]` (normalized to `[-1, 1]`)
    /// and returns owned `[1, 1057, 1280]` BF16 visual embeddings.
    pub fn encode(self: *const DeepEncoder, image_nhwc: Arr) !Arr {
        const out_pair = try self.encodeDetailed(image_nhwc, false);
        return out_pair.vision_embeds;
    }

    pub const DetailedOut = struct {
        sam_out: Arr = nil,
        clip_out: Arr = nil,
        vision_embeds: Arr = nil,

        pub fn deinit(self: *DetailedOut) void {
            freeArr(&self.sam_out);
            freeArr(&self.clip_out);
            freeArr(&self.vision_embeds);
        }
    };

    /// Same as `encode`, optionally returning intermediate `sam_out` (`[1, 32, 32, 1024]`) and `clip_out` (`[1, 1025, 1024]`)
    /// for Phase 0/1 parity verification tests.
    pub fn encodeDetailed(self: *const DeepEncoder, image_nhwc: Arr, keep_intermediates: bool) !DetailedOut {
        var res: DetailedOut = .{};
        errdefer res.deinit();

        // 1. SAM patch_embed + pos_embed
        var x: Arr = blk: {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const img_bf = try o.cast(image_nhwc, .bfloat16);
            const pe = try o.binary(.add, try conv2dOp(&o, img_bf, self.sam_patch_w, @intCast(self.cfg.sam_patch_size), 0), self.sam_patch_b);
            const out = try o.result(try o.binary(.add, pe, self.sam_pos_embed));
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            break :blk out;
        };
        defer freeArr(&x);

        // 2. SAM 12 blocks (sync only at global block boundaries to maximize Metal pipelining)
        for (self.sam_blocks, 0..) |*blk, bi| {
            const next = try self.runSamBlock(x, blk, blk.is_global or bi + 1 == self.sam_blocks.len);
            freeArr(&x);
            x = next;
        }

        // 3. SAM neck + net_2 + net_3 -> [1, 32, 32, 1024]
        var sam_feat: Arr = blk: {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const n0 = try conv2dOp(&o, x, self.neck0_w, 1, 0);
            const n1 = try o.layerNorm(n0, self.neck1_w, self.neck1_b, 1e-6);
            const n2 = try conv2dOp(&o, n1, self.neck2_w, 1, 1);
            const n3 = try o.layerNorm(n2, self.neck3_w, self.neck3_b, 1e-6);
            const d2 = try conv2dOp(&o, n3, self.net2_w, 2, 1);
            const d3 = try conv2dOp(&o, d2, self.net3_w, 2, 1);
            const out = try o.result(d3);
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            break :blk out;
        };
        defer freeArr(&sam_feat);
        freeArr(&x);

        // 4. CLIP-L: embed + pre_layrnorm + 24 transformer blocks
        const feat_g: c_int = @intCast(self.cfg.featGrid()); // 32
        const n_feat: c_int = feat_g * feat_g; // 1024
        const clip_dim: c_int = @intCast(self.cfg.clip_embed_dim); // 1024
        const clip_heads: c_int = @intCast(self.cfg.clip_num_heads); // 16
        const clip_hd: c_int = @divExact(clip_dim, clip_heads); // 64
        const clip_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(clip_hd)));

        var h_clip: Arr = blk: {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const sam_flat = try o.reshape(sam_feat, &.{ 1, n_feat, clip_dim });
            const with_cls = try o.concat(&.{ self.clip_class_emb, sam_flat }, 1);
            const emb = try o.binary(.add, with_cls, self.clip_pos_embed);
            const out = try o.result(try o.layerNorm(emb, self.clip_pre_ln_w, self.clip_pre_ln_b, 1e-5));
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            break :blk out;
        };
        defer freeArr(&h_clip);

        const seq_clip: c_int = n_feat + 1; // 1025
        for (self.clip_blocks, 0..) |*blk, li| {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const ln1 = try o.layerNorm(h_clip, blk.ln1_w, blk.ln1_b, 1e-5);
            const qkv = try linearBias(&o, ln1, blk.qkv_w, blk.qkv_b);
            const q = try o.transpose(try o.reshape(try o.slice(qkv, 2, 0, clip_dim), &.{ 1, seq_clip, clip_heads, clip_hd }), &.{ 0, 2, 1, 3 });
            const k = try o.transpose(try o.reshape(try o.slice(qkv, 2, clip_dim, 2 * clip_dim), &.{ 1, seq_clip, clip_heads, clip_hd }), &.{ 0, 2, 1, 3 });
            const v = try o.transpose(try o.reshape(try o.slice(qkv, 2, 2 * clip_dim, 3 * clip_dim), &.{ 1, seq_clip, clip_heads, clip_hd }), &.{ 0, 2, 1, 3 });
            const attn = try sdpaOp(&o, q, k, v, clip_scale, null);
            const attn_flat = try o.reshape(try o.transpose(attn, &.{ 0, 2, 1, 3 }), &.{ 1, seq_clip, clip_dim });
            const h1 = try o.binary(.add, h_clip, try linearBias(&o, attn_flat, blk.out_w, blk.out_b));
            const ln2 = try o.layerNorm(h1, blk.ln2_w, blk.ln2_b, 1e-5);
            const mlp_mid = try quickGelu(&o, try linearBias(&o, ln2, blk.fc1_w, blk.fc1_b));
            const mlp_out = try linearBias(&o, mlp_mid, blk.fc2_w, blk.fc2_b);
            const next = try o.result(try o.binary(.add, h1, mlp_out));
            errdefer _ = mlx.mlx_array_free(next);
            // Eval every 4 CLIP blocks to keep graph depth bounded with minimal sync overhead.
            if ((li & 3) == 3 or li + 1 == self.clip_blocks.len) {
                try mlx.check(mlx.mlx_array_eval(next));
            }
            freeArr(&h_clip);
            h_clip = next;
        }

        // 5. Fusion + Projector + 2D newline & view separator -> [1, 1057, 1280] BF16
        const hidden: c_int = @intCast(self.cfg.hidden_size);
        const vis_out: Arr = blk: {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const clip_patches = try o.slice(h_clip, 1, 1, seq_clip); // [1, 1024, 1024]
            const sam_flat = try o.reshape(sam_feat, &.{ 1, n_feat, clip_dim }); // [1, 1024, 1024]
            const cat = try o.concat(&.{ clip_patches, sam_flat }, 2); // [1, 1024, 2048]
            const proj = try linearBias(&o, cat, self.proj_w, self.proj_b); // [1, 1024, 1280]
            const grid = try o.reshape(proj, &.{ feat_g, feat_g, hidden });
            const nl = try o.broadcast(self.image_newline, &.{ feat_g, 1, hidden });
            const with_nl = try o.reshape(try o.concat(&.{ grid, nl }, 1), &.{ feat_g * (feat_g + 1), hidden });
            const with_sep = try o.concat(&.{ with_nl, self.view_seperator }, 0); // [1057, 1280]
            const out = try o.result(try o.reshape(with_sep, &.{ 1, feat_g * (feat_g + 1) + 1, hidden }));
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            break :blk out;
        };

        res.vision_embeds = vis_out;
        if (keep_intermediates) {
            res.sam_out = sam_feat;
            sam_feat = nil;
            res.clip_out = h_clip;
            h_clip = nil;
        }
        return res;
    }
};
