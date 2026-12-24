//! Shared opaque handles, forward hooks (Wave 2B vision inputs_embeds & Wave 2C DFlash-2 taps),
//! and KV layout constants for Muse-Glimmer-1.5.
const std = @import("std");
const api = @import("../tensor/api.zig");
const kv_quant = @import("../kv_quant_config.zig");
const ModelConfig = @import("../model.zig").ModelConfig;
const unit_call = @import("../unit_call.zig");
const g_cfg = @import("glimmer_config.zig");

pub const Arr = api.Arr;

pub const ModelOpaque = opaque {};
pub const TowerOpaque = opaque {};
pub const DFlash2StateOpaque = opaque {};

pub const max_layers: usize = 128;
pub const max_swa_layers: usize = 96;
pub const max_full_layers: usize = 64;
pub const max_batch: usize = 64;
pub const max_group_rows: usize = 4096;
pub const max_tap_layers: usize = 8;

pub const dflash2_max_block: usize = 16;
pub const dflash2_max_drafts: usize = dflash2_max_block - 1;
pub const dflash2_max_rows: u8 = @intCast(dflash2_max_block);

/// Compact host-safe topological speculative tree descriptor (`len <= dflash2_max_block = 16`).
/// Node 0 is always the anchor token `t1` (`parent[0] = 0`, `depth[0] = 0`, `anc_mask[0] = 1`).
/// Every draft node `i in 1..len-1` satisfies `parent[i] < i`, `depth[i] = depth[parent[i]] + 1`,
/// and `anc_mask[i] = anc_mask[parent[i]] | (1 << i)`.
pub const TreeMeta = struct {
    len: u8 = 0,
    parent: [dflash2_max_block]u8 = @splat(0),
    depth: [dflash2_max_block]u8 = @splat(0),
    anc_mask: [dflash2_max_block]u16 = @splat(0),

    pub fn linear(len: usize) TreeMeta {
        var t: TreeMeta = .{ .len = @intCast(@min(len, dflash2_max_block)) };
        for (0..t.len) |i| {
            t.parent[i] = if (i == 0) 0 else @intCast(i - 1);
            t.depth[i] = @intCast(i);
            t.anc_mask[i] = @intCast((@as(u32, 1) << @intCast(i + 1)) - 1);
        }
        return t;
    }

    pub fn isActive(self: TreeMeta) bool {
        return self.len >= 2;
    }

    pub fn isLinear(self: TreeMeta) bool {
        if (self.len <= 1) return true;
        for (1..self.len) |i| {
            if (self.parent[i] != @as(u8, @intCast(i - 1))) return false;
        }
        return true;
    }

    /// Truncates the tree to its first `new_len` nodes (valid because `parent[i] < i`).
    pub fn truncated(self: TreeMeta, new_len: usize) TreeMeta {
        var out = self;
        out.len = @intCast(@min(new_len, self.len));
        return out;
    }

    /// Validates topological invariants (`len in 1..16`, root 0, `parent[i] < i`, consistent `depth` and `anc_mask`).
    pub fn validate(self: TreeMeta) !void {
        if (self.len == 0 or self.len > dflash2_max_block) return error.InvalidGlimmerTree;
        if (self.parent[0] != 0 or self.depth[0] != 0 or self.anc_mask[0] != 1) return error.InvalidGlimmerTree;
        for (1..self.len) |i| {
            const p = self.parent[i];
            if (p >= i) return error.InvalidGlimmerTree;
            if (self.depth[i] != self.depth[p] + 1) return error.InvalidGlimmerTree;
            const want_mask: u16 = self.anc_mask[p] | (@as(u16, 1) << @intCast(i));
            if (self.anc_mask[i] != want_mask) return error.InvalidGlimmerTree;
        }
    }
};

/// Pure-host block draft result passed between `glimmer_forward.o` and `drafter_round.Rounds`.
pub const Draft = struct {
    allocator: std.mem.Allocator,
    ids: []u32,
    conf: []f32,
    logits: []f32 = &.{},
    tree: TreeMeta = .{},

    pub fn deinit(self: *Draft) void {
        self.allocator.free(self.ids);
        self.allocator.free(self.conf);
        self.allocator.free(self.logits);
    }
};

// ── Pure-Host Vision Geometry & Billing Helpers (shared by `glimmer.o` & `glimmer_forward.o`) ──

pub const vision_hidden_size: u32 = 1536;
pub const vision_num_heads: u32 = 16;
pub const vision_head_dim: u32 = 96;
pub const vision_intermediate_size: u32 = 8960;
pub const vision_num_layers: u32 = 50;
pub const vision_max_layers: usize = 64;
pub const vision_patch_size: u32 = 14;
pub const vision_patch_temporal: u32 = 2;
pub const vision_patch_features: u32 = vision_patch_temporal * 3 * vision_patch_size * vision_patch_size; // 1176
pub const vision_pos_emb_side: u32 = 32;
pub const vision_window_patches: u32 = 32;
pub const vision_merge_size: u32 = 2;
pub const vision_video_compression_ratio: u32 = 4;
pub const vision_max_video_compression_ratio: u32 = 16;
pub const vision_video_pool_factor: u32 = 2;
pub const vision_out_hidden_size: u32 = vision_hidden_size * vision_merge_size * vision_merge_size; // 6144
pub const vision_projector_hidden_size: u32 = 4096;
pub const vision_text_hidden_size: u32 = 6656;
pub const vision_layer_norm_eps: f32 = 1.0e-5;
pub const vision_perception_norm_eps: f32 = 1.0e-5;
pub const vision_rope_theta: f64 = 10000.0;
pub const vision_max_image_tokens: u32 = 4096;
pub const vision_max_video_frame_tokens: u32 = 256;
pub const vision_max_patches_per_chunk: usize = 16384;
pub const vision_mlp_row_stripe: usize = 4096;

pub const VisionConfig = struct {
    num_layers: u32 = vision_num_layers,
    hidden_size: u32 = vision_hidden_size,
    num_heads: u32 = vision_num_heads,
    intermediate_size: u32 = vision_intermediate_size,
    patch_size: u32 = vision_patch_size,
    patch_temporal: u32 = vision_patch_temporal,
    pos_emb_side: u32 = vision_pos_emb_side,
    merge_size: u32 = vision_merge_size,
    video_compression_ratio: u32 = vision_video_compression_ratio,
    out_hidden_size: u32 = vision_out_hidden_size,
    projector_hidden_size: u32 = vision_projector_hidden_size,
    text_hidden_size: u32 = vision_text_hidden_size,
    layer_norm_eps: f32 = vision_layer_norm_eps,
    perception_norm_eps: f32 = vision_perception_norm_eps,
    rope_theta: f64 = vision_rope_theta,
    use_ij_pos_encoding: bool = true,

    pub fn validated(self: VisionConfig) !VisionConfig {
        if (self.num_layers == 0 or self.num_layers > vision_max_layers) return error.InvalidVisionConfig;
        if (self.hidden_size != vision_hidden_size or self.num_heads != vision_num_heads) return error.InvalidVisionConfig;
        if (self.intermediate_size == 0 or self.intermediate_size % 32 != 0) return error.InvalidVisionConfig;
        if (self.patch_size != vision_patch_size or self.patch_temporal != vision_patch_temporal) return error.InvalidVisionConfig;
        if (self.pos_emb_side == 0 or self.merge_size != vision_merge_size) return error.InvalidVisionConfig;
        if (self.out_hidden_size != self.hidden_size * self.merge_size * self.merge_size) return error.InvalidVisionConfig;
        if (self.projector_hidden_size == 0 or self.projector_hidden_size % 32 != 0) return error.InvalidVisionConfig;
        if (self.text_hidden_size == 0 or self.text_hidden_size % 32 != 0) return error.InvalidVisionConfig;
        const pf = try self.videoPoolFactor();
        if (pf == 0) return error.InvalidVisionConfig;
        if (!(self.layer_norm_eps > 0) or !(self.perception_norm_eps > 0) or !(self.rope_theta > 0)) {
            return error.InvalidVisionConfig;
        }
        return self;
    }

    pub fn videoPoolFactor(self: VisionConfig) !u32 {
        if (self.video_compression_ratio == 0 or self.video_compression_ratio > vision_max_video_compression_ratio) {
            return error.InvalidVisionConfig;
        }
        const pf = std.math.sqrt(self.video_compression_ratio);
        if (pf * pf != self.video_compression_ratio) return error.InvalidVisionConfig;
        return pf;
    }

    pub fn isFullAttentionLayer(self: VisionConfig, layer_idx: u32) bool {
        return (layer_idx + 1) % 4 == 0 or layer_idx + 1 == self.num_layers;
    }

    pub fn windowPatches(self: VisionConfig) u32 {
        return self.pos_emb_side;
    }
};

pub fn imageRowsOf(grid_h: u32, grid_w: u32) !usize {
    if (grid_h == 0 or grid_w == 0 or grid_h % vision_merge_size != 0 or grid_w % vision_merge_size != 0) {
        return error.InvalidImageGrid;
    }
    const patches: u64 = @as(u64, grid_h) * grid_w;
    const rows_out = patches / (vision_merge_size * vision_merge_size);
    if (rows_out == 0 or rows_out > vision_max_image_tokens) return error.InvalidImageGrid;
    return @intCast(rows_out);
}

pub fn videoRowsOf(grid_t: u32, grid_h: u32, grid_w: u32, pool_factor: u32) !usize {
    if (grid_t == 0 or grid_h == 0 or grid_w == 0 or pool_factor == 0) return error.InvalidVideoGrid;
    if (@as(u64, pool_factor) * pool_factor > vision_max_video_compression_ratio) return error.InvalidVideoGrid;
    const step = vision_merge_size * pool_factor;
    if (grid_h % step != 0 or grid_w % step != 0) return error.InvalidVideoGrid;
    const patches_per_group: u64 = @as(u64, grid_h) * grid_w;
    if (patches_per_group > vision_max_patches_per_chunk) return error.InvalidVideoGrid;
    const per_group: u64 = @as(u64, grid_h / step) * @as(u64, grid_w / step);
    if (per_group == 0 or per_group > vision_max_video_frame_tokens) return error.InvalidVideoGrid;
    return @intCast(@as(u64, grid_t) * per_group);
}

pub fn visionScratchBytes(n_patches: u64, text_hidden: u32) u64 {
    if (n_patches == 0) return 0;
    const n: u64 = @min(n_patches, @as(u64, vision_max_patches_per_chunk));
    const h_bytes: u64 = n * vision_hidden_size * 2;
    const pre_peak: u64 = n * vision_patch_features * 2 + 2 * h_bytes + n * 36 + (2 << 20);
    const attn_peak: u64 = 6 * h_bytes + 2 * n * @as(u64, vision_head_dim / 2) * 4 + (2 << 20);
    const stripe: u64 = @min(n, @as(u64, vision_mlp_row_stripe));
    const mlp_base: u64 = if (n > vision_mlp_row_stripe)
        3 * h_bytes + stripe * vision_hidden_size * 2
    else
        2 * h_bytes;
    const mlp_peak: u64 = mlp_base + 2 * stripe * vision_intermediate_size * 2 + (4 << 20);
    const n_out: u64 = @max(@as(u64, 1), n / (vision_merge_size * vision_merge_size));
    const tail_pool_peak: u64 = 2 * h_bytes + n_out * @as(u64, vision_out_hidden_size) * 2 + (4 << 20);
    const tail_proj_peak: u64 = n_out * (@as(u64, vision_projector_hidden_size) + 2 * @as(u64, text_hidden)) * 2 + (4 << 20);
    return @max(@max(pre_peak, attn_peak), @max(mlp_peak, @max(tail_pool_peak, tail_proj_peak)));
}

/// Pure-host DFlash-2 drafter billing & config metadata (5 SWA-2048 layers, 8 KV heads, D=128, BF16 -> 40.31 MiB ring).
pub const DFlash2Meta = struct {
    enabled: bool = false,
    num_layers: u32 = 5,
    num_kv_heads: u32 = 8,
    head_dim: u32 = 128,
    sliding_window: u32 = 2048,
    block_size: u32 = 16,
    elem_bytes: u8 = 2,
    weight_bytes: u64 = 0,

    pub fn ringCapacity(self: DFlash2Meta) u64 {
        return if (self.sliding_window > 0) @as(u64, self.sliding_window) +| @as(u64, self.block_size) else 4096;
    }

    /// Exact static D97 KV ring bytes per request (BF16: `5 * 2 * 8 * 2064 * 128 * 2 = 42,270,720 B = 40.3125 MiB`).
    pub fn kvRingBytes(self: DFlash2Meta) u64 {
        if (!self.enabled) return 0;
        const eb: u64 = if (self.elem_bytes >= 4) 4 else 2;
        return @as(u64, self.num_layers) *| 2 *| @as(u64, self.num_kv_heads) *|
            self.ringCapacity() *| @as(u64, self.head_dim) *| eb;
    }
};

/// Global NoPE KV storage format (39 SWA layers always stay BF16 in fixed ring buffers).
pub const GlobalKvMode = enum(u8) {
    /// BF16 lossless teacher mode (`--kv-quant 16` / `off`): 1024 B/tok/layer at H_kv=2, D=128.
    bf16 = 0,
    /// Symmetric INT8 gs=16 (`--kv-quant 8`, default): 576 B/tok/layer -> 7,488 B/tok across 13 global layers.
    sym_i8_gs16 = 1,
    /// Affine 4-bit gs=64 (`--kv-quant 4`): 288 B/tok/layer -> 3,744 B/tok across 13 global layers.
    kv4_affine = 2,

    pub fn fromConfig(kv: kv_quant.KVQuantConfig) ?GlobalKvMode {
        return switch (kv.scheme) {
            .off => .bf16,
            .sym_i8 => if (kv.bits == 8 and kv.group_size == 16) .sym_i8_gs16 else null,
            .affine => if (kv.bits == 4 and kv.group_size == 64) .kv4_affine else null,
        };
    }

    pub fn ofModelConfig(mc: *const ModelConfig) ?GlobalKvMode {
        if (g_cfg.Config.ofPtr(mc)) |c| {
            if (c.kv_quant) |kv| return fromConfig(kv);
        }
        if (mc.overrides.kv_quant) |kv| return fromConfig(kv);
        return .sym_i8_gs16;
    }

    pub fn fromBits(kv_bits: u64) GlobalKvMode {
        return switch (kv_bits) {
            0, 16 => .bf16,
            4 => .kv4_affine,
            else => .sym_i8_gs16,
        };
    }

    pub fn toKvBits(self: GlobalKvMode) u64 {
        return switch (self) {
            .bf16 => 16,
            .sym_i8_gs16 => 8,
            .kv4_affine => 4,
        };
    }

    /// Bytes per token for ONE KV head (both K and V) at `head_dim` (128).
    /// - bf16:        2 * 128 * 2 = 512 B/head -> 1024 B/tok at H_kv=2
    /// - sym_i8_gs16: 2 * (128 + 8*2) = 288 B/head -> 576 B/tok at H_kv=2 (7,488 B/tok for 13 layers)
    /// - kv4_affine:  2 * (64 + 2*4) = 144 B/head -> 288 B/tok at H_kv=2 (3,744 B/tok for 13 layers)
    pub fn bytesPerKvHead(self: GlobalKvMode, head_dim: u32) u32 {
        return switch (self) {
            .bf16 => 2 * head_dim * 2,
            .sym_i8_gs16 => 2 * (head_dim + (head_dim / 16) * 2),
            .kv4_affine => 2 * ((head_dim / 2) + (head_dim / 64) * 4),
        };
    }

    pub fn rowBytes(self: GlobalKvMode, n_kv_heads: u32, head_dim: u32) u32 {
        return n_kv_heads * self.bytesPerKvHead(head_dim);
    }

    pub fn kernelMode(self: GlobalKvMode) i32 {
        return @intFromEnum(self);
    }
};

/// Forward output mode.
pub const Mode = enum(u8) {
    /// Return full `[1, 1, vocab]` (or `[T, vocab]` when all_logits) post-softcap logits.
    logits = 0,
    /// Skip `lm_head` and return `api.none` (chunked prefill).
    skip_head = 1,
    /// Return final normed hidden states `[T, hidden]` (before `lm_head`).
    hidden = 2,
    /// Return raw pre-softcap logits (hook for Wave 2C DFlash-2 / KLD diagnostics).
    raw_logits = 3,
};

/// Optional vision patch embeddings splice hook for Wave 2B (`glimmer_vision.zig`).
/// When `full_embeds` is set (`ctx != null`), forward uses it directly and bypasses
/// `embed_tokens + embed_norm`. When `patch_rows` is set with `positions`, vision rows
/// are spliced in after text `embed_tokens + embed_norm`.
pub const VisionInput = struct {
    full_embeds: Arr = api.none,
    patch_rows: Arr = api.none,
    positions: []const usize = &.{},
};

/// Optional layer-output tap hook for Wave 2C DFlash-2 (`[1, 13, 25, 37, 49]`).
/// Caller allocates `outputs` with `outputs.len >= layers.len` initialized to `api.none`;
/// forward fills each matching slot with a retained `[T, hidden]` BF16 tensor (caller frees).
pub const TapSpec = struct {
    layers: []const usize = &.{},
    outputs: []Arr = &.{},
};

/// Optional per-call forward options shared across single-request and grouped forwards.
pub const ForwardOpts = struct {
    mode: Mode = .logits,
    all_logits: bool = false,
    skip_softcap: bool = false,
    vision: ?VisionInput = null,
    taps: ?TapSpec = null,
    tree: ?TreeMeta = null,
};

pub fn bytes(a: Arr) u64 {
    if (a.ctx == null) return 0;
    return @as(u64, api.size(a)) * @as(u64, api.itemsize(a));
}

pub fn rows(a: Arr, start: usize, end: usize) !Arr {
    const sh = api.getShape(a);
    if (sh.len != 2 or sh[0] <= 0 or start >= end or end > @as(usize, @intCast(sh[0]))) return error.TensorShape;
    return api.slice(a, &.{ @intCast(start), 0 }, &.{ @intCast(end), sh[1] }, &.{ 1, 1 });
}

pub fn copyRows(dst: Arr, src: Arr, count: usize) !void {
    if (count == 0) return;
    const dsh = api.getShape(dst);
    const ssh = api.getShape(src);
    if (dsh.len != 2 or ssh.len != 2 or dsh[0] <= 0 or ssh[0] <= 0 or dsh[1] != ssh[1]) return error.TensorShape;
    if (count > @as(usize, @intCast(dsh[0])) or count > @as(usize, @intCast(ssh[0]))) return error.TensorShape;
    const sv = try rows(src, 0, count);
    defer api.free(sv);
    const dv = try rows(dst, 0, count);
    defer api.free(dv);
    try api.copyInto(dv, sv);
}

pub const CoreHookSigs = struct {
    pub const modelDeinit = fn (*ModelOpaque) void;
    pub const dflashStateDeinit = fn (*DFlash2StateOpaque) void;
    pub const dflashStateReset = fn (*DFlash2StateOpaque, u32) void;
    pub const dflashStateBytes = fn (*const DFlash2StateOpaque) u64;
};

pub fn isVisionKey(key: []const u8) bool {
    return std.mem.startsWith(u8, key, "model.vision_tower.") or
        std.mem.startsWith(u8, key, "model.vision_adapter.") or
        std.mem.startsWith(u8, key, "model.vision_projection.") or
        std.mem.startsWith(u8, key, "vision_tower.") or
        std.mem.startsWith(u8, key, "vision_adapter.") or
        std.mem.startsWith(u8, key, "vision_projection.");
}

pub inline fn callCore(comptime name: []const u8, args: std.meta.ArgsTuple(@field(CoreHookSigs, name))) @typeInfo(@field(CoreHookSigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_glimmer_forward_" ++ name, @field(CoreHookSigs, name), args);
}
