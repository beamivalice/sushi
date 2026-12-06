//! Unlimited-SVG (`baidu/Unlimited-SVG`) configuration & Pillow-exact 2048x2048 canvas geometry.
const std = @import("std");
const vision_common = @import("../vision_common.zig");

/// Unlimited-SVG model geometry parsed from `config.json`.
pub const Config = struct {
    // Language decoder (12-layer DeepSeek-V2 MHA + MoE)
    vocab_size: u32 = 129280,
    hidden_size: u32 = 1280,
    num_hidden_layers: u32 = 12,
    num_attention_heads: u32 = 10,
    num_key_value_heads: u32 = 10,
    head_dim: u32 = 128,
    intermediate_size: u32 = 6848,
    moe_intermediate_size: u32 = 896,
    n_routed_experts: u32 = 64,
    n_shared_experts: u32 = 2,
    num_experts_per_tok: u32 = 6,
    first_k_dense_replace: u32 = 1,
    moe_layer_freq: u32 = 1,
    routed_scaling_factor: f32 = 1.0,
    norm_topk_prob: bool = false,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10000.0,
    max_position_embeddings: u32 = 32768,
    bos_token_id: u32 = 0,
    eos_token_id: u32 = 1,
    image_token_id: u32 = 128815,

    // DeepEncoder (SAM ViT-B + CLIP-L + Linear Projector)
    /// Inference canvas size (Baidu release uses 2048x2048 global view without tiling).
    image_size: u32 = 2048,
    /// Pretrain SAM grid resolution stored in checkpoint weights (1024 -> 64x64 pos_embed).
    sam_pretrain_size: u32 = 1024,
    sam_patch_size: u32 = 16,
    sam_embed_dim: u32 = 768,
    sam_depth: u32 = 12,
    sam_num_heads: u32 = 12,
    sam_window_size: u32 = 14,
    sam_out_chans: u32 = 256,
    sam_global_mask: u32 = (1 << 2) | (1 << 5) | (1 << 8) | (1 << 11),

    clip_embed_dim: u32 = 1024,
    clip_depth: u32 = 24,
    clip_num_heads: u32 = 16,
    clip_mlp_dim: u32 = 4096,
    clip_pretrain_grid: u32 = 16, // 224 / 14

    projector_input_dim: u32 = 2048,

    pub fn isMoeLayer(self: Config, layer_idx: u32) bool {
        return self.n_routed_experts > 0 and
            layer_idx >= self.first_k_dense_replace and
            (self.moe_layer_freq == 0 or layer_idx % self.moe_layer_freq == 0);
    }

    pub fn isSamGlobal(self: Config, blk_idx: u32) bool {
        return blk_idx < 32 and ((self.sam_global_mask >> @intCast(blk_idx)) & 1) != 0;
    }

    /// Patch grid side entering SAM ViT-B (`2048 / 16 = 128`).
    pub fn samGrid(self: Config) u32 {
        return self.image_size / self.sam_patch_size;
    }

    /// Feature grid side leaving SAM neck + net_2 + net_3 (`128 / 4 = 32`).
    pub fn featGrid(self: Config) u32 {
        return self.samGrid() / 4;
    }

    /// Total visual soft tokens emitted for one global image (`32 * (32 + 1) + 1 = 1057`).
    pub fn imageTokenCount(self: Config) usize {
        const g: usize = self.featGrid();
        return g * (g + 1) + 1;
    }
};

/// Exact Pillow `ImageOps.pad(img, (canvas, canvas), BICUBIC, color=(127,127,127), centering=(0.5,0.5))`
/// geometry (re-exported from `vision_common` so shared HTTP code never imports arch internals).
pub const CanvasGeometry = vision_common.CanvasGeometry;
pub const computeCanvasGeometry = vision_common.computeCanvasGeometry;

fn jsonU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0) std.math.cast(u32, i) else null,
        else => null,
    };
}

fn jsonF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return if (v == .bool) v.bool else null;
}

pub fn parseFamily(config: anytype, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    const lang = blk: {
        if (root.get("language_config")) |lc| if (lc == .object) break :blk lc.object;
        break :blk cfg_obj;
    };
    var own = Config{};
    if (jsonU32(lang, "vocab_size") orelse jsonU32(root, "vocab_size")) |v| own.vocab_size = v;
    if (jsonU32(lang, "hidden_size") orelse jsonU32(root, "hidden_size")) |v| own.hidden_size = v;
    if (jsonU32(lang, "num_hidden_layers") orelse jsonU32(root, "num_hidden_layers")) |v| own.num_hidden_layers = v;
    if (jsonU32(lang, "num_attention_heads") orelse jsonU32(root, "num_attention_heads")) |v| own.num_attention_heads = v;
    if (jsonU32(lang, "num_key_value_heads") orelse jsonU32(root, "num_key_value_heads")) |v| own.num_key_value_heads = v;
    if (own.num_attention_heads > 0) own.head_dim = own.hidden_size / own.num_attention_heads;
    if (jsonU32(lang, "intermediate_size") orelse jsonU32(root, "intermediate_size")) |v| own.intermediate_size = v;
    if (jsonU32(lang, "moe_intermediate_size") orelse jsonU32(root, "moe_intermediate_size")) |v| own.moe_intermediate_size = v;
    if (jsonU32(lang, "n_routed_experts") orelse jsonU32(root, "n_routed_experts")) |v| own.n_routed_experts = v;
    if (jsonU32(lang, "n_shared_experts") orelse jsonU32(root, "n_shared_experts")) |v| own.n_shared_experts = v;
    if (jsonU32(lang, "num_experts_per_tok") orelse jsonU32(root, "num_experts_per_tok")) |v| own.num_experts_per_tok = v;
    if (jsonU32(lang, "first_k_dense_replace") orelse jsonU32(root, "first_k_dense_replace")) |v| own.first_k_dense_replace = v;
    if (jsonU32(lang, "moe_layer_freq") orelse jsonU32(root, "moe_layer_freq")) |v| own.moe_layer_freq = v;
    if (jsonF32(lang, "routed_scaling_factor") orelse jsonF32(root, "routed_scaling_factor")) |v| own.routed_scaling_factor = v;
    if (jsonBool(lang, "norm_topk_prob") orelse jsonBool(root, "norm_topk_prob")) |v| own.norm_topk_prob = v;
    if (jsonF32(lang, "rms_norm_eps") orelse jsonF32(root, "rms_norm_eps")) |v| own.rms_norm_eps = v;
    if (jsonF32(lang, "rope_theta") orelse jsonF32(root, "rope_theta")) |v| own.rope_theta = v;
    if (jsonU32(lang, "max_position_embeddings") orelse jsonU32(root, "max_position_embeddings")) |v| own.max_position_embeddings = v;
    if (jsonU32(lang, "bos_token_id") orelse jsonU32(root, "bos_token_id")) |v| own.bos_token_id = v;
    if (jsonU32(lang, "eos_token_id") orelse jsonU32(root, "eos_token_id")) |v| own.eos_token_id = v;

    if (root.get("vision_config")) |vc| if (vc == .object) {
        if (jsonU32(vc.object, "image_size")) |sz| own.sam_pretrain_size = sz;
        if (vc.object.get("width")) |w_obj| if (w_obj == .object) {
            if (w_obj.object.get("sam_vit_b")) |sam| if (sam == .object) {
                if (jsonU32(sam.object, "width")) |v| own.sam_embed_dim = v;
                if (jsonU32(sam.object, "layers")) |v| own.sam_depth = v;
                if (jsonU32(sam.object, "heads")) |v| own.sam_num_heads = v;
                if (sam.object.get("global_attn_indexes")) |arr| if (arr == .array) {
                    var mask: u32 = 0;
                    for (arr.array.items) |it| {
                        if (it == .integer and it.integer >= 0 and it.integer < 32) {
                            mask |= @as(u32, 1) << @intCast(it.integer);
                        }
                    }
                    own.sam_global_mask = mask;
                };
            };
            if (w_obj.object.get("clip-l-14-224")) |clip| if (clip == .object) {
                if (jsonU32(clip.object, "width")) |v| own.clip_embed_dim = v;
                if (jsonU32(clip.object, "layers")) |v| own.clip_depth = v;
                if (jsonU32(clip.object, "heads")) |v| own.clip_num_heads = v;
                if (jsonU32(clip.object, "image_size")) |sz| {
                    const ps = jsonU32(clip.object, "patch_size") orelse 14;
                    if (ps > 0) own.clip_pretrain_grid = sz / ps;
                }
            };
        };
    };
    if (root.get("projector_config")) |pc| if (pc == .object) {
        if (jsonU32(pc.object, "input_dim")) |v| own.projector_input_dim = v;
    };

    // Populate canonical shared ModelConfig fields so scheduler, KV cache, admission,
    // vision billing (`cfg.qv_heads != 0`), and tokenizer use exact Unlimited-SVG values.
    config.model_type = "unlimited_svg";
    config.vocab_size = own.vocab_size;
    config.hidden_size = own.hidden_size;
    config.num_hidden_layers = own.num_hidden_layers;
    config.num_attention_heads = own.num_attention_heads;
    config.num_key_value_heads = own.num_key_value_heads;
    config.head_dim = own.head_dim;
    config.intermediate_size = own.intermediate_size;
    config.moe_intermediate_size = own.moe_intermediate_size;
    config.num_experts = own.n_routed_experts;
    config.num_experts_per_tok = own.num_experts_per_tok;
    config.first_k_dense_replace = own.first_k_dense_replace;
    config.rms_norm_eps = own.rms_norm_eps;
    config.rope_theta = own.rope_theta;
    config.max_position_embeddings = own.max_position_embeddings;
    config.bos_token_id = own.bos_token_id;
    config.eos_token_ids = .{ own.eos_token_id, 0, 0, 0, 0, 0, 0, 0 };
    config.num_eos_tokens = 1;
    config.image_token_id = own.image_token_id;
    config.tie_word_embeddings = false;
    config.shared_expert_intermediate_size = own.moe_intermediate_size * own.n_shared_experts;

    // Vision billing fields read by vision_queue.zig & arch/media.zig.
    config.has_vision = true;
    config.qv_heads = own.sam_num_heads;
    config.qv_depth = own.sam_depth + own.clip_depth;
    config.qv_hidden = own.sam_embed_dim;
    config.qv_out_hidden = own.hidden_size;
    config.qv_patch = own.sam_patch_size;
    config.qv_merge = 4;
    config.qv_temporal_patch = 1;
    config.qv_min_pixels = own.image_size * own.image_size;
    config.qv_max_pixels = own.image_size * own.image_size;
    config.unlimited_svg = own;
}

/// Checkpoint ships no `generation_config.json`; default to Baidu's deterministic greedy recipe.
pub fn samplingDefaults(config: anytype) void {
    if (config.gen_temperature == null) config.gen_temperature = 0.0;
    if (config.gen_top_p == null) config.gen_top_p = 1.0;
    if (config.gen_enable_thinking == null) config.gen_enable_thinking = false;
}

test "computeCanvasGeometry matches Pillow ImageOps.pad on 16:9, 9:16, and square" {
    const g16 = computeCanvasGeometry(640, 360, 2048);
    try std.testing.expectEqual(@as(u32, 2048), g16.content_w);
    try std.testing.expectEqual(@as(u32, 1152), g16.content_h);
    try std.testing.expectEqual(@as(u32, 0), g16.pad_x);
    try std.testing.expectEqual(@as(u32, 448), g16.pad_y);

    const g9 = computeCanvasGeometry(360, 640, 2048);
    try std.testing.expectEqual(@as(u32, 1152), g9.content_w);
    try std.testing.expectEqual(@as(u32, 2048), g9.content_h);
    try std.testing.expectEqual(@as(u32, 448), g9.pad_x);
    try std.testing.expectEqual(@as(u32, 0), g9.pad_y);

    const gsq = computeCanvasGeometry(256, 256, 2048);
    try std.testing.expectEqual(@as(u32, 2048), gsq.content_w);
    try std.testing.expectEqual(@as(u32, 2048), gsq.content_h);
    try std.testing.expectEqual(@as(u32, 0), gsq.pad_x);
    try std.testing.expectEqual(@as(u32, 0), gsq.pad_y);
}
