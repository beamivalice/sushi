//! Muse-Glimmer-1.5 (`muse_glimmer` / `muse_glimmer_text`) configuration parser & geometry validator.
//! Strictly MLX-free / host-tier safe.
const std = @import("std");
const kv_quant_cfg = @import("../kv_quant_config.zig");
const ModelConfig = @import("../model.zig").ModelConfig;
const expectError = @import("../test_expect.zig").expectError;
const types = @import("glimmer_types.zig");

pub const max_layers: usize = 128;
pub const max_swa_layers: usize = 96;
pub const max_full_layers: usize = 64;
pub const max_eos: usize = 8;
pub const default_chunk: u32 = 4096;
pub const widest_chunk: u32 = 16384;
pub const swa_chunk_slack: u32 = 2048;

pub const bos_token_id_default: u32 = 200000;
pub const end_of_text_id: u32 = 200001;
pub const eot_token_id: u32 = 200008;
pub const pad_token_id_default: u32 = 200018;
pub const image_token_id_default: u32 = 200092;
pub const video_token_id_default: u32 = 200091;

pub const sampling_defaults = struct {
    pub const temperature: f32 = 1.0;
    pub const top_p: f32 = 0.95;
    pub const top_k: u32 = 64;
};

pub fn samplingDefaults(config: *ModelConfig) void {
    if (config.gen_temperature == null) config.gen_temperature = sampling_defaults.temperature;
    if (config.gen_top_p == null) config.gen_top_p = sampling_defaults.top_p;
    if (config.gen_top_k == null) config.gen_top_k = sampling_defaults.top_k;
}

pub const LayerKind = enum(u1) { sliding, full };

pub const Config = struct {
    pub fn serveDefaults(comptime D: type) D {
        return .{ .ram_budget = true, .max_tokens = 65_536 };
    }

    vocab_size: u32 = 202048,
    hidden_size: u32 = 6656,
    intermediate_size: u32 = 19968,
    num_hidden_layers: u32 = 52,
    num_attention_heads: u32 = 32,
    num_key_value_heads: u32 = 2,
    head_dim: u32 = 128,
    max_position_embeddings: u32 = 1_048_576,
    sliding_window: u32 = 2048,
    rms_norm_eps: f32 = 1e-5,
    post_norm_eps: f32 = 1e-8,
    qk_scale_factor: f32 = 3.87,
    output_multiplier: f32 = 0.19611613513818404,
    final_logit_softcapping: f32 = 20.0,
    rope_theta: f32 = 500000.0,
    tie_word_embeddings: bool = false,
    has_vision_config: bool = false,
    is_text_only_layout: bool = false,

    bos_token_id: u32 = bos_token_id_default,
    eos_token_ids: [max_eos]u32 = .{ end_of_text_id, eot_token_id, 0, 0, 0, 0, 0, 0 },
    num_eos_tokens: u32 = 2,
    pad_token_id: u32 = pad_token_id_default,
    image_token_id: u32 = image_token_id_default,
    video_token_id: u32 = video_token_id_default,

    layer_types: [max_layers]LayerKind = @splat(.sliding),
    layer_rope_theta: [max_layers]f32 = @splat(500000.0),
    num_sliding_layers: u32 = 39,
    num_full_layers: u32 = 13,
    layer_slot: [max_layers]u16 = @splat(0),
    kv_quant: ?kv_quant_cfg.KVQuantConfig = null,
    vision: types.VisionConfig = .{},
    dflash2: types.DFlash2Meta = .{},

    pub fn ofPtr(c: *const ModelConfig) ?*const Config {
        return c.ownConfig(Config);
    }

    pub fn ofMut(c: *ModelConfig) ?*Config {
        return c.ownConfigMut(Config);
    }

    pub fn of(c: *const ModelConfig) ?Config {
        const p = ofPtr(c) orelse return null;
        return p.*;
    }

    pub fn set(c: *ModelConfig, v: ?Config) void {
        if (v) |val| c.setOwnConfig(val) else c.clearOwnConfig();
    }

    pub fn isSliding(self: *const Config, layer: usize) bool {
        return layer < self.num_hidden_layers and self.layer_types[layer] == .sliding;
    }

    pub fn isFull(self: *const Config, layer: usize) bool {
        return layer < self.num_hidden_layers and self.layer_types[layer] == .full;
    }

    pub fn gqaRatio(self: *const Config) u32 {
        return if (self.num_key_value_heads > 0) self.num_attention_heads / self.num_key_value_heads else 0;
    }

    pub fn swaRingCapacity(self: *const Config) u32 {
        return self.sliding_window + swa_chunk_slack;
    }

    pub fn weightPrefix(self: *const Config) []const u8 {
        return if (self.is_text_only_layout) "model" else "model.language_model";
    }

    pub fn validate(self: *const Config) !void {
        const max_ci: u32 = @intCast(std.math.maxInt(c_int));
        if (self.num_hidden_layers == 0 or self.num_hidden_layers > max_layers) return error.GlimmerUnsupportedGeometry;
        if (self.num_sliding_layers > max_swa_layers) return error.GlimmerUnsupportedGeometry;
        if (self.num_full_layers > max_full_layers) return error.GlimmerUnsupportedGeometry;
        if (self.num_sliding_layers + self.num_full_layers != self.num_hidden_layers) return error.GlimmerUnsupportedGeometry;
        if (self.hidden_size == 0 or self.intermediate_size == 0 or self.vocab_size == 0) return error.GlimmerUnsupportedGeometry;
        if (self.hidden_size > max_ci or self.intermediate_size > max_ci or self.vocab_size > max_ci) return error.GlimmerUnsupportedGeometry;
        if (self.head_dim != 128) return error.GlimmerUnsupportedGeometry;
        if (self.num_key_value_heads == 0 or self.num_attention_heads == 0) return error.GlimmerUnsupportedGeometry;
        if (self.num_key_value_heads > std.math.maxInt(u16)) return error.GlimmerUnsupportedGeometry;
        if (self.num_attention_heads % self.num_key_value_heads != 0) return error.GlimmerUnsupportedGeometry;
        const gqa = self.num_attention_heads / self.num_key_value_heads;
        if (gqa == 0 or gqa > 16) return error.GlimmerUnsupportedGeometry;
        const q_dim = std.math.mul(u32, self.num_attention_heads, self.head_dim) catch return error.GlimmerUnsupportedGeometry;
        if (q_dim > max_ci) return error.GlimmerUnsupportedGeometry;
        const swa_rb = std.math.mul(u32, self.num_key_value_heads, self.head_dim * 4) catch return error.GlimmerUnsupportedGeometry;
        if (swa_rb > max_ci) return error.GlimmerUnsupportedGeometry;
        if (self.hidden_size % 16 != 0 or self.intermediate_size % 16 != 0) return error.GlimmerUnsupportedGeometry;
        if (self.num_sliding_layers > 0) {
            if (self.sliding_window == 0) return error.GlimmerUnsupportedGeometry;
            const ring_cap = std.math.add(u32, self.sliding_window, swa_chunk_slack) catch return error.GlimmerUnsupportedGeometry;
            if (ring_cap > max_ci) return error.GlimmerUnsupportedGeometry;
        }
        if (!(self.rms_norm_eps > 0.0) or !std.math.isFinite(self.rms_norm_eps)) return error.GlimmerUnsupportedGeometry;
        if (!(self.post_norm_eps > 0.0) or !std.math.isFinite(self.post_norm_eps)) return error.GlimmerUnsupportedGeometry;
        if (!(self.final_logit_softcapping >= 0.0) or !std.math.isFinite(self.final_logit_softcapping)) return error.GlimmerUnsupportedGeometry;
        if (!std.math.isFinite(self.qk_scale_factor) or !std.math.isFinite(self.output_multiplier)) return error.GlimmerUnsupportedGeometry;
        if (!(self.rope_theta >= 0.0) or !std.math.isFinite(self.rope_theta)) return error.GlimmerUnsupportedGeometry;
        for (self.layer_rope_theta[0..self.num_hidden_layers]) |th| {
            if (!(th >= 0.0) or !std.math.isFinite(th)) return error.GlimmerUnsupportedGeometry;
        }
        if (self.max_position_embeddings == 0 or self.max_position_embeddings > max_ci) return error.GlimmerUnsupportedGeometry;
    }

    pub fn rebuildSlotIndex(self: *Config) void {
        var swa_idx: u16 = 0;
        var full_idx: u16 = 0;
        for (0..self.num_hidden_layers) |i| {
            if (self.layer_types[i] == .sliding) {
                self.layer_slot[i] = swa_idx;
                swa_idx += 1;
            } else {
                self.layer_slot[i] = full_idx;
                full_idx += 1;
            }
        }
        self.num_sliding_layers = swa_idx;
        self.num_full_layers = full_idx;
    }

    pub fn parseJsonObject(root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !Config {
        const tc: std.json.ObjectMap = if (root.get("text_config")) |v|
            if (v == .object) v.object else cfg_obj
        else
            cfg_obj;

        var c: Config = .{};
        c.is_text_only_layout = root.get("text_config") == null;
        if (root.get("vision_config")) |vc| {
            if (vc == .object) {
                c.has_vision_config = true;
                const vo = vc.object;
                if (getU32(vo, "num_hidden_layers")) |v| c.vision.num_layers = v;
                if (getU32(vo, "hidden_size")) |v| c.vision.hidden_size = v;
                if (getU32(vo, "num_attention_heads")) |v| c.vision.num_heads = v;
                if (getU32(vo, "intermediate_size")) |v| c.vision.intermediate_size = v;
                if (getU32(vo, "patch_size")) |v| c.vision.patch_size = v;
                if (getU32(vo, "patch_temporal")) |v| c.vision.patch_temporal = v;
                if (getU32(vo, "temporal_patch_size")) |v| c.vision.patch_temporal = v;
                if (getU32(vo, "merge_size") orelse getU32(vo, "spatial_merge_size")) |v| c.vision.merge_size = v;
                if (getU32(vo, "video_compression_ratio")) |v| c.vision.video_compression_ratio = v;
                if (getU32(vo, "out_hidden_size") orelse getU32(root, "out_hidden_size")) |v| c.vision.out_hidden_size = v;
                if (getU32(vo, "projector_hidden_size") orelse getU32(root, "projector_hidden_size")) |v| c.vision.projector_hidden_size = v;
                if (getU32(vo, "pos_emb_height")) |ph| {
                    if (getU32(vo, "pos_emb_width")) |pw| {
                        if (ph != pw) return error.GlimmerUnsupportedGeometry;
                    }
                    c.vision.pos_emb_side = ph;
                } else if (getU32(vo, "pos_emb_width")) |pw| {
                    c.vision.pos_emb_side = pw;
                }
                if (getF32(vo, "layer_norm_eps")) |v| c.vision.layer_norm_eps = v;
                if (getF32(vo, "perception_norm_eps")) |v| c.vision.perception_norm_eps = v;
                if (vo.get("rope_parameters")) |vrp| {
                    if (vrp == .object) {
                        if (getF32(vrp.object, "rope_theta")) |v| c.vision.rope_theta = @floatCast(v);
                    }
                }
                if (getF32(vo, "rope_theta")) |v| c.vision.rope_theta = @floatCast(v);
                if (vo.get("use_ij_pos_encoding")) |v| if (v == .bool) {
                    c.vision.use_ij_pos_encoding = v.bool;
                };
            }
        }
        if (getU32(root, "image_token_id")) |v| c.image_token_id = v;
        if (getU32(root, "video_token_id")) |v| c.video_token_id = v;

        if (getU32(tc, "vocab_size")) |v| c.vocab_size = v;
        if (getU32(tc, "hidden_size")) |v| c.hidden_size = v;
        if (getU32(tc, "intermediate_size")) |v| c.intermediate_size = v;
        if (getU32(tc, "num_hidden_layers")) |v| c.num_hidden_layers = v;
        if (getU32(tc, "num_attention_heads")) |v| c.num_attention_heads = v;
        if (getU32(tc, "num_key_value_heads")) |v| c.num_key_value_heads = v;
        if (getU32(tc, "head_dim")) |v| c.head_dim = v;
        if (getU32(tc, "max_position_embeddings")) |v| c.max_position_embeddings = v;
        if (getU32(tc, "sliding_window")) |v| c.sliding_window = v;
        if (getF32(tc, "rms_norm_eps")) |v| c.rms_norm_eps = v;
        if (getF32(tc, "post_norm_eps")) |v| c.post_norm_eps = v;
        if (getF32(tc, "qk_scale_factor")) |v| c.qk_scale_factor = v;
        if (getF32(tc, "output_multiplier")) |v| c.output_multiplier = v;
        if (getF32(tc, "final_logit_softcapping")) |v| c.final_logit_softcapping = v;
        if (tc.get("tie_word_embeddings")) |v| {
            if (v == .bool) c.tie_word_embeddings = v.bool;
        }
        if (getU32(tc, "bos_token_id")) |v| c.bos_token_id = v;
        if (getU32(tc, "pad_token_id")) |v| c.pad_token_id = v;

        // Default RoPE theta from rope_parameters (flat or per-layer-type) or rope_theta.
        var full_rope_theta: f32 = 0.0;
        if (tc.get("rope_parameters")) |rp| {
            if (rp == .object) {
                if (getF32(rp.object, "rope_theta")) |v| c.rope_theta = v;
                if (rp.object.get("sliding_attention")) |sa| {
                    if (sa == .object) {
                        if (getF32(sa.object, "rope_theta")) |v| c.rope_theta = v;
                    }
                }
                if (rp.object.get("full_attention")) |fa| {
                    if (fa == .object) {
                        if (getF32(fa.object, "rope_theta")) |v| full_rope_theta = v;
                    }
                }
            }
        }
        if (getF32(tc, "rope_theta")) |v| c.rope_theta = v;

        if (c.num_hidden_layers == 0 or c.num_hidden_layers > max_layers) {
            return error.GlimmerUnsupportedGeometry;
        }

        // Layer pattern: explicit `layer_types`, else 3:1 sliding/full default (full at 3,7,11,...).
        if (tc.get("layer_types")) |lt| {
            if (lt != .array or lt.array.items.len != c.num_hidden_layers) return error.GlimmerUnsupportedGeometry;
            for (lt.array.items, 0..) |item, i| {
                if (item != .string) return error.GlimmerUnsupportedGeometry;
                if (std.mem.eql(u8, item.string, "sliding_attention")) {
                    c.layer_types[i] = .sliding;
                } else if (std.mem.eql(u8, item.string, "full_attention")) {
                    c.layer_types[i] = .full;
                } else {
                    return error.GlimmerUnsupportedGeometry;
                }
            }
        } else {
            for (0..c.num_hidden_layers) |i| {
                c.layer_types[i] = if ((i + 1) % 4 == 0) .full else .sliding;
            }
        }

        // Per-layer RoPE theta: explicit `layer_rope_theta`, else `rope_theta` on sliding and `full_rope_theta` (default 0/NoPE) on full.
        if (tc.get("layer_rope_theta")) |lrt| {
            if (lrt != .array or lrt.array.items.len != c.num_hidden_layers) return error.GlimmerUnsupportedGeometry;
            for (lrt.array.items, 0..) |item, i| {
                c.layer_rope_theta[i] = jsonAsF32(item) orelse return error.GlimmerUnsupportedGeometry;
            }
        } else {
            for (0..c.num_hidden_layers) |i| {
                c.layer_rope_theta[i] = if (c.layer_types[i] == .sliding) c.rope_theta else full_rope_theta;
            }
        }

        // Always keep both `<|end_of_text|>` (200001) and `<|eot|>` (200008) as EOS when matching release vocab,
        // plus any eos_token_id specified in config.json.
        c.num_eos_tokens = 0;
        if (tc.get("eos_token_id")) |ev| {
            switch (ev) {
                .integer => |n| {
                    if (std.math.cast(u32, n)) |id| addEosUnique(&c, id);
                },
                .array => |arr| for (arr.items) |it| {
                    if (it == .integer) {
                        if (std.math.cast(u32, it.integer)) |id| addEosUnique(&c, id);
                    }
                },
                else => {},
            }
        }
        if (c.num_eos_tokens == 0) addEosUnique(&c, end_of_text_id);
        if (c.vocab_size > eot_token_id) addEosUnique(&c, eot_token_id);

        c.vision.text_hidden_size = c.hidden_size;
        c.rebuildSlotIndex();
        try c.validate();
        return c;
    }

    pub fn parseJsonText(allocator: std.mem.Allocator, raw: []const u8) !Config {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        if (parsed.value != .object) return error.GlimmerUnsupportedGeometry;
        return parseJsonObject(parsed.value.object, parsed.value.object);
    }

    pub fn applyToModelConfig(self: Config, config: *ModelConfig) void {
        var copy = self;
        Config.set(config, copy);
        config.model_type = if (self.is_text_only_layout) "muse_glimmer_text" else "muse_glimmer";
        config.serve_defaults = serveDefaults(@TypeOf(config.serve_defaults));
        config.weight_prefix = self.weightPrefix();
        config.vocab_size = self.vocab_size;
        config.hidden_size = self.hidden_size;
        config.intermediate_size = self.intermediate_size;
        config.num_hidden_layers = self.num_hidden_layers;
        config.num_attention_heads = self.num_attention_heads;
        config.num_key_value_heads = self.num_key_value_heads;
        config.head_dim = self.head_dim;
        config.rms_norm_eps = self.rms_norm_eps;
        config.max_position_embeddings = self.max_position_embeddings;
        config.rope_theta = self.rope_theta;
        config.sliding_window = self.sliding_window;
        config.bos_token_id = self.bos_token_id;
        config.tie_word_embeddings = self.tie_word_embeddings;
        config.num_experts = 0;
        config.num_experts_per_tok = 0;
        config.moe_layer_count = 0;
        config.first_k_dense_replace = self.num_hidden_layers;
        config.expert_streaming = false;
        config.expert_resident = true;
        config.image_token_id = self.image_token_id;
        config.video_token_id = self.video_token_id;
        config.has_vision = self.has_vision_config;
        if (self.has_vision_config) {
            config.qv_depth = self.vision.num_layers;
            config.qv_hidden = self.vision.hidden_size;
            config.qv_heads = self.vision.num_heads;
            config.qv_head_dim = types.vision_head_dim;
            config.qv_intermediate = self.vision.intermediate_size;
            config.qv_patch = self.vision.patch_size;
            config.qv_temporal_patch = self.vision.patch_temporal;
            config.qv_merge = self.vision.merge_size;
            config.qv_out_hidden = self.hidden_size;
            const factor = self.vision.patch_size *| self.vision.merge_size;
            config.qv_min_pixels = factor *| factor;
            config.qv_max_pixels = @as(u32, types.vision_max_image_tokens) *| factor *| factor;
        }
        for (self.eos_token_ids[0..self.num_eos_tokens]) |id| config.addEosToken(id);
        samplingDefaults(config);
        _ = &copy;
    }
};

fn addEosUnique(c: *Config, id: u32) void {
    for (c.eos_token_ids[0..c.num_eos_tokens]) |existing| {
        if (existing == id) return;
    }
    if (c.num_eos_tokens < max_eos) {
        c.eos_token_ids[c.num_eos_tokens] = id;
        c.num_eos_tokens += 1;
    }
}

fn jsonAsF32(v: std.json.Value) ?f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn getF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return jsonAsF32(v);
}

fn getU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| std.math.cast(u32, i),
        else => null,
    };
}

test "glimmer_config: parses release fixture with 39 SWA-RoPE and 13 Global-NoPE layers" {
    const fixtures = @import("glimmer_fixtures.zig");
    const c = try Config.parseJsonText(std.testing.allocator, fixtures.config);
    try std.testing.expectEqual(@as(u32, 6656), c.hidden_size);
    try std.testing.expectEqual(@as(u32, 19968), c.intermediate_size);
    try std.testing.expectEqual(@as(u32, 52), c.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 32), c.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 2), c.num_key_value_heads);
    try std.testing.expectEqual(@as(u32, 128), c.head_dim);
    try std.testing.expectEqual(@as(u32, 202048), c.vocab_size);
    try std.testing.expectEqual(@as(u32, 39), c.num_sliding_layers);
    try std.testing.expectEqual(@as(u32, 13), c.num_full_layers);
    try std.testing.expectEqual(@as(u32, 16), c.gqaRatio());
    try std.testing.expect(c.isSliding(0));
    try std.testing.expect(c.isFull(3));
    try std.testing.expect(c.isFull(51));
    try std.testing.expectEqual(@as(f32, 500000.0), c.layer_rope_theta[0]);
    try std.testing.expectEqual(@as(f32, 0.0), c.layer_rope_theta[3]);
    try std.testing.expectEqual(@as(u16, 0), c.layer_slot[0]);
    try std.testing.expectEqual(@as(u16, 0), c.layer_slot[3]);
    try std.testing.expectEqual(@as(u16, 38), c.layer_slot[50]);
    try std.testing.expectEqual(@as(u16, 12), c.layer_slot[51]);

    var mc: ModelConfig = .{};
    c.applyToModelConfig(&mc);
    try std.testing.expectEqualSlices(u32, &.{ 200001, 200008 }, mc.eosTokenSlice());
    try std.testing.expectEqualStrings("model.language_model", mc.weight_prefix);
}

test "glimmer_config: rejects invalid head_dim and GQA > 16" {
    try expectError(error.GlimmerUnsupportedGeometry, Config.parseJsonText(
        std.testing.allocator,
        "{\"model_type\":\"muse_glimmer_text\",\"head_dim\":64,\"num_hidden_layers\":4}",
    ));
    try expectError(error.GlimmerUnsupportedGeometry, Config.parseJsonText(
        std.testing.allocator,
        "{\"model_type\":\"muse_glimmer_text\",\"num_attention_heads\":64,\"num_key_value_heads\":2,\"num_hidden_layers\":4}",
    ));
    var bad_swa: Config = .{ .num_hidden_layers = 100 };
    bad_swa.rebuildSlotIndex();
    try expectError(error.GlimmerUnsupportedGeometry, bad_swa.validate());
    var bad_full: Config = .{ .num_hidden_layers = 70, .layer_types = @splat(.full) };
    bad_full.rebuildSlotIndex();
    try expectError(error.GlimmerUnsupportedGeometry, bad_full.validate());

    // Parses release vision_config keys: merge_size, pos_emb_height/width, vision rope_parameters, and root projector/out hidden sizes.
    const vis_c = try Config.parseJsonText(std.testing.allocator,
        \\{"model_type":"muse_glimmer","out_hidden_size":6144,"projector_hidden_size":2048,
        \\ "vision_config":{"num_hidden_layers":12,"hidden_size":1536,"merge_size":2,"pos_emb_height":16,"pos_emb_width":16,"rope_parameters":{"rope_theta":20000.0}},
        \\ "text_config":{"hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":4,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"vocab_size":202048,"sliding_window":2048}}
    );
    try std.testing.expect(vis_c.has_vision_config);
    try std.testing.expectEqual(@as(u32, 2048), vis_c.vision.projector_hidden_size);
    try std.testing.expectEqual(@as(u32, 16), vis_c.vision.pos_emb_side);
    try std.testing.expectApproxEqAbs(@as(f64, 20000.0), vis_c.vision.rope_theta, 1e-6);

    // Rejects u32/c_int overflow geometries and negative/NaN layer_rope_theta.
    try expectError(error.GlimmerUnsupportedGeometry, Config.parseJsonText(
        std.testing.allocator,
        "{\"model_type\":\"muse_glimmer_text\",\"num_hidden_layers\":4,\"sliding_window\":4294967295}",
    ));
    try expectError(error.GlimmerUnsupportedGeometry, Config.parseJsonText(
        std.testing.allocator,
        "{\"model_type\":\"muse_glimmer_text\",\"num_hidden_layers\":4,\"layer_rope_theta\":[-1.0,500000.0,500000.0,0.0]}",
    ));
    var nan_cfg: Config = .{ .num_hidden_layers = 4, .rms_norm_eps = std.math.nan(f32) };
    nan_cfg.rebuildSlotIndex();
    try expectError(error.GlimmerUnsupportedGeometry, nan_cfg.validate());

    // Parses nested HF rope_parameters.{sliding_attention,full_attention}.rope_theta.
    const nested_rp = try Config.parseJsonText(std.testing.allocator,
        \\{"model_type":"muse_glimmer_text","num_hidden_layers":4,
        \\ "rope_parameters":{"sliding_attention":{"rope_theta":10000.0},"full_attention":{"rope_theta":0.0}}}
    );
    try std.testing.expectEqual(@as(f32, 10000.0), nested_rp.rope_theta);
    try std.testing.expectEqual(@as(f32, 10000.0), nested_rp.layer_rope_theta[0]);
    try std.testing.expectEqual(@as(f32, 0.0), nested_rp.layer_rope_theta[3]);
}
