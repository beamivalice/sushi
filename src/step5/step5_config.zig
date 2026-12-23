//! Step-5-Preview (`step5_vl` / text-only `step5`): `config.json` parsed and validated into the geometry the Cooler
//! forward, loader, census, and static bills consume. Strictly MLX-free. Any unsupported or inconsistent shape is
//! refused by name so a checkpoint outside the served contract never loads silently with wrong geometry.
const std = @import("std");
const log = @import("../log.zig");
const ModelConfig = @import("../model.zig").ModelConfig;
const census = @import("step5_census.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const max_layers = 128;
pub const max_mtp_layers: u32 = 3;
pub const max_eos = 8;
/// Widest prefill chunk ceiling (`--prefill-chunk-max`).
pub const widest_chunk: u32 = 16384;
/// Default prefill chunk when no flag or memory ceiling overrides it.
pub const default_chunk: u32 = 4096;

pub const LayerKind = enum(u1) { sliding, full };

pub const RopeScaling = struct {
    factor: f64 = 1.0,
    low_freq_factor: f64 = 1.0,
    high_freq_factor: f64 = 32.0,
    original_max_position_embeddings: u32 = 1_048_576,
    /// When true, applies only to `full_attention` layers (`yarn_only_types: ["full_attention"]`).
    full_only: bool = true,
};

pub const SparseConfig = struct {
    enabled: bool = false,
    proxy_dim: u32 = 256,
    rope_dim: u32 = 32,
    use_rope: bool = true,
    num_heads: u32 = 16,
    num_k_heads: u32 = 1,
    num_provider_groups: u32 = 4,
    topk: u32 = 512,
    region_block_size: u32 = 8,
    apply_to_full: bool = true,
    apply_to_sliding: bool = false,

    pub fn headsPerGroup(self: SparseConfig) u32 {
        return if (self.num_provider_groups > 0) self.num_heads / self.num_provider_groups else 0;
    }
};

pub const VisionQuant = struct { bits: u32, group: u32 };

/// Widest affine quant group among 128, 64, 32 dividing `width`; null when none divides it.
pub fn visionGroup(width: u32) ?u32 {
    if (width == 0) return null;
    for ([_]u32{ 128, 64, 32 }) |g| if (width % g == 0) return g;
    return null;
}

pub const VisionConfig = struct {
    image_size: u32 = 728,
    patch_size: u32 = 14,
    width: u32 = 1536,
    layers: u32 = 47,
    heads: u32 = 16,
    num_channels: u32 = 3,
    mlp_inter: u32 = 8960,
    layer_norm_eps: f32 = 1e-5,
    ls_init_value: f32 = 0.1,
    use_cls_token: bool = false,
    use_ln_pre: bool = true,
    use_ln_post: bool = false,
    use_abs_posemb: bool = true,
    use_rope2d: bool = true,
    rope_theta: f64 = 10000.0,
    out_hidden: u32 = 4096,
    projector_bias: bool = false,
    /// Total spatial stride across `vit_downsampler1` and `vit_downsampler2` (2 * 2 = 4).
    downsampler_stride: u32 = 4,
    /// Optional affine vision quantization metadata; null when weights are BF16.
    quant: ?VisionQuant = null,

    pub fn headDim(self: VisionConfig) u32 {
        return self.width / self.heads;
    }

    pub fn baseGrid(self: VisionConfig) u32 {
        return self.image_size / self.patch_size;
    }
};

pub const Config = struct {
    /// Default serving posture when no flag or model setting overrides it.
    pub fn serveDefaults(comptime D: type) D {
        return .{ .ram_budget = true, .max_tokens = 65_536 };
    }

    vocab_size: u32 = 0,
    hidden_size: u32 = 0,
    intermediate_size: u32 = 0,
    num_hidden_layers: u32 = 0,
    num_nextn_predict_layers: u32 = 0,
    rms_norm_eps: f32 = 1e-5,
    fp32_residual_connection: bool = true,
    max_position_embeddings: u32 = 1_048_576,

    num_attention_heads: u32 = 0,
    num_attention_groups: u32 = 0,
    head_dim: u32 = 0,
    sliding_window: u32 = 0,
    use_head_wise_attn_gate: bool = true,

    layer_types: [max_layers]LayerKind = @splat(.sliding),
    rope_theta: [max_layers]f64 = @splat(10000.0),
    partial_rotary_factors: [max_layers]f64 = @splat(1.0),
    swiglu_limits: [max_layers]f32 = @splat(7.0),
    swiglu_limits_shared: [max_layers]f32 = @splat(7.0),

    rope_scaling: ?RopeScaling = null,
    sparse_config: SparseConfig = .{},

    use_moe: bool = true,
    moe_layers: [max_layers]bool = @splat(false),
    moe_num_experts: u32 = 0,
    moe_top_k: u32 = 0,
    moe_intermediate_size: u32 = 0,
    share_expert_dim: u32 = 0,
    moe_router_scaling_factor: f32 = 3.0,
    norm_expert_weight: bool = true,
    use_moe_router_bias: bool = true,
    need_fp32_gate: bool = true,

    bos_token_id: u32 = 0,
    eos_token_ids: [max_eos]u32 = @splat(0),
    num_eos_tokens: u32 = 0,
    vision_config: ?VisionConfig = null,
    image_token_id: u32 = 128001,
    image_token_len: u32 = 169,
    patch_token_len: u32 = 81,

    pub fn layerType(self: Config, layer: usize) LayerKind {
        return self.layer_types[layer];
    }

    pub fn isFullLayer(self: Config, layer: usize) bool {
        return layer < self.num_hidden_layers and self.layer_types[layer] == .full;
    }

    pub fn isSlidingLayer(self: Config, layer: usize) bool {
        return layer < self.num_hidden_layers and self.layer_types[layer] == .sliding;
    }

    pub fn isSparseLayer(self: Config, layer: usize) bool {
        if (!self.sparse_config.enabled or layer >= self.num_hidden_layers) return false;
        return switch (self.layer_types[layer]) {
            .full => self.sparse_config.apply_to_full,
            .sliding => self.sparse_config.apply_to_sliding,
        };
    }

    pub fn isMoeLayer(self: Config, layer: usize) bool {
        return self.use_moe and layer < self.num_hidden_layers and self.moe_layers[layer];
    }

    pub fn isDenseLayer(self: Config, layer: usize) bool {
        return layer < self.num_hidden_layers and !self.isMoeLayer(layer);
    }

    pub fn slidingWindowFor(self: Config, layer: usize) ?u32 {
        return if (self.isSlidingLayer(layer)) self.sliding_window else null;
    }

    /// Even rotary dimension for `layer` matching `inference/model.py:1295-1296`.
    pub fn rotarySpan(self: Config, layer: usize) u32 {
        const raw: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(self.head_dim)) * self.partial_rotary_factors[layer]));
        return raw & ~@as(u32, 1);
    }

    pub fn ropeTheta(self: Config, layer: usize) f64 {
        return self.rope_theta[layer];
    }

    pub fn ropeScalingFor(self: Config, layer: usize) ?RopeScaling {
        const rs = self.rope_scaling orelse return null;
        if (rs.full_only and self.layer_types[layer] != .full) return null;
        return rs;
    }

    pub fn swigluLimit(self: Config, layer: usize) f32 {
        return self.swiglu_limits[layer];
    }

    pub fn swigluLimitShared(self: Config, layer: usize) f32 {
        return self.swiglu_limits_shared[layer];
    }

    pub fn fullLayerCount(self: Config) u32 {
        var n: u32 = 0;
        for (self.layer_types[0..self.num_hidden_layers]) |k| n += @intFromBool(k == .full);
        return n;
    }

    pub fn slidingLayerCount(self: Config) u32 {
        var n: u32 = 0;
        for (self.layer_types[0..self.num_hidden_layers]) |k| n += @intFromBool(k == .sliding);
        return n;
    }

    pub fn sparseLayerCount(self: Config) u32 {
        var n: u32 = 0;
        for (0..self.num_hidden_layers) |l| n += @intFromBool(self.isSparseLayer(l));
        return n;
    }

    pub fn moeLayerCount(self: Config) u32 {
        if (!self.use_moe) return 0;
        var n: u32 = 0;
        for (self.moe_layers[0..self.num_hidden_layers]) |m| n += @intFromBool(m);
        return n;
    }

    /// First MoE layer index, or `num_hidden_layers` when the model is all-dense.
    pub fn firstMoeLayer(self: Config) u32 {
        if (!self.use_moe) return self.num_hidden_layers;
        for (0..self.num_hidden_layers) |l| if (self.moe_layers[l]) return @intCast(l);
        return self.num_hidden_layers;
    }

    /// Exclusive end of MoE layers (last MoE layer + 1), or `firstMoeLayer()` when all-dense.
    pub fn moeLayerEndExcl(self: Config) u32 {
        if (!self.use_moe) return self.num_hidden_layers;
        var end = self.firstMoeLayer();
        for (0..self.num_hidden_layers) |l| if (self.moe_layers[l]) {
            end = @intCast(l + 1);
        };
        return end;
    }

    /// Whether the MoE layers form a single contiguous interval `[firstMoeLayer(), moeLayerEndExcl())`.
    pub fn hasContiguousMoeRange(self: Config) bool {
        return self.moeLayerEndExcl() - self.firstMoeLayer() == self.moeLayerCount();
    }

    pub fn gqaRatio(self: Config) u32 {
        return self.num_attention_heads / self.num_attention_groups;
    }

    pub fn qSize(self: Config) u32 {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn kvSize(self: Config) u32 {
        return self.num_attention_groups * self.head_dim;
    }

    pub fn eosSlice(self: *const Config) []const u32 {
        return self.eos_token_ids[0..self.num_eos_tokens];
    }
};

pub const Error = error{UnsupportedStep5Config};

/// Parses a Step-5 config from `text` (`text_config` for `step5_vl`, or `root` for text-only `step5`) and `root`.
pub fn parse(text: std.json.ObjectMap, root: std.json.ObjectMap) Error!Config {
    var c: Config = .{};
    c.vocab_size = try uint(u32, text, "vocab_size");
    c.hidden_size = try uint(u32, text, "hidden_size");
    c.intermediate_size = try uint(u32, text, "intermediate_size");
    c.num_hidden_layers = try uint(u32, text, "num_hidden_layers");
    if (c.vocab_size == 0 or c.hidden_size == 0 or c.intermediate_size == 0 or c.num_hidden_layers == 0 or c.num_hidden_layers > max_layers or c.hidden_size % 32 != 0)
        return refuse("core geometry (vocab {d}, hidden {d}, inter {d}, layers {d})", .{ c.vocab_size, c.hidden_size, c.intermediate_size, c.num_hidden_layers });

    c.num_nextn_predict_layers = if (field(text, "num_nextn_predict_layers") != null) try uint(u32, text, "num_nextn_predict_layers") else 0;
    if (c.num_nextn_predict_layers > max_mtp_layers)
        return refuse("num_nextn_predict_layers {d} exceeds max_mtp_layers {d}", .{ c.num_nextn_predict_layers, max_mtp_layers });
    const total_layers = std.math.add(u32, c.num_hidden_layers, c.num_nextn_predict_layers) catch return refuse("num_hidden_layers + num_nextn_predict_layers overflows u32", .{});
    if (total_layers > max_layers)
        return refuse("total layers {d} exceeds max_layers {d}", .{ total_layers, max_layers });

    c.rms_norm_eps = @floatCast(try num(text, "rms_norm_eps"));
    if (!std.math.isFinite(c.rms_norm_eps) or !(c.rms_norm_eps > 0)) return refuse("rms_norm_eps {d}", .{c.rms_norm_eps});

    c.fp32_residual_connection = try optBool(text, "fp32_residual_connection", true);
    if (!c.fp32_residual_connection) return refuse("fp32_residual_connection is false", .{});
    if (field(text, "norm_dtype") != null and !std.mem.eql(u8, try str(text, "norm_dtype"), "float32"))
        return refuse("norm_dtype is not float32", .{});
    if (field(text, "att_impl_type") != null and !std.mem.eql(u8, try str(text, "att_impl_type"), "GQA"))
        return refuse("att_impl_type is not GQA", .{});
    if (try optBool(text, "tie_word_embeddings", false)) return refuse("tie_word_embeddings is on", .{});

    c.max_position_embeddings = if (field(text, "max_position_embeddings") != null)
        try uint(u32, text, "max_position_embeddings")
    else if (field(text, "max_seq_len") != null)
        try uint(u32, text, "max_seq_len")
    else
        return refuse("missing max_position_embeddings", .{});
    if (c.max_position_embeddings == 0) return refuse("max_position_embeddings is 0", .{});

    // Attention geometry (GQA across all layers).
    c.num_attention_heads = try uint(u32, text, "num_attention_heads");
    c.num_attention_groups = if (field(text, "num_attention_groups") != null)
        try uint(u32, text, "num_attention_groups")
    else
        try uint(u32, text, "num_key_value_heads");
    if (field(text, "num_key_value_heads") != null and (try uint(u32, text, "num_key_value_heads")) != c.num_attention_groups)
        return refuse("num_key_value_heads disagrees with num_attention_groups", .{});
    c.head_dim = try uint(u32, text, "head_dim");
    if (c.num_attention_heads == 0 or c.num_attention_groups == 0 or c.head_dim == 0 or c.head_dim % 2 != 0 or c.num_attention_heads % c.num_attention_groups != 0)
        return refuse("attention geometry (heads {d}, groups {d}, head_dim {d})", .{ c.num_attention_heads, c.num_attention_groups, c.head_dim });
    if (field(text, "num_sliding_attention_heads") != null and (try uint(u32, text, "num_sliding_attention_heads")) != c.num_attention_heads)
        return refuse("num_sliding_attention_heads disagrees with num_attention_heads", .{});
    if (field(text, "head_dim_full_attention") != null and (try uint(u32, text, "head_dim_full_attention")) != c.head_dim)
        return refuse("head_dim_full_attention disagrees with head_dim", .{});
    if (field(text, "head_dim_sliding_attention") != null and (try uint(u32, text, "head_dim_sliding_attention")) != c.head_dim)
        return refuse("head_dim_sliding_attention disagrees with head_dim", .{});
    if (field(text, "num_attention_groups_full_attention") != null and (try uint(u32, text, "num_attention_groups_full_attention")) != c.num_attention_groups)
        return refuse("num_attention_groups_full_attention disagrees with num_attention_groups", .{});
    if (field(text, "num_attention_groups_sliding_attention") != null and (try uint(u32, text, "num_attention_groups_sliding_attention")) != c.num_attention_groups)
        return refuse("num_attention_groups_sliding_attention disagrees with num_attention_groups", .{});

    c.use_head_wise_attn_gate = try optBool(text, "use_head_wise_attn_gate", true);

    // Per-layer schedules: checkpoints include trailing MTP entries (length = num_hidden_layers + num_nextn_predict_layers),
    // while stripped or tiny configs may provide only `num_hidden_layers` entries.
    const types = try list(text, "layer_types");
    if (types.len != c.num_hidden_layers and types.len != total_layers)
        return refuse("layer_types length {d} is neither {d} nor {d}", .{ types.len, c.num_hidden_layers, total_layers });
    for (types, 0..) |t, l| {
        if (t != .string) return refuse("layer_types[{d}] is not a string", .{l});
        const kind: LayerKind = if (std.mem.eql(u8, t.string, "sliding_attention"))
            .sliding
        else if (std.mem.eql(u8, t.string, "full_attention"))
            .full
        else
            return refuse("layer_types[{d}] is {s}", .{ l, t.string });
        if (l < total_layers) c.layer_types[l] = kind;
    }

    const mtp_fallback_layer: ?usize = blk: {
        for (0..c.num_hidden_layers) |l| {
            if (c.layer_types[l] == .sliding) break :blk l;
        }
        break :blk null;
    };

    if (field(text, "sliding_window") != null) {
        c.sliding_window = try uint(u32, text, "sliding_window");
    }
    if (c.slidingLayerCount() > 0 and c.sliding_window == 0) return refuse("sliding_window is 0 with sliding layers", .{});

    // Per-layer or scalar rope_theta.
    const rt = field(text, "rope_theta") orelse return refuse("missing rope_theta", .{});
    switch (rt) {
        .integer, .float => {
            const theta = try numVal(rt, "rope_theta");
            if (!std.math.isFinite(theta) or !(theta > 0)) return refuse("rope_theta {d}", .{theta});
            for (0..total_layers) |l| c.rope_theta[l] = theta;
        },
        .array => |arr| {
            if (arr.items.len != c.num_hidden_layers and arr.items.len != total_layers)
                return refuse("rope_theta length {d} is neither {d} nor {d}", .{ arr.items.len, c.num_hidden_layers, total_layers });
            for (arr.items, 0..) |v, l| {
                const theta = try numVal(v, "rope_theta");
                if (!std.math.isFinite(theta) or !(theta > 0)) return refuse("rope_theta[{d}] {d}", .{ l, theta });
                if (l < total_layers) c.rope_theta[l] = theta;
            }
            if (arr.items.len == c.num_hidden_layers) {
                if (mtp_fallback_layer) |ref| {
                    for (c.num_hidden_layers..total_layers) |l| c.rope_theta[l] = c.rope_theta[ref];
                }
            }
        },
        else => return refuse("rope_theta is not a number or list", .{}),
    }

    // Per-layer partial_rotary_factors (required whenever any full_attention layer exists).
    if (field(text, "partial_rotary_factors")) |prf| {
        if (prf != .array) return refuse("partial_rotary_factors is not a list", .{});
        if (prf.array.items.len != c.num_hidden_layers and prf.array.items.len != total_layers)
            return refuse("partial_rotary_factors length {d} is neither {d} nor {d}", .{ prf.array.items.len, c.num_hidden_layers, total_layers });
        for (prf.array.items, 0..) |v, l| {
            const f = try numVal(v, "partial_rotary_factors");
            if (!std.math.isFinite(f) or !(f > 0.0) or f > 1.0) return refuse("partial_rotary_factors[{d}] {d}", .{ l, f });
            if (l < total_layers) {
                c.partial_rotary_factors[l] = f;
                if (c.rotarySpan(l) == 0) return refuse("partial_rotary_factors[{d}] rounds to 0 rotary dims", .{l});
            }
        }
        if (prf.array.items.len == c.num_hidden_layers) {
            if (mtp_fallback_layer) |ref| {
                for (c.num_hidden_layers..total_layers) |l| c.partial_rotary_factors[l] = c.partial_rotary_factors[ref];
            }
        }
    } else if (c.fullLayerCount() > 0) {
        return refuse("missing partial_rotary_factors with full_attention layers", .{});
    }

    c.rope_scaling = try parseRopeScaling(text, c.max_position_embeddings);
    c.sparse_config = try parseSparseConfig(text, c);

    // MoE layer placement & geometry (parsed before SwiGLU limits so MoE configs require explicit clamp limits).
    try parseMoe(text, &c);
    try parseSwigluLimits(text, "swiglu_limits", &c.swiglu_limits, c.num_hidden_layers, total_layers, mtp_fallback_layer, c.use_moe);
    try parseSwigluLimits(text, "swiglu_limits_shared", &c.swiglu_limits_shared, c.num_hidden_layers, total_layers, mtp_fallback_layer, c.use_moe);

    // Special tokens (text_config first, falling back to root).
    c.bos_token_id = if (field(text, "bos_token_id") != null)
        try uint(u32, text, "bos_token_id")
    else if (field(root, "bos_token_id") != null)
        try uint(u32, root, "bos_token_id")
    else
        0;
    if (c.bos_token_id >= c.vocab_size) return refuse("bos_token_id {d} past vocab_size {d}", .{ c.bos_token_id, c.vocab_size });

    try parseEos(text, root, &c);

    // Optional vision tower & VL token metadata.
    c.vision_config = try parseVision(root, c);
    if (c.vision_config == null and field(root, "vision_quant") != null)
        return refuse("vision_quant without a vision_config", .{});
    if (c.vision_config != null) {
        c.image_token_id = if (field(root, "image_token_id") != null) try uint(u32, root, "image_token_id") else 128001;
        c.image_token_len = if (field(root, "image_token_len") != null) try uint(u32, root, "image_token_len") else 169;
        c.patch_token_len = if (field(root, "patch_token_len") != null) try uint(u32, root, "patch_token_len") else 81;
        if (c.image_token_len == 0 or c.patch_token_len == 0)
            return refuse("image_token_len {d}, patch_token_len {d}", .{ c.image_token_len, c.patch_token_len });
        if (c.image_token_id >= c.vocab_size)
            return refuse("image_token_id {d} past vocab_size {d}", .{ c.image_token_id, c.vocab_size });
    }

    return c;
}

/// Parses a complete `config.json` document (either `step5_vl` with nested `text_config`, or flat text-only `step5`).
pub fn parseSlice(allocator: std.mem.Allocator, json: []const u8) (Error || std.json.ParseError(std.json.Scanner) || error{OutOfMemory})!Config {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return refuse("config.json is not an object", .{});
    const root = parsed.value.object;
    if (field(root, "text_config")) |tc| {
        if (tc != .object) return refuse("text_config is not an object", .{});
        return parse(tc.object, root);
    }
    if (field(root, "model_type")) |mt| {
        if (mt != .string) return refuse("model_type is not a string", .{});
        if (!std.mem.eql(u8, mt.string, "step5") and !std.mem.eql(u8, mt.string, "step5_vl"))
            return refuse("unsupported model_type {s}", .{mt.string});
    }
    return parse(root, root);
}

/// Parses a complete `config.json` using the testing allocator (or `c_allocator` in `*_test.o` units).
pub fn parseText(json: []const u8) !Config {
    const a = if (@import("builtin").is_test) std.testing.allocator else std.heap.c_allocator;
    return parseSlice(a, json);
}

/// Populates the shared `ModelConfig` fields from a Step-5 config JSON; the Cooler forward reads `step5_config.of(config)`.
pub fn parseFamily(config: anytype, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    const c = try parse(cfg_obj, root);
    config.model_type = "step5_vl";
    config.weight_prefix = "";
    config.bos_token_id = c.bos_token_id;
    config.text_prompt_bos = c.bos_token_id;
    config.hidden_act = .silu;
    config.first_k_dense_replace = c.firstMoeLayer();
    config.last_moe_layer_excl = @intCast(c.moeLayerEndExcl());
    config.moe_layer_count = c.moeLayerCount();
    config.num_experts = c.moe_num_experts;
    config.num_experts_per_tok = c.moe_top_k;
    config.moe_intermediate_size = c.moe_intermediate_size;
    config.expert_hidden = c.hidden_size;
    config.expert_layout = .bf16_split;
    config.expert_key_prefix = "model.layers.";
    config.expert_union_within_cache = true;
    config.has_vision = c.vision_config != null;
    if (c.vision_config) |v| {
        config.qv_depth = v.layers;
        config.qv_hidden = v.width;
        config.qv_heads = v.heads;
        config.qv_head_dim = v.headDim();
        config.qv_intermediate = v.mlp_inter;
        config.qv_out_hidden = v.out_hidden;
        config.qv_patch = v.patch_size;
        config.qv_merge = v.downsampler_stride;
        config.qv_temporal_patch = 1;
    }
    if (@hasField(@TypeOf(config.*), "num_key_value_heads")) {
        config.num_key_value_heads = c.num_attention_groups;
    }
    if (@hasField(@TypeOf(config.*), "rope_theta")) {
        config.rope_theta = @floatCast(c.rope_theta[0]);
    }
    if (@hasDecl(@TypeOf(config.*), "mergeEosTokens")) {
        config.mergeEosTokens(c.eosSlice());
    }
    if (c.vision_config != null and @hasField(@TypeOf(config.*), "image_token_id")) {
        config.image_token_id = c.image_token_id;
    }
    if (@hasDecl(@TypeOf(config.*), "setOwnConfig")) {
        config.setOwnConfig(c);
    }
    config.serve_defaults = Config.serveDefaults(@TypeOf(config.serve_defaults));
}

pub fn of(c: *const ModelConfig) ?Config {
    return if (c.ownConfig(Config)) |p| p.* else null;
}

pub fn ofPtr(c: *const ModelConfig) ?*const Config {
    return c.ownConfig(Config);
}

pub fn ofMut(c: *ModelConfig) ?*Config {
    return c.ownConfigMut(Config);
}

pub fn set(c: *ModelConfig, v: ?Config) void {
    if (v) |val| c.setOwnConfig(val) else c.clearOwnConfig();
}

/// Step-5 recommended sampling defaults (`README.md`: temperature 1.0, top_p 0.95, top_k 0) when a pack ships none.
pub fn samplingDefaults(config: anytype) void {
    if (config.gen_temperature == null) config.gen_temperature = 1.0;
    if (config.gen_top_p == null) config.gen_top_p = 0.95;
}

fn parseSwigluLimits(text: std.json.ObjectMap, key: []const u8, dst: *[max_layers]f32, n_layers: u32, total_layers: u32, mtp_fallback: ?usize, required: bool) Error!void {
    const v = field(text, key) orelse {
        if (required) return refuse("missing {s}", .{key});
        return;
    };
    switch (v) {
        .integer, .float => {
            const lim: f32 = @floatCast(try numVal(v, key));
            if (!std.math.isFinite(lim) or !(lim > 0)) return refuse("{s} {d}", .{ key, lim });
            for (0..total_layers) |l| dst[l] = lim;
        },
        .array => |arr| {
            if (arr.items.len == 0) return refuse("{s} is empty", .{key});
            if (arr.items.len != n_layers and arr.items.len != total_layers)
                return refuse("{s} length {d} is neither {d} nor {d}", .{ key, arr.items.len, n_layers, total_layers });
            for (arr.items, 0..) |item, l| {
                const lim: f32 = @floatCast(try numVal(item, key));
                if (!std.math.isFinite(lim) or !(lim > 0)) return refuse("{s}[{d}] {d}", .{ key, l, lim });
                if (l < total_layers) dst[l] = lim;
            }
            if (arr.items.len == n_layers) {
                if (mtp_fallback) |ref| {
                    for (n_layers..total_layers) |l| dst[l] = dst[ref];
                }
            }
        },
        else => return refuse("{s} is not a number or list", .{key}),
    }
}

fn parseRopeScaling(text: std.json.ObjectMap, max_pos: u32) Error!?RopeScaling {
    const rs_val = field(text, "rope_scaling") orelse return null;
    if (rs_val != .object) return refuse("rope_scaling is not an object", .{});
    const rs = rs_val.object;
    const kind = if (field(rs, "rope_type") != null)
        try str(rs, "rope_type")
    else
        try str(rs, "type");
    if (!std.mem.eql(u8, kind, "llama3")) return refuse("rope_scaling.rope_type is {s}, expected llama3", .{kind});
    const factor = if (field(rs, "factor") != null) try num(rs, "factor") else 1.0;
    const low = if (field(rs, "low_freq_factor") != null) try num(rs, "low_freq_factor") else 1.0;
    const high = if (field(rs, "high_freq_factor") != null) try num(rs, "high_freq_factor") else 32.0;
    const orig = if (field(rs, "original_max_position_embeddings") != null) try uint(u32, rs, "original_max_position_embeddings") else max_pos;
    if (!std.math.isFinite(factor) or !(factor > 0) or !std.math.isFinite(low) or !(low > 0) or !std.math.isFinite(high) or !(high >= low) or orig == 0)
        return refuse("rope_scaling geometry (factor {d}, low {d}, high {d}, orig {d})", .{ factor, low, high, orig });
    var full_only = false;
    if (field(text, "yarn_only_types")) |yot| {
        if (yot != .array) return refuse("yarn_only_types is not a list", .{});
        var saw_full = false;
        var saw_sliding = false;
        for (yot.array.items) |item| {
            if (item != .string) return refuse("yarn_only_types entry is not a string", .{});
            if (std.mem.eql(u8, item.string, "full_attention")) {
                saw_full = true;
            } else if (std.mem.eql(u8, item.string, "sliding_attention")) {
                saw_sliding = true;
            } else return refuse("yarn_only_types entry {s}", .{item.string});
        }
        if (saw_full and !saw_sliding) full_only = true;
        if (!saw_full and saw_sliding) return refuse("yarn_only_types names only sliding_attention", .{});
    }
    return .{
        .factor = factor,
        .low_freq_factor = low,
        .high_freq_factor = high,
        .original_max_position_embeddings = orig,
        .full_only = full_only,
    };
}

fn parseSparseConfig(text: std.json.ObjectMap, c: Config) Error!SparseConfig {
    const sc_val = field(text, "sparse_config") orelse return .{ .enabled = false };
    if (sc_val != .object) return refuse("sparse_config is not an object", .{});
    const sc = sc_val.object;
    const enabled = try optBool(sc, "enabled", true);
    if (!enabled) return .{ .enabled = false };

    var out: SparseConfig = .{
        .enabled = true,
        .proxy_dim = try uint(u32, sc, "proxy_dim"),
        .rope_dim = try uint(u32, sc, "sparse_indexer_rope_dim"),
        .use_rope = try optBool(sc, "sparse_indexer_use_rope", true),
        .num_heads = try uint(u32, sc, "sparse_indexer_num_heads"),
        .num_k_heads = if (field(sc, "sparse_indexer_num_k_heads") != null) try uint(u32, sc, "sparse_indexer_num_k_heads") else 1,
        .num_provider_groups = try uint(u32, sc, "num_provider_groups"),
        .topk = try uint(u32, sc, "topk"),
        .region_block_size = try uint(u32, sc, "region_block_size"),
        .apply_to_full = true,
        .apply_to_sliding = false,
    };
    if (out.proxy_dim == 0 or out.num_heads == 0 or out.num_k_heads != 1 or out.num_provider_groups != c.num_attention_groups or
        out.num_heads % out.num_provider_groups != 0 or out.topk == 0 or
        out.region_block_size == 0 or out.region_block_size > 16 or 16 % out.region_block_size != 0 or
        out.rope_dim == 0 or out.rope_dim > out.proxy_dim or out.rope_dim % 2 != 0)
        return refuse("sparse_config geometry (proxy {d}, rope {d}, heads {d}, groups {d}, topk {d}, block {d})", .{ out.proxy_dim, out.rope_dim, out.num_heads, out.num_provider_groups, out.topk, out.region_block_size });

    if (field(sc, "sparse_indexer_q_norm_type") != null and !std.mem.eql(u8, try str(sc, "sparse_indexer_q_norm_type"), "rmsnorm"))
        return refuse("sparse_indexer_q_norm_type is not rmsnorm", .{});
    if (field(sc, "sparse_indexer_k_norm_type") != null and !std.mem.eql(u8, try str(sc, "sparse_indexer_k_norm_type"), "layernorm"))
        return refuse("sparse_indexer_k_norm_type is not layernorm", .{});
    if (field(sc, "sparse_indexer_csa_z_norm_type") != null and !std.mem.eql(u8, try str(sc, "sparse_indexer_csa_z_norm_type"), "none"))
        return refuse("sparse_indexer_csa_z_norm_type is not none", .{});
    if (field(sc, "compression_method") != null and !std.mem.eql(u8, try str(sc, "compression_method"), "csa_block_compress"))
        return refuse("compression_method is not csa_block_compress", .{});
    if (field(sc, "attention_impl") != null and !std.mem.eql(u8, try str(sc, "attention_impl"), "sparse_gqa"))
        return refuse("attention_impl is not sparse_gqa", .{});

    if (field(sc, "apply_to_layer_types")) |at| {
        if (at != .array) return refuse("sparse_config.apply_to_layer_types is not a list", .{});
        out.apply_to_full = false;
        out.apply_to_sliding = false;
        for (at.array.items) |item| {
            if (item != .string) return refuse("sparse_config.apply_to_layer_types entry is not a string", .{});
            if (std.mem.eql(u8, item.string, "full_attention")) {
                out.apply_to_full = true;
            } else if (std.mem.eql(u8, item.string, "sliding_attention")) {
                out.apply_to_sliding = true;
            } else return refuse("sparse_config.apply_to_layer_types entry {s}", .{item.string});
        }
    }
    if (!out.apply_to_full or out.apply_to_sliding)
        return refuse("sparse_config.apply_to_layer_types must apply to full_attention only", .{});
    return out;
}

fn parseMoe(text: std.json.ObjectMap, c: *Config) Error!void {
    const has_list = field(text, "moe_layer_list") != null;
    const has_enum = field(text, "moe_layers_enum") != null;
    c.use_moe = try optBool(text, "use_moe", has_list or has_enum);
    if (!c.use_moe) return;

    if (has_list) {
        const items = try list(text, "moe_layer_list");
        for (items, 0..) |v, i| {
            if (v != .integer) return refuse("moe_layer_list[{d}] is not an integer", .{i});
            const l = std.math.cast(u32, v.integer) orelse return refuse("moe_layer_list[{d}] out of range", .{i});
            if (l >= c.num_hidden_layers) return refuse("moe_layer_list[{d}] ({d}) past num_hidden_layers ({d})", .{ i, l, c.num_hidden_layers });
            if (c.moe_layers[l]) return refuse("moe_layer_list names layer {d} twice", .{l});
            c.moe_layers[l] = true;
        }
        if (has_enum) {
            var enum_set: [max_layers]bool = @splat(false);
            try parseMoeEnum(try str(text, "moe_layers_enum"), &enum_set, c.num_hidden_layers);
            for (0..c.num_hidden_layers) |l| if (enum_set[l] != c.moe_layers[l])
                return refuse("moe_layers_enum disagrees with moe_layer_list at layer {d}", .{l});
        }
    } else if (has_enum) {
        try parseMoeEnum(try str(text, "moe_layers_enum"), &c.moe_layers, c.num_hidden_layers);
    }

    if (c.moeLayerCount() == 0) {
        c.use_moe = false;
        return;
    }
    if (!c.hasContiguousMoeRange())
        return refuse("MoE layers [{d}..{d}) are not contiguous (count {d})", .{ c.firstMoeLayer(), c.moeLayerEndExcl(), c.moeLayerCount() });

    c.moe_num_experts = try uint(u32, text, "moe_num_experts");
    c.moe_top_k = try uint(u32, text, "moe_top_k");
    if (field(text, "num_experts_per_tok") != null and (try uint(u32, text, "num_experts_per_tok")) != c.moe_top_k)
        return refuse("num_experts_per_tok disagrees with moe_top_k", .{});
    c.moe_intermediate_size = try uint(u32, text, "moe_intermediate_size");
    c.share_expert_dim = try uint(u32, text, "share_expert_dim");
    c.moe_router_scaling_factor = @floatCast(try num(text, "moe_router_scaling_factor"));
    c.norm_expert_weight = try optBool(text, "norm_expert_weight", true);
    c.use_moe_router_bias = try optBool(text, "use_moe_router_bias", true);
    c.need_fp32_gate = try optBool(text, "need_fp32_gate", true);

    if (c.moe_num_experts == 0 or c.moe_num_experts > 1024 or c.moe_top_k == 0 or c.moe_top_k > c.moe_num_experts or
        c.moe_intermediate_size == 0 or c.share_expert_dim == 0 or !std.math.isFinite(c.moe_router_scaling_factor) or !(c.moe_router_scaling_factor > 0))
        return refuse("MoE geometry (experts {d}, top_k {d}, inter {d}, shared {d})", .{ c.moe_num_experts, c.moe_top_k, c.moe_intermediate_size, c.share_expert_dim });
    if (!c.norm_expert_weight) return refuse("norm_expert_weight is false", .{});
    if (!c.use_moe_router_bias) return refuse("use_moe_router_bias is false", .{});
}

fn parseMoeEnum(s: []const u8, dst: *[max_layers]bool, n_layers: u32) Error!void {
    var it = std.mem.tokenizeAny(u8, s, ", \t\r\n");
    while (it.next()) |tok| {
        const l = std.fmt.parseInt(u32, tok, 10) catch return refuse("moe_layers_enum invalid index {s}", .{tok});
        if (l >= n_layers) return refuse("moe_layers_enum index {d} past num_hidden_layers {d}", .{ l, n_layers });
        if (dst[l]) return refuse("moe_layers_enum names layer {d} twice", .{l});
        dst[l] = true;
    }
}

fn parseEos(text: std.json.ObjectMap, root: std.json.ObjectMap, c: *Config) Error!void {
    const v = field(text, "eos_token_id") orelse field(root, "eos_token_id") orelse
        return refuse("missing eos_token_id", .{});
    switch (v) {
        .integer => |i| {
            const id = std.math.cast(u32, i) orelse return refuse("eos_token_id out of range", .{});
            if (id >= c.vocab_size) return refuse("eos_token_id {d} past vocab_size {d}", .{ id, c.vocab_size });
            c.eos_token_ids[0] = id;
            c.num_eos_tokens = 1;
        },
        .array => |arr| {
            if (arr.items.len == 0 or arr.items.len > max_eos) return refuse("eos_token_id has {d} entries", .{arr.items.len});
            for (arr.items, 0..) |item, idx| {
                if (item != .integer) return refuse("eos_token_id[{d}] is not an integer", .{idx});
                const id = std.math.cast(u32, item.integer) orelse return refuse("eos_token_id[{d}] out of range", .{idx});
                if (id >= c.vocab_size) return refuse("eos_token_id[{d}] ({d}) past vocab_size {d}", .{ idx, id, c.vocab_size });
                c.eos_token_ids[idx] = id;
            }
            c.num_eos_tokens = @intCast(arr.items.len);
        },
        else => return refuse("eos_token_id is not an integer or list", .{}),
    }
}

fn parseVision(root: std.json.ObjectMap, c: Config) Error!?VisionConfig {
    const vc = field(root, "vision_config") orelse return null;
    if (vc != .object) return refuse("vision_config is not an object", .{});
    const v = vc.object;
    if (field(v, "model_type") != null and !std.mem.eql(u8, try str(v, "model_type"), "perception_encoder"))
        return refuse("vision_config.model_type is not perception_encoder", .{});
    if (field(v, "hidden_act") != null and !std.mem.eql(u8, try str(v, "hidden_act"), "quick_gelu"))
        return refuse("vision_config.hidden_act is not quick_gelu", .{});
    if (field(root, "vision_select_layer")) |vsl| {
        if (vsl != .integer or vsl.integer != -1) return refuse("vision_select_layer is not -1", .{});
    }
    if (field(root, "understand_projector_stride")) |ups| {
        if (ups != .integer or ups.integer != 2) return refuse("understand_projector_stride is not 2", .{});
    }

    const width = try uint(u32, v, "width");
    const layers = try uint(u32, v, "layers");
    const heads = try uint(u32, v, "heads");
    const patch = try uint(u32, v, "patch_size");
    const image_size = try uint(u32, v, "image_size");
    const num_channels = if (field(v, "num_channels") != null) try uint(u32, v, "num_channels") else 3;
    if (width == 0 or layers == 0 or heads == 0 or patch == 0 or image_size == 0 or num_channels != 3 or
        width % heads != 0 or image_size % patch != 0 or (width / heads) % 4 != 0)
        return refuse("vision geometry (width {d}, layers {d}, heads {d}, patch {d}, image {d})", .{ width, layers, heads, patch, image_size });

    const mlp_inter: u32 = if (field(v, "mlp_ratio") != null) blk: {
        const ratio = try num(v, "mlp_ratio");
        if (!std.math.isFinite(ratio) or !(ratio > 0)) return refuse("vision_config.mlp_ratio {d}", .{ratio});
        const scaled = @round(@as(f64, @floatFromInt(width)) * ratio);
        if (!std.math.isFinite(scaled) or scaled < 1.0 or scaled > @as(f64, @floatFromInt(std.math.maxInt(u32))))
            return refuse("vision_config.mlp_ratio out of range", .{});
        break :blk @intFromFloat(scaled);
    } else if (field(v, "intermediate_size") != null)
        try uint(u32, v, "intermediate_size")
    else if (width == 1536)
        8960
    else blk: {
        // The default is the tower's own 8960/1536 ratio; a width whose product
        // leaves the u32 range would trap in `@intFromFloat`, so refuse it first.
        const scaled = @round(@as(f64, @floatFromInt(width)) * (8960.0 / 1536.0));
        if (!std.math.isFinite(scaled) or scaled < 1.0 or scaled > @as(f64, @floatFromInt(std.math.maxInt(u32))))
            return refuse("vision mlp_inter out of range", .{});
        break :blk @intFromFloat(scaled);
    };
    if (mlp_inter == 0) return refuse("vision mlp_inter is 0", .{});

    const ln_eps: f32 = if (field(v, "layer_norm_eps") != null) @floatCast(try num(v, "layer_norm_eps")) else 1e-5;
    const ls_init: f32 = if (field(v, "ls_init_value") != null) @floatCast(try num(v, "ls_init_value")) else 0.1;
    const rope_theta: f64 = if (field(v, "rope_theta") != null) try num(v, "rope_theta") else 10000.0;
    if (!std.math.isFinite(ln_eps) or !(ln_eps > 0) or !std.math.isFinite(ls_init) or !(ls_init > 0) or !std.math.isFinite(rope_theta) or !(rope_theta > 0))
        return refuse("vision norm/layerscale/rope parameters", .{});

    const use_cls = if (field(v, "use_cls_token") != null)
        try optBool(v, "use_cls_token", false)
    else
        try optBool(v, "ues_cls_token", false);
    const use_ln_pre = try optBool(v, "use_ln_pre", true);
    const use_ln_post = try optBool(v, "use_ln_post", false);
    const use_abs_posemb = try optBool(v, "use_abs_posemb", true);
    const use_rope2d = try optBool(v, "use_rope2d", true);
    if (use_cls or !use_ln_pre or use_ln_post or !use_abs_posemb or !use_rope2d)
        return refuse("unsupported vision flags (cls={}, ln_pre={}, ln_post={}, abs={}, rope2d={})", .{ use_cls, use_ln_pre, use_ln_post, use_abs_posemb, use_rope2d });

    var out: VisionConfig = .{
        .image_size = image_size,
        .patch_size = patch,
        .width = width,
        .layers = layers,
        .heads = heads,
        .num_channels = num_channels,
        .mlp_inter = mlp_inter,
        .layer_norm_eps = ln_eps,
        .ls_init_value = ls_init,
        .use_cls_token = use_cls,
        .use_ln_pre = use_ln_pre,
        .use_ln_post = use_ln_post,
        .use_abs_posemb = use_abs_posemb,
        .use_rope2d = use_rope2d,
        .rope_theta = rope_theta,
        .out_hidden = c.hidden_size,
        .projector_bias = try optBool(root, "projector_bias", false),
        .downsampler_stride = 4,
    };
    out.quant = try parseVisionQuant(root, out);
    return out;
}

/// Optional `vision_quant`: `{"format": "affine", "bits": 8, "group_size": <visionGroup>, "bf16_kept": [...]}`.
fn parseVisionQuant(root: std.json.ObjectMap, v: VisionConfig) Error!?VisionQuant {
    const q = field(root, "vision_quant") orelse return null;
    if (q != .object) return refuse("vision_quant is not an object", .{});
    if (!std.mem.eql(u8, try str(q.object, "format"), "affine")) return refuse("vision_quant.format is not affine", .{});
    const bits = try uint(u32, q.object, "bits");
    if (bits != 8) return refuse("vision_quant.bits {d} is not 8", .{bits});
    const group = try uint(u32, q.object, "group_size");
    if (visionGroup(v.width) != group) return refuse("vision_quant.group_size {d} is not the tower's group", .{group});
    const kept = try list(q.object, "bf16_kept");
    for (kept, 0..) |k, i| {
        if (k != .object) return refuse("vision_quant.bf16_kept holds a non-object", .{});
        const name = try str(k.object, "tensor");
        if ((try str(k.object, "reason")).len == 0) return refuse("vision_quant.bf16_kept {s} gives no reason", .{name});
        if (!census.visionKept(v, name)) return refuse("vision_quant.bf16_kept names {s}, which is not kept BF16", .{name});
        for (kept[0..i]) |prev| if (std.mem.eql(u8, try str(prev.object, "tensor"), name))
            return refuse("vision_quant.bf16_kept names {s} twice", .{name});
    }
    const want: usize = if (v.mlp_inter % group != 0) v.layers else 0;
    if (kept.len != want) return refuse("vision_quant.bf16_kept names {d} tensors, expected {d}", .{ kept.len, want });
    return .{ .bits = bits, .group = group };
}

fn refuse(comptime fmt: []const u8, args: anytype) Error {
    if (!@import("build_options").test_seams) log.err("step5: " ++ fmt ++ "\n", args);
    return error.UnsupportedStep5Config;
}

fn field(o: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = o.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn optBool(o: std.json.ObjectMap, key: []const u8, default: bool) Error!bool {
    const v = field(o, key) orelse return default;
    if (v != .bool) return refuse("{s} is not a bool", .{key});
    return v.bool;
}

fn uint(comptime T: type, o: std.json.ObjectMap, key: []const u8) Error!T {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .integer) return refuse("{s} is not an integer", .{key});
    return std.math.cast(T, v.integer) orelse refuse("{s} is out of range", .{key});
}

fn numVal(v: std.json.Value, key: []const u8) Error!f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => refuse("{s} is not a number", .{key}),
    };
}

fn num(o: std.json.ObjectMap, key: []const u8) Error!f64 {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    return numVal(v, key);
}

fn str(o: std.json.ObjectMap, key: []const u8) Error![]const u8 {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .string) return refuse("{s} is not a string", .{key});
    return v.string;
}

fn list(o: std.json.ObjectMap, key: []const u8) Error![]const std.json.Value {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .array) return refuse("{s} is not a list", .{key});
    return v.array.items;
}

const testing = std.testing;

/// Builds the full 92-layer (+ 3 MTP) Step-5-Preview release `config.json` text for self-contained host tests.
pub fn allocReleaseConfigJson(allocator: std.mem.Allocator) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    try w.writeAll(
        \\{"architectures":["Step5ForConditionalGeneration"],"model_type":"step5_vl",
        \\"im_end_token":"<im_end>","im_patch_token":"<im_patch>","im_start_token":"<im_start>",
        \\"image_token_len":169,"patch_token_len":81,"image_token_id":128001,
        \\"understand_projector_stride":2,"use_im_start_end":"true","vision_select_layer":-1,"projector_bias":false,
        \\"vision_config":{"model_type":"perception_encoder","image_size":728,"patch_size":14,"width":1536,"layers":47,"heads":16,
        \\"pool_type":"none","output_dim":null,"use_cls_token":false,"ls_init_value":0.1,"use_ln_post":false,"hidden_act":"quick_gelu"},
        \\"text_config":{"architectures":["Step5ForCausalLM"],"model_type":"step5","att_impl_type":"GQA","torch_dtype":"bfloat16","norm_dtype":"float32",
        \\"bos_token_id":0,"eos_token_id":[1,2],"hidden_size":4096,"intermediate_size":13824,"num_hidden_layers":92,"vocab_size":128896,
        \\"rms_norm_eps":1e-05,"fp32_residual_connection":true,"num_attention_heads":64,"num_attention_groups":4,
        \\"num_sliding_attention_heads":64,"head_dim":192,"head_dim_full_attention":192,"head_dim_sliding_attention":192,
        \\"num_attention_groups_full_attention":4,"num_attention_groups_sliding_attention":4,"sliding_window":512,
        \\"use_head_wise_attn_gate":true,"num_nextn_predict_layers":3,"use_moe":true,
        \\"moe_intermediate_size":1536,"share_expert_dim":1536,"moe_num_experts":352,"moe_top_k":8,"num_experts_per_tok":8,
        \\"use_moe_router_bias":true,"need_fp32_gate":true,"norm_expert_weight":true,"moe_router_scaling_factor":3.0,
        \\"max_seq_len":1048576,"max_position_embeddings":1048576,
        \\"rope_scaling":{"rope_type":"llama3","factor":1.0,"original_max_position_embeddings":1048576,"low_freq_factor":1.0,"high_freq_factor":32.0},
        \\"yarn_only_types":["full_attention"],
        \\"sparse_config":{"enabled":true,"proxy_dim":256,"sparse_indexer_rope_dim":32,"sparse_indexer_use_rope":true,
        \\"sparse_indexer_num_heads":16,"sparse_indexer_num_k_heads":1,"sparse_indexer_q_norm_type":"rmsnorm",
        \\"sparse_indexer_k_norm_type":"layernorm","sparse_indexer_csa_z_norm_type":"none","sparse_indexer_softmax_variant":"ssmax",
        \\"sparse_indexer_ssmax_s_granularity":"q_head","num_provider_groups":4,"topk":512,"region_block_size":8,
        \\"compression_method":"csa_block_compress","attention_impl":"sparse_gqa","apply_to_layer_types":["full_attention"]},
    );
    try w.writeAll("\"layer_types\":[");
    for (0..95) |l| try w.print("{s}\"{s}\"", .{ if (l == 0) "" else ",", if (l < 92 and l % 4 == 3) "full_attention" else "sliding_attention" });
    try w.writeAll("],\"rope_theta\":[");
    for (0..95) |l| try w.print("{s}{s}", .{ if (l == 0) "" else ",", if (l < 92 and l % 4 == 3) "10000000.0" else "10000.0" });
    try w.writeAll("],\"partial_rotary_factors\":[");
    for (0..95) |l| try w.print("{s}{s}", .{ if (l == 0) "" else ",", if (l < 92 and l % 4 == 3) "0.3333333333333333" else "1.0" });
    try w.writeAll("],\"swiglu_limits\":[");
    for (0..95) |l| try w.print("{s}7.0", .{if (l == 0) "" else ","});
    try w.writeAll("],\"swiglu_limits_shared\":[");
    for (0..95) |l| try w.print("{s}7.0", .{if (l == 0) "" else ","});
    try w.writeAll("],\"moe_layer_list\":[");
    for (3..91) |l| try w.print("{s}{d}", .{ if (l == 3) "" else ",", l });
    try w.writeAll("],\"moe_layers_enum\":\"");
    for (3..91) |l| try w.print("{s}{d}", .{ if (l == 3) "" else ",", l });
    try w.writeAll("\"}}");
    return out.toOwnedSlice();
}

/// 8-layer tiny oracle geometry (dense 0,1,2,7; MoE 3..6; full DSA 3,7; sliding 0..2,4..6).
pub const tiny_oracle_config =
    \\{"model_type":"step5_vl","image_token_id":250,"image_token_len":4,"patch_token_len":1,"projector_bias":false,"vision_select_layer":-1,
    \\ "vision_config":{"model_type":"perception_encoder","width":192,"layers":2,"heads":2,"mlp_ratio":2.0,"patch_size":14,"image_size":112,"ls_init_value":0.1,"hidden_act":"quick_gelu","use_cls_token":false,"use_ln_post":false},
    \\ "text_config":{"model_type":"step5","vocab_size":256,"hidden_size":128,"intermediate_size":256,"num_hidden_layers":8,"num_nextn_predict_layers":0,
    \\  "rms_norm_eps":1e-5,"fp32_residual_connection":true,"max_position_embeddings":4096,"bos_token_id":0,"eos_token_id":2,
    \\  "num_attention_heads":16,"num_attention_groups":4,"head_dim":192,"sliding_window":8,"use_head_wise_attn_gate":true,
    \\  "layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
    \\  "rope_theta":[10000.0,10000.0,10000.0,10000000.0,10000.0,10000.0,10000.0,10000000.0],
    \\  "partial_rotary_factors":[1.0,1.0,1.0,0.3333333333333333,1.0,1.0,1.0,0.3333333333333333],
    \\  "swiglu_limits":[7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0],"swiglu_limits_shared":[7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0],
    \\  "rope_scaling":{"rope_type":"llama3","factor":1.0,"original_max_position_embeddings":4096,"low_freq_factor":1.0,"high_freq_factor":32.0},
    \\  "yarn_only_types":["full_attention"],
    \\  "use_moe":true,"moe_layer_list":[3,4,5,6],"moe_num_experts":8,"moe_top_k":2,"moe_intermediate_size":64,"share_expert_dim":64,
    \\  "moe_router_scaling_factor":3.0,"norm_expert_weight":true,"use_moe_router_bias":true,"need_fp32_gate":true,
    \\  "sparse_config":{"enabled":true,"proxy_dim":64,"sparse_indexer_rope_dim":32,"sparse_indexer_use_rope":true,"sparse_indexer_num_heads":16,
    \\   "sparse_indexer_num_k_heads":1,"num_provider_groups":4,"topk":4,"region_block_size":8,"apply_to_layer_types":["full_attention"]}}}
;

test "step5 config: the 92-layer release parses to its exact geometry" {
    const json = try allocReleaseConfigJson(testing.allocator);
    defer testing.allocator.free(json);
    const c = try parseText(json);
    try testing.expectEqual(@as(u32, 92), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 3), c.num_nextn_predict_layers);
    try testing.expectEqual(@as(u32, 4096), c.hidden_size);
    try testing.expectEqual(@as(u32, 13824), c.intermediate_size);
    try testing.expectEqual(@as(u32, 128896), c.vocab_size);
    try testing.expectEqual(@as(u32, 64), c.num_attention_heads);
    try testing.expectEqual(@as(u32, 4), c.num_attention_groups);
    try testing.expectEqual(@as(u32, 16), c.gqaRatio());
    try testing.expectEqual(@as(u32, 192), c.head_dim);
    try testing.expectEqual(@as(u32, 12288), c.qSize());
    try testing.expectEqual(@as(u32, 768), c.kvSize());
    try testing.expectEqual(@as(u32, 512), c.sliding_window);
    try testing.expectEqual(@as(u32, 23), c.fullLayerCount());
    try testing.expectEqual(@as(u32, 69), c.slidingLayerCount());
    try testing.expectEqual(@as(u32, 23), c.sparseLayerCount());
    try testing.expectEqual(@as(u32, 88), c.moeLayerCount());
    try testing.expectEqual(@as(u32, 3), c.firstMoeLayer());
    try testing.expectEqual(@as(u32, 91), c.moeLayerEndExcl());
    try testing.expect(c.hasContiguousMoeRange());
    for ([_]usize{ 0, 1, 2, 91 }) |l| {
        try testing.expect(c.isDenseLayer(l));
        try testing.expect(!c.isMoeLayer(l));
    }
    for (3..91) |l| {
        try testing.expect(c.isMoeLayer(l));
        try testing.expect(!c.isDenseLayer(l));
    }
    // Attention schedule: 3 sliding : 1 full (`4i + 3`).
    try testing.expectEqual(LayerKind.sliding, c.layerType(0));
    try testing.expectEqual(LayerKind.full, c.layerType(3));
    try testing.expectEqual(LayerKind.full, c.layerType(91));
    try testing.expectEqual(@as(?u32, 512), c.slidingWindowFor(0));
    try testing.expectEqual(@as(?u32, null), c.slidingWindowFor(3));
    try testing.expect(!c.isSparseLayer(0));
    try testing.expect(c.isSparseLayer(3));
    try testing.expect(c.isSparseLayer(91));
    try testing.expectEqual(@as(u32, 192), c.rotarySpan(0));
    try testing.expectEqual(@as(u32, 64), c.rotarySpan(3));
    try testing.expectEqual(@as(f64, 10000.0), c.ropeTheta(0));
    try testing.expectEqual(@as(f64, 10000000.0), c.ropeTheta(3));
    try testing.expect(c.ropeScalingFor(0) == null);
    try testing.expectEqual(@as(f64, 32.0), c.ropeScalingFor(3).?.high_freq_factor);
    try testing.expectEqual(@as(f32, 7.0), c.swigluLimit(3));
    try testing.expectEqual(@as(f32, 7.0), c.swigluLimitShared(3));
    try testing.expectEqual(@as(u32, 352), c.moe_num_experts);
    try testing.expectEqual(@as(u32, 8), c.moe_top_k);
    try testing.expectEqual(@as(u32, 1536), c.moe_intermediate_size);
    try testing.expectEqual(@as(u32, 1536), c.share_expert_dim);
    try testing.expectEqual(@as(f32, 3.0), c.moe_router_scaling_factor);
    try testing.expectEqual(@as(u32, 4), c.sparse_config.headsPerGroup());
    try testing.expectEqual(@as(u32, 512), c.sparse_config.topk);
    try testing.expectEqual(@as(u32, 8), c.sparse_config.region_block_size);
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, c.eosSlice());
    const v = c.vision_config.?;
    try testing.expectEqual(@as(u32, 47), v.layers);
    try testing.expectEqual(@as(u32, 1536), v.width);
    try testing.expectEqual(@as(u32, 16), v.heads);
    try testing.expectEqual(@as(u32, 96), v.headDim());
    try testing.expectEqual(@as(u32, 8960), v.mlp_inter);
    try testing.expectEqual(@as(u32, 52), v.baseGrid());
    try testing.expectEqual(@as(u32, 4096), v.out_hidden);
    try testing.expectEqual(@as(u32, 128001), c.image_token_id);
    try testing.expectEqual(@as(u32, 169), c.image_token_len);
    try testing.expectEqual(@as(u32, 81), c.patch_token_len);
}

test "step5 config: tiny oracle VL and flat text-only step5 configs parse cleanly" {
    const c = try parseText(tiny_oracle_config);
    try testing.expectEqual(@as(u32, 8), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 0), c.num_nextn_predict_layers);
    try testing.expectEqual(@as(u32, 2), c.fullLayerCount());
    try testing.expectEqual(@as(u32, 6), c.slidingLayerCount());
    try testing.expectEqual(@as(u32, 4), c.moeLayerCount());
    try testing.expect(c.isDenseLayer(0) and c.isDenseLayer(2) and c.isDenseLayer(7));
    try testing.expect(c.isMoeLayer(3) and c.isMoeLayer(6));
    try testing.expectEqual(@as(u32, 3), c.firstMoeLayer());
    try testing.expectEqual(@as(u32, 7), c.moeLayerEndExcl());
    try testing.expectEqual(@as(u32, 384), c.vision_config.?.mlp_inter);
    try testing.expectEqual(@as(u32, 96), c.vision_config.?.headDim());
    try testing.expectEqual(@as(u32, 8), c.vision_config.?.baseGrid());
    try testing.expectEqualSlices(u32, &.{2}, c.eosSlice());

    // Flat text-only `step5` (no text_config wrapper, no vision_config, all-dense, scalar rope_theta).
    const flat =
        \\{"model_type":"step5","vocab_size":256,"hidden_size":128,"intermediate_size":256,"num_hidden_layers":4,
        \\ "rms_norm_eps":1e-5,"max_position_embeddings":2048,"bos_token_id":0,"eos_token_id":[1,2],
        \\ "num_attention_heads":8,"num_attention_groups":2,"head_dim":64,"sliding_window":16,
        \\ "layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],
        \\ "partial_rotary_factors":[1.0,1.0,1.0,1.0],"rope_theta":10000.0,"use_moe":false}
    ;
    const f = try parseText(flat);
    try testing.expect(f.vision_config == null);
    try testing.expect(!f.use_moe);
    try testing.expectEqual(@as(u32, 0), f.moeLayerCount());
    try testing.expectEqual(@as(u32, 4), f.firstMoeLayer());
    try testing.expectEqual(@as(u32, 0), f.sparseLayerCount());
    try testing.expectEqual(@as(u32, 64), f.rotarySpan(3));
}

test "step5 config: samplingDefaults and parseFamily populate shared config fields" {
    const MockLayout = enum { bf16_fused, bf16_split };
    const MockAct = enum { silu };
    const MockServe = struct { ram_budget: bool = false, max_tokens: u32 = 32768 };
    const MockConfig = struct {
        model_type: []const u8 = "",
        weight_prefix: []const u8 = "x",
        bos_token_id: u32 = 0,
        text_prompt_bos: ?u32 = null,
        hidden_act: MockAct = .silu,
        first_k_dense_replace: u32 = 0,
        last_moe_layer_excl: ?u16 = null,
        moe_layer_count: ?u32 = null,
        num_experts: u32 = 0,
        num_experts_per_tok: u32 = 0,
        moe_intermediate_size: u32 = 0,
        expert_hidden: u32 = 0,
        expert_layout: MockLayout = .bf16_fused,
        expert_key_prefix: []const u8 = "",
        expert_union_within_cache: bool = false,
        has_vision: bool = false,
        qv_depth: u32 = 0,
        qv_hidden: u32 = 0,
        qv_heads: u32 = 0,
        qv_head_dim: u32 = 0,
        qv_intermediate: u32 = 0,
        qv_out_hidden: u32 = 0,
        qv_patch: u32 = 0,
        qv_merge: u32 = 0,
        qv_temporal_patch: u32 = 0,
        own: ?Config = null,
        serve_defaults: MockServe = .{},
        gen_temperature: ?f32 = null,
        gen_top_p: ?f32 = null,
        gen_top_k: ?u32 = null,

        pub fn setOwnConfig(self: *@This(), v: Config) void {
            self.own = v;
        }
    };
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, tiny_oracle_config, .{});
    defer parsed.deinit();
    var mc: MockConfig = .{};
    try parseFamily(&mc, parsed.value.object, parsed.value.object.get("text_config").?.object);
    samplingDefaults(&mc);
    try testing.expectEqualStrings("step5_vl", mc.model_type);
    try testing.expectEqual(MockLayout.bf16_split, mc.expert_layout);
    try testing.expectEqual(@as(u32, 3), mc.first_k_dense_replace);
    try testing.expectEqual(@as(?u16, 7), mc.last_moe_layer_excl);
    try testing.expectEqual(@as(?u32, 4), mc.moe_layer_count);
    try testing.expectEqual(@as(u32, 8), mc.num_experts);
    try testing.expectEqual(@as(u32, 2), mc.num_experts_per_tok);
    try testing.expectEqual(@as(u32, 128), mc.expert_hidden);
    try testing.expect(mc.has_vision);
    try testing.expectEqual(@as(u32, 96), mc.qv_head_dim);
    try testing.expectEqual(@as(u32, 65_536), mc.serve_defaults.max_tokens);
    try testing.expect(mc.serve_defaults.ram_budget);
    try testing.expectEqual(@as(?f32, 1.0), mc.gen_temperature);
    try testing.expectEqual(@as(?f32, 0.95), mc.gen_top_p);
    try testing.expectEqual(@as(?u32, null), mc.gen_top_k);

    // Flat text-only `step5` normalizes `model_type` to the registered family `"step5_vl"` with `has_vision = false`.
    const flat =
        \\{"model_type":"step5","vocab_size":256,"hidden_size":128,"intermediate_size":256,"num_hidden_layers":4,
        \\ "rms_norm_eps":1e-5,"max_position_embeddings":2048,"bos_token_id":0,"eos_token_id":[1,2],
        \\ "num_attention_heads":8,"num_attention_groups":2,"head_dim":64,"sliding_window":16,
        \\ "layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],
        \\ "partial_rotary_factors":[1.0,1.0,1.0,1.0],"rope_theta":10000.0,"use_moe":false}
    ;
    const flat_parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, flat, .{});
    defer flat_parsed.deinit();
    var flat_mc: MockConfig = .{};
    try parseFamily(&flat_mc, flat_parsed.value.object, flat_parsed.value.object);
    try testing.expectEqualStrings("step5_vl", flat_mc.model_type);
    try testing.expect(!flat_mc.has_vision);
    try testing.expectEqual(@as(?u16, 4), flat_mc.last_moe_layer_excl);
    try testing.expectEqual(@as(?u32, 0), flat_mc.moe_layer_count);
}

test "step5 config: vision mlp_ratio rounds to nearest integer" {
    const old = "\"width\":192,\"layers\":2,\"heads\":2,\"mlp_ratio\":2.0";
    const rep = "\"width\":1536,\"layers\":2,\"heads\":16,\"mlp_ratio\":5.833333333333333";
    const at = std.mem.indexOf(u8, tiny_oracle_config, old) orelse return error.TestEditNotFound;
    const edited = try std.mem.concat(testing.allocator, u8, &.{ tiny_oracle_config[0..at], rep, tiny_oracle_config[at + old.len ..] });
    defer testing.allocator.free(edited);
    const c = try parseText(edited);
    try testing.expectEqual(@as(u32, 8960), c.vision_config.?.mlp_inter);
}

test "step5 config: the default vision mlp_inter refuses a width whose ratio leaves u32" {
    const old = "\"width\":192,\"layers\":2,\"heads\":2,\"mlp_ratio\":2.0";
    const at = std.mem.indexOf(u8, tiny_oracle_config, old) orelse return error.TestEditNotFound;
    // width 4e9 × 8960/1536 ≈ 2.3e10 used to trap in `@intFromFloat`.
    const bad = "\"width\":4000000000,\"layers\":2,\"heads\":2";
    const edited = try std.mem.concat(testing.allocator, u8, &.{ tiny_oracle_config[0..at], bad, tiny_oracle_config[at + old.len ..] });
    defer testing.allocator.free(edited);
    try expectError(error.UnsupportedStep5Config, parseText(edited));
    // The default path itself still resolves the tower's own 8960/1536 ratio.
    const ok = "\"width\":192,\"layers\":2,\"heads\":2";
    const ok_edited = try std.mem.concat(testing.allocator, u8, &.{ tiny_oracle_config[0..at], ok, tiny_oracle_config[at + old.len ..] });
    defer testing.allocator.free(ok_edited);
    try testing.expectEqual(@as(u32, 1120), (try parseText(ok_edited)).vision_config.?.mlp_inter);
}

test "step5 config: invalid or unsupported shapes are refused by name" {
    const edits = [_][2][]const u8{
        .{ "\"fp32_residual_connection\":true", "\"fp32_residual_connection\":false" },
        .{ "\"num_attention_groups\":4", "\"num_attention_groups\":3" },
        .{ "\"num_provider_groups\":4", "\"num_provider_groups\":2" },
        .{ "\"sparse_indexer_num_k_heads\":1", "\"sparse_indexer_num_k_heads\":2" },
        .{ "\"sliding_window\":8", "\"sliding_window\":0" },
        .{ "\"rope_type\":\"llama3\"", "\"rope_type\":\"yarn\"" },
        .{ "\"moe_layer_list\":[3,4,5,6]", "\"moe_layer_list\":[3,4,5,8]" },
        .{ "\"moe_layer_list\":[3,4,5,6]", "\"moe_layer_list\":[3,3,5,6]" },
        .{ "\"moe_layer_list\":[3,4,5,6]", "\"moe_layer_list\":[3,4,6]" },
        .{ "\"num_nextn_predict_layers\":0", "\"num_nextn_predict_layers\":4" },
        .{ "\"region_block_size\":8", "\"region_block_size\":6" },
        .{ "\"region_block_size\":8", "\"region_block_size\":32" },
        .{ "\"region_block_size\":8", "\"region_block_size\":300" },
        .{ "\"apply_to_layer_types\":[\"full_attention\"]", "\"apply_to_layer_types\":[\"sliding_attention\"]" },
        .{ "\"apply_to_layer_types\":[\"full_attention\"]", "\"apply_to_layer_types\":[]" },
        .{ "\"swiglu_limits\":[7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0],", "\"swiglu_limits\":[]," },
        .{ "\"swiglu_limits\":[7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0],", "" },
        .{ "\"swiglu_limits_shared\":[7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0],", "" },
        .{ "\"partial_rotary_factors\":[1.0,1.0,1.0,0.3333333333333333,1.0,1.0,1.0,0.3333333333333333],", "" },
        .{ "\"moe_router_scaling_factor\":3.0,", "" },
        .{ "\"eos_token_id\":2,", "" },
        .{ "\"norm_expert_weight\":true", "\"norm_expert_weight\":false" },
        .{ "\"use_moe_router_bias\":true", "\"use_moe_router_bias\":false" },
        .{ "\"hidden_act\":\"quick_gelu\"", "\"hidden_act\":\"gelu\"" },
        .{ "\"use_cls_token\":false", "\"use_cls_token\":true" },
        .{ "\"use_ln_post\":false", "\"use_ln_post\":true" },
        .{ "\"vision_select_layer\":-1", "\"vision_select_layer\":-2" },
        .{ "\"rms_norm_eps\":1e-5", "\"rms_norm_eps\":0.0" },
        .{ "\"swiglu_limits\":[7.0", "\"swiglu_limits\":[-1.0" },
        .{ "\"vocab_size\":256", "\"vocab_size\":0" },
    };
    for (edits) |e| {
        const at = std.mem.indexOf(u8, tiny_oracle_config, e[0]) orelse return error.TestEditNotFound;
        const edited = try std.mem.concat(testing.allocator, u8, &.{ tiny_oracle_config[0..at], e[1], tiny_oracle_config[at + e[0].len ..] });
        defer testing.allocator.free(edited);
        try expectError(error.UnsupportedStep5Config, parseText(edited));
    }
}

test "step5 config: MTP per-layer schedules preserve indices past num_hidden_layers and refuse overflow" {
    // 1. Explicit total_layers = num_hidden_layers + num_nextn_predict_layers preserves distinct MTP entries.
    const full_mtp =
        \\{"model_type":"step5","vocab_size":256,"hidden_size":128,"intermediate_size":256,
        \\ "num_hidden_layers":4,"num_nextn_predict_layers":2,
        \\ "rms_norm_eps":1e-5,"max_position_embeddings":2048,"bos_token_id":0,"eos_token_id":[1],
        \\ "num_attention_heads":8,"num_attention_groups":2,"head_dim":64,"sliding_window":16,
        \\ "layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention","sliding_attention","full_attention"],
        \\ "rope_theta":[10000.0,10000.0,10000.0,500000.0,20000.0,30000.0],
        \\ "partial_rotary_factors":[1.0,1.0,1.0,0.5,0.75,0.5],
        \\ "swiglu_limits":[7.0,7.0,7.0,7.0,5.5,6.5],
        \\ "swiglu_limits_shared":[7.0,7.0,7.0,7.0,4.5,5.0],
        \\ "use_moe":false}
    ;
    const c = try parseText(full_mtp);
    try testing.expectEqual(LayerKind.sliding, c.layer_types[4]);
    try testing.expectEqual(LayerKind.full, c.layer_types[5]);
    try testing.expectEqual(@as(f64, 20000.0), c.ropeTheta(4));
    try testing.expectEqual(@as(f64, 30000.0), c.ropeTheta(5));
    try testing.expectEqual(@as(u32, 48), c.rotarySpan(4));
    try testing.expectEqual(@as(u32, 32), c.rotarySpan(5));
    try testing.expectEqual(@as(f32, 5.5), c.swigluLimit(4));
    try testing.expectEqual(@as(f32, 6.5), c.swigluLimit(5));
    try testing.expectEqual(@as(f32, 4.5), c.swigluLimitShared(4));
    try testing.expectEqual(@as(f32, 5.0), c.swigluLimitShared(5));

    // 2. Stripped configs (length == num_hidden_layers) and scalars populate MTP indices cleanly.
    const stripped =
        \\{"model_type":"step5","vocab_size":256,"hidden_size":128,"intermediate_size":256,
        \\ "num_hidden_layers":4,"num_nextn_predict_layers":2,
        \\ "rms_norm_eps":1e-5,"max_position_embeddings":2048,"bos_token_id":0,"eos_token_id":[1],
        \\ "num_attention_heads":8,"num_attention_groups":2,"head_dim":64,"sliding_window":16,
        \\ "layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],
        \\ "rope_theta":12345.0,
        \\ "partial_rotary_factors":[0.5,0.5,0.5,0.25],
        \\ "swiglu_limits":6.0,
        \\ "use_moe":false}
    ;
    const s = try parseText(stripped);
    try testing.expectEqual(LayerKind.sliding, s.layer_types[4]);
    try testing.expectEqual(@as(f64, 12345.0), s.ropeTheta(4));
    try testing.expectEqual(@as(f64, 12345.0), s.ropeTheta(5));
    try testing.expectEqual(@as(u32, 32), s.rotarySpan(4));
    try testing.expectEqual(@as(u32, 32), s.rotarySpan(5));
    try testing.expectEqual(@as(f32, 6.0), s.swigluLimit(4));
    try testing.expectEqual(@as(f32, 6.0), s.swigluLimit(5));

    // 3. num_hidden_layers + num_nextn_predict_layers > max_layers is cleanly refused.
    const overflow =
        \\{"model_type":"step5","vocab_size":256,"hidden_size":128,"intermediate_size":256,
        \\ "num_hidden_layers":127,"num_nextn_predict_layers":2,
        \\ "rms_norm_eps":1e-5,"max_position_embeddings":2048,"bos_token_id":0,"eos_token_id":[1],
        \\ "num_attention_heads":8,"num_attention_groups":2,"head_dim":64,"sliding_window":16,
        \\ "layer_types":["sliding_attention"],
        \\ "rope_theta":10000.0,"use_moe":false}
    ;
    try expectError(error.UnsupportedStep5Config, parseText(overflow));
}
