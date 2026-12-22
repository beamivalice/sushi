//! Mistral 5 consolidated text and vision parameters. Sublayer numbers are checkpoint indices.
const std = @import("std");
const expectError = @import("../test_expect.zig").expectError;
const Allocator = std.mem.Allocator;

pub const max_blocks: usize = 128;
pub const max_sublayers: usize = 256;

pub const sampling_defaults = .{ .temperature = 1.0, .top_p = 1.0, .min_p = 0.005 };

pub fn samplingDefaults(config: anytype) void {
    if (config.gen_temperature == null) config.gen_temperature = sampling_defaults.temperature;
    if (config.gen_top_p == null) config.gen_top_p = sampling_defaults.top_p;
    if (@hasField(@TypeOf(config.*), "gen_min_p") and config.gen_min_p == null) config.gen_min_p = sampling_defaults.min_p;
}

pub const MixerType = enum(u8) { gdp, full_attention };
pub const FfnType = enum(u8) { none, dense, moe };
pub const RouterBiasSpace = enum(u8) { score, logit };

pub const LayerSpec = struct {
    block_idx: u16 = 0,
    mixer: MixerType = .gdp,
    ffn: FfnType = .none,
    use_sparse: bool = false,
    has_indexer: bool = false,
    mixer_sublayer: u16 = 0,
    ffn_sublayer: ?u16 = null,
};
pub const GdpConfig = struct {
    n_qk_heads: u32 = 24,
    n_v_heads: u32 = 24,
    qk_head_dim: u32 = 128,
    v_head_dim: u32 = 64,
    conv_kernel_size: u32 = 4,
    num_householder: u32 = 3,
    lower_bound: ?f32 = null,
};
pub const WideResidualConfig = struct {
    num_streams: u32 = 3,
    max_forget: f32 = 0.1,
};
pub const DsaConfig = struct {
    topk: u32 = 2048,
    n_heads: u32 = 4,
    head_dim: u32 = 128,
    norm_eps: f32 = 1e-6,
    fp8_indexer: bool = true,
    fp8_kv_cache: bool = true,
};
pub const MoeConfig = struct {
    num_experts: u32 = 512,
    top_k: u32 = 10,
    routed_scale: f32 = 3.16,
    expert_hidden_dim: u32 = 4096,
    num_shared_experts: u32 = 1,
    latent_dim: u32 = 768,
    latent_rms_norm: bool = true,
    shortcut_moe: bool = true,
    use_load_balancing_bias: bool = true,
    router_bias_space: RouterBiasSpace = .score,
    bias_on_score: bool = true,
    mxfp4: bool = true,
};
pub const MtpConfig = struct {
    n_layers: u32 = 1,
    depth: u32 = 3,
    is_moe: bool = true,
    shortcut_moe: bool = false,
    dsa: DsaConfig = .{},
};
pub const VisionConfig = struct {
    hidden_size: u32 = 2048,
    intermediate_size: u32 = 6144,
    num_hidden_layers: u32 = 30,
    num_attention_heads: u32 = 16,
    num_channels: u32 = 3,
    patch_size: u32 = 14,
    max_image_size: u32 = 1540,
    spatial_merge_size: u32 = 2,
    rope_theta: f32 = 10000.0,
    add_pre_mm_projector_layer_norm: bool = true,
    mm_projector_id: enum { patch_merge } = .patch_merge,
    adapter_bias: bool = false,
    projector_gelu_tanh_approximate: bool = true,
    image_token_id: u32 = 10,
    image_break_token_id: u32 = 12,
    image_end_token_id: u32 = 13,
};

pub const Layout = struct {
    layers: []LayerSpec,
    sublayer_to_block: []u16,

    pub fn deinit(self: *Layout, a: Allocator) void {
        a.free(self.layers);
        a.free(self.sublayer_to_block);
        self.* = undefined;
    }
};

pub fn parseHybridPattern(a: Allocator, pattern: []const u8) !Layout {
    if (pattern.len == 0 or pattern.len > 65536) return error.InvalidHybridPattern;
    const count = std.mem.countScalar(u8, pattern, 'M') + std.mem.countScalar(u8, pattern, '*');
    const layers = try a.alloc(LayerSpec, count);
    errdefer a.free(layers);
    const map = try a.alloc(u16, pattern.len);
    errdefer a.free(map);
    var n: usize = 0;
    for (pattern, 0..) |ch, i| {
        switch (ch) {
            'M', '*' => {
                layers[n] = .{
                    .block_idx = @intCast(n),
                    .mixer = if (ch == 'M') .gdp else .full_attention,
                    .ffn = .none,
                    .use_sparse = ch == '*',
                    .has_indexer = ch == '*',
                    .mixer_sublayer = @intCast(i),
                    .ffn_sublayer = null,
                };
                n += 1;
            },
            '-', 'E' => {
                if (n == 0 or layers[n - 1].ffn != .none) return error.InvalidHybridPattern;
                layers[n - 1].ffn = if (ch == '-') .dense else .moe;
                layers[n - 1].ffn_sublayer = @intCast(i);
            },
            else => return error.InvalidHybridPattern,
        }
        map[i] = @intCast(n - 1);
    }
    return .{ .layers = layers, .sublayer_to_block = map };
}

pub const DenseCodec = enum { fast6_g1, fast8 };
pub const OutputCodec = enum { fast8, bf16, fast6_g1 };
pub const ExpertFormat = enum { mxfp4, pair1 };
pub const PackConfig = struct {
    expert_format: ExpertFormat = .mxfp4,
    hybrid_probe: bool = false,
    trunk_codec: DenseCodec = .fast6_g1,
    output_codec: OutputCodec = .fast8,
    vision_codec: OutputCodec = .bf16,
    embedding_codec: OutputCodec = .fast8,
};

const Params = struct {
    sushi_mistral5_pack: ?struct {
        format: []const u8,
        pack_version: u32,
        trunk_codec: DenseCodec = .fast6_g1,
        output_codec: OutputCodec = .fast8,
        vision_codec: OutputCodec = .bf16,
        embedding_codec: OutputCodec = .fast8,
        expert_format: ExpertFormat = .mxfp4,
        hybrid_probe: bool = false,
        codebook: []const u8 = "pair1",
        codebook_table: []const u8 = "pair1-w16-v1",
        window: u32 = 16,
        tile_order: []const u8 = "pair_major",
    } = null,
    dim: u32,
    n_layers: u32,
    head_dim: u32,
    hidden_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    norm_eps: f32,
    vocab_size: u32,
    max_position_embeddings: u32,
    squared_relu_tanh_clamp_scale: f32,
    unemb_logits_in_fp32: bool,
    hybrid_layer_pattern: []const u8,
    layer_naming_convention: enum { megatron },
    ffn_type: enum { squared_relu },
    nope: enum { nope },
    gdp: struct {
        n_qk_heads: u32,
        n_v_heads: u32,
        qk_head_dim: u32,
        v_head_dim: u32,
        conv_kernel_size: u32,
        num_householder: u32,
        decay: ?struct {
            activation: ?enum { softplus } = null,
            lower_bound: ?f32 = null,
        } = null,
    },
    dsa: struct {
        topk: u32,
        n_heads: u32,
        head_dim: u32,
        norm_eps: f32,
        fp8_indexer: bool,
        fp8_kv_cache: bool,
        sharing: ?[]const u8 = null,
    },
    mtp: ?MtpConfig = null,
    vision_encoder: ?VisionConfig = null,
    quantization: ?struct {
        qformat_weight: ?enum { fp8_e4m3 } = null,
        block_size_out: u32 = 1,
        block_size_in: u32 = 32,
        quantize_attn_projections: bool = true,
        quantize_indexer_q_projection: bool = true,
    } = null,
    residual: struct {
        wide_residual: struct {
            num_residuals: u32,
            retention: struct { max_forget: f32 },
        },
    },
    moe: struct {
        num_experts: u32,
        num_experts_per_tok: u32,
        routed_scale: f32,
        expert_hidden_dim: u32,
        num_shared_experts: u32,
        expert_latent_dim: u32,
        expert_latent_rms_norm: bool,
        shortcut_moe_pos1: bool,
        use_load_balancing_bias: bool,
        router_bias_space: RouterBiasSpace,
        experts_fake_quant: ?enum { mxfp4 } = null,
        renorm_strategy: enum { NORMALIZED_SIGMOID },
    },
};

fn validateDsa(d: DsaConfig) !void {
    if (d.topk == 0 or d.n_heads == 0 or d.head_dim == 0 or !(d.norm_eps > 0) or !std.math.isFinite(d.norm_eps))
        return error.InvalidDsa;
    _ = std.math.mul(u32, d.n_heads, d.head_dim) catch return error.InvalidDsa;
}

fn validateVision(v: VisionConfig) !void {
    if (v.hidden_size == 0 or v.intermediate_size == 0 or v.num_hidden_layers == 0 or
        v.num_attention_heads == 0 or v.hidden_size % v.num_attention_heads != 0 or
        v.num_channels == 0 or v.patch_size == 0 or v.spatial_merge_size == 0 or
        !(v.rope_theta > 0) or !std.math.isFinite(v.rope_theta))
        return error.InvalidVision;
    const cell = std.math.mul(u32, v.patch_size, v.spatial_merge_size) catch return error.InvalidVision;
    if (v.max_image_size < cell) return error.InvalidVision;
    const merge_sq = std.math.mul(u32, v.spatial_merge_size, v.spatial_merge_size) catch return error.InvalidVision;
    _ = std.math.mul(u32, v.hidden_size, merge_sq) catch return error.InvalidVision;
}

fn applySharing(layout: Layout, sharing: []const u8) !void {
    var modes = std.mem.splitScalar(u8, sharing, ',');
    var provider = false;
    for (layout.sublayer_to_block, 0..) |block, i| {
        const mode = modes.next() orelse return error.InvalidDsaSharing;
        const l = &layout.layers[block];
        if (l.mixer != .full_attention or l.mixer_sublayer != i) {
            if (!std.mem.eql(u8, mode, "off")) return error.InvalidDsaSharing;
            continue;
        }
        l.has_indexer = std.mem.eql(u8, mode, "full");
        provider = provider or l.has_indexer;
        l.use_sparse = l.has_indexer or std.mem.eql(u8, mode, "shared");
        if ((l.use_sparse and !provider) or (!l.use_sparse and !std.mem.eql(u8, mode, "off")))
            return error.InvalidDsaSharing;
    }
    if (modes.next() != null) return error.InvalidDsaSharing;
}

pub const Config = struct {
    dim: u32,
    n_sublayers: u32,
    n_blocks: u32,
    head_dim: u32,
    hidden_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    norm_eps: f32,
    vocab_size: u32,
    max_pos: u32,
    clamp_scale: f32,
    unemb_fp32: bool,
    pack: ?PackConfig = null,
    fp8_trunk: bool = false,
    quantize_attn_projections: bool = true,
    quantize_indexer_q_projection: bool = true,
    wide_res: WideResidualConfig,
    gdp: GdpConfig,
    dsa: DsaConfig,
    moe: MoeConfig,
    mtp: ?MtpConfig,
    vision: ?VisionConfig = null,
    layers_buf: [max_blocks]LayerSpec = @splat(.{}),
    sublayer_buf: [max_sublayers]u16 = @splat(0),
    num_gdp_blocks: u32 = 0,
    num_dsa_blocks: u32 = 0,
    num_moe_blocks: u32 = 0,
    num_dense_blocks: u32 = 0,

    pub fn applyRuntimeFlags(self: *Config, mtp_head_kv_quant: bool) void {
        if (!mtp_head_kv_quant) return;
        if (self.mtp) |*head| head.dsa.fp8_kv_cache = true;
    }

    pub fn hybridProbe(self: *const Config) bool {
        return self.pack != null and self.pack.?.hybrid_probe;
    }

    pub fn layerSlice(self: *const Config) []const LayerSpec {
        return self.layers_buf[0..self.n_blocks];
    }

    pub fn sublayerMap(self: *const Config) []const u16 {
        return self.sublayer_buf[0..self.n_sublayers];
    }

    pub fn deinit(self: *Config, _: Allocator) void {
        self.* = undefined;
    }

    pub fn of(c: *const @import("../model.zig").ModelConfig) ?Config {
        return if (c.ownConfig(Config)) |p| p.* else null;
    }

    pub fn ofPtr(c: *const @import("../model.zig").ModelConfig) ?*const Config {
        return c.ownConfig(Config);
    }

    pub fn ofMut(c: *@import("../model.zig").ModelConfig) ?*Config {
        return c.ownConfigMut(Config);
    }

    pub fn set(c: *@import("../model.zig").ModelConfig, v: ?Config) void {
        if (v) |val| c.setOwnConfig(val) else c.clearOwnConfig();
    }

    pub fn isMistral5ParamsJson(json_bytes: []const u8) bool {
        const probe = std.json.parseFromSlice(Params, std.heap.page_allocator, json_bytes, .{ .ignore_unknown_fields = true }) catch return false;
        defer probe.deinit();
        return probe.value.n_layers != 0 and probe.value.n_layers == probe.value.hybrid_layer_pattern.len;
    }

    pub fn parseParamsJson(a: Allocator, json_bytes: []const u8) !Config {
        const parsed = try std.json.parseFromSlice(Params, a, json_bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const p = parsed.value;
        const pack: ?PackConfig = if (p.sushi_mistral5_pack) |meta| blk: {
            const stq = meta.expert_format == .pair1;
            if ((meta.hybrid_probe and !stq) or meta.vision_codec == .fast6_g1 or meta.pack_version != 1 or
                !std.mem.eql(u8, meta.format, if (stq) "mistral5_stq_v1" else "mistral5_lossless_v1"))
                return error.InvalidMistral5Pack;
            if (stq and (p.squared_relu_tanh_clamp_scale != 16 or p.moe.num_experts_per_tok > 16 or
                meta.window != 16 or !std.mem.eql(u8, meta.codebook, "pair1") or
                !std.mem.eql(u8, meta.codebook_table, "pair1-w16-v1") or !std.mem.eql(u8, meta.tile_order, "pair_major")))
                return error.InvalidMistral5Pack;
            break :blk .{ .expert_format = meta.expert_format, .hybrid_probe = meta.hybrid_probe, .trunk_codec = meta.trunk_codec, .output_codec = meta.output_codec, .vision_codec = meta.vision_codec, .embedding_codec = meta.embedding_codec };
        } else null;
        const gp = p.gdp;
        const w = p.residual.wide_residual;
        const m = p.moe;
        if (p.n_layers != p.hybrid_layer_pattern.len) return error.SublayerCountMismatch;
        if (p.n_layers > max_sublayers) return error.InvalidGeometry;
        if (p.dim == 0 or p.hidden_dim == 0 or p.head_dim == 0 or p.n_kv_heads == 0 or p.n_heads == 0 or
            p.n_heads % p.n_kv_heads != 0 or p.vocab_size == 0 or p.max_position_embeddings == 0 or
            w.num_residuals == 0 or !(w.retention.max_forget >= 0 and w.retention.max_forget <= 1))
            return error.InvalidGeometry;
        const q_dim = std.math.mul(u32, p.n_heads, p.head_dim) catch return error.InvalidGeometry;
        _ = std.math.mul(u32, p.n_kv_heads, p.head_dim) catch return error.InvalidGeometry;
        _ = std.math.mul(u32, p.dim, 2) catch return error.InvalidGeometry;
        for ([_]f32{ p.norm_eps, p.squared_relu_tanh_clamp_scale, m.routed_scale }) |v|
            if (!(v > 0) or !std.math.isFinite(v)) return error.InvalidScale;
        if (gp.n_qk_heads == 0 or gp.n_v_heads == 0 or gp.n_v_heads % gp.n_qk_heads != 0 or gp.qk_head_dim == 0 or
            gp.v_head_dim == 0 or gp.conv_kernel_size == 0 or gp.num_householder == 0) return error.InvalidGdp;
        const gdp_qk = std.math.mul(u32, gp.n_qk_heads, gp.qk_head_dim) catch return error.InvalidGdp;
        const gdp_v = std.math.mul(u32, gp.n_v_heads, gp.v_head_dim) catch return error.InvalidGdp;
        _ = std.math.mul(u32, gp.num_householder, gdp_qk) catch return error.InvalidGdp;
        _ = std.math.mul(u32, gp.num_householder, gdp_v) catch return error.InvalidGdp;
        _ = std.math.mul(u32, gp.num_householder, gp.n_v_heads) catch return error.InvalidGdp;
        const lower_bound = if (gp.decay) |d| d.lower_bound else null;
        if (lower_bound) |lb| if (!std.math.isFinite(lb) or lb > 0) return error.InvalidGdp;
        if (m.num_experts_per_tok == 0 or m.num_experts_per_tok > m.num_experts or
            m.num_shared_experts == 0 or m.expert_hidden_dim == 0 or m.expert_latent_dim == 0)
            return error.InvalidMoe;
        const shared_hidden = std.math.mul(u32, m.num_shared_experts, m.expert_hidden_dim) catch return error.InvalidMoe;
        if (m.experts_fake_quant == .mxfp4 and (m.expert_latent_dim % 32 != 0 or m.expert_hidden_dim % 32 != 0))
            return error.InvalidMoe;
        const fp8_trunk = p.quantization != null;
        var q_attn = true;
        var q_idx = true;
        if (p.quantization) |q| {
            if (q.block_size_out != 1 or q.block_size_in != 32) return error.InvalidQuantization;
            q_attn = q.quantize_attn_projections;
            q_idx = q.quantize_indexer_q_projection;
            if (p.dim % 32 != 0 or p.hidden_dim % 32 != 0 or shared_hidden % 32 != 0) return error.InvalidGeometry;
            if (q_attn and q_dim % 32 != 0) return error.InvalidGeometry;
        }
        const dsa: DsaConfig = .{
            .topk = p.dsa.topk,
            .n_heads = p.dsa.n_heads,
            .head_dim = p.dsa.head_dim,
            .norm_eps = p.dsa.norm_eps,
            .fp8_indexer = p.dsa.fp8_indexer,
            .fp8_kv_cache = p.dsa.fp8_kv_cache,
        };
        try validateDsa(dsa);
        if (p.mtp) |head| {
            if (head.n_layers == 0 or head.depth == 0) return error.InvalidMtp;
            try validateDsa(head.dsa);
        }
        if (p.vision_encoder) |v| try validateVision(v);
        var layout = try parseHybridPattern(a, p.hybrid_layer_pattern);
        defer layout.deinit(a);
        if (layout.layers.len > max_blocks) return error.InvalidGeometry;
        if (p.dsa.sharing) |sharing| try applySharing(layout, sharing);
        var c: Config = .{
            .dim = p.dim,
            .n_sublayers = p.n_layers,
            .n_blocks = @intCast(layout.layers.len),
            .head_dim = p.head_dim,
            .hidden_dim = p.hidden_dim,
            .n_heads = p.n_heads,
            .n_kv_heads = p.n_kv_heads,
            .norm_eps = p.norm_eps,
            .vocab_size = p.vocab_size,
            .max_pos = p.max_position_embeddings,
            .clamp_scale = p.squared_relu_tanh_clamp_scale,
            .unemb_fp32 = p.unemb_logits_in_fp32,
            .pack = pack,
            .fp8_trunk = fp8_trunk,
            .quantize_attn_projections = q_attn,
            .quantize_indexer_q_projection = q_idx,
            .wide_res = .{ .num_streams = w.num_residuals, .max_forget = w.retention.max_forget },
            .gdp = .{
                .n_qk_heads = gp.n_qk_heads,
                .n_v_heads = gp.n_v_heads,
                .qk_head_dim = gp.qk_head_dim,
                .v_head_dim = gp.v_head_dim,
                .conv_kernel_size = gp.conv_kernel_size,
                .num_householder = gp.num_householder,
                .lower_bound = lower_bound,
            },
            .dsa = dsa,
            .moe = .{
                .num_experts = m.num_experts,
                .top_k = m.num_experts_per_tok,
                .routed_scale = m.routed_scale,
                .expert_hidden_dim = m.expert_hidden_dim,
                .num_shared_experts = m.num_shared_experts,
                .latent_dim = m.expert_latent_dim,
                .latent_rms_norm = m.expert_latent_rms_norm,
                .shortcut_moe = m.shortcut_moe_pos1,
                .use_load_balancing_bias = m.use_load_balancing_bias,
                .router_bias_space = m.router_bias_space,
                .bias_on_score = m.use_load_balancing_bias and m.router_bias_space == .score,
                .mxfp4 = m.experts_fake_quant == .mxfp4,
            },
            .mtp = p.mtp,
            .vision = p.vision_encoder,
        };
        @memcpy(c.layers_buf[0..layout.layers.len], layout.layers);
        @memcpy(c.sublayer_buf[0..layout.sublayer_to_block.len], layout.sublayer_to_block);
        for (c.layerSlice()) |l| {
            if (l.mixer == .gdp) c.num_gdp_blocks += 1 else c.num_dsa_blocks += 1;
            switch (l.ffn) {
                .none => {},
                .moe => c.num_moe_blocks += 1,
                .dense => c.num_dense_blocks += 1,
            }
        }
        return c;
    }
};

const starts = std.mem.startsWith;
const eql = std.mem.eql;

const Rename = struct { from: []const u8, to: []const u8 };

fn layerName(rest: []const u8) struct { []const u8, []const u8 } {
    for ([_]Rename{
        .{ .from = "attention", .to = "attention_wide_residual." },
        .{ .from = "ffn", .to = "ffn_wide_residual." },
        .{ .from = "shortcut_moe", .to = "mlp.shortcut_wide_residual." },
    }) |branch| {
        if (!starts(u8, rest, branch.from)) continue;
        const suffix = rest[branch.from.len..];
        for ([_][]const u8{ "_connection.reader.", "_connection.writer.", "_connection.writer.discount.", "_reader." }) |prefix| {
            if (!starts(u8, suffix, prefix)) continue;
            const kind = suffix[prefix.len..];
            if (eql(u8, kind, "read_logit") or eql(u8, kind, "write_logit") or eql(u8, kind, "retention_logit"))
                return .{ branch.to, kind };
        }
    }
    if (eql(u8, rest, "attention.decay.A_log") or eql(u8, rest, "attention.decay.dt_bias"))
        return .{ "self_attn.", rest["attention.decay.".len..] };
    for ([_]Rename{
        .{ .from = "attention_norm.", .to = "input_layernorm." },
        .{ .from = "ffn_norm.", .to = "post_attention_layernorm." },
        .{ .from = "shortcut_moe_pre_norm.", .to = "mlp.shortcut_norm." },
        .{ .from = "attention.wo.", .to = "self_attn.o_proj." },
        .{ .from = "attention.", .to = "self_attn." },
        .{ .from = "ffn.ffn.", .to = "mlp." },
        .{ .from = "feed_forward.", .to = "mlp." },
    }) |r| if (starts(u8, rest, r.from)) return .{ r.to, rest[r.from.len..] };
    for ([_][]const u8{ "gate.", "router_biases", "routed_expert_", "shared_experts.", "experts." }) |prefix|
        if (starts(u8, rest, prefix)) return .{ "mlp.", rest };
    return .{ "", rest };
}

/// Borrowed result (input, literal or buf). Vision and MTP use separate loaders.
pub fn mapWeightName(buf: []u8, name: []const u8, sublayer_blocks: []const u16) !?[]const u8 {
    if (std.mem.find(u8, name, ".image_tokens_fake_quantizer") != null) return null;
    for ([_][]const u8{
        "mtp_",
        "vision_encoder.",
        "patch_merger.",
        "pre_mm_projector_norm.",
        "vision_language_adapter.",
        "mm_embeddings.vision_encoder.",
        "mm_embeddings.patch_merger.",
        "mm_embeddings.pre_mm_projector_norm.",
        "mm_embeddings.vision_language_projection.",
    }) |prefix|
        if (starts(u8, name, prefix)) return null;
    if (eql(u8, name, "tok_embeddings.weight") or eql(u8, name, "mm_embeddings.tok_embeddings.weight")) return "model.embed_tokens.weight";
    if (eql(u8, name, "norm.weight")) return "model.norm.weight";
    if (eql(u8, name, "output.weight")) return "lm_head.weight";
    if (eql(u8, name, "wide_residual_readout.read_logit")) return "model.wide_residual_readout.read_logit";
    if (!starts(u8, name, "layers.")) return name;
    const tail = name["layers.".len..];
    const dot = std.mem.findScalar(u8, tail, '.') orelse return name;
    if (dot == 0 or dot + 1 == tail.len) return name;
    for (tail[0..dot]) |ch| if (!std.ascii.isDigit(ch)) return name;
    const idx = std.fmt.parseInt(usize, tail[0..dot], 10) catch return error.InvalidSublayer;
    if (idx >= sublayer_blocks.len) return error.InvalidSublayer;
    const prefix, const leaf = layerName(tail[dot + 1 ..]);
    return try std.fmt.bufPrint(buf, "model.layers.{d}.{s}{s}", .{ sublayer_blocks[idx], prefix, leaf });
}

pub const mapMl5WeightName = mapWeightName;

const fixtures = @import("mistral5_fixtures.zig");
const fixture = fixtures.config;
const testing = std.testing;

test "mistral5 Nano sublayer ownership, value copy, and indexers" {
    try testing.expect(Config.isMistral5ParamsJson(fixture));
    try testing.expect(!Config.isMistral5ParamsJson("{}"));
    var c = try Config.parseParamsJson(testing.allocator, fixture);
    defer c.deinit(testing.allocator);
    // Copying by value must preserve layer slices with zero heap ownership.
    const copy = c;
    try testing.expectEqual(72, copy.n_sublayers);
    try testing.expectEqual(40, copy.n_blocks);
    try testing.expectEqual(32, copy.num_gdp_blocks);
    try testing.expectEqual(8, copy.num_dsa_blocks);
    try testing.expectEqual(28, copy.num_moe_blocks);
    try testing.expectEqual(4, copy.num_dense_blocks);
    try testing.expect(copy.fp8_trunk);
    try testing.expect(copy.gdp.lower_bound == null);
    try testing.expectEqualDeep(VisionConfig{}, copy.vision.?);
    const dsa = [_]u16{ 5, 12, 21, 30, 39, 48, 57, 64 };
    var cursor: u16 = 0;
    var bare: usize = 0;
    for (copy.layerSlice(), 0..) |l, i| {
        try testing.expectEqual(i, l.block_idx);
        try testing.expectEqual(cursor, l.mixer_sublayer);
        try testing.expectEqual(i, copy.sublayerMap()[cursor]);
        const full = std.mem.findScalar(u16, &dsa, cursor) != null;
        try testing.expectEqual(full, l.mixer == .full_attention);
        try testing.expectEqual(full, l.use_sparse);
        try testing.expectEqual(full, l.has_indexer);
        cursor += 1;
        if (std.mem.findScalar(u16, &dsa, cursor) != null) {
            try testing.expectEqual(.none, l.ffn);
            try testing.expect(l.ffn_sublayer == null);
            bare += 1;
        } else {
            try testing.expectEqual(cursor, l.ffn_sublayer.?);
            try testing.expectEqual(i, copy.sublayerMap()[cursor]);
            try testing.expectEqual(if (i < 2 or i >= 38) FfnType.dense else FfnType.moe, l.ffn);
            cursor += 1;
        }
    }
    try testing.expectEqual(8, bare);
    try testing.expectEqual(72, cursor);
    try testing.expectEqual(3072, copy.dim);
    try testing.expectEqual(1048576, copy.max_pos);
    try testing.expectEqualDeep(GdpConfig{}, copy.gdp);
    try testing.expectEqualDeep(MoeConfig{}, copy.moe);
    try testing.expectEqualDeep(WideResidualConfig{}, copy.wide_res);
    try testing.expectEqualDeep(DsaConfig{}, copy.dsa);
    try testing.expectEqualDeep(MtpConfig{ .shortcut_moe = true, .dsa = .{ .fp8_kv_cache = false } }, copy.mtp.?);
}

test "mistral5 Flash-422B params parse cleanly by value" {
    try testing.expect(Config.isMistral5ParamsJson(fixtures.flash_config));
    const c = try Config.parseParamsJson(testing.allocator, fixtures.flash_config);
    try testing.expectEqual(5632, c.dim);
    try testing.expectEqual(92, c.n_sublayers);
    try testing.expectEqual(52, c.n_blocks);
    try testing.expectEqual(40, c.num_gdp_blocks);
    try testing.expectEqual(12, c.num_dsa_blocks);
    try testing.expectEqual(36, c.num_moe_blocks);
    try testing.expectEqual(4, c.num_dense_blocks);
    try testing.expectEqual(22528, c.hidden_dim);
    try testing.expectEqual(32, c.n_heads);
    try testing.expectEqual(1, c.n_kv_heads);
    try testing.expectEqual(256, c.head_dim);
    try testing.expect(!c.fp8_trunk);
    try testing.expectEqual(40, c.gdp.n_qk_heads);
    try testing.expectEqual(40, c.gdp.n_v_heads);
    try testing.expectEqual(@as(?f32, -20.0), c.gdp.lower_bound);
    try testing.expectEqual(8, c.dsa.n_heads);
    try testing.expectEqual(128, c.dsa.head_dim);
    try testing.expectEqual(7168, c.moe.expert_hidden_dim);
    try testing.expectEqual(1536, c.moe.latent_dim);
    try testing.expect(c.moe.use_load_balancing_bias);
    try testing.expectEqual(RouterBiasSpace.logit, c.moe.router_bias_space);
    try testing.expect(!c.moe.bias_on_score);
    try testing.expect(c.moe.shortcut_moe);
    try testing.expect(!c.mtp.?.shortcut_moe);
    try testing.expectEqual(8, c.mtp.?.dsa.n_heads);
    try testing.expect(!c.mtp.?.dsa.fp8_kv_cache);
    try testing.expectEqualDeep(VisionConfig{}, c.vision.?);
    try testing.expectEqual(52, c.layerSlice().len);
    try testing.expectEqual(92, c.sublayerMap().len);
}

test "mistral5 hybrid grammar accepts adjacent and final mixers only" {
    for ([_][]const u8{ "", "-M", "E", "M--", "*EE", "M?", "M E" }) |bad|
        try expectError(error.InvalidHybridPattern, parseHybridPattern(testing.allocator, bad));
    var layout = try parseHybridPattern(testing.allocator, "M**EM");
    defer layout.deinit(testing.allocator);
    try testing.expectEqualSlices(u16, &.{ 0, 1, 2, 2, 3 }, layout.sublayer_to_block);
    try testing.expectEqual(.none, layout.layers[3].ffn);
}

test "mistral5 consolidated names use sublayers, including the shortcut branch" {
    const blocks = [_]u16{ 0, 0, 1 };
    var buf: [160]u8 = undefined;
    for ([_][2][]const u8{
        .{ "mm_embeddings.tok_embeddings.weight", "model.embed_tokens.weight" },
        .{ "layers.1.ffn.ffn.w1.weight", "model.layers.0.mlp.w1.weight" },
        .{ "layers.2.attention.wo.qscale_weight", "model.layers.1.self_attn.o_proj.qscale_weight" },
        .{ "layers.2.attention.decay.A_log", "model.layers.1.self_attn.A_log" },
        .{ "layers.1.shortcut_moe_connection.writer.discount.retention_logit", "model.layers.0.mlp.shortcut_wide_residual.retention_logit" },
        .{ "layers.0.attention_reader.read_logit", "model.layers.0.attention_wide_residual.read_logit" },
        .{ "layers.1.experts.7.w2.weight", "model.layers.0.mlp.experts.7.w2.weight" },
        .{ "unknown.weight", "unknown.weight" },
    }) |pair| try testing.expectEqualStrings(pair[1], (try mapWeightName(&buf, pair[0], &blocks)).?);
    for ([_][]const u8{
        "mtp_0.norm.weight",
        "mm_embeddings.vision_encoder.w",
        "vision_encoder.patch_conv.weight",
        "vision_language_adapter.w_in.weight",
        "x.image_tokens_fake_quantizer",
    }) |name|
        try testing.expect(try mapWeightName(&buf, name, &blocks) == null);
    try expectError(error.InvalidSublayer, mapWeightName(&buf, "layers.3.w", &blocks));
}

test "mistral5 DSA sharing is indexed by sublayer and requires an earlier provider" {
    var layout = try parseHybridPattern(testing.allocator, "M-**E*");
    defer layout.deinit(testing.allocator);
    for ([_][]const u8{
        "off,off,shared,full,off,off",
        "off,off,full,shared,off",
        "off,off,full,shared,off,off,off",
        "off,full,off,off,off,off",
    }) |modes| try expectError(error.InvalidDsaSharing, applySharing(layout, modes));
    try applySharing(layout, "off,off,full,shared,off,off");
    try testing.expect(layout.layers[1].has_indexer);
    try testing.expect(layout.layers[2].use_sparse and !layout.layers[2].has_indexer);
    try testing.expect(!layout.layers[3].use_sparse and !layout.layers[3].has_indexer);
}

test "mistral5 params reject mismatched counts and invalid geometry" {
    const a = testing.allocator;
    const count = try std.mem.replaceOwned(u8, a, fixture, "\"n_layers\": 72", "\"n_layers\": 40");
    defer a.free(count);
    try expectError(error.SublayerCountMismatch, Config.parseParamsJson(a, count));
    const gdp = try std.mem.replaceOwned(u8, a, fixture, "\"conv_kernel_size\": 4", "\"conv_kernel_size\": 0");
    defer a.free(gdp);
    try expectError(error.InvalidGdp, Config.parseParamsJson(a, gdp));
    const bad_lb = try std.mem.replaceOwned(u8, a, fixtures.flash_config, "\"lower_bound\": -20.0", "\"lower_bound\": 1.0");
    defer a.free(bad_lb);
    try expectError(error.InvalidGdp, Config.parseParamsJson(a, bad_lb));
    const bad_latent = try std.mem.replaceOwned(u8, a, fixture, "\"expert_latent_dim\": 768", "\"expert_latent_dim\": 770");
    defer a.free(bad_latent);
    try expectError(error.InvalidMoe, Config.parseParamsJson(a, bad_latent));
}

test "mistral5 pack defaults and version gate preserve raw Nano quantization" {
    const a = testing.allocator;
    const raw = try Config.parseParamsJson(a, fixture);
    try testing.expect(raw.pack == null);
    const meta = "\"sushi_mistral5_pack\":{\"format\":\"mistral5_lossless_v1\",\"pack_version\":1},";
    const json = "{" ++ meta ++ fixture[1..];
    const c = try Config.parseParamsJson(a, json);
    try testing.expectEqualDeep(PackConfig{}, c.pack.?);
    try testing.expectEqual(OutputCodec.bf16, c.pack.?.vision_codec);
    const fast = try Config.parseParamsJson(a, "{" ++ meta[0 .. meta.len - 2] ++ ",\"vision_codec\":\"fast8\"}," ++ fixture[1..]);
    try testing.expectEqual(OutputCodec.fast8, fast.pack.?.vision_codec);
    try testing.expect(c.fp8_trunk);
    inline for (.{ "lossless_v1", "version\":1" }, .{ "lossless_v2", "version\":2" }) |from, to| {
        const bad = try std.mem.replaceOwned(u8, a, json, from, to);
        defer a.free(bad);
        try expectError(error.InvalidMistral5Pack, Config.parseParamsJson(a, bad));
    }
}

test "mistral5 MTP KV quantization follows the pack unless enabled" {
    const bill = @import("mistral5_bill.zig");
    const Spec = @import("mistral5_state.zig").Spec;
    var c = try Config.parseParamsJson(testing.allocator, fixture);
    defer c.deinit(testing.allocator);
    c.applyRuntimeFlags(false);
    try testing.expect(!c.mtp.?.dsa.fp8_kv_cache);
    try testing.expectEqual(1156, bill.drafterBytesPerToken(&c));
    c.applyRuntimeFlags(true);
    try testing.expect(c.mtp.?.dsa.fp8_kv_cache);
    try testing.expectEqual(528, Spec.fromConfig(&c).kvWidth(c.num_dsa_blocks));
    try testing.expectEqual(660, bill.drafterBytesPerToken(&c));
    c.applyRuntimeFlags(false);
    try testing.expect(c.mtp.?.dsa.fp8_kv_cache);
    c.mtp = null;
    c.applyRuntimeFlags(true);
    try testing.expect(c.mtp == null);
}

test "mistral5 Pixtral vision codec bills every projection and scale" {
    const schema = @import("mistral5_weights.zig");
    const Counter = struct {
        bytes: u64 = 0,
        matrices: usize = 0,
        scales: usize = 0,
        expected: [2]c_int = undefined,

        pub fn get(self: *@This(), _: []const u8, name: []const u8, shape: []const c_int, kind: schema.Kind) !void {
            var size: u64 = if (kind == .i8) 1 else 2;
            for (shape) |x| size *= @intCast(x);
            self.bytes += size;
            switch (kind) {
                .i8 => {
                    try testing.expectEqual(2, shape.len);
                    self.expected = .{ @divExact(shape[1], 128), shape[0] };
                    self.matrices += 1;
                },
                .f16 => {
                    try testing.expect(std.mem.endsWith(u8, name, ".scales"));
                    try testing.expectEqualSlices(c_int, &self.expected, shape);
                    self.scales += 1;
                },
                .bf16 => {},
                else => return error.InvalidVisionWeight,
            }
        }
    };
    for ([_][]const u8{ fixture, fixtures.flash_config }, [_]u64{ 3339231232, 3394281472 }, [_]u64{ 1697013760, 1724968960 }) |json, bf, fast| {
        var c = try Config.parseParamsJson(testing.allocator, json);
        defer c.deinit(testing.allocator);
        for ([_]OutputCodec{ .bf16, .fast8 }) |codec| {
            c.pack = .{ .vision_codec = codec };
            var counter: Counter = .{};
            try schema.describeVision(&c, &counter);
            try testing.expectEqual(if (codec == .fast8) fast else bf, counter.bytes);
            try testing.expectEqual(@as(usize, if (codec == .fast8) 213 else 0), counter.matrices);
            try testing.expectEqual(counter.matrices, counter.scales);
        }
    }
}

test "mistral5 PAIR1 rejects unsupported clamp and router width before loading" {
    const a = testing.allocator;
    const json =
        \\{"sushi_mistral5_pack":{"format":"mistral5_stq_v1","pack_version":1,"expert_format":"pair1"},
    ++ fixture[1..];
    inline for (.{ "clamp_scale\": 16.0", "num_experts_per_tok\": 10" }, .{ "clamp_scale\": 8.0", "num_experts_per_tok\": 17" }) |from, to| {
        const bad = try std.mem.replaceOwned(u8, a, json, from, to);
        defer a.free(bad);
        try expectError(error.InvalidMistral5Pack, Config.parseParamsJson(a, bad));
    }
}

test "M5 hybrid probe marker requires STQ metadata" {
    const json =
        \\{"sushi_mistral5_pack":{"format":"mistral5_lossless_v1","pack_version":1,"expert_format":"mxfp4","hybrid_probe":true},
    ++ fixture[1..];
    try expectError(error.InvalidMistral5Pack, Config.parseParamsJson(testing.allocator, json));
}

test "Mistral v15 sampling defaults preserve explicit settings" {
    var config = struct { gen_temperature: ?f32 = null, gen_top_p: ?f32 = null, gen_min_p: ?f32 = null }{};
    samplingDefaults(&config);
    try testing.expectEqual(@as(f32, 1), config.gen_temperature.?);
    try testing.expectEqual(@as(f32, 1), config.gen_top_p.?);
    try testing.expectEqual(@as(f32, 0.005), config.gen_min_p.?);
    var existing = struct { gen_temperature: ?f32 = 0, gen_top_p: ?f32 = 0.75 }{};
    samplingDefaults(&existing);
    try testing.expectEqual(@as(f32, 0), existing.gen_temperature.?);
    try testing.expectEqual(@as(f32, 0.75), existing.gen_top_p.?);
}
