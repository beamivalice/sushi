//! Borrowed Cooler views. Keep the owning model_weights.Weights alive through the last forward.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;
const cfg = @import("mistral5_config.zig");
const Config = cfg.Config;
const DsaConfig = cfg.DsaConfig;
const Weights = @import("../model_weights.zig").Weights;

pub const DenseLin = struct {
    weight: Arr,
    /// Null for BF16. Otherwise weight holds E4M3fn bytes and each exponent covers 32 columns.
    qscale_weight: ?Arr = null,
};
pub const WideConnW = struct { read_logit: Arr, write_logit: Arr, retention_logit: Arr };
pub const GdpW = struct {
    wq: DenseLin,
    wk: DenseLin,
    wv: DenseLin,
    wo: DenseLin,
    wo_gate: DenseLin,
    w_beta: DenseLin,
    w_decay: DenseLin,
    q_conv1d: Arr,
    k_conv1d: Arr,
    v_conv1d: Arr,
    o_norm: Arr,
    A_log: Arr,
    dt_bias: Arr,
};
pub const IndexerW = struct {
    wq_b: DenseLin,
    wk: DenseLin,
    weights_proj: DenseLin,
    k_norm: Arr,
    k_norm_bias: Arr,
    q_input_norm: Arr,
    q_input_norm_bias: Arr,
};
pub const DsaW = struct { wq: DenseLin, wk: DenseLin, wv: DenseLin, wo: DenseLin, indexer: IndexerW };
pub const DenseMlpW = struct { w1: DenseLin, w2: DenseLin };
pub const LatentMoeW = struct {
    shortcut_moe_pre_norm: ?Arr,
    shortcut_read_logit: ?Arr,
    gate: DenseLin,
    router_biases: Arr,
    routed_expert_down_proj: DenseLin,
    routed_expert_norm: Arr,
    routed_expert_up_proj: DenseLin,
    shared_experts: DenseMlpW,
    /// Expert-major U8 [E,N,K/2] and [E,N,K/32], preserving checkpoint nibble order.
    w1: Arr,
    w1_scale: Arr,
    w2: Arr,
    w2_scale: Arr,
};
pub const BlockW = struct {
    attention_connection: WideConnW,
    attention_norm: Arr,
    attention: union(enum) { gdp: GdpW, dsa: DsaW },
    ffn_connection: ?WideConnW = null,
    ffn_norm: ?Arr = null,
    ffn: union(enum) { none, dense: DenseMlpW, moe: LatentMoeW } = .none,
};
pub const MtpW = struct {
    linear: DenseLin,
    norm: Arr,
    norm_e: Arr,
    norm_h: Arr,
    attention_norm: Arr,
    attention: DsaW,
    ffn_norm: Arr,
    moe: LatentMoeW,
};

pub const ModelWeights = struct {
    tok_embeddings: Arr,
    output: Arr,
    norm: Arr,
    read_logit: Arr,
    blocks: []BlockW,
    mtp: ?MtpW = null,
    has_vision: bool,

    pub fn init(allocator: std.mem.Allocator, config: *const Config, weights: *const Weights, has_vision: bool) !ModelWeights {
        var reader = Reader{ .weights = weights };
        return describe(allocator, config, &reader, has_vision);
    }

    pub fn deinit(self: *ModelWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.blocks);
        self.* = undefined;
    }
};

pub const Kind = enum {
    bf16,
    f32,
    fp8,
    scale,
    experts,
    pub fn dtype(self: Kind) api.Dtype {
        return switch (self) {
            .bf16 => .bfloat16,
            .f32 => .float32,
            else => .uint8,
        };
    }
};
const Reader = struct {
    weights: *const Weights,
    fn get(self: *Reader, prefix: []const u8, suffix: []const u8, shape: []const c_int, kind: Kind) !Arr {
        var buf: [192]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix });
        const arr = self.weights.get(name) orelse return error.MissingWeight;
        if (api.dtype(arr) != kind.dtype() or !std.mem.eql(c_int, api.getShape(arr), shape)) return error.InvalidWeight;
        return arr;
    }
};

fn dimCast(v: u64) !c_int {
    if (v == 0 or v > std.math.maxInt(c_int)) return error.InvalidGeometry;
    return @intCast(v);
}

fn mulDim(a: u64, b: u64) !c_int {
    return dimCast(std.math.mul(u64, a, b) catch return error.InvalidGeometry);
}

fn divDim(n: c_int, d: c_int) !c_int {
    if (n <= 0 or d <= 0 or @rem(n, d) != 0) return error.InvalidGeometry;
    return @divExact(n, d);
}

/// A single parameterized schema drives both preflight (Plan.get) and binding (Reader.get).
pub fn describe(allocator: std.mem.Allocator, config: *const Config, r: anytype, has_vision: bool) !ModelWeights {
    const layers = config.layerSlice();
    const sub_map = config.sublayerMap();
    const dim = try dimCast(config.dim);
    const vocab = try dimCast(config.vocab_size);
    const hidden_dim = try dimCast(config.hidden_dim);
    const streams = try dimCast(config.wide_res.num_streams);
    const blocks = try allocator.alloc(BlockW, layers.len);
    errdefer allocator.free(blocks);
    var result = ModelWeights{
        .blocks = blocks,
        .has_vision = has_vision,
        .tok_embeddings = try r.get("", "tok_embeddings.weight", &.{ vocab, dim }, .bf16),
        .output = try r.get("", "output.weight", &.{ vocab, dim }, .bf16),
        .norm = try r.get("", "norm.weight", &.{dim}, .bf16),
        .read_logit = try r.get("", "wide_residual_readout.read_logit", &.{streams}, .bf16),
    };
    for (layers, 0..) |layer, i| {
        if (layer.mixer_sublayer >= sub_map.len or sub_map[layer.mixer_sublayer] != i) return error.InvalidSublayer;
        var buf: [32]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, "layers.{d}.", .{layer.mixer_sublayer});
        const b = &blocks[i];
        if (layer.mixer == .full_attention and !layer.has_indexer) return error.InvalidDsa;
        b.* = .{
            .attention_connection = try conn(r, p, "attention", streams),
            .attention_norm = try r.get(p, "attention_norm.weight", &.{dim}, .bf16),
            .attention = if (layer.mixer == .full_attention) .{ .dsa = try dsa(r, p, config, config.dsa) } else .{ .gdp = try gdp(r, p, config) },
        };
        if (layer.ffn == .none) continue;
        const sub = layer.ffn_sublayer orelse return error.InvalidSublayer;
        if (sub >= sub_map.len or sub_map[sub] != i) return error.InvalidSublayer;
        // Megatron attaches the shortcut MoE and its FFN connection to the mixer.
        var fbuf: [32]u8 = undefined;
        const f = if (layer.ffn == .moe) p else try std.fmt.bufPrint(&fbuf, "layers.{d}.", .{sub});
        b.ffn_connection = try conn(r, f, "ffn", streams);
        b.ffn_norm = try r.get(f, "ffn_norm.weight", &.{dim}, .bf16);
        b.ffn = if (layer.ffn == .moe)
            .{ .moe = try moe(r, f, config, false, config.moe.shortcut_moe) }
        else
            .{ .dense = try mlp(r, f, "ffn.ffn", dim, hidden_dim, config.fp8_trunk) };
    }
    if (config.mtp) |head| {
        const p = "mtp_layers.0.";
        const dim2 = try mulDim(config.dim, 2);
        result.mtp = .{
            .linear = try linear(r, "", "mtp_linear", dim, dim2, config.fp8_trunk),
            .norm = try r.get("", "mtp_norm.weight", &.{dim}, .bf16),
            .norm_e = try r.get("", "mtp_norm_e.weight", &.{dim}, .bf16),
            .norm_h = try r.get("", "mtp_norm_h.weight", &.{dim}, .bf16),
            .attention_norm = try r.get(p, "attention_norm.weight", &.{dim}, .bf16),
            .attention = try dsa(r, p, config, head.dsa),
            .ffn_norm = try r.get(p, "ffn_norm.weight", &.{dim}, .bf16),
            .moe = try moe(r, p, config, true, head.shortcut_moe),
        };
    }
    return result;
}

/// Emits all Pixtral vision tower weights matching mistral5_vision.Tower.init.
pub fn describeVision(config: *const Config, r: anytype) !void {
    const v = config.vision orelse return;
    const dim = try dimCast(config.dim);
    const vd = try dimCast(v.hidden_size);
    const vff = try dimCast(v.intermediate_size);
    const vch = try dimCast(v.num_channels);
    const vp = try dimCast(v.patch_size);
    const merge_sq = std.math.mul(u64, v.spatial_merge_size, v.spatial_merge_size) catch return error.InvalidGeometry;
    const merged_in = try mulDim(v.hidden_size, merge_sq);

    _ = try r.get("", "vision_encoder.patch_conv.weight", &.{ vd, vch, vp, vp }, .bf16);
    _ = try r.get("", "vision_encoder.ln_pre.weight", &.{vd}, .bf16);
    if (v.add_pre_mm_projector_layer_norm) {
        _ = try r.get("", "pre_mm_projector_norm.weight", &.{vd}, .bf16);
    }
    _ = try r.get("", "patch_merger.merging_layer.weight", &.{ vd, merged_in }, .bf16);
    _ = try r.get("", "vision_language_adapter.w_in.weight", &.{ dim, vd }, .bf16);
    _ = try r.get("", "vision_language_adapter.w_out.weight", &.{ dim, dim }, .bf16);

    var pbuf: [64]u8 = undefined;
    for (0..v.num_hidden_layers) |i| {
        const p = try std.fmt.bufPrint(&pbuf, "vision_encoder.transformer.layers.{d}.", .{i});
        _ = try r.get(p, "attention_norm.weight", &.{vd}, .bf16);
        _ = try r.get(p, "attention.wq.weight", &.{ vd, vd }, .bf16);
        _ = try r.get(p, "attention.wk.weight", &.{ vd, vd }, .bf16);
        _ = try r.get(p, "attention.wv.weight", &.{ vd, vd }, .bf16);
        _ = try r.get(p, "attention.wo.weight", &.{ vd, vd }, .bf16);
        _ = try r.get(p, "ffn_norm.weight", &.{vd}, .bf16);
        _ = try r.get(p, "feed_forward.w1.weight", &.{ vff, vd }, .bf16);
        _ = try r.get(p, "feed_forward.w2.weight", &.{ vd, vff }, .bf16);
        _ = try r.get(p, "feed_forward.w3.weight", &.{ vff, vd }, .bf16);
    }
}

fn conn(r: anytype, p: []const u8, comptime branch: []const u8, streams: c_int) !WideConnW {
    return .{
        .read_logit = try r.get(p, branch ++ "_connection.reader.read_logit", &.{streams}, .bf16),
        .write_logit = try r.get(p, branch ++ "_connection.writer.write_logit", &.{streams}, .bf16),
        .retention_logit = try r.get(p, branch ++ "_connection.writer.discount.retention_logit", &.{streams}, .bf16),
    };
}
fn linear(r: anytype, p: []const u8, comptime name: []const u8, n: c_int, k: c_int, scaled: bool) !DenseLin {
    const scale = if (scaled) try r.get(p, name ++ ".qscale_weight", &.{ n, try divDim(k, 32) }, .scale) else null;
    return .{
        .qscale_weight = scale,
        .weight = try r.get(p, name ++ ".weight", &.{ n, k }, if (scaled) .fp8 else .bf16),
    };
}
fn gdp(r: anytype, p: []const u8, config: *const Config) !GdpW {
    const g = config.gdp;
    const dim = try dimCast(config.dim);
    const qk_dim = try mulDim(g.n_qk_heads, g.qk_head_dim);
    const v_dim = try mulDim(g.n_v_heads, g.v_head_dim);
    const k_dim = try mulDim(@intCast(qk_dim), g.num_householder);
    const v_proj_dim = try mulDim(@intCast(v_dim), g.num_householder);
    const beta_dim = try mulDim(g.n_v_heads, g.num_householder);
    const decay_dim = try dimCast(g.n_v_heads);
    const conv_k = try dimCast(g.conv_kernel_size);
    return .{
        .wq = try linear(r, p, "attention.wq", qk_dim, dim, false),
        .wk = try linear(r, p, "attention.wk", k_dim, dim, false),
        .wv = try linear(r, p, "attention.wv", v_proj_dim, dim, false),
        .wo = try linear(r, p, "attention.wo", dim, v_dim, false),
        .wo_gate = try linear(r, p, "attention.wo_gate", v_dim, dim, false),
        .w_beta = try linear(r, p, "attention.w_beta", beta_dim, dim, false),
        .w_decay = try linear(r, p, "attention.w_decay", decay_dim, dim, false),
        .q_conv1d = try r.get(p, "attention.q_conv1d.weight", &.{ qk_dim, conv_k }, .bf16),
        .k_conv1d = try r.get(p, "attention.k_conv1d.weight", &.{ k_dim, conv_k }, .bf16),
        .v_conv1d = try r.get(p, "attention.v_conv1d.weight", &.{ v_proj_dim, conv_k }, .bf16),
        .o_norm = try r.get(p, "attention.o_norm.weight", &.{v_dim}, .bf16),
        .A_log = try r.get(p, "attention.decay.A_log", &.{decay_dim}, .bf16),
        .dt_bias = try r.get(p, "attention.decay.dt_bias", &.{decay_dim}, .bf16),
    };
}
fn dsa(r: anytype, p: []const u8, config: *const Config, d: DsaConfig) !DsaW {
    const dim = try dimCast(config.dim);
    const q_dim = try mulDim(config.n_heads, config.head_dim);
    const kv_dim = try mulDim(config.n_kv_heads, config.head_dim);
    const idx_q_dim = try mulDim(d.n_heads, d.head_dim);
    const idx_k_dim = try dimCast(d.head_dim);
    const idx_heads = try dimCast(d.n_heads);
    const scaled_attn = config.fp8_trunk and config.quantize_attn_projections;
    const scaled_idx_q = config.fp8_trunk and config.quantize_indexer_q_projection;
    return .{
        .wq = try linear(r, p, "attention.wq", q_dim, dim, scaled_attn),
        .wk = try linear(r, p, "attention.wk", kv_dim, dim, scaled_attn),
        .wv = try linear(r, p, "attention.wv", kv_dim, dim, scaled_attn),
        .wo = try linear(r, p, "attention.wo", dim, q_dim, scaled_attn),
        .indexer = .{
            .wq_b = try linear(r, p, "attention.indexer.wq_b", idx_q_dim, dim, scaled_idx_q),
            .wk = try linear(r, p, "attention.indexer.wk", idx_k_dim, dim, false),
            .weights_proj = try linear(r, p, "attention.indexer.weights_proj", idx_heads, dim, false),
            .k_norm = try r.get(p, "attention.indexer.k_norm.weight", &.{idx_k_dim}, .bf16),
            .k_norm_bias = try r.get(p, "attention.indexer.k_norm.bias", &.{idx_k_dim}, .bf16),
            .q_input_norm = try r.get(p, "attention.indexer.q_input_norm.weight", &.{dim}, .bf16),
            .q_input_norm_bias = try r.get(p, "attention.indexer.q_input_norm.bias", &.{dim}, .bf16),
        },
    };
}
fn mlp(r: anytype, p: []const u8, comptime name: []const u8, dim: c_int, n: c_int, scaled: bool) !DenseMlpW {
    return .{
        .w1 = try linear(r, p, name ++ ".w1", n, dim, scaled),
        .w2 = try linear(r, p, name ++ ".w2", dim, n, scaled),
    };
}
fn moe(r: anytype, p: []const u8, config: *const Config, is_mtp: bool, has_shortcut: bool) !LatentMoeW {
    const m = config.moe;
    const dim = try dimCast(config.dim);
    const streams = try dimCast(config.wide_res.num_streams);
    const e_cnt = try dimCast(m.num_experts);
    const latent = try dimCast(m.latent_dim);
    const hidden = try dimCast(m.expert_hidden_dim);
    const shared_hidden = try mulDim(m.num_shared_experts, m.expert_hidden_dim);
    return .{
        .shortcut_moe_pre_norm = if (has_shortcut) try r.get(p, "shortcut_moe_pre_norm.weight", &.{dim}, .bf16) else null,
        .shortcut_read_logit = if (!is_mtp and has_shortcut) try r.get(p, "shortcut_moe_reader.read_logit", &.{streams}, .bf16) else null,
        .gate = try linear(r, p, "gate", e_cnt, dim, false),
        .router_biases = try r.get(p, "router_biases", &.{e_cnt}, .f32),
        .routed_expert_down_proj = try linear(r, p, "routed_expert_down_proj", latent, dim, false),
        .routed_expert_norm = try r.get(p, "routed_expert_norm.weight", &.{latent}, .bf16),
        .routed_expert_up_proj = try linear(r, p, "routed_expert_up_proj", dim, latent, false),
        .shared_experts = try mlp(r, p, "shared_experts", dim, shared_hidden, config.fp8_trunk),
        .w1 = try r.get(p, "experts.w1.weight", &.{ e_cnt, hidden, try divDim(latent, 2) }, .experts),
        .w1_scale = try r.get(p, "experts.w1.weight_scale", &.{ e_cnt, hidden, try divDim(latent, 32) }, .experts),
        .w2 = try r.get(p, "experts.w2.weight", &.{ e_cnt, latent, try divDim(hidden, 2) }, .experts),
        .w2_scale = try r.get(p, "experts.w2.weight_scale", &.{ e_cnt, latent, try divDim(hidden, 32) }, .experts),
    };
}
