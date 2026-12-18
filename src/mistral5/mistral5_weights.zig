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
    mode: enum { bf16, mxfp8, fast8, fast6_g1 } = .bf16,
    scales: Arr = api.none,
};
pub const WideConnW = struct { read_logit: Arr, write_logit: Arr, retention_logit: Arr };
pub const GdpW = struct {
    in_proj: ?DenseLin = null,
    wq: DenseLin,
    wk: DenseLin,
    wv: DenseLin,
    wo: DenseLin,
    wo_gate: DenseLin,
    w_beta: DenseLin,
    w_decay: DenseLin,
    conv: Arr,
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
pub const DsaW = struct { qkv_proj: ?DenseLin = null, wq: DenseLin, wk: DenseLin, wv: DenseLin, wo: DenseLin, indexer: IndexerW };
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
    bank: Bank,
};
const ragged = @import("mistral5_lossless_kernels.zig");
const exl3 = @import("sushi_exl3");
/// STQ routed experts: `w1` as the `gate` bank `[latent -> hidden]`, `w2` as `down`. Trellis U16
/// `[E, in/16, out/16, n]` in pack order, `suh` F16 `[E, in]`, `svh` F16 `[E, out]`.
pub const StqBank = struct { gate: exl3.Proj, down: exl3.Proj, dec: exl3.format.Decode };
pub const Bank = union(enum) {
    dense: struct { w1: Arr, w1_scale: Arr, w2: Arr, w2_scale: Arr },
    ragged: ragged.RaggedBank,
    stq: StqBank,
    streamed: u16,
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
    tok_embeddings: DenseLin,
    output: DenseLin,
    norm: Arr,
    read_logit: Arr,
    blocks: []BlockW,
    mtp: ?MtpW = null,
    has_vision: bool,

    pub fn init(allocator: std.mem.Allocator, config: *const Config, weights: *const Weights, has_vision: bool) !ModelWeights {
        return initOpt(allocator, config, weights, has_vision, false);
    }

    pub fn initOpt(allocator: std.mem.Allocator, config: *const Config, weights: *const Weights, has_vision: bool, stream_experts: bool) !ModelWeights {
        var reader = Reader{ .weights = weights, .stream_experts = stream_experts };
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
    widen,
    i8,
    i32,
    f16,
    u32,
    u8,
    /// A pair-major STQ trellis (`<bank>.trellis_pm`) loaded in pack order as `<bank>.trellis`.
    trellis,
    pub fn dtype(self: Kind) api.Dtype {
        return switch (self) {
            .bf16 => .bfloat16,
            .f32, .widen => .float32,
            .i8 => .int8,
            .i32 => .int32,
            .f16 => .float16,
            .u32 => .uint32,
            .trellis => .uint16,
            else => .uint8,
        };
    }
};
const Reader = struct {
    weights: *const Weights,
    stream_experts: bool = false,

    pub fn skipTrunkExperts(self: *const Reader) bool {
        return self.stream_experts;
    }
    pub fn fusedFast6G1(self: *Reader, p: []const u8, comptime out_name: []const u8, _: []const []const u8, rows: []const c_int, k: c_int) !DenseLin {
        const n = try projectionRows(rows);
        return .{
            .mode = .fast6_g1,
            .weight = try self.get(p, out_name ++ ".weight", &.{ n, fast6Words(k) }, .i32),
            .scales = try self.get(p, out_name ++ ".scales", &.{ 1, n }, .f32),
        };
    }

    pub fn conv(self: *Reader, p: []const u8, rows: [3]c_int, k: c_int) !Arr {
        return self.get(p, "attention.conv", &.{ try convRows(rows), k }, .bf16);
    }

    fn field(self: *Reader, p: []const u8, suffix: []const u8) !Arr {
        var buf: [192]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}experts.{s}", .{ p, suffix });
        return self.weights.get(name) orelse {
            if (!@import("builtin").is_test) @import("../log.zig").err("[mistral5] MissingWeight in Reader.field: {s}\n", .{name});
            return error.MissingWeight;
        };
    }

    fn scales(self: *Reader, p: []const u8, comptime tag: []const u8) !ragged.Scales {
        return .{
            .raw = try self.field(p, tag ++ ".raw"),
            .codes = try self.field(p, tag ++ ".codes"),
            .scale_mode = try self.field(p, tag ++ ".scale_mode"),
            .lut = try self.field(p, tag ++ ".lut"),
            .row_base = try self.field(p, tag ++ ".row_base"),
            .row_off = try self.field(p, tag ++ ".row_off"),
            .esc_off = try self.field(p, tag ++ ".esc_off"),
            .esc_idx = try self.field(p, tag ++ ".esc_idx"),
            .esc_val = try self.field(p, tag ++ ".esc_val"),
        };
    }

    pub fn bank(self: *Reader, p: []const u8, m: cfg.MoeConfig) !ragged.RaggedBank {
        const expert_h = try self.field(p, "expert_h");
        const heights = try api.data(u32, expert_h);
        if (heights.len != m.num_experts) return error.InvalidWeightShape;
        return .{
            .max_h = @intCast(std.mem.max(u32, heights)),
            .expert_h = expert_h,
            .w1_data = try self.field(p, "w1_data"),
            .w2_data = try self.field(p, "w2_data"),
            .w1_offs16 = try self.field(p, "w1_offs16"),
            .w2_offs16 = try self.field(p, "w2_offs16"),
            .ws1_offs = try self.field(p, "ws1_offs"),
            .ws2_offs = try self.field(p, "ws2_offs"),
            .ws1 = try self.scales(p, "ws1"),
            .ws2 = try self.scales(p, "ws2"),
        };
    }

    pub fn get(self: *Reader, prefix: []const u8, suffix: []const u8, shape: []const c_int, kind: Kind) !Arr {
        var buf: [192]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix });
        const arr = self.weights.get(name) orelse {
            if (!@import("builtin").is_test) @import("../log.zig").err("[mistral5] MissingWeight in Reader.get: {s}\n", .{name});
            return error.MissingWeight;
        };
        if (api.dtype(arr) != kind.dtype() or !std.mem.eql(c_int, api.getShape(arr), shape)) return error.InvalidWeight;
        return arr;
    }
};

pub fn bindRaggedBankForTest(weights: *const Weights, p: []const u8, m: cfg.MoeConfig) !@import("mistral5_lossless_kernels.zig").RaggedBank {
    var reader = Reader{ .weights = weights };
    return reader.bank(p, m);
}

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
        .tok_embeddings = try linear(r, "", "tok_embeddings", vocab, dim, false, config.pack),
        .output = try linear(r, "", "output", vocab, dim, false, config.pack),
        .norm = try r.get("", "norm.weight", &.{dim}, .bf16),
        .read_logit = try r.get("", "wide_residual_readout.read_logit", &.{streams}, .widen),
    };
    var moe_idx: u16 = 0;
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
        b.ffn = if (layer.ffn == .moe) blk: {
            const idx = moe_idx;
            moe_idx += 1;
            break :blk .{ .moe = try moe(r, f, config, false, config.moe.shortcut_moe, idx) };
        } else .{ .dense = try mlp(r, f, "ffn.ffn", dim, hidden_dim, config.fp8_trunk, config.pack) };
    }
    if (config.mtp) |head| {
        const p = "mtp_layers.0.";
        const dim2 = try mulDim(config.dim, 2);
        result.mtp = .{
            .linear = try linear(r, "", "mtp_linear", dim, dim2, config.fp8_trunk, config.pack),
            .norm = try r.get("", "mtp_norm.weight", &.{dim}, .bf16),
            .norm_e = try r.get("", "mtp_norm_e.weight", &.{dim}, .bf16),
            .norm_h = try r.get("", "mtp_norm_h.weight", &.{dim}, .bf16),
            .attention_norm = try r.get(p, "attention_norm.weight", &.{dim}, .bf16),
            .attention = try dsa(r, p, config, head.dsa),
            .ffn_norm = try r.get(p, "ffn_norm.weight", &.{dim}, .bf16),
            .moe = try moe(r, p, config, true, head.shortcut_moe, 0),
        };
    }
    return result;
}

fn visionLinear(r: anytype, prefix: []const u8, comptime name: []const u8, n: c_int, k: c_int, fast8: bool) !void {
    const quant = fast8 and @rem(k, 128) == 0;
    _ = try r.get(prefix, name ++ ".weight", &.{ n, k }, if (quant) .i8 else .bf16);
    if (quant) _ = try r.get(prefix, name ++ ".scales", &.{ @divExact(k, 128), n }, .f16);
}

/// Emits all Pixtral vision tower weights matching mistral5_vision.Tower.init.
pub fn describeVision(config: *const Config, r: anytype) !void {
    const v = config.vision orelse return;
    const fast8 = if (config.pack) |meta| meta.vision_codec == .fast8 else false;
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
    try visionLinear(r, "", "patch_merger.merging_layer", vd, merged_in, fast8);
    try visionLinear(r, "", "vision_language_adapter.w_in", dim, vd, fast8);
    try visionLinear(r, "", "vision_language_adapter.w_out", dim, dim, fast8);

    var pbuf: [64]u8 = undefined;
    for (0..v.num_hidden_layers) |i| {
        const p = try std.fmt.bufPrint(&pbuf, "vision_encoder.transformer.layers.{d}.", .{i});
        _ = try r.get(p, "attention_norm.weight", &.{vd}, .bf16);
        try visionLinear(r, p, "attention.wq", vd, vd, fast8);
        try visionLinear(r, p, "attention.wk", vd, vd, fast8);
        try visionLinear(r, p, "attention.wv", vd, vd, fast8);
        try visionLinear(r, p, "attention.wo", vd, vd, fast8);
        _ = try r.get(p, "ffn_norm.weight", &.{vd}, .bf16);
        try visionLinear(r, p, "feed_forward.w1", vff, vd, fast8);
        try visionLinear(r, p, "feed_forward.w2", vd, vff, fast8);
        try visionLinear(r, p, "feed_forward.w3", vff, vd, fast8);
    }
}

fn conn(r: anytype, p: []const u8, comptime branch: []const u8, streams: c_int) !WideConnW {
    return .{
        .read_logit = try r.get(p, branch ++ "_connection.reader.read_logit", &.{streams}, .widen),
        .write_logit = try r.get(p, branch ++ "_connection.writer.write_logit", &.{streams}, .widen),
        .retention_logit = try r.get(p, branch ++ "_connection.writer.discount.retention_logit", &.{streams}, .widen),
    };
}
fn linear(r: anytype, p: []const u8, comptime name: []const u8, n: c_int, k: c_int, scaled: bool, pack: ?cfg.PackConfig) !DenseLin {
    const exact = comptime std.mem.eql(u8, name, "gate") or std.mem.eql(u8, name, "attention.indexer.wk") or std.mem.eql(u8, name, "attention.indexer.weights_proj");
    if (pack != null and !exact and @rem(k, 128) == 0) {
        const meta = pack.?;
        const codec: ?cfg.DenseCodec = if (comptime std.mem.eql(u8, name, "output"))
            (if (meta.output_codec == .fast8) .fast8 else null)
        else if (comptime std.mem.eql(u8, name, "tok_embeddings"))
            (if (meta.embedding_codec == .fast8) .fast8 else null)
        else
            meta.trunk_codec;
        if (codec) |mode| return switch (mode) {
            .fast8 => .{ .mode = .fast8, .weight = try r.get(p, name ++ ".weight", &.{ n, k }, .i8), .scales = try r.get(p, name ++ ".scales", &.{ @divExact(k, 128), n }, .f16) },
            .fast6_g1 => .{ .mode = .fast6_g1, .weight = try r.get(p, name ++ ".weight", &.{ n, fast6Words(k) }, .i32), .scales = try r.get(p, name ++ ".scales", &.{ 1, n }, .f32) },
        };
    }
    if (scaled) return .{
        .mode = .mxfp8,
        .scales = try r.get(p, name ++ ".qscale_weight", &.{ n, try divDim(k, 32) }, .scale),
        .weight = try r.get(p, name ++ ".weight", &.{ n, k }, .fp8),
    };
    return .{ .weight = try r.get(p, name ++ ".weight", &.{ n, k }, .bf16) };
}

pub fn convRows(rows: [3]c_int) !c_int {
    return dimCast(@as(u64, @intCast(rows[0])) + @as(u64, @intCast(rows[1])) + @as(u64, @intCast(rows[2])));
}

pub const convNames = [_][]const u8{ "attention.q_conv1d.weight", "attention.k_conv1d.weight", "attention.v_conv1d.weight" };
fn convolution(r: anytype, p: []const u8, rows: [3]c_int, k: c_int) !Arr {
    if (@hasDecl(@TypeOf(r.*), "conv")) return r.conv(p, rows, k);
    for (convNames, rows) |name, n| _ = try r.get(p, name, &.{ n, k }, .bf16);
    return api.none;
}
pub fn fast6Words(k: c_int) c_int {
    return @intCast(@import("../fast6_g1_tables.zig").wordsForK(@intCast(k)));
}

pub fn projectionRows(rows: []const c_int) !c_int {
    var total: c_int = 0;
    for (rows) |n| {
        if (n <= 0) return error.InvalidGeometry;
        total = std.math.add(c_int, total, n) catch return error.InvalidGeometry;
    }
    return dimCast(@intCast(total));
}

fn fuse(r: anytype, p: []const u8, comptime name: []const u8, names: []const []const u8, rows: []const c_int, dim: c_int, pack: ?cfg.PackConfig) !?DenseLin {
    if (@hasDecl(@TypeOf(r.*), "fusedFast6G1") and pack != null and pack.?.trunk_codec == .fast6_g1 and @rem(dim, 128) == 0)
        return try r.fusedFast6G1(p, name, names, rows, dim);
    return null;
}

const unused = DenseLin{ .weight = api.none };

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
    const fused = try fuse(r, p, "attention.in_proj", &.{ "attention.wq", "attention.wk", "attention.wv", "attention.wo_gate", "attention.w_decay", "attention.w_beta" }, &.{ qk_dim, k_dim, v_proj_dim, v_dim, decay_dim, beta_dim }, dim, config.pack);
    return .{
        .in_proj = fused,
        .wq = if (fused != null) unused else try linear(r, p, "attention.wq", qk_dim, dim, false, config.pack),
        .wk = if (fused != null) unused else try linear(r, p, "attention.wk", k_dim, dim, false, config.pack),
        .wv = if (fused != null) unused else try linear(r, p, "attention.wv", v_proj_dim, dim, false, config.pack),
        .wo = try linear(r, p, "attention.wo", dim, v_dim, false, config.pack),
        .wo_gate = if (fused != null) unused else try linear(r, p, "attention.wo_gate", v_dim, dim, false, config.pack),
        .w_beta = if (fused != null) unused else try linear(r, p, "attention.w_beta", beta_dim, dim, false, config.pack),
        .w_decay = if (fused != null) unused else try linear(r, p, "attention.w_decay", decay_dim, dim, false, config.pack),
        .conv = try convolution(r, p, .{ qk_dim, k_dim, v_proj_dim }, conv_k),
        .o_norm = try r.get(p, "attention.o_norm.weight", &.{v_dim}, .bf16),
        .A_log = try r.get(p, "attention.decay.A_log", &.{decay_dim}, .widen),
        .dt_bias = try r.get(p, "attention.decay.dt_bias", &.{decay_dim}, .widen),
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
    const fused = try fuse(r, p, "attention.qkv_proj", &.{ "attention.wq", "attention.wk", "attention.wv" }, &.{ q_dim, kv_dim, kv_dim }, dim, config.pack);
    return .{
        .qkv_proj = fused,
        .wq = if (fused != null) unused else try linear(r, p, "attention.wq", q_dim, dim, scaled_attn, config.pack),
        .wk = if (fused != null) unused else try linear(r, p, "attention.wk", kv_dim, dim, scaled_attn, config.pack),
        .wv = if (fused != null) unused else try linear(r, p, "attention.wv", kv_dim, dim, scaled_attn, config.pack),
        .wo = try linear(r, p, "attention.wo", dim, q_dim, scaled_attn, config.pack),
        .indexer = .{
            .wq_b = try linear(r, p, "attention.indexer.wq_b", idx_q_dim, dim, scaled_idx_q, config.pack),
            .wk = try linear(r, p, "attention.indexer.wk", idx_k_dim, dim, false, config.pack),
            .weights_proj = try linear(r, p, "attention.indexer.weights_proj", idx_heads, dim, false, config.pack),
            .k_norm = try r.get(p, "attention.indexer.k_norm.weight", &.{idx_k_dim}, .bf16),
            .k_norm_bias = try r.get(p, "attention.indexer.k_norm.bias", &.{idx_k_dim}, .bf16),
            .q_input_norm = try r.get(p, "attention.indexer.q_input_norm.weight", &.{dim}, .bf16),
            .q_input_norm_bias = try r.get(p, "attention.indexer.q_input_norm.bias", &.{dim}, .bf16),
        },
    };
}
fn mlp(r: anytype, p: []const u8, comptime name: []const u8, dim: c_int, n: c_int, scaled: bool, pack: ?cfg.PackConfig) !DenseMlpW {
    return .{
        .w1 = try linear(r, p, name ++ ".w1", n, dim, scaled, pack),
        .w2 = try linear(r, p, name ++ ".w2", dim, n, scaled, pack),
    };
}
fn moe(r: anytype, p: []const u8, config: *const Config, is_mtp: bool, has_shortcut: bool, moe_idx: u16) !LatentMoeW {
    const m = config.moe;
    const dim = try dimCast(config.dim);
    const streams = try dimCast(config.wide_res.num_streams);
    const e_cnt = try dimCast(m.num_experts);
    const latent = try dimCast(m.latent_dim);
    const hidden = try dimCast(m.expert_hidden_dim);
    const shared_hidden = try mulDim(m.num_shared_experts, m.expert_hidden_dim);
    const skip_bank = !is_mtp and @hasDecl(@TypeOf(r.*), "skipTrunkExperts") and r.skipTrunkExperts();
    const stq = if (is_mtp) null else if (config.pack) |pk| pk.stq_experts else null;
    if (skip_bank and stq != null) return error.Mistral5StqStreamingUnsupported;
    return .{
        .shortcut_moe_pre_norm = if (has_shortcut) try r.get(p, "shortcut_moe_pre_norm.weight", &.{dim}, .bf16) else null,
        .shortcut_read_logit = if (!is_mtp and has_shortcut) try r.get(p, "shortcut_moe_reader.read_logit", &.{streams}, .widen) else null,
        .gate = try linear(r, p, "gate", e_cnt, dim, false, config.pack),
        .router_biases = try r.get(p, "router_biases", &.{e_cnt}, .f32),
        .routed_expert_down_proj = try linear(r, p, "routed_expert_down_proj", latent, dim, false, config.pack),
        .routed_expert_norm = try r.get(p, "routed_expert_norm.weight", &.{latent}, .bf16),
        .routed_expert_up_proj = try linear(r, p, "routed_expert_up_proj", dim, latent, false, config.pack),
        .shared_experts = try mlp(r, p, "shared_experts", dim, shared_hidden, config.fp8_trunk, config.pack),
        .bank = if (skip_bank)
            .{ .streamed = moe_idx }
        else if (stq) |q|
            .{ .stq = .{
                .gate = try stqProj(r, p, "gate_proj", e_cnt, latent, hidden, q.rate.n),
                .down = try stqProj(r, p, "down_proj", e_cnt, hidden, latent, q.rate.n),
                .dec = q.dec,
            } }
        else if (config.pack != null)
            .{ .ragged = if (@hasDecl(@TypeOf(r.*), "bank")) try r.bank(p, m) else return error.InvalidMistral5Pack }
        else
            .{ .dense = .{
                .w1 = try r.get(p, "experts.w1.weight", &.{ e_cnt, hidden, try divDim(latent, 2) }, .experts),
                .w1_scale = try r.get(p, "experts.w1.weight_scale", &.{ e_cnt, hidden, try divDim(latent, 32) }, .experts),
                .w2 = try r.get(p, "experts.w2.weight", &.{ e_cnt, latent, try divDim(hidden, 2) }, .experts),
                .w2_scale = try r.get(p, "experts.w2.weight_scale", &.{ e_cnt, latent, try divDim(hidden, 32) }, .experts),
            } },
    };
}

fn stqProj(r: anytype, p: []const u8, comptime proj: []const u8, e: c_int, in: c_int, out: c_int, n: u32) !exl3.Proj {
    const pre = "mlp.switch_mlp." ++ proj ++ ".g0.";
    return .{
        .trellis = try r.get(p, pre ++ "trellis", &.{ e, try divDim(in, 16), try divDim(out, 16), @intCast(n) }, .trellis),
        .suh = try r.get(p, pre ++ "suh", &.{ e, in }, .f16),
        .svh = try r.get(p, pre ++ "svh", &.{ e, out }, .f16),
    };
}

test "mistral5 FAST6 projection fusion preserves Nano and Flash checkpoint order" {
    const fixtures = @import("mistral5_fixtures.zig");
    const store = @import("mistral5_store.zig");
    const Headers = struct {
        src: *store.Source,
        pub fn get(self: *@This(), p: []const u8, name: []const u8, shape: []const c_int, kind: Kind) !Arr {
            const a = self.src.arena.allocator();
            const key = try std.mem.concat(a, u8, &.{ p, name });
            const wire: @import("../safetensors.zig").WireDtype = switch (kind) {
                .bf16 => .bf16,
                .i32 => .i32,
                .f16 => .f16,
                .i8 => .i8,
                .fp8 => .f8_e4m3,
                .scale => .f8_e8m0,
                .widen, .f32 => .f32,
                else => unreachable,
            };
            var bytes: usize = wire.itemSize();
            for (shape) |n| bytes *= @intCast(n);
            try self.src.entries.put(a, key, .{ .fd = -1, .offset = 0, .entry = .{ .key = key, .shape = try a.dupe(c_int, shape), .wire_dtype = wire, .dtype = kind.dtype(), .offset = 0, .nbytes = bytes } });
            return api.none;
        }
    };
    for ([_][]const u8{ fixtures.config, fixtures.flash_config }) |json| {
        var src = store.Source{ .io = std.testing.io, .arena = .init(std.testing.allocator) };
        defer src.deinit();
        var c = try Config.parseParamsJson(src.arena.allocator(), json);
        var headers = Headers{ .src = &src };
        for ([_]?cfg.PackConfig{ null, null, .{ .trunk_codec = .fast8 }, .{} }, 0..) |pack, case| {
            c.fp8_trunk = case == 1;
            src.entries.clearRetainingCapacity();
            c.pack = pack;
            _ = try gdp(&headers, "g.", &c);
            _ = try dsa(&headers, "d.", &c, c.dsa);
            var plan = store.Plan{ .src = &src };
            const g = try gdp(&plan, "g.", &c);
            const d = try dsa(&plan, "d.", &c, c.dsa);
            const a = src.arena.allocator();
            var weights = Weights.init(a);
            // Reader borrows only dtype and shape, so no GPU storage is needed.
            for (plan.outputs.items) |out| {
                const t = try a.create(api.core_mod.Tensor);
                t.* = .{ .store = undefined, .offset = 0, .dtype = out.kind.dtype(), .ndim = @intCast(out.shape.len), .shape = undefined, .strides = undefined };
                @memcpy(t.shape[0..out.shape.len], out.shape);
                try weights.map.putNoClobber(out.name, api.core_mod.handle(t));
            }
            var reader = Reader{ .weights = &weights };
            const bound_g = try gdp(&reader, "g.", &c);
            const bound_d = try dsa(&reader, "d.", &c, c.dsa);
            try std.testing.expectEqual(src.entries.count(), plan.consumed);
            try std.testing.expect(bound_d.indexer.wk.weight.ctx != null);
            if (pack == null or pack.?.trunk_codec != .fast6_g1) {
                try std.testing.expect(g.in_proj == null and d.qkv_proj == null);
                try std.testing.expect(bound_g.in_proj == null and bound_d.qkv_proj == null);
                try std.testing.expect(bound_g.w_decay.weight.ctx != null and bound_d.wk.weight.ctx != null);
                continue;
            }
            try std.testing.expect(g.in_proj != null and d.qkv_proj != null);
            try std.testing.expect(bound_g.in_proj.?.mode == .fast6_g1 and bound_d.qkv_proj.?.mode == .fast6_g1);
            const names = [_][]const u8{ "wq", "wk", "wv", "wo_gate", "w_decay", "w_beta" };
            const widths = [_]c_int{ @intCast(772 * c.gdp.n_v_heads), @intCast((c.n_heads + 2 * c.n_kv_heads) * c.head_dim) };
            for ([_][]const u8{ "g.attention.in_proj", "d.attention.qkv_proj" }, widths, [_]usize{ 6, 3 }) |prefix, n, count| {
                var found: usize = 0;
                for (plan.outputs.items) |out| {
                    if (!std.mem.startsWith(u8, out.name, prefix)) continue;
                    const suffix = out.name[prefix.len..];
                    const words: c_int = @intCast(@import("../fast6_g1_tables.zig").wordsForK(c.dim));
                    try std.testing.expectEqualSlices(c_int, if (std.mem.eql(u8, suffix, ".weight")) &.{ n, words } else &.{ 1, n }, out.shape);
                    try std.testing.expectEqual(count, out.parts.len);
                    for (out.parts, names[0..count]) |part, name| {
                        try std.testing.expectEqualStrings(name, part.entry.key["g.attention.".len .. part.entry.key.len - suffix.len]);
                        try std.testing.expect(std.mem.endsWith(u8, part.entry.key, suffix));
                    }
                    found += 1;
                }
                try std.testing.expectEqual(2, found);
            }
        }
    }
}
