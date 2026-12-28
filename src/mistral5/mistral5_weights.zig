//! Borrowed Cooler views. Keep the owning model_weights.Weights alive through the last forward.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;
const cfg = @import("mistral5_config.zig");
const store_mod = @import("mistral5_store.zig");
const types = @import("mistral5_types.zig");
pub const KGrainOffset = @import("../tp/k_grain_offset.zig").KGrainOffset;
const expectError = @import("../test_expect.zig").expectError;
const Config = cfg.Config;
const DsaConfig = cfg.DsaConfig;
const Weights = @import("../model_weights.zig").Weights;

pub const Pair1Meta = struct {
    words: []const u32,
    stride: usize,

    pub fn length(shape: []const c_int) !usize {
        if (shape.len != 2 or shape[0] <= 0 or shape[0] > 512 or (shape[1] != 3 and shape[1] != 4)) return error.InvalidWeightShape;
        return @intCast(shape[0] * shape[1]);
    }
};

pub const LoraGpu = struct {
    a_t: Arr = api.none,
    b: Arr = api.none,
    scale: f32 = 0.0,
    round: @import("../tensor/loop_ops.zig").Round = .sushi,
};

pub const DenseLin = struct {
    weight: Arr,
    mode: enum { bf16, mxfp8, fast8, fast6_g1 } = .bf16,
    scales: Arr = api.none,
    k_offset: KGrainOffset = .zero,
    lora: ?LoraGpu = null,

    pub inline fn hasLora(self: DenseLin) bool {
        return self.lora != null;
    }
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
const pair1_moe = @import("mistral5_pair1_moe.zig");
const ragged = @import("mistral5_lossless_kernels.zig");
pub const Bank = union(enum) {
    dense: struct { w1: Arr, w1_scale: Arr, w2: Arr, w2_scale: Arr },
    ragged: ragged.RaggedBank,
    pair1: pair1_moe.Pair1MoeBank,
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
    lora_owned: []Arr = &.{},

    pub fn init(allocator: std.mem.Allocator, config: *const Config, weights: *const Weights, has_vision: bool) !ModelWeights {
        return initOpt(allocator, config, weights, has_vision, false);
    }

    pub fn initOpt(allocator: std.mem.Allocator, config: *const Config, weights: *const Weights, has_vision: bool, stream_experts: bool) !ModelWeights {
        return initWithShard(allocator, config, weights, has_vision, stream_experts, try types.ShardInfo.fromConfig(config, 0, 1));
    }

    pub fn initWithShard(allocator: std.mem.Allocator, config: *const Config, weights: *const Weights, has_vision: bool, stream_experts: bool, shard: types.ShardInfo) !ModelWeights {
        var reader = Reader{ .weights = weights, .stream_experts = stream_experts };
        return describeWithShard(allocator, config, &reader, has_vision, shard);
    }

    pub fn deinit(self: *ModelWeights, allocator: std.mem.Allocator) void {
        for (self.lora_owned) |arr| api.free(arr);
        if (self.lora_owned.len > 0) allocator.free(self.lora_owned);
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
    u16,
    u8,
    pub fn dtype(self: Kind) api.Dtype {
        return switch (self) {
            .bf16 => .bfloat16,
            .f32, .widen => .float32,
            .i8 => .int8,
            .i32 => .int32,
            .f16 => .float16,
            .u32 => .uint32,
            .u16 => .uint16,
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

    pub fn hasField(self: *Reader, p: []const u8, suffix: []const u8) bool {
        var buf: [192]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "{s}experts.{s}", .{ p, suffix }) catch return false;
        return self.weights.get(name) != null;
    }

    fn field(self: *Reader, p: []const u8, suffix: []const u8) !Arr {
        var buf: [192]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}experts.{s}", .{ p, suffix });
        return self.weights.get(name) orelse {
            if (!@import("build_options").test_seams) @import("../log.zig").err("[mistral5] MissingWeight in Reader.field: {s}\n", .{name});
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

    pub fn pair1Meta(self: *Reader, p: []const u8) !Pair1Meta {
        const meta = try self.field(p, "pair1_meta");
        const shape = api.getShape(meta);
        if (api.dtype(meta) != .uint32) return error.InvalidWeightShape;
        _ = try Pair1Meta.length(shape);
        return .{ .words = try api.data(u32, meta), .stride = @intCast(shape[1]) };
    }

    pub fn bank(self: *Reader, p: []const u8, m: cfg.MoeConfig) !ragged.RaggedBank {
        return self.bankRange(p, m, 0, m.num_experts);
    }

    pub fn bankRange(self: *Reader, p: []const u8, m: cfg.MoeConfig, e_lo: usize, e_hi: usize) !ragged.RaggedBank {
        const expert_h = try self.field(p, "expert_h");
        const heights = try api.data(u32, expert_h);
        if (e_lo >= e_hi or heights.len != e_hi - e_lo) return error.InvalidWeightShape;
        const max_h_u32 = std.mem.max(u32, heights);
        const max_h: c_int = @intCast(max_h_u32);
        const aligned_h = std.mem.alignForward(u64, m.expert_hidden_dim, 32);
        const canonical_h: c_int = if (aligned_h >= max_h_u32 and aligned_h <= 7168)
            @intCast(aligned_h)
        else
            max_h;
        return .{
            .max_h = max_h,
            .canonical_h = canonical_h,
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
            if (!@import("build_options").test_seams) @import("../log.zig").err("[mistral5] MissingWeight in Reader.get: {s}\n", .{name});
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
    return describeWithShard(allocator, config, r, has_vision, try types.ShardInfo.fromConfig(config, 0, 1));
}

pub fn describeWithShard(allocator: std.mem.Allocator, config: *const Config, r: anytype, has_vision: bool, shard: types.ShardInfo) !ModelWeights {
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
            .attention = if (layer.mixer == .full_attention) .{ .dsa = try dsaSharded(r, p, config, config.dsa, shard) } else .{ .gdp = try gdpSharded(r, p, config, shard) },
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
            break :blk .{ .moe = try moeSharded(allocator, r, f, config, false, config.moe.shortcut_moe, idx, shard) };
        } else .{ .dense = try mlpSliced(
            r,
            f,
            "ffn.ffn",
            dim,
            hidden_dim,
            if (shard.isActive()) .{ shard.hidden_lo, shard.hidden_hi } else null,
            config.fp8_trunk,
            config.pack,
        ) };
    }
    if (config.mtp) |head| if (!shard.isFollower()) {
        const p = "mtp_layers.0.";
        const dim2 = try mulDim(config.dim, 2);
        const full_shard = try types.ShardInfo.fromConfig(config, 0, 1);
        result.mtp = .{
            .linear = try linear(r, "", "mtp_linear", dim, dim2, config.fp8_trunk, config.pack),
            .norm = try r.get("", "mtp_norm.weight", &.{dim}, .bf16),
            .norm_e = try r.get("", "mtp_norm_e.weight", &.{dim}, .bf16),
            .norm_h = try r.get("", "mtp_norm_h.weight", &.{dim}, .bf16),
            .attention_norm = try r.get(p, "attention_norm.weight", &.{dim}, .bf16),
            .attention = try dsaSharded(r, p, config, head.dsa, full_shard),
            .ffn_norm = try r.get(p, "ffn_norm.weight", &.{dim}, .bf16),
            .moe = try moeSharded(allocator, r, p, config, true, head.shortcut_moe, 0, full_shard),
        };
    };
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
fn tableCodec(codec: cfg.OutputCodec) ?cfg.DenseCodec {
    return switch (codec) {
        .bf16 => null,
        .fast6_g1 => .fast6_g1,
        .fast8 => .fast8,
    };
}

fn getMaybeSliced(r: anytype, p: []const u8, suffix: []const u8, full_shape: []const c_int, kind: Kind, slice: store_mod.SliceSpec) !Arr {
    if (slice != .none and @hasDecl(@TypeOf(r.*), "getSliced")) {
        return r.getSliced(p, suffix, full_shape, kind, slice);
    }
    var out_buf: [8]c_int = undefined;
    const out_shape = try store_mod.slicedShape(full_shape, slice, &out_buf);
    return r.get(p, suffix, out_shape, kind);
}

fn linear(r: anytype, p: []const u8, comptime name: []const u8, n: c_int, k: c_int, scaled: bool, pack: ?cfg.PackConfig) !DenseLin {
    return linearSliced(r, p, name, n, k, null, null, scaled, pack);
}

fn linearSliced(
    r: anytype,
    p: []const u8,
    comptime name: []const u8,
    n: c_int,
    k: c_int,
    slice_n: ?[2]usize,
    slice_k: ?[2]usize,
    scaled: bool,
    pack: ?cfg.PackConfig,
) !DenseLin {
    std.debug.assert(!(slice_n != null and slice_k != null));
    const exact = comptime std.mem.eql(u8, name, "gate") or std.mem.eql(u8, name, "attention.indexer.wk") or std.mem.eql(u8, name, "attention.indexer.weights_proj");
    if (pack != null and !exact and @rem(k, 128) == 0) {
        const meta = pack.?;
        const codec: ?cfg.DenseCodec = if (comptime std.mem.eql(u8, name, "output"))
            tableCodec(meta.output_codec)
        else if (comptime std.mem.eql(u8, name, "tok_embeddings"))
            tableCodec(meta.embedding_codec)
        else
            meta.trunk_codec;
        if (codec) |mode| {
            const k_offset: KGrainOffset = if (slice_k) |sk| blk: {
                if (sk[0] >= sk[1] or sk[1] > @as(usize, @intCast(k)) or sk[1] % 128 != 0) return error.InvalidGeometry;
                break :blk try KGrainOffset.checkedFromElements(std.math.cast(u32, sk[0]) orelse return error.InvalidGeometry);
            } else .zero;
            return switch (mode) {
                .fast8 => blk: {
                    const w_sl: store_mod.SliceSpec = if (slice_n) |sn|
                        .{ .rows = .{ .lo = sn[0], .hi = sn[1] } }
                    else if (slice_k) |sk|
                        .{ .cols = .{ .lo = sk[0], .hi = sk[1] } }
                    else
                        .none;
                    // FAST8 scales are group-major [K/128, N]: N-slice slices cols, K-slice slices rows!
                    const s_sl: store_mod.SliceSpec = if (slice_n) |sn|
                        .{ .cols = .{ .lo = sn[0], .hi = sn[1] } }
                    else if (slice_k) |sk|
                        .{ .rows = .{ .lo = sk[0] / 128, .hi = sk[1] / 128 } }
                    else
                        .none;
                    break :blk .{
                        .mode = .fast8,
                        .weight = try getMaybeSliced(r, p, name ++ ".weight", &.{ n, k }, .i8, w_sl),
                        .scales = try getMaybeSliced(r, p, name ++ ".scales", &.{ @divExact(k, 128), n }, .f16, s_sl),
                        .k_offset = k_offset,
                    };
                },
                .fast6_g1 => blk: {
                    const w_sl: store_mod.SliceSpec = if (slice_n) |sn|
                        .{ .rows = .{ .lo = sn[0], .hi = sn[1] } }
                    else if (slice_k) |sk|
                        .{ .cols_fast6_g1 = .{ .full_k = @intCast(k), .g_lo = sk[0] / 128, .g_hi = sk[1] / 128 } }
                    else
                        .none;
                    const s_sl: store_mod.SliceSpec = if (slice_n) |sn|
                        .{ .rows = .{ .lo = sn[0], .hi = sn[1] } }
                    else
                        .none;
                    break :blk .{
                        .mode = .fast6_g1,
                        .weight = try getMaybeSliced(r, p, name ++ ".weight", &.{ n, fast6Words(k) }, .i32, w_sl),
                        .scales = try getMaybeSliced(r, p, name ++ ".scales", &.{ 1, n }, .f32, s_sl),
                        .k_offset = k_offset,
                    };
                },
            };
        }
    }
    if (scaled) {
        const s_sl: store_mod.SliceSpec = if (slice_n) |sn|
            .{ .rows = .{ .lo = sn[0], .hi = sn[1] } }
        else if (slice_k) |sk|
            .{ .cols = .{ .lo = sk[0] / 32, .hi = sk[1] / 32 } }
        else
            .none;
        const w_sl: store_mod.SliceSpec = if (slice_n) |sn|
            .{ .rows = .{ .lo = sn[0], .hi = sn[1] } }
        else if (slice_k) |sk|
            .{ .cols = .{ .lo = sk[0], .hi = sk[1] } }
        else
            .none;
        return .{
            .mode = .mxfp8,
            .scales = try getMaybeSliced(r, p, name ++ ".qscale_weight", &.{ n, try divDim(k, 32) }, .scale, s_sl),
            .weight = try getMaybeSliced(r, p, name ++ ".weight", &.{ n, k }, .fp8, w_sl),
        };
    }
    const w_sl: store_mod.SliceSpec = if (slice_n) |sn|
        .{ .rows = .{ .lo = sn[0], .hi = sn[1] } }
    else if (slice_k) |sk|
        .{ .cols = .{ .lo = sk[0], .hi = sk[1] } }
    else
        .none;
    return .{ .weight = try getMaybeSliced(r, p, name ++ ".weight", &.{ n, k }, .bf16, w_sl) };
}

pub fn convRows(rows: [3]c_int) !c_int {
    return dimCast(@as(u64, @intCast(rows[0])) + @as(u64, @intCast(rows[1])) + @as(u64, @intCast(rows[2])));
}

pub const convNames = [_][]const u8{ "attention.q_conv1d.weight", "attention.k_conv1d.weight", "attention.v_conv1d.weight" };
fn convolutionSliced(r: anytype, p: []const u8, rows: [3]c_int, row_ranges: ?[3][2]usize, k: c_int) !Arr {
    if (row_ranges != null and @hasDecl(@TypeOf(r.*), "convSliced")) return r.convSliced(p, rows, row_ranges, k);
    if (@hasDecl(@TypeOf(r.*), "conv")) {
        const use_rows: [3]c_int = if (row_ranges) |rr|
            .{ @intCast(rr[0][1] - rr[0][0]), @intCast(rr[1][1] - rr[1][0]), @intCast(rr[2][1] - rr[2][0]) }
        else
            rows;
        return r.conv(p, use_rows, k);
    }
    for (convNames, rows, 0..) |name, n, i| {
        const sl: store_mod.SliceSpec = if (row_ranges) |rr| .{ .rows = .{ .lo = rr[i][0], .hi = rr[i][1] } } else .none;
        _ = try getMaybeSliced(r, p, name, &.{ n, k }, .bf16, sl);
    }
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

fn fuseSliced(r: anytype, p: []const u8, comptime name: []const u8, names: []const []const u8, full_rows: []const c_int, row_ranges: ?[]const [2]usize, dim: c_int, pack: ?cfg.PackConfig) !?DenseLin {
    if (pack == null or pack.?.trunk_codec != .fast6_g1 or @rem(dim, 128) != 0) return null;
    if (row_ranges != null and @hasDecl(@TypeOf(r.*), "fusedFast6G1Sliced")) {
        return try r.fusedFast6G1Sliced(p, name, names, full_rows, row_ranges, dim);
    }
    if (@hasDecl(@TypeOf(r.*), "fusedFast6G1")) {
        var local_buf: [8]c_int = undefined;
        const use_rows = if (row_ranges) |rr| blk: {
            for (rr, 0..) |rng, i| local_buf[i] = @intCast(rng[1] - rng[0]);
            break :blk local_buf[0..names.len];
        } else full_rows;
        return try r.fusedFast6G1(p, name, names, use_rows, dim);
    }
    return null;
}

const unused = DenseLin{ .weight = api.none };

fn gdp(r: anytype, p: []const u8, config: *const Config) !GdpW {
    return gdpSharded(r, p, config, try types.ShardInfo.fromConfig(config, 0, 1));
}

fn gdpSharded(r: anytype, p: []const u8, config: *const Config, shard: types.ShardInfo) !GdpW {
    const g = config.gdp;
    const dim = try dimCast(config.dim);
    const qk_dim = try mulDim(g.n_qk_heads, g.qk_head_dim);
    const v_dim = try mulDim(g.n_v_heads, g.v_head_dim);
    const k_dim = try mulDim(@intCast(qk_dim), g.num_householder);
    const v_proj_dim = try mulDim(@intCast(v_dim), g.num_householder);
    const beta_dim = try mulDim(g.n_v_heads, g.num_householder);
    const decay_dim = try dimCast(g.n_v_heads);
    const conv_k = try dimCast(g.conv_kernel_size);
    const active = shard.isActive();
    const h_lo: usize = shard.gdp_head_lo;
    const h_hi: usize = shard.gdp_head_hi;
    const q_r: [2]usize = .{ h_lo * g.qk_head_dim, h_hi * g.qk_head_dim };
    const k_r: [2]usize = .{ q_r[0] * g.num_householder, q_r[1] * g.num_householder };
    const og_r: [2]usize = .{ h_lo * g.v_head_dim, h_hi * g.v_head_dim };
    const v_r: [2]usize = .{ og_r[0] * g.num_householder, og_r[1] * g.num_householder };
    const dec_r: [2]usize = .{ h_lo, h_hi };
    const beta_r: [2]usize = .{ h_lo * g.num_householder, h_hi * g.num_householder };
    const in_ranges = [_][2]usize{ q_r, k_r, v_r, og_r, dec_r, beta_r };
    const fused = try fuseSliced(
        r,
        p,
        "attention.in_proj",
        &.{ "attention.wq", "attention.wk", "attention.wv", "attention.wo_gate", "attention.w_decay", "attention.w_beta" },
        &.{ qk_dim, k_dim, v_proj_dim, v_dim, decay_dim, beta_dim },
        if (active) &in_ranges else null,
        dim,
        config.pack,
    );
    return .{
        .in_proj = fused,
        .wq = if (fused != null) unused else try linearSliced(r, p, "attention.wq", qk_dim, dim, if (active) q_r else null, null, false, config.pack),
        .wk = if (fused != null) unused else try linearSliced(r, p, "attention.wk", k_dim, dim, if (active) k_r else null, null, false, config.pack),
        .wv = if (fused != null) unused else try linearSliced(r, p, "attention.wv", v_proj_dim, dim, if (active) v_r else null, null, false, config.pack),
        .wo = try linearSliced(r, p, "attention.wo", dim, v_dim, null, if (active) og_r else null, false, config.pack),
        .wo_gate = if (fused != null) unused else try linearSliced(r, p, "attention.wo_gate", v_dim, dim, if (active) og_r else null, null, false, config.pack),
        .w_beta = if (fused != null) unused else try linearSliced(r, p, "attention.w_beta", beta_dim, dim, if (active) beta_r else null, null, false, config.pack),
        .w_decay = if (fused != null) unused else try linearSliced(r, p, "attention.w_decay", decay_dim, dim, if (active) dec_r else null, null, false, config.pack),
        .conv = try convolutionSliced(r, p, .{ qk_dim, k_dim, v_proj_dim }, if (active) .{ q_r, k_r, v_r } else null, conv_k),
        .o_norm = try getMaybeSliced(r, p, "attention.o_norm.weight", &.{v_dim}, .bf16, if (active) .{ .rows = .{ .lo = og_r[0], .hi = og_r[1] } } else .none),
        .A_log = try getMaybeSliced(r, p, "attention.decay.A_log", &.{decay_dim}, .widen, if (active) .{ .rows = .{ .lo = dec_r[0], .hi = dec_r[1] } } else .none),
        .dt_bias = try getMaybeSliced(r, p, "attention.decay.dt_bias", &.{decay_dim}, .widen, if (active) .{ .rows = .{ .lo = dec_r[0], .hi = dec_r[1] } } else .none),
    };
}
fn dsa(r: anytype, p: []const u8, config: *const Config, d: DsaConfig) !DsaW {
    return dsaSharded(r, p, config, d, try types.ShardInfo.fromConfig(config, 0, 1));
}

fn dsaSharded(r: anytype, p: []const u8, config: *const Config, d: DsaConfig, shard: types.ShardInfo) !DsaW {
    const dim = try dimCast(config.dim);
    const q_dim = try mulDim(config.n_heads, config.head_dim);
    const kv_dim = try mulDim(config.n_kv_heads, config.head_dim);
    const idx_q_dim = try mulDim(d.n_heads, d.head_dim);
    const idx_k_dim = try dimCast(d.head_dim);
    const idx_heads = try dimCast(d.n_heads);
    const scaled_attn = config.fp8_trunk and config.quantize_attn_projections;
    const scaled_idx_q = config.fp8_trunk and config.quantize_indexer_q_projection;
    const active = shard.isActive();
    const q_r: [2]usize = .{ @as(usize, shard.q_head_lo) * config.head_dim, @as(usize, shard.q_head_hi) * config.head_dim };
    const kv_r: [2]usize = .{ 0, @intCast(kv_dim) };
    const qkv_ranges = [_][2]usize{ q_r, kv_r, kv_r };
    const fused = try fuseSliced(r, p, "attention.qkv_proj", &.{ "attention.wq", "attention.wk", "attention.wv" }, &.{ q_dim, kv_dim, kv_dim }, if (active) &qkv_ranges else null, dim, config.pack);
    return .{
        .qkv_proj = fused,
        .wq = if (fused != null) unused else try linearSliced(r, p, "attention.wq", q_dim, dim, if (active) q_r else null, null, scaled_attn, config.pack),
        .wk = if (fused != null) unused else try linear(r, p, "attention.wk", kv_dim, dim, scaled_attn, config.pack),
        .wv = if (fused != null) unused else try linear(r, p, "attention.wv", kv_dim, dim, scaled_attn, config.pack),
        .wo = try linearSliced(r, p, "attention.wo", dim, q_dim, null, if (active) q_r else null, scaled_attn, config.pack),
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
fn mlpSliced(r: anytype, p: []const u8, comptime name: []const u8, dim: c_int, n: c_int, n_range: ?[2]usize, scaled: bool, pack: ?cfg.PackConfig) !DenseMlpW {
    return .{
        .w1 = try linearSliced(r, p, name ++ ".w1", n, dim, n_range, null, scaled, pack),
        .w2 = try linearSliced(r, p, name ++ ".w2", dim, n, null, n_range, scaled, pack),
    };
}
const columns = @import("../pair1_slots.zig").columns;

// Plan.get validates each on-disk shape. Fold its pieces before reservation so
// reads land directly in the six final arena slots, without a second weight copy.
fn coalesce(plan: *@import("mistral5_store.zig").Plan, p: []const u8, groups: usize, stride: usize, prefixes: []const u32) !void {
    const a = plan.src.arena.allocator();
    const start = plan.outputs.items.len - groups * columns.len;
    const meta = &plan.outputs.items[start - 1];
    meta.parts = &.{};
    meta.shape = try a.dupe(c_int, &.{ @intCast(groups), @intCast(stride) });
    meta.size = prefixes.len * @sizeOf(u32);
    meta.initial = std.mem.sliceAsBytes(prefixes);
    const fields = plan.outputs.items[start..];
    for (columns, 0..) |name, j| {
        const parts = try a.alloc(std.meta.Elem(@TypeOf(fields[j].parts)), groups);
        var size: usize = 0;
        for (parts, 0..) |*part, i| {
            const out = fields[i * columns.len + j];
            part.* = out.parts[0];
            size += out.size;
        }
        fields[j] = .{ .name = try std.mem.concat(a, u8, &.{ p, "experts.", name }), .shape = try a.dupe(c_int, &.{@intCast(size / 2)}), .kind = fields[j].kind, .parts = parts, .size = size };
    }
    plan.outputs.shrinkRetainingCapacity(start + columns.len);
}

pub fn pair1Bank(a: std.mem.Allocator, r: anytype, p: []const u8, m: cfg.MoeConfig, meta: Pair1Meta) !pair1_moe.Pair1MoeBank {
    return pair1BankRange(a, r, p, m, meta, 0, m.num_experts);
}

pub fn pair1BankRange(a: std.mem.Allocator, r: anytype, p: []const u8, m: cfg.MoeConfig, meta: Pair1Meta, e_lo: usize, e_hi: usize) !pair1_moe.Pair1MoeBank {
    if ((meta.stride != 3 and meta.stride != 4) or meta.words.len == 0 or meta.words.len % meta.stride != 0 or
        meta.words.len / meta.stride > m.num_experts or m.num_experts > 512 or e_lo >= e_hi or e_hi > m.num_experts) return error.InvalidWeightShape;
    const local_e = e_hi - e_lo;
    const binding = @TypeOf(r.*) == Reader;
    const planning = @TypeOf(r.*) == @import("mistral5_store.zig").Plan;
    const groups = meta.words.len / meta.stride;
    const prefixes = if (planning) try a.alloc(u32, meta.words.len) else {};
    var layout = pair1_moe.Layout{ .width = m.latent_dim };
    var kept_groups: usize = 0;
    var full_cursor: usize = 0;
    for (0..groups) |i| {
        const pos = i * meta.stride;
        const row = meta.words[pos..][0..meta.stride];
        const base = layout.experts;
        const count: u32 = if (binding) blk: {
            const end: u32 = if (i + 1 == groups) @intCast(local_e) else meta.words[pos + meta.stride] & 511;
            if (end <= base) return error.InvalidWeightShape;
            break :blk end - base;
        } else row[0];
        const hidden = if (binding) ((row[0] >> 9) & 63) * 128 else row[1];
        const n1 = if (binding) ((row[1] & 31) + 1) * 2 else row[2];
        const n2 = if (binding) ((row[2] & 31) + 1) * 2 else row[row.len - 1];
        if (hidden > std.mem.alignForward(u64, m.expert_hidden_dim, 128)) return error.InvalidWeightShape;
        if (binding) {
            try layout.append(count, hidden, n1, n2);
            const prefix = layout.entries[base].prefix(base);
            if (!std.mem.eql(u32, row[0..3], &prefix)) return error.InvalidWeightShape;
        } else {
            const g_lo = full_cursor;
            const g_hi = full_cursor + count;
            full_cursor = g_hi;
            const ov_lo = @max(g_lo, e_lo);
            const ov_hi = @min(g_hi, e_hi);
            var buf: [96]u8 = undefined;
            const key = try std.fmt.bufPrint(&buf, "{s}experts.g{d}.", .{ p, i });
            const c: c_int = @intCast(count);
            const h: c_int = @intCast(hidden);
            const l: c_int = @intCast(layout.width);
            if (ov_lo < ov_hi) {
                const take_n: u32 = @intCast(ov_hi - ov_lo);
                try layout.append(take_n, hidden, n1, n2);
                const prefix = layout.entries[base].prefix(base);
                if (planning) {
                    const out_pos = kept_groups * meta.stride;
                    prefixes[out_pos..][0..3].* = prefix;
                    if (meta.stride == 4) prefixes[out_pos + 3] = 0;
                }
                const sl: store_mod.SliceSpec = if (ov_lo == g_lo and ov_hi == g_hi)
                    .none
                else
                    .{ .rows = .{ .lo = ov_lo - g_lo, .hi = ov_hi - g_lo } };
                inline for (.{ n1, n2 }, 0..) |rate, side| {
                    const k = if (side == 0) l else h;
                    const n = if (side == 0) h else l;
                    _ = try getMaybeSliced(r, key, columns[3 * side], &.{ c, @divExact(n, 32), @divExact(k, 16), 2, @intCast(rate) }, .u16, sl);
                    _ = try getMaybeSliced(r, key, columns[3 * side + 1], &.{ c, k }, .f16, sl);
                    _ = try getMaybeSliced(r, key, columns[3 * side + 2], &.{ c, n }, .f16, sl);
                }
                kept_groups += 1;
            } else if (planning) {
                inline for (.{ n1, n2 }, 0..) |rate, side| {
                    const k = if (side == 0) l else h;
                    const n = if (side == 0) h else l;
                    const s0 = [_]c_int{ c, @divExact(n, 32), @divExact(k, 16), 2, @intCast(rate) };
                    const s1 = [_]c_int{ c, k };
                    const s2 = [_]c_int{ c, n };
                    var kbuf: [192]u8 = undefined;
                    _ = try r.src.piece(try std.fmt.bufPrint(&kbuf, "{s}{s}", .{ key, columns[3 * side] }), &s0, .u16);
                    _ = try r.src.piece(try std.fmt.bufPrint(&kbuf, "{s}{s}", .{ key, columns[3 * side + 1] }), &s1, .f16);
                    _ = try r.src.piece(try std.fmt.bufPrint(&kbuf, "{s}{s}", .{ key, columns[3 * side + 2] }), &s2, .f16);
                }
                r.consumed += columns.len;
            }
        }
    }
    if (!binding and full_cursor != m.num_experts) return error.InvalidWeightShape;
    if (layout.experts != local_e) return error.InvalidWeightShape;
    if (planning) try coalesce(r, p, kept_groups, meta.stride, prefixes[0 .. kept_groups * meta.stride]);
    var bank = pair1_moe.Pair1MoeBank{
        .width = @intCast(layout.width),
        .max_h = @intCast(layout.max_h),
        .canonical_h = @intCast(std.mem.alignForward(u64, m.expert_hidden_dim, 128)),
        .experts = @intCast(layout.experts),
    };
    if (binding) {
        bank.meta = try r.field(p, "pair1_meta");
        const l = layout.width * layout.experts;
        const sizes = [_]u32{ layout.up_words * 2, l, layout.signs, layout.down_words * 2, layout.signs, l };
        inline for (.{ &bank.w1.trellis_pm, &bank.w1.suh, &bank.w1.svh, &bank.w2.trellis_pm, &bank.w2.suh, &bank.w2.svh }, 0..) |field, j| {
            field.* = try r.get(p, "experts." ++ columns[j], &.{@intCast(sizes[j])}, if (j % 3 == 0) .u16 else .f16);
        }
    }
    return bank;
}

fn usesPair1(r: anytype, p: []const u8, pack: ?cfg.PackConfig) !bool {
    const meta = pack orelse return false;
    if (meta.expert_format != .pair1) return false;
    // Schema writers have no source to inspect and always emit PAIR1.
    if (!@hasDecl(@TypeOf(r.*), "hasField")) return true;
    if (r.hasField(p, "pair1_meta")) return true;
    if (meta.hybrid_probe and r.hasField(p, "expert_h")) return false;
    return error.MissingWeight;
}

fn moeSharded(a: std.mem.Allocator, r: anytype, p: []const u8, config: *const Config, is_mtp: bool, has_shortcut: bool, moe_idx: u16, shard: types.ShardInfo) !LatentMoeW {
    const m = config.moe;
    const dim = try dimCast(config.dim);
    const streams = try dimCast(config.wide_res.num_streams);
    const e_cnt = try dimCast(m.num_experts);
    const latent = try dimCast(m.latent_dim);
    const hidden = try dimCast(m.expert_hidden_dim);
    const shared_hidden = try mulDim(m.num_shared_experts, m.expert_hidden_dim);
    const skip_bank = !is_mtp and @hasDecl(@TypeOf(r.*), "skipTrunkExperts") and r.skipTrunkExperts();
    const shard_experts = !is_mtp and shard.isActive();
    const e_lo: usize = if (shard_experts) shard.expert_lo else 0;
    const e_hi: usize = if (shard_experts) shard.expert_hi else m.num_experts;
    const exp_slice: store_mod.SliceSpec = if (shard_experts) .{ .rows = .{ .lo = e_lo, .hi = e_hi } } else .none;
    return .{
        .shortcut_moe_pre_norm = if (has_shortcut) try r.get(p, "shortcut_moe_pre_norm.weight", &.{dim}, .bf16) else null,
        .shortcut_read_logit = if (!is_mtp and has_shortcut) try r.get(p, "shortcut_moe_reader.read_logit", &.{streams}, .widen) else null,
        .gate = try linear(r, p, "gate", e_cnt, dim, false, config.pack),
        .router_biases = try r.get(p, "router_biases", &.{e_cnt}, .f32),
        .routed_expert_down_proj = try linear(r, p, "routed_expert_down_proj", latent, dim, false, config.pack),
        .routed_expert_norm = try r.get(p, "routed_expert_norm.weight", &.{latent}, .bf16),
        .routed_expert_up_proj = try linear(r, p, "routed_expert_up_proj", dim, latent, false, config.pack),
        .shared_experts = try mlpSliced(
            r,
            p,
            "shared_experts",
            dim,
            shared_hidden,
            if (!is_mtp and shard.isActive()) .{ shard.shared_lo, shard.shared_hi } else null,
            config.fp8_trunk,
            config.pack,
        ),
        .bank = if (skip_bank)
            .{ .streamed = moe_idx }
        else if (@hasDecl(@TypeOf(r.*), "pair1SizesRange")) blk: {
            try r.pair1SizesRange(p, m.num_experts, e_lo, e_hi);
            break :blk .{ .streamed = moe_idx };
        } else if (@hasDecl(@TypeOf(r.*), "pair1Sizes")) blk: {
            try r.pair1Sizes(p, m.num_experts);
            break :blk .{ .streamed = moe_idx };
        } else if (try usesPair1(r, p, config.pack))
            .{ .pair1 = if (@hasDecl(@TypeOf(r.*), "pair1Meta")) try pair1BankRange(a, r, p, m, try r.pair1Meta(p), e_lo, e_hi) else return error.InvalidMistral5Pack }
        else if (config.pack != null)
            .{ .ragged = if (@hasDecl(@TypeOf(r.*), "bankRange")) try r.bankRange(p, m, e_lo, e_hi) else if (@hasDecl(@TypeOf(r.*), "bank")) try r.bank(p, m) else return error.InvalidMistral5Pack }
        else
            .{ .dense = .{
                .w1 = try getMaybeSliced(r, p, "experts.w1.weight", &.{ e_cnt, hidden, try divDim(latent, 2) }, .experts, exp_slice),
                .w1_scale = try getMaybeSliced(r, p, "experts.w1.weight_scale", &.{ e_cnt, hidden, try divDim(latent, 32) }, .experts, exp_slice),
                .w2 = try getMaybeSliced(r, p, "experts.w2.weight", &.{ e_cnt, latent, try divDim(hidden, 2) }, .experts, exp_slice),
                .w2_scale = try getMaybeSliced(r, p, "experts.w2.weight_scale", &.{ e_cnt, latent, try divDim(hidden, 32) }, .experts, exp_slice),
            } },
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

pub fn testPair1GroupPlan() !void {
    const store = @import("mistral5_store.zig");
    const ReaderProbe = struct {
        src: *store.Source,
        bytes: usize = 0,
        pub fn get(self: *@This(), prefix: []const u8, suffix: []const u8, shape: []const c_int, kind: Kind) !Arr {
            try std.testing.expect(std.mem.startsWith(u8, prefix, "mtp_layers.0.experts.g"));
            if (std.mem.endsWith(u8, suffix, ".trellis_pm")) {
                try std.testing.expectEqual(.uint16, kind.dtype());
                try std.testing.expectEqual(5, shape.len);
                try std.testing.expectEqual(2, shape[3]);
            } else try std.testing.expectEqual(.float16, kind.dtype());
            var bytes: usize = 2;
            for (shape) |dim| bytes *= @intCast(dim);
            self.bytes += bytes;
            const a = self.src.arena.allocator();
            const key = try std.mem.concat(a, u8, &.{ prefix, suffix });
            const dims = try a.dupe(c_int, shape);
            errdefer a.free(dims);
            try self.src.entries.put(a, key, .{ .fd = -1, .offset = 0, .entry = .{ .key = key, .shape = dims, .wire_dtype = if (kind == .u16) .u16 else .f16, .dtype = kind.dtype(), .offset = 0, .nbytes = bytes } });
            return api.none;
        }
    };
    var src = store.Source{ .io = std.testing.io, .arena = .init(std.testing.allocator) };
    defer src.deinit();
    var r: ReaderProbe = .{ .src = &src };
    const m = cfg.MoeConfig{ .num_experts = 16 };
    const a = std.testing.allocator;
    const meta = Pair1Meta{ .words = &.{ 10, 128, 40, 24, 6, 256, 36, 28 }, .stride = 4 };
    const bank = try pair1Bank(a, &r, "mtp_layers.0.", m, meta);
    try std.testing.expectEqual(16, bank.experts);
    try std.testing.expectEqual(256, bank.max_h);
    try std.testing.expectEqual(10 * (768 * 128 * (40 + 24) / 128 + 4 * (768 + 128)) + 6 * (768 * 256 * (36 + 28) / 128 + 4 * (768 + 256)), r.bytes);
    var plan = store.Plan{ .src = &src };
    const arena = src.arena.allocator();
    try plan.outputs.append(arena, .{ .name = "mtp_layers.0.experts.pair1_meta", .shape = &.{ 2, 4 }, .kind = .u32, .size = 32 });
    _ = try pair1Bank(arena, &plan, "mtp_layers.0.", m, meta);
    try std.testing.expectEqual(7, plan.outputs.items.len);
    try std.testing.expectEqual(32, plan.outputs.items[0].initial.len);
    var total: usize = 0;
    for (plan.outputs.items[1..], columns) |out, column| {
        try std.testing.expectEqual(2, out.parts.len);
        for (out.parts, 0..) |part, i| {
            var buf: [96]u8 = undefined;
            try std.testing.expectEqualStrings(try std.fmt.bufPrint(&buf, "mtp_layers.0.experts.g{d}.{s}", .{ i, column }), part.entry.key);
            total += part.entry.nbytes;
        }
    }
    try std.testing.expectEqual(r.bytes, total);
    for ([_]u32{ 42, 38, 46, 52 }) |n|
        _ = try pair1Bank(a, &r, "mtp_layers.0.", m, .{ .words = &.{ 16, 128, n }, .stride = 3 });
    for ([_][3]u32{ .{ 16, 128, 22 }, .{ 16, 128, 66 }, .{ 16, 128, 43 }, .{ 16, 129, 32 }, .{ 15, 128, 32 }, .{ 17, 128, 32 }, .{ 16, 0, 32 } }) |bad|
        try expectError(error.InvalidWeightShape, pair1Bank(a, &r, "mtp_layers.0.", m, .{ .words = &bad, .stride = 3 }));
}

test "M5 hybrid probe selects PAIR1 per bank in plan and reader" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var weights = Weights.init(arena.allocator());
    var r = Reader{ .weights = &weights };
    try weights.map.putNoClobber("layers.2.experts.pair1_meta", api.none);
    const full = cfg.PackConfig{ .expert_format = .pair1 };
    const hybrid = cfg.PackConfig{ .expert_format = .pair1, .hybrid_probe = true };
    try std.testing.expect(try usesPair1(&r, "layers.2.", hybrid));
    try expectError(error.MissingWeight, r.field("layers.3.", "expert_h"));
    const store = @import("mistral5_store.zig");
    var src = store.Source{ .io = std.testing.io, .arena = .init(std.testing.allocator) };
    defer src.deinit();
    var plan = store.Plan{ .src = &src };
    try src.entries.put(src.arena.allocator(), "layers.2.experts.pair1_meta", undefined);
    try std.testing.expect(try usesPair1(&plan, "layers.2.", full));
    try weights.map.putNoClobber("layers.3.experts.expert_h", api.none);
    try src.entries.put(src.arena.allocator(), "layers.3.experts.expert_h", undefined);
    inline for (.{ &plan, &r }) |reader| {
        try std.testing.expect(!try usesPair1(reader, "layers.3.", hybrid));
        try expectError(error.MissingWeight, usesPair1(reader, "layers.3.", full));
        try expectError(error.MissingWeight, usesPair1(reader, "layers.4.", hybrid));
    }
}

test "mistral5 Pixtral vision codec bills every projection and scale" {
    const Counter = struct {
        bytes: u64 = 0,
        matrices: usize = 0,
        scales: usize = 0,
        expected: [2]c_int = undefined,

        pub fn get(self: *@This(), _: []const u8, name: []const u8, shape: []const c_int, kind: Kind) !void {
            var size: u64 = if (kind == .i8) 1 else 2;
            for (shape) |x| size *= @intCast(x);
            self.bytes += size;
            switch (kind) {
                .i8 => {
                    try std.testing.expectEqual(2, shape.len);
                    self.expected = .{ @divExact(shape[1], 128), shape[0] };
                    self.matrices += 1;
                },
                .f16 => {
                    try std.testing.expect(std.mem.endsWith(u8, name, ".scales"));
                    try std.testing.expectEqualSlices(c_int, &self.expected, shape);
                    self.scales += 1;
                },
                .bf16 => {},
                else => return error.InvalidVisionWeight,
            }
        }
    };
    for ([_][]const u8{ @import("mistral5_fixtures.zig").config, @import("mistral5_fixtures.zig").flash_config }, [_]u64{ 3339231232, 3394281472 }, [_]u64{ 1697013760, 1724968960 }) |json, bf, fast| {
        var c = try @import("mistral5_config.zig").Config.parseParamsJson(std.testing.allocator, json);
        defer c.deinit(std.testing.allocator);
        for ([_]cfg.OutputCodec{ .bf16, .fast8 }) |codec| {
            c.pack = .{ .vision_codec = codec };
            var counter: Counter = .{};
            try describeVision(&c, &counter);
            try std.testing.expectEqual(if (codec == .fast8) fast else bf, counter.bytes);
            try std.testing.expectEqual(@as(usize, if (codec == .fast8) 213 else 0), counter.matrices);
            try std.testing.expectEqual(counter.matrices, counter.scales);
        }
    }
}

test "mistral5 PAIR1 rejects unsupported clamp and router width before loading" {
    const a = std.testing.allocator;
    const fixture = @import("mistral5_fixtures.zig").config;
    const json =
        \\{"sushi_mistral5_pack":{"format":"mistral5_stq_v1","pack_version":1,"expert_format":"pair1"},
    ++ fixture[1..];
    inline for (.{ "clamp_scale\": 16.0", "num_experts_per_tok\": 10" }, .{ "clamp_scale\": 8.0", "num_experts_per_tok\": 17" }) |from, to| {
        const bad = try std.mem.replaceOwned(u8, a, json, from, to);
        defer a.free(bad);
        try expectError(error.InvalidMistral5Pack, @import("mistral5_config.zig").Config.parseParamsJson(a, bad));
    }
}

test "mistral5 describeWithShard sets exact KGrainOffset on K-sliced FAST6-G1 and FAST8 projections" {
    const a = std.testing.allocator;
    const Stub = struct {
        pub fn get(_: *@This(), _: []const u8, _: []const u8, _: []const c_int, _: Kind) !Arr {
            return api.none;
        }
        pub fn bankRange(_: *@This(), _: []const u8, _: cfg.MoeConfig, _: usize, _: usize) !ragged.RaggedBank {
            return std.mem.zeroes(ragged.RaggedBank);
        }
    };
    const json = @import("mistral5_fixtures.zig").config;
    var c = try cfg.Config.parseParamsJson(a, json);
    defer c.deinit(a);

    for ([_]cfg.DenseCodec{ .fast6_g1, .fast8 }) |codec| {
        c.pack = .{
            .trunk_codec = codec,
            .output_codec = .bf16,
            .embedding_codec = .bf16,
            .expert_format = .mxfp4,
        };
        for ([_]u32{ 0, 1 }) |rank| {
            const shard = try types.ShardInfo.fromConfig(&c, rank, 2);
            var stub: Stub = .{};
            var mw = try describeWithShard(a, &c, &stub, false, shard);
            defer mw.deinit(a);

            const exp_gdp = if (rank == 0) KGrainOffset.zero else KGrainOffset.fromElements(shard.gdp_head_lo * c.gdp.v_head_dim);
            const exp_dsa = if (rank == 0) KGrainOffset.zero else KGrainOffset.fromElements(shard.q_head_lo * c.head_dim);
            const exp_dense = if (rank == 0) KGrainOffset.zero else KGrainOffset.fromElements(shard.hidden_lo);
            const exp_shared = if (rank == 0) KGrainOffset.zero else KGrainOffset.fromElements(shard.shared_lo);

            if (rank == 1) {
                try std.testing.expectEqual(@as(u32, 6), exp_gdp.grains()); // 768 / 128
                try std.testing.expectEqual(@as(u32, 16), exp_dsa.grains()); // 2048 / 128
                try std.testing.expectEqual(@as(u32, 48), exp_dense.grains()); // 6144 / 128
                try std.testing.expectEqual(@as(u32, 16), exp_shared.grains()); // 2048 / 128
            }

            try std.testing.expectEqual(KGrainOffset.zero, mw.tok_embeddings.k_offset);
            try std.testing.expectEqual(KGrainOffset.zero, mw.output.k_offset);
            var saw_gdp = false;
            var saw_dsa = false;
            var saw_dense = false;
            var saw_moe = false;
            for (mw.blocks) |b| {
                switch (b.attention) {
                    .gdp => |g| {
                        saw_gdp = true;
                        try std.testing.expectEqual(exp_gdp, g.wo.k_offset);
                        try std.testing.expectEqual(KGrainOffset.zero, g.wq.k_offset);
                        try std.testing.expectEqual(KGrainOffset.zero, g.wk.k_offset);
                        try std.testing.expectEqual(KGrainOffset.zero, g.wv.k_offset);
                        try std.testing.expectEqual(KGrainOffset.zero, g.wo_gate.k_offset);
                    },
                    .dsa => |d| {
                        saw_dsa = true;
                        try std.testing.expectEqual(exp_dsa, d.wo.k_offset);
                        try std.testing.expectEqual(KGrainOffset.zero, d.wq.k_offset);
                        try std.testing.expectEqual(KGrainOffset.zero, d.wk.k_offset);
                        try std.testing.expectEqual(KGrainOffset.zero, d.wv.k_offset);
                    },
                }
                switch (b.ffn) {
                    .dense => |d| {
                        saw_dense = true;
                        try std.testing.expectEqual(KGrainOffset.zero, d.w1.k_offset);
                        try std.testing.expectEqual(exp_dense, d.w2.k_offset);
                    },
                    .moe => |m| {
                        saw_moe = true;
                        try std.testing.expectEqual(KGrainOffset.zero, m.shared_experts.w1.k_offset);
                        try std.testing.expectEqual(exp_shared, m.shared_experts.w2.k_offset);
                        try std.testing.expectEqual(KGrainOffset.zero, m.routed_expert_down_proj.k_offset);
                        try std.testing.expectEqual(KGrainOffset.zero, m.routed_expert_up_proj.k_offset);
                    },
                    .none => {},
                }
            }
            try std.testing.expect(saw_gdp and saw_dsa and saw_dense and saw_moe);
        }
    }
}

test "M5 hybrid probe marker requires STQ metadata" {
    const fixture = @import("mistral5_fixtures.zig").config;
    const json =
        \\{"sushi_mistral5_pack":{"format":"mistral5_lossless_v1","pack_version":1,"expert_format":"mxfp4","hybrid_probe":true},
    ++ fixture[1..];
    try expectError(error.InvalidMistral5Pack, @import("mistral5_config.zig").Config.parseParamsJson(std.testing.allocator, json));
}
