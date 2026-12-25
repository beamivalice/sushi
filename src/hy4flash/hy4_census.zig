//! Hy4.1-Flash's tensor census: every checkpoint name mapped to the role the loader reads it as, checked against the
//! geometry (a layer past the count, an indexer on a sliding layer, experts on the dense layer or Engram where the config
//! puts none are refused by name, as is any name the release does not ship). Zero-MLX.
const std = @import("std");
const log = @import("../log.zig");
const hy4_config = @import("hy4_config.zig");

pub const Role = enum {
    embedding,
    lm_head,
    final_norm,
    /// The head's hyper-connection collapse (`model.hc_head.*`).
    hc_head,
    /// A layer's two pre-norms.
    layer_norm,
    /// The attention and FFN hyper-connection mixes (`hc_{attn,mlp}_layer.hc_pre.*`).
    hc_mix,
    attention,
    indexer,
    dense_ffn,
    router,
    routed_experts,
    /// The routed experts' shared down/up projections into and out of their 1,536-wide latent.
    latent_proj,
    shared_experts,
    /// `mlp.combine_output_norm`, and `post_fc2_norm` on the dense layer.
    ffn_norm,
    engram_table,
    /// Engram's token map, projections, norms and mix scales: everything of a module but its table.
    engram,
    dfly2,
    vision,
};

/// The parts the arch doc's storage table sums.
pub const Part = enum { routed, engram_table, sliding_attn, sparse_attn, dfly2, shared, vision, latent, embedding, lm_head, dense, small };

pub const Entry = struct {
    role: Role,
    /// The backbone layer, for a `model.layers.N.` name.
    layer: ?u32 = null,

    pub fn part(self: Entry, c: *const hy4_config.Config) Part {
        return switch (self.role) {
            .routed_experts => .routed,
            .engram_table => .engram_table,
            .attention => if (c.kinds[self.layer.?] == .sparse) .sparse_attn else .sliding_attn,
            .dfly2 => .dfly2,
            .shared_experts => .shared,
            .vision => .vision,
            .latent_proj => .latent,
            .embedding => .embedding,
            .lm_head => .lm_head,
            .dense_ffn => .dense,
            .final_norm, .hc_head, .layer_norm, .hc_mix, .indexer, .router, .ffn_norm, .engram => .small,
        };
    }
};

pub const Error = error{UnknownHy4Tensor};

/// The role of checkpoint tensor `name` under geometry `c`.
pub fn roleOf(c: *const hy4_config.Config, name: []const u8) Error!Entry {
    // STQ pack: a routed rate group's pair-major bank, or a trellis bank standing in for `<base>.weight`.
    if (std.mem.indexOf(u8, name, ".mlp.switch_mlp.")) |at_sw| {
        const leaf = name[at_sw + ".mlp.switch_mlp.".len ..];
        if (!stqExpertLeaf(leaf)) return refuse(name, "not a routed rate-group bank");
        var base_buf: [160]u8 = undefined;
        const base = std.fmt.bufPrint(&base_buf, "{s}.mlp.experts.down_proj", .{name[0..at_sw]}) catch return refuse(name, "too long");
        return roleOf(c, base);
    }
    inline for (.{ ".trellis", ".suh", ".svh" }) |suffix| if (std.mem.endsWith(u8, name, suffix)) {
        var base_buf: [168]u8 = undefined;
        const base = std.fmt.bufPrint(&base_buf, "{s}.weight", .{name[0 .. name.len - suffix.len]}) catch return refuse(name, "too long");
        const entry = try roleOf(c, base);
        if (!isStqQuantizable(entry, base)) return refuse(name, "not an STQ-quantizable tensor");
        return entry;
    };
    if (std.mem.startsWith(u8, name, "vit.")) {
        const v = c.vision orelse return refuse(name, "the config declares no vision tower");
        return vision(v, name);
    }
    if (std.mem.startsWith(u8, name, "model.dfly_layers.")) return dfly(c, name);
    if (std.mem.eql(u8, name, "lm_head.weight")) return .{ .role = .lm_head };
    if (std.mem.eql(u8, name, "model.embed_tokens.weight")) return .{ .role = .embedding };
    if (std.mem.eql(u8, name, "model.norm.weight")) return .{ .role = .final_norm };
    if (oneOf(name, "model.hc_head.", &.{ "hc_head_fn", "hc_head_base", "hc_head_scale" })) return .{ .role = .hc_head };
    const rest = stripPrefix(name, "model.layers.") orelse return refuse(name, "not a name the release ships");
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return refuse(name, "no layer index");
    const layer = parseUnsignedIndex(u32, rest[0..dot]) orelse return refuse(name, "no layer index");
    if (layer >= c.layers) return refuse(name, "a layer past the config's count");
    const r = rest[dot + 1 ..];
    const at: Entry = .{ .role = .attention, .layer = layer };
    const sparse = c.kinds[layer] == .sparse;
    const dense = layer < c.dense_layers;
    if (oneOf(r, "", &.{ "input_layernorm.weight", "post_attention_layernorm.weight" })) return with(at, .layer_norm);
    if (oneOf(r, "hc_attn_layer.hc_pre.", &.{ "hc_fn", "hc_base", "hc_scale" }) or oneOf(r, "hc_mlp_layer.hc_pre.", &.{ "hc_fn", "hc_base", "hc_scale" }))
        return with(at, .hc_mix);
    if (stripPrefix(r, "self_attn.compressed_indexer.")) |ix| {
        if (!sparse) return refuse(name, "an indexer on a sliding layer");
        if (!oneOf(ix, "", &indexer_names)) return refuse(name, "not a name the release ships");
        return with(at, .indexer);
    }
    if (stripPrefix(r, "self_attn.")) |a| {
        if (!oneOf(a, "", &attention_names)) return refuse(name, "not a name the release ships");
        return at;
    }
    if (stripPrefix(r, "engram_layer.")) |e| {
        if (!engramAt(c, layer)) return refuse(name, "Engram where the config puts no module");
        if (std.mem.eql(u8, e, "multi_head_embedding.embedding.weight")) return with(at, .engram_table);
        if (!engramName(c, e)) return refuse(name, "not a name the release ships");
        return with(at, .engram);
    }
    const m = stripPrefix(r, "mlp.") orelse return refuse(name, "not a name the release ships");
    if (dense) {
        if (oneOf(m, "", &.{ "gate_proj.weight", "up_proj.weight", "down_proj.weight" })) return with(at, .dense_ffn);
        if (std.mem.eql(u8, m, "post_fc2_norm.weight")) return with(at, .ffn_norm);
        return refuse(name, "an MoE tensor on a dense layer");
    }
    if (oneOf(m, "experts.", &.{ "gate_up_proj", "down_proj" })) return with(at, .routed_experts);
    if (oneOf(m, "", &.{ "routed_expert_down_proj.weight", "routed_expert_up_proj.weight" })) return with(at, .latent_proj);
    if (oneOf(m, "shared_experts.", &.{ "gate_proj.weight", "up_proj.weight", "down_proj.weight" })) return with(at, .shared_experts);
    if (oneOf(m, "gate.", &.{ "weight", "e_score_correction_bias" })) return with(at, .router);
    if (std.mem.eql(u8, m, "combine_output_norm.weight")) return with(at, .ffn_norm);
    return refuse(name, if (oneOf(m, "", &.{ "gate_proj.weight", "up_proj.weight", "down_proj.weight", "post_fc2_norm.weight" })) "a dense FFN tensor on an MoE layer" else "not a name the release ships");
}

const attention_names = [_][]const u8{
    "q_a_proj.weight",       "q_a_layernorm.weight", "q_b_proj.weight", "kv_a_proj_with_mqa.weight",
    "kv_a_layernorm.weight", "kv_b_proj.weight",     "o_proj.weight",   "linear_gate.weight",
    "post_proj_norm.weight", "learnable_sink_param",
};

const indexer_names = [_][]const u8{
    "query_projection.weight",    "token_key_projection.weight", "token_key_norm.weight",         "key_value_projection.weight",
    "key_gate_projection.weight", "key_norm.weight",             "head_weight_projection.weight", "intra_group_ape",
};

const dfly_layer_names = attention_names ++ [_][]const u8{
    "input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
};

/// DFly2.1 top-level tensors (5 `hidden_correction.*` removed; 9 `logit_correction.*` + `mtp_fusion.gate{1,2}` added).
const dfly_top_names = [_][]const u8{
    "final_norm.weight",
    "confidence_head.proj.weight",
    "confidence_head.proj.bias",
    "logit_correction.embed_norm.weight",
    "logit_correction.hidden_norm.weight",
    "logit_correction.gate_proj.weight",
    "logit_correction.up_proj.weight",
    "logit_correction.down_proj.weight",
    "logit_correction.out_proj.weight",
    "logit_correction.slot_scale",
    "mtp_fusion.eh_proj.weight",
    "mtp_fusion.enorm.weight",
    "mtp_fusion.hnorm.weight",
    "mtp_fusion.gate",
    "mtp_fusion.gate1",
    "mtp_fusion.gate2",
};

const vision_fixed_names = [_][]const u8{
    "embeddings.patch_embedding.weight",
    "embeddings.patch_embedding.bias",
    "embeddings.position_embedding.weight",
    "perceive.image_newline",
    "perceive.norm.weight",
    "perceive.proj.0.weight",
    "perceive.proj.0.bias",
    "perceive.proj.2.weight",
    "perceive.proj.2.bias",
};

const vision_layer_names = [_][]const u8{
    "input_layernorm.weight",
    "input_layernorm.bias",
    "post_attention_layernorm.weight",
    "post_attention_layernorm.bias",
    "self_attn.q_proj.weight",
    "self_attn.q_proj.bias",
    "self_attn.q_proj.scales",
    "self_attn.k_proj.weight",
    "self_attn.k_proj.bias",
    "self_attn.k_proj.scales",
    "self_attn.v_proj.weight",
    "self_attn.v_proj.bias",
    "self_attn.v_proj.scales",
    "self_attn.o_proj.weight",
    "self_attn.o_proj.bias",
    "self_attn.o_proj.scales",
    "mlp.dense_h_to_4h.weight",
    "mlp.dense_h_to_4h.bias",
    "mlp.dense_h_to_4h.scales",
    "mlp.dense_4h_to_h.weight",
    "mlp.dense_4h_to_h.bias",
    "mlp.dense_4h_to_h.scales",
};

const vision_fast8_scale_names = [_][]const u8{
    "self_attn.q_proj.scales",
    "self_attn.k_proj.scales",
    "self_attn.v_proj.scales",
    "self_attn.o_proj.scales",
    "mlp.dense_h_to_4h.scales",
    "mlp.dense_4h_to_h.scales",
};

const attention_stq_names = [_][]const u8{
    "q_a_proj.weight", "q_b_proj.weight", "kv_a_proj_with_mqa.weight",
    "kv_b_proj.weight", "o_proj.weight", "linear_gate.weight",
};

const dfly_stq_top_names = [_][]const u8{
    "logit_correction.gate_proj.weight",
    "logit_correction.up_proj.weight",
    "logit_correction.down_proj.weight",
    "logit_correction.out_proj.weight",
    "mtp_fusion.eh_proj.weight",
};

const dfly_stq_mlp_names = [_][]const u8{
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
};

fn isStqQuantizable(entry: Entry, base_weight_name: []const u8) bool {
    return switch (entry.role) {
        .embedding, .lm_head, .dense_ffn, .latent_proj, .shared_experts => true,
        .attention => blk: {
            const rest = stripPrefix(base_weight_name, "model.layers.") orelse break :blk false;
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse break :blk false;
            break :blk oneOf(rest[dot + 1 ..], "self_attn.", &attention_stq_names);
        },
        .dfly2 => blk: {
            const rest = stripPrefix(base_weight_name, "model.dfly_layers.") orelse break :blk false;
            if (oneOf(rest, "", &dfly_stq_top_names)) break :blk true;
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse break :blk false;
            _ = parseUnsignedIndex(u32, rest[0..dot]) orelse break :blk false;
            const r = rest[dot + 1 ..];
            break :blk oneOf(r, "self_attn.", &attention_stq_names) or oneOf(r, "", &dfly_stq_mlp_names);
        },
        .final_norm, .hc_head, .layer_norm, .hc_mix, .indexer, .router, .routed_experts, .ffn_norm, .engram_table, .engram, .vision => false,
    };
}

/// True for a `FAST8` vision linear companion scale tensor (`vit.layers.<N>.*.scales`).
pub fn isVisionFast8Scale(name: []const u8) bool {
    const rest = stripPrefix(name, "vit.layers.") orelse return false;
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    _ = parseUnsignedIndex(u32, rest[0..dot]) orelse return false;
    return oneOf(rest[dot + 1 ..], "", &vision_fast8_scale_names);
}

fn vision(v: hy4_config.Vision, name: []const u8) Error!Entry {
    const rest = name["vit.".len..];
    if (oneOf(rest, "", &vision_fixed_names)) return .{ .role = .vision };
    const layer_rest = stripPrefix(rest, "layers.") orelse return refuse(name, "not a vision tensor the release ships");
    const dot = std.mem.indexOfScalar(u8, layer_rest, '.') orelse return refuse(name, "no vision layer index");
    const layer = parseUnsignedIndex(u32, layer_rest[0..dot]) orelse return refuse(name, "no vision layer index");
    if (layer >= v.layers) return refuse(name, "a vision layer past the config's count");
    if (oneOf(layer_rest[dot + 1 ..], "", &vision_layer_names)) return .{ .role = .vision };
    return refuse(name, "not a vision tensor the release ships");
}

fn dfly(c: *const hy4_config.Config, name: []const u8) Error!Entry {
    const rest = name["model.dfly_layers.".len..];
    if (oneOf(rest, "", &dfly_top_names)) return .{ .role = .dfly2 };
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return refuse(name, "not a name the release ships");
    const i = parseUnsignedIndex(u32, rest[0..dot]) orelse return refuse(name, "not a name the release ships");
    if (i >= c.dfly.layers) return refuse(name, "a DFly2.1 layer past the config's count");
    const r = rest[dot + 1 ..];
    if (stripPrefix(r, "self_attn.")) |a| if (oneOf(a, "", &attention_names)) return .{ .role = .dfly2 };
    if (oneOf(r, "", dfly_layer_names[attention_names.len..])) return .{ .role = .dfly2 };
    return refuse(name, "not a name the release ships");
}

fn engramAt(c: *const hy4_config.Config, layer: u32) bool {
    for (c.engram.layers[0..c.engram.n]) |l| if (l == layer) return true;
    return false;
}

/// Validates an Engram embedding table's on-disk dtype and 2D shape:
/// accepts either raw BF16 `[rows, head_dim]` (`96`) or 8-bit `sym_i8_row` `U8 [rows, head_dim + 2]` (`98`).
pub fn isEngramTableShape(c: *const hy4_config.Config, layer: u32, dtype: []const u8, shape: []const u64) bool {
    if (shape.len != 2) return false;
    for (c.engram.layers[0..c.engram.n], c.engram.rows[0..c.engram.n]) |l, rows| {
        if (l != layer) continue;
        if (shape[0] != rows) return false;
        if (std.mem.eql(u8, dtype, "BF16") and shape[1] == c.engram.head_dim) return true;
        if (std.mem.eql(u8, dtype, "U8") and c.engram.head_dim != 2 and shape[1] == @as(u64, c.engram.head_dim) + 2) return true;
        return false;
    }
    return false;
}

fn engramName(c: *const hy4_config.Config, e: []const u8) bool {
    if (oneOf(e, "", &.{ "lookup_table", "unified_pre_gamma", "value_proj.weight", "value_proj.bias" })) return true;
    const families = [_]struct { prefix: []const u8, suffix: []const u8, n: u32 }{
        .{ .prefix = "lookup_per_head_norms.", .suffix = ".weight", .n = c.engram.primeCount() },
        .{ .prefix = "key_projs.", .suffix = ".weight", .n = c.hc_mult },
        .{ .prefix = "key_projs.", .suffix = ".bias", .n = c.hc_mult },
        .{ .prefix = "norm_key.", .suffix = ".weight", .n = c.hc_mult },
        .{ .prefix = "norm_query.", .suffix = ".weight", .n = c.hc_mult },
        .{ .prefix = "unified_per_hc_scales.", .suffix = "", .n = c.hc_mult },
    };
    for (families) |f| {
        const mid = stripPrefix(e, f.prefix) orelse continue;
        if (!std.mem.endsWith(u8, mid, f.suffix)) continue;
        const digits = mid[0 .. mid.len - f.suffix.len];
        const i = parseUnsignedIndex(u32, digits) orelse continue;
        if (i < f.n) return true;
    }
    return false;
}

fn with(e: Entry, role: Role) Entry {
    return .{ .role = role, .layer = e.layer };
}

/// `{gate,up,down}_proj.g<N>.{trellis_pm,suh,svh}`: routed banks are pair-major; pack-order `trellis` is refused.
fn stqExpertLeaf(leaf: []const u8) bool {
    var it = std.mem.splitScalar(u8, leaf, '.');
    const proj = it.next() orelse return false;
    const group = it.next() orelse return false;
    const part = it.next() orelse return false;
    if (it.next() != null) return false;
    if (!oneOf(proj, "", &.{ "gate_proj", "up_proj", "down_proj" })) return false;
    if (group.len < 2 or group[0] != 'g') return false;
    _ = parseUnsignedIndex(u8, group[1..]) orelse return false;
    return oneOf(part, "", &.{ "trellis_pm", "suh", "svh" });
}

fn parseUnsignedIndex(comptime T: type, s: []const u8) ?T {
    if (s.len == 0) return null;
    for (s) |ch| if (ch < '0' or ch > '9') return null;
    return std.fmt.parseUnsigned(T, s, 10) catch null;
}

fn stripPrefix(s: []const u8, prefix: []const u8) ?[]const u8 {
    return if (std.mem.startsWith(u8, s, prefix)) s[prefix.len..] else null;
}

fn oneOf(s: []const u8, prefix: []const u8, names: []const []const u8) bool {
    const r = stripPrefix(s, prefix) orelse return false;
    for (names) |n| if (std.mem.eql(u8, r, n)) return true;
    return false;
}

fn refuse(name: []const u8, why: []const u8) Error {
    if (!@import("builtin").is_test) log.err("hy_v4_flash: tensor {s}: {s}\n", .{ name, why });
    return error.UnknownHy4Tensor;
}

test "hy4.1 census: STQ suffixes are restricted to quantizable linear tensors" {
    const testing = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    const c = try hy4_config.parseText(hy4_config.release_config);

    const refused = [_][]const u8{
        // Non-STQ roles
        "model.norm.trellis",
        "model.norm.suh",
        "model.layers.0.input_layernorm.trellis",
        "model.layers.0.post_attention_layernorm.svh",
        "model.layers.1.engram_layer.multi_head_embedding.embedding.trellis",
        "model.layers.1.engram_layer.value_proj.trellis",
        "model.layers.1.engram_layer.key_projs.0.suh",
        "model.layers.1.mlp.gate.trellis",
        "model.layers.1.mlp.combine_output_norm.trellis",
        "model.layers.0.mlp.post_fc2_norm.svh",
        "model.layers.0.self_attn.compressed_indexer.query_projection.trellis",
        "vit.layers.0.self_attn.q_proj.trellis",
        "vit.embeddings.patch_embedding.trellis",
        // Non-STQ norms / heads inside STQ-bearing roles (attention & dfly2)
        "model.layers.0.self_attn.q_a_layernorm.trellis",
        "model.layers.0.self_attn.kv_a_layernorm.suh",
        "model.layers.0.self_attn.post_proj_norm.svh",
        "model.dfly_layers.final_norm.trellis",
        "model.dfly_layers.confidence_head.proj.trellis",
        "model.dfly_layers.logit_correction.embed_norm.trellis",
        "model.dfly_layers.logit_correction.hidden_norm.suh",
        "model.dfly_layers.mtp_fusion.enorm.trellis",
        "model.dfly_layers.mtp_fusion.hnorm.svh",
        "model.dfly_layers.0.input_layernorm.trellis",
        "model.dfly_layers.0.post_attention_layernorm.suh",
        "model.dfly_layers.0.self_attn.q_a_layernorm.trellis",
        "model.dfly_layers.0.self_attn.post_proj_norm.svh",
    };
    for (refused) |name| try expectError(error.UnknownHy4Tensor, roleOf(&c, name));

    const accepted = [_]struct { []const u8, Role }{
        .{ "model.embed_tokens.trellis", .embedding },
        .{ "lm_head.suh", .lm_head },
        .{ "model.layers.0.self_attn.q_a_proj.trellis", .attention },
        .{ "model.layers.0.self_attn.kv_b_proj.svh", .attention },
        .{ "model.layers.0.self_attn.o_proj.suh", .attention },
        .{ "model.layers.0.mlp.gate_proj.trellis", .dense_ffn },
        .{ "model.layers.1.mlp.routed_expert_down_proj.trellis", .latent_proj },
        .{ "model.layers.1.mlp.shared_experts.down_proj.suh", .shared_experts },
        .{ "model.dfly_layers.mtp_fusion.eh_proj.trellis", .dfly2 },
        .{ "model.dfly_layers.logit_correction.out_proj.trellis", .dfly2 },
        .{ "model.dfly_layers.0.self_attn.q_b_proj.trellis", .dfly2 },
        .{ "model.dfly_layers.0.mlp.down_proj.svh", .dfly2 },
        .{ "model.layers.1.mlp.switch_mlp.gate_proj.g0.trellis_pm", .routed_experts },
    };
    for (accepted) |a| try testing.expectEqual(a[1], (try roleOf(&c, a[0])).role);
}

test "hy4.1 census: rejects signed and non-digit tensor indices" {
    const testing = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    const c = try hy4_config.parseText(hy4_config.release_config);

    const refused = [_][]const u8{
        "model.layers.+1.self_attn.q_a_proj.weight",
        "model.layers.-0.self_attn.q_a_proj.weight",
        "model.layers.1_0.self_attn.q_a_proj.weight",
        "vit.layers.+0.self_attn.q_proj.weight",
        "model.dfly_layers.+0.self_attn.q_a_proj.weight",
        "model.layers.1.engram_layer.key_projs.+0.weight",
        "model.layers.1.engram_layer.lookup_per_head_norms.+0.weight",
        "model.layers.1.mlp.switch_mlp.gate_proj.g+0.trellis_pm",
    };
    for (refused) |name| try expectError(error.UnknownHy4Tensor, roleOf(&c, name));
    try testing.expect(!isVisionFast8Scale("vit.layers.+0.self_attn.q_proj.scales"));
    try testing.expect(isVisionFast8Scale("vit.layers.0.self_attn.q_proj.scales"));
}
