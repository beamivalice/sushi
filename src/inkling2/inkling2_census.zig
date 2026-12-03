//! Inkling-2-Small tensor census: maps every one of the release's 1,854 tensors (1,770 in the 24 model shards,
//! 84 in `mtp.safetensors`) to its loader role, and refuses by name whatever the geometry does not hold.
//! Strictly MLX-free.
const std = @import("std");
const log = @import("../log.zig");
const inkling2_config = @import("inkling2_config.zig");
const fixtures = @import("inkling2_fixtures.zig");

pub const Role = enum {
    embed,
    embed_norm,
    unembed,
    final_norm,
    /// `attn_norm` on a sliding layer; `{q,k,v}_input_norm` on a global one. `mlp_norm` on both.
    layer_norm,
    /// `wq_du`, `wk_dv`, `wv_dv`, `wr_du`, `wo_ud`, `gate_attn`.
    attn_linear,
    /// `attn_sink_proj`, `{q,rel}_l2_clip.scale`, `rel_logits_proj.proj`.
    attn_aux,
    /// Causal short convolutions: `attn_sconv`, `mlp_sconv`, and per-kind `attn.{k,v}_sconv.*`.
    sconv,
    router,
    router_bias,
    /// `mlp.experts.{w13,w2}_weight`: NVFP4 nibbles (U8) or MXFP8 codes (F8_E4M3), by the tensor's own dtype.
    routed_expert,
    /// The release's block scales and per-expert `amax` / `outer_scale_denominator` beside an expert tensor.
    expert_scale,
    /// Depth attention (`attn_res`) learned queries.
    depth_query,
    vision,
    projector,
    mtp,
};

pub const Entry = struct {
    role: Role,
    /// Backbone layer for `model.llm.layers.{N}.*`, depth-query slot, ViT block, or MTP layer.
    layer: ?u32 = null,
};

pub const Error = error{UnknownInkling2Tensor};

/// Whether `role` streams from SSD through the expert cache instead of staying resident.
pub fn isStreamed(role: Role) bool {
    return role == .routed_expert or role == .expert_scale;
}

/// Classifies release tensor `name` under geometry `c`.
pub fn roleOf(c: *const inkling2_config.Config, name: []const u8) Error!Entry {
    if (stripPrefix(name, "model.llm.layers.")) |rest| {
        const leaf, const layer = try indexed(name, rest, c.num_hidden_layers);
        for (common_names) |n| if (std.mem.eql(u8, leaf, n[0])) return .{ .role = n[1], .layer = layer };
        if (oneOf(leaf, &nvfp4_names)) return .{ .role = .expert_scale, .layer = layer };
        const kind = c.kind(layer);
        for (sliding_names) |n| if (std.mem.eql(u8, leaf, n[0])) {
            if (kind != .sliding) return refuse(name, "sliding-layer tensor on a global layer");
            return .{ .role = n[1], .layer = layer };
        };
        for (global_names) |n| if (std.mem.eql(u8, leaf, n[0])) {
            if (kind != .global) return refuse(name, "global-layer tensor on a sliding layer");
            return .{ .role = n[1], .layer = layer };
        };
        return refuse(name, "unknown layer tensor");
    }

    if (stripPrefix(name, "model.llm.attn_res.")) |rest| {
        if (std.mem.eql(u8, rest, "output_query")) return .{ .role = .depth_query };
        // Layer 0 reads the embedding directly: attention queries start at layer 1 (slot 0).
        if (stripPrefix(rest, "attn_queries.")) |n| return .{ .role = .depth_query, .layer = try slot(name, n, c.num_hidden_layers - 1) };
        if (stripPrefix(rest, "mlp_queries.")) |n| return .{ .role = .depth_query, .layer = try slot(name, n, c.num_hidden_layers) };
        return refuse(name, "unknown depth-attention tensor");
    }

    if (std.mem.eql(u8, name, "model.llm.embed.weight")) return .{ .role = .embed };
    if (std.mem.eql(u8, name, "model.llm.embed_norm.weight")) return .{ .role = .embed_norm };
    if (std.mem.eql(u8, name, "model.llm.unembed.weight")) return .{ .role = .unembed };
    if (std.mem.eql(u8, name, "model.llm.norm.weight")) return .{ .role = .final_norm };

    if (stripPrefix(name, "model.visual.")) |rest| {
        if (!c.has_vision) return refuse(name, "config declares no vision tower");
        if (oneOf(name, &projector_names)) return .{ .role = .projector };
        const b = stripPrefix(rest, "backbone.") orelse return refuse(name, "unknown vision tensor");
        if (oneOf(b, &vision_top_names)) return .{ .role = .vision };
        const blk = stripPrefix(b, "layers.") orelse return refuse(name, "unknown vision tensor");
        const leaf, const layer = try indexed(name, blk, c.vision_layers);
        if (oneOf(leaf, &vision_block_names)) return .{ .role = .vision, .layer = layer };
        return refuse(name, "unknown vision block tensor");
    }

    // `mtp.safetensors` carries its names without a prefix.
    if (c.has_mtp) {
        if (oneOf(name, &mtp_top_names)) return .{ .role = .mtp };
        if (stripPrefix(name, "layers.")) |rest| {
            const leaf, const layer = try indexed(name, rest, c.mtp_layers);
            if (oneOf(leaf, &mtp_layer_names)) return .{ .role = .mtp, .layer = layer };
            return refuse(name, "unknown MTP layer tensor");
        }
    }
    return refuse(name, "not an Inkling-2 tensor");
}

/// Splits `{N}.{leaf}` and bounds `N` by `count`.
fn indexed(name: []const u8, rest: []const u8, count: u32) Error!struct { []const u8, u32 } {
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return refuse(name, "missing index");
    return .{ rest[dot + 1 ..], try slot(name, rest[0..dot], count) };
}

fn slot(name: []const u8, digits: []const u8, count: u32) Error!u32 {
    const n = std.fmt.parseInt(u32, digits, 10) catch return refuse(name, "invalid index");
    if (n >= count) return refuse(name, "index past the configured count");
    return n;
}

const common_names = [_]struct { []const u8, Role }{
    .{ "attn.wq_du.weight", .attn_linear },
    .{ "attn.wk_dv.weight", .attn_linear },
    .{ "attn.wv_dv.weight", .attn_linear },
    .{ "attn.wr_du.weight", .attn_linear },
    .{ "attn.wo_ud.weight", .attn_linear },
    .{ "attn.gate_attn.weight", .attn_linear },
    .{ "attn.attn_sink_proj.weight", .attn_aux },
    .{ "attn.q_l2_clip.scale", .attn_aux },
    .{ "attn.rel_l2_clip.scale", .attn_aux },
    .{ "attn.rel_logits_proj.proj", .attn_aux },
    .{ "attn_sconv.weight", .sconv },
    .{ "mlp_sconv.weight", .sconv },
    .{ "mlp_norm.weight", .layer_norm },
    .{ "mlp.gate.weight", .router },
    .{ "mlp.gate.bias", .router_bias },
    .{ "mlp.experts.w13_weight", .routed_expert },
    .{ "mlp.experts.w2_weight", .routed_expert },
    .{ "mlp.experts.w13_weight_scale", .expert_scale },
    .{ "mlp.experts.w2_weight_scale", .expert_scale },
};

/// NVFP4-only companions; an MXFP8 layer carries none, and the census admits them on any layer.
const nvfp4_names = [_][]const u8{
    "mlp.experts.w13_weight_amax",
    "mlp.experts.w13_weight_outer_scale_denominator",
    "mlp.experts.w2_weight_amax",
    "mlp.experts.w2_weight_outer_scale_denominator",
};

const sliding_names = [_]struct { []const u8, Role }{
    .{ "attn_norm.weight", .layer_norm },
    .{ "attn.k_sconv.weight", .sconv },
    .{ "attn.v_sconv.weight", .sconv },
};

const global_names = [_]struct { []const u8, Role }{
    .{ "q_input_norm.weight", .layer_norm },
    .{ "k_input_norm.weight", .layer_norm },
    .{ "v_input_norm.weight", .layer_norm },
    .{ "attn.k_sconv.static_w", .sconv },
    .{ "attn.k_sconv.weight_proj", .sconv },
    .{ "attn.v_sconv.static_w", .sconv },
    .{ "attn.v_sconv.weight_proj", .sconv },
};

const vision_top_names = [_][]const u8{
    "embeddings.class_embedding",
    "embeddings.cls_position_embedding",
    "embeddings.patch_embedding.weight",
    "embeddings.position_embedding",
    "ln_pre.weight",
    "ln_pre.bias",
};

const vision_block_names = [_][]const u8{
    "ln_1.weight",               "ln_1.bias",
    "ln_2.weight",               "ln_2.bias",
    "ls_1.gamma",                "ls_2.gamma",
    "mlp.c_fc.weight",           "mlp.c_fc.bias",
    "mlp.c_proj.weight",         "mlp.c_proj.bias",
    "self_attn.q_proj.weight",   "self_attn.q_proj.bias",
    "self_attn.k_proj.weight",   "self_attn.k_proj.bias",
    "self_attn.v_proj.weight",   "self_attn.v_proj.bias",
    "self_attn.out_proj.weight", "self_attn.out_proj.bias",
};

const projector_names = [_][]const u8{ "model.visual.proj_in.weight", "model.visual.proj_out.weight" };

const mtp_top_names = [_][]const u8{
    "fuse_weight",
    "mask_embed",
    "norm.weight",
    "markov_head.dflare_norm.weight",
    "markov_head.hidden_out.weight",
    "markov_head.hidden_out.bias",
    "markov_head.markov_w1.weight",
    "markov_head.rnn_proj.weight",
    "markov_head.rnn_proj.bias",
};

const mtp_layer_names = [_][]const u8{
    "dflare_norm.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.k_proj_ctx.weight",
    "self_attn.v_proj_ctx.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "self_attn.k_norm_ctx.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
};

fn stripPrefix(s: []const u8, prefix: []const u8) ?[]const u8 {
    return if (std.mem.startsWith(u8, s, prefix)) s[prefix.len..] else null;
}

fn oneOf(s: []const u8, names: []const []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, s, n)) return true;
    return false;
}

fn refuse(name: []const u8, why: []const u8) Error {
    if (!@import("builtin").is_test) log.err("inkling2: tensor {s}: {s}\n", .{ name, why });
    return error.UnknownInkling2Tensor;
}

const testing = std.testing;

const Tally = struct {
    c: inkling2_config.Config,
    counts: std.EnumArray(Role, u32) = .initFill(0),
    total: u32 = 0,
    buf: [160]u8 = undefined,

    fn hit(t: *Tally, want: Role, comptime fmt: []const u8, args: anytype) !void {
        const e = try roleOf(&t.c, try std.fmt.bufPrint(&t.buf, fmt, args));
        try testing.expectEqual(want, e.role);
        t.counts.getPtr(e.role).* += 1;
        t.total += 1;
    }
};

test "inkling2 census: all 1,854 release tensors classify, with the release's exact role counts" {
    var t: Tally = .{ .c = try inkling2_config.parseText(fixtures.config) };

    try t.hit(.embed, "model.llm.embed.weight", .{});
    try t.hit(.embed_norm, "model.llm.embed_norm.weight", .{});
    try t.hit(.unembed, "model.llm.unembed.weight", .{});
    try t.hit(.final_norm, "model.llm.norm.weight", .{});

    // 48 layers: 19 names on every layer, 3 more on a sliding one, 7 on a global one, 4 on an NVFP4 one (0..39).
    for (0..48) |l| {
        for (common_names) |n| try t.hit(n[1], "model.llm.layers.{d}.{s}", .{ l, n[0] });
        const kind_names: []const struct { []const u8, Role } = if (l % 6 == 5) &global_names else &sliding_names;
        for (kind_names) |n| try t.hit(n[1], "model.llm.layers.{d}.{s}", .{ l, n[0] });
        if (l < 40) for (nvfp4_names) |n| try t.hit(.expert_scale, "model.llm.layers.{d}.{s}", .{ l, n });
    }

    // Depth attention: an attention query for every layer but the first, an MLP query for every layer, one output.
    for (0..47) |i| try t.hit(.depth_query, "model.llm.attn_res.attn_queries.{d}", .{i});
    for (0..48) |i| try t.hit(.depth_query, "model.llm.attn_res.mlp_queries.{d}", .{i});
    try t.hit(.depth_query, "model.llm.attn_res.output_query", .{});

    for (vision_top_names) |n| try t.hit(.vision, "model.visual.backbone.{s}", .{n});
    for (0..23) |b| for (vision_block_names) |n| try t.hit(.vision, "model.visual.backbone.layers.{d}.{s}", .{ b, n });
    for (projector_names) |n| try t.hit(.projector, "{s}", .{n});
    try testing.expectEqual(@as(u32, 1770), t.total);

    // `mtp.safetensors`: unprefixed names.
    for (mtp_top_names) |n| try t.hit(.mtp, "{s}", .{n});
    for (0..5) |l| for (mtp_layer_names) |n| try t.hit(.mtp, "layers.{d}.{s}", .{ l, n });

    for (std.enums.values(Role)) |r| try testing.expect(t.counts.get(r) > 0);
    try testing.expectEqual(@as(u32, 1854), t.total);
    try testing.expectEqual(@as(u32, 96), t.counts.get(.routed_expert));
    try testing.expectEqual(@as(u32, 256), t.counts.get(.expert_scale));
    try testing.expectEqual(@as(u32, 288), t.counts.get(.attn_linear));
    try testing.expectEqual(@as(u32, 208), t.counts.get(.sconv));
    try testing.expectEqual(@as(u32, 112), t.counts.get(.layer_norm));
    try testing.expectEqual(@as(u32, 96), t.counts.get(.depth_query));
    try testing.expectEqual(@as(u32, 420), t.counts.get(.vision));
    try testing.expectEqual(@as(u32, 84), t.counts.get(.mtp));
    try testing.expect(isStreamed(.routed_expert) and isStreamed(.expert_scale) and !isStreamed(.attn_linear));
}

test "inkling2 census: a name outside the geometry, on the wrong layer kind, or unknown is refused" {
    const c = try inkling2_config.parseText(fixtures.config);
    const refused = [_][]const u8{
        "model.llm.layers.48.mlp_norm.weight", // past 48 layers
        "model.llm.layers.5.attn_norm.weight", // layer 5 is global
        "model.llm.layers.5.attn.k_sconv.weight", // layer 5 is global
        "model.llm.layers.0.q_input_norm.weight", // layer 0 is sliding
        "model.llm.layers.0.attn.v_sconv.static_w", // layer 0 is sliding
        "model.llm.layers.0.attn.wq_du.bias", // q_bias=false
        "model.llm.layers.0.mlp.shared_experts.w2_weight", // no shared experts
        "model.llm.layers.x.mlp_norm.weight",
        "model.llm.attn_res.attn_queries.47", // layer 0 has no attention query
        "model.llm.attn_res.mlp_queries.48",
        "model.visual.backbone.layers.23.ln_1.weight", // past 23 ViT blocks
        "model.visual.proj_out.bias", // projector_bias=false
        "layers.5.mlp.up_proj.weight", // past 5 MTP layers
        "layers.0.mlp.experts.w2_weight", // MTP layers are dense
        "model.embed_tokens.weight",
        "",
    };
    for (refused) |name| try testing.expectError(error.UnknownInkling2Tensor, roleOf(&c, name));

    var bare = c;
    bare.has_vision = false;
    bare.vision_layers = 0;
    bare.has_mtp = false;
    bare.mtp_layers = 0;
    try testing.expectError(error.UnknownInkling2Tensor, roleOf(&bare, "model.visual.proj_in.weight"));
    try testing.expectError(error.UnknownInkling2Tensor, roleOf(&bare, "model.visual.backbone.ln_pre.weight"));
    try testing.expectError(error.UnknownInkling2Tensor, roleOf(&bare, "fuse_weight"));
}
