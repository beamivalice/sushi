//! Step-5-Preview tensor census: maps every one of the 2,449 checkpoint tensors (59 tensor patterns across main text
//! layers, DSA indexers, dense MLPs, routed/shared MoE, MTP layers 92..94, perception encoder vision tower, and
//! projector) and STQ pair-major pack banks to its loader role, refusing any out-of-geometry or unknown tensor name.
//! Strictly MLX-free.
const std = @import("std");
const log = @import("../log.zig");
const step5_config = @import("step5_config.zig");

pub const Role = enum {
    embed,
    lm_head,
    final_norm,
    trunk_norm,
    trunk_linear,
    kv_proj,
    g_proj,
    indexer_linear,
    indexer_norm,
    indexer_w,
    ssmax_unused,
    router,
    router_bias,
    shared_expert,
    dense_mlp,
    routed_expert,
    mtp,
    vision,
    projector,
};

pub const Entry = struct {
    role: Role,
    /// Backbone or MTP layer index for `model.layers.{N}.*` tensors, or ViT block index for `resblocks.{N}.*`.
    layer: ?u32 = null,
};

pub const Error = error{UnknownStep5Tensor};

/// STQ quantization rate tier for an MTP `.weight` tensor (`model.layers.{L}.*`, `L >= num_hidden_layers`).
pub const MtpQuant = enum {
    /// Kept BF16/F32 (`self_attn.{k,v,g}_proj`, `enorm`, `hnorm`, norms).
    none,
    /// STQ SPEC1 bank at `trunk_rate` (`eh_proj`, `self_attn.{q,o}_proj`, `mlp.{gate,up,down}_proj`).
    trunk,
    /// STQ SPEC1 bank at `head_rate` (`transformer.shared_head.output`).
    head,
};

/// Returns the STQ quantization rate tier for an MTP `.weight` tensor `name`, or `.none` for kept/non-MTP names.
pub fn mtpQuantOf(c: *const step5_config.Config, name: []const u8) MtpQuant {
    const rest = stripPrefix(name, "model.layers.") orelse return .none;
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return .none;
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return .none;
    const total = c.num_hidden_layers + c.num_nextn_predict_layers;
    if (layer < c.num_hidden_layers or layer >= total) return .none;
    const r = rest[dot + 1 ..];
    if (oneOf(r, "", &mtp_stq_trunk_names)) return .trunk;
    if (oneOf(r, "", &mtp_stq_head_names)) return .head;
    return .none;
}

/// Whether an MTP `.weight` tensor `name` is quantized into STQ SPEC1 trellis banks.
pub fn isStqMtp(c: *const step5_config.Config, name: []const u8) bool {
    return mtpQuantOf(c, name) != .none;
}

/// Whether `role` is quantized into STQ SPEC1 trellis banks (`.trellis`/`.suh`/`.svh`) in an STQ pack.
/// Quantizes the large trunk linears (`embed`, `lm_head`, `self_attn.{q,o}_proj`, dense `mlp.{gate,up,down}_proj`,
/// `share_expert.{gate,up,down}_proj`). Small linears (`self_attn.{k,v}_proj`, `g_proj`, `moe.gate`), all DSA
/// indexer tensors, and all F32 norms/biases stay BF16/F32 as stored.
pub fn isStqTrunk(role: Role) bool {
    return switch (role) {
        .embed, .lm_head, .trunk_linear, .dense_mlp, .shared_expert => true,
        else => false,
    };
}

/// Whether `role` is kept GPU-resident during inference (routed experts stream via the expert cache; MTP layers
/// 92..94 and `ssmax_s` are excluded in Phase 1).
pub fn isKeptResident(role: Role) bool {
    return switch (role) {
        .routed_expert, .mtp, .ssmax_unused => false,
        else => true,
    };
}

/// Classifies checkpoint or STQ pack tensor `name` under geometry `c`.
pub fn roleOf(c: *const step5_config.Config, name: []const u8) Error!Entry {
    // STQ pair-major routed expert banks: `model.layers.{L}.mlp.switch_mlp.{gate,up,down}_proj.g{G}.{trellis_pm,suh,svh}`.
    // Pack-order `.trellis` is refused; every served/streamed STQ pack is pair-major (`trellis_pm`).
    if (std.mem.indexOf(u8, name, ".mlp.switch_mlp.")) |at_sw| {
        const leaf = name[at_sw + ".mlp.switch_mlp.".len ..];
        if (!stqExpertLeaf(leaf)) return refuse(name, "not a pair-major routed rate-group bank");
        const prefix = stripPrefix(name[0..at_sw], "model.layers.") orelse return refuse(name, "invalid routed bank prefix");
        const layer = std.fmt.parseInt(u32, prefix, 10) catch return refuse(name, "invalid routed bank layer");
        if (!c.isMoeLayer(layer)) return refuse(name, "routed rate-group bank on a non-MoE layer");
        return .{ .role = .routed_expert, .layer = layer };
    }

    // STQ trunk & MTP trellis banks: `<base>.{trellis,suh,svh}` standing in for a trunk or MTP `.weight`.
    inline for (.{ ".trellis", ".suh", ".svh" }) |suffix| if (std.mem.endsWith(u8, name, suffix)) {
        var base_buf: [192]u8 = undefined;
        const base = std.fmt.bufPrint(&base_buf, "{s}.weight", .{name[0 .. name.len - suffix.len]}) catch return refuse(name, "too long");
        const e = try roleOf(c, base);
        if (!isStqTrunk(e.role) and !isStqMtp(c, base)) return refuse(name, "STQ bank for a tensor that stays BF16/F32");
        return e;
    };

    // Affine-8 vision grids (`vision_quant`): `<stem>.{scales,biases}` for any affine-quantizable vision/projector matrix.
    inline for (.{ ".scales", ".biases" }) |suffix| if (std.mem.endsWith(u8, name, suffix)) {
        const v = c.vision_config orelse return refuse(name, "affine grid without vision tower");
        if (v.quant == null) return refuse(name, "affine grid without vision_quant");
        const stem = name[0 .. name.len - suffix.len];
        var base_buf: [192]u8 = undefined;
        const base = if (visionAffine(v, stem) != null)
            stem
        else blk: {
            const w = std.fmt.bufPrint(&base_buf, "{s}.weight", .{stem}) catch return refuse(name, "too long");
            if (visionAffine(v, w) == null) return refuse(name, "affine grid for non-affine vision tensor");
            break :blk w;
        };
        return roleOf(c, base);
    };

    // Globals.
    if (std.mem.eql(u8, name, "model.embed_tokens.weight")) return .{ .role = .embed };
    if (std.mem.eql(u8, name, "lm_head.weight")) return .{ .role = .lm_head };
    if (std.mem.eql(u8, name, "model.norm.weight")) return .{ .role = .final_norm };

    // Projector.
    if (std.mem.startsWith(u8, name, "vit_large_projector.")) {
        const v = c.vision_config orelse return refuse(name, "config declares no vision tower");
        if (std.mem.eql(u8, name, "vit_large_projector.weight")) return .{ .role = .projector };
        if (v.projector_bias and std.mem.eql(u8, name, "vit_large_projector.bias")) return .{ .role = .projector };
        return refuse(name, "unknown projector tensor");
    }

    // Vision tower (`perception_encoder`).
    if (std.mem.startsWith(u8, name, "vision_model.")) {
        const v = c.vision_config orelse return refuse(name, "config declares no vision tower");
        return classifyVision(v, name);
    }

    // Language layers (`0..num_hidden_layers`) and trailing MTP layers (`num_hidden_layers..total`).
    const rest = stripPrefix(name, "model.layers.") orelse return refuse(name, "not a Step-5 tensor");
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return refuse(name, "missing layer index");
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return refuse(name, "invalid layer index");
    const r = rest[dot + 1 ..];

    const total = c.num_hidden_layers + c.num_nextn_predict_layers;
    if (layer >= total) return refuse(name, "layer past configured count");
    if (layer >= c.num_hidden_layers) {
        if (oneOf(r, "", &mtp_layer_names)) return .{ .role = .mtp, .layer = layer };
        return refuse(name, "unknown MTP layer tensor");
    }

    // Main stack layer `0..num_hidden_layers`.
    if (oneOf(r, "", &trunk_norm_names)) return .{ .role = .trunk_norm, .layer = layer };
    if (oneOf(r, "self_attn.", &trunk_linear_names)) return .{ .role = .trunk_linear, .layer = layer };
    if (oneOf(r, "self_attn.", &kv_proj_names)) return .{ .role = .kv_proj, .layer = layer };
    if (std.mem.eql(u8, r, "self_attn.g_proj.weight")) {
        if (!c.use_head_wise_attn_gate) return refuse(name, "g_proj with use_head_wise_attn_gate=false");
        return .{ .role = .g_proj, .layer = layer };
    }

    // DSA indexer tensors (sparse/full layers only).
    if (oneOf(r, "self_attn.", &indexer_linear_names)) {
        if (!c.isSparseLayer(layer)) return refuse(name, "indexer linear on a non-sparse layer");
        return .{ .role = .indexer_linear, .layer = layer };
    }
    if (oneOf(r, "self_attn.", &indexer_norm_names)) {
        if (!c.isSparseLayer(layer)) return refuse(name, "indexer norm on a non-sparse layer");
        return .{ .role = .indexer_norm, .layer = layer };
    }
    if (std.mem.eql(u8, r, "self_attn.sparse_indexer_w.weight")) {
        if (!c.isSparseLayer(layer)) return refuse(name, "indexer weight on a non-sparse layer");
        return .{ .role = .indexer_w, .layer = layer };
    }
    if (std.mem.eql(u8, r, "self_attn.ssmax_s")) {
        if (!c.isSparseLayer(layer)) return refuse(name, "ssmax_s on a non-sparse layer");
        return .{ .role = .ssmax_unused, .layer = layer };
    }

    // FFN: dense vs MoE.
    if (c.isDenseLayer(layer)) {
        if (oneOf(r, "mlp.", &ffn_proj_names)) return .{ .role = .dense_mlp, .layer = layer };
        return refuse(name, "non-dense FFN tensor on a dense layer");
    }
    if (std.mem.eql(u8, r, "moe.gate.weight")) return .{ .role = .router, .layer = layer };
    if (std.mem.eql(u8, r, "moe.router_bias")) {
        if (!c.use_moe_router_bias) return refuse(name, "router_bias with use_moe_router_bias=false");
        return .{ .role = .router_bias, .layer = layer };
    }
    if (oneOf(r, "moe.", &ffn_proj_names)) return .{ .role = .routed_expert, .layer = layer };
    if (oneOf(r, "share_expert.", &ffn_proj_names)) return .{ .role = .shared_expert, .layer = layer };
    if (oneOf(r, "mlp.", &ffn_proj_names)) return refuse(name, "dense MLP tensor on an MoE layer");
    return refuse(name, "not a Step-5 tensor");
}

/// Vision/projector matrix shape `[out, in]` for affine quantization; null for `conv1.weight` (3*14*14=588 inputs),
/// biases, norms, gammas, positional embeddings, or non-vision names.
pub fn visionMatrix(v: step5_config.VisionConfig, name: []const u8) ?[2]u64 {
    const d: u64 = v.width;
    if (std.mem.eql(u8, name, "vit_large_projector.weight")) return .{ v.out_hidden, d * 4 };
    if (std.mem.eql(u8, name, "vision_model.vit_downsampler1.weight")) return .{ d * 2, d * 9 };
    if (std.mem.eql(u8, name, "vision_model.vit_downsampler2.weight")) return .{ d * 4, d * 2 * 9 };
    const rest = stripPrefix(name, "vision_model.transformer.resblocks.") orelse return null;
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const blk = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    if (blk >= v.layers) return null;
    const leaf = rest[dot + 1 ..];
    if (std.mem.eql(u8, leaf, "attn.in_proj_weight")) return .{ d * 3, d };
    if (std.mem.eql(u8, leaf, "attn.out_proj.weight")) return .{ d, d };
    if (std.mem.eql(u8, leaf, "mlp.c_fc.weight")) return .{ v.mlp_inter, d };
    if (std.mem.eql(u8, leaf, "mlp.c_proj.weight")) return .{ d, v.mlp_inter };
    return null;
}

/// Vision/projector matrix stored as affine codes at `step5_config.visionGroup(v.width)`; null if not affine-quantizable.
pub fn visionAffine(v: step5_config.VisionConfig, name: []const u8) ?[2]u64 {
    const g = step5_config.visionGroup(v.width) orelse return null;
    const m = visionMatrix(v, name) orelse return null;
    return if (m[1] % g == 0) m else null;
}

/// True when `name` is an affine-quantizable vision or projector matrix under `v`.
pub fn isVisionAffine(v: step5_config.VisionConfig, name: []const u8) bool {
    return visionAffine(v, name) != null;
}

/// True when `name` is a vision matrix that must stay BF16 because `visionGroup(v.width)` does not divide its input dim.
pub fn visionKept(v: step5_config.VisionConfig, name: []const u8) bool {
    return visionMatrix(v, name) != null and visionAffine(v, name) == null;
}

fn classifyVision(v: step5_config.VisionConfig, name: []const u8) Error!Entry {
    const rest = name["vision_model.".len..];
    if (oneOf(rest, "", &vision_top_names)) return .{ .role = .vision };
    const rb = stripPrefix(rest, "transformer.resblocks.") orelse return refuse(name, "unknown vision tensor");
    const dot = std.mem.indexOfScalar(u8, rb, '.') orelse return refuse(name, "missing vision block index");
    const blk = std.fmt.parseInt(u32, rb[0..dot], 10) catch return refuse(name, "invalid vision block index");
    if (blk >= v.layers) return refuse(name, "vision block index past vision_config.layers");
    if (oneOf(rb[dot + 1 ..], "", &vision_block_names)) return .{ .role = .vision, .layer = blk };
    return refuse(name, "unknown vision block tensor");
}

const trunk_norm_names = [_][]const u8{
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
};

const trunk_linear_names = [_][]const u8{
    "q_proj.weight",
    "o_proj.weight",
};

const kv_proj_names = [_][]const u8{
    "k_proj.weight",
    "v_proj.weight",
};

const indexer_linear_names = [_][]const u8{
    "sparse_indexer_q.weight",
    "sparse_indexer_k.weight",
    "sparse_indexer_z.weight",
};

const indexer_norm_names = [_][]const u8{
    "sparse_indexer_q_norm.weight",
    "sparse_indexer_k_norm.weight",
    "sparse_indexer_k_norm.bias",
};

const ffn_proj_names = [_][]const u8{
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
};

const mtp_stq_trunk_names = [_][]const u8{
    "eh_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
};

const mtp_stq_head_names = [_][]const u8{
    "transformer.shared_head.output.weight",
};

const mtp_layer_names = [_][]const u8{
    "eh_proj.weight",
    "enorm.weight",
    "hnorm.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.g_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "transformer.shared_head.norm.weight",
    "transformer.shared_head.output.weight",
};

const vision_top_names = [_][]const u8{
    "conv1.weight",
    "positional_embedding",
    "ln_pre.weight",
    "ln_pre.bias",
    "vit_downsampler1.weight",
    "vit_downsampler1.bias",
    "vit_downsampler2.weight",
    "vit_downsampler2.bias",
};

const vision_block_names = [_][]const u8{
    "attn.in_proj_weight",
    "attn.in_proj_bias",
    "attn.out_proj.weight",
    "attn.out_proj.bias",
    "ln_1.weight",
    "ln_1.bias",
    "ln_2.weight",
    "ln_2.bias",
    "ls_1.gamma",
    "ls_2.gamma",
    "mlp.c_fc.weight",
    "mlp.c_fc.bias",
    "mlp.c_proj.weight",
    "mlp.c_proj.bias",
};

/// `{gate,up,down}_proj.g<N>.{trellis_pm,suh,svh}`: pair-major only (`trellis` is refused).
fn stqExpertLeaf(leaf: []const u8) bool {
    var it = std.mem.splitScalar(u8, leaf, '.');
    const proj = it.next() orelse return false;
    const group = it.next() orelse return false;
    const part = it.next() orelse return false;
    if (it.next() != null) return false;
    if (!oneOf(proj, "", &.{ "gate_proj", "up_proj", "down_proj" })) return false;
    if (group.len < 2 or group[0] != 'g') return false;
    _ = std.fmt.parseInt(u8, group[1..], 10) catch return false;
    return oneOf(part, "", &.{ "trellis_pm", "suh", "svh" });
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
    if (!@import("builtin").is_test) log.err("step5: tensor {s}: {s}\n", .{ name, why });
    return error.UnknownStep5Tensor;
}

const testing = std.testing;

test "step5 census: classifies all 59 patterns and all 2,449 release tensors with exact role counts" {
    const json = try step5_config.allocReleaseConfigJson(testing.allocator);
    defer testing.allocator.free(json);
    const c = try step5_config.parseText(json);

    var counts: std.EnumArray(Role, u32) = .initFill(0);
    var total: u32 = 0;
    var buf: [160]u8 = undefined;

    const record = struct {
        fn hit(cfg: *const step5_config.Config, cnt: *std.EnumArray(Role, u32), tot: *u32, name: []const u8, want: Role) !void {
            const e = try roleOf(cfg, name);
            try testing.expectEqual(want, e.role);
            cnt.getPtr(e.role).* += 1;
            tot.* += 1;
        }
    }.hit;

    // 3 globals (3 patterns).
    try record(&c, &counts, &total, "model.embed_tokens.weight", .embed);
    try record(&c, &counts, &total, "lm_head.weight", .lm_head);
    try record(&c, &counts, &total, "model.norm.weight", .final_norm);

    // 92 main text layers (28 patterns).
    for (0..92) |l| {
        for (trunk_norm_names) |s| try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}", .{ l, s }), .trunk_norm);
        for (trunk_linear_names) |s| try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.{s}", .{ l, s }), .trunk_linear);
        for (kv_proj_names) |s| try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.{s}", .{ l, s }), .kv_proj);
        try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.g_proj.weight", .{l}), .g_proj);
        if (c.isSparseLayer(l)) {
            for (indexer_linear_names) |s| try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.{s}", .{ l, s }), .indexer_linear);
            for (indexer_norm_names) |s| try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.{s}", .{ l, s }), .indexer_norm);
            try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.sparse_indexer_w.weight", .{l}), .indexer_w);
            try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.ssmax_s", .{l}), .ssmax_unused);
        }
        if (c.isDenseLayer(l)) {
            for (ffn_proj_names) |s| try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.{s}", .{ l, s }), .dense_mlp);
        } else {
            try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.moe.gate.weight", .{l}), .router);
            try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.moe.router_bias", .{l}), .router_bias);
            for (ffn_proj_names) |s| try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.moe.{s}", .{ l, s }), .routed_expert);
            for (ffn_proj_names) |s| try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.share_expert.{s}", .{ l, s }), .shared_expert);
        }
    }

    // 3 MTP layers 92..94 (5 MTP-only + 12 shared = 17 suffixes/layer -> 51 tensors).
    for (92..95) |l| {
        for (mtp_layer_names) |s| try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}", .{ l, s }), .mtp);
    }

    // Vision tower (8 top + 47 * 14 resblock = 666 tensors, 22 patterns) + 1 projector (1 pattern).
    for (vision_top_names) |s| try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "vision_model.{s}", .{s}), .vision);
    for (0..47) |b| {
        for (vision_block_names) |s| try record(&c, &counts, &total, try std.fmt.bufPrint(&buf, "vision_model.transformer.resblocks.{d}.{s}", .{ b, s }), .vision);
    }
    try record(&c, &counts, &total, "vit_large_projector.weight", .projector);

    // Every Role is populated and totals match Step-5-Preview-BF16/model.safetensors.index.json exactly.
    for (std.enums.values(Role)) |r| try testing.expect(counts.get(r) > 0);
    try testing.expectEqual(@as(u32, 2449), total);
    try testing.expectEqual(@as(u32, 264), counts.get(.routed_expert));
    try testing.expectEqual(@as(u32, 51), counts.get(.mtp));
    try testing.expectEqual(@as(u32, 666), counts.get(.vision));
    try testing.expectEqual(@as(u32, 1), counts.get(.projector));
    // Non-routed main text trunk = 2449 - 264 - 51 - 667 = 1,467 (docs/step5-arch.md §3.1).
    try testing.expectEqual(@as(u32, 1467), total - counts.get(.routed_expert) - counts.get(.mtp) - counts.get(.vision) - counts.get(.projector));
}

test "step5 census: STQ trunk, vision affine, and resident classification helpers match architecture rules" {
    const json = try step5_config.allocReleaseConfigJson(testing.allocator);
    defer testing.allocator.free(json);
    const c = try step5_config.parseText(json);
    const v = c.vision_config.?;

    // STQ trunk roles (`embed`, `lm_head`, `q_proj`, `o_proj`, dense `mlp`, `share_expert`) vs BF16/F32 kept roles.
    for ([_]Role{ .embed, .lm_head, .trunk_linear, .dense_mlp, .shared_expert }) |r| try testing.expect(isStqTrunk(r));
    for ([_]Role{ .final_norm, .trunk_norm, .kv_proj, .g_proj, .indexer_linear, .indexer_norm, .indexer_w, .ssmax_unused, .router, .router_bias, .routed_expert, .mtp, .vision, .projector }) |r|
        try testing.expect(!isStqTrunk(r));

    // Kept resident vs streamed / excluded.
    try testing.expect(!isKeptResident(.routed_expert));
    try testing.expect(!isKeptResident(.mtp));
    try testing.expect(!isKeptResident(.ssmax_unused));
    for ([_]Role{ .embed, .lm_head, .final_norm, .trunk_norm, .trunk_linear, .kv_proj, .g_proj, .indexer_linear, .indexer_norm, .indexer_w, .router, .router_bias, .shared_expert, .dense_mlp, .vision, .projector }) |r|
        try testing.expect(isKeptResident(r));

    // STQ pack names accepted & refused.
    const stq_ok = [_]struct { []const u8, Role }{
        .{ "model.layers.3.mlp.switch_mlp.gate_proj.g0.trellis_pm", .routed_expert },
        .{ "model.layers.90.mlp.switch_mlp.down_proj.g7.suh", .routed_expert },
        .{ "model.layers.40.mlp.switch_mlp.up_proj.g2.svh", .routed_expert },
        .{ "model.embed_tokens.trellis", .embed },
        .{ "lm_head.svh", .lm_head },
        .{ "model.layers.0.self_attn.q_proj.trellis", .trunk_linear },
        .{ "model.layers.0.self_attn.o_proj.suh", .trunk_linear },
        .{ "model.layers.91.mlp.down_proj.suh", .dense_mlp },
        .{ "model.layers.3.share_expert.gate_proj.trellis", .shared_expert },
        .{ "model.layers.92.eh_proj.trellis", .mtp },
        .{ "model.layers.92.self_attn.q_proj.suh", .mtp },
        .{ "model.layers.93.self_attn.o_proj.svh", .mtp },
        .{ "model.layers.94.mlp.gate_proj.trellis", .mtp },
        .{ "model.layers.94.mlp.up_proj.suh", .mtp },
        .{ "model.layers.94.mlp.down_proj.svh", .mtp },
        .{ "model.layers.92.transformer.shared_head.output.trellis", .mtp },
    };
    for (stq_ok) |t| try testing.expectEqual(t[1], (try roleOf(&c, t[0])).role);

    // MTP STQ policy: eh_proj + q/o + mlp.{gate,up,down} at trunk rate, shared_head.output at head rate, rest kept.
    try testing.expectEqual(MtpQuant.trunk, mtpQuantOf(&c, "model.layers.92.eh_proj.weight"));
    try testing.expectEqual(MtpQuant.trunk, mtpQuantOf(&c, "model.layers.92.self_attn.q_proj.weight"));
    try testing.expectEqual(MtpQuant.trunk, mtpQuantOf(&c, "model.layers.92.self_attn.o_proj.weight"));
    try testing.expectEqual(MtpQuant.trunk, mtpQuantOf(&c, "model.layers.92.mlp.gate_proj.weight"));
    try testing.expectEqual(MtpQuant.trunk, mtpQuantOf(&c, "model.layers.92.mlp.up_proj.weight"));
    try testing.expectEqual(MtpQuant.trunk, mtpQuantOf(&c, "model.layers.92.mlp.down_proj.weight"));
    try testing.expectEqual(MtpQuant.head, mtpQuantOf(&c, "model.layers.94.transformer.shared_head.output.weight"));
    for ([_][]const u8{
        "model.layers.92.self_attn.k_proj.weight",
        "model.layers.92.self_attn.v_proj.weight",
        "model.layers.92.self_attn.g_proj.weight",
        "model.layers.92.enorm.weight",
        "model.layers.92.hnorm.weight",
        "model.layers.92.input_layernorm.weight",
        "model.layers.92.post_attention_layernorm.weight",
        "model.layers.92.self_attn.q_norm.weight",
        "model.layers.92.self_attn.k_norm.weight",
        "model.layers.92.transformer.shared_head.norm.weight",
        "model.layers.0.mlp.gate_proj.weight", // main layer, not MTP
    }) |kept_name| try testing.expectEqual(MtpQuant.none, mtpQuantOf(&c, kept_name));

    // Affine-8 vision grids require `vision_quant` on config and only match affine vision/projector matrices.
    try testing.expectError(error.UnknownStep5Tensor, roleOf(&c, "vit_large_projector.scales"));
    var c_vq = c;
    c_vq.vision_config.?.quant = .{ .bits = 8, .group = 128 };
    try testing.expectEqual(Role.projector, (try roleOf(&c_vq, "vit_large_projector.scales")).role);
    try testing.expectEqual(Role.projector, (try roleOf(&c_vq, "vit_large_projector.biases")).role);
    try testing.expectEqual(Role.vision, (try roleOf(&c_vq, "vision_model.vit_downsampler1.scales")).role);
    try testing.expectEqual(Role.vision, (try roleOf(&c_vq, "vision_model.transformer.resblocks.0.attn.in_proj_weight.scales")).role);
    try testing.expectEqual(Role.vision, (try roleOf(&c_vq, "vision_model.transformer.resblocks.0.mlp.c_fc.biases")).role);
    try testing.expectError(error.UnknownStep5Tensor, roleOf(&c_vq, "vision_model.conv1.scales"));

    // Vision affine: all 47*4 resblock linears + 2 downsamplers + projector = 191 matrices at group 128; conv1 is NOT affine.
    try testing.expectEqual(@as(?u32, 128), step5_config.visionGroup(v.width));
    try testing.expect(!isVisionAffine(v, "vision_model.conv1.weight"));
    try testing.expect(!isVisionAffine(v, "vision_model.positional_embedding"));
    try testing.expect(!isVisionAffine(v, "vision_model.transformer.resblocks.0.ln_1.weight"));
    try testing.expect(!isVisionAffine(v, "vision_model.transformer.resblocks.0.ls_1.gamma"));
    try testing.expect(isVisionAffine(v, "vision_model.transformer.resblocks.0.attn.in_proj_weight"));
    try testing.expect(isVisionAffine(v, "vision_model.transformer.resblocks.46.mlp.c_proj.weight"));
    try testing.expect(isVisionAffine(v, "vision_model.vit_downsampler1.weight"));
    try testing.expect(isVisionAffine(v, "vision_model.vit_downsampler2.weight"));
    try testing.expect(isVisionAffine(v, "vit_large_projector.weight"));
    try testing.expectEqual(@as(?[2]u64, .{ 4096, 6144 }), visionAffine(v, "vit_large_projector.weight"));
    try testing.expectEqual(@as(?[2]u64, .{ 1536, 8960 }), visionAffine(v, "vision_model.transformer.resblocks.0.mlp.c_proj.weight"));
    try testing.expect(!visionKept(v, "vision_model.transformer.resblocks.0.mlp.c_proj.weight"));
}

test "step5 census: out-of-geometry, non-pair-major, and unknown tensor names are refused by name" {
    const json = try step5_config.allocReleaseConfigJson(testing.allocator);
    defer testing.allocator.free(json);
    const c = try step5_config.parseText(json);

    const refused = [_][]const u8{
        "model.layers.95.input_layernorm.weight", // past 92 + 3 MTP
        "model.layers.0.self_attn.sparse_indexer_q.weight", // layer 0 is sliding
        "model.layers.0.self_attn.ssmax_s", // layer 0 is sliding
        "model.layers.0.moe.gate.weight", // layer 0 is dense
        "model.layers.91.moe.gate_proj.weight", // trailing layer 91 is dense
        "model.layers.3.mlp.gate_proj.weight", // layer 3 is MoE
        "model.layers.0.mlp.switch_mlp.gate_proj.g0.trellis_pm", // layer 0 is dense
        "model.layers.91.mlp.switch_mlp.down_proj.g0.trellis_pm", // layer 91 is dense
        "model.layers.3.mlp.switch_mlp.gate_proj.g0.trellis", // pack-order refused, pair-major only
        "model.layers.3.moe.switch_mlp.gate_proj.g0.trellis_pm", // wrong marker (must be .mlp.switch_mlp.)
        "model.layers.3.self_attn.k_proj.trellis", // k_proj stays BF16
        "model.layers.3.self_attn.v_proj.trellis", // v_proj stays BF16
        "model.layers.3.self_attn.g_proj.trellis", // g_proj stays BF16
        "model.layers.3.self_attn.sparse_indexer_q.trellis", // indexer stays BF16
        "model.layers.3.moe.gate.trellis", // router stays BF16
        "model.layers.3.input_layernorm.trellis", // norm stays F32
        "model.layers.92.self_attn.k_proj.trellis", // MTP k_proj stays BF16
        "model.layers.92.self_attn.v_proj.trellis", // MTP v_proj stays BF16
        "model.layers.92.self_attn.g_proj.trellis", // MTP g_proj stays BF16
        "model.layers.92.enorm.trellis", // MTP norm stays F32
        "model.layers.92.transformer.shared_head.norm.trellis", // MTP shared head norm stays F32
        "model.layers.95.eh_proj.trellis", // past 92 + 3 MTP
        "model.layers.92.moe.gate.weight", // MTP layers have dense MLP, no MoE
        "vision_model.transformer.resblocks.47.ln_1.weight", // past 47 ViT blocks
        "vit_large_projector.bias", // projector_bias=false
        "lm_head.bias",
    };
    for (refused) |name| try testing.expectError(error.UnknownStep5Tensor, roleOf(&c, name));

    var no_vision = c;
    no_vision.vision_config = null;
    try testing.expectError(error.UnknownStep5Tensor, roleOf(&no_vision, "vision_model.conv1.weight"));
    try testing.expectError(error.UnknownStep5Tensor, roleOf(&no_vision, "vit_large_projector.weight"));
}
