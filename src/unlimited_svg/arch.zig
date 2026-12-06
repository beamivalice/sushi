//! Unlimited-SVG (`baidu/Unlimited-SVG`) public arch face (`arch/registry.zig`).
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const admission = @import("../arch/admission.zig");
const arch_config = @import("../arch/config.zig");
const cfg_mod = @import("unlimited_svg_config.zig");
const decoder_mod = @import("decoder.zig");
const state_mod = @import("unlimited_svg_state.zig");
const Trunk = trunk.Trunk;

pub const model_types = chat.model_types;
pub const Config = @import("../model.zig").ModelConfig;
pub const OwnConfig = cfg_mod.Config;
pub const Model = *Trunk;
pub const State = state_mod.State;
pub const Ctx = state_mod.Ctx;

pub const packs = struct {
    pub const product = "Unlimited-SVG";
    pub const published: bool = false;
    pub const aliases = [_]@import("../arch/packs.zig").Alias{};
};

pub const flags = @import("unlimited_svg_flags.zig");
pub const drafter = @import("unlimited_svg_drafter.zig");
pub const sched = @import("unlimited_svg_sched.zig");
pub const prefix = @import("unlimited_svg_prefix.zig");
pub const bill = @import("unlimited_svg_bill.zig");
pub const media = @import("unlimited_svg_media.zig");
pub const chat = @import("unlimited_svg_chat.zig");
pub const load = @import("unlimited_svg_load.zig");
pub const config_file = cfg_mod;
pub const decoder = decoder_mod;
pub const deepencoder = @import("deepencoder.zig");

pub const config_types = chat.config_types;
pub const discovery_types = model_types;
pub const samplingDefaults = cfg_mod.samplingDefaults;
pub const parseConfig = cfg_mod.parseFamily;
pub const pack_layout: arch_config.PackLayout = .{ .prefix = "model", .head = .none };

pub const config_facts: arch_config.Facts = .{
    .thinks_by_default = false,
    .serves_video = false,
    .renders_own_chat_template = true,
    .resident_bf16 = true,
    .no_mtp_head = true,
    .mtp_unserved = true,
    .prefill_start_width = 2048,
    .svg_trace_specialist = true,
    .disable_prefix_cache = true,
    .relax_tail_guard_fuzzy = true,
};

pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, s: mlx.mlx_stream) !Trunk {
    _ = io;
    const own = config.unlimited_svg orelse return error.UnlimitedSvgConfigMissing;
    const dec = try allocator.create(decoder_mod.Decoder);
    errdefer allocator.destroy(dec);
    dec.* = try decoder_mod.Decoder.init(allocator, own, weights, s);
    errdefer dec.deinit();

    var shell = try Trunk.initHost(allocator, config, s);
    shell.arch_state.unlimited_svg = .{ .model = dec };
    return shell;
}

pub fn deinit(xfm: Model) void {
    xfm.arch_state.unlimited_svg.deinit(xfm.allocator);
    xfm.deinitTrunk();
}

pub fn resetCache(xfm: Model) !void {
    return xfm.resetTrunk();
}

pub fn warmup(xfm: Model) !void {
    return xfm.warmupTrunk();
}

pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: mlx.mlx_array) !mlx.mlx_array {
    const dec = xfm.arch_state.unlimited_svg.model orelse return error.UnlimitedSvgModelMissing;
    dec.s = xfm.s;

    var embedded: ?mlx.mlx_array = null;
    defer if (embedded) |h| {
        _ = mlx.mlx_array_free(h);
    };
    if (ctx.vision_embeddings) |vis| {
        embedded = try xfm.spliceVisionEmbeddings(
            try dec.rawEmbedding(ids),
            ids,
            vis,
            xfm.config.image_token_id,
            xfm.config.video_token_id,
            ctx.vision_splice_offset,
        );
    }
    return dec.forward(ids, embedded, ctx.cache, true);
}

pub fn lmHeadForDraft(xfm: Model, x: mlx.mlx_array) !mlx.mlx_array {
    const dec = xfm.arch_state.unlimited_svg.model orelse return error.UnlimitedSvgModelMissing;
    return dec.projectHead(x);
}

pub fn ownsModuleDecodeState(_: Model) bool {
    return false;
}

pub fn expertStream(_: *const Config) admission.ExpertStreamTraits {
    return .{};
}

pub fn kvBytesPerToken(config: *const Config) ?u64 {
    const own = config.unlimited_svg orelse return null;
    const kv = @import("../bills_policy.zig").configuredKvQuantFor(config);
    const bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
    const elems_per_tok: u64 = 2 * @as(u64, own.num_hidden_layers) * own.num_key_value_heads * own.head_dim;
    return (elems_per_tok * bits + 7) / 8;
}

pub const memory_bill = struct {
    pub fn catalogResidentSplit(
        _: std.mem.Allocator,
        catalog: *const @import("../checkpoint_catalog.zig").CheckpointCatalog,
        _: *const Config,
        _: bool,
        want_vision: bool,
        _: bool,
        _: bool,
    ) !?@import("../model_weights.zig").ResidentSplit {
        var trunk_bytes: u64 = 0;
        var vision_bytes: u64 = 0;
        for (catalog.tensors) |*e| {
            const is_vis = std.mem.startsWith(u8, e.name, "model.sam_model.") or
                std.mem.startsWith(u8, e.name, "model.vision_model.") or
                std.mem.startsWith(u8, e.name, "model.projector.") or
                std.mem.eql(u8, e.name, "model.image_newline") or
                std.mem.eql(u8, e.name, "model.view_seperator");
            if (is_vis) {
                if (want_vision) vision_bytes += e.nbytes;
            } else {
                trunk_bytes += e.nbytes;
            }
        }
        return .{ .trunk = trunk_bytes, .mtp = 0, .vision = vision_bytes };
    }
};
