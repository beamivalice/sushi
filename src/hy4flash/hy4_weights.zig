//! Hy4.1-Flash resident/STQ weight structures, DFly2.1 tensor resolution, Engram catalog table init,
//! and prefetch router-bias host cache.
//!
//! Tier-0 leaf of the `src/hy4flash/` model split: imports only lower hy4 leaves (`hy4_config`, `hy4_forward`,
//! `hy4_stq`) and shared utilities; never imports `hy4_model`, `hy4_kv`, `hy4_moe`, `hy4_joined`,
//! `hy4_warm`, `hy4_plan`, `hy4_prefix`, `hy4_dfly`, `hy4_sched`, or other architecture folders.
const std = @import("std");
const api = @import("../tensor/api.zig");
const model_weights = @import("../model_weights.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const engram_mod = @import("../engram.zig");
const trunk_stq = @import("../trunk_stq.zig");
const fwd = @import("hy4_forward.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_stq = @import("hy4_stq.zig");
const status_mod = @import("../status.zig");
const trellis = @import("sushi_trellis");

comptime {
    std.debug.assert(hy4_config.engram_cache_ways == engram_mod.RowCache.WAYS);
}

const Arr = api.Arr;
const max_layers = hy4_config.max_layers;
const none: Arr = api.none;

pub const Ffn = union(enum) {
    dense: struct { sw: fwd.Swiglu, post_norm: Arr },
    moe: fwd.Moe,
};

pub const EngramW = struct {
    /// The module's index in the hash (`Hash.rows` writes its columns at this slot).
    module: usize,
    /// The table resident in the pack's tensors, or on SSD read by row (a streamed load's).
    table: Arr,
    disk: ?engram_mod.Table = null,
    tensors: fwd.Engram,
    norms: [16]Arr,
    /// Per stream: key projection weight and bias, key norm, query norm, mix scale.
    streams: [5][8]Arr,
};

pub const Layer = struct {
    attn: fwd.Attn,
    geometry: fwd.AttnGeometry,
    indexer: ?fwd.Indexer,
    mix_attn: fwd.Mix,
    mix_ffn: fwd.Mix,
    input_norm: Arr,
    post_norm: Arr,
    ffn: Ffn,
    engram: ?*EngramW,
};

/// DFly2.1 non-layer weights (`model.dfly_layers.*`): `mtp_fusion` (`fuse012`), `logit_correction`
/// (rank-128 SwiGLU + `out_proj` + `slot_scale[7]`), widened `confidence_head.proj [1, 3200]`,
/// and `final_norm`. All legacy `hidden_correction.*` weights are removed.
pub const DflyWeights = struct {
    /// `model.dfly_layers.mtp_fusion.*`
    mtp_fusion_enorm: Arr,
    mtp_fusion_hnorm: Arr,
    mtp_fusion_eh_proj: fwd.Lin,
    mtp_fusion_gate: Arr,
    mtp_fusion_gate1: Arr,
    mtp_fusion_gate2: Arr,
    /// `model.dfly_layers.final_norm.weight`
    final_norm: Arr,
    /// `model.dfly_layers.logit_correction.*`
    lc_embed_norm: Arr,
    lc_hidden_norm: Arr,
    lc_gate_proj: fwd.Lin,
    lc_up_proj: fwd.Lin,
    lc_down_proj: fwd.Lin,
    lc_out_proj: fwd.Lin,
    lc_slot_scale: Arr,
    /// `model.dfly_layers.confidence_head.proj.*` (widened `[1, 3200]` = `3072 + 128`)
    conf_proj_weight: Arr,
    conf_proj_bias: Arr,
};

/// Mutable weight-loading context borrowing the load's STQ ownership lists and temporary decode identity.
pub const LoadCtx = struct {
    gpa: std.mem.Allocator,
    config: hy4_config.Config,
    s: api.Stream,
    quant: hy4_stq.Quant,
    streamed: bool,
    stq_owned: *std.ArrayList(Arr),
    stq_experts: *[max_layers]?trellis.Ragged,
    stq_decoded_bytes: *u64,
    decode_eye: *?Arr,
    decode_eye_dim: *usize,
};

/// Mutable Engram initialization context borrowing the model's layer table and Engram handles.
pub const EngramCtx = struct {
    gpa: std.mem.Allocator,
    config: hy4_config.Config,
    layers: *[max_layers]Layer,
    hash: *?engram_mod.Hash,
    token_map: *[]u32,
    engram_store: *[]EngramW,
    engram_pool: *?*engram_mod.ReadPool,
    /// Optional per-table RowCache row cap override; null derives from physical RAM via `hy4_config.engramCacheRowsCap`.
    engram_cache_rows: ?u64 = null,
    engram_source: @import("../engram_store.zig").Source = .default,
};

pub fn get(w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !Arr {
    var buf: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    return w.get(name) orelse {
        std.log.err("hy_v4_flash: the pack has no tensor {s}", .{name});
        return error.Hy4TensorMissing;
    };
}

pub fn mixAt(w: *const model_weights.Weights, l: usize, comptime which: []const u8) !fwd.Mix {
    return .{
        .fn_ = try get(w, "model.layers.{d}." ++ which ++ ".hc_pre.hc_fn", .{l}),
        .base = try get(w, "model.layers.{d}." ++ which ++ ".hc_pre.hc_base", .{l}),
        .scale = try get(w, "model.layers.{d}." ++ which ++ ".hc_pre.hc_scale", .{l}),
    };
}

/// The identity a load's dense decodes share; a loader that decodes (`initWith`, the drafter's) frees it when done.
pub fn freeDecodeEye(decode_eye: *?Arr, decode_eye_dim: *usize) void {
    if (decode_eye.*) |eye| api.free(eye);
    decode_eye.* = null;
    decode_eye_dim.* = 0;
}

/// `a`, owned by the model from here.
pub fn keepStq(ctx: LoadCtx, a: Arr) !Arr {
    errdefer api.free(a);
    try ctx.stq_owned.append(ctx.gpa, a);
    return a;
}

/// `<base>` as a trellis bank under the pack's `trunk_quant`, or null when the pack stores `<base>.weight`.
pub fn bankOf(ctx: LoadCtx, w: *const model_weights.Weights, base: []const u8) !?hy4_stq.Bank {
    return hy4_stq.load(w, base, ctx.quant.trunk, ctx.stq_owned, ctx.gpa, ctx.s);
}

pub fn gatherOf(ctx: LoadCtx, w: *model_weights.Weights, base: []const u8) !?hy4_stq.EmbedGather {
    var views: std.ArrayList(Arr) = .empty;
    defer {
        for (views.items) |v| api.free(v);
        views.deinit(ctx.gpa);
    }
    const b = (try hy4_stq.load(w, base, ctx.quant.trunk, &views, ctx.gpa, ctx.s)) orelse return null;
    const g = try hy4_stq.EmbedGather.of(ctx.gpa, b);
    trunk_stq.drop(w, base);
    return g;
}

/// A trunk linear `<base>`: its trellis bank, or its stored `<base>.weight`.
pub fn lin(ctx: LoadCtx, w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !fwd.Lin {
    var buf: [160]u8 = undefined;
    const base = try std.fmt.bufPrint(&buf, fmt, args);
    if (try bankOf(ctx, w, base)) |b| return .{ .w = none, .stq = b };
    var wb: [168]u8 = undefined;
    return fwd.Lin.dense(try get(w, "{s}", .{try std.fmt.bufPrint(&wb, "{s}.weight", .{base})}));
}

/// `<base>` as a dense weight: its trellis bank decoded once to BF16 (a weight the forward slices), or as stored.
/// The bank is dropped from `w` once decoded: the load holds the decoded rows alone (`hy4_load.residentLoadBytes`
/// bills them in the bank's place).
pub fn denseOf(ctx: LoadCtx, w: *model_weights.Weights, comptime fmt: []const u8, args: anytype) !Arr {
    var buf: [160]u8 = undefined;
    const base = try std.fmt.bufPrint(&buf, fmt, args);
    var views: std.ArrayList(Arr) = .empty;
    defer {
        for (views.items) |v| api.free(v);
        views.deinit(ctx.gpa);
    }
    if (try hy4_stq.load(w, base, ctx.quant.trunk, &views, ctx.gpa, ctx.s)) |b| {
        const in_dim: usize = @intCast(b.inDim());
        if (ctx.decode_eye.* == null or ctx.decode_eye_dim.* != in_dim) {
            if (ctx.decode_eye.*) |old| api.free(old);
            ctx.decode_eye.* = null;
            ctx.decode_eye_dim.* = 0;
            ctx.decode_eye.* = try hy4_stq.makeIdentityBf16(ctx.gpa, ctx.s, in_dim);
            ctx.decode_eye_dim.* = in_dim;
        }
        const dense = try keepStq(ctx, try hy4_stq.decodeDenseWithEye(ctx.s, b, ctx.decode_eye.*.?));
        ctx.stq_decoded_bytes.* += api.size(dense) * api.itemsize(dense);
        trunk_stq.drop(w, base);
        return dense;
    }
    var wb: [168]u8 = undefined;
    return get(w, "{s}", .{try std.fmt.bufPrint(&wb, "{s}.weight", .{base})});
}

/// Resolves all DFly2.1 non-layer tensors (supporting both BF16 and STQ-packed `eh_proj` / `logit_correction.*`).
pub fn resolveDfly(ctx: LoadCtx, w: *const model_weights.Weights) !DflyWeights {
    const p = "model.dfly_layers.";
    const conf_w = try get(w, p ++ "confidence_head.proj.weight", .{});
    const conf_b = try get(w, p ++ "confidence_head.proj.bias", .{});
    const conf_sh = api.getShape(conf_w);
    const expect_in: c_int = @intCast(ctx.config.dim + ctx.config.dfly.logit_correction_rank);
    if (conf_sh.len != 2 or conf_sh[0] != 1 or conf_sh[1] != expect_in) {
        std.log.err("hy_v4_flash: DFly2.1 confidence_head.proj.weight expected [1, {d}], got ndim={d}", .{ expect_in, conf_sh.len });
        return error.Hy4TensorMismatch;
    }
    return .{
        .mtp_fusion_enorm = try get(w, p ++ "mtp_fusion.enorm.weight", .{}),
        .mtp_fusion_hnorm = try get(w, p ++ "mtp_fusion.hnorm.weight", .{}),
        .mtp_fusion_eh_proj = try lin(ctx, w, p ++ "mtp_fusion.eh_proj", .{}),
        .mtp_fusion_gate = try get(w, p ++ "mtp_fusion.gate", .{}),
        .mtp_fusion_gate1 = try get(w, p ++ "mtp_fusion.gate1", .{}),
        .mtp_fusion_gate2 = try get(w, p ++ "mtp_fusion.gate2", .{}),
        .final_norm = try get(w, p ++ "final_norm.weight", .{}),
        .lc_embed_norm = try get(w, p ++ "logit_correction.embed_norm.weight", .{}),
        .lc_hidden_norm = try get(w, p ++ "logit_correction.hidden_norm.weight", .{}),
        .lc_gate_proj = try lin(ctx, w, p ++ "logit_correction.gate_proj", .{}),
        .lc_up_proj = try lin(ctx, w, p ++ "logit_correction.up_proj", .{}),
        .lc_down_proj = try lin(ctx, w, p ++ "logit_correction.down_proj", .{}),
        .lc_out_proj = try lin(ctx, w, p ++ "logit_correction.out_proj", .{}),
        .lc_slot_scale = try get(w, p ++ "logit_correction.slot_scale", .{}),
        .conf_proj_weight = conf_w,
        .conf_proj_bias = conf_b,
    };
}

pub fn freeStq(
    gpa: std.mem.Allocator,
    served: bool,
    quant: hy4_stq.Quant,
    embed_gather: *?hy4_stq.EmbedGather,
    stq_experts: *[max_layers]?trellis.Ragged,
    stq_owned: *std.ArrayList(Arr),
) void {
    if (embed_gather.*) |*g| g.deinit(gpa);
    embed_gather.* = null;
    if (!served and (quant.trunk != null or quant.expert != null)) for ([_]u1{ 0, 1 }) |side| trellis.dropHostArrays(side);
    for (stq_experts) |*r| if (r.*) |*rb| {
        rb.deinit();
        r.* = null;
    };
    for (stq_owned.items) |a| api.free(a);
    stq_owned.deinit(gpa);
    stq_owned.* = .empty;
}

pub fn resolveLayer(ctx: LoadCtx, w: *model_weights.Weights, l: usize) !Layer {
    const c = ctx.config;
    const sparse = c.kinds[l] == .sparse;
    const p = "model.layers.{d}.self_attn.";
    var layer: Layer = .{
        .attn = .{
            .q_a = try lin(ctx, w, p ++ "q_a_proj", .{l}),
            .q_a_norm = try get(w, p ++ "q_a_layernorm.weight", .{l}),
            .q_b = try lin(ctx, w, p ++ "q_b_proj", .{l}),
            .kv_a = try lin(ctx, w, p ++ "kv_a_proj_with_mqa", .{l}),
            .kv_a_norm = try get(w, p ++ "kv_a_layernorm.weight", .{l}),
            .kv_b = try denseOf(ctx, w, p ++ "kv_b_proj", .{l}),
            .gate = try lin(ctx, w, p ++ "linear_gate", .{l}),
            .o = try lin(ctx, w, p ++ "o_proj", .{l}),
            .post_norm = try get(w, p ++ "post_proj_norm.weight", .{l}),
            .sinks = try get(w, p ++ "learnable_sink_param", .{l}),
        },
        .geometry = .{
            .heads = @intCast(c.heads(l)),
            .nope = @intCast(c.nope_dim),
            .rope = @intCast(c.rope_dim),
            .v = @intCast(c.v_dim),
            .latent = @intCast(c.kv_lora),
            .theta = @floatCast(if (sparse) c.sparse_rope.theta else c.sliding_rope.theta),
            .eps = c.eps,
        },
        .indexer = null,
        .mix_attn = try mixAt(w, l, "hc_attn_layer"),
        .mix_ffn = try mixAt(w, l, "hc_mlp_layer"),
        .input_norm = try get(w, "model.layers.{d}.input_layernorm.weight", .{l}),
        .post_norm = try get(w, "model.layers.{d}.post_attention_layernorm.weight", .{l}),
        .ffn = undefined,
        .engram = null,
    };
    if (sparse) {
        const ip = "model.layers.{d}.self_attn.compressed_indexer.";
        layer.indexer = .{
            .query = try get(w, ip ++ "query_projection.weight", .{l}),
            .head_weight = try get(w, ip ++ "head_weight_projection.weight", .{l}),
            .token_key = try get(w, ip ++ "token_key_projection.weight", .{l}),
            .token_key_norm = try get(w, ip ++ "token_key_norm.weight", .{l}),
            .key_value = try get(w, ip ++ "key_value_projection.weight", .{l}),
            .key_gate = try get(w, ip ++ "key_gate_projection.weight", .{l}),
            .ape = try get(w, ip ++ "intra_group_ape", .{l}),
            .key_norm = try get(w, ip ++ "key_norm.weight", .{l}),
        };
    }
    const mp = "model.layers.{d}.mlp.";
    layer.ffn = if (l < c.dense_layers) .{ .dense = .{
        .sw = .{ .gate = try lin(ctx, w, mp ++ "gate_proj", .{l}), .up = try lin(ctx, w, mp ++ "up_proj", .{l}), .down = try lin(ctx, w, mp ++ "down_proj", .{l}) },
        .post_norm = try get(w, mp ++ "post_fc2_norm.weight", .{l}),
    } } else .{
        .moe = .{
            .router = .{ .weight = try get(w, mp ++ "gate.weight", .{l}), .bias = try get(w, mp ++ "gate.e_score_correction_bias", .{l}) },
            .gate_up = if (ctx.streamed or ctx.quant.expert != null) none else try get(w, mp ++ "experts.gate_up_proj", .{l}),
            .down = if (ctx.streamed or ctx.quant.expert != null) none else try get(w, mp ++ "experts.down_proj", .{l}),
            .lat_down = try lin(ctx, w, mp ++ "routed_expert_down_proj", .{l}),
            .lat_up = try lin(ctx, w, mp ++ "routed_expert_up_proj", .{l}),
            .shared = .{ .gate = try lin(ctx, w, mp ++ "shared_experts.gate_proj", .{l}), .up = try lin(ctx, w, mp ++ "shared_experts.up_proj", .{l}), .down = try lin(ctx, w, mp ++ "shared_experts.down_proj", .{l}) },
            .combine = try get(w, mp ++ "combine_output_norm.weight", .{l}),
        },
    };
    if (l >= c.dense_layers and ctx.quant.expert != null and !ctx.streamed) {
        ctx.stq_experts[l] = try hy4_stq.loadExperts(w, l, ctx.s, ctx.gpa) orelse {
            std.log.err("hy_v4_flash: the pack stamps expert_quant and layer {d} has no expert group", .{l});
            return error.Hy4ExpertLayout;
        };
    }
    return layer;
}

/// The Engram modules' tensors and the hash: the token map read to the host once (its largest id sets the
/// multipliers' bound; every module ships the same map), the primes the config lists. A table the pack's tensors
/// lack is opened via `engram.Table.openBf16FromCatalog` (falling back to `openBf16` when no catalog is active).
pub fn initEngram(ctx: EngramCtx, w: *const model_weights.Weights, dir: ?[]const u8) !void {
    const e = ctx.config.engram;
    const p = "model.layers.{d}.engram_layer.";
    var c_max: u32 = 0;
    for (e.layers[0..e.n], 0..) |layer, i| {
        const map_arr = try get(w, p ++ "lookup_table", .{layer});
        try api.eval(map_arr);
        const raw = try api.data(i32, map_arr);
        if (i == 0) {
            ctx.token_map.* = try ctx.gpa.alloc(u32, raw.len);
            for (raw, ctx.token_map.*) |v, *dst| {
                if (v < 0) return error.Hy4EngramMapsDiffer;
                dst.* = @intCast(v);
                c_max = @max(c_max, dst.*);
            }
        } else if (raw.len != ctx.token_map.*.len or !for (raw, ctx.token_map.*) |v, m| {
            if (v < 0 or @as(u32, @intCast(v)) != m) break false;
        } else true) {
            std.log.err("hy_v4_flash: the Engram module at layer {d} maps tokens unlike the one at layer {d}", .{ layer, e.layers[0] });
            return error.Hy4EngramMapsDiffer;
        }
    }
    var geo: engram_mod.Geometry = .{ .n = e.n, .seed = e.seed, .max_ngram = e.max_ngram, .vocab_size = e.vocab_size, .heads = e.heads, .head_dim = e.head_dim, .pad_id = e.pad_id, .compressed_vocab = c_max + 1 };
    for (0..e.n) |i| {
        geo.layers[i] = e.layers[i];
        geo.hash_ids[i] = e.hash_ids[i];
        geo.rows[i] = e.rows[i];
    }
    const pad_comp = if (e.pad_id < ctx.token_map.*.len) ctx.token_map.*[e.pad_id] else e.pad_id;
    ctx.hash.* = try engram_mod.Hash.init(geo, pad_comp);
    ctx.engram_store.* = try ctx.gpa.alloc(EngramW, e.n);
    for (ctx.engram_store.*) |*store| store.disk = null;
    const cols = ctx.hash.*.?.cols();
    const n: usize = ctx.config.hc_mult;
    const cap_rows = ctx.engram_cache_rows orelse hy4_config.engramCacheRowsCap(status_mod.getTotalMemBytes());
    var cache_bytes: u64 = 0;
    for (ctx.engram_store.*, e.layers[0..e.n], 0..) |*store, layer, i| {
        store.module = i;
        for (0..cols) |j| store.norms[j] = try get(w, p ++ "lookup_per_head_norms.{d}.weight", .{ layer, j });
        for (0..n) |ch| {
            store.streams[0][ch] = try get(w, p ++ "key_projs.{d}.weight", .{ layer, ch });
            store.streams[1][ch] = try get(w, p ++ "key_projs.{d}.bias", .{ layer, ch });
            store.streams[2][ch] = try get(w, p ++ "norm_key.{d}.weight", .{ layer, ch });
            store.streams[3][ch] = try get(w, p ++ "norm_query.{d}.weight", .{ layer, ch });
            store.streams[4][ch] = try get(w, p ++ "unified_per_hc_scales.{d}", .{ layer, ch });
        }
        var name_buf: [160]u8 = undefined;
        const table_name = try std.fmt.bufPrint(&name_buf, p ++ "multi_head_embedding.embedding.weight", .{layer});
        store.table = w.get(table_name) orelse none;
        if (store.table.ctx == null) {
            const from = dir orelse {
                std.log.err("hy_v4_flash: the pack has no tensor {s}", .{table_name});
                return error.Hy4TensorMissing;
            };
            store.disk = if (catalog_mod.CheckpointCatalog.currentFor(from)) |cat|
                try engram_mod.Table.openBf16FromCatalog(ctx.gpa, cat, table_name, e.rows[i], e.head_dim)
            else
                try engram_mod.Table.openBf16(ctx.gpa, from, table_name, e.rows[i], e.head_dim);
            if (ctx.engram_pool.* == null) ctx.engram_pool.* = engram_mod.ReadPool.create(ctx.gpa) catch null;
            store.disk.?.pool = ctx.engram_pool.*;
            const cache_rows = @min(cap_rows, e.rows[i]);
            if (engram_mod.RowCache.bytesFor(cache_rows, store.disk.?.w_row, store.disk.?.sdim) > 0) {
                store.disk.?.cache = engram_mod.RowCache.create(ctx.gpa, cache_rows, store.disk.?.w_row, store.disk.?.sdim) catch null;
                if (store.disk.?.cache) |rc| cache_bytes += engram_mod.RowCache.bytesFor(rc.keys.len, rc.wl, rc.sl);
            }
        }
        store.tensors = .{
            .head_norms = store.norms[0..cols],
            .key_w = store.streams[0][0..n],
            .key_b = store.streams[1][0..n],
            .norm_key = store.streams[2][0..n],
            .norm_query = store.streams[3][0..n],
            .scales = store.streams[4][0..n],
            .value_w = try get(w, p ++ "value_proj.weight", .{layer}),
            .value_b = try get(w, p ++ "value_proj.bias", .{layer}),
            .gamma = try get(w, p ++ "unified_pre_gamma", .{layer}),
        };
        ctx.layers[layer].engram = store;
    }
    var label: [96]u8 = undefined;
    @import("../log.zig").info("[engram] {d} table(s): total={d:.2} GB RAM, row_cache={s}, config={s}, tune via --engram-cache-rows or WebUI Advanced\n", .{
        e.n, @as(f64, @floatFromInt(cache_bytes)) / 1e9, @import("../engram_store.zig").cacheLabel(&label, cap_rows, cache_bytes), @tagName(ctx.engram_source),
    });
}

pub fn freeEngram(
    gpa: std.mem.Allocator,
    engram_pool: *?*engram_mod.ReadPool,
    token_map: *[]u32,
    engram_store: *[]EngramW,
) void {
    if (engram_pool.*) |pool| pool.destroy();
    engram_pool.* = null;
    if (token_map.*.len > 0) gpa.free(token_map.*);
    token_map.* = &.{};
    for (engram_store.*) |*e| if (e.disk) |*d| {
        if (d.cache) |c| c.destroy();
        d.cache = null;
        d.close();
    };
    gpa.free(engram_store.*);
    engram_store.* = &.{};
}

pub fn initPrefetchBias(
    gpa: std.mem.Allocator,
    s: api.Stream,
    config: hy4_config.Config,
    layers: *const [max_layers]Layer,
    router_bias_host: *[max_layers]?[]f32,
) !void {
    const expert_stream = @import("../expert_stream.zig");
    var sources: [max_layers]expert_stream.BiasSource = @splat(.skip);
    for (0..config.layers) |l| {
        switch (layers[l].ffn) {
            .moe => |moe| sources[l] = .{ .tensor = moe.router.bias },
            .dense => {},
        }
    }
    try expert_stream.initPrefetchBiases(gpa, s, sources[0..config.layers], router_bias_host[0..config.layers]);
}

pub fn freePrefetchBias(gpa: std.mem.Allocator, router_bias_host: *[max_layers]?[]f32) void {
    @import("../expert_stream.zig").freePrefetchBiases(gpa, router_bias_host);
}
