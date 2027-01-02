//! Hy4.1-Flash resident/STQ weight structures, Engram catalog table init,
//! and prefetch router-bias host cache.
//!
//! Tier-0 leaf of the `src/hy4flash/` model split: imports only lower hy4 leaves (`hy4_config`, `hy4_forward`,
//! `hy4_stq`) and shared utilities; never imports `hy4_model`, `hy4_kv`, `hy4_moe`, `hy4_joined`,
//! `hy4_warm`, `hy4_plan`, `hy4_prefix`, `hy4_dfly`, `hy4_sched`, or other architecture folders.
const std = @import("std");
const api = @import("../tensor/api.zig");
const model_weights = @import("../model_weights.zig");
const owned_weights = @import("../owned_weights.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const engram_mod = @import("../engram_types.zig");
const trunk_stq = @import("../trunk_stq.zig");
const fwd = @import("hy4_forward.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_stq = @import("hy4_stq.zig");
const types = @import("hy4_forward_types.zig");
const status_mod = @import("../status.zig");
const trellis = @import("sushi_trellis");

comptime {
    std.debug.assert(hy4_config.engram_cache_ways == engram_mod.RowCache.WAYS);
}

const Arr = api.Arr;
const max_layers = hy4_config.max_layers;
const none: Arr = api.none;

pub const Ffn = types.Ffn;
pub const EngramW = types.EngramW;
pub const Layer = types.Layer;
pub const LoadCtx = types.LoadCtx;
pub const EngramCtx = types.EngramCtx;

pub fn getByName(w: *const model_weights.Weights, name: []const u8) !Arr {
    return w.get(name) orelse {
        std.log.err("hy_v4_flash: the pack has no tensor {s}", .{name});
        return error.Hy4TensorMissing;
    };
}

pub fn get(w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !Arr {
    var buf: [160]u8 = undefined;
    return getByName(w, try std.fmt.bufPrint(&buf, fmt, args));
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

pub fn linByName(ctx: LoadCtx, w: *const model_weights.Weights, base: []const u8) !fwd.Lin {
    if (try bankOf(ctx, w, base)) |b| return .{ .w = none, .stq = b };
    var wb: [168]u8 = undefined;
    return fwd.Lin.dense(try getByName(w, try std.fmt.bufPrint(&wb, "{s}.weight", .{base})));
}

/// A trunk linear `<base>`: its trellis bank, or its stored `<base>.weight`.
pub fn lin(ctx: LoadCtx, w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !fwd.Lin {
    var buf: [160]u8 = undefined;
    return linByName(ctx, w, try std.fmt.bufPrint(&buf, fmt, args));
}

fn linSliced(ctx: LoadCtx, w: *model_weights.Weights, axis: trunk_stq.SliceAxis, lo: usize, hi: usize, comptime fmt: []const u8, args: anytype) !fwd.Lin {
    var buf: [160]u8 = undefined;
    const base = try std.fmt.bufPrint(&buf, fmt, args);
    if (try hy4_stq.loadSliced(w, base, ctx.quant.trunk, axis, lo, hi, ctx.stq_owned, ctx.gpa, ctx.s)) |b| {
        trunk_stq.drop(w, base);
        return .{ .w = none, .stq = b };
    }
    var wb: [168]u8 = undefined;
    const wname = try std.fmt.bufPrint(&wb, "{s}.weight", .{base});
    const full = try getByName(w, wname);
    const sl = try keepStq(ctx, try owned_weights.sliceOwned(full, if (axis == .rows) 0 else 1, lo, hi, ctx.s));
    w.drop(wname);
    return fwd.Lin.dense(sl);
}

fn slice1d(ctx: LoadCtx, w: *model_weights.Weights, lo: usize, hi: usize, comptime fmt: []const u8, args: anytype) !Arr {
    var buf: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const full = try getByName(w, name);
    const sl = try keepStq(ctx, try owned_weights.sliceOwned(full, 0, lo, hi, ctx.s));
    w.drop(name);
    return sl;
}

fn sliceAxis0(ctx: LoadCtx, w: *model_weights.Weights, lo: usize, hi: usize, comptime fmt: []const u8, args: anytype) !Arr {
    var buf: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const full = try getByName(w, name);
    const sl = try keepStq(ctx, try owned_weights.sliceOwned(full, 0, lo, hi, ctx.s));
    w.drop(name);
    return sl;
}

fn denseOfSlicedRows(ctx: LoadCtx, w: *model_weights.Weights, lo: usize, hi: usize, comptime fmt: []const u8, args: anytype) !Arr {
    var buf: [160]u8 = undefined;
    const base = try std.fmt.bufPrint(&buf, fmt, args);
    if (lo % 128 == 0 and hi % 128 == 0) {
        var views: std.ArrayList(Arr) = .empty;
        defer {
            for (views.items) |v| api.free(v);
            views.deinit(ctx.gpa);
        }
        if (try hy4_stq.loadSliced(w, base, ctx.quant.trunk, .rows, lo, hi, &views, ctx.gpa, ctx.s)) |b| {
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
    }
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
        const full = try hy4_stq.decodeDenseWithEye(ctx.s, b, ctx.decode_eye.*.?);
        defer api.free(full);
        const sl = try keepStq(ctx, try owned_weights.sliceOwned(full, 0, lo, hi, ctx.s));
        ctx.stq_decoded_bytes.* += api.size(sl) * api.itemsize(sl);
        trunk_stq.drop(w, base);
        return sl;
    }
    var wb: [168]u8 = undefined;
    const wname = try std.fmt.bufPrint(&wb, "{s}.weight", .{base});
    const full = try getByName(w, wname);
    const sl = try keepStq(ctx, try owned_weights.sliceOwned(full, 0, lo, hi, ctx.s));
    w.drop(wname);
    return sl;
}

pub fn denseOfByName(ctx: LoadCtx, w: *model_weights.Weights, base: []const u8) !Arr {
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
    return getByName(w, try std.fmt.bufPrint(&wb, "{s}.weight", .{base}));
}

/// `<base>` as a dense weight: its trellis bank decoded once to BF16 (a weight the forward slices), or as stored.
/// The bank is dropped from `w` once decoded: the load holds the decoded rows alone (`hy4_load.residentLoadBytes`
/// bills them in the bank's place).
pub fn denseOf(ctx: LoadCtx, w: *model_weights.Weights, comptime fmt: []const u8, args: anytype) !Arr {
    var buf: [160]u8 = undefined;
    return denseOfByName(ctx, w, try std.fmt.bufPrint(&buf, fmt, args));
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
    const qk_dim: usize = c.qkDim();
    const kv_b_head: usize = c.nope_dim + c.v_dim;
    const v_dim: usize = c.v_dim;
    const local_heads: u32 = if (ctx.tp_shard) |sh| sh.localHeads(sparse) else c.heads(l);
    var layer: Layer = .{
        .attn = .{
            .q_a = try lin(ctx, w, p ++ "q_a_proj", .{l}),
            .q_a_norm = try get(w, p ++ "q_a_layernorm.weight", .{l}),
            .q_b = if (ctx.tp_shard) |sh|
                try linSliced(ctx, w, .rows, sh.headsLo(sparse) * qk_dim, sh.headsHi(sparse) * qk_dim, p ++ "q_b_proj", .{l})
            else
                try lin(ctx, w, p ++ "q_b_proj", .{l}),
            .kv_a = try lin(ctx, w, p ++ "kv_a_proj_with_mqa", .{l}),
            .kv_a_norm = try get(w, p ++ "kv_a_layernorm.weight", .{l}),
            .kv_b = if (ctx.tp_shard) |sh|
                try denseOfSlicedRows(ctx, w, sh.headsLo(sparse) * kv_b_head, sh.headsHi(sparse) * kv_b_head, p ++ "kv_b_proj", .{l})
            else
                try denseOf(ctx, w, p ++ "kv_b_proj", .{l}),
            .gate = if (ctx.tp_shard) |sh|
                try linSliced(ctx, w, .rows, sh.headsLo(sparse) * v_dim, sh.headsHi(sparse) * v_dim, p ++ "linear_gate", .{l})
            else
                try lin(ctx, w, p ++ "linear_gate", .{l}),
            .o = if (ctx.tp_shard) |sh|
                try linSliced(ctx, w, .cols, sh.headsLo(sparse) * v_dim, sh.headsHi(sparse) * v_dim, p ++ "o_proj", .{l})
            else
                try lin(ctx, w, p ++ "o_proj", .{l}),
            .post_norm = try get(w, p ++ "post_proj_norm.weight", .{l}),
            .sinks = if (ctx.tp_shard) |sh|
                try slice1d(ctx, w, sh.headsLo(sparse), sh.headsHi(sparse), p ++ "learnable_sink_param", .{l})
            else
                try get(w, p ++ "learnable_sink_param", .{l}),
        },
        .geometry = .{
            .heads = @intCast(local_heads),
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
        .sw = if (ctx.tp_shard) |sh| .{
            .gate = try linSliced(ctx, w, .rows, @as(usize, sh.dense_grain_lo) * 128, @as(usize, sh.dense_grain_hi) * 128, mp ++ "gate_proj", .{l}),
            .up = try linSliced(ctx, w, .rows, @as(usize, sh.dense_grain_lo) * 128, @as(usize, sh.dense_grain_hi) * 128, mp ++ "up_proj", .{l}),
            .down = try linSliced(ctx, w, .cols, @as(usize, sh.dense_grain_lo) * 128, @as(usize, sh.dense_grain_hi) * 128, mp ++ "down_proj", .{l}),
        } else .{
            .gate = try lin(ctx, w, mp ++ "gate_proj", .{l}),
            .up = try lin(ctx, w, mp ++ "up_proj", .{l}),
            .down = try lin(ctx, w, mp ++ "down_proj", .{l}),
        },
        .post_norm = try get(w, mp ++ "post_fc2_norm.weight", .{l}),
    } } else .{
        .moe = .{
            .router = .{ .weight = try get(w, mp ++ "gate.weight", .{l}), .bias = try get(w, mp ++ "gate.e_score_correction_bias", .{l}) },
            .gate_up = if (ctx.streamed or ctx.quant.expert != null) none else if (ctx.tp_shard) |sh|
                try sliceAxis0(ctx, w, sh.expert_lo, sh.expert_hi, mp ++ "experts.gate_up_proj", .{l})
            else
                try get(w, mp ++ "experts.gate_up_proj", .{l}),
            .down = if (ctx.streamed or ctx.quant.expert != null) none else if (ctx.tp_shard) |sh|
                try sliceAxis0(ctx, w, sh.expert_lo, sh.expert_hi, mp ++ "experts.down_proj", .{l})
            else
                try get(w, mp ++ "experts.down_proj", .{l}),
            .lat_down = try lin(ctx, w, mp ++ "routed_expert_down_proj", .{l}),
            .lat_up = try lin(ctx, w, mp ++ "routed_expert_up_proj", .{l}),
            .shared = if (ctx.tp_shard) |sh| .{
                .gate = try linSliced(ctx, w, .rows, @as(usize, sh.moe_grain_lo) * 128, @as(usize, sh.moe_grain_hi) * 128, mp ++ "shared_experts.gate_proj", .{l}),
                .up = try linSliced(ctx, w, .rows, @as(usize, sh.moe_grain_lo) * 128, @as(usize, sh.moe_grain_hi) * 128, mp ++ "shared_experts.up_proj", .{l}),
                .down = try linSliced(ctx, w, .cols, @as(usize, sh.moe_grain_lo) * 128, @as(usize, sh.moe_grain_hi) * 128, mp ++ "shared_experts.down_proj", .{l}),
            } else .{
                .gate = try lin(ctx, w, mp ++ "shared_experts.gate_proj", .{l}),
                .up = try lin(ctx, w, mp ++ "shared_experts.up_proj", .{l}),
                .down = try lin(ctx, w, mp ++ "shared_experts.down_proj", .{l}),
            },
            .combine = try get(w, mp ++ "combine_output_norm.weight", .{l}),
        },
    };
    if (l >= c.dense_layers and ctx.quant.expert != null and !ctx.streamed) {
        const exp_range: ?owned_weights.ExpertRange = if (ctx.tp_shard) |sh| .{ .lo = sh.expert_lo, .hi = sh.expert_hi } else null;
        const expected_experts: u32 = if (ctx.tp_shard) |sh| sh.localExperts() else c.experts;
        var rb = try hy4_stq.loadExpertsRange(w, l, ctx.s, ctx.gpa, exp_range) orelse {
            std.log.err("hy_v4_flash: the pack stamps expert_quant and layer {d} has no expert group", .{l});
            return error.Hy4ExpertLayout;
        };
        errdefer rb.deinit();
        try hy4_stq.validateExpertCount(l, rb.experts, expected_experts);
        ctx.stq_experts[l] = rb;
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
    const geo = e.toGeometry(c_max + 1);
    const explicit_primes = e.explicitPrimes();
    const pad_comp = if (e.pad_id < ctx.token_map.*.len) ctx.token_map.*[e.pad_id] else e.pad_id;
    ctx.hash.* = try engram_mod.Hash.initWithPrimes(geo, pad_comp, &explicit_primes);
    ctx.engram_store.* = try ctx.gpa.alloc(EngramW, e.n);
    for (ctx.engram_store.*) |*store| {
        store.disk = null;
        store.tensors.value_w = none;
    }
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
                try engram_mod.Table.openAutoFromCatalog(ctx.gpa, cat, table_name, e.rows[i], e.head_dim)
            else
                try engram_mod.Table.openAuto(ctx.gpa, from, table_name, e.rows[i], e.head_dim);
            try e.checkEncoding(store.disk.?.encoding());
            if (ctx.engram_pool.* == null) ctx.engram_pool.* = engram_mod.ReadPool.create(ctx.gpa) catch null;
            store.disk.?.pool = ctx.engram_pool.*;
            const cache_rows = @min(cap_rows, e.rows[i]);
            if (engram_mod.RowCache.bytesFor(cache_rows, store.disk.?.w_row, store.disk.?.sdim) > 0) {
                store.disk.?.cache = engram_mod.RowCache.create(ctx.gpa, cache_rows, store.disk.?.w_row, store.disk.?.sdim) catch null;
                if (store.disk.?.cache) |rc| cache_bytes += engram_mod.RowCache.bytesFor(rc.keys.len, rc.wl, rc.sl);
            }
        } else if (e.encoding_declared) {
            // Resident lookup gathers dense rows directly, without the disk decoder.
            if (api.dtype(store.table) != .bfloat16) return error.Hy4EngramEncodingMismatch;
            try e.checkEncoding(.bf16);
        }
        store.tensors = .{
            .head_norms = store.norms[0..cols],
            .key_w = store.streams[0][0..n],
            .key_b = store.streams[1][0..n],
            .norm_key = store.streams[2][0..n],
            .norm_query = store.streams[3][0..n],
            .scales = store.streams[4][0..n],
            .value_w = none,
            .value_b = try get(w, p ++ "value_proj.bias", .{layer}),
            .gamma = try get(w, p ++ "unified_pre_gamma", .{layer}),
        };
        // The static ledger measures the retained pool stack alongside the original mapped weights.
        store.tensors.value_w = try fwd.packEngram(try get(w, p ++ "value_proj.weight", .{layer}), store.tensors.key_w);
        ctx.layers[layer].engram = store;
    }
    var label: [96]u8 = undefined;
    @import("../log.zig").info("[engram] {d} table(s): total={d:.2} GB RAM, row_cache={s}, config={s}, tune via --engram-cache-rows or WebUI Advanced\n", .{
        e.n, @as(f64, @floatFromInt(cache_bytes)) / 1e9, @import("../engram_store_types.zig").cacheLabel(&label, cap_rows, cache_bytes), @tagName(ctx.engram_source),
    });
    if (ctx.engram_host_bytes) |out| out.* = cache_bytes;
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
    for (engram_store.*) |*e| api.free(e.tensors.value_w);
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
    const expert_stream = @import("../expert_stream_types.zig");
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
    @import("../expert_stream_types.zig").freePrefetchBiases(gpa, router_bias_host);
}

fn disownStq(owned: *std.ArrayList(Arr), a: Arr) void {
    for (owned.items, 0..) |held, i| if (held.ctx == a.ctx) {
        api.free(owned.swapRemove(i));
        return;
    };
}

/// Stacks two one-bank STQ linears `(a, b)` sharing input width, rate, and codebook into an owned
/// `trellis.trunk.Shared` bank (`owned_weights.stack` into `MappedRegion`s when `>= importFloor`,
/// falling back to GPU concat only for small scale vectors), replaces `a.stq`/`b.stq` with slices
/// of the stacked bank in `stq_owned`, and drops both source banks from `w` (`trunk_stq.drop`) so
/// transient source pages unmap immediately with zero duplication.
pub fn fuseStqPair(
    gpa: std.mem.Allocator,
    s: api.Stream,
    stq_owned: *std.ArrayList(Arr),
    w: *model_weights.Weights,
    a: *fwd.Lin,
    b: *fwd.Lin,
    base_a: []const u8,
    base_b: []const u8,
    min_rows_cap: c_int,
) !?trellis.trunk.Shared {
    if (!api.streamIsGpu(s)) return null;
    const ga = a.stq orelse return null;
    const ub = b.stq orelse return null;
    if (!std.meta.eql(ga.dec, ub.dec)) return null;
    if (trellis.project_rows.rowsMax(.{ .exact = true, .wide = true }) < min_rows_cap) return null;
    if (!trellis.trunk.isStq(ga.w) or !trellis.trunk.isStq(ub.w)) return null;
    const t0_sh = api.getShape(ga.w);
    const t1_sh = api.getShape(ub.w);
    if (t0_sh.len != 4 or t1_sh.len != 4) return null;
    const t0: [4]c_int = t0_sh[0..4].*;
    const t1: [4]c_int = t1_sh[0..4].*;
    if (t0[0] != 1 or t1[0] != 1 or t1[1] != t0[1] or t1[3] != t0[3]) return null;
    if (@rem(t0[2] * 16, 128) != 0 or @rem(t1[2] * 16, 128) != 0) return null;

    const cols = [trellis.linear.SHARED_MAX + 1]c_int{ 0, t0[2] * 16, (t0[2] + t1[2]) * 16, 0, 0 };
    const bounds = [3]c_int{ cols[1], cols[2], cols[2] };
    const parts = [3][2]Arr{
        .{ ga.w, ub.w },
        .{ ga.suh, ub.suh },
        .{ ga.svh, ub.svh },
    };
    const kinds = [3]owned_weights.StackKind{ .trellis, .rows, .cols };
    const axes = [3]c_int{ 2, 0, 1 };

    const wide = api.engine.widePhase();
    defer wide.end();

    var cat: [3]Arr = @splat(none);
    var made: usize = 0;
    errdefer for (cat[0..made]) |arr| api.free(arr);
    for (0..3) |k| {
        if (try owned_weights.stack(&parts[k], kinds[k])) |stacked| {
            cat[k] = stacked;
            made += 1;
            continue;
        }
        cat[k] = try api.concat(&parts[k], axes[k]);
        made += 1;
        try api.eval(cat[k]);
    }

    const geo = try trellis.linear.Geo.get(cat[0], bounds, .{ .exact = true });
    var views: [2]trellis.trunk.Triple = undefined;
    var viewed: usize = 0;
    errdefer for (views[0..viewed]) |v| for ([_]Arr{ v.w, v.s, v.b }) |arr| if (arr.ctx != null) api.free(arr);
    const in = t0[1] * 16;
    for (0..2) |i| {
        const c0 = cols[i];
        const c1 = cols[i + 1];
        views[i] = .{ .w = none, .s = none, .b = none };
        viewed += 1;
        views[i].w = try api.slice(cat[0], &.{ 0, 0, @divExact(c0, 16), 0 }, &.{ 1, t0[1], @divExact(c1, 16), t0[3] }, &.{ 1, 1, 1, 1 });
        views[i].s = try api.slice(cat[1], &.{ @intCast(i), 0 }, &.{ @intCast(i + 1), in }, &.{ 1, 1 });
        views[i].b = try api.slice(cat[2], &.{ 0, c0 }, &.{ 1, c1 }, &.{ 1, 1 });
    }

    try stq_owned.ensureUnusedCapacity(gpa, 9);
    for ([_]Arr{ ga.w, ga.suh, ga.svh, ub.w, ub.suh, ub.svh }) |old| disownStq(stq_owned, old);
    stq_owned.appendSliceAssumeCapacity(&.{ views[0].w, views[0].s, views[0].b, views[1].w, views[1].s, views[1].b });
    stq_owned.appendSliceAssumeCapacity(&cat);
    a.stq = .{ .w = views[0].w, .suh = views[0].s, .svh = views[0].b, .dec = ga.dec };
    b.stq = .{ .w = views[1].w, .suh = views[1].s, .svh = views[1].b, .dec = ub.dec };
    trunk_stq.drop(w, base_a);
    trunk_stq.drop(w, base_b);
    return .{
        .p = .{ .trellis = cat[0], .suh = cat[1], .svh = cat[2] },
        .cols = cols,
        .count = 2,
        .geo = geo,
    };
}
