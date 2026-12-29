// Weight loading, safetensors reading, tensor memory mapping, and shard index filtering extracted from model.zig.

const std = @import("std");
const runtime_cells = @import("runtime_cells.zig");
const mlx = @import("tensor.zig");
const core = @import("tensor/core.zig");
const log = @import("log.zig");
const wired_pin = @import("wired_pin.zig");
const timeline = @import("timeline_trace.zig");
const load_clock = @import("load_clock.zig");
const expert_quant = @import("expert_quant.zig");
const expert_io = @import("expert_io_types.zig");
const pack_revision_mod = @import("pack_stamp.zig");
const safetensors = @import("safetensors.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const arch_config = @import("arch/config.zig");
const arch_vtable = @import("arch/vtable.zig");
const model = @import("model.zig");
const unit_split = @import("unit_split.zig");
const trunk_kld_call = @import("trunk_kld_call.zig");
const trunk_kld_abi = @import("trunk_kld_abi.zig");
const ModelConfig = model.ModelConfig;

/// Holds all loaded weights as mlx arrays, keyed by name.
const model_weights_types = @import("model_weights_types.zig");
pub const WeightsOpaque = model_weights_types.WeightsOpaque;

pub const Weights = struct {
    pub inline fn toOpaque(self: *Weights) *WeightsOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaque(p: *WeightsOpaque) *Weights {
        return @ptrCast(@alignCast(p));
    }
    map: std.StringHashMap(mlx.mlx_array),
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) Weights {
        return .{
            .map = std.StringHashMap(mlx.mlx_array).init(allocator),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Weights) void {
        if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsDeinit(self);
        return self.deinitImpl();
    }

    pub fn deinitImpl(self: *Weights) void {
        var it = self.map.iterator();
        while (it.next()) |entry| {
            _ = mlx.mlx_array_free(entry.value_ptr.*);
            self.allocator.free(entry.key_ptr.*);
        }
        self.map.deinit();
    }

    pub fn get(self: *const Weights, name: []const u8) ?mlx.mlx_array {
        return self.map.get(name);
    }

    /// Remove lazy tensors before the transformer binds or evaluates them.
    pub fn dropPrefix(self: *Weights, prefix: []const u8) !void {
        var keys: std.ArrayList([]const u8) = .empty;
        defer keys.deinit(self.allocator);
        var it = self.map.keyIterator();
        while (it.next()) |key| if (std.mem.startsWith(u8, key.*, prefix)) {
            try keys.append(self.allocator, key.*);
        };
        for (keys.items) |key| {
            const removed = self.map.fetchRemove(key).?;
            _ = mlx.mlx_array_free(removed.value);
            self.allocator.free(removed.key);
        }
    }

    /// Frees `name`'s key and array and removes it from the map; no-op when absent.
    pub fn drop(self: *Weights, name: []const u8) void {
        const removed = self.map.fetchRemove(name) orelse return;
        _ = mlx.mlx_array_free(removed.value);
        self.allocator.free(removed.key);
    }

    /// Takes `name` out of the map: the caller owns the array, or null when it is absent.
    pub fn take(self: *Weights, name: []const u8) ?mlx.mlx_array {
        const removed = self.map.fetchRemove(name) orelse return null;
        self.allocator.free(removed.key);
        return removed.value;
    }

    /// Moves every entry for which `keep_fn(ctx, key)` is true into a newly allocated `Weights` map owned by
    /// the caller, leaving all other entries intact in `self` without freeing moved keys or arrays.
    pub fn takeFiltered(
        self: *Weights,
        allocator: std.mem.Allocator,
        ctx: *const anyopaque,
        keep_fn: *const fn (*const anyopaque, []const u8) bool,
    ) !*Weights {
        const own = try allocator.create(Weights);
        own.* = Weights.init(allocator);
        errdefer {
            // On allocation failure before entries are removed from `self`, only release the map storage
            // so `self` keeps ownership of every key and array.
            own.map.deinit();
            allocator.destroy(own);
        }
        try own.map.ensureTotalCapacity(self.map.count());
        var it = self.map.iterator();
        while (it.next()) |e| {
            if (!keep_fn(ctx, e.key_ptr.*)) continue;
            own.map.putAssumeCapacity(e.key_ptr.*, e.value_ptr.*);
        }
        var moved = own.map.iterator();
        while (moved.next()) |e| _ = self.map.remove(e.key_ptr.*);
        return own;
    }

    pub fn count(self: *const Weights) u32 {
        return @intCast(self.map.count());
    }
};

/// The generic nestings a text trunk ships under: flat, mlx-community's
/// re-nest, and the VL original. `model.parseConfigFromJson`
/// picks from config KEYS; this probe corrects it from the checkpoint.
const FLAT_PREFIX = "model";
const NESTED_PREFIX = "language_model.model";
const VL_NESTED_PREFIX = "model.language_model";

fn hasWeightsUnder(weights: *const Weights, prefix: []const u8) bool {
    var it = weights.map.keyIterator();
    while (it.next()) |k| {
        const key = k.*;
        if (key.len > prefix.len and key[prefix.len] == '.' and std.mem.startsWith(u8, key, prefix)) return true;
    }
    return false;
}

/// Re-point `config.weight_prefix` at the nesting the CHECKPOINT actually uses.
///
/// Which of the two a converter emits is not reliably declared in config.json,
/// so `model.parseConfigFromJson` guesses from `text_config` presence — wrong for any
/// checkpoint that nests without declaring one (an EMPTY `vision_config`,
/// every weight under `language_model.model.*`; the guess picked `model` and
/// the load died on `MISSING WEIGHT: model.embed_tokens.weight`). The class has now shipped in
/// both directions, so the weights get the last word.
///
/// Conservative by construction: only the generic spellings participate
/// (never an arch with its own — `backbone`, `model.llm`, `""`), and a swap
/// happens only when the configured one holds NOTHING, so every checkpoint
/// that already loaded binds byte-identically. Scan order puts the most
/// specific spelling first: a `model.language_model.*` checkpoint also
/// satisfies the bare "model" probe.
pub fn resolveWeightPrefix(config: *ModelConfig, weights: *const Weights) void {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsResolvePrefix(config, weights);
    return resolveWeightPrefixImpl(config, weights);
}

pub fn resolveWeightPrefixImpl(config: *ModelConfig, weights: *const Weights) void {
    const candidates = [_][]const u8{ NESTED_PREFIX, VL_NESTED_PREFIX, FLAT_PREFIX };
    var known = false;
    for (candidates) |p| {
        if (std.mem.eql(u8, config.weight_prefix, p)) known = true;
    }
    if (!known) return;

    if (hasWeightsUnder(weights, config.weight_prefix)) return;
    for (candidates) |p| {
        if (std.mem.eql(u8, config.weight_prefix, p)) continue;
        if (!hasWeightsUnder(weights, p)) continue;
        log.info("weight prefix: config implies \"{s}\", checkpoint uses \"{s}\" — using the checkpoint's\n", .{ config.weight_prefix, p });
        config.weight_prefix = p;
        return;
    }
}

fn archFusedStreamKey(buf: []u8, key: []const u8) ?[]const u8 {
    for (arch_vtable.all()) |vt| {
        if (vt.billing.load_fused_stream_key) |f| return f(buf, key);
    }
    return key;
}

fn archFusedStreamFoldsNorm(key: []const u8) bool {
    for (arch_vtable.all()) |vt| {
        if (vt.billing.load_fused_stream_folds_norm) |f| return f(key);
    }
    return false;
}

fn archLoadWeights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, cfg: *const ModelConfig, load_vision: bool) !?Weights {
    const tag = arch_config.tagOf(cfg) orelse return null;
    const f = arch_vtable.get(tag).runtime.load_weights orelse return null;
    var out: Weights = undefined;
    if (try f(io, allocator, model_dir, cfg, load_vision, out.toOpaque()).unwrap()) return out;
    return null;
}

fn archIndividualExpertWeights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, vision: bool) !?Weights {
    for (arch_vtable.all()) |vt| {
        if (vt.runtime.load_individual_expert_weights) |f| {
            var out: Weights = undefined;
            if (try f(io, allocator, model_dir, vision, out.toOpaque()).unwrap()) return out;
            return null;
        }
    }
    return null;
}

const arch_cooler = @import("arch/cooler.zig");

pub fn streamingWeightKey(layout: expert_quant.Layout, buf: []u8, key: []const u8) ?[]const u8 {
    if (expert_quant.isRoutedExpertKey(layout, key)) return null;
    if (std.mem.indexOf(u8, key, ".ple.ple_embedding.ngram_embedding.shard_") != null) return null;
    if (layout == .mxfp4_split or layout == .mxfp4_individual) {
        if (std.mem.startsWith(u8, key, "mtp.") or std.mem.startsWith(u8, key, "model.mtp.")) return null;
        return key;
    }
    if (layout == .quantized_split or layout == .trellis_k4) return key;
    return archFusedStreamKey(buf, key);
}

fn foldDeltaNorm(value: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const one_f32 = try mlx.newFloat(1.0);
    defer _ = mlx.mlx_array_free(one_f32);
    var one = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one);
    try mlx.check(mlx.mlx_astype(&one, one_f32, mlx.mlx_array_dtype(value), s));
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_add(&result, value, one, s));
    return result;
}

pub fn fusedConvShape(shape: []const c_int) !void {
    if (shape.len != 3 or shape[1] != 1) return error.InvalidFusedConvShape;
}

fn transposeFusedConv(value: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    try fusedConvShape(mlx.getShape(value));
    const axes = [_]c_int{ 0, 2, 1 };
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_transpose_axes(&view, value, &axes, 3, s));
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_contiguous(&result, view, false, s));
    return result;
}

fn dtypeElemBytes(dtype: mlx.mlx_dtype) ?usize {
    return switch (dtype) {
        .bfloat16, .float16 => 2,
        .float32 => 4,
        else => null,
    };
}

pub fn splitFusedGateUpDirect(src_bytes: []const u8, shape: []const c_int, dtype: mlx.mlx_dtype, min_half_bytes: usize) !?[2]mlx.mlx_array {
    if (shape.len != 3 or shape[1] <= 0 or @mod(shape[1], 2) != 0) return error.BadPackedGateUpShape;
    const elem_bytes = dtypeElemBytes(dtype) orelse return null;
    if (shape[0] <= 0 or shape[2] <= 0) return null;
    const e: usize = @intCast(shape[0]);
    const half: usize = @intCast(@divExact(shape[1], 2));
    const d: usize = @intCast(shape[2]);
    const half_row = std.math.mul(usize, half, d) catch return null;
    const half_row_bytes = std.math.mul(usize, half_row, elem_bytes) catch return null;
    const full_row_bytes = std.math.mul(usize, half_row_bytes, 2) catch return null;
    const half_bytes = std.math.mul(usize, e, half_row_bytes) catch return null;
    const full_bytes = std.math.mul(usize, e, full_row_bytes) catch return null;
    if (half_bytes == 0 or src_bytes.len != full_bytes or half_bytes < min_half_bytes) return null;

    var gate_reg: ?*MappedRegion = try ownedRegion(half_bytes);
    errdefer if (gate_reg) |r| destroyRegion(r);
    var up_reg: ?*MappedRegion = try ownedRegion(half_bytes);
    errdefer if (up_reg) |r| destroyRegion(r);

    const gate_dst = gate_reg.?.ptr[0..half_bytes];
    const up_dst = up_reg.?.ptr[0..half_bytes];
    for (0..e) |ei| {
        const src_off = ei * full_row_bytes;
        const dst_off = ei * half_row_bytes;
        @memcpy(gate_dst[dst_off .. dst_off + half_row_bytes], src_bytes[src_off .. src_off + half_row_bytes]);
        @memcpy(up_dst[dst_off .. dst_off + half_row_bytes], src_bytes[src_off + half_row_bytes .. src_off + full_row_bytes]);
    }

    const half_shape = [_]c_int{ shape[0], @intCast(half), shape[2] };
    const gate_r = gate_reg.?;
    gate_reg = null;
    const gate_wrapped = try wrapRegion(gate_r, &half_shape, dtype);
    errdefer _ = mlx.mlx_array_free(gate_wrapped.array);
    const up_r = up_reg.?;
    up_reg = null;
    const up_wrapped = try wrapRegion(up_r, &half_shape, dtype);
    return .{ gate_wrapped.array, up_wrapped.array };
}

fn putSplitGateUp(allocator: std.mem.Allocator, weights: *Weights, key_str: []const u8, pair_in: [2]mlx.mlx_array) !void {
    var pair = pair_in;
    errdefer {
        if (pair[0].ctx != null) _ = mlx.mlx_array_free(pair[0]);
        if (pair[1].ctx != null) _ = mlx.mlx_array_free(pair[1]);
    }
    var gate_key_buf: [512]u8 = undefined;
    var up_key_buf: [512]u8 = undefined;
    const prefix_len = key_str.len - "experts.gate_up_proj".len;
    const gate_key = std.fmt.bufPrint(&gate_key_buf, "{s}switch_mlp.gate_proj.weight", .{key_str[0..prefix_len]}) catch return error.NameTooLong;
    const up_key = std.fmt.bufPrint(&up_key_buf, "{s}switch_mlp.up_proj.weight", .{key_str[0..prefix_len]}) catch return error.NameTooLong;
    try putLoadedWeight(allocator, weights, gate_key, pair[0]);
    pair[0] = .{ .ctx = null };
    try putLoadedWeight(allocator, weights, up_key, pair[1]);
    pair[1] = .{ .ctx = null };
}

fn tryInstallDirectSplitGateUp(
    allocator: std.mem.Allocator,
    weights: *Weights,
    key_str: []const u8,
    src_bytes: []const u8,
    shape: []const c_int,
    dtype: mlx.mlx_dtype,
) !bool {
    // On Cooler, keep tiny split banks (< large_threshold) in the pool so `ownBuiltWeights` packs them into
    // one shared slab; split big banks (>= large_threshold, e.g. 537 MiB/layer) directly into dedicated owned
    // regions so peak RAM never spikes by all layers' gate_up_proj at once.
    const min_half_bytes = if (mlx.engine.ownWeights()) WeightArena.large_threshold else importFloor(false);
    const pair = (try splitFusedGateUpDirect(src_bytes, shape, dtype, min_half_bytes)) orelse return false;
    try putSplitGateUp(allocator, weights, key_str, pair);
    return true;
}

fn splitFusedGateUp(value: mlx.mlx_array, s: mlx.mlx_stream) ![2]mlx.mlx_array {
    const shape = mlx.getShape(value);
    if (shape.len != 3 or shape[1] <= 0 or @mod(shape[1], 2) != 0) return error.BadPackedGateUpShape;
    const half = @divExact(shape[1], 2);
    const strides = [_]c_int{ 1, 1, 1 };
    var result = [2]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer {
        for (result) |arr| _ = mlx.mlx_array_free(arr);
    }
    for (0..2) |i| {
        const start = [_]c_int{ 0, @intCast(i * @as(usize, @intCast(half))), 0 };
        const stop = [_]c_int{ shape[0], @intCast((i + 1) * @as(usize, @intCast(half))), shape[2] };
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, value, &start, 3, &stop, 3, &strides, 3, s));
        try mlx.check(mlx.mlx_contiguous(&result[i], view, false, s));
    }
    return result;
}

pub const StreamingLoad = struct { layout: expert_quant.Layout, keep_mtp: bool = false };

/// The resident key a streamed load keeps, or null. A kept MTP head loads its own routed
/// experts: the stream engine serves only the trunk's MoE layers.
pub fn streamedResidentKey(load: StreamingLoad, buf: []u8, key: []const u8) ?[]const u8 {
    if (load.keep_mtp and std.mem.startsWith(u8, key, "language_model.mtp.") and expert_quant.isRoutedExpertKey(load.layout, key)) return key;
    return streamingWeightKey(load.layout, buf, key);
}

pub const ResidentSplit = model_weights_types.ResidentSplit;

/// Resident Sushi EXL3 packs have a measured load envelope and exact component bills.
pub fn usesSushiQuantMemoryBill(config: *const ModelConfig) bool {
    return config.expert_layout == .trellis_k4 and !config.expert_streaming and
        config.fact("sushi_quant_memory_bill");
}

/// The quantization group a built arch's vision tower requantizes this matrix to at load; null keeps its stored bytes.
pub fn towerQuantGroupAtLoad(key: []const u8, bf16: bool, dims: []const u64) ?u32 {
    for (arch_vtable.all()) |vt| {
        if (vt.media.quant_group_at_load) |f| if (f(key, bf16, dims)) |g| return g;
    }
    return null;
}

/// Declarative role of a checkpoint tensor key for generic/index-driven loaders and byte bills.
pub const WeightRole = enum {
    trunk,
    vision,
    mtp,
    skipped,
};

pub const ClassifiedKey = struct {
    role: WeightRole,
    canonical: []const u8 = "",
};

fn isNativeFusedExpertKey(key: []const u8) bool {
    return (std.mem.startsWith(u8, key, "model.language_model.layers.") or std.mem.startsWith(u8, key, "mtp.layers.")) and
        std.mem.endsWith(u8, key, ".mlp.experts.gate_up_proj");
}

fn catalogIsNativeFusedBf16(catalog: *const CheckpointCatalog) bool {
    for (catalog.tensors) |*entry| {
        if (isNativeFusedExpertKey(entry.name)) return true;
    }
    return false;
}

/// Single declarative classifier driving both byte accounting (`indexedResidentSplitFromCatalog`)
/// and weight loading (`loadWeightsFromCatalogMode`, `loadSafetensorsFile`).
fn classifyWeightKeyMode(
    key_raw: []const u8,
    key_buf: []u8,
    streaming: ?StreamingLoad,
    native_fused: bool,
) ClassifiedKey {
    if (std.mem.eql(u8, key_raw, "__metadata__")) return .{ .role = .skipped };
    if (std.mem.indexOf(u8, key_raw, ".ple.ple_embedding.ngram_embedding.shard_") != null) return .{ .role = .skipped };
    const canonical = if (streaming) |load|
        streamedResidentKey(load, key_buf, key_raw) orelse return .{ .role = .skipped }
    else if (native_fused)
        archFusedStreamKey(key_buf, key_raw) orelse return .{ .role = .skipped }
    else
        key_raw;
    if (std.mem.startsWith(u8, canonical, "language_model.mtp.")) return .{ .role = .mtp, .canonical = canonical };
    if (!shouldKeepWeightKey(canonical, false)) return .{ .role = .vision, .canonical = canonical };
    return .{ .role = .trunk, .canonical = canonical };
}

/// A pack's resident tensor payloads computed purely in memory from `catalog`.
pub fn residentWeightBytesFromCatalog(catalog: *const CheckpointCatalog, vision: bool, mtp_on: bool, engine: bool) !ResidentSplit {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsResidentWeightBytesFromCatalog(catalog, vision, mtp_on, engine);
    return residentWeightBytesFromCatalogImpl(catalog, vision, mtp_on, engine);
}

pub fn residentWeightBytesFromCatalogImpl(catalog: *const CheckpointCatalog, vision: bool, mtp_on: bool, engine: bool) anyerror!ResidentSplit {
    const split = try indexedResidentSplitFromCatalog(catalog, null, mtp_on, engine);
    return .{ .trunk = split.trunk +| (if (vision) split.vision else 0), .mtp = split.mtp, .stq_head = split.stq_head };
}

/// A pack's resident tensor payloads from its shard headers, with the loader's vision filter and optional native head.
pub fn residentWeightBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, vision: bool, mtp_on: bool, engine: bool) !ResidentSplit {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsResidentWeightBytes(io, allocator, model_dir, vision, mtp_on, engine);
    return residentWeightBytesImpl(io, allocator, model_dir, vision, mtp_on, engine);
}

pub fn residentWeightBytesImpl(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, vision: bool, mtp_on: bool, engine: bool) anyerror!ResidentSplit {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return residentWeightBytesFromCatalog(cat, vision, mtp_on, engine);
    }
    var cat = CheckpointCatalog.open(allocator, io, model_dir) catch |err| blk: {
        if (err == error.SafetensorsTensorOutOfBounds and !mtp_on) {
            break :blk try CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .strict_file_bounds = false });
        }
        return err;
    };
    defer cat.deinit();
    return residentWeightBytesFromCatalog(&cat, vision, mtp_on, engine);
}

/// What a streamed load keeps resident under `config.expert_layout`, computed from `catalog`.
pub fn streamingResidentSplitFromCatalog(io: std.Io, allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig) !ResidentSplit {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsStreamingResidentSplitFromCatalog(io, allocator, catalog, config);
    return streamingResidentSplitFromCatalogImpl(io, allocator, catalog, config);
}

pub fn streamingResidentSplitFromCatalogImpl(io: std.Io, allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig) anyerror!ResidentSplit {
    const scope = catalog.enter();
    defer scope.end();
    if (try arch_config.streamedResidentSplit(io, allocator, catalog.dir_path, config)) |split| return split;
    return indexedResidentSplitFromCatalog(catalog, config.expert_layout, true, true);
}

/// What a streamed load keeps resident under `config.expert_layout`: everything but the routed banks,
/// with the tower apart.
pub fn streamingResidentSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig) !ResidentSplit {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return streamingResidentSplitFromCatalog(io, allocator, cat, config);
    }
    if (try arch_config.streamedResidentSplit(io, allocator, model_dir, config)) |split| return split;
    var cat = try CheckpointCatalog.open(allocator, io, model_dir);
    defer cat.deinit();
    return indexedResidentSplitFromCatalog(&cat, config.expert_layout, true, true);
}

/// `engine`: the load runs on the engine of our own, where a tower's requantized codes are pool tensors of their size
/// class and its other tensors page-rounded mappings. Pure in-memory over `catalog`.
pub fn indexedResidentSplitFromCatalog(catalog: *const CheckpointCatalog, streaming: ?expert_quant.Layout, mtp_on: bool, engine: bool) !ResidentSplit {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsIndexedResidentSplitFromCatalog(catalog, streaming, mtp_on, engine);
    return indexedResidentSplitFromCatalogImpl(catalog, streaming, mtp_on, engine);
}

/// Pure `vision_bf16`-explicit variant of `indexedResidentSplitFromCatalog` (zero process-global reads).
pub fn indexedResidentSplitFromCatalogWithVisionBf16(catalog: *const CheckpointCatalog, streaming: ?expert_quant.Layout, mtp_on: bool, engine: bool, vision_bf16: bool) !ResidentSplit {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsIndexedResidentSplitFromCatalogWithVisionBf16(catalog, streaming, mtp_on, engine, vision_bf16);
    return indexedResidentSplitFromCatalogWithVisionBf16Impl(catalog, streaming, mtp_on, engine, vision_bf16);
}

pub fn indexedResidentSplitFromCatalogImpl(catalog: *const CheckpointCatalog, streaming: ?expert_quant.Layout, mtp_on: bool, engine: bool) anyerror!ResidentSplit {
    return indexedResidentSplitFromCatalogWithVisionBf16Impl(catalog, streaming, mtp_on, engine, @import("vision_common_types.zig").shared().vision_bf16);
}

pub fn indexedResidentSplitFromCatalogWithVisionBf16Impl(catalog: *const CheckpointCatalog, streaming: ?expert_quant.Layout, mtp_on: bool, engine: bool, vision_bf16: bool) anyerror!ResidentSplit {
    if (!catalog.has_index) return error.InvalidSafetensorsIndex;
    if (!catalog.uses_index) return error.NoWeightFiles;
    var total: u64 = 0;
    var mtp: u64 = 0;
    var tower: u64 = 0;
    var stq_head = false;
    var found: usize = 0;
    const stream_mode: ?StreamingLoad = if (streaming) |layout| .{ .layout = layout, .keep_mtp = true } else null;
    const native_fused = streaming == null and catalogIsNativeFusedBf16(catalog);
    for (catalog.tensors) |*entry| {
        if (catalog.get(entry.name) != entry) continue;
        var key_buf: [512]u8 = undefined;
        const classified = classifyWeightKeyMode(entry.name, &key_buf, stream_mode, native_fused);
        if (classified.role == .skipped) continue;
        if (classified.role == .mtp and !mtp_on) continue;
        const shard = catalog.shardOf(entry);
        const entry_end = std.math.add(u64, entry.file_offset, entry.nbytes) catch return error.InvalidSafetensorsHeader;
        if (entry_end > shard.file_size) return error.InvalidSafetensorsHeader;
        var size: u64 = entry.nbytes;
        // A Cooler load reads each tensor into its own page-rounded region (`readTensorArray`, floor 1).
        if (engine) size = expert_io.pageRoundUp(size);
        if (entry.ndim > 0) {
            size += expert_quant.rateGroupMetaBytes(classified.canonical, entry.shape[0]);
        }
        // A tower its arch requantizes at load (`media.quantGroupAtLoad`) is billed as the codes.
        if (classified.role == .vision and !vision_bf16 and entry.ndim == 2) {
            const dims = [2]u64{ entry.shape[0], entry.shape[1] };
            if (towerQuantGroupAtLoad(classified.canonical, entry.wire_dtype == .bf16, &dims)) |group|
                size = @import("vision_common_types.zig").quantizedHeldBytes(dims[0], dims[1], group, engine);
        }
        if (std.mem.eql(u8, classified.canonical, "language_model.lm_head.trellis")) stq_head = true;
        const bucket = switch (classified.role) {
            .mtp => &mtp,
            .vision => &tower,
            .trunk => &total,
            .skipped => unreachable,
        };
        bucket.* = std.math.add(u64, bucket.*, size) catch return error.InvalidSafetensorsHeader;
        found += 1;
    }
    if (found == 0) return error.NoWeightFiles;
    return .{ .trunk = total, .mtp = mtp, .vision = tower, .stq_head = stq_head };
}

/// Load all safetensors files from model_dir.
/// When `load_vision` is true, vision_tower and multi_modal_projector weights are included.
pub fn loadWeights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Weights {
    return loadWeightsOpt(io, allocator, model_dir, false);
}

/// Single-pass config-driven weight loader consuming a pre-opened `CheckpointCatalog`.
pub fn loadWeightsForConfigWithCatalog(
    io: std.Io,
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    config: *const ModelConfig,
    load_vision: bool,
) !Weights {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsLoadForConfigWithCatalog(io, allocator, catalog, config, load_vision);
    return loadWeightsForConfigWithCatalogImpl(io, allocator, catalog, config, load_vision);
}

pub fn loadWeightsForConfigWithCatalogImpl(
    io: std.Io,
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    config: *const ModelConfig,
    load_vision: bool,
) anyerror!Weights {
    try model.archGate(config);
    const cat_scope = catalog.enter();
    defer cat_scope.end();
    if (config.pack_revision) |rev| {
        if (catalog.uses_index or catalog.scanned_subdirs) {
            try pack_revision_mod.verifyCatalog(catalog, rev);
        } else {
            try pack_revision_mod.verify(io, allocator, catalog.dir_path, rev);
        }
    }
    if (config.expert_layout == .trellis_k4) try @import("pack_index.zig").validateTileOrderCatalog(catalog, config, config.expert_tile_order, config.expertGeometry().hidden, config.moe_intermediate_size);
    if (config.expert_layout == .trellis_k4 and !(arch_config.facts(config) orelse arch_config.Facts{}).reads_own_source) try @import("pack_index.zig").validateTrellisCatalog(catalog, allocator, config);
    const load_scope = try arch_cooler.WeightsScope.begin(config);
    defer load_scope.end();
    if (try archLoadWeights(io, allocator, catalog.dir_path, config, load_vision)) |weights| return weights;
    return loadWeightsGenericFromCatalog(io, allocator, catalog, config, load_vision);
}

/// The ONE weight-loader decision. A second construction site is how a
/// subcommand ends up forwarding through a model the server never serves —
/// a MiMo pack read without its source trunk binds the raw FP8 fused QKV.
pub fn loadWeightsForConfig(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    config: *const ModelConfig,
    load_vision: bool,
) !Weights {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsLoadForConfig(io, allocator, model_dir, config, load_vision);
    return loadWeightsForConfigImpl(io, allocator, model_dir, config, load_vision);
}

pub fn loadWeightsForConfigImpl(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    config: *const ModelConfig,
    load_vision: bool,
) anyerror!Weights {
    try model.archGate(config);
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return loadWeightsForConfigWithCatalog(io, allocator, cat, config, load_vision);
    }
    const open_opts: catalog_mod.OpenOptions = .{
        .scan_subdirs = config.pack_revision != null,
        .tolerate_bad_index = config.expert_layout != .trellis_k4,
    };
    var cat = CheckpointCatalog.openWithOptions(allocator, io, model_dir, open_opts) catch |err| blk: {
        // Resident loads with MTP off skip MTP tensors without reading their payload bytes;
        // kept tensors still enforce strict `file_offset + nbytes <= file_size` in `loadWeightsFromCatalogMode`.
        const skips_mtp = !config.expert_streaming and config.fact("skips_mtp_weights_when_off") and config.overrides.mtp == false;
        if (err == error.SafetensorsTensorOutOfBounds and skips_mtp) {
            var relaxed = open_opts;
            relaxed.strict_file_bounds = false;
            break :blk try CheckpointCatalog.openWithOptions(allocator, io, model_dir, relaxed);
        }
        return err;
    };
    defer cat.deinit();
    return loadWeightsForConfigWithCatalog(io, allocator, &cat, config, load_vision);
}

/// The loaders that read a pack's shards by their names, for an arch with no reader of its own.
pub fn loadWeightsGenericFromCatalog(io: std.Io, allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool) !Weights {
    if (config.expert_streaming) return loadWeightsStreamingFromCatalog(io, allocator, catalog, config.expert_layout, load_vision, config.stream_mtp_head);
    const mtp_off = config.fact("skips_mtp_weights_when_off") and config.overrides.mtp == false;
    const native_fused = config.quant_bits == 0 and config.fact("resident_bf16") and catalogIsNativeFusedBf16(catalog);
    return loadWeightsFromCatalogImpl(allocator, catalog, load_vision, null, mtp_off, native_fused);
}

pub fn loadWeightsStreamingFromCatalog(io: std.Io, allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, layout: expert_quant.Layout, vision: bool, keep_mtp: bool) !Weights {
    if (layout == .mxfp4_individual) {
        const cat_scope = catalog.enter();
        defer cat_scope.end();
        return (try archIndividualExpertWeights(io, allocator, catalog.dir_path, vision)) orelse error.ExpertLayoutUnsupported;
    }
    return loadWeightsFromCatalogMode(allocator, catalog, vision, .{ .layout = layout, .keep_mtp = keep_mtp }, false);
}

pub fn loadWeightsStreaming(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, layout: expert_quant.Layout, vision: bool, keep_mtp: bool) !Weights {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return loadWeightsStreamingFromCatalog(io, allocator, cat, layout, vision, keep_mtp);
    }
    if (layout == .mxfp4_individual) return (try archIndividualExpertWeights(io, allocator, model_dir, vision)) orelse error.ExpertLayoutUnsupported;
    var cat = try CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .tolerate_bad_index = true });
    defer cat.deinit();
    return loadWeightsStreamingFromCatalog(io, allocator, &cat, layout, vision, keep_mtp);
}

/// Load ONE safetensors file (absolute path) into a Weights map — for
/// sidecar files that live beside the trunk shards (e.g. a root-level
/// `mtp.safetensors`), where a directory scan would sweep in the trunk.
pub fn loadWeightsSingleFile(allocator: std.mem.Allocator, abs_path: []const u8) !Weights {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_abi.callHashed("weights_loadSingleFile", @TypeOf(loadWeightsSingleFileImpl), .{ allocator, abs_path });
    return loadWeightsSingleFileImpl(allocator, abs_path);
}

pub fn loadWeightsSingleFileImpl(allocator: std.mem.Allocator, abs_path: []const u8) anyerror!Weights {
    var weights = Weights.init(allocator);
    errdefer weights.deinit();

    const s = mlx.engine.stream();

    const pathz = try allocator.dupeSentinel(u8, abs_path, 0);
    defer allocator.free(pathz);
    try loadSafetensorsFile(allocator, &weights, pathz, s, false);

    if (weights.count() == 0) {
        log.err("no usable weights loaded from {s} — corrupt or empty safetensors file?\n", .{abs_path});
        return error.NoWeightFiles;
    }
    return weights;
}

pub fn loadWeightsWithVision(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Weights {
    return loadWeightsOpt(io, allocator, model_dir, true);
}

fn loadWeightsOpt(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, load_vision: bool) !Weights {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return loadWeightsFromCatalogMode(allocator, cat, load_vision, null, false);
    }
    var cat = try CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .tolerate_bad_index = true });
    defer cat.deinit();
    return loadWeightsFromCatalogMode(allocator, &cat, load_vision, null, false);
}

/// Load every `*.safetensors` in an already-open `dir` into a Weights map.
/// `model_dir` is the on-disk path string, used both to build the per-file
/// absolute path and to phrase the error message.
/// Split out of `loadWeightsOpt` so the incomplete-checkpoint guard below is
/// unit-testable against a `tmpDir` (mirrors `model_discovery.discoverModelsInDir`).
pub fn loadWeightsFromOpenDir(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, model_dir: []const u8, load_vision: bool) !Weights {
    var cat = try CheckpointCatalog.openFromDir(allocator, io, dir, model_dir, .{ .tolerate_bad_index = true });
    defer cat.deinit();
    return loadWeightsFromCatalogMode(allocator, &cat, load_vision, null, false);
}

/// `drop_mtp` skips the MTP head's tensors before they are read; a streamed load drops them unless `keep_mtp`.
pub fn loadWeightsFromCatalogMode(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, load_vision: bool, streaming: ?StreamingLoad, drop_mtp: bool) !Weights {
    return loadWeightsFromCatalogImpl(allocator, catalog, load_vision, streaming, drop_mtp, false);
}

fn loadWeightsFromCatalogImpl(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, load_vision: bool, streaming: ?StreamingLoad, drop_mtp: bool, native_fused: bool) !Weights {
    var weights = Weights.init(allocator);
    errdefer weights.deinit();

    // A checkpoint's tensors are reshaped as they load (a norm's +1, a fused conv's axes): on a load whose weights are the
    // engine's own (`arch_cooler.LoadScope`), the engine does it, as it runs every op of that load.
    const s = mlx.engine.stream();

    const file_count: u32 = @intCast(catalog.shards.len);
    const fused_streaming = streaming != null and streaming.?.layout == .bf16_fused;
    const fused_transforms = fused_streaming or native_fused;
    const drops_mtp = drop_mtp or (streaming != null and !streaming.?.keep_mtp);

    const Pending = struct {
        fd_idx: u32,
        key: []u8,
        entry: *const catalog_mod.TensorEntry,
        slot: ?WeightArena.Slot = null,
        region: ?*MappedRegion = null,
        host: ?[]u8 = null,
    };

    var open_fds: std.ArrayList(std.c.fd_t) = .empty;
    defer {
        for (open_fds.items) |fd| _ = std.c.close(fd);
        open_fds.deinit(allocator);
    }
    var pending: std.ArrayList(Pending) = .empty;
    defer {
        for (pending.items) |*p| {
            allocator.free(p.key);
            if (p.region) |r| destroyRegion(r);
            if (p.host) |h| allocator.free(h);
        }
        pending.deinit(allocator);
    }

    for (catalog.shards, 0..) |shard, si| {
        const tensors = catalog.shardTensors(@intCast(si));
        var fd_idx: ?u32 = null;
        for (tensors) |*entry| {
            if (catalog.get(entry.name) != entry) continue;
            var key_buf: [512]u8 = undefined;
            const key_str = loadedKeyMode(entry.name, &key_buf, load_vision, streaming, drops_mtp, native_fused) orelse continue;
            const entry_end = std.math.add(u64, entry.file_offset, entry.nbytes) catch return error.SafetensorsTensorOutOfBounds;
            if (entry_end > shard.file_size) return error.SafetensorsTensorOutOfBounds;
            if (fd_idx == null) {
                log.info("Loading {s}...\n", .{shard.name});
                const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ catalog.dir_path, shard.name }, 0);
                defer allocator.free(path);
                const fd = try expert_io.openHinted(path, .{ .readahead_off = false });
                errdefer _ = std.c.close(fd);
                const next_idx: u32 = @intCast(open_fds.items.len);
                try open_fds.append(allocator, fd);
                fd_idx = next_idx;
            }
            const key_owned = try allocator.dupe(u8, key_str);
            errdefer allocator.free(key_owned);
            try pending.append(allocator, .{ .fd_idx = fd_idx.?, .key = key_owned, .entry = entry });
        }
    }

    // Sort by `(fd_idx, file_offset)` for strictly sequential reads across all shards in parallel.
    std.mem.sortUnstable(Pending, pending.items, {}, struct {
        fn lt(_: void, a: Pending, b: Pending) bool {
            if (a.fd_idx != b.fd_idx) return a.fd_idx < b.fd_idx;
            if (a.entry.file_offset != b.entry.file_offset) return a.entry.file_offset < b.entry.file_offset;
            return std.mem.lessThan(u8, a.key, b.key);
        }
    }.lt);

    const own = mlx.engine.ownWeights();
    const floor = importFloor(own);
    var arena = WeightArena.init(allocator);
    defer arena.deinit();

    var total_bytes: u64 = 0;
    var has_deferred_pins = false;
    for (pending.items) |*p| {
        const nbytes: usize = @intCast(p.entry.nbytes);
        const transient = isTransientLoadedTensor(p.key, p.entry.ndim, p.entry.dtype, fused_transforms) or
            isRequantizedTowerSource(p.key, p.entry.wire_dtype, p.entry.shapeSlice());
        if (nbytes == 0 or nbytes < floor) {
            p.host = try allocator.alloc(u8, @max(nbytes, 1));
        } else if (own and WeightArena.packsSize(nbytes) and !transient and !isStackedAffineProjection(p.key, p.entry.dtype)) {
            p.slot = try arena.reserve(nbytes);
            has_deferred_pins = true;
        } else if (transient) {
            p.region = try ownedRegionUnpinned(nbytes);
        } else {
            p.region = try ownedRegionDeferredPin(nbytes);
            has_deferred_pins = true;
        }
        total_bytes += nbytes;
    }

    try arena.allocateRegionsDeferred();

    var reads: std.ArrayList(expert_io.ReadOp) = .empty;
    defer reads.deinit(allocator);
    try reads.ensureTotalCapacity(allocator, pending.items.len);
    for (pending.items) |*p| {
        const nbytes: usize = @intCast(p.entry.nbytes);
        if (nbytes == 0) continue;
        const dst: []u8 = if (p.slot) |slot|
            arena.sliceBytes(slot, nbytes)
        else if (p.region) |region|
            region.ptr[0..nbytes]
        else
            p.host.?[0..nbytes];
        reads.appendAssumeCapacity(.{ .fd = open_fds.items[p.fd_idx], .offset = p.entry.file_offset, .dst = dst });
    }

    const read_t0 = load_clock.now();
    var io_pool = expert_io.IoPool.init(allocator, expert_io.IoPool.default_workers);
    defer io_pool.deinit();
    try io_pool.readBatch(reads.items);
    load_clock.readDone(read_t0, total_bytes);

    try arena.commitToEngine();

    for (pending.items) |*p| {
        const nbytes: usize = @intCast(p.entry.nbytes);
        var shape_buf: [catalog_mod.MAX_DIMS]c_int = undefined;
        const shape = p.entry.shapeCInt(&shape_buf);
        if (fused_transforms and p.region != null and std.mem.endsWith(u8, p.key, ".mlp.experts.gate_up_proj")) {
            const region = p.region.?;
            if (try tryInstallDirectSplitGateUp(allocator, &weights, p.key, region.ptr[0..nbytes], shape, p.entry.dtype)) {
                p.region = null;
                destroyRegion(region);
                continue;
            }
        }
        const wrapped = if (p.slot) |slot|
            try arena.wrapSlot(slot, nbytes, shape, p.entry.dtype)
        else if (p.region) |region| blk: {
            p.region = null;
            break :blk try wrapFilledRegion(region, nbytes, shape, p.entry.dtype);
        } else blk: {
            const host = p.host.?;
            break :blk try wrapSmallHostBytes(host, nbytes, shape, p.entry.dtype);
        };
        try installLoadedTensor(allocator, &weights, p.key, wrapped.array, s, fused_transforms);
    }

    if (has_deferred_pins) scheduleAsyncPin();

    // Incomplete-checkpoint guard. A dir with config/tokenizer but no (or no
    // usable) *.safetensors is the classic interrupted-download shape: the
    // small files land first, the multi-GB weight shards never finalize. Before
    // this guard the loader returned an empty map and the caller crashed with a
    // misleading `MISSING WEIGHT: <prefix>.embed_tokens.weight` (the first
    // weight looked up) + `unreachable`, pointing at the model arch instead of
    // the download. Fail here with an actionable message, mirroring the
    // tokenizer path's "incomplete download?" hint (see main.zig).
    if (weights.count() == 0) {
        log.err("no usable weights loaded from {s} ({d} *.safetensors file(s) found) — the checkpoint looks like an incomplete download (config/tokenizer present, weight shards missing). Re-download the model (e.g. `sushi pull <model>`) or delete the dir and re-fetch.\n", .{ catalog.dir_path, file_count });
        return error.NoWeightFiles;
    }

    log.info("Loaded {d} weights from {d} file(s)\n", .{ weights.count(), file_count });
    reportF16Narrowing();
    return weights;
}

/// Whether a just-loaded f16 tensor must be narrowed to the engine's bf16
/// activation dtype.
///
/// Two shapes qualify, for the same underlying reason — an f16 value that
/// meets a bf16 activation promotes the RESULT to f32:
///
///   - Quant SIDE tensors (scales/biases), which can be 2-D so they are keyed
///     on the suffix. f16 side tensors force gather_qmm/qmatmul onto a ~4x
///     slower mixed-dtype path (2-bit MoE live, 2026-07-14: 0.70 vs 0.18 ms
///     per 8-expert gather).
///   - ANY 1-D f16 tensor: a per-channel table (norm weight, bias, A_log,
///     dt_bias) that is multiplied or added straight into the residual. Leave
///     one f16 and the residual turns f32 at the first layer and STAYS f32,
///     so every later weight read is upcast — the YaRN-mscale class,
///     one level up. Measured on prism-ml/Ternary-Bonsai-27B-mlx-2bit (the
///     only f16 checkpoint on hand, a GDN hybrid): 27.99 -> 23.88
///     ms/forward, 14.7%, three paired boots with cooldown.
///
/// Plain multi-dimensional WEIGHTS keep their dtype. They are matmul
/// OPERANDS, and MLX selects its kernel off that dtype, so narrowing one is a
/// kernel-selection change rather than a promotion fix — measured as a wash
/// here (23.15 vs 23.47 ms, inside boot-to-boot drift), so the minimal rule
/// is the one that ships.
///
/// The cast node stays lazy, so the load-time batch eval materializes bf16
/// directly. Delta from the 3 dropped mantissa bits: cos 0.99999994 — far
/// below any quant noise floor.
pub fn narrowsLoadedF16(key: []const u8, ndim: usize, dtype: mlx.mlx_dtype) bool {
    if (dtype != .float16) return false;
    if (std.mem.endsWith(u8, key, ".scales") or std.mem.endsWith(u8, key, ".biases")) return true;
    // Trellis bank scales are read as F16 by `trunk_stq.load`; the kernels take no bf16.
    if (std.mem.endsWith(u8, key, ".suh") or std.mem.endsWith(u8, key, ".svh")) return false;
    return ndim == 1;
}

/// Count of 1-D f16 tables narrowed this load — reported once per model so a
/// declined normalization is nameable from the log instead of silently
/// reading as "this checkpoint just isn't f16". Atomic so concurrent/parallel
/// shard loads never race on increments or flush.
pub const state_cell = runtime_cells.model_weights_state_cell;

pub fn narrowed1dCount() usize {
    return state_cell.get().narrowed_1d.load(.acquire);
}

pub fn reportF16Narrowing() void {
    const count = state_cell.get().narrowed_1d.swap(0, .acq_rel);
    if (count == 0) return;
    log.info("[dtype] narrowed {d} 1-D f16 tables to bf16\n", .{count});
}

pub fn loadSafetensorsFile(
    allocator: std.mem.Allocator,
    weights: *Weights,
    path: [*:0]const u8,
    s: mlx.mlx_stream,
    load_vision: bool,
) !void {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_abi.callHashed("weights_loadSafetensorsFile", @TypeOf(loadSafetensorsFileImpl), .{ allocator, weights, path, s, load_vision });
    return loadSafetensorsFileImpl(allocator, weights, path, s, load_vision);
}

pub fn loadSafetensorsFileImpl(
    allocator: std.mem.Allocator,
    weights: *Weights,
    path: [*:0]const u8,
    s: mlx.mlx_stream,
    load_vision: bool,
) anyerror!void {
    var io_pool = expert_io.IoPool.init(allocator, expert_io.IoPool.default_workers);
    defer io_pool.deinit();
    return loadSafetensorsFileMode(allocator, &io_pool, weights, path, s, load_vision, null, false, null);
}

/// STQ trunk projections fused and dropped by `trunk_moe.zig` (`stackProjs` -> `trunk_stq.drop`)
/// and `dsv41_model.zig` (`fuseShared` -> `lc.disown`): kept out of shared `WeightArena` slabs so
/// dropping the individual banks unmaps 100% of their pages instead of pinning dead weights beside
/// permanent tensors.
pub fn isStackedStqProjection(key_str: []const u8) bool {
    if (std.mem.startsWith(u8, key_str, "mtp.") or std.mem.indexOf(u8, key_str, ".mtp.") != null) return false;
    const base = for ([_][]const u8{ ".trellis", ".suh", ".svh" }) |suffix| {
        if (std.mem.endsWith(u8, key_str, suffix)) break key_str[0 .. key_str.len - suffix.len];
    } else return false;
    for ([_][]const u8{
        ".linear_attn.in_proj_qkv",
        ".linear_attn.in_proj_z",
        ".self_attn.q_proj",
        ".self_attn.k_proj",
        ".self_attn.v_proj",
        ".mlp.shared_expert.gate_proj",
        ".mlp.shared_expert.up_proj",
        ".mlp.gate_proj",
        ".mlp.up_proj",
        ".attn.wq_a",
        ".attn.wkv",
    }) |proj| {
        if (std.mem.endsWith(u8, base, proj)) return true;
    }
    return false;
}

/// Affine projections `trunk_moe` stacks into one bank per layer (including Qwen4 MTP layer 0) and drops:
/// each in its own pinned region, so the drop returns its pages while unstacked layers stay wired.
/// Gated by affine wire dtype (`.uint32` packed weights, float `.scales`/`.biases`) so dense BF16 weights
/// and MXFP `.uint8` scales stay packed in `WeightArena`.
pub fn isStackedAffineProjection(key_str: []const u8, dtype: mlx.mlx_dtype) bool {
    const base = if (std.mem.endsWith(u8, key_str, ".weight")) blk: {
        if (dtype != .uint32) return false;
        break :blk key_str[0 .. key_str.len - ".weight".len];
    } else if (std.mem.endsWith(u8, key_str, ".scales")) blk: {
        if (dtype != .bfloat16 and dtype != .float16 and dtype != .float32) return false;
        break :blk key_str[0 .. key_str.len - ".scales".len];
    } else if (std.mem.endsWith(u8, key_str, ".biases")) blk: {
        if (dtype != .bfloat16 and dtype != .float16 and dtype != .float32) return false;
        break :blk key_str[0 .. key_str.len - ".biases".len];
    } else return false;
    for ([_][]const u8{
        ".linear_attn.in_proj_qkv",
        ".linear_attn.in_proj_z",
        ".linear_attn.in_proj_a",
        ".linear_attn.in_proj_b",
        ".self_attn.q_proj",
        ".self_attn.k_proj",
        ".self_attn.v_proj",
        ".self_attn.indexer.index_qk_proj",
    }) |proj| {
        if (std.mem.endsWith(u8, base, proj)) return true;
    }
    return false;
}

/// Only grouped banks are copied into ragged storage. A plain gate_proj stays live.
pub fn isGroupedSwitchSource(key_str: []const u8) bool {
    const marker = ".mlp.switch_mlp.";
    const at = std.mem.indexOf(u8, key_str, marker) orelse return false;
    const name = @import("sushi_trellis").group_layout.Name.parse(key_str[at + marker.len ..]) catch return false;
    return name.grouped;
}

fn isTransientLoadedTensor(key_str: []const u8, ndim: usize, dtype: mlx.mlx_dtype, fused_streaming: bool) bool {
    if (narrowsLoadedF16(key_str, ndim, dtype)) return true;
    if (isStackedStqProjection(key_str)) return true;
    if (isGroupedSwitchSource(key_str)) return true;
    if (!std.mem.startsWith(u8, key_str, "mtp.") and std.mem.indexOf(u8, key_str, ".mtp.") == null and
        (std.mem.endsWith(u8, key_str, ".self_attn.qkv_proj.weight") or
            std.mem.endsWith(u8, key_str, ".self_attn.qkv_proj.scales") or
            std.mem.endsWith(u8, key_str, ".self_attn.qkv_proj.biases")))
        return true;
    if (!fused_streaming) return false;
    if (std.mem.endsWith(u8, key_str, ".mlp.experts.gate_up_proj")) return true;
    if (archFusedStreamFoldsNorm(key_str)) return true;
    if (std.mem.endsWith(u8, key_str, "conv1d.weight") and ndim == 3) return true;
    return false;
}

/// A tower matrix the load requantizes and drops: packed into a shared slab, its bytes would stay held.
pub fn isRequantizedTowerSource(key: []const u8, wire_dtype: safetensors.WireDtype, dims: []const u64) bool {
    if (dims.len != 2 or dims[0] == 0 or dims[1] == 0 or @import("vision_common_types.zig").shared().vision_bf16) return false;
    return towerQuantGroupAtLoad(key, wire_dtype == .bf16, dims) != null;
}

fn isRequantizedTowerHeaderEntry(key: []const u8, entry: *const safetensors.HeaderEntry) bool {
    if (entry.shape.len != 2 or entry.shape[0] <= 0 or entry.shape[1] <= 0) return false;
    const dims = [2]u64{ @intCast(entry.shape[0]), @intCast(entry.shape[1]) };
    return isRequantizedTowerSource(key, entry.wire_dtype, &dims);
}

fn putLoadedWeight(allocator: std.mem.Allocator, weights: *Weights, key: []const u8, value: mlx.mlx_array) !void {
    const gop = try weights.map.getOrPut(key);
    if (gop.found_existing) {
        // A tensor two unindexed files carry: the later one stands, the earlier is released.
        _ = mlx.mlx_array_free(gop.value_ptr.*);
        gop.value_ptr.* = value;
        return;
    }
    gop.key_ptr.* = allocator.dupe(u8, key) catch |err| {
        weights.map.removeByPtr(gop.key_ptr);
        return err;
    };
    gop.value_ptr.* = value;
}

pub const TensorArray = struct {
    array: mlx.mlx_array,
    /// The array's own bytes; valid as long as `array`.
    bytes: []const u8,
    /// The mapping MLX imported as the array's buffer; null when it copied instead.
    mapped: ?[*]const u8 = null,
};

/// The size from which the load maps a weight: every weight when the engine of our own holds the weights, since a
/// weight in its pool would sit under every forward's cap; `model.import_min_bytes` when MLX does.
pub fn importFloor(engine_weights: bool) usize {
    return if (engine_weights) 1 else model.shared().import_min_bytes;
}

/// `len` bytes at `offset` as a `shape`/`dtype` array, read directly around the file cache via `expert_io.IoPool`
/// (zero bounce copies, splitting huge tensors across persistent workers). Caller frees `array`.
pub fn readTensorArray(pool: *expert_io.IoPool, fd: std.c.fd_t, offset: u64, len: usize, shape: []const c_int, dtype: mlx.mlx_dtype) !TensorArray {
    if (len == 0 or len < importFloor(mlx.engine.ownWeights())) {
        const host = try pool.allocator.alloc(u8, @max(len, 1));
        defer pool.allocator.free(host);
        try pool.readOne(fd, host[0..len], offset);
        return wrapSmallHostBytes(host, len, shape, dtype);
    }
    const region = try ownedRegion(len);
    pool.readOne(fd, region.ptr[0..len], offset) catch |err| {
        destroyRegion(region);
        return err;
    };
    return wrapFilledRegion(region, len, shape, dtype);
}

pub const MappedRegion = struct {
    ptr: [*]align(std.heap.page_size_min) u8,
    len: usize,
    pin_state: wired_pin.PinState = .none,
    /// True when the region was allocated with deferred pinning (`ownedRegionDeferredPin`)
    /// and should be pinned asynchronously on the single-threaded background pin worker.
    wants_pin: bool = false,
    /// Protected by `span_mu`: true while the background pin worker is mid-`mlock(2)` outside `span_mu`.
    pin_busy: bool = false,
    /// Protected by `span_mu`: set by `unmapRegion` when unmapped while `pin_busy`, handing final
    /// `destroyRegion` off to the pin worker as soon as `mlock(2)` returns.
    unmap_pending: bool = false,
    /// Tag choice captured at allocation (`pin_now or wants_pin`) so `SUSHI_TIMELINE_MEM` `alloc`/`unmap` match.
    traced_pinned: bool = false,
};

/// Sorted non-overlapping address spans of live owned mappings (`mmap` slabs and dedicated regions).
/// Kept sorted by `lo` so `ownsPointer` and `unmapRegion` are O(log S) over ~4–64 slabs.
const Span = runtime_cells.WeightSpanRaw;
inline fn spanRegion(sp: Span) *MappedRegion {
    return @ptrCast(@alignCast(sp.region));
}
/// `pthread_mutex_t` (not a busy-wait spinlock) so concurrent `unmapRegion` / `/props` callers sleep
/// cleanly if `retryUnpinned` is mid-`mlock(2)`, and `retryUnpinned` releases the mutex between regions.
fn lockSpans() void {
    _ = std.c.pthread_mutex_lock(&state_cell.get().span_mu);
}

fn unlockSpans() void {
    _ = std.c.pthread_mutex_unlock(&state_cell.get().span_mu);
}

fn spanLowerBound(items: []const Span, addr: usize) usize {
    var lo: usize = 0;
    var hi: usize = items.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (items[mid].lo < addr) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn trackRegion(region: *MappedRegion) !void {
    const lo = @intFromPtr(region.ptr);
    const hi = lo + region.len;
    {
        const st = state_cell.get();
        lockSpans();
        defer unlockSpans();
        const idx = spanLowerBound(st.spans.items, lo);
        try st.spans.insert(std.heap.c_allocator, idx, .{ .lo = lo, .hi = hi, .region = @ptrCast(region) });
        wired_pin.noteWeightTrack(region.len, region.pin_state == .pinned);
    }
    _ = model.shared().owned_bytes.fetchAdd(region.len, .monotonic);
}

fn pinPendingSpans(check_stop: bool) void {
    const st = state_cell.get();
    var next_lo: usize = 0;
    while (!check_stop or !st.bg_pin_stop.load(.acquire)) {
        lockSpans();
        const start = spanLowerBound(st.spans.items, next_lo);
        var found: ?Span = null;
        for (st.spans.items[start..]) |sp| {
            const reg = spanRegion(sp);
            if (reg.wants_pin and reg.pin_state == .none and !reg.pin_busy and !reg.unmap_pending) {
                reg.wants_pin = false;
                reg.pin_busy = true;
                found = sp;
                break;
            }
        }
        const sp = found orelse {
            unlockSpans();
            return;
        };
        const reg = spanRegion(sp);
        const ptr = reg.ptr;
        const len = reg.len;
        const advance_hi = sp.hi;
        unlockSpans();

        // Execute `mlock(2)` without holding `span_mu` so concurrent `trackRegion`/`unmapRegion`/
        // `ownsPointer` on other regions never stall behind a ~6 ms slab pin.
        const pin_res = wired_pin.pin(ptr, len);

        lockSpans();
        reg.pin_state = pin_res;
        reg.pin_busy = false;
        const destroy_now = reg.unmap_pending;
        if (!destroy_now and pin_res == .pinned) {
            wired_pin.noteWeightPromotedPinned(reg.len);
        }
        unlockSpans();

        if (destroy_now) destroyRegion(reg);
        if (advance_hi <= next_lo) return;
        next_lo = advance_hi;
    }
}

fn bgPinWorker() void {
    const st = state_cell.get();
    while (true) {
        pinPendingSpans(true);
        _ = std.c.pthread_mutex_lock(&st.bg_pin_mu);
        if (st.bg_pin_rescan and !st.bg_pin_stop.load(.acquire)) {
            st.bg_pin_rescan = false;
            _ = std.c.pthread_mutex_unlock(&st.bg_pin_mu);
            continue;
        }
        st.bg_pin_running = false;
        _ = std.c.pthread_mutex_unlock(&st.bg_pin_mu);
        return;
    }
}

/// Starts (or wakes for rescan) the single-threaded background `mlock(2)` worker so deferred
/// weight pins overlap with `initTrunk` / post-read setup instead of stalling before NVMe I/O.
pub fn scheduleAsyncPin() void {
    if (wired_pin.getMode() == .off) return;
    const st = state_cell.get();
    _ = std.c.pthread_mutex_lock(&st.bg_pin_mu);
    if (st.bg_pin_running) {
        st.bg_pin_rescan = true;
        _ = std.c.pthread_mutex_unlock(&st.bg_pin_mu);
        return;
    }
    const old_thread = st.bg_pin_thread;
    st.bg_pin_thread = null;
    _ = std.c.pthread_mutex_unlock(&st.bg_pin_mu);

    if (old_thread) |th| th.join();

    _ = std.c.pthread_mutex_lock(&st.bg_pin_mu);
    if (st.bg_pin_running) {
        st.bg_pin_rescan = true;
        _ = std.c.pthread_mutex_unlock(&st.bg_pin_mu);
        return;
    }
    st.bg_pin_stop.store(false, .release);
    st.bg_pin_rescan = false;
    st.bg_pin_running = true;
    st.bg_pin_thread = std.Thread.spawn(.{ .stack_size = 128 * 1024 }, bgPinWorker, .{}) catch blk: {
        st.bg_pin_running = false;
        break :blk null;
    };
    _ = std.c.pthread_mutex_unlock(&st.bg_pin_mu);
}

/// Joins the background pin worker (if any) and finishes pinning any remaining deferred regions
/// synchronously (called by `settleWiredPin` before retrying failed pins and checking `--wired on`).
pub fn joinAndPinPending() void {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsJoinAndPinPending();
    return joinAndPinPendingImpl();
}

pub fn joinAndPinPendingImpl() void {
    const st = state_cell.get();
    _ = std.c.pthread_mutex_lock(&st.bg_pin_mu);
    const th = st.bg_pin_thread;
    st.bg_pin_thread = null;
    _ = std.c.pthread_mutex_unlock(&st.bg_pin_mu);
    if (th) |t| t.join();
    pinPendingSpans(false);
}

/// Cancels any in-flight background pin sweep and joins the worker thread (used on load error
/// teardown before unmapping weights so no worker races with shutdown or wastes `mlock` work).
pub fn cancelAndJoinAsyncPin() void {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsCancelAndJoinAsyncPin();
    return cancelAndJoinAsyncPinImpl();
}

pub fn cancelAndJoinAsyncPinImpl() void {
    const st = state_cell.get();
    st.bg_pin_stop.store(true, .release);
    _ = std.c.pthread_mutex_lock(&st.bg_pin_mu);
    const th = st.bg_pin_thread;
    st.bg_pin_thread = null;
    _ = std.c.pthread_mutex_unlock(&st.bg_pin_mu);
    if (th) |t| t.join();
    st.bg_pin_stop.store(false, .release);
}

/// Retries `mlock` on any live tracked weight region that failed to pin during transient load-time peak.
/// Unlocks between regions using a monotonic `next_lo` cursor so concurrent `unmapRegion` callbacks
/// (which free dropped load-time weights and release wire quota) can interleave without starving or UAF.
pub fn retryUnpinned() void {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsRetryUnpinned();
    return retryUnpinnedImpl();
}

pub fn retryUnpinnedImpl() void {
    if (wired_pin.unpinnedBytes() == 0) return;
    const st = state_cell.get();
    var next_lo: usize = 0;
    while (true) {
        lockSpans();
        const start = spanLowerBound(st.spans.items, next_lo);
        var found: ?Span = null;
        for (st.spans.items[start..]) |sp| {
            const reg = spanRegion(sp);
            if (reg.pin_state == .failed and !reg.pin_busy) {
                found = sp;
                break;
            }
        }
        const sp = found orelse {
            unlockSpans();
            return;
        };
        const reg = spanRegion(sp);
        const advance_hi = sp.hi;
        const was_pinned = reg.pin_state == .pinned;
        _ = wired_pin.retryPin(reg.ptr, reg.len, &reg.pin_state);
        if (!was_pinned and reg.pin_state == .pinned) {
            wired_pin.noteWeightPromotedPinned(reg.len);
        }
        unlockSpans();
        if (advance_hi <= next_lo or wired_pin.unpinnedBytes() == 0) return;
        next_lo = advance_hi;
    }
}

/// Does `ptr` lie inside a live owned region? A test helper and the load log's audit.
/// Every byte sushi maps and MLX sees without a copy: weight regions plus the expert slab pools.
pub fn ownedBytesTotal() u64 {
    if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_call.weightsOwnedBytesTotal();
    return ownedBytesTotalImpl();
}

pub fn ownedBytesTotalImpl() u64 {
    return model.shared().owned_bytes.load(.monotonic) + expert_io.shared().slab_bytes.load(.monotonic);
}

pub fn ownsPointer(ptr: ?*const anyopaque) bool {
    const at = @intFromPtr(ptr orelse return false);
    const st = state_cell.get();
    lockSpans();
    defer unlockSpans();
    // Upper bound: first span with `lo > at`; candidate containing `at` is immediately before it.
    var lo: usize = 0;
    var hi: usize = st.spans.items.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (st.spans.items[mid].lo <= at) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) return false;
    const sp = st.spans.items[lo - 1];
    return at >= sp.lo and at < sp.hi;
}

pub fn ownedRegionCount() usize {
    const st = state_cell.get();
    lockSpans();
    defer unlockSpans();
    return st.spans.items.len;
}

/// Packs many resident Cooler weight tensors into refcounted, page-aligned `core.MappedSlab`s
/// (each = ONE `mmap` + ONE `MTLBuffer` + ONE entry in `spans`), with 256-byte aligned sub-allocations.
/// Supports exact planned sizing (so a tiny test maps only 16 KiB while a multi-GB trunk packs into ~8–48 slabs
/// with zero tail waste).
pub const WeightArena = struct {
    pub const suballoc_align: usize = 256;
    /// Tensors at or above this size get their own dedicated region so dropping huge load-time
    /// weights (e.g. widened `head.weight` or decoded `kv_b_proj`) frees 100% of their pages immediately.
    pub const large_threshold: usize = 16 << 20;
    pub const max_slab_bytes: usize = 128 << 20;

    pub const Slot = struct {
        slab_idx: u32,
        offset: usize,
    };

    const SlabEntry = struct {
        planned_len: usize,
        used: usize = 0,
        region: ?*MappedRegion = null,
        core_slab: ?*core.MappedSlab = null,
    };

    allocator: std.mem.Allocator,
    slabs: std.ArrayList(SlabEntry) = .empty,

    pub fn init(allocator: std.mem.Allocator) WeightArena {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *WeightArena) void {
        for (self.slabs.items) |*s| {
            if (s.core_slab) |cs| {
                core.releaseMappedSlab(cs);
                s.core_slab = null;
                s.region = null;
            } else if (s.region) |r| {
                destroyRegion(r);
                s.region = null;
            }
        }
        self.slabs.deinit(self.allocator);
        self.slabs = .empty;
    }

    pub inline fn alignSize(nbytes: usize) usize {
        return std.mem.alignForward(usize, @max(nbytes, 1), suballoc_align);
    }

    fn alignSizeChecked(nbytes: usize) error{OutOfMemory}!usize {
        const clamped = @max(nbytes, 1);
        if (clamped > std.math.maxInt(usize) - (suballoc_align - 1)) return error.OutOfMemory;
        return std.mem.alignForward(usize, clamped, suballoc_align);
    }

    pub inline fn packsSize(nbytes: usize) bool {
        return nbytes > 0 and nbytes < large_threshold;
    }

    /// Planned mode phase 1: reserve `nbytes` without mapping yet so every slab's exact size is known upfront.
    pub fn reserve(self: *WeightArena, nbytes: usize) !Slot {
        const aligned = try alignSizeChecked(nbytes);
        if (self.slabs.items.len > 0) {
            const last_idx: u32 = @intCast(self.slabs.items.len - 1);
            const last = &self.slabs.items[last_idx];
            if (last.region == null and last.core_slab == null and last.used <= max_slab_bytes and aligned <= max_slab_bytes - last.used) {
                const off = last.used;
                last.used += aligned;
                last.planned_len = last.used;
                return .{ .slab_idx = last_idx, .offset = off };
            }
        }
        const idx = std.math.cast(u32, self.slabs.items.len) orelse return error.OutOfMemory;
        try self.slabs.append(self.allocator, .{ .planned_len = aligned, .used = aligned });
        return .{ .slab_idx = idx, .offset = 0 };
    }

    /// Planned mode phase 2: `mmap` every reserved slab at its exact page-rounded planned length.
    pub fn allocateRegions(self: *WeightArena) !void {
        for (self.slabs.items) |*s| {
            if (s.region != null or s.core_slab != null) continue;
            s.region = try ownedRegion(s.planned_len);
        }
    }

    /// Planned mode phase 2 (deferred pin): `mmap` slabs without synchronous `mlock(2)` before NVMe I/O;
    /// caller calls `scheduleAsyncPin()` after `readBatch` + `commitToEngine()` so the single-threaded
    /// background pin worker overlaps `mlock(2)` with `initTrunk`.
    pub fn allocateRegionsDeferred(self: *WeightArena) !void {
        for (self.slabs.items) |*s| {
            if (s.region != null or s.core_slab != null) continue;
            s.region = try ownedRegionDeferredPin(s.planned_len);
        }
    }

    /// Planned mode phase 2 (unpinned): `mmap` slabs without `mlock(2)` or deferred pinning,
    /// for transient on-demand weights (e.g. dynamic vision tower) that unmap immediately on detach.
    pub fn allocateRegionsUnpinned(self: *WeightArena) !void {
        for (self.slabs.items) |*s| {
            if (s.region != null or s.core_slab != null) continue;
            s.region = try ownedRegionUnpinned(s.planned_len);
        }
    }

    /// Returns the writable slice for `slot` (`nbytes` long) to fill via `IoPool` or `@memcpy`.
    pub fn sliceBytes(self: *const WeightArena, slot: Slot, nbytes: usize) []u8 {
        const s = &self.slabs.items[slot.slab_idx];
        const base: [*]u8 = if (s.core_slab) |cs| cs.ptr else s.region.?.ptr;
        return base[slot.offset..][0..nbytes];
    }

    /// Planned mode phase 3: register each slab ONCE in `spans` and wrap it ONCE as a Metal `MappedSlab`.
    pub fn commitToEngine(self: *WeightArena) !void {
        for (self.slabs.items) |*s| {
            if (s.core_slab != null) continue;
            const region = s.region orelse continue;
            try trackRegion(region);
            const cs = core.createMappedSlab(region.ptr, region.len, region, unmapRegion) catch {
                unmapRegion(region);
                s.region = null;
                return error.EngineWeightWrap;
            };
            s.core_slab = cs;
            s.region = null;
        }
    }

    pub fn slabOf(self: *const WeightArena, slot: Slot) *core.MappedSlab {
        return self.slabs.items[slot.slab_idx].core_slab.?;
    }

    /// Wraps a filled `slot` in a committed slab as an evaluated `TensorArray`.
    pub fn wrapSlot(self: *const WeightArena, slot: Slot, len: usize, shape: []const c_int, dtype: mlx.mlx_dtype) !TensorArray {
        const cs = self.slabOf(slot);
        if (slot.offset > cs.len or len > cs.len - slot.offset) return error.EngineWeightWrap;
        const t = core.wrapMappedSlice(cs, slot.offset, dtype, shape) catch |e| {
            log.err("[load] the engine could not wrap a slab weight: {s}\n", .{@errorName(e)});
            return error.EngineWeightWrap;
        };
        const array = core.handle(t);
        errdefer _ = mlx.mlx_array_free(array);
        try mlx.check(mlx.mlx_array_eval(array));
        const ptr = cs.ptr + slot.offset;
        return .{ .array = array, .bytes = ptr[0..len], .mapped = ptr };
    }

    /// Computes exact total mapped bytes produced by planned slab packing of `sizes` (for byte bills).
    pub fn plannedMappedBytes(sizes: []const u64) u64 {
        return model_weights_types.plannedMappedBytesWithPage(sizes, @intCast(expert_io.pageSize()));
    }
};

fn allocMappedRegion(len: usize, pin_now: bool, wants_pin: bool) !*MappedRegion {
    const page: usize = @intCast(expert_io.pageSize());
    const clamped = @max(len, 1);
    if (clamped > std.math.maxInt(usize) - (page - 1)) return error.OutOfMemory;
    const size: usize = @intCast(expert_io.pageRoundUp(clamped));
    const mapped = std.c.mmap(null, size, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    if (mapped == std.c.MAP_FAILED) return error.OutOfMemory;
    const ptr: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(mapped));
    var pin_state: wired_pin.PinState = if (pin_now) wired_pin.pin(ptr, size) else .none;
    const region = std.heap.c_allocator.create(MappedRegion) catch {
        wired_pin.unpin(ptr, size, &pin_state);
        _ = std.c.munmap(@alignCast(mapped), size);
        return error.OutOfMemory;
    };
    const traced_pinned = pin_now or wants_pin;
    region.* = .{ .ptr = ptr, .len = size, .pin_state = pin_state, .wants_pin = wants_pin, .traced_pinned = traced_pinned };
    if (timeline.memTraceEnabled()) {
        timeline.recordMemLife(.{
            .op = "alloc",
            .id = @intFromPtr(region),
            .ptr = @intFromPtr(ptr),
            .bytes = size,
            .tag = if (traced_pinned) "weight_pinned" else "weight_unpinned",
            .pc = @returnAddress(),
        });
    }
    return region;
}

/// A zeroed, page-rounded anonymous mapping of at least `len` bytes (a mapping cannot be empty),
/// immediately pinned via `wired_pin.pin`.
pub fn ownedRegion(len: usize) !*MappedRegion {
    return allocMappedRegion(len, true, false);
}

/// Like `ownedRegion`, skipping `mlock(2)` completely for transient load-time source tensors
/// that will be dropped during `initTrunk`.
pub fn ownedRegionUnpinned(len: usize) !*MappedRegion {
    return allocMappedRegion(len, false, false);
}

/// Like `ownedRegion`, deferring `mlock(2)` until `scheduleAsyncPin()` / `joinAndPinPending()`
/// runs after NVMe `readBatch` populates the pages across 8 workers.
pub fn ownedRegionDeferredPin(len: usize) !*MappedRegion {
    return allocMappedRegion(len, false, true);
}

/// A weight a Cooler load built with an op, moved from the engine's pool into an owned region in place: every handle
/// and view on it reads the region from here on. A weight already mapped, or one of MLX's, stays where it is.
pub fn ownInPlace(arr: mlx.mlx_array) !void {
    if (arr.ctx == null or !mlx.engine.isOurs(arr)) return;
    const t = core.of(arr);
    if (!t.live) return error.EngineWeightWrap;
    if (t.store.origin == .mapped) return;
    const region = try ownedRegion(mlx.engine.storeLen(arr));
    trackRegion(region) catch |err| {
        destroyRegion(region);
        return err;
    };
    if (!mlx.engine.moveToMapped(arr, region.ptr, region.len, region, unmapRegion)) {
        unmapRegion(region);
        return error.EngineWeightWrap;
    }
}

/// Moves a batch of Cooler pool-backed weights into tightly-sized `WeightArena` slab(s) with a single
/// `core.sync()` upfront (deduplicating handles that share an underlying `core.Store`).
pub fn ownInPlaceBatch(allocator: std.mem.Allocator, arrays: []const mlx.mlx_array) !void {
    return ownInPlaceBatchMode(allocator, arrays, true);
}

/// Like `ownInPlaceBatch`, backing slabs and dedicated large regions with unpinned anonymous
/// mappings (`allocateRegionsUnpinned` / `ownedRegionUnpinned`, zero `mlock(2)` calls) for
/// transient on-demand weights such as dynamic vision tower requantization.
pub fn ownInPlaceBatchUnpinned(allocator: std.mem.Allocator, arrays: []const mlx.mlx_array) !void {
    return ownInPlaceBatchMode(allocator, arrays, false);
}

fn ownInPlaceBatchMode(allocator: std.mem.Allocator, arrays: []const mlx.mlx_array, pinned: bool) !void {
    const Item = struct {
        arr: mlx.mlx_array,
        store_len: usize,
        slot: ?WeightArena.Slot = null,
    };
    var seen: std.AutoHashMapUnmanaged(usize, void) = .empty;
    defer seen.deinit(allocator);
    var items: std.ArrayList(Item) = .empty;
    defer items.deinit(allocator);

    // Pre-validate every handle before deduplicating or allocating slabs so an invalid,
    // released, non-pool, or pending handle fails atomically with no partial moves.
    for (arrays) |arr| {
        if (arr.ctx == null or !mlx.engine.isOurs(arr)) continue;
        const t = core.of(arr);
        if (!t.live) return error.EngineWeightWrap;
        if (t.store.origin == .mapped) continue;
        if (t.store.origin != .pool or t.pending != null) {
            return error.EngineWeightWrap;
        }
        const gop = try seen.getOrPut(allocator, core.storeKey(arr));
        if (gop.found_existing) continue;
        try items.append(allocator, .{ .arr = arr, .store_len = t.store.len });
    }
    if (items.items.len == 0) return;

    // One GPU sync for the entire batch before copying pool bytes to mapped slabs.
    core.sync() catch return error.EngineWeightWrap;

    var arena = WeightArena.init(allocator);
    defer arena.deinit();
    for (items.items) |*it| {
        if (WeightArena.packsSize(it.store_len)) {
            it.slot = try arena.reserve(it.store_len);
        }
    }
    if (pinned) try arena.allocateRegions() else try arena.allocateRegionsUnpinned();
    try arena.commitToEngine();

    for (items.items) |it| {
        if (it.slot) |slot| {
            core.moveToMappedSlice(core.of(it.arr), arena.slabOf(slot), slot.offset, true) catch |e| {
                log.err("[load] the engine could not move a built weight into a slab: {s}\n", .{@errorName(e)});
                return error.EngineWeightWrap;
            };
        } else {
            const region = if (pinned) try ownedRegion(it.store_len) else try ownedRegionUnpinned(it.store_len);
            trackRegion(region) catch |err| {
                destroyRegion(region);
                return err;
            };
            core.moveToMappedSynced(core.of(it.arr), region.ptr, region.len, region, unmapRegion) catch |e| {
                log.err("[load] the engine could not move a built weight into a region: {s}\n", .{@errorName(e)});
                unmapRegion(region);
                return error.EngineWeightWrap;
            };
        }
    }
}

/// Checks under `SUSHI_MEM_GUARD=2` that a `MappedRegion` is not being unmapped while an async
/// `mlock` (`pin_busy`) is still running on its pages. Returns `true` when safe, `false` on race.
pub fn checkRegionUnmapGuard(region: *const MappedRegion, pc: usize) bool {
    if (!timeline.memGuardDeepEnabled()) return true;
    if (wired_pin.checkUnmapSafety(region.pin_busy) == .pin_busy_race) {
        timeline.recordGuardFaultDetail(.{
            .reason = "residency_unmap_race",
            .tag = "weight_region",
            .id = @intFromPtr(region),
            .ptr = @intFromPtr(region.ptr),
            .bytes = region.len,
            .pc = pc,
        });
        return false;
    }
    return true;
}

/// Releases a region that was never wrapped (also called by `unmapRegion` after span removal).
pub fn destroyRegion(region: *MappedRegion) void {
    if (timeline.memGuardDeepEnabled()) {
        @branchHint(.unlikely);
        _ = checkRegionUnmapGuard(region, @returnAddress());
    }
    if (timeline.memTraceEnabled() or timeline.memGuardDeepEnabled()) {
        @branchHint(.unlikely);
        timeline.recordMemLifeDeep(.{
            .op = "unmap",
            .id = @intFromPtr(region),
            .ptr = @intFromPtr(region.ptr),
            .bytes = region.len,
            .tag = if (region.traced_pinned) "weight_pinned" else "weight_unpinned",
            .pc = @returnAddress(),
        });
    }
    wired_pin.unpin(region.ptr, region.len, &region.pin_state);
    _ = std.c.munmap(region.ptr, region.len);
    std.heap.c_allocator.destroy(region);
}

/// `region` as an evaluated array; `aliased` is false when MLX copied the mapping instead of importing it, which
/// releases the region.
fn wrapRegion(region: *MappedRegion, shape: []const c_int, dtype: mlx.mlx_dtype) !struct { array: mlx.mlx_array, aliased: bool } {
    const ptr = region.ptr;
    trackRegion(region) catch |err| {
        destroyRegion(region);
        return err;
    };
    const array = mlx.engine.wrapMapped(ptr, shape, dtype, region, unmapRegion);
    if (array.ctx == null) {
        unmapRegion(region);
        var said: [256]u8 = undefined;
        log.err("[load] the engine could not wrap a weight: {s}\n", .{mlx.takeError(&said) orelse "no reason given"});
        return error.EngineWeightWrap;
    }
    errdefer _ = mlx.mlx_array_free(array);
    try mlx.check(mlx.mlx_array_eval(array));
    return .{ .array = array, .aliased = mlx.mlx_array_data_uint8(array) == ptr };
}

/// `held.*` as an evaluated `shape`/`dtype` array whose buffer is the region itself. The region is taken, and `held`
/// nulled, before anything can fail: on success it goes with the array, on failure it is already released, so a
/// caller's `errdefer` over `held` frees nothing twice. A mapping Metal refuses is copied by MLX into its own
/// allocator, which is `error.OwnedImportCopied`.
pub fn wrapOwned(held: *?*MappedRegion, shape: []const c_int, dtype: mlx.mlx_dtype) !mlx.mlx_array {
    const region = held.*.?;
    held.* = null;
    const wrapped = try wrapRegion(region, shape, dtype);
    if (wrapped.aliased) return wrapped.array;
    _ = model.shared().refused_imports.fetchAdd(1, .monotonic);
    _ = mlx.mlx_array_free(wrapped.array);
    return error.OwnedImportCopied;
}

pub fn unmapRegion(payload: ?*anyopaque) callconv(.c) void {
    const raw = payload orelse {
        if (timeline.memGuardEnabled()) {
            timeline.recordGuardFault("double_free", "weight_region", 0, 0, 0, 0, @returnAddress(), 0, 0);
        }
        return;
    };
    const region: *MappedRegion = @ptrCast(@alignCast(raw));
    const guard_on = timeline.memGuardEnabled();
    var defer_destroy = false;
    var found_span = false;
    var region_len: usize = 0;
    {
        lockSpans();
        defer unlockSpans();
        const st = state_cell.get();
        if (guard_on) {
            for (st.spans.items, 0..) |sp, i| {
                if (sp.region == raw) {
                    found_span = true;
                    region_len = region.len;
                    _ = st.spans.orderedRemove(i);
                    wired_pin.noteWeightUntrack(region.len, region.pin_state == .pinned);
                    if (region.pin_busy) {
                        region.unmap_pending = true;
                        defer_destroy = true;
                    }
                    break;
                }
            }
            if (!found_span) {
                timeline.recordGuardFault("double_free", "weight_region", @intFromPtr(raw), 0, 0, 0, @returnAddress(), 0, 0);
                return;
            }
        } else {
            region_len = region.len;
            const lo = @intFromPtr(region.ptr);
            const idx = spanLowerBound(st.spans.items, lo);
            if (idx < st.spans.items.len and st.spans.items[idx].lo == lo) {
                found_span = true;
                _ = st.spans.orderedRemove(idx);
                wired_pin.noteWeightUntrack(region.len, region.pin_state == .pinned);
            }
            if (region.pin_busy) {
                region.unmap_pending = true;
                defer_destroy = true;
            }
        }
    }
    _ = model.shared().owned_bytes.fetchSub(region_len, .monotonic);
    if (!defer_destroy) destroyRegion(region);
}

/// Wraps an already-filled `MappedRegion` as a `TensorArray` (taking ownership of `region` on every path).
pub fn wrapFilledRegion(region: *MappedRegion, len: usize, shape: []const c_int, dtype: mlx.mlx_dtype) !TensorArray {
    const ptr = region.ptr;
    const wrapped = try wrapRegion(region, shape, dtype);
    return .{ .array = wrapped.array, .bytes = mlx.mlx_array_data_uint8(wrapped.array).?[0..len], .mapped = if (wrapped.aliased) ptr else null };
}

/// Wraps an already-filled host slice (`len < importFloor`) as a `TensorArray`.
pub fn wrapSmallHostBytes(host: []const u8, len: usize, shape: []const c_int, dtype: mlx.mlx_dtype) !TensorArray {
    const array = mlx.made(mlx.engine.mlx_array_new_data(host.ptr, shape.ptr, @intCast(shape.len), dtype)) catch return error.EngineWeightWrap;
    errdefer _ = mlx.mlx_array_free(array);
    try mlx.check(mlx.mlx_array_eval(array));
    return .{ .array = array, .bytes = if (len == 0) &.{} else mlx.mlx_array_data_uint8(array).?[0..len] };
}

/// The resident key a shard tensor loads under, or null when it is skipped.
/// Driven by `classifyWeightKeyMode` so resident byte bills and weight loads cannot drift.
pub fn loadedKey(
    key_raw: []const u8,
    key_buf: []u8,
    load_vision: bool,
    streaming: ?StreamingLoad,
    drops_mtp: bool,
    _: anytype,
) ?[]const u8 {
    return loadedKeyMode(key_raw, key_buf, load_vision, streaming, drops_mtp, false);
}

fn loadedKeyMode(
    key_raw: []const u8,
    key_buf: []u8,
    load_vision: bool,
    streaming: ?StreamingLoad,
    drops_mtp: bool,
    native_fused: bool,
) ?[]const u8 {
    const classified = classifyWeightKeyMode(key_raw, key_buf, streaming, native_fused);
    return switch (classified.role) {
        .skipped => null,
        .vision => if (load_vision) classified.canonical else null,
        .mtp => if (!drops_mtp) classified.canonical else null,
        .trunk => classified.canonical,
    };
}

fn installLoadedTensor(allocator: std.mem.Allocator, weights: *Weights, key_str: []const u8, value: mlx.mlx_array, s: mlx.mlx_stream, fused_transforms: bool) !void {
    // Read the shape BEFORE the cast frees `value` — a freed handle's
    // ndim is a use-after-free, not a zero.
    const ndim = mlx.mlx_array_ndim(value);
    var final_value = value;
    errdefer if (final_value.ctx != null) {
        _ = mlx.mlx_array_free(final_value);
    };
    if (narrowsLoadedF16(key_str, ndim, mlx.mlx_array_dtype(value))) {
        var cast = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cast);
        try mlx.check(mlx.mlx_astype(&cast, value, .bfloat16, s));
        _ = mlx.mlx_array_free(value);
        final_value = cast;
        if (ndim == 1) _ = state_cell.get().narrowed_1d.fetchAdd(1, .monotonic);
    }

    if (fused_transforms and std.mem.endsWith(u8, key_str, ".mlp.experts.gate_up_proj")) {
        const pair = try splitFusedGateUp(final_value, s);
        _ = mlx.mlx_array_free(final_value);
        final_value = .{ .ctx = null };
        try putSplitGateUp(allocator, weights, key_str, pair);
        return;
    }
    if (fused_transforms and std.mem.endsWith(u8, key_str, ".mlp.experts.down_proj")) {
        var down_key_buf: [512]u8 = undefined;
        const prefix_len = key_str.len - "experts.down_proj".len;
        const down_key = std.fmt.bufPrint(&down_key_buf, "{s}switch_mlp.down_proj.weight", .{key_str[0..prefix_len]}) catch return error.NameTooLong;
        try putLoadedWeight(allocator, weights, down_key, final_value);
        return;
    }
    if (fused_transforms and archFusedStreamFoldsNorm(key_str)) {
        const folded = try foldDeltaNorm(final_value, s);
        _ = mlx.mlx_array_free(final_value);
        final_value = folded;
    }
    if (fused_transforms and std.mem.endsWith(u8, key_str, "conv1d.weight") and mlx.mlx_array_ndim(final_value) == 3) {
        const transposed = try transposeFusedConv(final_value, s);
        _ = mlx.mlx_array_free(final_value);
        final_value = transposed;
    }
    try putLoadedWeight(allocator, weights, key_str, final_value);
}

/// `announce` names the shard in the log once its first tensor loads; a shard that loads nothing stays silent.
fn loadSafetensorsFileMode(
    allocator: std.mem.Allocator,
    io_pool: *expert_io.IoPool,
    weights: *Weights,
    path: [*:0]const u8,
    s: mlx.mlx_stream,
    load_vision: bool,
    streaming: ?StreamingLoad,
    drop_mtp: bool,
    announce: ?[]const u8,
) !void {
    // Only the dense HF layout needs the converter's work at load time: the
    // fused bank split, the delta norms and the conv transpose. An MLX pack
    // ships every resident tensor in its serving layout already.
    const fused_streaming = streaming != null and streaming.?.layout == .bf16_fused;
    const drops_mtp = drop_mtp or (streaming != null and !streaming.?.keep_mtp);
    // Read here rather than through MLX's loader, whose descriptor cannot take F_NOCACHE:
    // filtered tensors are never read, kept ones bypass the file cache in offset-sorted order via `IoPool`.
    const fd = try expert_io.openHinted(std.mem.span(path), .{ .readahead_off = false });
    defer _ = std.c.close(fd);
    var header_arena = std.heap.ArenaAllocator.init(allocator);
    defer header_arena.deinit();
    const header_t0 = load_clock.now();
    const header = try safetensors.readHeaderFd(header_arena.allocator(), fd);
    load_clock.headersDone(header_t0);

    const Pending = struct {
        key: []u8,
        entry: *const safetensors.HeaderEntry,
        slot: ?WeightArena.Slot = null,
        region: ?*MappedRegion = null,
        host: ?[]u8 = null,
    };
    var pending: std.ArrayList(Pending) = .empty;
    defer {
        for (pending.items) |*p| {
            allocator.free(p.key);
            if (p.region) |r| destroyRegion(r);
            if (p.host) |h| allocator.free(h);
        }
        pending.deinit(allocator);
    }

    var pending_announce = announce;
    for (header.entries) |*entry| {
        var key_buf: [512]u8 = undefined;
        const key_str = loadedKey(entry.key, &key_buf, load_vision, streaming, drops_mtp, null) orelse continue;
        if (pending_announce) |name| {
            log.info("Loading {s}...\n", .{name});
            pending_announce = null;
        }
        const key_owned = try allocator.dupe(u8, key_str);
        errdefer allocator.free(key_owned);
        try pending.append(allocator, .{ .key = key_owned, .entry = entry });
    }
    if (pending.items.len == 0) return;

    std.mem.sortUnstable(Pending, pending.items, {}, struct {
        fn lt(_: void, a: Pending, b: Pending) bool {
            if (a.entry.offset != b.entry.offset) return a.entry.offset < b.entry.offset;
            return std.mem.lessThan(u8, a.key, b.key);
        }
    }.lt);

    const own = mlx.engine.ownWeights();
    const floor = importFloor(own);
    var arena = WeightArena.init(allocator);
    defer arena.deinit();
    var total_bytes: u64 = 0;

    var has_deferred_pins = false;
    for (pending.items) |*p| {
        const nbytes = p.entry.nbytes;
        const transient = isTransientLoadedTensor(p.key, p.entry.shape.len, p.entry.dtype, fused_streaming) or
            isRequantizedTowerHeaderEntry(p.key, p.entry);
        if (nbytes == 0 or nbytes < floor) {
            p.host = try allocator.alloc(u8, @max(nbytes, 1));
        } else if (own and WeightArena.packsSize(nbytes) and !transient and !isStackedAffineProjection(p.key, p.entry.dtype)) {
            p.slot = try arena.reserve(nbytes);
            has_deferred_pins = true;
        } else if (transient) {
            p.region = try ownedRegionUnpinned(nbytes);
        } else {
            p.region = try ownedRegionDeferredPin(nbytes);
            has_deferred_pins = true;
        }
        total_bytes += nbytes;
    }

    try arena.allocateRegionsDeferred();

    var reads: std.ArrayList(expert_io.ReadOp) = .empty;
    defer reads.deinit(allocator);
    try reads.ensureTotalCapacity(allocator, pending.items.len);
    for (pending.items) |*p| {
        const nbytes = p.entry.nbytes;
        if (nbytes == 0) continue;
        const dst: []u8 = if (p.slot) |slot|
            arena.sliceBytes(slot, nbytes)
        else if (p.region) |region|
            region.ptr[0..nbytes]
        else
            p.host.?[0..nbytes];
        reads.appendAssumeCapacity(.{ .fd = fd, .offset = header.data_start + p.entry.offset, .dst = dst });
    }

    const t0 = load_clock.now();
    try io_pool.readBatch(reads.items);
    load_clock.readDone(t0, total_bytes);

    try arena.commitToEngine();

    for (pending.items) |*p| {
        const nbytes = p.entry.nbytes;
        const loaded = if (p.slot) |slot|
            try arena.wrapSlot(slot, nbytes, p.entry.shape, p.entry.dtype)
        else if (p.region) |region| blk: {
            p.region = null;
            break :blk try wrapFilledRegion(region, nbytes, p.entry.shape, p.entry.dtype);
        } else blk: {
            const host = p.host.?;
            break :blk try wrapSmallHostBytes(host, nbytes, p.entry.shape, p.entry.dtype);
        };
        try installLoadedTensor(allocator, weights, p.key, loaded.array, s, fused_streaming);
    }
    if (has_deferred_pins) scheduleAsyncPin();
}

/// True if the safetensors weight `key` should be retained for the text
/// forward pass: a vision tower (the Qwen pack's `vision_tower.`, the
/// Qwen3-VL/GLM `model.visual.`) is dropped unless `load_vision` is set.
/// MTP-style head tensors (`*.mtp.*`) are kept (the binder ignores them, but
/// the loader doesn't need to know that).
pub fn shouldKeepWeightKey(key: []const u8, load_vision: bool) bool {
    if (load_vision) return true;
    return !(std.mem.startsWith(u8, key, "vision_tower.") or std.mem.startsWith(u8, key, "model.visual."));
}

test "grouped switch sources bypass WeightArena even for small scales" {
    const t = std.testing;
    try t.expect(WeightArena.packsSize(65536));
    try t.expect(isTransientLoadedTensor("model.layers.1.mlp.switch_mlp.up_proj.g0.trellis", 4, .uint16, false));
    try t.expect(isTransientLoadedTensor("model.layers.1.mlp.switch_mlp.down_proj.g12.svh", 2, .float16, false));
    try t.expect(isTransientLoadedTensor("model.layers.1.mlp.switch_mlp.gate_proj.g1.suh", 2, .float16, false));
    try t.expect(!isTransientLoadedTensor("model.layers.1.mlp.switch_mlp.gate_proj.trellis", 4, .uint16, false));
    try t.expect(!isTransientLoadedTensor("model.layers.1.mlp.switch_mlp.gate_proj.weight", 2, .uint32, false));
}

test "isRequantizedTowerSource matches bf16 tower matrices, guards degenerate shapes, and honors vision_bf16" {
    const t = std.testing;
    const vc = @import("vision_common_types.zig").shared();
    const saved_vbf16 = vc.vision_bf16;
    defer vc.vision_bf16 = saved_vbf16;
    vc.vision_bf16 = false;

    // Negative / degenerate guards hold regardless of which architectures are compiled in.
    try t.expect(!isRequantizedTowerSource("model.visual.blocks.0.attn.qkv.weight", .bf16, &.{ 192, 0 }));
    try t.expect(!isRequantizedTowerSource("model.visual.blocks.0.attn.qkv.weight", .bf16, &.{ 0, 64 }));
    try t.expect(!isRequantizedTowerSource("model.visual.blocks.0.norm1.weight", .bf16, &.{64}));
    try t.expect(!isRequantizedTowerSource("model.visual.patch_embed.proj.weight", .bf16, &.{ 1152, 2, 16, 16, 3 }));
    try t.expect(!isRequantizedTowerSource("model.visual.blocks.0.attn.qkv.weight", .f16, &.{ 192, 64 }));
    try t.expect(!isRequantizedTowerSource("model.visual.blocks.0.attn.qkv.weight", .f32, &.{ 192, 64 }));
    try t.expect(!isRequantizedTowerSource("model.layers.0.self_attn.q_proj.weight", .bf16, &.{ 4096, 2560 }));

    var bad_shape = [_]c_int{ 192, -64 };
    const bad_hdr: safetensors.HeaderEntry = .{
        .key = "model.visual.blocks.0.attn.qkv.weight",
        .wire_dtype = .bf16,
        .dtype = .bfloat16,
        .shape = &bad_shape,
        .offset = 0,
        .nbytes = 0,
    };
    try t.expect(!isRequantizedTowerHeaderEntry(bad_hdr.key, &bad_hdr));

    // Architecture-dependent positive cases (active whenever qwen4 is compiled in).
    if (towerQuantGroupAtLoad("model.visual.blocks.0.attn.qkv.weight", true, &.{ 192, 64 }) == null) return;
    try t.expect(isRequantizedTowerSource("model.visual.blocks.0.attn.qkv.weight", .bf16, &.{ 192, 64 }));
    try t.expect(isRequantizedTowerSource("vision_tower.blocks.26.attn.proj.weight", .bf16, &.{ 1152, 1152 }));
    try t.expect(isRequantizedTowerSource("vision_tower.blocks.3.mlp.linear_fc1.weight", .bf16, &.{ 4304, 1152 }));
    try t.expect(isRequantizedTowerSource("model.visual.merger.linear_fc1.weight", .bf16, &.{ 4608, 4608 }));
    try t.expect(isRequantizedTowerSource("vision_tower.merger.linear_fc2.weight", .bf16, &.{ 2560, 4608 }));
    // Non-64-divisible fc2 stays BF16.
    try t.expect(!isRequantizedTowerSource("vision_tower.blocks.0.mlp.linear_fc2.weight", .bf16, &.{ 1152, 4304 }));

    var ok_shape = [_]c_int{ 192, 64 };
    const ok_hdr: safetensors.HeaderEntry = .{
        .key = "model.visual.blocks.0.attn.qkv.weight",
        .wire_dtype = .bf16,
        .dtype = .bfloat16,
        .shape = &ok_shape,
        .offset = 0,
        .nbytes = 24576,
    };
    try t.expect(isRequantizedTowerHeaderEntry(ok_hdr.key, &ok_hdr));

    // Under --vision-bf16, tower matrices stay resident and must pack into WeightArena slabs.
    vc.vision_bf16 = true;
    try t.expect(!isRequantizedTowerSource("model.visual.blocks.0.attn.qkv.weight", .bf16, &.{ 192, 64 }));
    try t.expect(!isRequantizedTowerSource("vision_tower.merger.linear_fc1.weight", .bf16, &.{ 4608, 4608 }));
    try t.expect(!isRequantizedTowerHeaderEntry(ok_hdr.key, &ok_hdr));
}

test "isStackedAffineProjection matches trunk_moe stacked affine tensors and excludes dense BF16, MXFP, STQ, and unstacked keys" {
    const t = std.testing;
    const stacked_projs = [_][]const u8{
        ".linear_attn.in_proj_qkv",
        ".linear_attn.in_proj_z",
        ".linear_attn.in_proj_a",
        ".linear_attn.in_proj_b",
        ".self_attn.q_proj",
        ".self_attn.k_proj",
        ".self_attn.v_proj",
        ".self_attn.indexer.index_qk_proj",
    };
    const prefixes = [_][]const u8{
        "model.layers.0",
        "language_model.model.layers.3",
        "language_model.mtp.layers.0",
    };
    var buf: [256]u8 = undefined;
    for (prefixes) |pref| {
        for (stacked_projs) |proj| {
            const w_key = try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ pref, proj });
            try t.expect(isStackedAffineProjection(w_key, .uint32));
            // Must NOT be transient (stays pinned via ownedRegionDeferredPin if an arch/layer keeps it live).
            try t.expect(!isTransientLoadedTensor(w_key, 2, .uint32, false));
            for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32, .uint8, .int8, .uint16 }) |dt| {
                try t.expect(!isStackedAffineProjection(w_key, dt));
            }
            for ([_][]const u8{ ".scales", ".biases" }) |suf| {
                const sb_key = try std.fmt.bufPrint(&buf, "{s}{s}{s}", .{ pref, proj, suf });
                for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
                    try t.expect(isStackedAffineProjection(sb_key, dt));
                }
                // BF16/F32 affine scales/biases stay pinned; F16 side tensors remain transient (narrowed on load).
                try t.expect(!isTransientLoadedTensor(sb_key, 2, .bfloat16, false));
                try t.expect(isTransientLoadedTensor(sb_key, 2, .float16, false));
                for ([_]mlx.mlx_dtype{ .uint8, .uint32, .uint16 }) |dt| {
                    try t.expect(!isStackedAffineProjection(sb_key, dt));
                }
            }
            for ([_][]const u8{ ".trellis", ".suh", ".svh" }) |suf| {
                const stq_key = try std.fmt.bufPrint(&buf, "{s}{s}{s}", .{ pref, proj, suf });
                try t.expect(!isStackedAffineProjection(stq_key, .uint16));
                try t.expect(!isStackedAffineProjection(stq_key, .float16));
            }
        }
    }

    const kept_keys = [_]struct { key: []const u8, dt: mlx.mlx_dtype }{
        .{ .key = "model.layers.0.linear_attn.out_proj.weight", .dt = .uint32 },
        .{ .key = "model.layers.0.linear_attn.out_proj.scales", .dt = .bfloat16 },
        .{ .key = "model.layers.3.self_attn.o_proj.weight", .dt = .uint32 },
        .{ .key = "model.layers.3.self_attn.o_proj.biases", .dt = .bfloat16 },
        .{ .key = "model.layers.0.mlp.shared_expert.gate_proj.weight", .dt = .uint32 },
        .{ .key = "model.layers.0.mlp.shared_expert.up_proj.weight", .dt = .uint32 },
        .{ .key = "model.layers.0.mlp.gate_proj.weight", .dt = .uint32 },
        .{ .key = "model.layers.0.mlp.up_proj.weight", .dt = .uint32 },
        .{ .key = "model.layers.0.mlp.switch_mlp.gate_proj.weight", .dt = .uint32 },
        .{ .key = "language_model.lm_head.weight", .dt = .uint32 },
    };
    for (kept_keys) |item| {
        try t.expect(!isStackedAffineProjection(item.key, item.dt));
    }
}

test "WeightArena.allocateRegionsUnpinned skips mlock, tracks spans/owned_bytes, and restores baseline on release" {
    const t = std.testing;
    const saved_mode = wired_pin.getMode();
    defer wired_pin.setMode(saved_mode);

    const Hook = struct {
        var lock_calls: std.atomic.Value(usize) = .init(0);
        var unlock_calls: std.atomic.Value(usize) = .init(0);
        fn lock(_: [*]const u8, _: usize) i32 {
            _ = lock_calls.fetchAdd(1, .acq_rel);
            return 0;
        }
        fn unlock(_: [*]const u8, _: usize) void {
            _ = unlock_calls.fetchAdd(1, .acq_rel);
        }
    };
    Hook.lock_calls.store(0, .release);
    Hook.unlock_calls.store(0, .release);
    wired_pin.setHooksForTest(Hook.lock, Hook.unlock);
    defer wired_pin.setHooksForTest(null, null);
    wired_pin.setMode(.on);

    const regions0 = ownedRegionCount();
    const owned0 = model.shared().owned_bytes.load(.monotonic);
    const pin0 = wired_pin.pinnedBytes();
    const unp0 = wired_pin.unpinnedBytes();

    // 1. Reserve multiple slots, allocate unpinned, verify writable slices + idempotency, and deinit cleanly.
    {
        var arena = WeightArena.init(t.allocator);
        defer arena.deinit();
        const s0 = try arena.reserve(100);
        const s1 = try arena.reserve(4096);
        const s2 = try arena.reserve(777);
        try t.expectEqual(@as(usize, 1), arena.slabs.items.len);
        try arena.allocateRegionsUnpinned();
        const reg0 = arena.slabs.items[0].region.?;
        try arena.allocateRegionsUnpinned(); // idempotent no-op for already-allocated slabs
        try t.expectEqual(reg0, arena.slabs.items[0].region.?);

        try t.expectEqual(wired_pin.PinState.none, reg0.pin_state);
        try t.expect(!reg0.wants_pin);
        try t.expectEqual(@as(usize, 0), Hook.lock_calls.load(.acquire));

        @memset(arena.sliceBytes(s0, 100), 0x11);
        @memset(arena.sliceBytes(s1, 4096), 0x22);
        @memset(arena.sliceBytes(s2, 777), 0x33);
        try t.expectEqual(@as(u8, 0x11), arena.sliceBytes(s0, 100)[99]);
        try t.expectEqual(@as(u8, 0x22), arena.sliceBytes(s1, 4096)[4095]);
        try t.expectEqual(@as(u8, 0x33), arena.sliceBytes(s2, 777)[776]);
    }
    try t.expectEqual(regions0, ownedRegionCount());
    try t.expectEqual(owned0, model.shared().owned_bytes.load(.monotonic));
    try t.expectEqual(@as(usize, 0), Hook.lock_calls.load(.acquire));
    try t.expectEqual(@as(usize, 0), Hook.unlock_calls.load(.acquire));
    try t.expectEqual(pin0, wired_pin.pinnedBytes());
    try t.expectEqual(unp0, wired_pin.unpinnedBytes());

    // 2. Track the unpinned slab in spans (matching `commitToEngine` region registration): verifies
    //    `ownedRegionCount`, `owned_bytes`, `ownsPointer`, immunity to `scheduleAsyncPin`/`joinAndPinPending`/
    //    `retryUnpinned`, and exact baseline restoration via `unmapRegion` with zero `mlock`/`munlock` calls.
    {
        var arena = WeightArena.init(t.allocator);
        defer arena.deinit();
        const s0 = try arena.reserve(1024);
        const s1 = try arena.reserve(8192);
        try arena.allocateRegionsUnpinned();
        const expected_len: usize = @intCast(expert_io.pageRoundUp(WeightArena.alignSize(1024) + WeightArena.alignSize(8192)));

        const reg = arena.slabs.items[0].region.?;
        try t.expectEqual(expected_len, reg.len);
        try trackRegion(reg);
        // Transfer cleanup ownership from `arena.deinit` to `unmapRegion` (as `commitToEngine` does).
        arena.slabs.items[0].region = null;
        defer unmapRegion(reg);

        try t.expectEqual(regions0 + 1, ownedRegionCount());
        try t.expectEqual(owned0 + expected_len, model.shared().owned_bytes.load(.monotonic));
        try t.expect(ownsPointer(reg.ptr + s0.offset));
        try t.expect(ownsPointer(reg.ptr + s1.offset));

        // Under `--wired on`, async pin / join / retry must NEVER touch unpinned slabs.
        scheduleAsyncPin();
        joinAndPinPending();
        retryUnpinned();
        try t.expectEqual(wired_pin.PinState.none, reg.pin_state);
        try t.expect(!reg.wants_pin);
        try t.expectEqual(@as(usize, 0), Hook.lock_calls.load(.acquire));
        try t.expectEqual(pin0, wired_pin.pinnedBytes());
        try t.expectEqual(unp0, wired_pin.unpinnedBytes());
    }
    try t.expectEqual(regions0, ownedRegionCount());
    try t.expectEqual(owned0, model.shared().owned_bytes.load(.monotonic));
    try t.expectEqual(@as(usize, 0), Hook.lock_calls.load(.acquire));
    try t.expectEqual(@as(usize, 0), Hook.unlock_calls.load(.acquire));
    try t.expectEqual(pin0, wired_pin.pinnedBytes());
    try t.expectEqual(unp0, wired_pin.unpinnedBytes());

    // 3. `ownedRegionUnpinned` overflow guard and `ownInPlaceBatchUnpinned` host no-op paths.
    try @import("test_expect.zig").expectError(error.OutOfMemory, ownedRegionUnpinned(std.math.maxInt(usize)));
    try ownInPlaceBatchUnpinned(t.allocator, &.{});
    try ownInPlaceBatchUnpinned(t.allocator, &.{.{ .ctx = null }});
    try t.expectEqual(regions0, ownedRegionCount());
    try t.expectEqual(owned0, model.shared().owned_bytes.load(.monotonic));
    try t.expectEqual(@as(usize, 0), Hook.lock_calls.load(.acquire));
    try t.expectEqual(@as(usize, 0), Hook.unlock_calls.load(.acquire));
}

test "model_weights SUSHI_TIMELINE_MEM and SUSHI_MEM_GUARD track weight regions and catch double-unmap" {
    const t = std.testing;
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();

    var path_buf: [512]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/weights_mem.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    try timeline.openPathForTest(full);
    timeline.setMemTraceForTest(true);
    timeline.setMemGuardForTest(true);
    timeline.resetGuardFaultCountForTest();
    defer {
        timeline.setMemGuardForTest(false);
        timeline.resetGuardFaultCountForTest();
        timeline.closeForTest();
    }

    const owned0 = model.shared().owned_bytes.load(.monotonic);
    const wp0 = wired_pin.weightsPinnedBytes();
    const wu0 = wired_pin.weightsUnpinnedBytes();

    const reg = try ownedRegionUnpinned(4096);
    const reg_len = reg.len;
    try trackRegion(reg);
    try t.expectEqual(owned0 + reg_len, model.shared().owned_bytes.load(.monotonic));
    try t.expectEqual(wp0, wired_pin.weightsPinnedBytes());
    try t.expectEqual(wu0 + reg_len, wired_pin.weightsUnpinnedBytes());

    // First unmap releases cleanly and restores all counters.
    unmapRegion(reg);
    try t.expectEqual(owned0, model.shared().owned_bytes.load(.monotonic));
    try t.expectEqual(wu0, wired_pin.weightsUnpinnedBytes());
    try t.expectEqual(@as(u64, 0), timeline.guardFaultCount());

    // Synthetic double-unmap must be caught by SUSHI_MEM_GUARD without corrupting owned_bytes or crashing.
    unmapRegion(reg);
    try t.expectEqual(owned0, model.shared().owned_bytes.load(.monotonic));
    try t.expectEqual(@as(u64, 1), timeline.guardFaultCount());

    timeline.flush();
    const data = try tmp_dir.dir.readFileAlloc(io, "weights_mem.jsonl", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(data);
    try t.expect(std.mem.indexOf(u8, data, "\"tag\":\"weight_unpinned\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"op\":\"alloc\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"op\":\"unmap\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"op\":\"guard_fault\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"reason\":\"double_free\"") != null);
}

test "mem guard: SUSHI_MEM_GUARD catches Cooler double-free, UAF, and GPU async UAF and logs JSONL guard_faults" {
    const testing = std.testing;

    var tmp_dir = testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir_path);
    var path_buf: [512]u8 = undefined;
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/mem_guard.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    try timeline.openPathForTest(full);
    defer timeline.closeForTest();

    // Verify cross-unit MemCounters ABI works cleanly on host tier (zero GPU).
    const mc = core.memCounters();
    try testing.expectEqual(core.poolLive(), mc.pool_live);
    try testing.expectEqual(core.poolRequested(), mc.pool_requested);
    try testing.expectEqual(core.mappedRetired(), mc.mapped_retired);
    try testing.expectEqual(core.liveArrays(), mc.live_arrays);
    try testing.expectEqual(core.arenaHwm(), mc.arena_hwm);

    // Run full synthetic guard self-test inside the Cooler unit.
    try testing.expectEqual(@as(u32, 0), core.runMemGuardSelfTest());
    timeline.flush();
    try testing.expectEqual(@as(u64, 0), timeline.droppedCount());

    const data = try tmp_dir.dir.readFileAlloc(io, "mem_guard.jsonl", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(data);

    var lines: usize = 0;
    var has_double_free = false;
    var has_uaf = false;
    var has_gpu_async_uaf = false;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try testing.expectEqualStrings("mem", obj.get("lane").?.string);
        try testing.expectEqualStrings("mem.life", obj.get("event").?.string);
        const meta = obj.get("meta").?.object;
        try testing.expectEqualStrings("guard_fault", meta.get("op").?.string);
        const reason = meta.get("reason").?.string;
        if (std.mem.eql(u8, reason, "double_free")) has_double_free = true;
        if (std.mem.eql(u8, reason, "use_after_free")) has_uaf = true;
        if (std.mem.eql(u8, reason, "gpu_async_uaf")) has_gpu_async_uaf = true;
        lines += 1;
    }
    try testing.expectEqual(@as(usize, 9), lines);
    try testing.expect(has_double_free);
    try testing.expect(has_uaf);
    try testing.expect(has_gpu_async_uaf);
}

test "mem guard deep: SUSHI_MEM_GUARD=2 catches redzone_corrupt, waf_gpu, mem.bind, and residency_unmap_race" {
    const testing = std.testing;

    var tmp_dir = testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir_path);
    var path_buf: [512]u8 = undefined;
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/mem_guard_deep.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    const prev_level = timeline.memGuardLevel();
    try timeline.openPathForTest(full);
    defer {
        timeline.setMemGuardLevelForTest(prev_level);
        timeline.resetGuardFaultCountForTest();
        timeline.closeForTest();
    }

    // 1. Run full Cooler deep guard self-test (redzone_corrupt, waf_gpu, mem.bind, residency_unmap_race).
    try testing.expectEqual(@as(u32, 0), core.runMemGuardDeepSelfTest());

    // 2. Verify MappedRegion pin_busy unmap race guard (level 0/1 off, level 2 catches pin_busy=true).
    var fake_page: [64]u8 align(std.heap.page_size_min) = @splat(0);
    var fake_reg: MappedRegion = .{
        .ptr = &fake_page,
        .len = fake_page.len,
        .pin_busy = true,
    };
    timeline.resetGuardFaultCountForTest();
    timeline.setMemGuardLevelForTest(0);
    try testing.expect(checkRegionUnmapGuard(&fake_reg, @returnAddress()));
    timeline.setMemGuardLevelForTest(1);
    try testing.expect(checkRegionUnmapGuard(&fake_reg, @returnAddress()));
    try testing.expectEqual(@as(u64, 0), timeline.guardFaultCount());

    timeline.setMemGuardLevelForTest(2);
    try testing.expect(!checkRegionUnmapGuard(&fake_reg, @returnAddress()));
    try testing.expectEqual(@as(u64, 1), timeline.guardFaultCount());
    fake_reg.pin_busy = false;
    try testing.expect(checkRegionUnmapGuard(&fake_reg, @returnAddress()));
    try testing.expectEqual(@as(u64, 1), timeline.guardFaultCount());

    timeline.flush();
    try testing.expectEqual(@as(u64, 0), timeline.droppedCount());

    const data = try tmp_dir.dir.readFileAlloc(io, "mem_guard_deep.jsonl", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(data);

    var has_redzone = false;
    var has_move_redzone = false;
    var has_waf = false;
    var has_bind = false;
    var has_res_add = false;
    var has_res_rem = false;
    var has_res_commit = false;
    var has_slab_race = false;
    var has_region_race = false;

    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        const ev = obj.get("event").?.string;
        const meta = obj.get("meta").?.object;
        if (std.mem.eql(u8, ev, "mem.bind")) {
            has_bind = true;
            try testing.expectEqual(@as(i64, 77), meta.get("cb_seq").?.integer);
            try testing.expectEqual(@as(i64, 2), meta.get("level").?.integer);
            try testing.expectEqual(@as(i64, 3), meta.get("dispatch").?.integer);
            try testing.expectEqual(@as(i64, 1), meta.get("slot").?.integer);
            try testing.expectEqualStrings("sushi_test_gemm_nax", meta.get("kernel").?.string);
            try testing.expectEqualStrings("w", meta.get("rw").?.string);
            try testing.expectEqual(false, meta.get("inplace").?.bool);
        } else if (std.mem.eql(u8, ev, "mem.life")) {
            const op = meta.get("op").?.string;
            if (std.mem.eql(u8, op, "residency_add")) has_res_add = true;
            if (std.mem.eql(u8, op, "residency_remove")) has_res_rem = true;
            if (std.mem.eql(u8, op, "commit_resident")) has_res_commit = true;
            if (std.mem.eql(u8, op, "guard_fault")) {
                const reason = meta.get("reason").?.string;
                const tag = meta.get("tag").?.string;
                if (std.mem.eql(u8, reason, "redzone_corrupt")) {
                    const off = meta.get("offset").?.integer;
                    if (off == 269) {
                        has_redzone = true;
                    } else if (off == 263) {
                        has_move_redzone = true;
                    } else {
                        return error.TestUnexpectedResult;
                    }
                    try testing.expect(meta.get("expected") != null);
                    try testing.expect(meta.get("actual") != null);
                } else if (std.mem.eql(u8, reason, "waf_gpu")) {
                    has_waf = true;
                    try testing.expectEqual(@as(i64, 16384 - 16), meta.get("offset").?.integer);
                    try testing.expectEqual(@as(i64, 0x7FC0DEAD), meta.get("expected").?.integer);
                    try testing.expectEqual(@as(i64, 0x12345678), meta.get("actual").?.integer);
                } else if (std.mem.eql(u8, reason, "residency_unmap_race")) {
                    if (std.mem.eql(u8, tag, "mapped_slab")) has_slab_race = true;
                    if (std.mem.eql(u8, tag, "weight_region")) has_region_race = true;
                }
            }
        }
    }
    try testing.expect(has_redzone);
    try testing.expect(has_move_redzone);
    try testing.expect(has_waf);
    try testing.expect(has_bind);
    try testing.expect(has_res_add);
    try testing.expect(has_res_rem);
    try testing.expect(has_res_commit);
    try testing.expect(has_slab_race);
    try testing.expect(has_region_race);
}
