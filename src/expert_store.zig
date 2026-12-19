const std = @import("std");
const kv_quant_config = @import("kv_quant_config.zig");
const test_note = @import("test_note.zig");
const io_mod = @import("expert_io.zig");
const arch_config = @import("arch/config.zig");
const expert_drop = @import("expert_drop.zig");
const expert_usage = @import("expert_usage.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const expectError = @import("test_expect.zig").expectError;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
pub const expert_exl3 = @import("sushi_exl3").format;
const pack = @import("sushi_exl3").pack;
const gl = @import("sushi_exl3").group_layout;

/// The per-expert rate and offset table a rate-grouped layer keeps beside its stored banks. A group's gate trellis
/// carries it, with the group's expert count as its leading dimension.
pub fn rateGroupMetaBytes(key: []const u8, experts: u64) u64 {
    if (std.mem.indexOf(u8, key, "gate_proj.g") == null or !std.mem.endsWith(u8, key, ".trellis")) return 0;
    return experts * rate_group_meta_bytes;
}

/// What a streamed store bills beyond its mean expert.
pub const StoreShape = struct {
    pair1_slabs: ?@import("pair1_slots.zig").Slabs = null,
    /// The least a layer's cache can hold: one expert of every rate group, in the widest grouped layer.
    layer_floor_bytes: u64 = 0,
    /// The engine keeps one union workspace for the grouped layers and one for the uniform ones.
    union_sets: u8 = 1,
    /// Each grouped layer's union `Ragged` meta table.
    union_meta_bytes: u64 = 0,
    /// Every routed expert with each layer's cache meta table, when every routed layer is rate-grouped; else 0. A
    /// budget that holds it beside the trunk serves the pack resident (`expert_plan.budgetLedger`).
    all_bytes: u64 = 0,
    /// MLX's freed-buffer pool, capped for the load and billed beside the resident terms (`Config.expertPoolBytes`).
    pool_bytes: u64 = 0,
    /// The scale vectors of every expert of the rate-grouped layers: what `expert_stream.KeptScales` holds at most.
    scale_bytes: u64 = 0,
    /// `scale_bytes` where the load keeps them in host memory (`Config.expertKeepsScales`), billed beside the cache.
    kept_bytes: u64 = 0,
};

pub const TpMoeSlice = struct { lo: u32, hi: u32, grains: u32 };

pub const Geometry = struct {
    layers: u16,
    experts: u16,
    hidden: u32,
    intermediate: u32,
    /// Absolute layer at which routed expert banks begin; earlier layers stay
    /// addressable but get no bank (dense prefix).
    first_moe_layer: u16 = 0,
    /// Exclusive upper bound on routed expert layers (`[first_moe_layer .. moeEnd())`);
    /// null defaults to `layers` (no trailing dense layers).
    last_moe_layer_excl: ?u16 = null,
    /// Exact count of routed MoE layers when MoE blocks are non-contiguous inside `[first_moe_layer .. moeEnd())`.
    moe_layer_count: ?u16 = null,
    /// The arch never asks one route for more distinct experts than a layer's cache holds (it routes in groups of at
    /// most the cache's slots): the store keeps no union workspace and the fill peak is the cache's.
    union_within_cache: bool = false,
    /// The fused BF16 banks' tensor names: `<prefix><layer>.mlp.experts.{gate_up,down}_proj` (Qwen's checkpoint by
    /// default; Hy4-Flash's is `model.layers.`).
    fused_prefix: []const u8 = "model.language_model.layers.",
    /// EXL3 halfwords per packed tile (K = n/16); ignored by every other layout.
    exl3_n: u32 = 64,
    /// The bank rates the config names decoders for (`Spec.rates`); null admits any up to `exl3_n`.
    exl3_rates: ?u128 = null,
    shape: StoreShape = .{},
    /// `--drop-expert`: experts a layer left unloaded, and which they are (`drop.n == drop_n`; the store refuses one
    /// without the other).
    drop_n: u16 = 0,
    drop: ?*const expert_drop.DropSet = null,
    /// `expert_quant.tile_order`: the order the pack's routed trellis tensors are stored in.
    tile_order: expert_exl3.TileOrder = .pack,
    /// When set, the shard holds unsplit routed experts and the store slices `[lo, hi)` of `grains` on the fly.
    tp_moe_slice: ?TpMoeSlice = null,

    /// Exclusive upper bound on routed MoE layers (`last_moe_layer_excl orelse layers`).
    pub fn moeEnd(self: Geometry) u16 {
        return self.last_moe_layer_excl orelse self.layers;
    }

    /// True when `layer` carries routed expert banks (`first_moe_layer <= layer < moeEnd()`).
    pub fn isMoeLayer(self: Geometry, layer: u16) bool {
        return layer < self.layers and layer >= self.first_moe_layer and layer < self.moeEnd();
    }

    /// Routed experts a layer that can still be picked.
    pub fn kept(self: Geometry) u16 {
        return self.experts - self.drop_n;
    }
};

pub const SourceSpan = pack.SourceSpan;

pub const QuantGeom = kv_quant_config.QuantGeom;
pub const affineBitsFromPacked = kv_quant_config.affineBitsFromPacked;
pub const affineGroupFromScales = kv_quant_config.affineGroupFromScales;
pub const affineGeomFromShapes = kv_quant_config.affineGeomFromShapes;

/// Native MiMo MXFP4 is a biasless packed pair, not affine quantization:
/// U32 weights carry four-bit values and U8 e8m0 scales cover groups of 32.
/// Keep this proof at the store boundary so a same-shaped affine tensor cannot
/// silently enter the native byte-preserving path.
pub fn mxfp4GeomFromShapes(
    w_cols: u64,
    s_cols: u64,
    in_dim: u64,
    weight_dtype: io_mod.Dtype,
    scale_dtype: io_mod.Dtype,
    bias_present: bool,
) ?QuantGeom {
    if (bias_present or weight_dtype != .u32 or scale_dtype != .u8) return null;
    const geom = affineGeomFromShapes(w_cols, s_cols, in_dim) orelse return null;
    if (geom.bits != 4 or geom.group_size != 32) return null;
    return geom;
}

fn expertSourceOf(model_type: []const u8) arch_config.ExpertSource {
    return (arch_config.servedFactsOfType(model_type) orelse return .none).expert_source;
}

pub fn isExpertStreamingArch(model_type: []const u8) bool {
    return expertSourceOf(model_type) != .none;
}

/// Routed experts are leading-index banks or individual source tensors.
/// Both MXFP4 layouts use nine component ids with three absent bias slots; GLM's
/// FP8 source keeps e4m3 weights and their f32 block-128 `weight_scale_inv` grids.
/// `bf16_split` holds three separate 3D BF16 banks (`model.layers.L.moe.{gate,up,down}_proj.weight`).
/// `mxfp4_w123` is `mxfp4_individual` under DeepSeek's names (`layers.L.ffn.experts.E.w1|w3|w2`, `.scale`),
/// with routed experts in every layer.
/// `mxfp4_w12` and `mxfp4_w12_ragged` are two-matrix MXFP4 routed experts (`layers.S.experts.E.w{1,2}.weight`
/// or compacted ragged `layers.S.experts.expert_h` + `.offsets`).
pub const Layout = enum { bf16_individual, bf16_fused, bf16_split, quantized_split, exl3_k4, mxfp4_split, mxfp4_individual, mxfp4_w123, mxfp4_w12, mxfp4_w12_ragged, fp8_individual, pair1_w12 };

pub const Component = pack.Component;
pub const component_count = pack.component_count;
pub const Projection = pack.Projection;
pub const Part = pack.Part;
pub const projectionOf = pack.projectionOf;
pub const partOf = pack.partOf;
pub const weightOf = pack.weightOf;
pub const scalesOf = pack.scalesOf;
pub const biasesOf = pack.biasesOf;

/// The affine routed-bank nesting (qwen4 packs only).
const AFFINE_PREFIX = "language_model.model.layers.";

pub fn tensorKey(buf: []u8, layer: u16, c: Component) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{d}.mlp.switch_mlp.{s}_proj.{s}", .{
        AFFINE_PREFIX,
        layer,
        @tagName(projectionOf(c)),
        @tagName(partOf(c)),
    });
}

pub const exl3TensorKey = pack.exl3TensorKey;
const exl3TensorKeyWithPrefix = pack.exl3TensorKeyWithPrefix;

/// Concrete read-only view over either a parsed JSON `weight_map` (`std.json.ObjectMap`)
/// or a `CheckpointCatalog`'s `weight_map` (`std.StringHashMapUnmanaged([]const u8)`).
pub const WeightMap = union(enum) {
    json: *const std.json.ObjectMap,
    catalog: *const std.StringHashMapUnmanaged([]const u8),

    pub const Entry = struct {
        key: []const u8,
        value: ?[]const u8,
    };

    pub const Iterator = union(enum) {
        json: std.json.ObjectMap.Iterator,
        catalog: std.StringHashMapUnmanaged([]const u8).Iterator,

        pub fn next(self: *Iterator) ?Entry {
            return switch (self.*) {
                .json => |*it| if (it.next()) |e| .{
                    .key = e.key_ptr.*,
                    .value = if (e.value_ptr.* == .string) e.value_ptr.string else null,
                } else null,
                .catalog => |*it| if (it.next()) |e| .{
                    .key = e.key_ptr.*,
                    .value = e.value_ptr.*,
                } else null,
            };
        }
    };

    pub fn fromJson(map: *const std.json.ObjectMap) WeightMap {
        return .{ .json = map };
    }

    pub fn fromCatalog(map: *const std.StringHashMapUnmanaged([]const u8)) WeightMap {
        return .{ .catalog = map };
    }

    pub fn contains(self: WeightMap, key: []const u8) bool {
        return switch (self) {
            .json => |m| m.get(key) != null,
            .catalog => |m| m.get(key) != null,
        };
    }

    pub fn getString(self: WeightMap, key: []const u8) ?[]const u8 {
        return switch (self) {
            .json => |m| if (m.get(key)) |v| (if (v == .string) v.string else null) else null,
            .catalog => |m| m.get(key),
        };
    }

    pub fn iterator(self: WeightMap) Iterator {
        return switch (self) {
            .json => |m| .{ .json = m.iterator() },
            .catalog => |m| .{ .catalog = m.iterator() },
        };
    }
};

fn stringAt(map: WeightMap, key: []const u8) bool {
    return map.getString(key) != null;
}

fn rejectExl3RateGroups(map: WeightMap) !void {
    var it = map.iterator();
    while (it.next()) |entry| {
        const key = entry.key;
        if (std.mem.indexOf(u8, key, ".mlp.switch_mlp.") == null) continue;
        var parts = std.mem.splitScalar(u8, key, '.');
        while (parts.next()) |part| {
            if (part.len > 1 and part[0] == 'g' and decimalU16(part[1..]) != null)
                return error.Exl3RateGroupsStreamingUnsupported;
        }
    }
}

pub fn streamingLayoutOfCatalog(catalog: *const CheckpointCatalog, model_type: []const u8, layers: u16, first_moe_layer: u16) !Layout {
    return streamingLayoutOfCatalogRange(catalog, model_type, layers, first_moe_layer, null);
}

pub fn streamingLayoutOfCatalogRange(catalog: *const CheckpointCatalog, model_type: []const u8, layers: u16, first_moe_layer: u16, last_moe_layer_excl: ?u16) !Layout {
    if (!catalog.has_index) return if (catalog.index_raw != null) error.InvalidSafetensorsIndex else error.FileNotFound;
    const wm = WeightMap.fromCatalog(&catalog.weight_map);
    if (!(arch_config.servedFactsOfType(model_type) orelse arch_config.Facts{}).streams_rate_groups)
        try rejectExl3RateGroups(wm);
    return layoutOfWeightMapRange(model_type, wm, layers, first_moe_layer, last_moe_layer_excl) orelse
        error.ExpertStreamingUnsupportedLayout;
}

pub fn streamingLayoutOfDir(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16, first_moe_layer: u16) !Layout {
    return streamingLayoutOfDirRange(allocator, io, model_type, model_dir, layers, first_moe_layer, null);
}

pub fn streamingLayoutOfDirRange(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16, first_moe_layer: u16, last_moe_layer_excl: ?u16) !Layout {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return streamingLayoutOfCatalogRange(cat, model_type, layers, first_moe_layer, last_moe_layer_excl);
    }
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{});
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 * 1024 * 1024)) catch |err| switch (err) {
        error.FileNotFound => try dir.readFileAlloc(io, "consolidated.safetensors.index.json", allocator, .limited(64 * 1024 * 1024)),
        else => return err,
    };
    defer allocator.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensorsIndex;
    const map = parsed.value.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
    if (map != .object) return error.InvalidSafetensorsIndex;
    const wm = WeightMap.fromJson(&map.object);
    if (!(arch_config.servedFactsOfType(model_type) orelse arch_config.Facts{}).streams_rate_groups) try rejectExl3RateGroups(wm);
    return layoutOfWeightMapRange(model_type, wm, layers, first_moe_layer, last_moe_layer_excl) orelse error.ExpertStreamingUnsupportedLayout;
}

pub fn fusedTensorKey(buf: []u8, layer: u16, down: bool) ![]const u8 {
    return std.fmt.bufPrint(buf, "model.language_model.layers.{d}.mlp.experts.{s}", .{
        layer,
        if (down) "down_proj" else "gate_up_proj",
    });
}

/// Three-bank BF16 routed expert weight key: `model.layers.{L}.moe.{gate,up,down}_proj.weight`.
pub fn splitBf16TensorKey(buf: []u8, layer: u16, projection: Projection) ![]const u8 {
    return std.fmt.bufPrint(buf, "model.layers.{d}.moe.{s}_proj.weight", .{
        layer,
        @tagName(projection),
    });
}

pub fn mxfp4TensorKey(buf: []u8, layer: u16, projection: Projection, part: Part) ![]const u8 {
    if (part == .biases) return error.Mxfp4BiasUnsupported;
    return std.fmt.bufPrint(buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.{s}", .{
        layer,
        @tagName(projection),
        @tagName(part),
    });
}

/// Native MiMo source tensors are one expert per tensor. Their packed U8
/// weight bytes are relabelled as U32 by the loader; no payload conversion is
/// needed. The source uses `weight_scale`, not the FP8 trunk's `weight_scale_inv`.
pub fn mxfp4IndividualTensorKey(
    buf: []u8,
    layer: u16,
    expert: u16,
    projection: Projection,
    part: Part,
) ![]const u8 {
    const suffix = switch (part) {
        .weight => "weight",
        .scales => "weight_scale",
        .biases => return error.Mxfp4BiasUnsupported,
    };
    return std.fmt.bufPrint(buf, "model.layers.{d}.mlp.experts.{d}.{s}_proj.{s}", .{
        layer,
        expert,
        @tagName(projection),
        suffix,
    });
}

fn isMxfp4Layout(layout: Layout) bool {
    return layout == .mxfp4_split or layout == .mxfp4_individual or layout == .mxfp4_w123;
}

/// DeepSeek's routed expert tensors: gate is `w1`, up `w3`, down `w2`; the scale leaf is `scale`.
pub fn mxfp4W123TensorKey(buf: []u8, layer: u16, expert: u16, projection: Projection, part: Part) ![]const u8 {
    const leaf = switch (part) {
        .weight => "weight",
        .scales => "scale",
        .biases => return error.Mxfp4BiasUnsupported,
    };
    const w: u8 = switch (projection) {
        .gate => '1',
        .up => '3',
        .down => '2',
    };
    return std.fmt.bufPrint(buf, "layers.{d}.ffn.experts.{d}.w{c}.{s}", .{ layer, expert, w, leaf });
}

fn individualKey(layout: Layout, buf: []u8, layer: u16, expert: u16, projection: Projection, part: Part) ![]const u8 {
    return if (layout == .mxfp4_w123)
        mxfp4W123TensorKey(buf, layer, expert, projection, part)
    else
        mxfp4IndividualTensorKey(buf, layer, expert, projection, part);
}

fn parseW123Key(key: []const u8) Mxfp4IndividualKeyParse {
    const prefix = "layers.";
    if (!std.mem.startsWith(u8, key, prefix)) return .not_family;
    var parts = std.mem.splitScalar(u8, key[prefix.len..], '.');
    const layer = decimalU16(parts.next() orelse return .not_family) orelse return .not_family;
    if (!std.mem.eql(u8, parts.next() orelse return .not_family, "ffn")) return .not_family;
    if (!std.mem.eql(u8, parts.next() orelse return .not_family, "experts")) return .not_family;
    const expert = decimalU16(parts.next() orelse return .not_family) orelse return .not_family;
    const name = parts.next() orelse return .malformed;
    const projection: Projection = if (std.mem.eql(u8, name, "w1")) .gate else if (std.mem.eql(u8, name, "w3")) .up else if (std.mem.eql(u8, name, "w2")) .down else return .malformed;
    const leaf = parts.next() orelse return .malformed;
    if (parts.next() != null) return .malformed;
    const part: Part = if (std.mem.eql(u8, leaf, "weight")) .weight else if (std.mem.eql(u8, leaf, "scale")) .scales else return .malformed;
    return .{ .valid = .{ .layer = layer, .expert = expert, .projection = projection, .part = part } };
}

fn parseIndividualKey(layout: Layout, key: []const u8) Mxfp4IndividualKeyParse {
    return if (layout == .mxfp4_w123) parseW123Key(key) else parseMxfp4IndividualKey(key);
}

const ParsedMxfp4IndividualKey = struct {
    layer: u16,
    expert: u16,
    projection: Projection,
    part: Part,
};

const Mxfp4IndividualKeyParse = union(enum) {
    not_family,
    malformed,
    valid: ParsedMxfp4IndividualKey,
};

fn decimalU16(text: []const u8) ?u16 {
    if (text.len == 0) return null;
    for (text) |byte| {
        if (!std.ascii.isDigit(byte)) return null;
    }
    return std.fmt.parseInt(u16, text, 10) catch null;
}

fn parseMxfp4IndividualKey(key: []const u8) Mxfp4IndividualKeyParse {
    const prefix = "model.layers.";
    if (!std.mem.startsWith(u8, key, prefix)) return .not_family;
    const after_prefix = key[prefix.len..];
    const layer_dot = std.mem.indexOfScalar(u8, after_prefix, '.') orelse return .not_family;
    const layer_text = after_prefix[0..layer_dot];
    if (layer_text.len != 0 and (layer_text[0] == '-' or layer_text[0] == '+')) return .malformed;
    if (layer_text.len == 0 or !std.ascii.isDigit(layer_text[0])) return .not_family;
    const layer = decimalU16(layer_text) orelse return .malformed;

    const experts_prefix = "mlp.experts.";
    const after_layer = after_prefix[layer_dot + 1 ..];
    if (!std.mem.startsWith(u8, after_layer, experts_prefix)) return .not_family;
    const after_experts = after_layer[experts_prefix.len..];
    // The dense fused expert format has no numeric expert component. It is a
    // different family, not malformed individual source metadata.
    if (after_experts.len != 0 and (after_experts[0] == '-' or after_experts[0] == '+')) return .malformed;
    if (after_experts.len == 0 or !std.ascii.isDigit(after_experts[0])) return .not_family;
    const expert_dot = std.mem.indexOfScalar(u8, after_experts, '.') orelse return .malformed;
    const expert = decimalU16(after_experts[0..expert_dot]) orelse return .malformed;
    const tail = after_experts[expert_dot + 1 ..];

    const projection: Projection = if (std.mem.startsWith(u8, tail, "gate_proj."))
        .gate
    else if (std.mem.startsWith(u8, tail, "up_proj."))
        .up
    else if (std.mem.startsWith(u8, tail, "down_proj."))
        .down
    else
        return .malformed;
    const suffix = tail[(switch (projection) {
        .gate => "gate_proj.".len,
        .up => "up_proj.".len,
        .down => "down_proj.".len,
    })..];
    const part: Part = if (std.mem.eql(u8, suffix, "weight"))
        .weight
    else if (std.mem.eql(u8, suffix, "weight_scale"))
        .scales
    else
        return .malformed;
    return .{ .valid = .{ .layer = layer, .expert = expert, .projection = projection, .part = part } };
}

pub fn bf16IndividualTensorKey(buf: []u8, layer: u16, expert: u16, projection: Projection) ![]const u8 {
    return std.fmt.bufPrint(buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}_proj.weight", .{ layer, expert, @tagName(projection) });
}

/// GLM's individual experts: `.weight` alone (BF16 source) or with `.weight_scale_inv` (FP8 source).
fn parseBf16IndividualKey(key: []const u8) Mxfp4IndividualKeyParse {
    const prefix = "model.language_model.layers.";
    if (!std.mem.startsWith(u8, key, prefix) or std.mem.indexOf(u8, key, ".mlp.experts.") == null) return .not_family;
    var parts = std.mem.splitScalar(u8, key[prefix.len..], '.');
    const layer = decimalU16(parts.next() orelse return .malformed) orelse return .malformed;
    if (!std.mem.eql(u8, parts.next() orelse return .malformed, "mlp")) return .malformed;
    if (!std.mem.eql(u8, parts.next() orelse return .malformed, "experts")) return .malformed;
    const expert = decimalU16(parts.next() orelse return .malformed) orelse return .malformed;
    const name = parts.next() orelse return .malformed;
    const projection: Projection = if (std.mem.eql(u8, name, "gate_proj")) .gate else if (std.mem.eql(u8, name, "up_proj")) .up else if (std.mem.eql(u8, name, "down_proj")) .down else return .malformed;
    const leaf = parts.next() orelse return .malformed;
    if (parts.next() != null) return .malformed;
    const part: Part = if (std.mem.eql(u8, leaf, "weight")) .weight else if (std.mem.eql(u8, leaf, "weight_scale_inv")) .scales else return .malformed;
    return .{ .valid = .{ .layer = layer, .expert = expert, .projection = projection, .part = part } };
}

fn fp8ScaleKey(buf: []u8, layer: u16, expert: u16, projection: Projection) ![]const u8 {
    return std.fmt.bufPrint(buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}_proj.weight_scale_inv", .{ layer, expert, @tagName(projection) });
}

fn hasFp8ScaleKey(map: WeightMap) bool {
    var it = map.iterator();
    while (it.next()) |entry| switch (parseBf16IndividualKey(entry.key)) {
        .valid => |k| if (k.part == .scales) return true,
        else => {},
    };
    return false;
}

fn validateBf16IndividualMap(map: WeightMap, layers: u16, first: u16, moe_end: u16, experts: ?u16, fp8: bool) !void {
    if (moe_end > layers or first >= moe_end) return error.InvalidExpertGeometry;
    var count: u32 = 0;
    var it = map.iterator();
    while (it.next()) |entry| {
        switch (parseBf16IndividualKey(entry.key)) {
            .not_family => {
                if (std.mem.indexOf(u8, entry.key, ".mlp.switch_mlp.") != null) return error.MixedExpertBankGeometry;
            },
            .malformed => return error.InvalidExpertTensor,
            .valid => |key| {
                if (key.part == .scales and !fp8) return error.InvalidExpertTensor;
                if (key.layer < first or (key.layer >= moe_end and key.layer < layers) or key.layer > layers) return error.ExpertLayerOutOfRange;
                if (experts) |n| if (key.expert >= n) return error.ExpertOutOfRange;
                if (entry.value == null) return error.InvalidSafetensorsIndex;
                // The next layer is the optional MTP head, outside the trunk's store.
                if (key.layer < moe_end) count = @max(count, @as(u32, key.expert) + 1);
            },
        }
    }
    if (experts) |n| count = n;
    if (count == 0 or count > std.math.maxInt(u16)) return error.MissingExpertTensor;
    var buf: [192]u8 = undefined;
    for (first..moe_end) |layer| {
        for (0..count) |expert| {
            for ([_]Projection{ .gate, .up, .down }) |projection| {
                const key = try bf16IndividualTensorKey(&buf, @intCast(layer), @intCast(expert), projection);
                if (!stringAt(map, key)) return error.MissingExpertTensor;
                if (fp8 and !stringAt(map, try fp8ScaleKey(&buf, @intCast(layer), @intCast(expert), projection))) return error.MissingExpertTensor;
            }
        }
    }
}

fn populateBf16IndividualStore(
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    files: *std.ArrayList(SourceFile),
    store: *QuantStore,
    open_fds: bool,
) !void {
    const g = store.geometry;
    const moe_end = g.moeEnd();
    const fp8 = store.layout == .fp8_individual;
    try validateBf16IndividualMap(WeightMap.fromCatalog(&catalog.weight_map), g.layers, g.first_moe_layer, moe_end, g.experts, fp8);
    if (fp8 and (g.hidden % 128 != 0 or g.intermediate % 128 != 0)) return error.InvalidExpertGeometry;
    var buf: [192]u8 = undefined;
    for (g.first_moe_layer..moe_end) |layer| {
        for (0..g.experts) |expert| {
            for ([_]Projection{ .gate, .up, .down }) |projection| {
                const rows = if (projection == .down) g.hidden else g.intermediate;
                const cols = if (projection == .down) g.intermediate else g.hidden;
                const parts: []const Part = if (fp8) &.{ .weight, .scales } else &.{.weight};
                for (parts) |part| {
                    const key = if (part == .weight)
                        try bf16IndividualTensorKey(&buf, @intCast(layer), @intCast(expert), projection)
                    else
                        try fp8ScaleKey(&buf, @intCast(layer), @intCast(expert), projection);
                    const shard_name = catalog.weight_map.get(key) orelse return error.MissingExpertTensor;
                    const file = try openSource(allocator, files, catalog, shard_name, open_fds);
                    const region = try catalogTensorRegion(catalog, shard_name, key);
                    const shape: [2]u32 = if (part == .weight) .{ rows, cols } else .{ rows / 128, cols / 128 };
                    const dtype: io_mod.Dtype = if (part == .scales) .f32 else if (fp8) .f8e4m3 else .bf16;
                    const elem: u64 = if (part == .scales) 4 else if (fp8) 1 else 2;
                    const bytes = try std.math.mul(u64, try std.math.mul(u64, shape[0], shape[1]), elem);
                    if (region.dtype != dtype or region.rank != 2 or region.shape[0] != shape[0] or region.shape[1] != shape[1] or region.tensor_bytes != bytes) return error.InvalidExpertTensor;
                    const c = if (part == .weight) weightOf(projection) else scalesOf(projection);
                    const ci = @backingInt(c);
                    store.rows[ci] = shape[0];
                    store.cols[ci] = shape[1];
                    store.dtypes[ci] = dtype;
                    store.slot_bytes[ci] = bytes;
                    store.spans[store.sourceIndex(@intCast(layer), @intCast(expert), c)] = .{
                        .file = file,
                        .offset = try std.math.add(u64, region.data_offset, region.tensor_offset),
                        .len = bytes,
                    };
                }
            }
        }
    }
}

/// True when `key` names a routed-expert bank of `layout` — the tensors the
/// streamed loader must NOT fault into RAM.
pub fn isRoutedExpertKey(layout: Layout, key: []const u8) bool {
    return switch (layout) {
        .bf16_individual, .fp8_individual => parseBf16IndividualKey(key) == .valid,
        .bf16_fused => (std.mem.startsWith(u8, key, "model.language_model.layers.") or std.mem.startsWith(u8, key, "model.layers.")) and
            (std.mem.endsWith(u8, key, ".mlp.experts.gate_up_proj") or
                std.mem.endsWith(u8, key, ".mlp.experts.down_proj")),
        .bf16_split => std.mem.startsWith(u8, key, "model.layers.") and
            (std.mem.endsWith(u8, key, ".moe.gate_proj.weight") or
                std.mem.endsWith(u8, key, ".moe.up_proj.weight") or
                std.mem.endsWith(u8, key, ".moe.down_proj.weight")),
        .quantized_split => std.mem.startsWith(u8, key, AFFINE_PREFIX) and
            std.mem.indexOf(u8, key, ".mlp.switch_mlp.") != null,
        .exl3_k4 => (std.mem.startsWith(u8, key, "language_model.model.layers.") or
            std.mem.startsWith(u8, key, "language_model.mtp.") or
            std.mem.startsWith(u8, key, "model.language_model.layers.") or
            std.mem.startsWith(u8, key, "model.layers.")) and
            std.mem.indexOf(u8, key, ".mlp.switch_mlp.") != null,
        .mxfp4_split => std.mem.startsWith(u8, key, "model.layers.") and
            std.mem.indexOf(u8, key, ".mlp.switch_mlp.") != null,
        .mxfp4_individual => parseMxfp4IndividualKey(key) == .valid,
        .mxfp4_w123 => parseW123Key(key) == .valid,
        .mxfp4_w12, .mxfp4_w12_ragged, .pair1_w12 => std.mem.startsWith(u8, key, "layers.") and std.mem.indexOf(u8, key, ".experts.") != null,
    };
}

fn splitBf16BankComplete(map: WeightMap, layers: u16, first_moe_layer: u16, moe_end: u16) bool {
    if (layers == 0 or moe_end > layers or first_moe_layer >= moe_end) return false;
    var buf: [192]u8 = undefined;
    for (first_moe_layer..moe_end) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        for ([_]Projection{ .gate, .up, .down }) |projection| {
            const key = splitBf16TensorKey(&buf, layer, projection) catch return false;
            if (!stringAt(map, key)) return false;
        }
    }
    for (0..first_moe_layer) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        for ([_]Projection{ .gate, .up, .down }) |projection| {
            const key = splitBf16TensorKey(&buf, layer, projection) catch return false;
            if (map.contains(key)) return false;
        }
    }
    for (moe_end..layers) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        for ([_]Projection{ .gate, .up, .down }) |projection| {
            const key = splitBf16TensorKey(&buf, layer, projection) catch return false;
            if (map.contains(key)) return false;
        }
    }
    return true;
}

fn hasAnySplitBf16Key(map: WeightMap) bool {
    var it = map.iterator();
    while (it.next()) |entry| {
        if (isRoutedExpertKey(.bf16_split, entry.key)) return true;
    }
    return false;
}

fn hasStrayExl3OutsideRange(map: WeightMap, prefix: []const u8, layers: u16, first_moe_layer: u16, moe_end: u16) bool {
    var it = map.iterator();
    while (it.next()) |entry| {
        const key = entry.key;
        if (!std.mem.startsWith(u8, key, prefix)) continue;
        const at = std.mem.indexOf(u8, key, ".mlp.switch_mlp.") orelse continue;
        _ = gl.Name.parse(key[at + ".mlp.switch_mlp.".len ..]) catch continue;
        const layer = decimalU16(key[prefix.len..at]) orelse continue;
        if (layer < first_moe_layer or (layer >= moe_end and layer < layers)) return true;
    }
    return false;
}

fn mxfp4BankCompleteFromFirst(map: WeightMap, layers: u16, first_moe_layer: u16) bool {
    if (layers == 0 or first_moe_layer == 0 or first_moe_layer >= layers) return false;
    var buf: [192]u8 = undefined;
    for (first_moe_layer..layers) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        for ([_]Projection{ .gate, .up, .down }) |projection| {
            const weight = mxfp4TensorKey(&buf, layer, projection, .weight) catch return false;
            if (!stringAt(map, weight)) return false;
            const scales = mxfp4TensorKey(&buf, layer, projection, .scales) catch return false;
            if (!stringAt(map, scales)) return false;
            const bias = std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.biases", .{
                layer,
                @tagName(projection),
            }) catch return false;
            if (map.contains(bias)) return false;
        }
    }
    // A converter-produced pack has a dense layer zero. Seeing a switch bank
    // there would make the absolute layer map ambiguous, so decline it.
    for (0..first_moe_layer) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        for ([_]Projection{ .gate, .up, .down }) |projection| {
            for ([_]Part{ .weight, .scales }) |part| {
                const key = mxfp4TensorKey(&buf, layer, projection, part) catch return false;
                if (map.contains(key)) return false;
            }
            const bias = std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.biases", .{
                layer,
                @tagName(projection),
            }) catch return false;
            if (map.contains(bias)) return false;
        }
    }
    return true;
}

const IndividualMapState = struct {
    seen: bool = false,
    malformed: bool = false,
    out_of_range: bool = false,
    dense_prefix: bool = false,
    max_expert: u16 = 0,
};

fn inspectMxfp4IndividualMap(
    layout: Layout,
    map: WeightMap,
    layers: u16,
    experts: ?u16,
    first_moe_layer: u16,
) IndividualMapState {
    var state: IndividualMapState = .{};
    var it = map.iterator();
    while (it.next()) |entry| {
        switch (parseIndividualKey(layout, entry.key)) {
            .not_family => {},
            .malformed => state.malformed = true,
            .valid => |parsed| {
                state.seen = true;
                state.max_expert = @max(state.max_expert, parsed.expert);
                if (entry.value == null) state.malformed = true;
                if (parsed.layer < first_moe_layer) state.dense_prefix = true;
                if (parsed.layer >= layers or (experts != null and parsed.expert >= experts.?))
                    state.out_of_range = true;
            },
        }
    }
    return state;
}

fn mxfp4IndividualBankCompleteFromFirst(
    layout: Layout,
    map: WeightMap,
    layers: u16,
    experts: ?u16,
    first_moe_layer: u16,
) bool {
    if (layers == 0 or first_moe_layer >= layers or (first_moe_layer == 0 and layout != .mxfp4_w123)) return false;
    const state = inspectMxfp4IndividualMap(layout, map, layers, experts, first_moe_layer);
    if (!state.seen or state.malformed or state.out_of_range or state.dense_prefix) return false;
    const expert_count: u32 = if (experts) |count|
        count
    else
        @as(u32, state.max_expert) + 1;
    if (expert_count == 0 or expert_count > std.math.maxInt(u16)) return false;

    var buf: [192]u8 = undefined;
    for (first_moe_layer..layers) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        for (0..expert_count) |expert_usize| {
            const expert: u16 = @intCast(expert_usize);
            for ([_]Projection{ .gate, .up, .down }) |projection| {
                for ([_]Part{ .weight, .scales }) |part| {
                    const key = individualKey(layout, &buf, layer, expert, projection, part) catch return false;
                    if (!stringAt(map, key)) return false;
                }
            }
        }
    }
    return true;
}

const EXL3_PREFIXES = pack.EXL3_PREFIXES;

fn exl3BankCompleteAny(map: WeightMap, prefix: []const u8, first_moe_layer: u16, layers: u16) bool {
    if (first_moe_layer >= layers) return false;
    for (first_moe_layer..layers) |layer| {
        var buf: [192]u8 = undefined;
        const start = std.fmt.bufPrint(&buf, "{s}{d}.mlp.switch_mlp.", .{ prefix, layer }) catch return false;
        var masks: [gl.max_groups]u16 = @splat(0);
        var count: usize = 0;
        var grouped: ?bool = null;
        var it = map.iterator();
        while (it.next()) |entry| {
            const key = entry.key;
            if (!std.mem.startsWith(u8, key, start)) continue;
            if (entry.value == null) return false;
            const name = gl.Name.parse(key[start.len..]) catch return false;
            if (grouped) |g| if (g != name.grouped) return false;
            grouped = name.grouped;
            masks[name.group] |= @as(u16, 1) << @intCast(name.projection * 3 + name.part);
            count = @max(count, name.group + 1);
        }
        if (count == 0) return false;
        for (masks[0..count]) |mask| if (mask != 511) return false;
    }
    return true;
}

fn hasAnyExl3KeyAny(map: WeightMap) bool {
    var it = map.iterator();
    while (it.next()) |entry| {
        const key = entry.key;
        for (EXL3_PREFIXES) |prefix| {
            if (!std.mem.startsWith(u8, key, prefix)) continue;
            const at = std.mem.indexOf(u8, key, ".mlp.switch_mlp.") orelse continue;
            _ = gl.Name.parse(key[at + ".mlp.switch_mlp.".len ..]) catch continue;
            return true;
        }
    }
    return false;
}

fn exl3LayerGroupedAny(map: WeightMap, prefix: []const u8, layer: u16) bool {
    var buf: [192]u8 = undefined;
    for ([_][]const u8{ "trellis", "trellis_pm" }) |leaf| {
        const key = std.fmt.bufPrint(&buf, "{s}{d}.mlp.switch_mlp.gate_proj.g0.{s}", .{ prefix, layer, leaf }) catch return false;
        if (map.contains(key)) return true;
    }
    return false;
}

fn tileOrderOfAny(map: WeightMap) !expert_exl3.TileOrder {
    const marker = ".mlp.switch_mlp.";
    var seen_pack = false;
    var seen_major = false;
    var it = map.iterator();
    while (it.next()) |entry| {
        const key = entry.key;
        const at = std.mem.indexOf(u8, key, marker) orelse continue;
        const name = gl.Name.parse(key[at + marker.len ..]) catch continue;
        if (name.part != 0) continue;
        if (name.pair_major) seen_major = true else seen_pack = true;
    }
    if (seen_pack and seen_major) return error.Exl3TileOrderMixed;
    return if (seen_major) .pair_major else .pack;
}

fn affineBankComplete(map: WeightMap, layers: u16) bool {
    var buf: [192]u8 = undefined;
    for (0..layers) |layer| {
        for (0..component_count) |ci| {
            const key = tensorKey(&buf, @intCast(layer), @fromBackingInt(@intCast(ci))) catch return false;
            if (!stringAt(map, key)) return false;
        }
    }
    return true;
}

fn hasAnyAffineKey(map: WeightMap, layers: u16) bool {
    var buf: [192]u8 = undefined;
    for (0..layers) |layer| {
        for (0..component_count) |ci| {
            const key = tensorKey(&buf, @intCast(layer), @fromBackingInt(@intCast(ci))) catch return true;
            if (map.contains(key)) return true;
        }
    }
    return false;
}

/// Affine or MXFP4 routed keys beside an EXL3 bank: the pack is mixed.
fn hasAnyAffineOrMxfp4ExpertKey(map: WeightMap, layers: u16) bool {
    if (hasAnyMxfp4SplitKey(map, layers)) return true;
    return hasAnyAffineKey(map, layers);
}

fn hasAnyMxfp4SplitKey(map: WeightMap, layers: u16) bool {
    var buf: [192]u8 = undefined;
    for (0..layers) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        for ([_]Projection{ .gate, .up, .down }) |projection| {
            for ([_]Part{ .weight, .scales }) |part| {
                const key = mxfp4TensorKey(&buf, layer, projection, part) catch return true;
                if (map.contains(key)) return true;
            }
            const bias = std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.biases", .{
                layer,
                @tagName(projection),
            }) catch return true;
            if (map.contains(bias)) return true;
        }
    }
    return false;
}

fn hasAnyAlternativeExpertKey(map: WeightMap, layers: u16, include_mxfp4_split: bool) bool {
    if (include_mxfp4_split and hasAnyMxfp4SplitKey(map, layers)) return true;
    var buf: [192]u8 = undefined;
    for (0..layers) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        for (0..component_count) |ci| {
            const c: Component = @fromBackingInt(@intCast(ci));
            const key = tensorKey(&buf, layer, c) catch return true;
            if (map.contains(key)) return true;
        }
    }
    return hasAnyExl3KeyAny(map);
}

fn layoutFromWeightMapWithFirstMoe(map: WeightMap, layers: u16, first_moe_layer: u16, mimo: bool) ?Layout {
    if (layers == 0) return null;
    // Individual source keys are intentionally checked before every packed
    // layout. A complete bank beside any other routed bank is ambiguous.
    const individual_state = inspectMxfp4IndividualMap(.mxfp4_individual, map, layers, null, first_moe_layer);
    if (individual_state.malformed) return null;
    if (individual_state.seen) {
        if (individual_state.out_of_range or individual_state.dense_prefix or
            !mxfp4IndividualBankCompleteFromFirst(.mxfp4_individual, map, layers, null, first_moe_layer) or
            hasAnyAlternativeExpertKey(map, layers, true))
            return null;
        return .mxfp4_individual;
    }
    var buf: [192]u8 = undefined;
    if (mxfp4BankCompleteFromFirst(map, layers, first_moe_layer)) {
        return if (hasAnyAlternativeExpertKey(map, layers, false)) null else .mxfp4_split;
    }
    var fused = true;
    for (0..layers) |layer| {
        const gate = fusedTensorKey(&buf, @intCast(layer), false) catch return null;
        if (!stringAt(map, gate)) {
            fused = false;
            break;
        }
        const down = fusedTensorKey(&buf, @intCast(layer), true) catch return null;
        if (!stringAt(map, down)) {
            fused = false;
            break;
        }
    }
    if (fused) return .bf16_fused;
    // The nesting is the ARCH's: a pack the loader cannot address is not a pack.
    const exl3_ok = if (mimo)
        exl3BankCompleteAny(map, EXL3_PREFIXES[1], first_moe_layer, layers)
    else
        exl3BankCompleteAny(map, EXL3_PREFIXES[0], 0, layers);
    if (exl3_ok) return if (hasAnyAffineOrMxfp4ExpertKey(map, layers)) null else .exl3_k4;
    if (mimo or !affineBankComplete(map, layers)) return null;
    return .quantized_split;
}

pub fn layoutFromIndexJsonWithFirstMoe(
    allocator: std.mem.Allocator,
    model_type: []const u8,
    raw: []const u8,
    layers: u16,
    first_moe_layer: u16,
) ?Layout {
    return layoutFromIndexJsonRange(allocator, model_type, raw, layers, first_moe_layer, null);
}

pub fn layoutFromIndexJsonRange(
    allocator: std.mem.Allocator,
    model_type: []const u8,
    raw: []const u8,
    layers: u16,
    first_moe_layer: u16,
    last_moe_layer_excl: ?u16,
) ?Layout {
    if (!isExpertStreamingArch(model_type)) return null;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const map = parsed.value.object.get("weight_map") orelse return null;
    if (map != .object) return null;
    return layoutOfWeightMapRange(model_type, WeightMap.fromJson(&map.object), layers, first_moe_layer, last_moe_layer_excl);
}

fn layoutOfWeightMapRange(model_type: []const u8, map: WeightMap, layers: u16, first_moe_layer: u16, last_moe_layer_excl: ?u16) ?Layout {
    if (!isExpertStreamingArch(model_type)) return null;
    return layoutOfWeightMapForSource(expertSourceOf(model_type), map, layers, first_moe_layer, last_moe_layer_excl);
}

/// Resolves a checkpoint's routed-expert `Layout` from its weight map for a given `ExpertSource` capability
/// and active MoE layer span `[first_moe_layer .. last_moe_layer_excl orelse layers)`.
pub fn layoutOfWeightMapForSource(source: arch_config.ExpertSource, map: WeightMap, layers: u16, first_moe_layer: u16, last_moe_layer_excl: ?u16) ?Layout {
    if (source == .none) return null;
    const moe_end = last_moe_layer_excl orelse layers;
    if (moe_end > layers) return null;
    if (source == .individual_source) {
        if (exl3BankCompleteAny(map, EXL3_PREFIXES[2], first_moe_layer, moe_end)) {
            var it = map.iterator();
            while (it.next()) |entry| {
                const key = entry.key;
                if (parseBf16IndividualKey(key) != .not_family) return null;
                if (std.mem.startsWith(u8, key, EXL3_PREFIXES[2]) and std.mem.indexOf(u8, key, ".mlp.switch_mlp.") != null) {
                    const rest = key[EXL3_PREFIXES[2].len..];
                    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
                    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
                    if (layer < first_moe_layer or (layer >= moe_end and layer < layers) or std.mem.endsWith(u8, key, ".weight") or
                        std.mem.endsWith(u8, key, ".scales") or std.mem.endsWith(u8, key, ".biases")) return null;
                }
            }
            return .exl3_k4;
        }
        const fp8 = hasFp8ScaleKey(map);
        validateBf16IndividualMap(map, layers, first_moe_layer, moe_end, null, fp8) catch return null;
        return if (fp8) .fp8_individual else .bf16_individual;
    }
    if (source == .mxfp4_w123) {
        // An STQ pack's trellis banks under the routed nesting, or the release's own e2m1 experts in every layer, and
        // no other routed bank beside them.
        if (exl3BankCompleteAny(map, EXL3_PREFIXES[1], first_moe_layer, moe_end)) return .exl3_k4;
        if (!mxfp4IndividualBankCompleteFromFirst(.mxfp4_w123, map, moe_end, null, first_moe_layer)) return null;
        return .mxfp4_w123;
    }
    if (source == .fused_banks) {
        // An STQ pack's rate-group trellis banks under the routed nesting, or the release's fused banks.
        if (exl3BankCompleteAny(map, EXL3_PREFIXES[1], first_moe_layer, moe_end)) return .exl3_k4;
        if (first_moe_layer >= moe_end) return null;
        var key_buf: [96]u8 = undefined;
        for (first_moe_layer..moe_end) |l| for ([_][]const u8{ "gate_up_proj", "down_proj" }) |part| {
            const key = std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.experts.{s}", .{ l, part }) catch return null;
            if (!map.contains(key)) return null;
        };
        return .bf16_fused;
    }
    if (source == .split_bf16_banks) {
        // An STQ pack's trellis banks under `model.layers.`, or three separate 3D BF16 banks per routed layer.
        if (exl3BankCompleteAny(map, EXL3_PREFIXES[1], first_moe_layer, moe_end)) {
            if (hasAnySplitBf16Key(map) or hasStrayExl3OutsideRange(map, EXL3_PREFIXES[1], layers, first_moe_layer, moe_end)) return null;
            return .exl3_k4;
        }
        if (!splitBf16BankComplete(map, layers, first_moe_layer, moe_end)) return null;
        if (hasAnyExl3KeyAny(map)) return null;
        return .bf16_split;
    }
    if (source == .mxfp4_w12) {
        return detectW12Layout(map);
    }
    const mimo = source == .flat_banks;
    const layout = layoutFromWeightMapWithFirstMoe(map, moe_end, first_moe_layer, mimo) orelse return null;
    if (layout == .mxfp4_split or layout == .mxfp4_individual) {
        return if (mimo) layout else null;
    }
    // EXL3 banks serve on both arches, each under its own nesting.
    if (layout == .exl3_k4) return layout;
    return if (mimo) null else layout;
}

pub fn layoutFromIndexJson(allocator: std.mem.Allocator, model_type: []const u8, raw: []const u8, layers: u16) ?Layout {
    return layoutFromIndexJsonWithFirstMoe(allocator, model_type, raw, layers, 1);
}

pub fn layoutOfCatalogRange(
    catalog: *const CheckpointCatalog,
    model_type: []const u8,
    layers: u16,
    first_moe_layer: u16,
    last_moe_layer_excl: ?u16,
) ?Layout {
    if (!isExpertStreamingArch(model_type) or !catalog.has_index) return null;
    return layoutOfWeightMapRange(model_type, WeightMap.fromCatalog(&catalog.weight_map), layers, first_moe_layer, last_moe_layer_excl);
}

pub fn layoutOfDirWithFirstMoe(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_type: []const u8,
    model_dir: []const u8,
    layers: u16,
    first_moe_layer: u16,
) ?Layout {
    return layoutOfDirRange(allocator, io, model_type, model_dir, layers, first_moe_layer, null);
}

pub fn layoutOfDirRange(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_type: []const u8,
    model_dir: []const u8,
    layers: u16,
    first_moe_layer: u16,
    last_moe_layer_excl: ?u16,
) ?Layout {
    if (!isExpertStreamingArch(model_type)) return null;
    if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return null;
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return layoutOfCatalogRange(cat, model_type, layers, first_moe_layer, last_moe_layer_excl);
    }
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return null;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 * 1024 * 1024)) catch |err| switch (err) {
        error.FileNotFound => dir.readFileAlloc(io, "consolidated.safetensors.index.json", allocator, .limited(64 * 1024 * 1024)) catch return null,
        else => return null,
    };
    defer allocator.free(raw);
    return layoutFromIndexJsonRange(allocator, model_type, raw, layers, first_moe_layer, last_moe_layer_excl);
}

pub fn hasGroupedExl3Catalog(catalog: *const CheckpointCatalog) bool {
    var it = catalog.weight_map.keyIterator();
    while (it.next()) |key_ptr| {
        const key = key_ptr.*;
        for (EXL3_PREFIXES) |prefix| {
            if (!std.mem.startsWith(u8, key, prefix)) continue;
            for ([_][]const u8{ ".mlp.switch_mlp.gate_proj.g", ".mlp.switch_mlp.up_proj.g", ".mlp.switch_mlp.down_proj.g" }) |marker| {
                if (std.mem.indexOf(u8, key, marker) != null) return true;
            }
        }
    }
    return false;
}

pub fn hasGroupedExl3Index(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) bool {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| return hasGroupedExl3Catalog(cat);
    return pack.hasGroupedExl3Index(allocator, io, model_dir);
}

pub fn layoutOfDir(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16) ?Layout {
    return layoutOfDirWithFirstMoe(allocator, io, model_type, model_dir, layers, 1);
}

const SourceFile = struct {
    name: []u8,
    fd: std.c.fd_t,
};

/// The drop `req` asks of the pack in `catalog` in `layout`, ranked so each rate group of a layer keeps an expert
/// (`expert_usage.Request.groups`). Metadata-only inspection: opens zero shard FDs.
pub fn loadDropFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: Geometry, layout: Layout, req: expert_usage.Request) !expert_usage.Drop {
    var whole = geometry;
    whole.drop = null;
    whole.drop_n = 0;
    var store = try QuantStore.openForLayoutFromCatalogWithMode(allocator, catalog, whole, layout, false);
    defer store.deinit();
    const rows = try allocator.alloc([]const u16, req.layers);
    defer allocator.free(rows);
    var grouped = false;
    for (rows, 0..) |*row, i| {
        const lg = store.groupsOf(@intCast(req.first_layer + i)) orelse {
            row.* = &.{};
            continue;
        };
        row.* = lg.experts[0..lg.count];
        grouped = true;
    }
    var fitted = req;
    if (grouped) fitted.groups = rows;
    return expert_usage.load(allocator, catalog.dir_path, fitted);
}

/// The drop `req` asks of the pack at `model_dir` in `layout`, ranked so each rate group of a layer keeps an expert
/// (`expert_usage.Request.groups`): the one drop a streamed load's plan and its engine both take.
pub fn loadDrop(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry, layout: Layout, req: expert_usage.Request) !expert_usage.Drop {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return loadDropFromCatalog(allocator, cat, geometry, layout, req);
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    var cat = try CheckpointCatalog.open(allocator, io, model_dir);
    defer cat.deinit();
    return loadDropFromCatalog(allocator, &cat, geometry, layout, req);
}

pub fn moeLayerCount(geometry: Geometry) u16 {
    if (geometry.moe_layer_count) |n| return n;
    const end = geometry.moeEnd();
    if (end > geometry.layers or geometry.first_moe_layer >= end) return 0;
    return end - geometry.first_moe_layer;
}

fn detectW12Layout(map: WeightMap) ?Layout {
    var pair1 = false;
    var has_ragged_h = false;
    var has_ragged_off = false;
    var has_dense_w1 = false;
    var has_dense_w2 = false;
    var it = map.iterator();
    while (it.next()) |entry| {
        const key = entry.key;
        if (!std.mem.startsWith(u8, key, "layers.")) continue;
        const at = std.mem.indexOf(u8, key, ".experts.") orelse continue;
        if (entry.value == null) return null;
        const prefix = key[0 .. at + ".experts.".len];
        const field = key[prefix.len..];
        if (std.mem.eql(u8, field, "pair1_meta") or std.mem.startsWith(u8, field, "g")) {
            var buf: [192]u8 = undefined;
            for ([_][]const u8{ "pair1_meta", "g0.w1.trellis_pm" }) |marker| {
                if (!map.contains(std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, marker }) catch return null)) return null;
            }
            pair1 = true;
        } else if (std.mem.endsWith(u8, key, ".experts.expert_h")) {
            has_ragged_h = true;
        } else if (std.mem.endsWith(u8, key, ".experts.offsets")) {
            has_ragged_off = true;
        } else if (std.mem.endsWith(u8, key, ".w1.weight")) {
            has_dense_w1 = true;
        } else if (std.mem.endsWith(u8, key, ".w2.weight")) {
            has_dense_w2 = true;
        }
    }
    if (pair1) {
        if (has_ragged_h or has_ragged_off or has_dense_w1 or has_dense_w2) return null;
        // Mixer sublayer IDs are sparse. A router with no bank is still a missing MoE layer.
        it = map.iterator();
        while (it.next()) |entry| {
            const key = entry.key;
            if (!std.mem.startsWith(u8, key, "layers.") or !std.mem.endsWith(u8, key, ".router_biases")) continue;
            var buf: [192]u8 = undefined;
            const prefix = key[0 .. key.len - "router_biases".len];
            if (!map.contains(std.fmt.bufPrint(&buf, "{s}experts.pair1_meta", .{prefix}) catch return null)) return null;
        }
        return .pair1_w12;
    }
    if (has_ragged_h and has_ragged_off) return .mxfp4_w12_ragged;
    if (has_ragged_h or has_ragged_off) return null;
    if (has_dense_w1 and has_dense_w2) return .mxfp4_w12;
    return null;
}

/// Exact two-matrix MXFP4 per-expert payload bytes (`w1`, `w1_scale`, `w2`, `w2_scale`) for latent dim `hidden`
/// and expert width `intermediate`.
pub fn mxfp4W12ExpertBytes(hidden: u32, intermediate: u32) !u64 {
    if (hidden == 0 or intermediate == 0 or hidden % 32 != 0 or intermediate % 32 != 0)
        return error.InvalidExpertGeometry;
    const l: u64 = hidden;
    const h: u64 = intermediate;
    const w1 = try std.math.mul(u64, h, l / 2);
    const s1 = try std.math.mul(u64, h, l / 32);
    const w2 = try std.math.mul(u64, l, h / 2);
    const s2 = try std.math.mul(u64, l, h / 32);
    return try std.math.add(u64, try std.math.add(u64, w1, s1), try std.math.add(u64, w2, s2));
}

pub const Mxfp4W12Bill = struct {
    expert_bytes: u64,
    shape: StoreShape,
};

/// One shard per ragged bank. Charge it once at expert_h, replacing the
/// on-disk offsets, modes and optional LUTs with the resident vectors.
pub fn mxfp4RaggedResidentBytes(catalog: *const CheckpointCatalog, entry: *const catalog_mod.TensorEntry) u64 {
    if (!std.mem.endsWith(u8, entry.name, ".experts.expert_h")) return 0;
    const prefix = entry.name[0 .. entry.name.len - "expert_h".len];
    const experts = entry.nbytes / 4;
    // Per projection: weight, scale, row and escape offsets (one sentinel),
    // one mode byte and four LUT bytes per expert.
    var bytes = entry.nbytes +| 2 *| (21 *| experts +| 4);
    const Streams = struct {
        raw: u64 = 0,
        bases: u64 = 0,
        codes: u64 = 0,
        escapes: u64 = 0,
    };
    var streams = [2]Streams{ .{}, .{} };
    for (catalog.shardTensors(entry.shard_idx)) |*part| {
        const key = part.name;
        if (!std.mem.startsWith(u8, key, prefix) or catalog.get(key) != part) continue;
        const one = std.mem.indexOf(u8, key, ".w1.") != null;
        const stream = &streams[@intFromBool(!one)];
        if (std.mem.endsWith(u8, key, ".weight")) {
            bytes +|= part.nbytes;
            if (part.nbytes == 0) {
                // A zero height expands to 32 rows in each projection.
                const latent = if (one) part.shape[1] *| 2 else part.shape[0];
                bytes +|= latent *| 16;
                stream.raw +|= latent;
            }
        } else if (std.mem.endsWith(u8, key, ".weight_scale")) {
            stream.raw +|= part.nbytes;
        } else if (std.mem.endsWith(u8, key, ".codes")) {
            stream.codes +|= part.nbytes;
        } else if (std.mem.endsWith(u8, key, ".row_base")) {
            stream.bases +|= part.nbytes;
        } else if (std.mem.endsWith(u8, key, ".esc_val")) {
            stream.escapes +|= part.nbytes;
        }
    }
    // Empty streams bind one element. Each escape pairs a U32 index with a byte.
    for (streams) |st| {
        bytes +|= @max(1, st.raw) +| @max(1, st.bases) +| @max(1, st.codes) +| 5 *| @max(1, st.escapes);
    }
    return bytes;
}

const Pair1Layer = struct {
    sizes: [7]u64 = @splat(0),
    layout: @import("pair1_slots.zig").Layer = .{},
};

pub fn pair1Layer(catalog: *const CheckpointCatalog, meta: *const catalog_mod.TensorEntry, experts: u32) !Pair1Layer {
    const slots = @import("pair1_slots.zig");
    if (meta.ndim != 2 or meta.wire_dtype != .u32 or meta.shape[0] == 0 or meta.shape[0] > experts or
        (meta.shape[1] != 3 and meta.shape[1] != 4)) return error.InvalidExpertGeometry;
    const prefix = meta.name[0 .. meta.name.len - "pair1_meta".len];
    var result: Pair1Layer = .{};
    result.sizes[0] = meta.nbytes;
    var count: u64 = 0;
    for (0..meta.shape[0]) |g| {
        var group: u64 = 0;
        for (slots.columns, 0..) |suffix, col| {
            var buf: [192]u8 = undefined;
            const key = try std.fmt.bufPrint(&buf, "{s}g{d}.{s}", .{ prefix, g, suffix });
            const part = catalog.get(key) orelse return error.MissingWeight;
            if (col == 0) group = part.shape[0];
            if (group == 0 or group > experts or part.shape[0] != group or part.nbytes % group != 0)
                return error.InvalidExpertGeometry;
            const bytes = part.nbytes / group;
            if (bytes == 0 or bytes % 256 != 0 or bytes > 2048 * 7168 / 2) return error.InvalidExpertGeometry;
            result.layout.include(col, bytes);
            result.sizes[col + 1] = try std.math.add(u64, result.sizes[col + 1], part.nbytes);
        }
        count += group;
    }
    if (count != experts) return error.InvalidExpertGeometry;
    return result;
}

fn pair1Bill(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: Geometry) !Mxfp4W12Bill {
    const slots = @import("pair1_slots.zig");
    var slabs: slots.Slabs = .{};
    var widest: u64 = 0;
    var actual: usize = 0;
    var expected: usize = 0;
    const Bank = struct {
        id: u16,
        sizes: [7]u64,

        fn before(_: void, a: @This(), b: @This()) bool {
            return a.id < b.id;
        }
    };
    const banks = try allocator.alloc(Bank, moeLayerCount(geometry));
    defer allocator.free(banks);
    var layers: usize = 0;
    for (catalog.tensors) |*meta| {
        if (!isRoutedExpertKey(.pair1_w12, meta.name) or catalog.get(meta.name) != meta) continue;
        actual += 1;
        const suffix = ".experts.pair1_meta";
        if (!std.mem.endsWith(u8, meta.name, suffix)) continue;
        if (layers == banks.len or meta.name.len <= "layers.".len + suffix.len) return error.UnknownWeight;
        const id = std.fmt.parseInt(u16, meta.name["layers.".len .. meta.name.len - suffix.len], 10) catch return error.UnknownWeight;
        const bank = try pair1Layer(catalog, meta, geometry.experts);
        expected += 1 + slots.columns.len * meta.shape[0];
        try slabs.add(bank.layout);
        widest = @max(widest, bank.layout.offset(1, 6));
        banks[layers] = .{ .id = id, .sizes = bank.sizes };
        layers += 1;
    }
    // Every declared column was looked up above. Any remainder is undeclared.
    if (actual != expected) return error.UnknownWeight;
    if (layers != banks.len) return error.InvalidExpertGeometry;
    std.mem.sort(Bank, banks, {}, Bank.before);
    const sizes = try allocator.alloc(u64, layers * 7);
    defer allocator.free(sizes);
    for (banks, 0..) |bank, i| sizes[i * 7 ..][0..7].* = bank.sizes;
    const resident = @import("model_weights.zig").WeightArena.plannedMappedBytes(sizes);
    return .{ .expert_bytes = widest, .shape = .{ .union_sets = 0, .all_bytes = resident, .pair1_slabs = slabs } };
}

/// Header-only billing for two-matrix routed experts.
/// Uses `union_sets = 0` because multi-wave execution streams directly through the per-layer cache slab.
pub fn mxfp4W12BillFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: Geometry, layout: Layout) !Mxfp4W12Bill {
    const layers: u64 = moeLayerCount(geometry);
    const experts: u64 = geometry.kept();
    if (layers == 0 or experts == 0) return error.InvalidExpertGeometry;
    if (layout == .pair1_w12) return pair1Bill(allocator, catalog, geometry);
    const dense_per = try mxfp4W12ExpertBytes(geometry.hidden, geometry.intermediate);
    const dense_all = try std.math.mul(u64, try std.math.mul(u64, layers, experts), dense_per);
    if (layout == .mxfp4_w12) {
        return .{
            .expert_bytes = dense_per,
            .shape = .{ .union_sets = 0, .all_bytes = dense_all },
        };
    }
    var ragged_all: u64 = 0;
    for (catalog.tensors) |*entry| {
        if (catalog.get(entry.name) != entry) continue;
        if (isRoutedExpertKey(.mxfp4_w12_ragged, entry.name)) {
            ragged_all +|= mxfp4RaggedResidentBytes(catalog, entry);
        }
    }
    return .{
        .expert_bytes = dense_per,
        .shape = .{ .union_sets = 0, .all_bytes = if (ragged_all > 0) ragged_all else dense_all },
    };
}

/// The nine leading-index banks of a streamed quantized expert pack, resolved
/// to per-expert byte spans. Per-tensor geometry comes from PACKED shapes and
/// dtypes against the activation dim, never from a model-wide quantization hint.
pub const rate_group_limit = pack.rate_group_limit;
const rate_group_meta_bytes: u64 = @import("sushi_exl3").rate_groups.META_WORDS * 4;
pub const LayerGroups = pack.LayerGroups;

pub const QuantStore = struct {
    allocator: std.mem.Allocator,
    geometry: Geometry,
    layout: Layout,
    files: []SourceFile,
    spans: []SourceSpan,
    slot_bytes: [component_count]u64,
    rows: [component_count]u32,
    cols: [component_count]u32,
    dtypes: [component_count]io_mod.Dtype,
    geoms: [component_count]QuantGeom,
    packed_n: [component_count]u32 = @splat(0),
    /// One entry per layer; `count` 0 is a uniform layer.
    layer_groups: []LayerGroups = &.{},
    /// The order the source trellis tiles lie in, which a fill must land in the pools' own.
    tile_order: expert_exl3.TileOrder = .pack,

    pub fn groupsOf(self: *const QuantStore, layer: u16) ?*const LayerGroups {
        if (layer >= self.layer_groups.len or self.layer_groups[layer].count == 0) return null;
        return &self.layer_groups[layer];
    }

    fn sourceIndex(self: *const QuantStore, layer: u16, expert: u16, c: Component) usize {
        return ((@as(usize, layer) * self.geometry.experts) + expert) * component_count + @backingInt(c);
    }

    pub fn hasExpertLayer(self: *const QuantStore, layer: u16) bool {
        return self.geometry.isMoeLayer(layer);
    }

    pub fn componentPresent(self: *const QuantStore, c: Component) bool {
        if (self.layout == .bf16_individual or self.layout == .bf16_split) return partOf(c) == .weight;
        if (self.layout == .fp8_individual) return partOf(c) != .biases;
        return !isMxfp4Layout(self.layout) or partOf(c) != .biases;
    }

    pub fn span(self: *const QuantStore, layer: u16, expert: u16, c: Component) SourceSpan {
        if (!self.hasExpertLayer(layer) or !self.componentPresent(c)) return .{ .file = 0, .offset = 0, .len = 0 };
        return self.spans[self.sourceIndex(layer, expert, c)];
    }

    pub fn slotBytes(self: *const QuantStore, c: Component) u64 {
        return self.slot_bytes[@backingInt(c)];
    }

    pub fn geomOf(self: *const QuantStore, c: Component) QuantGeom {
        return self.geoms[@backingInt(c)];
    }

    pub fn rowsOf(self: *const QuantStore, c: Component) u32 {
        return self.rows[@backingInt(c)];
    }

    pub fn colsOf(self: *const QuantStore, c: Component) u32 {
        return self.cols[@backingInt(c)];
    }

    pub fn dtypeOf(self: *const QuantStore, c: Component) io_mod.Dtype {
        return self.dtypes[@backingInt(c)];
    }

    /// The mean expert a cache slot is billed at; a grouped store adds the slot's `Ragged` meta row.
    pub fn expertBytes(self: *const QuantStore) u64 {
        var total: u64 = if (self.layer_groups.len != 0) rate_group_meta_bytes else 0;
        for (self.slot_bytes) |b| total +|= b;
        return total;
    }

    pub fn shape(self: *const QuantStore) StoreShape {
        var out: StoreShape = .{};
        var grouped = false;
        var uniform = false;
        for (self.geometry.first_moe_layer..self.geometry.moeEnd()) |layer| {
            const lg = self.groupsOf(@intCast(layer)) orelse {
                uniform = true;
                continue;
            };
            grouped = true;
            out.layer_floor_bytes = @max(out.layer_floor_bytes, lg.floorBytes(self.geometry.hidden, self.geometry.intermediate));
            out.union_meta_bytes += @as(u64, self.geometry.kept()) * rate_group_meta_bytes + lg.padBytes();
            out.all_bytes += lg.allBytes(self.geometry.hidden, self.geometry.intermediate) + @as(u64, self.geometry.kept()) * rate_group_meta_bytes;
            for (0..self.geometry.experts) |expert| for (0..component_count) |ci| {
                if (ci % 3 != 0) out.scale_bytes += self.span(@intCast(layer), @intCast(expert), @fromBackingInt(@intCast(ci))).len;
            };
        }
        if (grouped and uniform) out.union_sets = 2;
        if (uniform) out.all_bytes = 0;
        return out;
    }

    pub fn open(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry) !QuantStore {
        return openForLayout(allocator, model_dir, geometry, .quantized_split);
    }

    pub fn openForLayout(
        allocator: std.mem.Allocator,
        model_dir: []const u8,
        geometry: Geometry,
        chosen: Layout,
    ) !QuantStore {
        if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return error.InvalidExpertModelPath;
        try validateStoreGeometry(geometry, chosen);
        if (CheckpointCatalog.currentFor(model_dir)) |cat| {
            return openForLayoutFromCatalog(allocator, cat, geometry, chosen);
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        var cat = CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .require_index = true }) catch |err| return switch (err) {
            error.SafetensorsTensorOutOfBounds => error.ExpertTensorOutOfBounds,
            error.SafetensorsHeaderTooLarge,
            error.InvalidSafetensorsHeader,
            error.SafetensorsPayloadMismatch,
            error.SafetensorsUnexpectedEof,
            => error.InvalidExpertTensor,
            else => err,
        };
        defer cat.deinit();
        return openForLayoutFromCatalog(allocator, &cat, geometry, chosen);
    }

    pub fn openForLayoutFromCatalog(
        allocator: std.mem.Allocator,
        catalog: *const CheckpointCatalog,
        geometry: Geometry,
        chosen: Layout,
    ) !QuantStore {
        return openForLayoutFromCatalogWithMode(allocator, catalog, geometry, chosen, true);
    }

    /// Constructs `QuantStore` from an already-parsed `CheckpointCatalog` without reading any safetensors headers.
    /// When `open_fds` is false (bill / drop inspection), zero shard file descriptors are opened.
    pub fn openForLayoutFromCatalogWithMode(
        allocator: std.mem.Allocator,
        catalog: *const CheckpointCatalog,
        geometry: Geometry,
        chosen: Layout,
        open_fds: bool,
    ) !QuantStore {
        try validateStoreGeometry(geometry, chosen);
        if (!catalog.has_index) return if (catalog.index_raw != null) error.InvalidSafetensorsIndex else error.FileNotFound;
        const weight_map = &catalog.weight_map;

        var files_list: std.ArrayList(SourceFile) = .empty;
        errdefer {
            for (files_list.items) |*file| deinitSourceFile(allocator, file);
            files_list.deinit(allocator);
        }
        const per_layer = std.math.mul(usize, geometry.experts, component_count) catch return error.InvalidExpertGeometry;
        const span_count = std.math.mul(usize, geometry.layers, per_layer) catch return error.InvalidExpertGeometry;
        const spans = try allocator.alloc(SourceSpan, span_count);
        errdefer allocator.free(spans);
        for (spans) |*span_value| span_value.* = .{ .file = 0, .offset = 0, .len = 0 };

        var store = QuantStore{
            .allocator = allocator,
            .geometry = geometry,
            .layout = chosen,
            .files = &.{},
            .spans = spans,
            .slot_bytes = @splat(0),
            .rows = @splat(0),
            .cols = @splat(0),
            .dtypes = @splat(.other),
            .geoms = @splat(.{ .bits = 0, .group_size = 0 }),
        };

        errdefer if (store.layer_groups.len != 0) allocator.free(store.layer_groups);

        var key_buf: [192]u8 = undefined;
        const first_layer = geometry.first_moe_layer;
        const moe_end = geometry.moeEnd();
        const exl3_prefix = blk: {
            for (EXL3_PREFIXES) |prefix| if (exl3BankCompleteAny(WeightMap.fromCatalog(weight_map), prefix, first_layer, moe_end)) break :blk prefix;
            break :blk AFFINE_PREFIX;
        };
        if (chosen == .mxfp4_split) {
            // Banks outside [first_moe_layer .. moe_end) must be absent. A dense layer with a
            // stray switch tensor is not safe to reinterpret as a routed bank.
            for (0..geometry.layers) |layer_usize| {
                const layer: u16 = @intCast(layer_usize);
                if (geometry.isMoeLayer(layer)) continue;
                for ([_]Projection{ .gate, .up, .down }) |projection| {
                    for ([_]Part{ .weight, .scales }) |part| {
                        const key = mxfp4TensorKey(&key_buf, layer, projection, part) catch return error.InvalidExpertGeometry;
                        if (weight_map.get(key) != null) return error.Mxfp4DensePrefixMismatch;
                    }
                    const bias = std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.biases", .{
                        layer,
                        @tagName(projection),
                    }) catch return error.InvalidExpertGeometry;
                    if (weight_map.get(bias) != null) return error.Mxfp4BiasUnsupported;
                }
            }
        }

        if (chosen == .bf16_individual or chosen == .fp8_individual) {
            try populateBf16IndividualStore(allocator, catalog, &files_list, &store, open_fds);
        } else if (chosen == .bf16_split) {
            try populateBf16SplitStore(allocator, catalog, &files_list, &store, open_fds);
        } else if (chosen == .mxfp4_individual or chosen == .mxfp4_w123) {
            try populateMxfp4IndividualStore(allocator, catalog, &files_list, &store, open_fds);
        } else {
            var metadata_ready = false;
            if (chosen == .exl3_k4) {
                store.tile_order = try tileOrderOfAny(WeightMap.fromCatalog(weight_map));
                if (store.tile_order != geometry.tile_order) return error.Exl3TileOrderMismatch;
            }
            for (first_layer..moe_end) |layer_usize| {
                const layer: u16 = @intCast(layer_usize);
                if (chosen == .exl3_k4 and exl3LayerGroupedAny(WeightMap.fromCatalog(weight_map), exl3_prefix, layer)) {
                    if (store.layer_groups.len == 0) {
                        store.layer_groups = try allocator.alloc(LayerGroups, geometry.layers);
                        @memset(store.layer_groups, .{});
                    }
                    try populateExl3GroupedLayer(allocator, catalog, &files_list, &store, exl3_prefix, layer, metadata_ready, open_fds);
                    metadata_ready = true;
                    continue;
                }
                if (store.tile_order == .pair_major) return error.Exl3TileOrderNeedsGroups;
                for (0..component_count) |ci| {
                    const c: Component = @fromBackingInt(@intCast(ci));
                    if (chosen == .mxfp4_split and partOf(c) == .biases) {
                        const bias_key = std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.biases", .{
                            layer,
                            @tagName(projectionOf(c)),
                        }) catch return error.InvalidExpertGeometry;
                        if (weight_map.get(bias_key) != null) return error.Mxfp4BiasUnsupported;
                        continue;
                    }
                    const key = if (chosen == .mxfp4_split)
                        mxfp4TensorKey(&key_buf, layer, projectionOf(c), partOf(c)) catch return error.InvalidExpertGeometry
                    else if (chosen == .exl3_k4)
                        exl3TensorKeyWithPrefix(&key_buf, exl3_prefix, layer, c) catch return error.InvalidExpertGeometry
                    else
                        tensorKey(&key_buf, layer, c) catch return error.InvalidExpertGeometry;
                    const shard_name = weight_map.get(key) orelse return error.MissingExpertTensor;
                    const file = try openSource(allocator, &files_list, catalog, shard_name, open_fds);
                    var region = try catalogTensorRegion(catalog, shard_name, key);
                    if (chosen == .exl3_k4) {
                        const in_dim: u64 = if (projectionOf(c) == .down) geometry.intermediate else geometry.hidden;
                        const out_dim: u64 = if (projectionOf(c) == .down) geometry.hidden else geometry.intermediate;
                        if (region.shape[0] != geometry.experts or in_dim % 16 != 0 or out_dim % 16 != 0)
                            return error.Exl3TrellisGeometry;
                        if (partOf(c) == .weight) {
                            const rate = expert_exl3.kFromPackedDim(@intCast(region.shape[3])) orelse return error.Exl3TrellisGeometry;
                            if (region.rank != 4 or region.dtype != .u16 or region.shape[1] != in_dim / 16 or
                                region.shape[2] != out_dim / 16 or rate.n > geometry.exl3_n)
                                return error.Exl3TrellisGeometry;
                            if (!rate.in(geometry.exl3_rates)) return error.Exl3CodebookTableRateMissing;
                            store.packed_n[ci] = @max(store.packed_n[ci], rate.n);
                            region.shape[2] *= rate.n;
                            region.shape[3] = 0;
                        } else {
                            const width = if (partOf(c) == .scales) in_dim else out_dim;
                            if (region.rank != 2 or region.dtype != .f16 or region.shape[1] != width)
                                return error.Exl3TrellisGeometry;
                            region.shape[1] = 1;
                            region.shape[2] = width;
                        }
                        region.rank = 3;
                    }
                    if (region.rank != 3 or region.shape[0] != geometry.experts) return error.InvalidExpertTensor;
                    if (region.shape[1] == 0 or region.shape[1] > std.math.maxInt(u32)) return error.InvalidExpertTensor;
                    if (region.shape[2] == 0 or region.shape[2] > std.math.maxInt(u32)) return error.InvalidExpertTensor;
                    const elem: u64 = switch (region.dtype) {
                        .bf16, .f16, .u16 => 2,
                        .u8, .f8e4m3 => 1,
                        .u32, .f32 => 4,
                        .other => return error.InvalidExpertTensor,
                    };
                    const expected_rows = std.math.mul(u64, region.shape[0], region.shape[1]) catch return error.InvalidExpertTensor;
                    const expected_elems = std.math.mul(u64, expected_rows, region.shape[2]) catch return error.InvalidExpertTensor;
                    const expected_bytes = std.math.mul(u64, elem, expected_elems) catch return error.InvalidExpertTensor;
                    if (region.tensor_bytes != expected_bytes) return error.InvalidExpertTensor;
                    const per_expert = region.tensor_bytes / geometry.experts;
                    if (!metadata_ready) {
                        store.rows[ci] = @intCast(region.shape[1]);
                        store.cols[ci] = @intCast(region.shape[2]);
                        store.dtypes[ci] = region.dtype;
                        store.slot_bytes[ci] = per_expert;
                    } else if (chosen == .exl3_k4 and partOf(c) == .weight) {
                        store.cols[ci] = @max(store.cols[ci], @as(u32, @intCast(region.shape[2])));
                        store.slot_bytes[ci] = @max(store.slot_bytes[ci], per_expert);
                    } else if (store.rows[ci] != region.shape[1] or store.cols[ci] != region.shape[2] or
                        store.dtypes[ci] != region.dtype or store.slot_bytes[ci] != per_expert)
                    {
                        return error.MixedExpertBankGeometry;
                    }
                    const base = std.math.add(u64, region.data_offset, region.tensor_offset) catch return error.InvalidExpertTensor;
                    for (0..geometry.experts) |expert| {
                        spans[(layer_usize * geometry.experts + expert) * component_count + ci] = .{
                            .file = file,
                            .offset = std.math.add(u64, base, @as(u64, expert) * per_expert) catch return error.InvalidExpertTensor,
                            .len = per_expert,
                        };
                    }
                    // The first layer establishes all component metadata; later
                    // layers are checked against it above.
                    if (ci + 1 == component_count or
                        (chosen == .mxfp4_split and ci == @backingInt(Component.down_s)))
                        metadata_ready = true;
                }
            }
            if (!metadata_ready) return error.MissingExpertTensor;
        }
        for ([_]Projection{ .gate, .up, .down }) |p| {
            if (chosen == .exl3_k4 or chosen == .bf16_individual or chosen == .bf16_split or chosen == .fp8_individual) continue;
            const in_dim: u64 = if (p == .down) geometry.intermediate else geometry.hidden;
            const out_rows: u64 = if (p == .down) geometry.hidden else geometry.intermediate;
            const w = weightOf(p);
            const sc = scalesOf(p);
            if (store.rows[@backingInt(w)] != out_rows or store.rows[@backingInt(sc)] != out_rows)
                return error.InvalidExpertTensor;
            if (isMxfp4Layout(chosen)) {
                if (store.dtypes[@backingInt(w)] != .u32 or store.dtypes[@backingInt(sc)] != .u8)
                    return error.InvalidExpertTensor;
                const geom = mxfp4GeomFromShapes(
                    store.cols[@backingInt(w)],
                    store.cols[@backingInt(sc)],
                    in_dim,
                    store.dtypes[@backingInt(w)],
                    store.dtypes[@backingInt(sc)],
                    false,
                ) orelse return error.UnsupportedExpertQuant;
                store.geoms[@backingInt(w)] = geom;
                store.geoms[@backingInt(sc)] = geom;
                if (chosen == .mxfp4_split) {
                    const bias_key = std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.biases", .{
                        first_layer,
                        @tagName(p),
                    }) catch return error.InvalidExpertGeometry;
                    if (weight_map.get(bias_key) != null) return error.Mxfp4BiasUnsupported;
                }
            } else {
                if (store.dtypes[@backingInt(w)] != .u32 or store.dtypes[@backingInt(sc)] != .bf16)
                    return error.InvalidExpertTensor;
                const geom = affineGeomFromShapes(store.cols[@backingInt(w)], store.cols[@backingInt(sc)], in_dim) orelse
                    return error.UnsupportedExpertQuant;
                for ([_]Component{ w, sc, biasesOf(p) }) |c| store.geoms[@backingInt(c)] = geom;
                const b = biasesOf(p);
                if (store.dtypes[@backingInt(b)] != .bf16 or store.cols[@backingInt(b)] != store.cols[@backingInt(sc)] or
                    store.rows[@backingInt(b)] != out_rows) return error.InvalidExpertTensor;
            }
        }

        if (chosen == .exl3_k4) {
            for (first_layer..moe_end) |layer| {
                if (store.groupsOf(@intCast(layer)) != null) continue;
                if (store.span(@intCast(layer), 0, .gate_w).len != store.span(@intCast(layer), 0, .up_w).len)
                    return error.Exl3GateUpRateMismatch;
            }
        }

        store.files = try files_list.toOwnedSlice(allocator);
        return store;
    }

    pub fn deinit(self: *QuantStore) void {
        if (self.layer_groups.len != 0) self.allocator.free(self.layer_groups);
        for (self.files) |*file| deinitSourceFile(self.allocator, file);
        self.allocator.free(self.files);
        self.allocator.free(self.spans);
        self.* = undefined;
    }

    pub fn readSpan(self: *const QuantStore, span_value: SourceSpan, dst: []u8) !void {
        if (span_value.file >= self.files.len or self.files[span_value.file].fd < 0 or span_value.len != dst.len) return error.InvalidExpertRead;
        try io_mod.readExact(self.files[span_value.file].fd, dst, span_value.offset);
    }

    /// The nine slices of one expert, concatenated in `Component` order.
    pub fn readExpert(self: *const QuantStore, layer: u16, expert: u16, dst: []u8) !void {
        if (layer >= self.geometry.layers or expert >= self.geometry.experts) return error.ExpertOutOfRange;
        if (!self.hasExpertLayer(layer)) return error.ExpertLayerAbsent;
        var bytes: u64 = 0;
        for (0..component_count) |ci| bytes += self.span(layer, expert, @fromBackingInt(@intCast(ci))).len;
        if (dst.len != bytes) return error.InvalidExpertRead;
        var at: usize = 0;
        for (0..component_count) |ci| {
            const c: Component = @fromBackingInt(@intCast(ci));
            if (!self.componentPresent(c)) continue;
            const s = self.span(layer, expert, c);
            const len: usize = @intCast(s.len);
            try self.readSpan(s, dst[at..][0..len]);
            at += len;
        }
    }
};

fn validateStoreGeometry(geometry: Geometry, chosen: Layout) !void {
    const moe_end = geometry.moeEnd();
    if (geometry.layers == 0 or geometry.experts == 0 or geometry.hidden == 0 or geometry.intermediate == 0 or
        moe_end > geometry.layers or geometry.first_moe_layer > moe_end)
        return error.InvalidExpertGeometry;
    if (chosen == .bf16_split and moeLayerCount(geometry) == 0) return error.InvalidExpertGeometry;
    if (isMxfp4Layout(chosen) and
        ((geometry.first_moe_layer == 0 and chosen != .mxfp4_w123) or moeLayerCount(geometry) == 0))
        return error.Mxfp4DensePrefixMismatch;
    if (geometry.drop_n != 0) {
        // A bill that counts dropped experts out needs the list that says which, or it under-bills.
        const d = geometry.drop orelse return error.ExpertDropListMissing;
        if (d.n != geometry.drop_n or d.first_layer != geometry.first_moe_layer or d.rows.len != moeLayerCount(geometry) or geometry.drop_n >= geometry.experts)
            return error.ExpertDropListMismatch;
    } else if (geometry.drop != null) return error.ExpertDropListMismatch;
}

fn populateBf16SplitStore(
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    files: *std.ArrayList(SourceFile),
    store: *QuantStore,
    open_fds: bool,
) !void {
    const g = store.geometry;
    const moe_end = g.moeEnd();
    if (moe_end > g.layers or g.first_moe_layer >= moe_end) return error.InvalidExpertGeometry;
    var key_buf: [192]u8 = undefined;
    // Dense prefix and trailing dense layers must not carry routed banks.
    for (0..g.layers) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        if (g.isMoeLayer(layer)) continue;
        for ([_]Projection{ .gate, .up, .down }) |projection| {
            const key = splitBf16TensorKey(&key_buf, layer, projection) catch return error.InvalidExpertGeometry;
            if (catalog.weight_map.get(key) != null) return error.ExpertLayerOutOfRange;
        }
    }
    for (g.first_moe_layer..moe_end) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        for ([_]Projection{ .gate, .up, .down }) |projection| {
            const rows: u32 = if (projection == .down) g.hidden else g.intermediate;
            const cols: u32 = if (projection == .down) g.intermediate else g.hidden;
            const key = splitBf16TensorKey(&key_buf, layer, projection) catch return error.InvalidExpertGeometry;
            const shard_name = catalog.weight_map.get(key) orelse return error.MissingExpertTensor;
            const file = try openSource(allocator, files, catalog, shard_name, open_fds);
            const region = try catalogTensorRegion(catalog, shard_name, key);
            const per_expert = std.math.mul(u64, std.math.mul(u64, rows, cols) catch return error.InvalidExpertGeometry, 2) catch return error.InvalidExpertGeometry;
            const expected_bytes = std.math.mul(u64, g.experts, per_expert) catch return error.InvalidExpertGeometry;
            if (region.dtype != .bf16 or region.rank != 3 or
                region.shape[0] != g.experts or region.shape[1] != rows or region.shape[2] != cols or
                region.tensor_bytes != expected_bytes)
                return error.InvalidExpertTensor;
            const c = weightOf(projection);
            const ci = @backingInt(c);
            store.rows[ci] = rows;
            store.cols[ci] = cols;
            store.dtypes[ci] = .bf16;
            store.slot_bytes[ci] = per_expert;
            const base = std.math.add(u64, region.data_offset, region.tensor_offset) catch return error.InvalidExpertTensor;
            for (0..g.experts) |expert_usize| {
                const expert: u16 = @intCast(expert_usize);
                store.spans[store.sourceIndex(layer, expert, c)] = .{
                    .file = file,
                    .offset = std.math.add(u64, base, @as(u64, expert) * per_expert) catch return error.InvalidExpertTensor,
                    .len = per_expert,
                };
            }
        }
    }
}

pub const tileOrderOfMap = pack.tileOrderOfMap;
pub const tileOrderOfDir = pack.tileOrderOfDir;

/// Resolves a tensor's verified byte region from the pre-parsed `CheckpointCatalog` (zero I/O).
fn catalogTensorRegion(catalog: *const CheckpointCatalog, shard_name: []const u8, key: []const u8) !io_mod.TensorRegion {
    const shard = catalog.shardByName(shard_name) orelse return error.MissingExpertShard;
    const entry = catalog.get(key) orelse return error.MissingExpertTensor;
    if (!std.mem.eql(u8, catalog.shardOf(entry).name, shard_name)) return error.MissingExpertTensor;
    return io_mod.tensorRegionFromEntry(shard, entry) catch return error.InvalidExpertTensor;
}

/// A rate-grouped layer's tensors (`<proj>_proj.gN.<trellis|suh|svh>`) as one span per expert and component, the
/// groups in order. The component metadata is the widest rate's and the average expert's bytes, which is what the
/// ledger bills; a grouped layer is cut into per-group slot pools by `LayerGroups`, never by `slot_bytes`.
fn populateExl3GroupedLayer(
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    files_list: *std.ArrayList(SourceFile),
    store: *QuantStore,
    prefix: []const u8,
    layer: u16,
    metadata_ready: bool,
    open_fds: bool,
) !void {
    const geometry = store.geometry;
    var plan = gl.Layout.init(geometry.hidden, geometry.intermediate, .{ .n = geometry.exl3_n });
    plan.rates = geometry.exl3_rates;
    var pieces: pack.GroupPieces = @splat(@splat(.{}));
    var start_buf: [192]u8 = undefined;
    const start = std.fmt.bufPrint(&start_buf, "{s}{d}.mlp.switch_mlp.", .{ prefix, layer }) catch return error.InvalidExpertGeometry;
    var it = catalog.weight_map.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        if (!std.mem.startsWith(u8, key, start)) continue;
        const shard_name = entry.value_ptr.*;
        const name = try gl.Name.parse(key[start.len..]);
        const file = try openSource(allocator, files_list, catalog, shard_name, open_fds);
        if (name.part == 0) {
            const shard = catalog.shardByName(shard_name) orelse return error.MissingExpertShard;
            try @import("sushi_exl3").shardTileOrderAgrees(store.tile_order, shard.metaValue("tile_order"));
        }
        const region = try catalogTensorRegion(catalog, shard_name, key);
        const dtype: gl.Dtype = switch (region.dtype) {
            .u16 => .u16,
            .f16 => .f16,
            else => .other,
        };
        if (region.shape[0] == 0 or region.tensor_bytes % region.shape[0] != 0) return error.InvalidExpertTensor;
        const full_per_expert = region.tensor_bytes / region.shape[0];
        var sliced_shape: [8]u64 = undefined;
        if (region.rank > sliced_shape.len) return error.InvalidExpertTensor;
        @memcpy(sliced_shape[0..region.rank], region.shape[0..region.rank]);
        var lo_off: u64 = 0;
        var out_per_expert: u64 = full_per_expert;
        var strided: ?pack.Strided = null;
        if (geometry.tp_moe_slice) |sl| {
            const slice_ax: ?usize = switch (name.part) {
                0 => if (name.projection == 2) (if (name.pair_major) @as(usize, 2) else @as(usize, 1)) else (if (name.pair_major) @as(usize, 1) else @as(usize, 2)),
                1 => if (name.projection == 2) @as(usize, 1) else null,
                2 => if (name.projection < 2) @as(usize, 1) else null,
                else => null,
            };
            if (slice_ax) |ax| {
                if (ax == 0 or ax >= region.rank or sl.grains == 0 or sl.lo >= sl.hi or sl.hi > sl.grains) return error.InvalidExpertTensor;
                const ax_dim = region.shape[ax];
                if (ax_dim % sl.grains != 0) return error.InvalidExpertTensor;
                var outer: u64 = 1;
                for (1..ax) |di| outer *= region.shape[di];
                var inner: u64 = 2; // u16 & f16 are both 2 bytes
                for (ax + 1..region.rank) |di| inner *= region.shape[di];
                const run_bytes = ax_dim * inner;
                const grain_bytes = run_bytes / sl.grains;
                lo_off = @as(u64, sl.lo) * grain_bytes;
                const piece_bytes = @as(u64, sl.hi - sl.lo) * grain_bytes;
                sliced_shape[ax] = ax_dim / sl.grains * (sl.hi - sl.lo);
                out_per_expert = outer * piece_bytes;
                if (outer > 1) strided = .{ .outer = @intCast(outer), .stride = run_bytes, .piece = piece_bytes };
            }
        }
        _ = try plan.add(key[start.len..], sliced_shape[0..region.rank], dtype);
        // Components run (weight, scales, biases) per projection, as (trellis, suh, svh) do here.
        pieces[name.group][name.projection * 3 + name.part] = .{
            .file = file,
            .base = std.math.add(u64, std.math.add(u64, region.data_offset, region.tensor_offset) catch return error.InvalidExpertTensor, lo_off) catch return error.InvalidExpertTensor,
            .per_expert = out_per_expert,
            .per_expert_file = full_per_expert,
            .strided = strided,
            .experts = @intCast(region.shape[0]),
        };
    }
    try plan.finish(geometry.experts, 1, false, geometry.experts);
    // A pair-major pack starts every trellis on a page of its shard, so its pools start on pages and a fill can skip the bounce.
    // On-the-fly TP slicing offsets into an unsplit shard, so skip page-aligned bounce bypass.
    const on_pages = store.tile_order == .pair_major and geometry.tp_moe_slice == null;
    const layer_spans = store.spans[@as(usize, layer) * geometry.experts * component_count ..][0 .. @as(usize, geometry.experts) * component_count];
    const cut = try pack.groupedLayerSpans(
        &plan,
        &pieces,
        .{ .experts = geometry.experts, .hidden = geometry.hidden, .intermediate = geometry.intermediate },
        geometry.drop,
        layer,
        if (on_pages) @intCast(io_mod.pageSize()) else 0,
        layer_spans,
    );
    const lg = cut.groups;
    const weight_total = cut.weight_total;
    store.layer_groups[layer] = lg;

    for (0..component_count) |ci| {
        const c: Component = @fromBackingInt(@intCast(ci));
        const pi: usize = @backingInt(projectionOf(c));
        const in_dim: u32 = if (pi == 2) geometry.intermediate else geometry.hidden;
        const out_dim: u32 = if (pi == 2) geometry.hidden else geometry.intermediate;
        switch (partOf(c)) {
            .weight => {
                var widest: u32 = 0;
                for (0..plan.count) |g| widest = @max(widest, lg.n[g][pi]);
                const average = (weight_total[pi] + geometry.kept() - 1) / geometry.kept();
                if (!metadata_ready) {
                    store.rows[ci] = in_dim / 16;
                    store.cols[ci] = out_dim / 16 * widest;
                    store.dtypes[ci] = .u16;
                    store.slot_bytes[ci] = average;
                } else {
                    store.cols[ci] = @max(store.cols[ci], out_dim / 16 * widest);
                    store.slot_bytes[ci] = @max(store.slot_bytes[ci], average);
                }
                store.packed_n[ci] = @max(store.packed_n[ci], widest);
            },
            .scales, .biases => {
                const width: u32 = if (partOf(c) == .scales) in_dim else out_dim;
                if (!metadata_ready) {
                    store.rows[ci] = 1;
                    store.cols[ci] = width;
                    store.dtypes[ci] = .f16;
                    store.slot_bytes[ci] = @as(u64, width) * 2;
                } else if (store.rows[ci] != 1 or store.cols[ci] != width or store.dtypes[ci] != .f16) {
                    return error.MixedExpertBankGeometry;
                }
            },
        }
    }
}

fn deinitSourceFile(allocator: std.mem.Allocator, file: *SourceFile) void {
    if (file.fd >= 0) _ = std.c.close(file.fd);
    allocator.free(file.name);
}

fn openSource(allocator: std.mem.Allocator, list: *std.ArrayList(SourceFile), catalog: *const CheckpointCatalog, name: []const u8, open_fds: bool) !u16 {
    for (list.items, 0..) |file, i| {
        if (std.mem.eql(u8, file.name, name)) return @intCast(i);
    }
    if (catalog.shardByName(name) == null) return error.MissingExpertShard;
    if (list.items.len >= std.math.maxInt(u16)) return error.TooManyExpertShards;
    var fd: std.c.fd_t = -1;
    if (open_fds) {
        const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ catalog.dir_path, name }, 0);
        defer allocator.free(path);
        fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.MissingExpertShard;
        _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
    }
    errdefer if (fd >= 0) {
        _ = std.c.close(fd);
    };
    const owned_name = try allocator.dupe(u8, name);
    errdefer allocator.free(owned_name);
    try list.append(allocator, .{ .name = owned_name, .fd = fd });
    return @intCast(list.items.len - 1);
}

fn validateMxfp4IndividualMap(
    layout: Layout,
    map: WeightMap,
    geometry: Geometry,
) !void {
    const moe_end = geometry.moeEnd();
    const state = inspectMxfp4IndividualMap(
        layout,
        map,
        moe_end,
        geometry.experts,
        geometry.first_moe_layer,
    );
    if (!state.seen) return error.MissingExpertTensor;
    if (state.dense_prefix) return error.Mxfp4DensePrefixMismatch;
    if (state.malformed or state.out_of_range or hasAnyAlternativeExpertKey(map, geometry.layers, true))
        return error.InvalidSafetensorsIndex;
    if (!mxfp4IndividualBankCompleteFromFirst(
        layout,
        map,
        moe_end,
        geometry.experts,
        geometry.first_moe_layer,
    ))
        return error.MissingExpertTensor;
}

fn populateMxfp4IndividualStore(
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    files_list: *std.ArrayList(SourceFile),
    store: *QuantStore,
    open_fds: bool,
) !void {
    const geometry = store.geometry;
    try validateMxfp4IndividualMap(store.layout, WeightMap.fromCatalog(&catalog.weight_map), geometry);

    var metadata_ready = false;
    var key_buf: [192]u8 = undefined;
    for (geometry.first_moe_layer..geometry.moeEnd()) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        for (0..geometry.experts) |expert_usize| {
            const expert: u16 = @intCast(expert_usize);
            for ([_]Projection{ .gate, .up, .down }) |projection| {
                const in_dim: u64 = if (projection == .down) geometry.intermediate else geometry.hidden;
                const out_rows: u64 = if (projection == .down) geometry.hidden else geometry.intermediate;
                if (in_dim % 32 != 0) return error.UnsupportedExpertQuant;
                for ([_]Part{ .weight, .scales }) |part| {
                    const c: Component = if (part == .weight) weightOf(projection) else scalesOf(projection);
                    const key = individualKey(store.layout, &key_buf, layer, expert, projection, part) catch
                        return error.InvalidExpertGeometry;
                    const shard_name = catalog.weight_map.get(key) orelse return error.MissingExpertTensor;
                    const file = try openSource(allocator, files_list, catalog, shard_name, open_fds);
                    const region = try catalogTensorRegion(catalog, shard_name, key);
                    if (region.rank != 2 or region.dtype != .u8 or
                        region.shape[0] != out_rows)
                        return error.InvalidExpertTensor;
                    const raw_cols: u64 = if (part == .weight) in_dim / 2 else in_dim / 32;
                    const canonical_cols: u64 = if (part == .weight) in_dim / 8 else in_dim / 32;
                    if (region.shape[1] != raw_cols or raw_cols > std.math.maxInt(u32) or
                        canonical_cols > std.math.maxInt(u32))
                        return error.InvalidExpertTensor;
                    const expected_bytes = std.math.mul(u64, out_rows, raw_cols) catch return error.InvalidExpertTensor;
                    if (region.tensor_bytes != expected_bytes) return error.InvalidExpertTensor;
                    const canonical_dtype: io_mod.Dtype = if (part == .weight) .u32 else .u8;
                    const slot_bytes = region.tensor_bytes;
                    const ci = @backingInt(c);
                    if (!metadata_ready) {
                        store.rows[ci] = @intCast(out_rows);
                        store.cols[ci] = @intCast(canonical_cols);
                        store.dtypes[ci] = canonical_dtype;
                        store.slot_bytes[ci] = slot_bytes;
                    } else if (store.rows[ci] != out_rows or store.cols[ci] != canonical_cols or
                        store.dtypes[ci] != canonical_dtype or store.slot_bytes[ci] != slot_bytes)
                    {
                        return error.MixedExpertBankGeometry;
                    }
                    const base = std.math.add(u64, region.data_offset, region.tensor_offset) catch return error.InvalidExpertTensor;
                    store.spans[store.sourceIndex(layer, expert, c)] = .{
                        .file = file,
                        .offset = base,
                        .len = slot_bytes,
                    };
                    if (layer == geometry.first_moe_layer and expert == 0 and
                        projection == .down and part == .scales)
                        metadata_ready = true;
                }
            }
        }
    }
    if (!metadata_ready) return error.MissingExpertTensor;
}

/// Write a small raw MiMo expert source fixture. The payload intentionally
/// stores each expert as down, gate, up, unlike Component order, so tests prove
/// that spans come from each header entry rather than a guessed fixed stride.
pub fn writeTinyMxfp4IndividualCheckpoint(
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    experts: u16,
    hidden: u32,
    inter: u32,
) ![]u8 {
    if (experts == 0 or hidden == 0 or inter == 0 or hidden % 32 != 0 or inter % 32 != 0)
        return error.InvalidExpertGeometry;
    const io = std.Io.Threaded.global_single_threaded.io();
    const Plan = struct {
        offset: u64,
        len: u64,
        scale: bool,
    };
    var plans: std.ArrayList(Plan) = .empty;
    defer plans.deinit(allocator);
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(allocator);
    try header.append(allocator, '{');
    try index.appendSlice(allocator, "{\"weight_map\":{");

    var payload_len: u64 = 0;
    var key_buf: [192]u8 = undefined;
    var entry_count: usize = 0;
    for (0..experts) |expert_usize| {
        const expert: u16 = @intCast(expert_usize);
        for ([_]Projection{ .down, .gate, .up }) |projection| {
            const in_dim: u64 = if (projection == .down) inter else hidden;
            const rows: u64 = if (projection == .down) hidden else inter;
            for ([_]Part{ .weight, .scales }) |part| {
                const key = try mxfp4IndividualTensorKey(&key_buf, 1, expert, projection, part);
                const cols = if (part == .weight) in_dim / 2 else in_dim / 32;
                const len = std.math.mul(u64, rows, cols) catch return error.InvalidExpertGeometry;
                const sep: []const u8 = if (entry_count == 0) "" else ",";
                const entry = try std.fmt.allocPrint(
                    allocator,
                    "{s}\"{s}\":{{\"dtype\":\"U8\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}",
                    .{ sep, key, rows, cols, payload_len, payload_len + len },
                );
                defer allocator.free(entry);
                try header.appendSlice(allocator, entry);
                const mapping = try std.fmt.allocPrint(allocator, "{s}\"{s}\":\"mxfp4-individual.safetensors\"", .{ sep, key });
                defer allocator.free(mapping);
                try index.appendSlice(allocator, mapping);
                try plans.append(allocator, .{ .offset = payload_len, .len = len, .scale = part == .scales });
                payload_len = std.math.add(u64, payload_len, len) catch return error.InvalidExpertGeometry;
                entry_count += 1;
            }
        }
    }
    try header.append(allocator, '}');
    try index.appendSlice(allocator, "}}");

    const payload_size: usize = std.math.cast(usize, payload_len) orelse return error.InvalidExpertGeometry;
    const total_size = std.math.add(usize, 8 + header.items.len, payload_size) catch return error.InvalidExpertGeometry;
    const file_bytes = try allocator.alloc(u8, total_size);
    errdefer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.items.len, .little);
    @memcpy(file_bytes[8..][0..header.items.len], header.items);
    const payload = file_bytes[8 + header.items.len ..];
    for (plans.items, 0..) |plan, i| {
        const out = payload[@intCast(plan.offset)..][0..@intCast(plan.len)];
        for (out, 0..) |*byte, j| {
            const salt: usize = if (plan.scale) 0xA7 else 0x31;
            byte.* = @truncate(j * 17 + i * 29 + salt);
        }
    }
    try dir.writeFile(io, .{ .sub_path = "mxfp4-individual.safetensors", .data = file_bytes });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    return file_bytes;
}

test "quantized expert geometry solves bits and group size from packed shapes" {
    const t = std.testing;
    try t.expectEqual(QuantGeom{ .bits = 4, .group_size = 64 }, affineGeomFromShapes(320, 40, 2560).?);
    try t.expectEqual(QuantGeom{ .bits = 4, .group_size = 64 }, affineGeomFromShapes(80, 10, 640).?);
    try t.expectEqual(QuantGeom{ .bits = 8, .group_size = 64 }, affineGeomFromShapes(640, 40, 2560).?);
    try t.expect(affineGeomFromShapes(0, 40, 2560) == null);
    try t.expect(affineGeomFromShapes(320, 40, 0) == null);
    try t.expect(affineGeomFromShapes(321, 40, 2560) == null);
}

test "routed expert layout is read off the weight map" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    const fused =
        \\{"weight_map":{"model.language_model.layers.0.mlp.experts.gate_up_proj":"a","model.language_model.layers.0.mlp.experts.down_proj":"a"}}
    ;
    const split =
        \\{"weight_map":{"language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight":"a","language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales":"a","language_model.model.layers.0.mlp.switch_mlp.gate_proj.biases":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.weight":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.scales":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.biases":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.weight":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.scales":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.biases":"a"}}
    ;
    const dense =
        \\{"weight_map":{"language_model.model.layers.0.mlp.gate_proj.weight":"a"}}
    ;
    try t.expectEqual(Layout.bf16_fused, layoutFromIndexJson(t.allocator, "qwen4_exp", fused, 1).?);
    try t.expectEqual(Layout.quantized_split, layoutFromIndexJson(t.allocator, "qwen4_exp", split, 1).?);
    try t.expect(layoutFromIndexJson(t.allocator, "qwen4_exp", dense, 1) == null);
    try t.expect(layoutFromIndexJson(t.allocator, "qwen4_exp", split, 2) == null);
    try t.expect(isRoutedExpertKey(.quantized_split, "language_model.model.layers.3.mlp.switch_mlp.down_proj.scales"));
    try t.expect(!isRoutedExpertKey(.quantized_split, "language_model.model.layers.3.mlp.shared_expert.down_proj.scales"));
    try t.expect(isRoutedExpertKey(.bf16_fused, "model.language_model.layers.3.mlp.experts.down_proj"));
    const exl3 =
        \\{"weight_map":{"language_model.model.layers.0.mlp.switch_mlp.gate_proj.trellis":"a","language_model.model.layers.0.mlp.switch_mlp.gate_proj.suh":"a","language_model.model.layers.0.mlp.switch_mlp.gate_proj.svh":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.trellis":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.suh":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.svh":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.trellis":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.suh":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.svh":"a"}}
    ;
    try t.expectEqual(Layout.exl3_k4, layoutFromIndexJson(t.allocator, "qwen4_exp", exl3, 1).?);
    try t.expect(isRoutedExpertKey(.exl3_k4, "language_model.model.layers.3.mlp.switch_mlp.gate_proj.trellis"));
    try t.expect(isRoutedExpertKey(.exl3_k4, "language_model.mtp.layers.0.mlp.switch_mlp.down_proj.suh"));
    try t.expect(!isRoutedExpertKey(.exl3_k4, "language_model.model.layers.3.mlp.shared_expert.down_proj.weight"));
}

// An STQ pack's constants live in the codebook table config.json's expert_quant names (`parseExpertQuant`), never as
// per-tensor keys: the index lists only trellis/suh/svh, and a projection with other parts is no EXL3 bank.
test "an EXL3 index is the EXL3 layout when the codebook table is named in config only" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    const served =
        \\{"weight_map":{"language_model.model.layers.0.mlp.switch_mlp.gate_proj.trellis":"a","language_model.model.layers.0.mlp.switch_mlp.gate_proj.suh":"a","language_model.model.layers.0.mlp.switch_mlp.gate_proj.svh":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.trellis":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.suh":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.svh":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.trellis":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.suh":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.svh":"a"}}
    ;
    const per_tensor =
        \\{"weight_map":{"language_model.model.layers.0.mlp.switch_mlp.gate_proj.trellis":"a","language_model.model.layers.0.mlp.switch_mlp.gate_proj.suh":"a","language_model.model.layers.0.mlp.switch_mlp.gate_proj.svh":"a","language_model.model.layers.0.mlp.switch_mlp.gate_proj.s1":"a","language_model.model.layers.0.mlp.switch_mlp.gate_proj.beta_mask":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.trellis":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.suh":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.svh":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.s1":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.beta_mask":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.trellis":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.suh":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.svh":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.s1":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.beta_mask":"a"}}
    ;
    try t.expectEqual(Layout.exl3_k4, layoutFromIndexJson(t.allocator, "qwen4_exp", served, 1).?);
    try t.expect(layoutFromIndexJson(t.allocator, "qwen4_exp", per_tensor, 1) != Layout.exl3_k4);
}

test "layout resolution is qwen4_exp only: the same index declares nothing for another arch" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    const fused =
        \\{"weight_map":{"model.language_model.layers.0.mlp.experts.gate_up_proj":"a","model.language_model.layers.0.mlp.experts.down_proj":"a"}}
    ;
    const split =
        \\{"weight_map":{"language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight":"a","language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales":"a","language_model.model.layers.0.mlp.switch_mlp.gate_proj.biases":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.weight":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.scales":"a","language_model.model.layers.0.mlp.switch_mlp.up_proj.biases":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.weight":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.scales":"a","language_model.model.layers.0.mlp.switch_mlp.down_proj.biases":"a"}}
    ;
    try t.expect(isExpertStreamingArch("qwen4_exp"));
    for ([_][]const u8{ "qwen4_exp_text", "mimo_v2_text", "not_a_served_arch", "" }) |mt| {
        try t.expect(!isExpertStreamingArch(mt));
        try t.expect(layoutFromIndexJson(t.allocator, mt, split, 1) == null);
        try t.expect(layoutFromIndexJson(t.allocator, mt, fused, 1) == null);
    }
}

test "mxfp4 geometry proves native U32/U8 biasless 4-bit group-32 storage" {
    const t = std.testing;
    try t.expectEqual(
        QuantGeom{ .bits = 4, .group_size = 32 },
        mxfp4GeomFromShapes(512, 128, 4096, .u32, .u8, false).?,
    );
    try t.expect(mxfp4GeomFromShapes(512, 128, 4096, .bf16, .u8, false) == null);
    try t.expect(mxfp4GeomFromShapes(512, 128, 4096, .u32, .bf16, false) == null);
    try t.expect(mxfp4GeomFromShapes(512, 128, 4096, .u32, .u8, true) == null);
    try t.expect(mxfp4GeomFromShapes(256, 128, 4096, .u32, .u8, false) == null);
    try t.expect(mxfp4GeomFromShapes(512, 64, 4096, .u32, .u8, false) == null);
}

test "mxfp4 layout requires the complete converter bank and never claims the raw HF source" {
    try test_note.needArchs(&.{"mimo2"});
    const t = std.testing;
    const mxfp4_index =
        \\{"weight_map":{
        \\ "model.layers.1.mlp.switch_mlp.gate_proj.weight":"experts.safetensors",
        \\ "model.layers.1.mlp.switch_mlp.gate_proj.scales":"experts.safetensors",
        \\ "model.layers.1.mlp.switch_mlp.up_proj.weight":"experts.safetensors",
        \\ "model.layers.1.mlp.switch_mlp.up_proj.scales":"experts.safetensors",
        \\ "model.layers.1.mlp.switch_mlp.down_proj.weight":"experts.safetensors",
        \\ "model.layers.1.mlp.switch_mlp.down_proj.scales":"experts.safetensors"
        \\}}
    ;
    const missing_scale =
        \\{"weight_map":{
        \\ "model.layers.1.mlp.switch_mlp.gate_proj.weight":"experts.safetensors",
        \\ "model.layers.1.mlp.switch_mlp.gate_proj.scales":"experts.safetensors",
        \\ "model.layers.1.mlp.switch_mlp.up_proj.weight":"experts.safetensors",
        \\ "model.layers.1.mlp.switch_mlp.up_proj.scales":"experts.safetensors",
        \\ "model.layers.1.mlp.switch_mlp.down_proj.weight":"experts.safetensors"
        \\}}
    ;
    const raw_hf =
        \\{"weight_map":{
        \\ "model.layers.1.mlp.experts.0.gate_proj.weight":"experts.safetensors"
        \\}}
    ;
    try t.expectEqual(Layout.mxfp4_split, layoutFromIndexJson(t.allocator, "mimo_v2", mxfp4_index, 2).?);
    try t.expect(layoutFromIndexJson(t.allocator, "mimo_v2", missing_scale, 2) == null);
    try t.expect(layoutFromIndexJson(t.allocator, "mimo_v2", raw_hf, 2) == null);
    try t.expect(layoutFromIndexJson(t.allocator, "qwen4_exp", mxfp4_index, 2) == null);
    try t.expect(isRoutedExpertKey(.mxfp4_split, "model.layers.1.mlp.switch_mlp.down_proj.scales"));
    try t.expect(!isRoutedExpertKey(.mxfp4_split, "model.layers.1.mlp.experts.0.down_proj.weight"));
}

test "mxfp4 individual source detection requires every expert pair and rejects mixed families" {
    try test_note.needArchs(&.{"mimo2"});
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw_file = try writeTinyMxfp4IndividualCheckpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw_file);
    const index = try tmp.dir.readFileAlloc(t.io, "model.safetensors.index.json", t.allocator, .limited(8 * 1024 * 1024));
    defer t.allocator.free(index);

    try t.expectEqual(
        Layout.mxfp4_individual,
        layoutFromIndexJsonWithFirstMoe(t.allocator, "mimo_v2", index, 2, 1).?,
    );
    try t.expect(layoutFromIndexJsonWithFirstMoe(t.allocator, "qwen4_exp", index, 2, 1) == null);
    try t.expect(isRoutedExpertKey(.mxfp4_individual, "model.layers.1.mlp.experts.0.gate_proj.weight"));
    try t.expect(isRoutedExpertKey(.mxfp4_individual, "model.layers.1.mlp.experts.0.gate_proj.weight_scale"));
    try t.expect(!isRoutedExpertKey(.mxfp4_individual, "model.layers.1.mlp.experts.0.gate_proj.weight_scale_inv"));
    try t.expect(!isRoutedExpertKey(.mxfp4_individual, "model.layers.1.mlp.experts.gate_up_proj"));

    var key_buf: [192]u8 = undefined;
    const missing_key = try mxfp4IndividualTensorKey(&key_buf, 1, 0, .gate, .scales);
    const missing_needle = try std.fmt.allocPrint(
        t.allocator,
        "\"{s}\":\"mxfp4-individual.safetensors\",",
        .{missing_key},
    );
    defer t.allocator.free(missing_needle);
    const missing = try std.mem.replaceOwned(u8, t.allocator, index, missing_needle, "");
    defer t.allocator.free(missing);
    try t.expect(layoutFromIndexJsonWithFirstMoe(t.allocator, "mimo_v2", missing, 2, 1) == null);

    const bad_scale_key = "model.layers.1.mlp.experts.0.gate_proj.weight_scale_inv";
    const bad_scale_index = try std.fmt.allocPrint(
        t.allocator,
        "{s},\"{s}\":\"mxfp4-individual.safetensors\"{s}",
        .{ index[0 .. index.len - 2], bad_scale_key, "}}" },
    );
    defer t.allocator.free(bad_scale_index);
    try t.expect(layoutFromIndexJsonWithFirstMoe(t.allocator, "mimo_v2", bad_scale_index, 2, 1) == null);

    const dense_prefix_key = "model.layers.0.mlp.experts.0.gate_proj.weight";
    const dense_prefix_index = try std.fmt.allocPrint(
        t.allocator,
        "{s},\"{s}\":\"mxfp4-individual.safetensors\"{s}",
        .{ index[0 .. index.len - 2], dense_prefix_key, "}}" },
    );
    defer t.allocator.free(dense_prefix_index);
    try t.expect(layoutFromIndexJsonWithFirstMoe(t.allocator, "mimo_v2", dense_prefix_index, 2, 1) == null);

    const mixed_key = "model.layers.1.mlp.switch_mlp.gate_proj.weight";
    const mixed_index = try std.fmt.allocPrint(
        t.allocator,
        "{s},\"{s}\":\"mxfp4-individual.safetensors\"{s}",
        .{ index[0 .. index.len - 2], mixed_key, "}}" },
    );
    defer t.allocator.free(mixed_index);
    try t.expect(layoutFromIndexJsonWithFirstMoe(t.allocator, "mimo_v2", mixed_index, 2, 1) == null);
}

test "mxfp4 individual source preserves permuted raw offsets and canonical slab geometry" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw_file = try writeTinyMxfp4IndividualCheckpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw_file);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const geometry = Geometry{ .layers = 2, .experts = 2, .hidden = 32, .intermediate = 32, .first_moe_layer = 1 };
    var store = try QuantStore.openForLayout(t.allocator, path_buf[0..path_len], geometry, .mxfp4_individual);
    defer store.deinit();

    try t.expectEqual(Layout.mxfp4_individual, store.layout);
    try t.expect(!store.hasExpertLayer(0));
    try t.expect(store.hasExpertLayer(1));
    try t.expectEqual(@as(u64, 512), store.slotBytes(.gate_w));
    try t.expectEqual(@as(u64, 32), store.slotBytes(.gate_s));
    try t.expectEqual(@as(u32, 32), store.rowsOf(.gate_w));
    try t.expectEqual(@as(u32, 4), store.colsOf(.gate_w));
    try t.expectEqual(io_mod.Dtype.u32, store.dtypeOf(.gate_w));
    try t.expectEqual(io_mod.Dtype.u8, store.dtypeOf(.gate_s));
    try t.expectEqual(QuantGeom{ .bits = 4, .group_size = 32 }, store.geomOf(.gate_w));
    try t.expect(!store.componentPresent(.gate_b));
    try t.expect(store.span(1, 1, .down_w).offset < store.span(1, 1, .gate_w).offset);
    try t.expect(store.span(1, 1, .gate_w).offset < store.span(1, 1, .up_w).offset);

    const total: usize = @intCast(store.expertBytes());
    const got = try t.allocator.alloc(u8, total);
    defer t.allocator.free(got);
    try store.readExpert(1, 1, got);
    var at: usize = 0;
    for (0..component_count) |ci| {
        const c: Component = @fromBackingInt(@intCast(ci));
        if (!store.componentPresent(c)) continue;
        const span_value = store.span(1, 1, c);
        const len: usize = @intCast(span_value.len);
        const source = raw_file[@intCast(span_value.offset)..][0..len];
        try t.expectEqualSlices(u8, source, got[at..][0..len]);
        at += len;
    }
    try t.expectEqual(total, at);
}

test "mxfp4 individual source rejects missing and malformed weights or scales" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const io = t.io;
    const raw_file = try writeTinyMxfp4IndividualCheckpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw_file);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    const model_path = path_buf[0..path_len];
    const geometry = Geometry{ .layers = 2, .experts = 2, .hidden = 32, .intermediate = 32, .first_moe_layer = 1 };
    const index = try tmp.dir.readFileAlloc(io, "model.safetensors.index.json", t.allocator, .limited(8 * 1024 * 1024));
    defer t.allocator.free(index);

    var key_buf: [192]u8 = undefined;
    const scale_key = try mxfp4IndividualTensorKey(&key_buf, 1, 0, .gate, .scales);
    const missing_needle = try std.fmt.allocPrint(t.allocator, "\"{s}\":\"mxfp4-individual.safetensors\",", .{scale_key});
    defer t.allocator.free(missing_needle);
    const missing_index = try std.mem.replaceOwned(u8, t.allocator, index, missing_needle, "");
    defer t.allocator.free(missing_index);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = missing_index });
    try expectError(
        error.MissingExpertTensor,
        QuantStore.openForLayout(t.allocator, model_path, geometry, .mxfp4_individual),
    );
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });

    const weight_key = try mxfp4IndividualTensorKey(&key_buf, 1, 0, .gate, .weight);
    const old_weight = try std.fmt.allocPrint(t.allocator, "\"{s}\":{{\"dtype\":\"U8\",\"shape\":[32,16]", .{weight_key});
    defer t.allocator.free(old_weight);
    const new_weight = try std.fmt.allocPrint(t.allocator, "\"{s}\":{{\"dtype\":\"U32\",\"shape\":[32,16]", .{weight_key});
    defer t.allocator.free(new_weight);
    const malformed_weight = try std.mem.replaceOwned(u8, t.allocator, raw_file, old_weight, new_weight);
    defer t.allocator.free(malformed_weight);
    try tmp.dir.writeFile(io, .{ .sub_path = "mxfp4-individual.safetensors", .data = malformed_weight });
    try expectError(
        error.InvalidExpertTensor,
        QuantStore.openForLayout(t.allocator, model_path, geometry, .mxfp4_individual),
    );
    try tmp.dir.writeFile(io, .{ .sub_path = "mxfp4-individual.safetensors", .data = raw_file });

    const old_scale = try std.fmt.allocPrint(t.allocator, "\"{s}\":{{\"dtype\":\"U8\",\"shape\":[32,1]", .{scale_key});
    defer t.allocator.free(old_scale);
    const new_scale = try std.fmt.allocPrint(t.allocator, "\"{s}\":{{\"dtype\":\"U8\",\"shape\":[32,2]", .{scale_key});
    defer t.allocator.free(new_scale);
    const malformed_scale = try std.mem.replaceOwned(u8, t.allocator, raw_file, old_scale, new_scale);
    defer t.allocator.free(malformed_scale);
    try tmp.dir.writeFile(io, .{ .sub_path = "mxfp4-individual.safetensors", .data = malformed_scale });
    try expectError(
        error.InvalidExpertTensor,
        QuantStore.openForLayout(t.allocator, model_path, geometry, .mxfp4_individual),
    );
}

/// A synthetic index: dense layer 0, stacked EXL3 routed banks from `first_moe` on.
fn stackedExl3IndexJson(allocator: std.mem.Allocator, layers: u16, first_moe: u16) ![]u8 {
    var b: std.ArrayList(u8) = .empty;
    errdefer b.deinit(allocator);
    try b.appendSlice(allocator, "{\"weight_map\":{\"model.layers.0.mlp.gate_proj.weight\":\"a\"");
    var layer: u16 = first_moe;
    while (layer < layers) : (layer += 1) {
        for ([_][]const u8{ "gate", "up", "down" }) |proj| {
            for ([_][]const u8{ "trellis", "suh", "svh" }) |part| {
                try b.print(allocator, ",\"model.layers.{d}.mlp.switch_mlp.{s}_proj.{s}\":\"a\"", .{ layer, proj, part });
            }
        }
    }
    try b.appendSlice(allocator, "}}");
    return b.toOwnedSlice(allocator);
}

test "mimo_v2 EXL3 stacked experts resolve as a layout and keep the dense prefix" {
    try test_note.needArchs(&.{"mimo2"});
    const t = std.testing;
    const index = try stackedExl3IndexJson(t.allocator, 3, 1);
    defer t.allocator.free(index);
    try t.expectEqual(Layout.exl3_k4, layoutFromIndexJsonWithFirstMoe(t.allocator, "mimo_v2", index, 3, 1).?);
    try t.expect(isRoutedExpertKey(.exl3_k4, "model.layers.1.mlp.switch_mlp.gate_proj.trellis"));
    try t.expect(!isRoutedExpertKey(.exl3_k4, "model.layers.1.mlp.gate.weight"));
    // A MoE layer short of its bank is not a pack.
    const short = try stackedExl3IndexJson(t.allocator, 3, 2);
    defer t.allocator.free(short);
    try t.expect(layoutFromIndexJsonWithFirstMoe(t.allocator, "mimo_v2", short, 3, 1) == null);
    // The qwen4 nesting stays its own probe.
    try t.expect(layoutFromIndexJsonWithFirstMoe(t.allocator, "qwen4_exp", index, 3, 1) == null);
}

test "mimo_v2 EXL3 beside an MXFP4 bank is a mixed pack and resolves to nothing" {
    const t = std.testing;
    const index = try stackedExl3IndexJson(t.allocator, 2, 1);
    defer t.allocator.free(index);
    var key_buf: [192]u8 = undefined;
    const mxfp4 = try mxfp4TensorKey(&key_buf, 1, .gate, .weight);
    const mixed = try std.fmt.allocPrint(t.allocator, "{s},\"{s}\":\"a\"}}}}", .{ index[0 .. index.len - 2], mxfp4 });
    defer t.allocator.free(mixed);
    try t.expect(layoutFromIndexJsonWithFirstMoe(t.allocator, "mimo_v2", mixed, 2, 1) == null);
    const individual = try mxfp4IndividualTensorKey(&key_buf, 1, 0, .gate, .weight);
    const mixed2 = try std.fmt.allocPrint(t.allocator, "{s},\"{s}\":\"a\"}}}}", .{ index[0 .. index.len - 2], individual });
    defer t.allocator.free(mixed2);
    try t.expect(layoutFromIndexJsonWithFirstMoe(t.allocator, "mimo_v2", mixed2, 2, 1) == null);
}

test "mimo_v2 is the only additional expert streaming architecture" {
    try test_note.needArchs(&.{ "qwen4", "mimo2" });
    const t = std.testing;
    try t.expect(isExpertStreamingArch("qwen4_exp"));
    try t.expect(isExpertStreamingArch("mimo_v2"));
    try t.expect(!isExpertStreamingArch("mimo_v2_text"));
    try t.expect(!isExpertStreamingArch("not_a_served_arch"));
}

test "GLM BF16 individual index recognizes separate gate up down experts" {
    try test_note.needArchs(&.{"glm5"});
    const t = std.testing;
    const raw =
        \\{"weight_map":{"model.language_model.layers.3.mlp.experts.0.gate_proj.weight":"gate.safetensors","model.language_model.layers.3.mlp.experts.0.up_proj.weight":"up.safetensors","model.language_model.layers.3.mlp.experts.0.down_proj.weight":"down.safetensors"}}
    ;
    try t.expect(layoutFromIndexJsonWithFirstMoe(t.allocator, "glm5_next", raw, 4, 3) != null);
}

test "DeepSeek expert keys round trip and the layout claims only the trunk's experts" {
    const t = std.testing;
    var buf: [96]u8 = undefined;
    for ([_]Projection{ .gate, .up, .down }) |projection| for ([_]Part{ .weight, .scales }) |part| {
        const key = try mxfp4W123TensorKey(&buf, 39, 383, projection, part);
        const parsed = parseW123Key(key).valid;
        try t.expectEqual(@as(u16, 39), parsed.layer);
        try t.expectEqual(@as(u16, 383), parsed.expert);
        try t.expectEqual(projection, parsed.projection);
        try t.expectEqual(part, parsed.part);
        try t.expect(isRoutedExpertKey(.mxfp4_w123, key));
        try t.expect(!isRoutedExpertKey(.mxfp4_individual, key));
    };
    try t.expectEqualStrings("layers.2.ffn.experts.5.w3.scale", try mxfp4W123TensorKey(&buf, 2, 5, .up, .scales));
    for ([_][]const u8{
        "mtp.0.ffn.experts.0.w1.weight",
        "layers.1.ffn.shared_experts.w1.weight",
        "layers.1.ffn.gate.weight",
        "layers.1.engram.embed.weight",
        "layers.1.ffn.experts.0.w1.bias",
    }) |key| try t.expect(!isRoutedExpertKey(.mxfp4_w123, key));
    try expectError(error.Mxfp4BiasUnsupported, mxfp4W123TensorKey(&buf, 0, 0, .gate, .biases));
}

test "GLM EXL3 index uses native source nesting and refuses mixed expert formats" {
    try test_note.needArchs(&.{"glm5"});
    const raw =
        \\{"weight_map":{
        \\"model.language_model.layers.3.mlp.switch_mlp.gate_proj.trellis":"g.safetensors",
        \\"model.language_model.layers.3.mlp.switch_mlp.gate_proj.suh":"g.safetensors",
        \\"model.language_model.layers.3.mlp.switch_mlp.gate_proj.svh":"g.safetensors",
        \\"model.language_model.layers.3.mlp.switch_mlp.up_proj.trellis":"u.safetensors",
        \\"model.language_model.layers.3.mlp.switch_mlp.up_proj.suh":"u.safetensors",
        \\"model.language_model.layers.3.mlp.switch_mlp.up_proj.svh":"u.safetensors",
        \\"model.language_model.layers.3.mlp.switch_mlp.down_proj.trellis":"d.safetensors",
        \\"model.language_model.layers.3.mlp.switch_mlp.down_proj.suh":"d.safetensors",
        \\"model.language_model.layers.3.mlp.switch_mlp.down_proj.svh":"d.safetensors"}}
    ;
    const layout = layoutFromIndexJsonWithFirstMoe(std.testing.allocator, "glm5_next", raw, 4, 3);
    try std.testing.expect(layout != null);
    try std.testing.expectEqual(Layout.exl3_k4, layout.?);
    try std.testing.expect(isRoutedExpertKey(.exl3_k4, "model.language_model.layers.3.mlp.switch_mlp.gate_proj.trellis"));
    const mixed = try std.fmt.allocPrint(std.testing.allocator, "{s},\"model.language_model.layers.3.mlp.experts.0.gate_proj.weight\":\"bad.safetensors\"}}}}", .{raw[0 .. raw.len - 2]});
    defer std.testing.allocator.free(mixed);
    try std.testing.expect(layoutFromIndexJsonWithFirstMoe(std.testing.allocator, "glm5_next", mixed, 4, 3) == null);
    const dense = try std.fmt.allocPrint(std.testing.allocator, "{s},\"model.language_model.layers.0.mlp.switch_mlp.up_proj.trellis\":\"bad.safetensors\"}}}}", .{raw[0 .. raw.len - 2]});
    defer std.testing.allocator.free(dense);
    try std.testing.expect(layoutFromIndexJsonWithFirstMoe(std.testing.allocator, "glm5_next", dense, 4, 3) == null);
}

test "a cached shard header types f16 and u16 tensors as the uncached read does" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const header =
        \\{"a":{"dtype":"U16","shape":[2,4],"data_offsets":[0,16]},"b":{"dtype":"F16","shape":[2,4],"data_offsets":[16,32]}}
    ;
    var bytes: [8 + header.len + 32]u8 = @splat(0);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "s.safetensors", .data = &bytes });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    var files: std.ArrayList(SourceFile) = .empty;
    defer {
        for (files.items) |*file| deinitSourceFile(t.allocator, file);
        files.deinit(t.allocator);
    }
    var cat = try CheckpointCatalog.open(t.allocator, t.io, path);
    defer cat.deinit();
    _ = try openSource(t.allocator, &files, &cat, "s.safetensors", true);
    const a = try io_mod.tensorRegionFromEntry(cat.shardOf(cat.get("a").?), cat.get("a").?);
    try t.expectEqual(io_mod.Dtype.u16, a.dtype);
    try t.expectEqual(@as(u8, 2), a.rank);
    try t.expectEqual(@as(u64, 2), a.shape[0]);
    try t.expectEqual(@as(u64, 4), a.shape[1]);
    try t.expectEqual(@as(u64, 0), a.tensor_offset);
    try t.expectEqual(@as(u64, 16), a.tensor_bytes);
    try t.expectEqual(@as(u64, 8 + header.len), a.data_offset);
    const b = try io_mod.tensorRegionFromEntry(cat.shardOf(cat.get("b").?), cat.get("b").?);
    try t.expectEqual(io_mod.Dtype.f16, b.dtype);
    try t.expectEqual(@as(u8, 2), b.rank);
    try t.expectEqual(@as(u64, 2), b.shape[0]);
    try t.expectEqual(@as(u64, 4), b.shape[1]);
    try t.expectEqual(@as(u64, 16), b.tensor_offset);
    try t.expectEqual(@as(u64, 16), b.tensor_bytes);
    try t.expectEqual(@as(u64, 8 + header.len), b.data_offset);
}

test "streamingLayoutOfDir names the layout of a supported arch and refuses any other" {
    try test_note.needArchs(&.{"qwen4"});
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const fused =
        \\{"weight_map":{"model.language_model.layers.0.mlp.experts.gate_up_proj":"a","model.language_model.layers.0.mlp.experts.down_proj":"a"}}
    ;
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = fused });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    try t.expectEqual(Layout.bf16_fused, try streamingLayoutOfDir(t.allocator, t.io, "qwen4_exp", path, 1, 0));
    try expectError(error.ExpertStreamingUnsupportedLayout, streamingLayoutOfDir(t.allocator, t.io, "not_a_served_arch", path, 1, 0));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":3}" });
    try expectError(error.InvalidSafetensorsIndex, streamingLayoutOfDir(t.allocator, t.io, "qwen4_exp", path, 1, 0));
}

/// Writes a synthetic three-bank BF16 checkpoint (`model.layers.{L}.moe.{gate,up,down}_proj.weight`)
/// for MoE layers `[first_moe_layer .. moeEnd())`, leaving dense prefix and trailing dense layers empty.
pub fn writeTinyBf16SplitCheckpoint(
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    geometry: Geometry,
) ![]u8 {
    const moe_end = geometry.moeEnd();
    if (geometry.layers == 0 or geometry.experts == 0 or geometry.hidden == 0 or geometry.intermediate == 0 or
        moe_end > geometry.layers or geometry.first_moe_layer >= moe_end)
        return error.InvalidExpertGeometry;
    const io = std.Io.Threaded.global_single_threaded.io();
    const Plan = struct { offset: u64, len: u64, tag: usize };
    var plans: std.ArrayList(Plan) = .empty;
    defer plans.deinit(allocator);
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(allocator);
    try header.append(allocator, '{');
    try index.appendSlice(allocator, "{\"weight_map\":{");

    var payload_len: u64 = 0;
    var key_buf: [192]u8 = undefined;
    var entry_count: usize = 0;
    for (geometry.first_moe_layer..moe_end) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        for ([_]Projection{ .gate, .up, .down }) |projection| {
            const rows: u64 = if (projection == .down) geometry.hidden else geometry.intermediate;
            const cols: u64 = if (projection == .down) geometry.intermediate else geometry.hidden;
            const len = std.math.mul(u64, std.math.mul(u64, geometry.experts, rows * cols) catch return error.InvalidExpertGeometry, 2) catch return error.InvalidExpertGeometry;
            const key = try splitBf16TensorKey(&key_buf, layer, projection);
            const sep: []const u8 = if (entry_count == 0) "" else ",";
            const entry = try std.fmt.allocPrint(
                allocator,
                "{s}\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}",
                .{ sep, key, geometry.experts, rows, cols, payload_len, payload_len + len },
            );
            defer allocator.free(entry);
            try header.appendSlice(allocator, entry);
            const mapping = try std.fmt.allocPrint(allocator, "{s}\"{s}\":\"bf16-split.safetensors\"", .{ sep, key });
            defer allocator.free(mapping);
            try index.appendSlice(allocator, mapping);
            try plans.append(allocator, .{ .offset = payload_len, .len = len, .tag = layer_usize * 11 + @as(usize, @backingInt(projection)) * 3 + 1 });
            payload_len = std.math.add(u64, payload_len, len) catch return error.InvalidExpertGeometry;
            entry_count += 1;
        }
    }
    try header.append(allocator, '}');
    try index.appendSlice(allocator, "}}");

    const payload_size: usize = std.math.cast(usize, payload_len) orelse return error.InvalidExpertGeometry;
    const total_size = std.math.add(usize, 8 + header.items.len, payload_size) catch return error.InvalidExpertGeometry;
    const file_bytes = try allocator.alloc(u8, total_size);
    errdefer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.items.len, .little);
    @memcpy(file_bytes[8..][0..header.items.len], header.items);
    const payload = file_bytes[8 + header.items.len ..];
    for (plans.items) |plan| {
        const out = payload[@intCast(plan.offset)..][0..@intCast(plan.len)];
        for (out, 0..) |*byte, j| byte.* = @truncate(j * 13 + plan.tag * 37 + 0x5B);
    }
    try dir.writeFile(io, .{ .sub_path = "bf16-split.safetensors", .data = file_bytes });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    return file_bytes;
}

test "Geometry moeEnd, isMoeLayer, and moeLayerCount skip dense prefix and trailing dense layers" {
    const t = std.testing;
    const default_geo = Geometry{ .layers = 48, .experts = 256, .hidden = 4096, .intermediate = 2048, .first_moe_layer = 1 };
    try t.expectEqual(@as(u16, 48), default_geo.moeEnd());
    try t.expectEqual(@as(u16, 47), moeLayerCount(default_geo));
    try t.expect(!default_geo.isMoeLayer(0));
    try t.expect(default_geo.isMoeLayer(1));
    try t.expect(default_geo.isMoeLayer(47));
    try t.expect(!default_geo.isMoeLayer(48));

    const trailing_geo = Geometry{
        .layers = 92,
        .experts = 352,
        .hidden = 4096,
        .intermediate = 1536,
        .first_moe_layer = 3,
        .last_moe_layer_excl = 91,
    };
    try t.expectEqual(@as(u16, 91), trailing_geo.moeEnd());
    try t.expectEqual(@as(u16, 88), moeLayerCount(trailing_geo));
    try t.expect(!trailing_geo.isMoeLayer(0));
    try t.expect(!trailing_geo.isMoeLayer(2));
    try t.expect(trailing_geo.isMoeLayer(3));
    try t.expect(trailing_geo.isMoeLayer(90));
    try t.expect(!trailing_geo.isMoeLayer(91));
    try t.expect(!trailing_geo.isMoeLayer(92));

    const invalid_geo = Geometry{ .layers = 8, .experts = 4, .hidden = 64, .intermediate = 32, .first_moe_layer = 5, .last_moe_layer_excl = 4 };
    try t.expectEqual(@as(u16, 0), moeLayerCount(invalid_geo));
    const oob_geo = Geometry{ .layers = 8, .experts = 4, .hidden = 64, .intermediate = 32, .first_moe_layer = 1, .last_moe_layer_excl = 9 };
    try t.expectEqual(@as(u16, 0), moeLayerCount(oob_geo));
}

test "bf16_split detection, trailing dense layer skipping, exact billing, and span readback" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // 6 layers: dense prefix 0..1, MoE 2..4, trailing dense 5.
    const geometry = Geometry{
        .layers = 6,
        .experts = 4,
        .hidden = 32,
        .intermediate = 16,
        .first_moe_layer = 2,
        .last_moe_layer_excl = 5,
    };
    const raw_file = try writeTinyBf16SplitCheckpoint(t.allocator, tmp.dir, geometry);
    defer t.allocator.free(raw_file);
    const index_raw = try tmp.dir.readFileAlloc(t.io, "model.safetensors.index.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(index_raw);

    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, index_raw, .{});
    defer parsed.deinit();
    const map = parsed.value.object.get("weight_map").?.object;

    try t.expectEqual(Layout.bf16_split, layoutOfWeightMapForSource(.split_bf16_banks, WeightMap.fromJson(&map), 6, 2, 5).?);
    // Requiring layer 5 as MoE fails because trailing dense layer 5 has no routed bank.
    try t.expect(layoutOfWeightMapForSource(.split_bf16_banks, WeightMap.fromJson(&map), 6, 2, null) == null);
    // Other sources never claim split_bf16_banks keys.
    try t.expect(layoutOfWeightMapForSource(.fused_banks, WeightMap.fromJson(&map), 6, 2, 5) == null);

    // Key predicate matches only routed 3D banks, never router or dense MLP keys.
    try t.expect(isRoutedExpertKey(.bf16_split, "model.layers.3.moe.gate_proj.weight"));
    try t.expect(isRoutedExpertKey(.bf16_split, "model.layers.3.moe.up_proj.weight"));
    try t.expect(isRoutedExpertKey(.bf16_split, "model.layers.3.moe.down_proj.weight"));
    try t.expect(!isRoutedExpertKey(.bf16_split, "model.layers.3.moe.gate.weight"));
    try t.expect(!isRoutedExpertKey(.bf16_split, "model.layers.3.moe.router_bias"));
    try t.expect(!isRoutedExpertKey(.bf16_split, "model.layers.0.mlp.gate_proj.weight"));
    try t.expect(!isRoutedExpertKey(.bf16_split, "model.layers.3.share_expert.gate_proj.weight"));

    // Stray routed bank on trailing dense layer 5 is rejected.
    const stray_json = try std.fmt.allocPrint(t.allocator, "{s},\"model.layers.5.moe.gate_proj.weight\":\"bf16-split.safetensors\"}}}}", .{index_raw[0 .. index_raw.len - 2]});
    defer t.allocator.free(stray_json);
    const stray_parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, stray_json, .{});
    defer stray_parsed.deinit();
    try t.expect(layoutOfWeightMapForSource(.split_bf16_banks, WeightMap.fromJson(&stray_parsed.value.object.get("weight_map").?.object), 6, 2, 5) == null);

    // Open QuantStore and verify exact metadata, active layer range, billing, and byte readback.
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    var store = try QuantStore.openForLayout(t.allocator, path, geometry, .bf16_split);
    defer store.deinit();

    try t.expectEqual(Layout.bf16_split, store.layout);
    try t.expect(!store.hasExpertLayer(0));
    try t.expect(!store.hasExpertLayer(1));
    try t.expect(store.hasExpertLayer(2));
    try t.expect(store.hasExpertLayer(4));
    try t.expect(!store.hasExpertLayer(5));

    try t.expect(store.componentPresent(.gate_w));
    try t.expect(store.componentPresent(.up_w));
    try t.expect(store.componentPresent(.down_w));
    try t.expect(!store.componentPresent(.gate_s));
    try t.expect(!store.componentPresent(.gate_b));
    try t.expect(!store.componentPresent(.up_s));
    try t.expect(!store.componentPresent(.down_b));

    const expected_proj: u64 = 16 * 32 * 2;
    try t.expectEqual(expected_proj, store.slotBytes(.gate_w));
    try t.expectEqual(expected_proj, store.slotBytes(.up_w));
    try t.expectEqual(expected_proj, store.slotBytes(.down_w));
    try t.expectEqual(@as(u64, 3 * expected_proj), store.expertBytes());
    try t.expectEqual(@as(u32, 16), store.rowsOf(.gate_w));
    try t.expectEqual(@as(u32, 32), store.colsOf(.gate_w));
    try t.expectEqual(@as(u32, 32), store.rowsOf(.down_w));
    try t.expectEqual(@as(u32, 16), store.colsOf(.down_w));
    try t.expectEqual(io_mod.Dtype.bf16, store.dtypeOf(.gate_w));
    try t.expectEqual(io_mod.Dtype.bf16, store.dtypeOf(.up_w));
    try t.expectEqual(io_mod.Dtype.bf16, store.dtypeOf(.down_w));

    const buf = try t.allocator.alloc(u8, @intCast(store.expertBytes()));
    defer t.allocator.free(buf);
    try expectError(error.ExpertLayerAbsent, store.readExpert(0, 0, buf));
    try expectError(error.ExpertLayerAbsent, store.readExpert(5, 0, buf));
    for ([_]u16{ 2, 3, 4 }) |layer| {
        for (0..geometry.experts) |e_usize| {
            const e: u16 = @intCast(e_usize);
            try store.readExpert(layer, e, buf);
            var at: usize = 0;
            for ([_]Component{ .gate_w, .up_w, .down_w }) |c| {
                const s = store.span(layer, e, c);
                const len: usize = @intCast(s.len);
                try t.expectEqualSlices(u8, raw_file[@intCast(s.offset)..][0..len], buf[at..][0..len]);
                at += len;
            }
            try t.expectEqual(buf.len, at);
        }
    }
}

pub fn testPair1Markers() !void {
    const t = std.testing;
    var map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer map.deinit(t.allocator);
    const wm = WeightMap.fromCatalog(&map);
    try map.put(t.allocator, "layers.6.experts.pair1_meta", "s");
    try t.expectEqual(null, detectW12Layout(wm));
    try map.put(t.allocator, "layers.6.experts.g0.w1.trellis_pm", "s");
    try t.expectEqual(Layout.pair1_w12, detectW12Layout(wm));
    try map.put(t.allocator, "layers.13.experts.expert_h", "s");
    try map.put(t.allocator, "layers.13.experts.offsets", "s");
    try t.expectEqual(null, detectW12Layout(wm));
    _ = map.remove("layers.13.experts.expert_h");
    _ = map.remove("layers.13.experts.offsets");
    try map.put(t.allocator, "layers.13.router_biases", "s");
    try t.expectEqual(null, detectW12Layout(wm));
}
