//! MLX-free `expert_store` client facade for non-`expert_io_tp` compile units.
//! Re-exported by `src/expert_quant.zig` so all external callers stay free of `expert_store.zig`.
const std = @import("std");
const expert_geometry = @import("expert_geometry.zig");
const expert_usage = @import("expert_usage.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const kv_quant_config = @import("kv_quant_config.zig");
const arch_meta = @import("arch/meta.zig");
const sushi_trellis = @import("sushi_trellis");
const io_types = @import("expert_io_types.zig");
const call_mod = @import("expert_io_tp_call.zig");

const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const pack = sushi_trellis.pack;

pub const expert_trellis = sushi_trellis.format;
pub const StoreShape = expert_geometry.StoreShape;
pub const TpMoeSlice = expert_geometry.TpMoeSlice;
pub const TpExpertRange = expert_geometry.TpExpertRange;
pub const Geometry = expert_geometry.Geometry;
pub const SourceSpan = pack.SourceSpan;
pub const QuantGeom = kv_quant_config.QuantGeom;
pub const affineBitsFromPacked = kv_quant_config.affineBitsFromPacked;
pub const affineGroupFromScales = kv_quant_config.affineGroupFromScales;
pub const affineGeomFromShapes = kv_quant_config.affineGeomFromShapes;
pub const Layout = expert_geometry.Layout;
pub const Component = pack.Component;
pub const component_count = pack.component_count;
pub const Projection = pack.Projection;
pub const Part = pack.Part;
pub const projectionOf = pack.projectionOf;
pub const partOf = pack.partOf;
pub const weightOf = pack.weightOf;
pub const scalesOf = pack.scalesOf;
pub const biasesOf = pack.biasesOf;
pub const trellisTensorKey = pack.trellisTensorKey;
pub const rate_group_limit = pack.rate_group_limit;
pub const LayerGroups = pack.LayerGroups;

pub fn moeLayerCount(geometry: Geometry) u16 {
    if (geometry.moe_layer_count) |n| return n;
    const end = geometry.moeEnd();
    if (end > geometry.layers or geometry.first_moe_layer >= end) return 0;
    return end - geometry.first_moe_layer;
}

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

pub const Pair1Layer = struct {
    sizes: [7]u64 = @splat(0),
    layout: @import("pair1_slots.zig").Layer = .{},
};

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

pub const SourceFile = struct {
    name: []u8,
    fd: std.c.fd_t,
};

/// Layout-verified mirror of `expert_store.QuantStore`.
pub const QuantStore = struct {
    allocator: std.mem.Allocator,
    geometry: Geometry,
    layout: Layout,
    files: []SourceFile,
    spans: []SourceSpan,
    slot_bytes: [component_count]u64,
    rows: [component_count]u32,
    cols: [component_count]u32,
    dtypes: [component_count]io_types.Dtype,
    geoms: [component_count]QuantGeom,
    packed_n: [component_count]u32 = @splat(0),
    layer_groups: []LayerGroups = &.{},
    tile_order: expert_trellis.TileOrder = .pack,

    pub fn open(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry) !QuantStore {
        return openForLayout(allocator, model_dir, geometry, .quantized_split);
    }

    pub fn openForLayout(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry, layout: Layout) !QuantStore {
        var out: QuantStore = undefined;
        try call_mod.call("estore_quantStoreOpenForLayout", .{ allocator, model_dir, geometry, layout, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn deinit(self: *QuantStore) void {
        call_mod.call("estore_quantStoreDeinit", .{@as(*anyopaque, @ptrCast(self))});
    }
};

/// Layout-verified mirror of `expert_stream/store.zig:ExpertStore`.
pub const ExpertStore = struct {
    allocator: std.mem.Allocator,
    geometry: Geometry,
    files: []SourceFile,
    spans: []SourceSpan,
    quantized: ?QuantStore = null,

    pub fn open(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry) !ExpertStore {
        var out: ExpertStore = undefined;
        try call_mod.call("estore_expertStoreOpen", .{ allocator, model_dir, geometry, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn deinit(self: *ExpertStore) void {
        call_mod.call("estore_expertStoreDeinit", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn layout(self: *const ExpertStore) Layout {
        return if (self.quantized) |*q| q.layout else .bf16_fused;
    }

    pub fn componentCount(self: *const ExpertStore) usize {
        return if (self.quantized == null) 2 else component_count;
    }
};

pub fn rateGroupMetaBytes(key: []const u8, experts: u64) u64 {
    return call_mod.call("estore_rateGroupMetaBytes", .{ key, experts });
}

pub fn mxfp4GeomFromShapes(
    w_cols: u64,
    s_cols: u64,
    in_dim: u64,
    weight_dtype: io_types.Dtype,
    scale_dtype: io_types.Dtype,
    bias_present: bool,
) ?QuantGeom {
    if (bias_present or weight_dtype != .u32 or scale_dtype != .u8) return null;
    const geom = affineGeomFromShapes(w_cols, s_cols, in_dim) orelse return null;
    if (geom.bits != 4 or geom.group_size != 32) return null;
    return geom;
}

pub fn isExpertStreamingArch(model_type: []const u8) bool {
    return call_mod.call("estore_isExpertStreamingArch", .{model_type});
}

pub fn tensorKey(buf: []u8, layer: u16, c: Component) ![]const u8 {
    return call_mod.call("estore_tensorKey", .{ buf, layer, c });
}

pub fn fusedTensorKey(buf: []u8, layer: u16, down: bool) ![]const u8 {
    return call_mod.call("estore_fusedTensorKey", .{ buf, layer, down });
}

pub fn mxfp4TensorKey(buf: []u8, layer: u16, projection: Projection, part: Part) ![]const u8 {
    if (part == .biases) return error.Mxfp4BiasUnsupported;
    return std.fmt.bufPrint(buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.{s}", .{
        layer,
        @tagName(projection),
        @tagName(part),
    });
}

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

pub fn bf16IndividualTensorKey(buf: []u8, layer: u16, expert: u16, p: Projection) ![]const u8 {
    return call_mod.call("estore_bf16IndividualTensorKey", .{ buf, layer, expert, p });
}

pub fn streamingLayoutOfCatalogRange(catalog: *const CheckpointCatalog, model_type: []const u8, layers: u16, first_moe_layer: u16, last_moe_layer: ?u16) !Layout {
    return call_mod.call("estore_streamingLayoutOfCatalogRange", .{ catalog, model_type, layers, first_moe_layer, last_moe_layer });
}

pub fn streamingLayoutOfDir(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16, first_moe_layer: u16) !Layout {
    return call_mod.call("estore_streamingLayoutOfDir", .{ allocator, io, model_type, model_dir, layers, first_moe_layer });
}

pub fn streamingLayoutOfDirRange(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16, first_moe_layer: u16, last_moe_layer: ?u16) !Layout {
    return call_mod.call("estore_streamingLayoutOfDirRange", .{ allocator, io, model_type, model_dir, layers, first_moe_layer, last_moe_layer });
}

pub fn loadDrop(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry, layout: Layout, req: expert_usage.Request) !expert_usage.Drop {
    return call_mod.call("estore_loadDrop", .{ allocator, model_dir, geometry, layout, req });
}

pub fn loadDropFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: Geometry, layout: Layout, req: expert_usage.Request) !expert_usage.Drop {
    return call_mod.call("estore_loadDropFromCatalog", .{ allocator, catalog, geometry, layout, req });
}

pub fn layoutOfWeightMapForSource(source: arch_meta.ExpertSource, map: WeightMap, layers: u16, first_moe_layer: u16, last_moe_layer: ?u16) ?Layout {
    return call_mod.call("estore_layoutOfWeightMapForSource", .{ source, @as(*const anyopaque, @ptrCast(&map)), layers, first_moe_layer, last_moe_layer });
}

pub fn layoutFromIndexJsonWithFirstMoe(allocator: std.mem.Allocator, model_type: []const u8, raw: []const u8, layers: u16, first_moe_layer: u16) ?Layout {
    return call_mod.call("estore_layoutFromIndexJsonWithFirstMoe", .{ allocator, model_type, raw, layers, first_moe_layer });
}

pub fn layoutFromIndexJsonRange(allocator: std.mem.Allocator, model_type: []const u8, raw: []const u8, layers: u16, first_moe_layer: u16, last_moe_layer: ?u16) ?Layout {
    return call_mod.call("estore_layoutFromIndexJsonRange", .{ allocator, model_type, raw, layers, first_moe_layer, last_moe_layer });
}

pub fn layoutFromIndexJson(allocator: std.mem.Allocator, model_type: []const u8, raw: []const u8, layers: u16) ?Layout {
    return layoutFromIndexJsonWithFirstMoe(allocator, model_type, raw, layers, 1);
}

pub fn layoutOfCatalogRange(catalog: *const CheckpointCatalog, model_type: []const u8, layers: u16, first_moe_layer: u16, last_moe_layer: ?u16) ?Layout {
    return call_mod.call("estore_layoutOfCatalogRange", .{ catalog, model_type, layers, first_moe_layer, last_moe_layer });
}

pub fn layoutOfDirWithFirstMoe(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16, first_moe_layer: u16) ?Layout {
    return call_mod.call("estore_layoutOfDirWithFirstMoe", .{ allocator, io, model_type, model_dir, layers, first_moe_layer });
}

pub fn layoutOfDirRange(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16, first_moe_layer: u16, last_moe_layer: ?u16) ?Layout {
    return call_mod.call("estore_layoutOfDirRange", .{ allocator, io, model_type, model_dir, layers, first_moe_layer, last_moe_layer });
}

pub fn layoutOfDir(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16) ?Layout {
    return call_mod.call("estore_layoutOfDir", .{ allocator, io, model_type, model_dir, layers });
}

pub fn hasGroupedTrellisIndex(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) bool {
    return call_mod.call("estore_hasGroupedTrellisIndex", .{ allocator, io, model_dir });
}

pub fn isRoutedExpertKey(layout: Layout, key: []const u8) bool {
    return call_mod.call("estore_isRoutedExpertKey", .{ layout, key });
}

pub fn mxfp4RaggedResidentBytes(catalog: *const CheckpointCatalog, entry: *const catalog_mod.TensorEntry) u64 {
    return call_mod.call("estore_mxfp4RaggedResidentBytes", .{ catalog, entry });
}

pub fn mxfp4RaggedResidentBytesRange(catalog: *const CheckpointCatalog, entry: *const catalog_mod.TensorEntry, range: ?TpExpertRange) u64 {
    return call_mod.call("estore_mxfp4RaggedResidentBytesRange", .{ catalog, entry, range });
}

pub fn mxfp4W12BillFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: Geometry, layout: Layout) !Mxfp4W12Bill {
    var out: Mxfp4W12Bill = undefined;
    try call_mod.call("estore_mxfp4W12BillFromCatalog", .{ allocator, catalog, geometry, layout, @as(*anyopaque, @ptrCast(&out)) });
    return out;
}

pub fn pair1Layer(catalog: *const CheckpointCatalog, meta: *const catalog_mod.TensorEntry, experts: u32) !Pair1Layer {
    var out: Pair1Layer = .{};
    try call_mod.call("estore_pair1Layer", .{ catalog, meta, experts, @as(*anyopaque, @ptrCast(&out)) });
    return out;
}

pub fn pair1LayerRange(catalog: *const CheckpointCatalog, meta: *const catalog_mod.TensorEntry, experts: u32, range: ?TpExpertRange) !Pair1Layer {
    var out: Pair1Layer = .{};
    try call_mod.call("estore_pair1LayerRange", .{ catalog, meta, experts, range, @as(*anyopaque, @ptrCast(&out)) });
    return out;
}

pub fn testPair1Markers() !void {
    const t = std.testing;
    var map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer map.deinit(t.allocator);
    const wm = WeightMap.fromCatalog(&map);
    try map.put(t.allocator, "layers.6.experts.pair1_meta", "s");
    try t.expectEqual(null, layoutOfWeightMapForSource(.mxfp4_w12, wm, 0, 0, null));
    try map.put(t.allocator, "layers.6.experts.g0.w1.trellis_pm", "s");
    try t.expectEqual(Layout.pair1_w12, layoutOfWeightMapForSource(.mxfp4_w12, wm, 0, 0, null));
    try map.put(t.allocator, "layers.13.experts.expert_h", "s");
    try map.put(t.allocator, "layers.13.experts.offsets", "s");
    try t.expectEqual(null, layoutOfWeightMapForSource(.mxfp4_w12, wm, 0, 0, null));
    _ = map.remove("layers.13.experts.expert_h");
    _ = map.remove("layers.13.experts.offsets");
    try map.put(t.allocator, "layers.13.router_biases", "s");
    try t.expectEqual(null, layoutOfWeightMapForSource(.mxfp4_w12, wm, 0, 0, null));
}

pub const tileOrderOfMap = pack.tileOrderOfMap;

pub const tileOrderOfDir = pack.tileOrderOfDir;

pub fn writeTinyMxfp4IndividualCheckpoint(allocator: std.mem.Allocator, dir: std.Io.Dir, experts: u16, hidden: u32, inter: u32) ![]u8 {
    return call_mod.call("estore_writeTinyMxfp4IndividualCheckpoint", .{ allocator, dir, experts, hidden, inter });
}
