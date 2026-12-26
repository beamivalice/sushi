//! A pack's safetensors index read from its shard headers (every tensor's dtype, shape and byte range, and each
//! shard's converter stamp), and the checks an EXL3 pack's routed banks take at load, before anything is read.
const std = @import("std");
const io_util = @import("io_util.zig");
const model = @import("model.zig");
const arch_config = @import("arch/config.zig");
const safetensors = @import("safetensors.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const expectError = @import("test_expect.zig").expectError;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;

const Allocator = std.mem.Allocator;

pub const MAX_HEADER_BYTES: u64 = safetensors.MAX_HEADER_BYTES;

pub const MAX_JSON_BYTES: usize = 512 * 1024 * 1024;

pub const DType = enum {
    bf16,
    f16,
    f32,
    u16,
    u32,
    fp8_e4m3,
    unknown,
};

pub fn dtypeFromWire(w: safetensors.WireDtype) DType {
    return switch (w) {
        .bf16 => .bf16,
        .f16 => .f16,
        .f32 => .f32,
        .u16 => .u16,
        .u32 => .u32,
        .f8_e4m3 => .fp8_e4m3,
        else => .unknown,
    };
}

pub const TensorMeta = struct {
    dtype: DType,
    shape: []const u64,
    data_start: u64,
    data_end: u64,
    data_base: u64,
    file: []const u8,
};

pub const SourceIndex = struct {
    weight_map: std.StringHashMap([]const u8),
    files: std.StringHashMap(void),
    tensors: std.StringHashMap(TensorMeta),
    /// Per shard, what the converter stamped into `__metadata__`.
    stamps: std.StringHashMap(ShardStamp),
};

/// The decoder a shard was written for, as sashimi stamps it
/// (docs/pack-format.md). Every value is a string there. A shard
/// without a stamp can use the original decoder. A shard naming a decoder
/// the config does not is refused, because the same bytes decode to different
/// weights under each.
pub const ShardStamp = struct {
    k: ?[]const u8 = null,
    codebook: ?[]const u8 = null,
    window: ?[]const u8 = null,
    table: ?[]const u8 = null,
    digest: ?[]const u8 = null,
};

pub fn readFileAlloc(
    io: std.Io,
    allocator: Allocator,
    path: []const u8,
    limit: usize,
) ![]u8 {
    const file = std.Io.Dir.openFileAbsolute(io, path, .{}) catch
        return error.PackSourceFileMissing;
    defer file.close(io);
    var read_buf: [8192]u8 = undefined;
    var reader = file.reader(io, &read_buf);
    return reader.interface.allocRemaining(allocator, .limited(limit)) catch
        return error.PackSourceRead;
}

pub fn preadExact(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
    io_util.readExact(fd, dst, offset) catch |err| return switch (err) {
        error.FillReadFailed => error.PackSourceRead,
        error.FillShortRead => error.SafetensorsUnexpectedEof,
    };
}

pub fn shardPath(allocator: Allocator, model_dir: []const u8, file: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ model_dir, file }, 0);
}

/// Builds a `SourceIndex` view purely in memory from an already-opened `CheckpointCatalog` (zero syscalls).
/// Caller owns the returned allocations (typically an arena).
pub fn sourceIndexFromCatalog(allocator: Allocator, catalog: *const CheckpointCatalog) !SourceIndex {
    if (!catalog.has_index) return if (catalog.index_raw != null) error.InvalidSafetensorsIndex else error.PackSourceFileMissing;
    if (catalog.weight_map.count() == 0) return error.InvalidSafetensorsIndex;
    if (catalog.missing_shards.len > 0) return error.MissingPackShard;

    var source = SourceIndex{
        .weight_map = std.StringHashMap([]const u8).init(allocator),
        .files = std.StringHashMap(void).init(allocator),
        .tensors = std.StringHashMap(TensorMeta).init(allocator),
        .stamps = std.StringHashMap(ShardStamp).init(allocator),
    };

    for (catalog.shards) |shard| {
        const fname = try allocator.dupe(u8, shard.name);
        try source.files.put(fname, {});
        const stamp = ShardStamp{
            .k = if (shard.metaValue("k")) |v| try allocator.dupe(u8, v) else null,
            .codebook = if (shard.metaValue("codebook")) |v| try allocator.dupe(u8, v) else null,
            .window = if (shard.metaValue("window")) |v| try allocator.dupe(u8, v) else null,
            .table = if (shard.metaValue("codebook_table")) |v| try allocator.dupe(u8, v) else null,
            .digest = if (shard.metaValue("codebook_digest")) |v| try allocator.dupe(u8, v) else null,
        };
        try source.stamps.put(fname, stamp);
    }

    var wm_it = catalog.weight_map.iterator();
    while (wm_it.next()) |wm_entry| {
        const key = try allocator.dupe(u8, wm_entry.key_ptr.*);
        const file_name = try allocator.dupe(u8, wm_entry.value_ptr.*);
        try source.weight_map.put(key, file_name);
        const entry = catalog.get(wm_entry.key_ptr.*) orelse return error.MissingIndexedSafetensorsTensor;
        const shard = catalog.shardOf(entry);
        if (!std.mem.eql(u8, shard.name, wm_entry.value_ptr.*)) return error.MissingIndexedSafetensorsTensor;
        const shape = try allocator.dupe(u64, entry.shapeSlice());
        try source.tensors.put(key, .{
            .dtype = dtypeFromWire(entry.wire_dtype),
            .shape = shape,
            .data_start = entry.rel_offset,
            .data_end = entry.rel_offset + entry.nbytes,
            .data_base = shard.data_start,
            .file = file_name,
        });
    }
    return source;
}

pub fn loadSourceIndex(io: std.Io, allocator: Allocator, model_dir: []const u8) !SourceIndex {
    if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir))
        return error.InvalidPackModelPath;
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return sourceIndexFromCatalog(allocator, cat);
    }
    var cat = CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .require_index = true }) catch |err| return switch (err) {
        error.FileNotFound => error.PackSourceFileMissing,
        error.FillOpenFailed => error.MissingPackShard,
        error.FillReadFailed => error.PackSourceRead,
        else => err,
    };
    defer cat.deinit();
    return sourceIndexFromCatalog(allocator, &cat);
}

pub fn validateShardStamps(source: *const SourceIndex, config: *const model.ModelConfig) !void {
    if (config.expert_layout != .trellis_k4) return;
    const spec = @import("sushi_trellis").Spec{
        .rate = config.expert_quant_rate,
        .codebook = config.expert_quant_codebook,
        .window = config.expert_quant_window,
        .rates = config.expert_quant_rates,
    };
    var it = source.stamps.valueIterator();
    while (it.next()) |stamp| {
        try @import("sushi_trellis").shardStampAgrees(spec, stamp.k, stamp.codebook, stamp.window);
    }
}

pub fn shapeProduct(shape: []const u64) !u64 {
    var product: u64 = 1;
    for (shape) |dim| {
        product = std.math.mul(u64, product, dim) catch
            return error.SafetensorsShapeOverflow;
    }
    return product;
}

pub fn payloadBytes(meta: TensorMeta, expected_dtype: ?DType) !u64 {
    if (expected_dtype) |want| if (meta.dtype != want) return error.PackTensorDtypeMismatch;
    const elem_size: u64 = switch (meta.dtype) {
        .bf16, .f16, .u16 => 2,
        .f32, .u32 => 4,
        .fp8_e4m3 => 1,
        .unknown => return error.UnsupportedPackTensorDtype,
    };
    const want = std.math.mul(u64, try shapeProduct(meta.shape), elem_size) catch
        return error.SafetensorsShapeOverflow;
    if (meta.data_end - meta.data_start != want) return error.SafetensorsPayloadMismatch;
    return want;
}

/// Single O(T) layer-bucketed index over `source.tensors` for `.mlp.switch_mlp.` entries,
/// eliminating repeated O(L * T) full map scans across `validateTrellisLayer` calls.
pub const TrellisSourceIndex = struct {
    pub const Entry = struct {
        suffix: []const u8,
        meta: TensorMeta,
    };

    allocator: Allocator,
    buckets: std.StringHashMapUnmanaged(std.ArrayList(Entry)) = .empty,

    pub fn build(allocator: Allocator, source: *const SourceIndex) !TrellisSourceIndex {
        var self: TrellisSourceIndex = .{ .allocator = allocator };
        errdefer self.deinit();
        const marker = ".mlp.switch_mlp.";
        var it = source.tensors.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            const pos = std.mem.indexOf(u8, key, marker) orelse continue;
            const layer_prefix = key[0..pos];
            const suffix = key[pos + marker.len ..];
            const gop = try self.buckets.getOrPut(allocator, layer_prefix);
            if (!gop.found_existing) gop.value_ptr.* = .empty;
            try gop.value_ptr.append(allocator, .{ .suffix = suffix, .meta = entry.value_ptr.* });
        }
        return self;
    }

    pub fn deinit(self: *TrellisSourceIndex) void {
        var it = self.buckets.valueIterator();
        while (it.next()) |list| list.deinit(self.allocator);
        self.buckets.deinit(self.allocator);
    }

    pub fn layerEntries(self: *const TrellisSourceIndex, layer_prefix: []const u8) []const Entry {
        const list = self.buckets.get(layer_prefix) orelse return &.{};
        return list.items;
    }
};

pub fn validateTrellisLayer(source: *const SourceIndex, allocator: Allocator, config: *const model.ModelConfig, layer_prefix: []const u8) !@import("sushi_trellis").GroupLayout {
    return validateTrellisLayerWithIndex(source, null, allocator, config, layer_prefix);
}

pub fn validateTrellisLayerIndexed(source: *const SourceIndex, index: *const TrellisSourceIndex, allocator: Allocator, config: *const model.ModelConfig, layer_prefix: []const u8) !@import("sushi_trellis").GroupLayout {
    return validateTrellisLayerWithIndex(source, index, allocator, config, layer_prefix);
}

// A single shard can contain projections for two differently quantized layers.
fn checkRoutedTable(config: *const model.ModelConfig, layer: []const u8, table: ?[]const u8, digest: ?[]const u8) !void {
    const is_head = config.mtp_expert_quant != null and switch (arch_config.packLayout(config).head) {
        .layer => |head| std.mem.eql(u8, layer, head),
        else => false,
    };
    const dec = if (is_head) config.mtpExpertDecode() else config.expertDecode();
    try dec.checkShardTable(table, digest);
}

fn validateTrellisLayerWithIndex(source: *const SourceIndex, index: ?*const TrellisSourceIndex, allocator: Allocator, config: *const model.ModelConfig, layer_prefix: []const u8) !@import("sushi_trellis").GroupLayout {
    // The experts' own width (`expertGeometry`).
    var plan = @import("sushi_trellis").GroupLayout.init(config.expertGeometry().hidden, config.moe_intermediate_size, config.expert_quant_rate);
    plan.rates = config.expert_quant_rates;
    const layout = arch_config.packLayout(config);
    plan.streams_groups = layout.streams_groups;
    var router_buf: [256]u8 = undefined;
    var router_alloc: ?[]u8 = null;
    defer if (router_alloc) |a| allocator.free(a);
    const router_key = std.fmt.bufPrint(&router_buf, "{s}.{s}", .{ layer_prefix, layout.router_suffix }) catch blk: {
        const s = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ layer_prefix, layout.router_suffix });
        router_alloc = s;
        break :blk s;
    };
    const router = source.tensors.get(router_key) orelse return error.MissingPackRequiredTensor;
    if (router.shape.len != 2 or router.shape[0] > std.math.maxInt(u32)) return error.TrellisRouterWidthMismatch;
    if (index) |idx| {
        for (idx.layerEntries(layer_prefix)) |entry| {
            const name = try plan.add(entry.suffix, entry.meta.shape, switch (entry.meta.dtype) {
                .u16 => .u16,
                .f16 => .f16,
                else => .other,
            });
            if (name.part == 0) {
                const stamp = source.stamps.get(entry.meta.file) orelse ShardStamp{};
                try checkRoutedTable(config, layer_prefix, stamp.table, stamp.digest);
            }
            _ = try payloadBytes(entry.meta, null);
        }
    } else {
        const prefix = try std.fmt.allocPrint(allocator, "{s}.mlp.switch_mlp.", .{layer_prefix});
        defer allocator.free(prefix);
        var it = source.tensors.iterator();
        while (it.next()) |entry| {
            if (!std.mem.startsWith(u8, entry.key_ptr.*, prefix)) continue;
            const meta = entry.value_ptr.*;
            const name = try plan.add(entry.key_ptr.*[prefix.len..], meta.shape, switch (meta.dtype) {
                .u16 => .u16,
                .f16 => .f16,
                else => .other,
            });
            if (name.part == 0) {
                const stamp = source.stamps.get(meta.file) orelse ShardStamp{};
                try checkRoutedTable(config, layer_prefix, stamp.table, stamp.digest);
            }
            _ = try payloadBytes(meta, null);
        }
    }
    try plan.finish(@intCast(router.shape[0]), config.num_experts_per_tok, config.expert_streaming, config.num_experts);
    if (config.moe_n_group > 1 and (plan.grouped.? or router.shape[0] != config.num_experts)) return error.TrellisRouterGroupsUnsupported;
    if (plan.grouped.? and layout.refuses_rate_groups) return error.TrellisRateGroupsUnsupported;
    return plan;
}

pub const TestTensor = struct {
    key: []const u8,
    dtype: []const u8,
    shape: []const u64,
    bytes: []const u8,
};

pub const TestIndexEntry = struct {
    key: []const u8,
    file: []const u8,
};

pub fn appendTestFormat(
    allocator: Allocator,
    list: *std.ArrayList(u8),
    comptime format: []const u8,
    args: anytype,
) !void {
    const text = try std.fmt.allocPrint(allocator, format, args);
    defer allocator.free(text);
    try list.appendSlice(allocator, text);
}

pub fn writeTestShard(
    io: std.Io,
    allocator: Allocator,
    dir: std.Io.Dir,
    filename: []const u8,
    tensors: []const TestTensor,
) !void {
    return writeTestShardStamped(io, allocator, dir, filename, tensors, null);
}

pub fn writeTestShardStamped(
    io: std.Io,
    allocator: Allocator,
    dir: std.Io.Dir,
    filename: []const u8,
    tensors: []const TestTensor,
    stamp: ?[]const u8,
) !void {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);
    try header.append(allocator, '{');
    if (stamp) |body| try appendTestFormat(allocator, &header, "\"__metadata__\":{{{s}}},", .{body});
    var data_size: usize = 0;
    for (tensors, 0..) |tensor, i| {
        if (i != 0) try header.append(allocator, ',');
        try appendTestFormat(
            allocator,
            &header,
            "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[",
            .{ tensor.key, tensor.dtype },
        );
        for (tensor.shape, 0..) |dim, j| {
            if (j != 0) try header.append(allocator, ',');
            try appendTestFormat(allocator, &header, "{d}", .{dim});
        }
        const end = std.math.add(usize, data_size, tensor.bytes.len) catch
            return error.TestFixtureTooLarge;
        try appendTestFormat(
            allocator,
            &header,
            "],\"data_offsets\":[{d},{d}]}}",
            .{ data_size, end },
        );
        data_size = end;
    }
    try header.append(allocator, '}');

    const total = std.math.add(usize, 8 + header.items.len, data_size) catch
        return error.TestFixtureTooLarge;
    const file_bytes = try allocator.alloc(u8, total);
    defer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.items.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.items.len], header.items);
    var at = 8 + header.items.len;
    for (tensors) |tensor| {
        @memcpy(file_bytes[at..][0..tensor.bytes.len], tensor.bytes);
        at += tensor.bytes.len;
    }
    try dir.writeFile(io, .{ .sub_path = filename, .data = file_bytes });
}

pub fn writeTestIndex(
    io: std.Io,
    allocator: Allocator,
    dir: std.Io.Dir,
    entries: []const TestIndexEntry,
) !void {
    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(allocator);
    try json.appendSlice(allocator, "{\"weight_map\":{");
    for (entries, 0..) |entry, i| {
        if (i != 0) try json.append(allocator, ',');
        try appendTestFormat(allocator, &json, "\"{s}\":\"{s}\"", .{ entry.key, entry.file });
    }
    try json.appendSlice(allocator, "}}");
    try dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = json.items,
    });
}

pub fn testBf16Bytes(allocator: Allocator, count: usize, bits: u16) ![]u8 {
    const bytes = try allocator.alloc(u8, count * 2);
    for (0..count) |i| std.mem.writeInt(u16, bytes[i * 2 ..][0..2], bits, .little);
    return bytes;
}

test "EXL3 shard stamp rejects invalid and nonfinite rates" {
    var source: SourceIndex = undefined;
    source.stamps = std.StringHashMap(ShardStamp).init(std.testing.allocator);
    defer source.stamps.deinit();
    var config: model.ModelConfig = undefined;
    config.expert_layout = .trellis_k4;
    config.expert_quant_rate = .{ .n = 64 };
    config.expert_quant_codebook = .mul1;
    config.expert_quant_window = .w16;
    config.expert_quant_rates = null;
    for ([_][]const u8{ "0", "0.5", "2.0625", "4.5", "nan", "inf", "-inf" }) |k| {
        try source.stamps.put("expert.safetensors", .{ .k = k });
        try expectError(error.TrellisShardStampMismatch, validateShardStamps(&source, &config));
    }
    for ([_][]const u8{ "1", "1.5", "2", "2.125", "2.5", "3", "4" }) |k| {
        try source.stamps.put("expert.safetensors", .{ .k = k });
        try validateShardStamps(&source, &config);
    }
}

test "EXL3 shard stamp enforces W18 rate floor and W16+18 mixed stamps" {
    const exl3 = @import("sushi_trellis");
    var source: SourceIndex = undefined;
    source.stamps = std.StringHashMap(ShardStamp).init(std.testing.allocator);
    defer source.stamps.deinit();

    var config: model.ModelConfig = undefined;
    config.expert_layout = .trellis_k4;
    config.expert_quant_rate = .{ .n = 64 };
    config.expert_quant_codebook = .pair1;
    config.expert_quant_window = .w18;
    const pair_rates = exl3.codebook_tables.lookup("pair1-w16-v1").?.rates();
    config.expert_quant_rates = pair_rates & (~@as(u128, 0) << (44 / 2));

    try source.stamps.put("expert.safetensors", .{ .k = "2.75", .codebook = "pair1", .window = "18" });
    try validateShardStamps(&source, &config);
    try source.stamps.put("expert.safetensors", .{ .k = "2.625", .codebook = "pair1", .window = "18" });
    try expectError(error.TrellisShardStampMismatch, validateShardStamps(&source, &config));

    config.expert_quant_window = .w16_18;
    config.expert_quant_rates = pair_rates;
    try source.stamps.put("expert.safetensors", .{ .k = "2.75", .codebook = "pair1", .window = "16" });
    try validateShardStamps(&source, &config);
    try source.stamps.put("expert.safetensors", .{ .k = "3", .codebook = "pair1", .window = "18" });
    try validateShardStamps(&source, &config);
    try source.stamps.put("expert.safetensors", .{ .k = "4", .codebook = "pair1", .window = "16+18" });
    try validateShardStamps(&source, &config);
    try source.stamps.put("expert.safetensors", .{ .k = "2.75", .codebook = "pair1", .window = "16+18" });
    try expectError(error.TrellisShardStampMismatch, validateShardStamps(&source, &config));
    try source.stamps.put("expert.safetensors", .{ .k = "1.25", .codebook = "pair1", .window = "16" });
    try expectError(error.TrellisShardStampMismatch, validateShardStamps(&source, &config));
}

test "pack_index preadExact rejects off_t overflows and maps short reads" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "shard.bin", .data = "01234567" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const path = try shardPath(t.allocator, root, "shard.bin");
    defer t.allocator.free(path);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try t.expect(fd >= 0);
    defer _ = std.c.close(fd);

    var ok: [4]u8 = undefined;
    try preadExact(fd, &ok, 2);
    try t.expectEqualStrings("2345", &ok);

    var dst: [16]u8 = undefined;
    const max_off: u64 = @intCast(std.math.maxInt(std.c.off_t));
    try expectError(error.PackSourceRead, preadExact(fd, &dst, std.math.maxInt(u64) - 4));
    try expectError(error.PackSourceRead, preadExact(fd, &dst, max_off));
    try expectError(error.PackSourceRead, preadExact(fd, &dst, max_off - 4));
    try expectError(error.SafetensorsUnexpectedEof, preadExact(fd, &dst, 0));
}

/// Refuses a pack whose routed trellis tensors disagree with the config's tile order: mixed orders, a grid off its
/// projection's, or a shard's `tile_order` stamp missing or another order. Pure in-memory over `catalog`.
pub fn validateTileOrderCatalog(catalog: *const CheckpointCatalog, config: ?*const model.ModelConfig, order: @import("sushi_trellis").format.TileOrder, hidden: u32, inter: u32) !void {
    const exl3 = @import("sushi_trellis");
    const marker = ".mlp.switch_mlp.";
    var seen_pack = false;
    var seen_major = false;
    for (catalog.shards, 0..) |shard, si| {
        var holds = false;
        for (catalog.shardTensors(@intCast(si))) |entry| {
            const key = entry.name;
            const at = std.mem.indexOf(u8, key, marker) orelse continue;
            const parsed = exl3.group_layout.Name.parse(key[at + marker.len ..]) catch continue;
            if (parsed.part != 0) continue;
            if (config) |cfg| try checkRoutedTable(cfg, key[0..at], shard.metaValue("codebook_table"), shard.metaValue("codebook_digest"));
            holds = true;
            if (parsed.pair_major) seen_major = true else seen_pack = true;
            if (seen_major and seen_pack) return error.TrellisTileOrderMixed;
            if (parsed.tileOrder() != order) return error.TrellisTileOrderMismatch;
            if (entry.ndim > 5) return error.TrellisGroupGeometry;
            _ = try exl3.group_layout.trellisRate(order, entry.shapeSlice(), if (parsed.projection == 2) inter else hidden, if (parsed.projection == 2) hidden else inter);
        }
        if (holds) try exl3.shardTileOrderAgrees(order, shard.metaValue("tile_order"));
    }
}

/// Refuses a pack whose routed trellis tensors disagree with the config's tile order: mixed orders, a grid off its
/// projection's, or a shard's `tile_order` stamp missing or another order.
pub fn validateTileOrder(io: std.Io, allocator: Allocator, dir_path: []const u8, order: @import("sushi_trellis").format.TileOrder, hidden: u32, inter: u32) !void {
    if (CheckpointCatalog.currentFor(dir_path)) |cat| {
        return validateTileOrderCatalog(cat, null, order, hidden, inter);
    }
    var cat = try CheckpointCatalog.openWithOptions(allocator, io, dir_path, .{ .scan_subdirs = true });
    defer cat.deinit();
    return validateTileOrderCatalog(&cat, null, order, hidden, inter);
}

pub fn validateTrellisCatalog(catalog: *const CheckpointCatalog, allocator: Allocator, config: *const model.ModelConfig) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const source = try sourceIndexFromCatalog(alloc, catalog);
    try validateTrellisSource(&source, alloc, config);
}

pub fn validateTrellisPack(io: std.Io, allocator: Allocator, model_dir: []const u8, config: *const model.ModelConfig) !void {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return validateTrellisCatalog(cat, allocator, config);
    }
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const source = try loadSourceIndex(io, alloc, model_dir);
    try validateTrellisSource(&source, alloc, config);
}

pub fn validateTrellisSource(source: *const SourceIndex, alloc: Allocator, config: *const model.ModelConfig) !void {
    const layout = arch_config.packLayout(config);
    if (layout.stamped) try validateShardStamps(source, config);
    var trellis_idx = try TrellisSourceIndex.build(alloc, source);
    defer trellis_idx.deinit();
    const prefix = layout.prefix;
    const geo = config.expertGeometry();
    for (geo.first_moe_layer..geo.moeEnd()) |layer| {
        const base = try std.fmt.allocPrint(alloc, "{s}.layers.{d}", .{ prefix, layer });
        _ = try validateTrellisLayerIndexed(source, &trellis_idx, alloc, config, base);
    }
    switch (layout.head) {
        .none => {},
        .trailing => {
            const layer_end = @as(u64, config.num_hidden_layers) + arch_config.trailingPackLayers(config);
            var keys = trellis_idx.buckets.keyIterator();
            const start = try std.fmt.allocPrint(alloc, "{s}.layers.", .{prefix});
            while (keys.next()) |lp| {
                if (!std.mem.startsWith(u8, lp.*, start)) continue;
                const rest = lp.*[start.len..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse rest.len;
                const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return error.PackLayerOutOfRange;
                if (layer < config.first_k_dense_replace or @as(u64, layer) >= layer_end) return error.PackLayerOutOfRange;
            }
            for (config.num_hidden_layers..@intCast(layer_end)) |layer| {
                const base = try std.fmt.allocPrint(alloc, "{s}.layers.{d}", .{ prefix, layer });
                if (trellis_idx.layerEntries(base).len > 0) {
                    _ = try validateTrellisLayerIndexed(source, &trellis_idx, alloc, config, base);
                }
            }
        },
        .layer => |head| {
            const probe = try std.fmt.allocPrint(alloc, "{s}.", .{head});
            var it = source.tensors.keyIterator();
            while (it.next()) |key| {
                if (std.mem.startsWith(u8, key.*, probe)) {
                    const head_cfg = config.withMtpExpertQuant();
                    _ = try validateTrellisLayerIndexed(source, &trellis_idx, alloc, &head_cfg, head);
                    break;
                }
            }
        },
    }
}

test "L7 differential parity: TrellisSourceIndex + validateTrellisLayerIndexed matches unindexed validateTrellisLayer" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var source = SourceIndex{
        .weight_map = std.StringHashMap([]const u8).init(alloc),
        .files = std.StringHashMap(void).init(alloc),
        .tensors = std.StringHashMap(TensorMeta).init(alloc),
        .stamps = std.StringHashMap(ShardStamp).init(alloc),
    };
    const put = struct {
        fn f(src: *SourceIndex, key: []const u8, dt: DType, shape: []const u64) !void {
            var elems: u64 = 1;
            for (shape) |d| elems *= d;
            const bpe: u64 = switch (dt) {
                .bf16, .f16, .u16 => 2,
                .f32, .u32 => 4,
                .fp8_e4m3 => 1,
                .unknown => 1,
            };
            try src.tensors.put(key, .{
                .file = "model-00001.safetensors",
                .dtype = dt,
                .shape = shape,
                .data_base = 64,
                .data_start = 0,
                .data_end = elems * bpe,
            });
        }
    }.f;

    const s_router = [_]u64{ 2, 128 };
    const s_trel = [_]u64{ 2, 8, 8, 64 };
    const s_rot = [_]u64{ 2, 128 };
    const s_dist = [_]u64{ 16, 16 };

    for (0..32) |i| {
        const k = try std.fmt.allocPrint(alloc, "model.layers.{d}.self_attn.q_proj.weight", .{i});
        try put(&source, k, .bf16, &s_dist);
    }
    try put(&source, "model.layers.2.mlp.gate.weight", .bf16, &s_router);
    for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
        try put(&source, try std.fmt.allocPrint(alloc, "model.layers.2.mlp.switch_mlp.{s}.trellis", .{proj}), .u16, &s_trel);
        try put(&source, try std.fmt.allocPrint(alloc, "model.layers.2.mlp.switch_mlp.{s}.suh", .{proj}), .f16, &s_rot);
        try put(&source, try std.fmt.allocPrint(alloc, "model.layers.2.mlp.switch_mlp.{s}.svh", .{proj}), .f16, &s_rot);
    }

    const cfg = model.ModelConfig{
        .model_type = "qwen3_next",
        .hidden_size = 128,
        .moe_intermediate_size = 128,
        .num_experts = 2,
        .num_experts_per_tok = 1,
        .expert_quant_rate = .{ .n = 64 },
    };

    var idx = try TrellisSourceIndex.build(alloc, &source);
    defer idx.deinit();

    const ref_plan = try validateTrellisLayer(&source, alloc, &cfg, "model.layers.2");
    const got_plan = try validateTrellisLayerIndexed(&source, &idx, alloc, &cfg, "model.layers.2");
    try t.expectEqual(ref_plan.count, got_plan.count);
    try t.expectEqual(ref_plan.grouped, got_plan.grouped);

    // Missing layer returns identical error.
    try t.expectEqual(
        validateTrellisLayer(&source, alloc, &cfg, "model.layers.5"),
        validateTrellisLayerIndexed(&source, &idx, alloc, &cfg, "model.layers.5"),
    );
}
