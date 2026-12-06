//! BF16 safetensors n-gram embedding table store (`Bf16NgramStore`).
const std = @import("std");
const io_mod = @import("expert_io.zig");
const engram_store = @import("engram_store.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const readExact = io_mod.readExact;

const SourceFile = struct {
    name: []u8,
    fd: std.c.fd_t,
};

const TableRegion = struct {
    offset: u64,
    rows: u64,
    dim: u32,
};

fn tensor2dRegionFromCatalog(catalog: *const CheckpointCatalog, shard_name: []const u8, key: []const u8) !TableRegion {
    const shard = catalog.shardByName(shard_name) orelse return error.MissingNgramShard;
    const entry = catalog.get(key) orelse return error.MissingNgramTensor;
    if (!std.mem.eql(u8, catalog.shardOf(entry).name, shard_name)) return error.MissingNgramTensor;
    const region = io_mod.tensorRegionFromEntry(shard, entry) catch return error.InvalidNgramTensor;
    if (region.dtype != .bf16 or region.rank != 2 or region.shape[1] > std.math.maxInt(u32)) return error.InvalidNgramTensor;
    if (region.tensor_bytes != 2 * region.shape[0] * region.shape[1]) return error.InvalidNgramTensor;
    return .{ .offset = region.data_offset + region.tensor_offset, .rows = region.shape[0], .dim = @intCast(region.shape[1]) };
}

const TableShard = struct {
    file: u16,
    offset: u64,
};

const NgramKey = struct {
    prefix: []const u8,
    layer: u16,
    shard: u16,
};

const ngram_prefixes = [_][]const u8{
    "model.language_model.layers.",
    "language_model.model.layers.",
};

pub fn ngramKey(key: []const u8) !?NgramKey {
    const middle = ".ple.ple_embedding.ngram_embedding.shard_";
    const suffix = ".weight";
    if (!std.mem.endsWith(u8, key, suffix)) return null;
    for (ngram_prefixes) |prefix| {
        if (!std.mem.startsWith(u8, key, prefix)) continue;
        // A key that is only the prefix plus the suffix shares its `.` with both: the body would run backwards.
        if (key.len - suffix.len < prefix.len) return null;
        const body = key[prefix.len .. key.len - suffix.len];
        const split = std.mem.indexOf(u8, body, middle) orelse return null;
        const layer = std.fmt.parseInt(u16, body[0..split], 10) catch return error.InvalidNgramTensorKey;
        const shard = std.fmt.parseInt(u16, body[split + middle.len ..], 10) catch return error.InvalidNgramTensorKey;
        return .{ .prefix = prefix, .layer = layer, .shard = shard };
    }
    return null;
}

pub fn hasShardsInCatalog(catalog: *const CheckpointCatalog) bool {
    if (!catalog.has_index) return false;
    var it = catalog.weight_map.keyIterator();
    while (it.next()) |k| {
        if ((ngramKey(k.*) catch null) != null) return true;
    }
    return false;
}

pub fn hasShardsInDir(allocator: std.mem.Allocator, model_dir: []const u8) bool {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| return hasShardsInCatalog(cat);
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return false;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 * 1024 * 1024)) catch return false;
    defer allocator.free(raw);
    return std.mem.indexOf(u8, raw, ".ple.ple_embedding.ngram_embedding.shard_") != null;
}

pub const Bf16NgramStore = struct {
    allocator: std.mem.Allocator,
    files: []SourceFile,
    shards: []TableShard,
    rows_per_shard: u64,
    rows: u64,
    dim: u32,
    /// True when `F_NOCACHE` + `F_RDAHEAD=0` were set (oversized table bypassing OS page cache).
    nocache: bool = false,

    pub fn openFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog) !Bf16NgramStore {
        return openFromCatalogWithCacheLimit(allocator, catalog, 0);
    }

    pub fn openFromCatalogWithCacheLimit(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, cache_limit: usize) !Bf16NgramStore {
        if (!catalog.has_index) return if (catalog.index_raw != null) error.InvalidSafetensorsIndex else error.FileNotFound;
        const weight_map = &catalog.weight_map;

        var table_layer: ?u16 = null;
        var table_prefix: ?[]const u8 = null;
        var table_shards: usize = 0;
        var max_shard: u16 = 0;
        var weight_it = weight_map.iterator();
        while (weight_it.next()) |entry| {
            const parsed_key = try ngramKey(entry.key_ptr.*) orelse continue;
            if (table_layer) |layer| {
                if (layer != parsed_key.layer or !std.mem.eql(u8, table_prefix.?, parsed_key.prefix)) return error.MultipleNgramLayers;
            } else {
                table_layer = parsed_key.layer;
                table_prefix = parsed_key.prefix;
            }
            max_shard = @max(max_shard, parsed_key.shard);
            table_shards += 1;
        }
        const layer = table_layer orelse return error.MissingNgramTensor;
        const prefix = table_prefix.?;
        const shard_count_usize = @as(usize, max_shard) + 1;
        if (table_shards != shard_count_usize or shard_count_usize > std.math.maxInt(u16)) return error.InvalidNgramShardCount;
        const shard_count: u16 = @intCast(shard_count_usize);

        var files_list: std.ArrayList(SourceFile) = .empty;
        errdefer {
            for (files_list.items) |file| {
                _ = std.c.close(file.fd);
                allocator.free(file.name);
            }
            files_list.deinit(allocator);
        }
        const shards = try allocator.alloc(TableShard, shard_count);
        errdefer allocator.free(shards);
        var rows_per_shard: u64 = 0;
        var dim: u32 = 0;
        var key_buf: [192]u8 = undefined;
        for (0..shard_count) |shard_usize| {
            const key = std.fmt.bufPrint(&key_buf, "{s}{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ prefix, layer, shard_usize }) catch return error.NameTooLong;
            const shard_name = weight_map.get(key) orelse return error.MissingNgramTensor;
            const region = try tensor2dRegionFromCatalog(catalog, shard_name, key);
            var file_index: ?u16 = null;
            for (files_list.items, 0..) |file, i| {
                if (std.mem.eql(u8, file.name, shard_name)) {
                    file_index = @intCast(i);
                    break;
                }
            }
            if (file_index == null) {
                const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ catalog.dir_path, shard_name }, 0);
                defer allocator.free(path);
                const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
                if (fd < 0) return error.MissingNgramShard;
                errdefer _ = std.c.close(fd);
                const name = try allocator.dupe(u8, shard_name);
                errdefer allocator.free(name);
                try files_list.append(allocator, .{ .name = name, .fd = fd });
                file_index = @intCast(files_list.items.len - 1);
            }
            if (shard_usize == 0) {
                rows_per_shard = region.rows;
                dim = region.dim;
            } else if (region.rows != rows_per_shard or region.dim != dim) {
                return error.NgramShardGeometryMismatch;
            }
            shards[shard_usize] = .{ .file = file_index.?, .offset = region.offset };
        }
        const total_rows = std.math.mul(u64, rows_per_shard, shard_count) catch return error.InvalidNgramTensor;
        const total_bytes = std.math.mul(u64, total_rows, @as(u64, dim) * 2) catch return error.InvalidNgramTensor;
        const nocache = cache_limit == 0 or total_bytes > cache_limit or engram_store.noCacheEnabled();
        if (nocache) {
            for (files_list.items) |file| {
                engram_store.setFdNoCache(file.fd, true);
                engram_store.setFdReadahead(file.fd, false);
            }
        }
        return .{ .allocator = allocator, .files = try files_list.toOwnedSlice(allocator), .shards = shards, .rows_per_shard = rows_per_shard, .rows = total_rows, .dim = dim, .nocache = nocache };
    }

    pub fn open(allocator: std.mem.Allocator, model_dir: []const u8) !Bf16NgramStore {
        return openWithCacheLimit(allocator, model_dir, 0);
    }

    pub fn openWithCacheLimit(allocator: std.mem.Allocator, model_dir: []const u8, cache_limit: usize) !Bf16NgramStore {
        if (CheckpointCatalog.currentFor(model_dir)) |cat| {
            return openFromCatalogWithCacheLimit(allocator, cat, cache_limit);
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        var cat = CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .require_index = true }) catch |err| return switch (err) {
            error.SafetensorsTensorOutOfBounds => error.NgramTensorOutOfBounds,
            error.SafetensorsHeaderTooLarge,
            error.InvalidSafetensorsHeader,
            error.SafetensorsPayloadMismatch,
            error.SafetensorsUnexpectedEof,
            => error.InvalidNgramTensor,
            else => err,
        };
        defer cat.deinit();
        return openFromCatalogWithCacheLimit(allocator, &cat, cache_limit);
    }

    pub fn totalBytes(self: *const Bf16NgramStore) u64 {
        return self.rows * @as(u64, self.dim) * 2;
    }

    pub fn deinit(self: *Bf16NgramStore) void {
        for (self.files) |file| {
            _ = std.c.close(file.fd);
            self.allocator.free(file.name);
        }
        self.allocator.free(self.files);
        self.allocator.free(self.shards);
        self.* = undefined;
    }

    pub fn gather(self: *const Bf16NgramStore, row_ids: []const i64, out: []f32) !void {
        if (out.len != row_ids.len * self.dim) return error.InvalidNgramOutput;
        const row_bytes: usize = @as(usize, self.dim) * 2;
        const raw = try self.allocator.alloc(u8, row_bytes);
        defer self.allocator.free(raw);
        for (row_ids, 0..) |row_signed, i| {
            try self.readRowBytes(row_signed, raw);
            try self.decodeRowBytes(raw, out[i * self.dim ..][0..self.dim]);
        }
    }

    pub fn readRowBytes(self: *const Bf16NgramStore, row_signed: i64, raw: []u8) !void {
        const row_bytes: usize = @as(usize, self.dim) * 2;
        if (raw.len != row_bytes or row_signed < 0) return error.NgramRowOutOfRange;
        const row: u64 = @intCast(row_signed);
        if (row >= self.rows) return error.NgramRowOutOfRange;
        const shard_index: usize = @intCast(row / self.rows_per_shard);
        const local = row % self.rows_per_shard;
        const shard = self.shards[shard_index];
        const offset = shard.offset + local * row_bytes;
        try readExact(self.files[shard.file].fd, raw, offset);
    }

    pub fn decodeRowBytes(self: *const Bf16NgramStore, raw: []const u8, out: []f32) !void {
        if (raw.len != @as(usize, self.dim) * 2 or out.len != self.dim) return error.InvalidNgramOutput;
        for (0..self.dim) |j| {
            const bits = std.mem.readInt(u16, raw[j * 2 ..][0..2], .little);
            out[j] = @bitCast(@as(u32, bits) << 16);
        }
    }
};

test "bf16 ngram store gathers rows across safetensors shards" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const key0 = "model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const key1 = "model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_1.weight";
    const header = try std.fmt.allocPrint(t.allocator, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[8,16]}}}}", .{ key0, key1 });
    defer t.allocator.free(header);
    const file_bytes = try t.allocator.alloc(u8, 8 + header.len + 16);
    defer t.allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    const values = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100 };
    @memcpy(file_bytes[8 + header.len ..], std.mem.sliceAsBytes(&values));
    try tmp.dir.writeFile(io, .{ .sub_path = "table.safetensors", .data = file_bytes });
    const index = try std.fmt.allocPrint(t.allocator, "{{\"weight_map\":{{\"{s}\":\"table.safetensors\",\"{s}\":\"table.safetensors\"}}}}", .{ key0, key1 });
    defer t.allocator.free(index);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    var store = try Bf16NgramStore.open(t.allocator, path_buf[0..path_len]);
    defer store.deinit();
    try t.expect(store.nocache);
    try t.expectEqual(@as(u64, 4), store.rows);
    try t.expectEqual(@as(u32, 2), store.dim);
    var out: [4]f32 = undefined;
    try store.gather(&.{ 0, 3 }, &out);
    try t.expectEqualSlices(f32, &.{ 1.0, 2.0, 7.0, 8.0 }, &out);

    // When cache_limit covers total_bytes, F_NOCACHE is not applied; when smaller or SUSHI_ENGRAM_NOCACHE=1, it is.
    var cached = try Bf16NgramStore.openWithCacheLimit(t.allocator, path_buf[0..path_len], 16);
    defer cached.deinit();
    try t.expect(!cached.nocache);
    var uncached = try Bf16NgramStore.openWithCacheLimit(t.allocator, path_buf[0..path_len], 15);
    defer uncached.deinit();
    try t.expect(uncached.nocache);

    const saved_nc = engram_store.nocache_override;
    defer engram_store.nocache_override = saved_nc;
    engram_store.nocache_override = true;
    var forced_nc = try Bf16NgramStore.openWithCacheLimit(t.allocator, path_buf[0..path_len], 16);
    defer forced_nc.deinit();
    try t.expect(forced_nc.nocache);
}

test "ngram: a prefix-only key is not an n-gram tensor" {
    const t = std.testing;
    // Both prefixes share the trailing `.` with `.weight`: the body would be a backwards slice.
    try t.expect((try ngramKey("model.language_model.layers.weight")) == null);
    try t.expect((try ngramKey("language_model.model.layers.weight")) == null);
    try t.expect((try ngramKey("model.language_model.layers.")) == null);
    try t.expect((try ngramKey("weight")) == null);

    const key = (try ngramKey("model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_2.weight")).?;
    try t.expectEqualStrings("model.language_model.layers.", key.prefix);
    try t.expectEqual(@as(u16, 3), key.layer);
    try t.expectEqual(@as(u16, 2), key.shard);
}
