//! Native GLM weight selection, loading and resident bills.
const std = @import("std");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const expert_io = @import("../expert_io.zig");
const load_clock = @import("../load_clock.zig");
const log = @import("../log.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;

/// Single declarative role classifier for GLM checkpoint tensor keys,
/// driving both resident byte accounting and weight loading.
pub const Role = enum {
    trunk,
    routed_expert,
    vision,
    skipped,
};

pub fn roleOf(name: []const u8, layers: usize) Role {
    if (std.mem.startsWith(u8, name, "model.visual.")) return .vision;
    const prefix = "model.language_model.layers.";
    if (std.mem.startsWith(u8, name, prefix)) {
        const tail = name[prefix.len..];
        const end = std.mem.indexOfScalar(u8, tail, '.') orelse return .skipped;
        const layer = std.fmt.parseInt(usize, tail[0..end], 10) catch return .skipped;
        if (layer >= layers) return .skipped;
    }
    if (std.mem.indexOf(u8, name, ".mtp.") != null or std.mem.startsWith(u8, name, "mtp.")) return .skipped;
    if (!std.mem.startsWith(u8, name, "model.language_model.") and !std.mem.startsWith(u8, name, "lm_head.")) return .skipped;
    if (std.mem.indexOf(u8, name, ".mlp.experts.") != null or std.mem.indexOf(u8, name, ".mlp.switch_mlp.") != null)
        return .routed_expert;
    return .trunk;
}

pub fn storedBytes(weights: *const model_weights.Weights) u64 {
    var total: u64 = 0;
    var it = weights.map.valueIterator();
    while (it.next()) |v| total += mlx.mlx_array_size(v.*) * mlx.mlx_array_itemsize(v.*);
    return total;
}

/// Complete assistant safetensors payload, following its index when present.
/// DFlash2's native loader retains the stored tensor precision.
pub fn assistantResidentBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !u64 {
    var owned: ?CheckpointCatalog = null;
    defer if (owned) |*c| c.deinit();
    const cat: *const CheckpointCatalog = CheckpointCatalog.currentFor(model_dir) orelse blk: {
        owned = try CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .tolerate_bad_index = true });
        break :blk &owned.?;
    };
    var bytes: u64 = 0;
    for (cat.shards) |shard| {
        bytes = try std.math.add(u64, bytes, shard.file_size - shard.data_start);
    }
    if (bytes == 0) return error.MissingIndexedGlmWeight;
    return bytes;
}

pub fn loadWeights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, s: mlx.mlx_stream) !model_weights.Weights {
    return loadWeightsBounded(io, allocator, model_dir, s, false, std.math.maxInt(u64));
}

fn keepLoadKey(name: []const u8, layers: usize, trunk_only: bool, vision: bool) bool {
    return switch (roleOf(name, layers)) {
        .trunk => true,
        .routed_expert => !trunk_only,
        .vision => vision,
        .skipped => false,
    };
}

const KeySel = struct {
    layers: usize,
    trunk_only: bool,
    vision: bool,

    fn want(key: []const u8, self: @This()) bool {
        return keepLoadKey(key, self.layers, self.trunk_only, self.vision);
    }
};

fn validateShardName(name: []const u8) !void {
    if (name.len == 0 or std.mem.indexOfAny(u8, name, "/\\") != null or std.mem.eql(u8, name, ".."))
        return error.InvalidGlmShardName;
}

fn openGlmCatalog(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, layers: usize, trunk_only: bool, vision: bool) !CheckpointCatalog {
    return CheckpointCatalog.openSelectedWithOptions(
        allocator,
        io,
        model_dir,
        .{ .require_index = true, .flat_shard_names = true },
        KeySel{ .layers = layers, .trunk_only = trunk_only, .vision = vision },
        KeySel.want,
    ) catch |err| return switch (err) {
        error.InvalidSafetensorsIndex => error.InvalidGlmWeightIndex,
        error.InvalidShardName => error.InvalidGlmShardName,
        error.FillOpenFailed => error.MissingIndexedGlmWeight,
        else => err,
    };
}

/// Pure in-memory split of selected GLM tensors from `catalog` (zero syscalls).
pub fn selectedSplitFromCatalog(catalog: *const CheckpointCatalog, layers: usize, trunk_only: bool, vision: bool) !model_weights.ResidentSplit {
    if (!catalog.has_index) return error.InvalidGlmWeightIndex;
    var expected: usize = 0;
    var wm_it = catalog.weight_map.iterator();
    while (wm_it.next()) |wm_entry| {
        if (!keepLoadKey(wm_entry.key_ptr.*, layers, trunk_only, vision)) continue;
        try validateShardName(wm_entry.value_ptr.*);
        expected += 1;
    }
    if (expected == 0) return error.MissingIndexedGlmWeight;

    var found: usize = 0;
    var trunk: u64 = 0;
    var vision_bytes: u64 = 0;
    for (catalog.tensors) |entry| {
        if (!entry.indexed) continue;
        const role = roleOf(entry.name, layers);
        const dst: *u64 = switch (role) {
            .trunk => &trunk,
            .routed_expert => if (!trunk_only) &trunk else continue,
            .vision => if (vision) &vision_bytes else continue,
            .skipped => continue,
        };
        dst.* = try std.math.add(u64, dst.*, entry.nbytes);
        found += 1;
    }
    if (found != expected) return error.MissingIndexedGlmWeight;
    return .{ .trunk = trunk, .mtp = 0, .vision = vision_bytes };
}

/// The same indexed text tensors the native loader retains, before allocating MLX arrays.
/// Counts payloads, excluding vision, extra prediction layers and unindexed shard contents.
pub fn residentBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, layers: usize) !u64 {
    return residentBytesWithVision(io, allocator, model_dir, layers, false);
}

/// Counts exactly the enabled trunk and vision tensors retained by the loader.
pub fn residentBytesWithVision(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, layers: usize, vision: bool) !u64 {
    const split = if (CheckpointCatalog.currentFor(model_dir)) |cat|
        try selectedSplitFromCatalog(cat, layers, false, vision)
    else blk: {
        var cat = try openGlmCatalog(allocator, io, model_dir, layers, false, vision);
        defer cat.deinit();
        break :blk try selectedSplitFromCatalog(&cat, layers, false, vision);
    };
    return try std.math.add(u64, split.trunk, split.vision);
}

/// What a streamed load keeps resident: the text trunk without its routed experts, and the tower it may add.
/// Computed in ONE single pass over selected shards (never opens expert or MTP shards).
pub fn streamedSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, layers: usize) !model_weights.ResidentSplit {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return selectedSplitFromCatalog(cat, layers, true, true);
    }
    var cat = try openGlmCatalog(allocator, io, model_dir, layers, true, true);
    defer cat.deinit();
    return selectedSplitFromCatalog(&cat, layers, true, true);
}

/// Upload selected payloads directly from `catalog` into ONE cross-shard `WeightArena`,
/// batching reads across up to `max_open` shard descriptors per `IoPool.readBatch` wave so
/// normal checkpoints execute a single cross-shard parallel read+SIMD-FP8-validate pass while
/// finely sharded checkpoints still stay safely below `RLIMIT_NOFILE`.
pub fn loadWeightsFromCatalog(
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    layers: usize,
    trunk_only: bool,
    max_bytes: u64,
    vision: bool,
) !model_weights.Weights {
    if (!catalog.has_index) return error.InvalidGlmWeightIndex;
    var expected: usize = 0;
    var wm_it = catalog.weight_map.iterator();
    while (wm_it.next()) |wm_entry| {
        if (!keepLoadKey(wm_entry.key_ptr.*, layers, trunk_only, vision)) continue;
        try validateShardName(wm_entry.value_ptr.*);
        expected += 1;
    }
    if (expected == 0) return error.MissingIndexedGlmWeight;

    var result = model_weights.Weights.init(allocator);
    errdefer result.deinit();

    const Item = struct {
        shard_idx: usize,
        entry: *const catalog_mod.TensorEntry,
        shape: [catalog_mod.MAX_DIMS]c_int = @splat(0),
        validate: expert_io.ReadValidate = .none,
        slot: ?model_weights.WeightArena.Slot = null,
        region: ?*model_weights.MappedRegion = null,
        host: ?[]u8 = null,
    };

    var items: std.ArrayList(Item) = .empty;
    defer {
        for (items.items) |*it| {
            if (it.region) |r| model_weights.destroyRegion(r);
            if (it.host) |h| allocator.free(h);
        }
        items.deinit(allocator);
    }

    var seen_names: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_names.deinit(allocator);

    var bytes: u64 = 0;
    for (catalog.shards, 0..) |_, si| {
        const tensors = catalog.shardTensors(@intCast(si));
        for (tensors) |*entry| {
            if (!entry.indexed or !keepLoadKey(entry.name, layers, trunk_only, vision)) continue;
            switch (entry.wire_dtype) {
                .f8_e4m3, .bf16, .f32, .f16, .u16, .u32 => {},
                else => return error.UnsupportedGlmStorage,
            }
            const validate: expert_io.ReadValidate = if (entry.wire_dtype == .f8_e4m3)
                .fp8_codes
            else if (std.mem.endsWith(u8, entry.name, ".weight_scale_inv")) blk: {
                if (entry.wire_dtype != .f32) return error.InvalidFp8Scale;
                break :blk .fp8_scales;
            } else .none;
            var shape_buf: [catalog_mod.MAX_DIMS]c_int = @splat(0);
            for (0..entry.ndim) |i| {
                if (entry.shape[i] == 0) return error.InvalidSafetensorsTensor;
                shape_buf[i] = @intCast(entry.shape[i]);
            }
            bytes = try std.math.add(u64, bytes, entry.nbytes);
            if (bytes > max_bytes) return error.GlmResidentBudgetExceeded;
            const gop = try seen_names.getOrPut(allocator, entry.name);
            if (gop.found_existing) return error.DuplicateGlmWeight;
            try items.append(allocator, .{
                .shard_idx = si,
                .entry = entry,
                .shape = shape_buf,
                .validate = validate,
            });
        }
    }

    // Sort across all shards by `(shard_idx, file_offset)` for sequential NVMe throughput.
    std.mem.sort(Item, items.items, {}, struct {
        fn lt(_: void, a: Item, b: Item) bool {
            if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
            return a.entry.file_offset < b.entry.file_offset;
        }
    }.lt);

    const own = mlx.engine.own_weights;
    const floor = model_weights.importFloor(own);
    var arena = model_weights.WeightArena.init(allocator);
    defer arena.deinit();

    var has_deferred_pins = false;
    for (items.items) |*it| {
        const nbytes: usize = @intCast(it.entry.nbytes);
        if (nbytes == 0 or nbytes < floor) {
            it.host = try allocator.alloc(u8, @max(nbytes, 1));
        } else if (own and model_weights.WeightArena.packsSize(nbytes)) {
            it.slot = try arena.reserve(nbytes);
            has_deferred_pins = true;
        } else {
            it.region = try model_weights.ownedRegionDeferredPin(nbytes);
            has_deferred_pins = true;
        }
    }
    try arena.allocateRegionsDeferred();

    // Respect `RLIMIT_NOFILE` while keeping normal checkpoints in ONE cross-shard `IoPool.readBatch`.
    var max_open: usize = 64;
    var lim: std.c.rlimit = undefined;
    if (std.c.getrlimit(.NOFILE, &lim) == 0 and lim.cur > 0) {
        const cur: usize = @intCast(@min(lim.cur, @as(@TypeOf(lim.cur), 1024)));
        max_open = if (cur > 32) @min(cur - 24, 64) else @max(cur / 2, 1);
    }

    var io_pool = expert_io.IoPool.init(allocator, expert_io.IoPool.default_workers);
    defer io_pool.deinit();
    var reads: std.ArrayList(expert_io.ReadOp) = .empty;
    defer reads.deinit(allocator);
    var open_fds: std.ArrayList(std.c.fd_t) = .empty;
    defer {
        for (open_fds.items) |fd| _ = std.c.close(fd);
        open_fds.deinit(allocator);
    }

    const FlushWave = struct {
        fn run(pool: *expert_io.IoPool, wave_reads: *std.ArrayList(expert_io.ReadOp), fds: *std.ArrayList(std.c.fd_t), wave_bytes: *u64) !void {
            defer {
                for (fds.items) |fd| _ = std.c.close(fd);
                fds.clearRetainingCapacity();
                wave_reads.clearRetainingCapacity();
                wave_bytes.* = 0;
            }
            if (wave_reads.items.len == 0) return;
            const read_t0 = load_clock.now();
            try pool.readBatch(wave_reads.items);
            load_clock.readDone(read_t0, wave_bytes.*);
        }
    };

    var wave_bytes: u64 = 0;
    var idx: usize = 0;
    while (idx < items.items.len) {
        const si = items.items[idx].shard_idx;
        var end = idx + 1;
        while (end < items.items.len and items.items[end].shard_idx == si) : (end += 1) {}

        if (open_fds.items.len >= max_open) {
            try FlushWave.run(&io_pool, &reads, &open_fds, &wave_bytes);
        }

        const shard = catalog.shards[si];
        const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ catalog.dir_path, shard.name }, 0);
        defer allocator.free(path);
        var fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0 and std.c._errno().* == @backingInt(std.c.E.MFILE) and open_fds.items.len > 0) {
            try FlushWave.run(&io_pool, &reads, &open_fds, &wave_bytes);
            fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        }
        if (fd < 0) {
            const code = std.c._errno().*;
            log.err("[glm-loader] cannot open {s}: errno {d}\n", .{ path, code });
            return switch (code) {
                @backingInt(std.c.E.MFILE) => error.ProcessFdQuotaExceeded,
                @backingInt(std.c.E.NFILE) => error.SystemFdQuotaExceeded,
                @backingInt(std.c.E.NOENT) => error.MissingIndexedGlmWeight,
                else => error.GlmShardOpenFailed,
            };
        }
        {
            errdefer _ = std.c.close(fd);
            expert_io.applyReadHints(fd, .{ .readahead_off = false });
            try open_fds.append(allocator, fd);
        }

        try reads.ensureUnusedCapacity(allocator, end - idx);
        for (items.items[idx..end]) |*it| {
            const nbytes: usize = @intCast(it.entry.nbytes);
            if (nbytes == 0) continue;
            const dst: []u8 = if (it.slot) |slot|
                arena.sliceBytes(slot, nbytes)
            else if (it.region) |region|
                region.ptr[0..nbytes]
            else
                it.host.?[0..nbytes];
            reads.appendAssumeCapacity(.{
                .fd = fd,
                .offset = it.entry.file_offset,
                .dst = dst,
                .validate = it.validate,
            });
            wave_bytes += nbytes;
        }
        idx = end;
    }
    try FlushWave.run(&io_pool, &reads, &open_fds, &wave_bytes);

    try arena.commitToEngine();

    for (items.items) |*it| {
        const nbytes: usize = @intCast(it.entry.nbytes);
        const shape = it.shape[0..it.entry.ndim];
        const read = if (it.slot) |slot|
            try arena.wrapSlot(slot, nbytes, shape, it.entry.dtype)
        else if (it.region) |region| blk: {
            it.region = null;
            break :blk try model_weights.wrapFilledRegion(region, nbytes, shape, it.entry.dtype);
        } else blk: {
            const host = it.host.?;
            break :blk try model_weights.wrapSmallHostBytes(host, nbytes, shape, it.entry.dtype);
        };
        var value = read.array;
        errdefer if (value.ctx != null) {
            _ = mlx.mlx_array_free(value);
        };
        if (result.get(it.entry.name) != null) return error.DuplicateGlmWeight;
        const key = try allocator.dupe(u8, it.entry.name);
        errdefer allocator.free(key);
        try result.map.put(key, value);
        value = .{};
    }

    if (has_deferred_pins) model_weights.scheduleAsyncPin();

    if (result.count() != expected) {
        log.err("[glm-loader] loaded {d}/{d} indexed tensors\n", .{ result.count(), expected });
        var missing = catalog.weight_map.iterator();
        var reported: usize = 0;
        while (missing.next()) |entry| {
            if (!keepLoadKey(entry.key_ptr.*, layers, trunk_only, vision) or result.get(entry.key_ptr.*) != null) continue;
            if (reported < 20) log.err("[glm-loader] missing {s} from {s}\n", .{ entry.key_ptr.*, entry.value_ptr.* });
            reported += 1;
        }
        return error.MissingIndexedGlmWeight;
    }
    return result;
}

/// Loads selected GLM weights for a known `layers` count without re-reading `config.json`.
pub fn loadWeightsForLayers(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, layers: usize, trunk_only: bool, max_bytes: u64, vision: bool) !model_weights.Weights {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return loadWeightsFromCatalog(allocator, cat, layers, trunk_only, max_bytes, vision);
    }
    var cat = try openGlmCatalog(allocator, io, model_dir, layers, trunk_only, vision);
    defer cat.deinit();
    return loadWeightsFromCatalog(allocator, &cat, layers, trunk_only, max_bytes, vision);
}

/// The budget is checked before each selected payload is read or uploaded.
/// Expert-only shards are never opened; mixed shards materialize only trunk tensors.
pub fn loadWeightsWithVision(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, s: mlx.mlx_stream, vision: bool) !model_weights.Weights {
    return loadWeightsBoundedWithVision(io, allocator, model_dir, s, false, std.math.maxInt(u64), vision);
}

pub fn loadWeightsBounded(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, s: mlx.mlx_stream, trunk_only: bool, max_bytes: u64) !model_weights.Weights {
    return loadWeightsBoundedWithVision(io, allocator, model_dir, s, trunk_only, max_bytes, false);
}

pub fn loadWeightsBoundedWithVision(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, s: mlx.mlx_stream, trunk_only: bool, max_bytes: u64, vision: bool) !model_weights.Weights {
    _ = s; // Upload leaves only; unified storage is consumed by GPU operations.
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{});
    defer dir.close(io);
    const config_raw = try dir.readFileAlloc(io, "config.json", allocator, .limited(2 * 1024 * 1024));
    defer allocator.free(config_raw);
    const config = try std.json.parseFromSlice(std.json.Value, allocator, config_raw, .{});
    defer config.deinit();
    if (config.value != .object) return error.InvalidGlmConfig;
    const text_config = config.value.object.get("text_config") orelse config.value;
    if (text_config != .object) return error.InvalidGlmConfig;
    const layer_value = text_config.object.get("num_hidden_layers") orelse return error.InvalidGlmConfig;
    if (layer_value != .integer or layer_value.integer < 1) return error.InvalidGlmConfig;
    const layers: usize = @intCast(layer_value.integer);

    return loadWeightsForLayers(io, allocator, model_dir, layers, trunk_only, max_bytes, vision);
}

fn fixture(dir: std.Io.Dir, name: []const u8, header: []const u8, data: []const u8) !void {
    const a = std.testing.allocator;
    const bytes = try a.alloc(u8, 8 + header.len + data.len);
    defer a.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    @memcpy(bytes[8 + header.len ..], data);
    try dir.writeFile(std.testing.io, .{ .sub_path = name, .data = bytes });
}

fn tmpPath(tmp: anytype) ![]u8 {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd = std.c.getcwd(&buf, buf.len) orelse return error.NoCwd;
    return std.fmt.allocPrint(std.testing.allocator, "{s}/.zig-cache/tmp/{s}", .{ std.mem.span(@as([*:0]const u8, @ptrCast(cwd))), tmp.sub_path });
}

test "GLM diagnostic loader preserves stored dtypes and strict index ownership" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const header = "{\"lm_head.weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"model.language_model.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[4,6]},\"model.language_model.layers.0.x.suh\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[6,8]},\"model.language_model.layers.0.x.trellis\":{\"dtype\":\"U16\",\"shape\":[1],\"data_offsets\":[8,10]},\"unindexed\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[10,14]}}";
    try fixture(tmp.dir, "owned.safetensors", header, &.{ 0, 0, 128, 63, 128, 63, 1, 60, 17, 0, 0, 0, 128, 63 });
    try fixture(tmp.dir, "old.safetensors", "{\"lm_head.weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", &.{ 0, 0, 0, 64 });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "vision.safetensors", .data = "must not be opened" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"lm_head.weight\":\"owned.safetensors\",\"model.language_model.norm.weight\":\"owned.safetensors\",\"model.language_model.layers.0.x.suh\":\"owned.safetensors\",\"model.language_model.layers.0.x.trellis\":\"owned.safetensors\",\"model.visual.weight\":\"vision.safetensors\",\"model.language_model.mtp.weight\":\"vision.safetensors\",\"model.language_model.layers.1.mlp.gate.weight\":\"vision.safetensors\"}}" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "{\"text_config\":{\"num_hidden_layers\":1}}" });
    const path = try tmpPath(tmp);
    defer a.free(path);
    var weights = try loadWeights(std.testing.io, a, path, mlx.gpuStream());
    defer weights.deinit();
    try std.testing.expectEqual(@as(u32, 4), weights.count());
    try std.testing.expectEqual(@as(u64, 10), storedBytes(&weights));
    try std.testing.expectEqual(storedBytes(&weights), try residentBytes(std.testing.io, a, path, 1));
    try std.testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(weights.get("lm_head.weight").?));
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(weights.get("model.language_model.norm.weight").?));
    const half = weights.get("model.language_model.layers.0.x.suh").?;
    try std.testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(half));
    try mlx.check(mlx.mlx_array_eval(half));
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_astype(&wide, half, .float32, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(wide));
    try std.testing.expectEqual(@as(f32, 1.0009765625), mlx.mlx_array_data_float32(wide).?[0]);
    try std.testing.expectEqual(mlx.mlx_dtype.uint16, mlx.mlx_array_dtype(weights.get("model.language_model.layers.0.x.trellis").?));
}

test "GLM diagnostic loader refuses a missing indexed text tensor" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try fixture(tmp.dir, "a.safetensors", "{\"other\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", &.{ 0, 0, 0, 0 });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"lm_head.weight\":\"a.safetensors\"}}" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "{\"text_config\":{\"num_hidden_layers\":1}}" });
    const path = try tmpPath(tmp);
    defer a.free(path);
    try std.testing.expectError(error.MissingIndexedGlmWeight, loadWeights(std.testing.io, a, path, mlx.gpuStream()));
}

test "GLM stream CPU trunk loader never opens expert shards and refuses a resident overbudget" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture(tmp.dir, "trunk.safetensors", "{\"lm_head.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}", &.{ 128, 63 });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "{\"num_hidden_layers\":4}" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"lm_head.weight\":\"trunk.safetensors\",\"model.language_model.layers.3.mlp.experts.0.gate_proj.weight\":\"nonexistent.safetensors\",\"model.language_model.layers.4.mlp.gate.weight\":\"mtp-unopened.safetensors\"}}" });
    const path = try tmpPath(tmp);
    defer a.free(path);
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    try std.testing.expectError(error.GlmResidentBudgetExceeded, loadWeightsBounded(std.testing.io, a, path, cpu, true, 1));
    var weights = try loadWeightsBounded(std.testing.io, a, path, cpu, true, 2);
    defer weights.deinit();
    try std.testing.expectEqual(@as(u32, 1), weights.count());
    try std.testing.expectEqual(@as(u16, 0x3f80), mlx.mlx_array_data_bfloat16(weights.get("lm_head.weight").?).?[0]);
}

test "GLM streamed load and bill keep the text trunk and, only when asked, the tower: no routed experts or MTP layer" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const one = "{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}";
    try fixture(tmp.dir, "trunk.safetensors", "{\"lm_head.weight\":" ++ one ++ "}", &.{ 128, 63 });
    try fixture(tmp.dir, "experts.safetensors", "{\"model.language_model.layers.3.mlp.experts.0.gate_proj.weight\":" ++ one ++ ",\"model.language_model.layers.3.mlp.switch_mlp.gate_proj.trellis\":{\"dtype\":\"U16\",\"shape\":[1],\"data_offsets\":[2,4]}}", &.{ 128, 63, 1, 0 });
    try fixture(tmp.dir, "mtp.safetensors", "{\"model.language_model.layers.4.mlp.gate.weight\":" ++ one ++ "}", &.{ 128, 63 });
    try fixture(tmp.dir, "vision.safetensors", "{\"model.visual.patch_embed.weight\":" ++ one ++ "}", &.{ 128, 63 });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "{\"num_hidden_layers\":4}" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"lm_head.weight\":\"trunk.safetensors\",\"model.language_model.layers.3.mlp.experts.0.gate_proj.weight\":\"experts.safetensors\",\"model.language_model.layers.3.mlp.switch_mlp.gate_proj.trellis\":\"experts.safetensors\",\"model.language_model.layers.4.mlp.gate.weight\":\"mtp.safetensors\",\"model.visual.patch_embed.weight\":\"vision.safetensors\"}}" });
    const path = try tmpPath(tmp);
    defer a.free(path);
    for ([_]@import("../expert_quant.zig").Layout{ .bf16_individual, .exl3_k4 }) |layout| {
        const cfg = model.ModelConfig{ .model_type = "glm5_next", .num_hidden_layers = 4, .expert_streaming = true, .expert_layout = layout, .glm5_vision = true };
        try std.testing.expectEqual(model_weights.ResidentSplit{ .trunk = 2, .mtp = 0, .vision = 2 }, try model_weights.streamingResidentSplit(std.testing.io, a, path, &cfg));
    }
    const cfg = model.ModelConfig{ .model_type = "glm5_next", .num_hidden_layers = 4, .expert_streaming = true, .expert_layout = .bf16_individual, .glm5_vision = true };
    for ([_]bool{ false, true }) |vision| {
        var weights = try model_weights.loadWeightsForConfig(std.testing.io, a, path, &cfg, vision);
        defer weights.deinit();
        try std.testing.expectEqual(@as(u32, if (vision) 2 else 1), weights.count());
        try std.testing.expect(weights.get("lm_head.weight") != null);
        try std.testing.expectEqual(vision, weights.get("model.visual.patch_embed.weight") != null);
    }
}

test "GLM vision enabled payload bill and CPU loader retain exactly the same indexed tensors" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture(tmp.dir, "text.safetensors", "{\"lm_head.weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", &.{ 0, 0, 128, 63 });
    try fixture(tmp.dir, "vision.safetensors", "{\"model.visual.weight\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]},\"unindexed\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}", &.{ 128, 63, 0, 64, 0, 0, 0, 64 });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"lm_head.weight\":\"text.safetensors\",\"model.visual.weight\":\"vision.safetensors\",\"model.language_model.mtp.weight\":\"missing.safetensors\",\"model.language_model.layers.1.x\":\"missing.safetensors\"}}" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "{\"text_config\":{\"num_hidden_layers\":1}}" });
    const path = try tmpPath(tmp);
    defer a.free(path);
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    for ([_]bool{ false, true }) |enabled| {
        var w = try loadWeightsWithVision(std.testing.io, a, path, cpu, enabled);
        defer w.deinit();
        try std.testing.expectEqual(enabled, w.get("model.visual.weight") != null);
        try std.testing.expect(w.get("unindexed") == null);
        try std.testing.expectEqual(@as(u64, if (enabled) 8 else 4), storedBytes(&w));
        try std.testing.expectEqual(storedBytes(&w), try residentBytesWithVision(std.testing.io, a, path, 1, enabled));
    }
}

test "GLM raw FP8 CPU loader preserves codes scales owners and exact resident bill" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const base = "model.language_model.layers.0.p";
    const header = "{\"" ++ base ++ ".weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[129,128],\"data_offsets\":[0,16512]},\"" ++ base ++ ".weight_scale_inv\":{\"dtype\":\"F32\",\"shape\":[2,1],\"data_offsets\":[16512,16520]},\"model.language_model.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[16520,16522]},\"unindexed\":{\"dtype\":\"F8_E4M3\",\"shape\":[1],\"data_offsets\":[16522,16523]}}";
    const raw = try a.alloc(u8, 16523);
    defer a.free(raw);
    @memset(raw[0..16512], 0x38);
    @memcpy(raw[16512..], &[_]u8{ 0, 0, 128, 63, 0, 0, 0, 64, 128, 63, 0x7f });
    try fixture(tmp.dir, "raw.safetensors", header, raw);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "{\"num_hidden_layers\":1}" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ base ++ ".weight\":\"raw.safetensors\",\"" ++ base ++ ".weight_scale_inv\":\"raw.safetensors\",\"model.language_model.norm.weight\":\"raw.safetensors\"}}" });
    const path = try tmpPath(tmp);
    defer a.free(path);
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var weights = try loadWeights(std.testing.io, a, path, cpu);
    defer weights.deinit();
    try std.testing.expectEqual(@as(u64, 16522), storedBytes(&weights));
    try std.testing.expectEqual(storedBytes(&weights), try residentBytes(std.testing.io, a, path, 1));
    try std.testing.expectEqual(@as(usize, 3), weights.count());
    const linear = try @import("glm5_model.zig").Linear.load(&weights, base, 128);
    try std.testing.expect(linear.isFp8());
    try std.testing.expectEqual(mlx.mlx_dtype.uint8, mlx.mlx_array_dtype(linear.w));
    try std.testing.expectEqualSlices(u8, raw[0..16512], mlx.mlx_array_data_uint8(linear.w).?[0..16512]);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2 }, mlx.mlx_array_data_float32(linear.scales).?[0..2]);
    try std.testing.expectError(error.GlmResidentBudgetExceeded, loadWeightsBounded(std.testing.io, a, path, cpu, false, 16521));
    try std.testing.expectError(error.InvalidGlmLinear, @import("glm5_model.zig").Linear.load(&weights, base, 256));
    raw[0] = 0x7f;
    try fixture(tmp.dir, "raw.safetensors", header, raw);
    try std.testing.expectError(error.InvalidFp8Value, loadWeights(std.testing.io, a, path, cpu));
    raw[0] = 0x38;
    @memcpy(raw[16512..16516], &[_]u8{ 0, 0, 128, 127 });
    try fixture(tmp.dir, "raw.safetensors", header, raw);
    try std.testing.expectError(error.InvalidFp8Scale, loadWeights(std.testing.io, a, path, cpu));
}

test "GLM sharded loader succeeds with more shards than its descriptor limit" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try index.appendSlice(a, "{\"weight_map\":{");
    for (0..300) |i| {
        const name = try std.fmt.allocPrint(a, "model.language_model.layers.0.p{d}.weight", .{i});
        defer a.free(name);
        const file = try std.fmt.allocPrint(a, "p{d}.safetensors", .{i});
        defer a.free(file);
        const header = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}}}", .{name});
        defer a.free(header);
        try fixture(tmp.dir, file, header, &.{ 128, 63 });
        const entry = try std.fmt.allocPrint(a, "{s}\"{s}\":\"{s}\"", .{ if (i == 0) "" else ",", name, file });
        defer a.free(entry);
        try index.appendSlice(a, entry);
    }
    try index.appendSlice(a, "}}");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "{\"num_hidden_layers\":1}" });
    const path = try tmpPath(tmp);
    defer a.free(path);
    var prior: std.c.rlimit = undefined;
    if (std.c.getrlimit(.NOFILE, &prior) != 0) return error.SkipZigTest;
    const limited = std.c.rlimit{ .cur = @min(prior.cur, 128), .max = prior.max };
    if (std.c.setrlimit(.NOFILE, &limited) != 0) return error.SkipZigTest;
    defer _ = std.c.setrlimit(.NOFILE, &prior);
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var weights = try loadWeights(std.testing.io, a, path, cpu);
    defer weights.deinit();
    try std.testing.expectEqual(@as(usize, 300), weights.count());
    try std.testing.expectEqual(@as(u64, 600), storedBytes(&weights));
    try std.testing.expectEqual(@as(u64, 600), try residentBytes(std.testing.io, a, path, 1));
    var values = weights.map.valueIterator();
    while (values.next()) |v| try std.testing.expectEqual(@as(u16, 0x3f80), mlx.mlx_array_data_bfloat16(v.*).?[0]);
}

test "GLM loader rejects path-traversal shard names with InvalidGlmShardName before opening" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "{\"num_hidden_layers\":1}" });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"weight_map\":{\"lm_head.weight\":\"../escape.safetensors\",\"model.language_model.mtp.x\":123}}",
    });
    const path = try tmpPath(tmp);
    defer a.free(path);
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    try std.testing.expectError(error.InvalidGlmShardName, loadWeights(std.testing.io, a, path, cpu));
    try std.testing.expectError(error.InvalidGlmShardName, residentBytes(std.testing.io, a, path, 1));
}

test "L2 differential parity: cross-shard loadWeightsForLayers skips config.json, charges load_clock.readDone, and rejects FP8 NaN/scale errors" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    // Intentionally omit config.json: loadWeightsForLayers must succeed without reading config.json.
    const raw_w = try a.alloc(u8, 128 * 128);
    defer a.free(raw_w);
    for (raw_w, 0..) |*b, i| b.* = @intCast(i % 0x7f); // all valid FP8 codes
    var raw_s: [4]u8 = undefined;
    std.mem.writeInt(u32, &raw_s, @bitCast(@as(f32, 1.5)), .little);

    try fixture(tmp.dir, "s0.safetensors", "{\"model.language_model.layers.0.p.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[128,128],\"data_offsets\":[0,16384]}}", raw_w);
    try fixture(tmp.dir, "s1.safetensors", "{\"model.language_model.layers.0.p.weight_scale_inv\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[0,4]}}", &raw_s);
    try fixture(tmp.dir, "s2.safetensors", "{\"lm_head.weight\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}", &.{ 0x80, 0x3f, 0x00, 0x40 });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"weight_map\":{\"model.language_model.layers.0.p.weight\":\"s0.safetensors\",\"model.language_model.layers.0.p.weight_scale_inv\":\"s1.safetensors\",\"lm_head.weight\":\"s2.safetensors\"}}",
    });
    const path = try tmpPath(tmp);
    defer a.free(path);

    const saved_clock = load_clock.load;
    defer load_clock.load = saved_clock;
    load_clock.begin();
    var weights = try loadWeightsForLayers(std.testing.io, a, path, 1, false, std.math.maxInt(u64), false);
    load_clock.end();
    defer weights.deinit();

    try std.testing.expectEqual(@as(u32, 3), weights.count());
    try std.testing.expectEqual(@as(u64, 16384 + 4 + 4), load_clock.load.read_bytes);
    try std.testing.expectEqualSlices(u8, raw_w, mlx.mlx_array_data_uint8(weights.get("model.language_model.layers.0.p.weight").?).?[0..raw_w.len]);
    try std.testing.expectEqual(@as(f32, 1.5), mlx.mlx_array_data_float32(weights.get("model.language_model.layers.0.p.weight_scale_inv").?).?[0]);

    // Placing 0xff at the last byte of a multi-vector FP8 tensor must fail with InvalidFp8Value.
    raw_w[raw_w.len - 1] = 0xff;
    try fixture(tmp.dir, "s0.safetensors", "{\"model.language_model.layers.0.p.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[128,128],\"data_offsets\":[0,16384]}}", raw_w);
    try std.testing.expectError(error.InvalidFp8Value, loadWeightsForLayers(std.testing.io, a, path, 1, false, std.math.maxInt(u64), false));
    model_weights.joinAndPinPending();
}
