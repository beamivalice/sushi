//! Reads the safetensors shards of a checkpoint directory by name, keeping only the tensors a predicate selects. A tensor
//! over `model.import_min_bytes` is imported without a copy, so its bytes stay outside MLX's allocator.
const std = @import("std");
const mlx = @import("mlx.zig");
const model = @import("model.zig");
const expert_io = @import("expert_io.zig");
const log = @import("log.zig");
const load_clock = @import("load_clock.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;

/// The checkpoint's weight shards in name order; the caller frees each name and the list.
pub fn shardNames(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) !std.ArrayList([]const u8) {
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var shards: std.ArrayList([]const u8) = .empty;
    errdefer freeShardNames(allocator, &shards);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.startsWith(u8, entry.name, "model") or !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        try shards.ensureUnusedCapacity(allocator, 1);
        shards.appendAssumeCapacity(try allocator.dupe(u8, entry.name));
    }
    std.mem.sort([]const u8, shards.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    if (shards.items.len == 0) return error.NoWeightFiles;
    return shards;
}

pub fn freeShardNames(allocator: std.mem.Allocator, shards: *std.ArrayList([]const u8)) void {
    for (shards.items) |f| allocator.free(f);
    shards.deinit(allocator);
}

/// Every tensor of `catalog` that `keep(key, ctx)` selects, logged under `tag`, with zero header re-parses
/// and a single key allocation per loaded tensor.
pub fn loadWhereFromCatalog(
    comptime tag: []const u8,
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    ctx: anytype,
    comptime keep: anytype,
) !model.Weights {
    var weights = model.Weights.init(allocator);
    errdefer weights.deinit();

    const Pending = struct {
        fd_idx: u32,
        entry: *const catalog_mod.TensorEntry,
        region: ?*model.MappedRegion = null,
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
            if (p.region) |r| model.destroyRegion(r);
            if (p.host) |h| allocator.free(h);
        }
        pending.deinit(allocator);
    }

    var matched_shards: usize = 0;
    for (catalog.shards, 0..) |shard, si| {
        if (!catalog.uses_index and (!std.mem.startsWith(u8, shard.name, "model") or !std.mem.endsWith(u8, shard.name, ".safetensors")))
            continue;
        matched_shards += 1;
        const tensors = catalog.shardTensors(@intCast(si));
        var fd_idx: ?u32 = null;
        for (tensors) |*entry| {
            if (!keep(entry.name, ctx)) continue;
            if (fd_idx == null) {
                const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ catalog.dir_path, shard.name }, 0);
                defer allocator.free(path);
                const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = false });
                errdefer _ = std.c.close(fd);
                const next_idx: u32 = @intCast(open_fds.items.len);
                try open_fds.append(allocator, fd);
                fd_idx = next_idx;
            }
            try pending.append(allocator, .{ .fd_idx = fd_idx.?, .entry = entry });
        }
    }
    if (matched_shards == 0) return error.NoWeightFiles;

    // Sort by `(fd_idx, file_offset)` so every shard is read strictly sequentially.
    std.mem.sort(Pending, pending.items, {}, struct {
        fn lt(_: void, a: Pending, b: Pending) bool {
            if (a.fd_idx != b.fd_idx) return a.fd_idx < b.fd_idx;
            return a.entry.file_offset < b.entry.file_offset;
        }
    }.lt);

    const floor = model.importFloor(mlx.engine.own_weights);
    var reads: std.ArrayList(expert_io.BatchRead) = .empty;
    defer reads.deinit(allocator);
    try reads.ensureTotalCapacity(allocator, pending.items.len);
    var total_bytes: u64 = 0;

    for (pending.items) |*p| {
        const nbytes: usize = @intCast(p.entry.nbytes);
        if (nbytes == 0 or nbytes < floor) {
            const host = try allocator.alloc(u8, @max(nbytes, 1));
            p.host = host;
            if (nbytes > 0) {
                reads.appendAssumeCapacity(.{ .fd = open_fds.items[p.fd_idx], .offset = p.entry.file_offset, .dst = host[0..nbytes] });
            }
        } else {
            const region = try model.ownedRegion(nbytes);
            p.region = region;
            reads.appendAssumeCapacity(.{ .fd = open_fds.items[p.fd_idx], .offset = p.entry.file_offset, .dst = region.ptr[0..nbytes] });
        }
        total_bytes += nbytes;
    }

    const read_t0 = load_clock.now();
    try expert_io.preadBatch(allocator, reads.items, 8);
    load_clock.readDone(read_t0, total_bytes);

    for (pending.items) |*p| {
        const nbytes: usize = @intCast(p.entry.nbytes);
        var shape_buf: [catalog_mod.MAX_DIMS]c_int = undefined;
        const shape = p.entry.shapeCInt(&shape_buf);
        const read = if (p.region) |region| blk: {
            p.region = null;
            break :blk try model.wrapFilledRegion(region, nbytes, shape, p.entry.dtype);
        } else blk: {
            const host = p.host.?;
            break :blk try model.wrapSmallHostBytes(host, nbytes, shape, p.entry.dtype);
        };
        const value = read.array;
        var value_owned = true;
        defer if (value_owned) {
            _ = mlx.mlx_array_free(value);
        };
        // A copied import would put the weight back in MLX's allocator, outside the ledger.
        if (read.bytes.len >= model.import_min_bytes and read.mapped == null) {
            log.err("[" ++ tag ++ "-mem] {s}: MLX refused the no-copy import of its {d} bytes\n", .{ p.entry.name, read.bytes.len });
            return error.OwnedImportCopied;
        }
        const owned = try allocator.dupe(u8, p.entry.name);
        var key_owned = true;
        defer if (key_owned) allocator.free(owned);
        const gop = try weights.map.getOrPut(owned);
        if (gop.found_existing) return error.DuplicateTensor;
        gop.value_ptr.* = value;
        value_owned = false;
        key_owned = false;
    }

    log.info("[" ++ tag ++ "] loaded {d} resident tensors from {d} shards\n", .{ weights.count(), matched_shards });
    return weights;
}

/// Every tensor of the shards at `dir_path` that `keep(key, ctx)` selects, logged under `tag`.
/// Reuses the active `CheckpointCatalog` when available, otherwise opens a catalog once.
pub fn loadWhere(comptime tag: []const u8, io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, ctx: anytype, comptime keep: anytype) !model.Weights {
    if (CheckpointCatalog.currentFor(dir_path)) |cat| {
        return loadWhereFromCatalog(tag, allocator, cat, ctx, keep);
    }
    var cat = try CheckpointCatalog.open(allocator, io, dir_path);
    defer cat.deinit();
    return loadWhereFromCatalog(tag, allocator, &cat, ctx, keep);
}
