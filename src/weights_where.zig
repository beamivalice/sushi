//! Reads the safetensors shards of a checkpoint directory by name, keeping only the tensors a predicate selects. A tensor
//! over `model.import_min_bytes` is imported without a copy, so its bytes stay outside MLX's allocator.
const std = @import("std");
const mlx = @import("mlx.zig");
const model = @import("model.zig");
const model_weights = @import("model_weights.zig");
const expert_io = @import("expert_io.zig");
const log = @import("log.zig");
const load_clock = @import("load_clock.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;

/// One axis grain slice for on-the-fly load-time TP slicing (`lo..hi` of `grains` equal slices along `axis`).
pub const TensorSlice = struct { axis: u8, lo: u32, hi: u32, grains: u32 };

pub const SlicedSpan = struct { outer: u64, run_bytes: u64, piece_bytes: u64 };

/// Narrows `entry` in place to the grain range `sl` along `sl.axis`, using the tensor's wire element width
/// so quantized integer tensors (`U16`/`U32`/`U8`/...) slice cleanly alongside float tensors.
pub fn sliceTensorEntry(entry: *catalog_mod.TensorEntry, sl: TensorSlice) !SlicedSpan {
    if (sl.axis >= entry.ndim or sl.grains == 0 or sl.lo >= sl.hi or sl.hi > sl.grains) return error.InvalidSafetensorsTensor;
    const ax_dim: u64 = entry.shape[sl.axis];
    if (ax_dim % sl.grains != 0) return error.InvalidSafetensorsTensor;
    const grain_elems = ax_dim / sl.grains;
    const keep_elems = grain_elems * (sl.hi - sl.lo);

    var outer: u64 = 1;
    for (0..sl.axis) |i| outer *= entry.shape[i];
    var inner_elems: u64 = 1;
    for (sl.axis + 1..entry.ndim) |i| inner_elems *= entry.shape[i];

    const elem_bytes: u64 = entry.wire_dtype.itemSize();
    const inner_bytes = inner_elems * elem_bytes;
    const run_bytes = ax_dim * inner_bytes;
    const piece_bytes = keep_elems * inner_bytes;
    const skip_bytes = grain_elems * sl.lo * inner_bytes;

    entry.file_offset += skip_bytes;
    entry.rel_offset += skip_bytes;
    entry.nbytes = outer * piece_bytes;
    entry.shape[sl.axis] = keep_elems;
    return .{ .outer = outer, .run_bytes = run_bytes, .piece_bytes = piece_bytes };
}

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

fn isTransientEntry(comptime transient_fn: anytype, entry: *const catalog_mod.TensorEntry, ctx: anytype) bool {
    if (@TypeOf(transient_fn) == @TypeOf(null)) return false;
    return transient_fn(entry, ctx);
}

/// Every tensor of `catalog` that `keep(key, ctx)` selects, logged under `tag`, with zero header re-parses
/// and a single key allocation per loaded tensor.
pub fn loadWhereFromCatalog(
    comptime tag: []const u8,
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    ctx: anytype,
    comptime keep: anytype,
) !model_weights.Weights {
    return loadWhereFromCatalogWithTransient(tag, allocator, catalog, ctx, keep, null);
}

/// Like `loadWhereFromCatalog`, excluding entries where `transient_fn(entry, ctx)` is true from
/// shared `WeightArena` slabs so transient load-time tensors (e.g. requantized vision weights, stacked
/// expert banks, widened/decoded weights) unmap 100% of their pages immediately when dropped after init.
pub fn loadWhereFromCatalogWithTransient(
    comptime tag: []const u8,
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    ctx: anytype,
    comptime keep: anytype,
    comptime transient_fn: anytype,
) !model_weights.Weights {
    return loadWhereFromCatalogWithTransientSliced(tag, allocator, catalog, ctx, keep, transient_fn, {}, null);
}

/// Like `loadWhereFromCatalogWithTransient`, with an optional per-tensor grain slice (`slice_fn(key, shape, slice_ctx)`).
pub fn loadWhereFromCatalogWithTransientSliced(
    comptime tag: []const u8,
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    ctx: anytype,
    comptime keep: anytype,
    comptime transient_fn: anytype,
    slice_ctx: anytype,
    comptime slice_fn: anytype,
) !model_weights.Weights {
    var weights = model_weights.Weights.init(allocator);
    errdefer weights.deinit();

    const Pending = struct {
        fd_idx: u32,
        entry: catalog_mod.TensorEntry,
        outer: u64 = 1,
        run_bytes: u64 = 0,
        piece_bytes: u64 = 0,
        slot: ?model_weights.WeightArena.Slot = null,
        region: ?*model_weights.MappedRegion = null,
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
            if (p.region) |r| model_weights.destroyRegion(r);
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
        for (tensors) |*orig_entry| {
            if (catalog.get(orig_entry.name) != orig_entry) continue;
            if (!keep(orig_entry.name, ctx)) continue;
            if (fd_idx == null) {
                const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ catalog.dir_path, shard.name }, 0);
                defer allocator.free(path);
                const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = false });
                errdefer _ = std.c.close(fd);
                const next_idx: u32 = @intCast(open_fds.items.len);
                try open_fds.append(allocator, fd);
                fd_idx = next_idx;
            }
            var entry = orig_entry.*;
            var outer: u64 = 1;
            var run_bytes: u64 = entry.nbytes;
            var piece_bytes: u64 = entry.nbytes;
            if (@TypeOf(slice_fn) != @TypeOf(null)) {
                if (try slice_fn(entry.name, entry.shapeSlice(), slice_ctx)) |sl| {
                    const span = try sliceTensorEntry(&entry, sl);
                    outer = span.outer;
                    run_bytes = span.run_bytes;
                    piece_bytes = span.piece_bytes;
                }
            }
            try pending.append(allocator, .{
                .fd_idx = fd_idx.?,
                .entry = entry,
                .outer = outer,
                .run_bytes = run_bytes,
                .piece_bytes = piece_bytes,
            });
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

    const own = mlx.engine.own_weights;
    const floor = model_weights.importFloor(own);
    var arena = model_weights.WeightArena.init(allocator);
    defer arena.deinit();

    var total_bytes: u64 = 0;
    for (pending.items) |*p| {
        const nbytes: usize = @intCast(p.entry.nbytes);
        if (nbytes == 0 or nbytes < floor) {
            p.host = try allocator.alloc(u8, @max(nbytes, 1));
        } else if (own and model_weights.WeightArena.packsSize(nbytes) and !isTransientEntry(transient_fn, &p.entry, ctx)) {
            p.slot = try arena.reserve(nbytes);
        } else {
            p.region = try model_weights.ownedRegion(nbytes);
        }
        total_bytes += nbytes;
    }

    try arena.allocateRegions();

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
        if (p.outer <= 1) {
            try reads.append(allocator, .{ .fd = open_fds.items[p.fd_idx], .offset = p.entry.file_offset, .dst = dst });
        } else {
            const piece: usize = @intCast(p.piece_bytes);
            for (0..@as(usize, @intCast(p.outer))) |o| {
                try reads.append(allocator, .{
                    .fd = open_fds.items[p.fd_idx],
                    .offset = p.entry.file_offset + @as(u64, o) * p.run_bytes,
                    .dst = dst[o * piece ..][0..piece],
                });
            }
        }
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
        const read = if (p.slot) |slot|
            try arena.wrapSlot(slot, nbytes, shape, p.entry.dtype)
        else if (p.region) |region| blk: {
            p.region = null;
            break :blk try model_weights.wrapFilledRegion(region, nbytes, shape, p.entry.dtype);
        } else blk: {
            const host = p.host.?;
            break :blk try model_weights.wrapSmallHostBytes(host, nbytes, shape, p.entry.dtype);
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
pub fn loadWhere(comptime tag: []const u8, io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, ctx: anytype, comptime keep: anytype) !model_weights.Weights {
    return loadWhereWithTransient(tag, io, allocator, dir_path, ctx, keep, null);
}

pub fn loadWhereWithTransient(comptime tag: []const u8, io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, ctx: anytype, comptime keep: anytype, comptime transient_fn: anytype) !model_weights.Weights {
    if (CheckpointCatalog.currentFor(dir_path)) |cat| {
        return loadWhereFromCatalogWithTransient(tag, allocator, cat, ctx, keep, transient_fn);
    }
    var cat = try CheckpointCatalog.open(allocator, io, dir_path);
    defer cat.deinit();
    return loadWhereFromCatalogWithTransient(tag, allocator, &cat, ctx, keep, transient_fn);
}

pub fn loadWhereWithTransientSliced(
    comptime tag: []const u8,
    io: std.Io,
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    ctx: anytype,
    comptime keep: anytype,
    comptime transient_fn: anytype,
    slice_ctx: anytype,
    comptime slice_fn: anytype,
) !model_weights.Weights {
    if (CheckpointCatalog.currentFor(dir_path)) |cat| {
        return loadWhereFromCatalogWithTransientSliced(tag, allocator, cat, ctx, keep, transient_fn, slice_ctx, slice_fn);
    }
    var cat = try CheckpointCatalog.open(allocator, io, dir_path);
    defer cat.deinit();
    return loadWhereFromCatalogWithTransientSliced(tag, allocator, &cat, ctx, keep, transient_fn, slice_ctx, slice_fn);
}
