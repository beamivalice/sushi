//! Immutable single-pass checkpoint catalog: reads `model.safetensors.index.json` (or discovers
//! `*.safetensors`), stats and parses every shard's safetensors header ONCE via `safetensors.zig`
//! (in parallel across shards when > 1 shard, bounded worker count, closing each fd immediately so
//! large sharded checkpoints never exhaust `RLIMIT_NOFILE`), and exposes verified shard metadata,
//! `__metadata__` stamps, flat `[]TensorEntry`, and O(1) tensor lookup by name.
//!
//! Pure Zig with zero MLX C calls — safe for host-tier tests (`test-host`).

const std = @import("std");
const runtime_cells = @import("runtime_cells.zig");
const mlx = @import("tensor.zig");
const safetensors = @import("safetensors.zig");
const io_util = @import("io_util.zig");
const unit_split = @import("unit_split.zig");
const trunk_kld_abi = @import("trunk_kld_abi.zig");
const load_clock = @import("load_clock.zig");
const expectError = @import("test_expect.zig").expectError;
const pipeline_manifest = @import("pipeline_manifest.zig");

const Allocator = std.mem.Allocator;

pub const MAX_DIMS: usize = 8;
pub const MAX_INDEX_BYTES: usize = 64 * 1024 * 1024;
const MAX_PARSE_WORKERS: usize = 8;

/// Instrumentation counters for regression tests proving zero redundant opens/header parses.
pub const SharedState = runtime_cells.CheckpointCatalogState;
pub const state_cell = runtime_cells.checkpoint_catalog_state_cell;
pub const active_catalog_tls = runtime_cells.checkpoint_catalog_active_tls;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub const ShardMeta = struct {
    /// Pack-relative shard path (e.g. `"model-00001-of-00004.safetensors"` or `"mtp/weights.safetensors"`).
    name: []const u8,
    file_size: u64,
    data_start: u64,
    /// Parsed `__metadata__` key-value pairs from this shard's safetensors header.
    meta: []const safetensors.MetaPair,
    /// Contiguous range `[tensor_start .. tensor_start + tensor_count)` in `catalog.tensors`.
    tensor_start: u32 = 0,
    tensor_count: u32 = 0,

    pub fn metaValue(self: *const ShardMeta, key: []const u8) ?[]const u8 {
        for (self.meta) |m| if (std.mem.eql(u8, m.key, key)) return m.value;
        return null;
    }
};

pub const TensorEntry = struct {
    name: []const u8,
    shard_idx: u32,
    wire_dtype: safetensors.WireDtype,
    dtype: mlx.mlx_dtype,
    shape: [MAX_DIMS]u64 = @splat(0),
    ndim: u8 = 0,
    /// Byte offset relative to the shard's `data_start`.
    rel_offset: u64,
    /// Absolute file offset (`shard.data_start + rel_offset`), verified within `file_size` and `off_t`.
    file_offset: u64,
    /// Byte length (`hi - lo == product(shape) * wire_dtype.itemSize()`), verified within `file_size`.
    nbytes: u64,
    /// True when `name` is assigned to `shard_idx` by `model.safetensors.index.json` (or when no index exists).
    indexed: bool = true,

    pub fn shapeSlice(self: *const TensorEntry) []const u64 {
        return self.shape[0..self.ndim];
    }

    pub fn shapeCInt(self: *const TensorEntry, out: *[MAX_DIMS]c_int) []const c_int {
        for (0..self.ndim) |i| out[i] = @intCast(self.shape[i]);
        return out[0..self.ndim];
    }
};

pub const OpenOptions = struct {
    /// When no `model.safetensors.index.json` is present (or none of its shards exist on disk),
    /// also scan `subdir/*.safetensors` one directory deep (used by `pack_stamp`).
    scan_subdirs: bool = false,
    /// When true, an index file with missing/malformed `weight_map` falls back to directory scan
    /// instead of returning `error.InvalidSafetensorsIndex` (matches `loadWeightsFromOpenDir`).
    tolerate_bad_index: bool = false,
    /// When true (the default), every tensor in every shard header must satisfy `data_start + hi <= file_size`.
    /// Only callers that enforce per-kept-tensor bounds on skipped-tensor checkpoints (e.g. MTP-off loads) pass false.
    strict_file_bounds: bool = true,
    /// When true, fail with `error.FileNotFound` immediately if `model.safetensors.index.json` is absent
    /// (never falling back to directory scan).
    require_index: bool = false,
    /// When true, reject any selected `weight_map` shard filename that is empty, `".."`, or contains `/` or `\`
    /// with `error.InvalidShardName` BEFORE attempting to stat or open it (used by GLM).
    flat_shard_names: bool = false,
};

pub const CheckpointCatalog = struct {
    arena: std.heap.ArenaAllocator,
    dir_path: []const u8,
    has_index: bool = false,
    /// True when `model.safetensors.index.json` existed and at least one indexed shard existed on disk.
    uses_index: bool = false,
    /// True when depth-1 subdirectories were scanned during discovery.
    scanned_subdirs: bool = false,
    /// Raw contents of `model.safetensors.index.json` when present (reused by `pipeline_manifest`).
    index_raw: ?[]const u8 = null,
    /// Parsed `weight_map` entries (`tensor_name -> shard_rel_path`) when `has_index` is true.
    weight_map: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Shard filenames named by `weight_map` that were missing on disk during `open`.
    missing_shards: []const []const u8 = &.{},
    /// Opened and header-verified shards, sorted deterministically by pack-relative name.
    shards: []const ShardMeta = &.{},
    /// Optional one-level-deep `subdir/*.safetensors` header metadata scanned when `OpenOptions.scan_subdirs`
    /// is set on an unindexed directory (checked by `pack_stamp`; never pollutes `shards` or `by_name`).
    subdir_shards: []const ShardMeta = &.{},
    shard_by_name: std.StringHashMapUnmanaged(u32) = .empty,
    /// Canonical non-shadowed tensors across `shards`, grouped by shard in deterministic order.
    tensors: []const TensorEntry = &.{},
    by_name: std.StringHashMapUnmanaged(u32) = .empty,

    /// Thread-local active catalog scope so indirect callers (e.g. arch hooks and `Trunk`)
    /// reuse the load's single catalog automatically without re-opening disk shards.
    pub const Scope = struct {
        prev: ?*const CheckpointCatalog,
        manifest_scope: pipeline_manifest.PackCatalogScope,

        pub fn end(self: Scope) void {
            self.manifest_scope.end();
            active_catalog_tls.get().* = if (self.prev) |p| @ptrCast(p) else null;
        }
    };

    pub fn packCatalogView(self: *const CheckpointCatalog) pipeline_manifest.PackCatalogView {
        return .{
            .ctx = @ptrCast(self),
            .dir_path = self.dir_path,
            .index_raw = self.index_raw,
            .shardSizeFn = &shardSizeForView,
        };
    }

    fn shardSizeForView(ctx: *const anyopaque, name_ptr: [*]const u8, name_len: usize, out_size: *u64) callconv(.c) bool {
        const self: *const CheckpointCatalog = @ptrCast(@alignCast(ctx));
        const rel_name = name_ptr[0..name_len];
        if (self.shardByName(rel_name)) |s| {
            out_size.* = s.file_size;
            return true;
        }
        for (self.subdir_shards) |s| if (std.mem.eql(u8, s.name, rel_name)) {
            out_size.* = s.file_size;
            return true;
        };
        return false;
    }

    pub fn enter(self: *const CheckpointCatalog) Scope {
        const slot = active_catalog_tls.get();
        const prev: ?*const CheckpointCatalog = if (slot.*) |p| @ptrCast(@alignCast(p)) else null;
        slot.* = @ptrCast(self);
        return .{
            .prev = prev,
            .manifest_scope = pipeline_manifest.enterPackCatalog(self.packCatalogView()),
        };
    }

    pub fn currentFor(dir_path: []const u8) ?*const CheckpointCatalog {
        const raw = active_catalog_tls.get().* orelse return null;
        const cat: *const CheckpointCatalog = @ptrCast(@alignCast(raw));
        if (std.mem.eql(u8, trimTrailingSlashes(cat.dir_path), trimTrailingSlashes(dir_path))) return cat;
        return null;
    }

    pub fn open(allocator: Allocator, io: std.Io, dir_path: []const u8) !CheckpointCatalog {
        return openWithOptions(allocator, io, dir_path, .{});
    }

    pub fn openWithOptions(allocator: Allocator, io: std.Io, dir_path: []const u8, opts: OpenOptions) !CheckpointCatalog {
        if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_abi.callHashed("catalog_openWithOptions", @TypeOf(openWithOptionsImpl), .{ allocator, io, dir_path, opts });
        return openWithOptionsImpl(allocator, io, dir_path, opts);
    }

    pub fn openWithOptionsImpl(allocator: Allocator, io: std.Io, dir_path: []const u8, opts: OpenOptions) anyerror!CheckpointCatalog {
        if (dir_path.len == 0 or !std.fs.path.isAbsolute(dir_path)) return error.InvalidPackModelPath;
        var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true });
        defer dir.close(io);
        return openFromDir(allocator, io, dir, dir_path, opts);
    }

    pub fn openFromDir(allocator: Allocator, io: std.Io, dir: std.Io.Dir, dir_path: []const u8, opts: OpenOptions) !CheckpointCatalog {
        return openFilteredDirImpl(allocator, io, dir, dir_path, opts, null, null);
    }

    /// Opens an indexed checkpoint while ONLY opening shards referenced by keys for which `wantKey(key, ctx)`
    /// returns true. Unselected shards (e.g. excluded vision/expert/MTP shards) are never opened or stat'd.
    pub fn openSelected(
        allocator: Allocator,
        io: std.Io,
        dir_path: []const u8,
        ctx: anytype,
        comptime wantKey: fn ([]const u8, @TypeOf(ctx)) bool,
    ) !CheckpointCatalog {
        return openSelectedWithOptions(allocator, io, dir_path, .{}, ctx, wantKey);
    }

    pub fn openSelectedWithOptions(
        allocator: Allocator,
        io: std.Io,
        dir_path: []const u8,
        opts: OpenOptions,
        ctx: anytype,
        comptime wantKey: fn ([]const u8, @TypeOf(ctx)) bool,
    ) !CheckpointCatalog {
        if (dir_path.len == 0 or !std.fs.path.isAbsolute(dir_path)) return error.InvalidPackModelPath;
        var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true });
        defer dir.close(io);
        const Ctx = @TypeOf(ctx);
        const Wrapper = struct {
            inner: Ctx,
            fn pred(key: []const u8, raw: *const anyopaque) bool {
                const self: *const @This() = @ptrCast(@alignCast(raw));
                return wantKey(key, self.inner);
            }
        };
        var w = Wrapper{ .inner = ctx };
        return openFilteredDirImpl(allocator, io, dir, dir_path, opts, &w, Wrapper.pred);
    }

    pub fn deinit(self: *CheckpointCatalog) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn get(self: *const CheckpointCatalog, name: []const u8) ?*const TensorEntry {
        const idx = self.by_name.get(name) orelse return null;
        return &self.tensors[idx];
    }

    pub fn shardOf(self: *const CheckpointCatalog, entry: *const TensorEntry) *const ShardMeta {
        return &self.shards[entry.shard_idx];
    }

    pub fn shardIndex(self: *const CheckpointCatalog, name: []const u8) ?u32 {
        return self.shard_by_name.get(name);
    }

    pub fn shardByName(self: *const CheckpointCatalog, name: []const u8) ?*const ShardMeta {
        const idx = self.shard_by_name.get(name) orelse return null;
        return &self.shards[idx];
    }

    pub fn shardTensors(self: *const CheckpointCatalog, shard_idx: u32) []const TensorEntry {
        const s = self.shards[shard_idx];
        return self.tensors[s.tensor_start..][0..s.tensor_count];
    }

    /// True when `name` exists either in a parsed shard or in `weight_map`.
    pub fn hasWeight(self: *const CheckpointCatalog, name: []const u8) bool {
        if (self.by_name.contains(name)) return true;
        return self.weight_map.contains(name);
    }

    /// True when any tensor name (in `tensors` or `weight_map`) starts with `prefix`.
    pub fn hasPrefix(self: *const CheckpointCatalog, prefix: []const u8) bool {
        for (self.tensors) |t| if (std.mem.startsWith(u8, t.name, prefix)) return true;
        var it = self.weight_map.keyIterator();
        while (it.next()) |k| if (std.mem.startsWith(u8, k.*, prefix)) return true;
        return false;
    }
};

const KeyFilterFn = *const fn ([]const u8, *const anyopaque) bool;

const WorkerShardResult = struct {
    arena: std.heap.ArenaAllocator,
    parsed: safetensors.ParsedHeader = .{ .data_start = 0, .file_size = 0, .entries = &.{}, .meta = &.{} },
    ok: bool = false,
};

fn parseShardsParallel(
    dir_path: []const u8,
    shard_names: []const []const u8,
    results: []WorkerShardResult,
    strict_file_bounds: bool,
) !void {
    if (shard_names.len == 0) return;

    const State = struct {
        dir_path: []const u8,
        shard_names: []const []const u8,
        results: []WorkerShardResult,
        strict_file_bounds: bool,
        next: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(bool) = .init(false),
        first_err: anyerror = error.InvalidSafetensorsHeader,

        fn run(self: *@This()) void {
            while (!self.failed.load(.acquire)) {
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= self.shard_names.len) return;
                self.parseOne(idx) catch |err| {
                    if (self.failed.cmpxchgStrong(false, true, .acq_rel, .acquire) == null) {
                        self.first_err = err;
                    }
                    return;
                };
            }
        }

        fn parseOne(self: *@This(), idx: usize) !void {
            const aa = self.results[idx].arena.allocator();
            const path = try std.fmt.allocPrintSentinel(aa, "{s}/{s}", .{ self.dir_path, self.shard_names[idx] }, 0);
            _ = shared().shard_parse_count.fetchAdd(1, .monotonic);
            self.results[idx].parsed = try safetensors.readHeaderPathWithOptions(aa, path, self.strict_file_bounds);
            self.results[idx].ok = true;
        }
    };

    var st = State{
        .dir_path = dir_path,
        .shard_names = shard_names,
        .results = results,
        .strict_file_bounds = strict_file_bounds,
    };

    if (shard_names.len == 1) {
        try st.parseOne(0);
        return;
    }

    const cpus = std.Thread.getCpuCount() catch 4;
    const n_workers = @min(shard_names.len, @min(@max(cpus, 1), MAX_PARSE_WORKERS));
    var threads: [MAX_PARSE_WORKERS]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |th| th.join();

    for (1..n_workers) |_| {
        threads[spawned] = std.Thread.spawn(.{}, State.run, .{&st}) catch break;
        spawned += 1;
    }
    st.run();
    for (threads[0..spawned]) |th| th.join();
    spawned = 0;
    if (st.failed.load(.acquire)) return st.first_err;
}

fn stringLess(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn trimTrailingSlashes(path: []const u8) []const u8 {
    var end = path.len;
    while (end > 1 and path[end - 1] == '/') : (end -= 1) {}
    return path[0..end];
}

fn isValidFlatShardName(name: []const u8) bool {
    return name.len > 0 and
        std.mem.indexOfAny(u8, name, "/\\\x00") == null and
        !std.mem.eql(u8, name, ".") and
        !std.mem.eql(u8, name, "..");
}

fn isValidRelativeShardPath(name: []const u8) bool {
    if (name.len == 0) return false;
    if (std.fs.path.isAbsolute(name) or name[0] == '/' or name[0] == '\\') return false;
    if (std.mem.indexOfAny(u8, name, "\\\x00") != null) return false;
    var segs = std.mem.splitScalar(u8, name, '/');
    while (segs.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

fn openFilteredDirImpl(
    allocator: Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    dir_path: []const u8,
    opts: OpenOptions,
    filter_ctx: ?*const anyopaque,
    filter_fn: ?KeyFilterFn,
) !CheckpointCatalog {
    const span = load_clock.beginCatalog();
    defer span.end();
    _ = shared().open_count.fetchAdd(1, .monotonic);

    var cat = CheckpointCatalog{
        .arena = std.heap.ArenaAllocator.init(allocator),
        .dir_path = &.{},
    };
    errdefer cat.arena.deinit();
    const aa = cat.arena.allocator();
    cat.dir_path = try aa.dupe(u8, dir_path);

    var shard_names_list: std.ArrayList([]const u8) = .empty;
    var subdir_names_list: std.ArrayList([]const u8) = .empty;
    var missing_list: std.ArrayList([]const u8) = .empty;

    // 1. Read and parse `model.safetensors.index.json` (or Mistral-style `consolidated.safetensors.index.json`) once when present.
    const index_raw: ?[]u8 = dir.readFileAlloc(io, "model.safetensors.index.json", aa, .limited(MAX_INDEX_BYTES)) catch |err| switch (err) {
        error.FileNotFound => dir.readFileAlloc(io, "consolidated.safetensors.index.json", aa, .limited(MAX_INDEX_BYTES)) catch |err2| switch (err2) {
            error.FileNotFound => if (opts.require_index) return error.FileNotFound else null,
            else => return err2,
        },
        else => return err,
    };

    if (index_raw) |raw| {
        cat.index_raw = raw;
        var parse_scratch = std.heap.ArenaAllocator.init(allocator);
        defer parse_scratch.deinit();
        const root_opt: ?std.json.Value = std.json.parseFromSliceLeaky(std.json.Value, parse_scratch.allocator(), raw, .{}) catch |err| blk: {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (opts.tolerate_bad_index) break :blk null;
            return error.InvalidSafetensorsIndex;
        };
        const wm_opt: ?std.json.ObjectMap = if (root_opt) |root| blk: {
            if (root != .object) {
                if (opts.tolerate_bad_index) break :blk null;
                return error.InvalidSafetensorsIndex;
            }
            const wm_val = root.object.get("weight_map") orelse {
                if (opts.tolerate_bad_index) break :blk null;
                return error.InvalidSafetensorsIndex;
            };
            if (wm_val != .object) {
                if (opts.tolerate_bad_index) break :blk null;
                return error.InvalidSafetensorsIndex;
            }
            break :blk wm_val.object;
        } else null;

        if (wm_opt) |wm_obj| {
            var seen_shards: std.StringHashMapUnmanaged(void) = .empty;
            try cat.weight_map.ensureTotalCapacity(aa, @intCast(wm_obj.count()));

            var bad_entry = false;
            var it = wm_obj.iterator();
            while (it.next()) |entry| {
                const selected = if (filter_fn) |pred| pred(entry.key_ptr.*, filter_ctx.?) else true;
                if (!selected and filter_fn != null) {
                    // Filtered mode: unselected entries do not fail open or open any shard.
                    if (entry.value_ptr.* == .string and entry.value_ptr.string.len > 0) {
                        const k = try aa.dupe(u8, entry.key_ptr.*);
                        const v = try aa.dupe(u8, entry.value_ptr.string);
                        const gop = cat.weight_map.getOrPutAssumeCapacity(k);
                        if (gop.found_existing) return error.AmbiguousSafetensorsIndex;
                        gop.value_ptr.* = v;
                    }
                    continue;
                }
                if (entry.value_ptr.* != .string or entry.value_ptr.string.len == 0) {
                    if (opts.flat_shard_names) return error.InvalidShardName;
                    if (opts.tolerate_bad_index) {
                        bad_entry = true;
                        break;
                    }
                    return error.InvalidSafetensorsIndex;
                }
                if (opts.flat_shard_names) {
                    if (!isValidFlatShardName(entry.value_ptr.string)) return error.InvalidShardName;
                } else {
                    if (!isValidRelativeShardPath(entry.value_ptr.string)) return error.InvalidShardName;
                }
                const k = try aa.dupe(u8, entry.key_ptr.*);
                const v = try aa.dupe(u8, entry.value_ptr.string);
                const gop = cat.weight_map.getOrPutAssumeCapacity(k);
                if (gop.found_existing) return error.AmbiguousSafetensorsIndex;
                gop.value_ptr.* = v;

                const sgop = try seen_shards.getOrPut(aa, v);
                if (!sgop.found_existing) {
                    if (filter_fn != null) {
                        // Filtered mode (e.g. GLM): selected shards MUST exist (missing selected shard fails open).
                        try shard_names_list.append(aa, v);
                    } else {
                        if (dir.statFile(io, v, .{})) |_| {
                            try shard_names_list.append(aa, v);
                        } else |_| {
                            try missing_list.append(aa, v);
                        }
                    }
                }
            }
            if (bad_entry) {
                // Malformed weight_map under `tolerate_bad_index`: discard partial index and fall back to dir scan
                // so downstream strict index validators see `has_index == false` + `index_raw != null`.
                cat.weight_map.clearRetainingCapacity();
                shard_names_list.clearRetainingCapacity();
                missing_list.clearRetainingCapacity();
            } else {
                cat.has_index = true;
                if (shard_names_list.items.len > 0 or filter_fn != null) {
                    cat.uses_index = true;
                }
            }
        }
    }

    // 2. When there is no live index (no index file, or none of its shards exist on disk), discover `*.safetensors`.
    // Note: when a valid index exists and `filter_fn != null` selected 0 keys, `cat.uses_index` was set true above
    // so unselected shards are still never opened.
    if (!cat.uses_index) {
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file and entry.kind != .sym_link) continue;
            if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
            try shard_names_list.ensureUnusedCapacity(aa, 1);
            const name_copy = try aa.dupe(u8, entry.name);
            shard_names_list.appendAssumeCapacity(name_copy);
        }
        if (opts.scan_subdirs) {
            cat.scanned_subdirs = true;
            it = dir.iterate();
            while (try it.next(io)) |entry| {
                if (entry.kind != .directory) continue;
                var sub = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
                defer sub.close(io);
                var sit = sub.iterate();
                while (try sit.next(io)) |se| {
                    if (se.kind != .file and se.kind != .sym_link) continue;
                    if (!std.mem.endsWith(u8, se.name, ".safetensors")) continue;
                    try subdir_names_list.ensureUnusedCapacity(aa, 1);
                    const rel_path = try std.fmt.allocPrint(aa, "{s}/{s}", .{ entry.name, se.name });
                    subdir_names_list.appendAssumeCapacity(rel_path);
                }
            }
        }
    }

    std.mem.sortUnstable([]const u8, shard_names_list.items, {}, stringLess);
    std.mem.sortUnstable([]const u8, subdir_names_list.items, {}, stringLess);
    std.mem.sortUnstable([]const u8, missing_list.items, {}, stringLess);
    cat.missing_shards = missing_list.items;

    const shard_count = shard_names_list.items.len;
    const subdir_count = subdir_names_list.items.len;
    const total_shards = shard_count + subdir_count;
    if (total_shards == 0) return cat;

    // 3. Parse all shard headers (main + optional subdir shards) in parallel using isolated page-allocator scratch arenas.
    const all_names = try allocator.alloc([]const u8, total_shards);
    defer allocator.free(all_names);
    @memcpy(all_names[0..shard_count], shard_names_list.items);
    @memcpy(all_names[shard_count..], subdir_names_list.items);

    const worker_results = try allocator.alloc(WorkerShardResult, total_shards);
    for (worker_results) |*r| r.* = .{ .arena = std.heap.ArenaAllocator.init(std.heap.page_allocator) };
    defer {
        for (worker_results) |*r| r.arena.deinit();
        allocator.free(worker_results);
    }
    try parseShardsParallel(cat.dir_path, all_names, worker_results, opts.strict_file_bounds);

    // 4. Flatten parsed shard metadata & canonical tensor entries into `cat.arena` on the calling thread.
    const shards_mut = try aa.alloc(ShardMeta, shard_count);
    try cat.shard_by_name.ensureTotalCapacity(aa, @intCast(shard_count));

    var total_raw_entries: usize = 0;
    for (shard_names_list.items, 0..) |name, i| {
        cat.shard_by_name.putAssumeCapacity(name, @intCast(i));
        total_raw_entries += worker_results[i].parsed.entries.len;
    }

    var tensors_list: std.ArrayList(TensorEntry) = .empty;
    try tensors_list.ensureTotalCapacity(aa, total_raw_entries);
    try cat.by_name.ensureTotalCapacity(aa, @intCast(total_raw_entries));

    for (shard_names_list.items, worker_results[0..shard_count], 0..) |shard_name, *res, shard_i| {
        const parsed = res.parsed;
        const meta_copy = try aa.alloc(safetensors.MetaPair, parsed.meta.len);
        for (parsed.meta, meta_copy) |m, *dst| {
            dst.* = .{
                .key = try aa.dupe(u8, m.key),
                .value = try aa.dupe(u8, m.value),
            };
        }

        const tensor_start: u32 = @intCast(tensors_list.items.len);
        for (parsed.entries) |e| {
            if (e.shape.len > MAX_DIMS) return error.InvalidSafetensorsHeader;

            var is_indexed = !cat.uses_index;
            if (cat.uses_index) {
                if (cat.weight_map.get(e.key)) |owner| {
                    if (!std.mem.eql(u8, owner, shard_name) and cat.shard_by_name.contains(owner)) {
                        // Shadowed duplicate: another present shard owns this key in `weight_map`.
                        continue;
                    }
                    is_indexed = std.mem.eql(u8, owner, shard_name);
                } else {
                    is_indexed = false;
                }
            }

            if (filter_fn) |pred| {
                if (!is_indexed or !pred(e.key, filter_ctx.?)) continue;
            }

            const file_offset_off = io_util.checkedOffT(parsed.data_start, e.offset) orelse
                return error.InvalidSafetensorsHeader;
            const file_offset: u64 = @intCast(file_offset_off);

            var shape: [MAX_DIMS]u64 = @splat(0);
            for (e.shape, 0..) |d, di| shape[di] = @intCast(d);

            const name_copy = try aa.dupe(u8, e.key);
            const tensor_idx: u32 = @intCast(tensors_list.items.len);
            tensors_list.appendAssumeCapacity(.{
                .name = name_copy,
                .shard_idx = @intCast(shard_i),
                .wire_dtype = e.wire_dtype,
                .dtype = e.dtype,
                .shape = shape,
                .ndim = @intCast(e.shape.len),
                .rel_offset = e.offset,
                .file_offset = file_offset,
                .nbytes = e.nbytes,
                .indexed = is_indexed,
            });
            const gop = cat.by_name.getOrPutAssumeCapacity(name_copy);
            if (!gop.found_existing or !cat.uses_index or is_indexed or !tensors_list.items[gop.value_ptr.*].indexed) {
                gop.value_ptr.* = tensor_idx;
            }
        }
        const tensor_count: u32 = @intCast(tensors_list.items.len - tensor_start);
        shards_mut[shard_i] = .{
            .name = shard_name,
            .file_size = parsed.file_size,
            .data_start = parsed.data_start,
            .meta = meta_copy,
            .tensor_start = tensor_start,
            .tensor_count = tensor_count,
        };
    }

    if (subdir_count > 0) {
        const sub_mut = try aa.alloc(ShardMeta, subdir_count);
        for (subdir_names_list.items, worker_results[shard_count..], 0..) |sub_name, *res, si| {
            const parsed = res.parsed;
            const meta_copy = try aa.alloc(safetensors.MetaPair, parsed.meta.len);
            for (parsed.meta, meta_copy) |m, *dst| {
                dst.* = .{
                    .key = try aa.dupe(u8, m.key),
                    .value = try aa.dupe(u8, m.value),
                };
            }
            sub_mut[si] = .{
                .name = sub_name,
                .file_size = parsed.file_size,
                .data_start = parsed.data_start,
                .meta = meta_copy,
                .tensor_start = 0,
                .tensor_count = 0,
            };
        }
        cat.subdir_shards = sub_mut;
    }

    cat.shards = shards_mut;
    cat.tensors = tensors_list.items;
    return cat;
}

// ── Host-Tier Unit Tests (zero MLX C calls) ──

const testing = std.testing;

fn writeRawShard(dir: std.Io.Dir, name: []const u8, header_json: []const u8, payload: []const u8) !void {
    const a = testing.allocator;
    const buf = try a.alloc(u8, 8 + header_json.len + payload.len);
    defer a.free(buf);
    std.mem.writeInt(u64, buf[0..8], header_json.len, .little);
    @memcpy(buf[8..][0..header_json.len], header_json);
    @memcpy(buf[8 + header_json.len ..], payload);
    try dir.writeFile(testing.io, .{ .sub_path = name, .data = buf });
}

fn tmpDirPath(tmp: *testing.TmpDir, buf: []u8) ![]const u8 {
    return buf[0..try tmp.dir.realPath(testing.io, buf)];
}

test "checkpoint catalog: opens single-shard and multi-shard checkpoints once, preserving wire dtypes and metadata" {
    const a = testing.allocator;
    const io = testing.io;

    // 1. Single-shard without index.json
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const hdr =
            \\{"__metadata__":{"pack_revision":"2.0","tile_order":"pair_major"},
            \\"fp8.w":{"dtype":"F8_E4M3","shape":[2,4],"data_offsets":[0,8]},
            \\"fp8.s":{"dtype":"F8_E8M0","shape":[2],"data_offsets":[8,10]},
            \\"bf.w":{"dtype":"BF16","shape":[3],"data_offsets":[10,16]}}
        ;
        try writeRawShard(tmp.dir, "model.safetensors", hdr, &@as([16]u8, @splat(0)));
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);

        const opens_before = shared().open_count.load(.monotonic);
        const parses_before = shared().shard_parse_count.load(.monotonic);
        var cat = try CheckpointCatalog.open(a, io, root);
        defer cat.deinit();

        try testing.expectEqual(opens_before + 1, shared().open_count.load(.monotonic));
        try testing.expectEqual(parses_before + 1, shared().shard_parse_count.load(.monotonic));
        try testing.expect(!cat.has_index);
        try testing.expectEqual(@as(usize, 1), cat.shards.len);
        try testing.expectEqualStrings("2.0", cat.shards[0].metaValue("pack_revision").?);
        try testing.expectEqualStrings("pair_major", cat.shards[0].metaValue("tile_order").?);

        const fp8 = cat.get("fp8.w").?;
        try testing.expectEqual(safetensors.WireDtype.f8_e4m3, fp8.wire_dtype);
        try testing.expectEqual(mlx.mlx_dtype.uint8, fp8.dtype);
        try testing.expectEqualSlices(u64, &.{ 2, 4 }, fp8.shapeSlice());
        try testing.expectEqual(@as(u64, 8), fp8.nbytes);
        try testing.expectEqual(cat.shards[0].data_start, fp8.file_offset);

        const sc = cat.get("fp8.s").?;
        try testing.expectEqual(safetensors.WireDtype.f8_e8m0, sc.wire_dtype);
        try testing.expectEqual(@as(u64, 2), sc.nbytes);

        const bf = cat.get("bf.w").?;
        try testing.expectEqual(safetensors.WireDtype.bf16, bf.wire_dtype);
        try testing.expectEqual(@as(u64, 6), bf.nbytes);
    }

    // 2. Multi-shard indexed with shadowed duplicate + stray unindexed shard (issue #274)
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try writeRawShard(
            tmp.dir,
            "shard-a.safetensors",
            "{\"w_a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},\"shared\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[8,12]}}",
            &@as([12]u8, @splat(0)),
        );
        try writeRawShard(
            tmp.dir,
            "shard-b.safetensors",
            "{\"shared\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},\"w_b\":{\"dtype\":\"U16\",\"shape\":[4],\"data_offsets\":[8,16]}}",
            &@as([16]u8, @splat(0)),
        );
        // Stray unindexed shard with invalid content must NOT be opened when index is active.
        try tmp.dir.writeFile(io, .{ .sub_path = "stray.safetensors", .data = "not a safetensors file" });
        try tmp.dir.writeFile(io, .{
            .sub_path = "model.safetensors.index.json",
            .data = "{\"weight_map\":{\"w_a\":\"shard-a.safetensors\",\"shared\":\"shard-b.safetensors\",\"w_b\":\"shard-b.safetensors\"}}",
        });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);

        const parses_before = shared().shard_parse_count.load(.monotonic);
        var cat = try CheckpointCatalog.open(a, io, root);
        defer cat.deinit();

        try testing.expectEqual(parses_before + 2, shared().shard_parse_count.load(.monotonic));
        try testing.expect(cat.uses_index);
        try testing.expectEqual(@as(usize, 2), cat.shards.len);
        try testing.expectEqual(@as(usize, 3), cat.tensors.len);
        // `shared` belongs to shard-b (F32, 8 bytes), NOT shard-a's shadowed BF16 copy.
        const sh = cat.get("shared").?;
        try testing.expectEqualStrings("shard-b.safetensors", cat.shardOf(sh).name);
        try testing.expectEqual(safetensors.WireDtype.f32, sh.wire_dtype);
        try testing.expectEqual(@as(u64, 8), sh.nbytes);
    }
}

test "checkpoint catalog: rejects hi - lo != nbytes, truncated shards, oversized headers, and overflows cleanly" {
    const a = testing.allocator;
    const io = testing.io;

    // 1. hi - lo != nbytes (SafetensorsPayloadMismatch)
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try writeRawShard(tmp.dir, "bad.safetensors", "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,8]}}", &@as([16]u8, @splat(0)));
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);
        try expectError(error.SafetensorsPayloadMismatch, CheckpointCatalog.open(a, io, root));
    }

    // 2. data_start + hi > file_size (SafetensorsTensorOutOfBounds)
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try writeRawShard(tmp.dir, "trunc.safetensors", "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}", &@as([8]u8, @splat(0)));
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);
        try expectError(error.SafetensorsTensorOutOfBounds, CheckpointCatalog.open(a, io, root));
    }

    // 3. Header length > MAX_HEADER_BYTES (SafetensorsHeaderTooLarge)
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var bad: [16]u8 = @splat(0);
        std.mem.writeInt(u64, bad[0..8], safetensors.MAX_HEADER_BYTES + 1, .little);
        try tmp.dir.writeFile(io, .{ .sub_path = "huge.safetensors", .data = &bad });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);
        try expectError(error.SafetensorsHeaderTooLarge, CheckpointCatalog.open(a, io, root));
    }

    // 4. data_offsets overflow past off_t (InvalidSafetensorsHeader, zero panic)
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const hdr = "{\"w\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[9223372036854775807,9223372036854775807]}}";
        try writeRawShard(tmp.dir, "ovf.safetensors", hdr, &.{});
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);
        try expectError(error.InvalidSafetensorsHeader, CheckpointCatalog.open(a, io, root));
    }
}

test "checkpoint catalog: openSelected skips unselected corrupt/missing shards and Scope nests cleanly" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try writeRawShard(tmp.dir, "trunk.safetensors", "{\"lm_head.weight\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}", &@as([4]u8, @splat(0)));
    try tmp.dir.writeFile(io, .{ .sub_path = "vision.safetensors", .data = "must not be opened" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"weight_map\":{\"lm_head.weight\":\"trunk.safetensors\",\"vision.weight\":\"vision.safetensors\",\"expert.0\":\"missing.safetensors\"}}",
    });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpDirPath(&tmp, &pbuf);

    const keepTrunk = struct {
        fn f(key: []const u8, _: void) bool {
            return std.mem.eql(u8, key, "lm_head.weight");
        }
    }.f;
    var cat = try CheckpointCatalog.openSelected(a, io, root, {}, keepTrunk);
    defer cat.deinit();
    try testing.expectEqual(@as(usize, 1), cat.shards.len);
    try testing.expectEqual(@as(usize, 1), cat.tensors.len);
    try testing.expect(cat.get("lm_head.weight") != null);

    try testing.expect(CheckpointCatalog.currentFor(root) == null);
    {
        const s1 = cat.enter();
        defer s1.end();
        try testing.expect(CheckpointCatalog.currentFor(root) == &cat);
        try testing.expect(CheckpointCatalog.currentFor("/other/path") == null);
    }
    try testing.expect(CheckpointCatalog.currentFor(root) == null);
}

test "checkpoint catalog: scan_subdirs keeps subdir_shards separate from main tensors and feeds pack_stamp" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try writeRawShard(
        tmp.dir,
        "model.safetensors",
        "{\"__metadata__\":{\"pack_revision\":\"2.0\"},\"model.w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}",
        &@as([8]u8, @splat(0)),
    );
    try tmp.dir.createDirPath(io, "mtp");
    try writeRawShard(
        tmp.dir,
        "mtp/model.safetensors",
        "{\"__metadata__\":{\"pack_revision\":\"2.0\"},\"model.w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}",
        &@as([16]u8, @splat(0)),
    );
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpDirPath(&tmp, &pbuf);

    var cat = try CheckpointCatalog.openWithOptions(a, io, root, .{ .scan_subdirs = true });
    defer cat.deinit();
    try testing.expectEqual(@as(usize, 1), cat.shards.len);
    try testing.expectEqual(@as(usize, 1), cat.subdir_shards.len);
    try testing.expectEqualStrings("mtp/model.safetensors", cat.subdir_shards[0].name);
    // Subdir tensor with identical name must not pollute main catalog's `tensors` or `by_name`.
    try testing.expectEqual(@as(usize, 1), cat.tensors.len);
    try testing.expectEqual(@as(u64, 8), cat.get("model.w").?.nbytes);

    const pack_stamp = @import("pack_stamp.zig");
    const opens_before = shared().open_count.load(.monotonic);
    const parses_before = shared().shard_parse_count.load(.monotonic);
    const rev_ok = pack_stamp.Revision{ .id = @constCast("2.0"), .unstamped = &.{} };
    try pack_stamp.verifyCatalog(&cat, rev_ok);
    const rev_bad = pack_stamp.Revision{ .id = @constCast("3.0"), .unstamped = &.{} };
    try expectError(error.PackRevisionMixed, pack_stamp.verifyCatalog(&cat, rev_bad));
    try testing.expectEqual(opens_before, shared().open_count.load(.monotonic));
    try testing.expectEqual(parses_before, shared().shard_parse_count.load(.monotonic));
}

test "checkpoint catalog: Scope nests cleanly and currentFor normalizes trailing slashes without false matches" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp1 = testing.tmpDir(.{ .iterate = true });
    defer tmp1.cleanup();
    var tmp2 = testing.tmpDir(.{ .iterate = true });
    defer tmp2.cleanup();
    try writeRawShard(tmp1.dir, "model.safetensors", "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", &@as([4]u8, @splat(0)));
    try writeRawShard(tmp2.dir, "model.safetensors", "{\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", &@as([4]u8, @splat(0)));
    var pbuf1: [std.fs.max_path_bytes]u8 = undefined;
    var pbuf2: [std.fs.max_path_bytes]u8 = undefined;
    const root1 = try tmpDirPath(&tmp1, &pbuf1);
    const root2 = try tmpDirPath(&tmp2, &pbuf2);
    const root1_slash = try std.fmt.allocPrint(a, "{s}/", .{root1});
    defer a.free(root1_slash);
    const root1_slashes = try std.fmt.allocPrint(a, "{s}///", .{root1});
    defer a.free(root1_slashes);
    const root1_ext = try std.fmt.allocPrint(a, "{s}2", .{root1});
    defer a.free(root1_ext);

    var cat1 = try CheckpointCatalog.open(a, io, root1_slash);
    defer cat1.deinit();
    var cat2 = try CheckpointCatalog.open(a, io, root2);
    defer cat2.deinit();

    try testing.expectEqualStrings("/", trimTrailingSlashes("/"));
    try testing.expectEqualStrings("/", trimTrailingSlashes("///"));
    try testing.expectEqualStrings("", trimTrailingSlashes(""));

    try testing.expect(CheckpointCatalog.currentFor(root1) == null);
    {
        const s1 = cat1.enter();
        defer s1.end();
        try testing.expect(CheckpointCatalog.currentFor(root1) == &cat1);
        try testing.expect(CheckpointCatalog.currentFor(root1_slash) == &cat1);
        try testing.expect(CheckpointCatalog.currentFor(root1_slashes) == &cat1);
        try testing.expect(CheckpointCatalog.currentFor(root1_ext) == null);
        try testing.expect(CheckpointCatalog.currentFor("/") == null);
        {
            const s2 = cat2.enter();
            defer s2.end();
            try testing.expect(CheckpointCatalog.currentFor(root2) == &cat2);
            try testing.expect(CheckpointCatalog.currentFor(root1) == null);
        }
        // Inner scope must restore outer scope, not null it.
        try testing.expect(CheckpointCatalog.currentFor(root1) == &cat1);
    }
    try testing.expect(CheckpointCatalog.currentFor(root1) == null);
}

test "checkpoint catalog: FailingAllocator OOM unwind and parallel shard parse error leak zero bytes" {
    const a = testing.allocator;
    const io = testing.io;

    // 1. Multi-shard indexed checkpoint under FailingAllocator: every OOM failure unwinds cleanly with zero leaks
    //    and propagates error.OutOfMemory (never masked as InvalidSafetensorsIndex).
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try writeRawShard(tmp.dir, "s0.safetensors", "{\"__metadata__\":{\"k\":\"4\"},\"w0\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", &@as([8]u8, @splat(0)));
        try writeRawShard(tmp.dir, "s1.safetensors", "{\"__metadata__\":{\"k\":\"4\"},\"w1\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}", &@as([4]u8, @splat(0)));
        try writeRawShard(tmp.dir, "s2.safetensors", "{\"w2\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}", &@as([4]u8, @splat(0)));
        try tmp.dir.writeFile(io, .{
            .sub_path = "model.safetensors.index.json",
            .data = "{\"weight_map\":{\"w0\":\"s0.safetensors\",\"w1\":\"s1.safetensors\",\"w2\":\"s2.safetensors\"}}",
        });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);

        var fail_idx: usize = 0;
        while (fail_idx < 64) : (fail_idx += 1) {
            var fa = testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
            var res = CheckpointCatalog.open(fa.allocator(), io, root) catch |err| {
                try testing.expectEqual(error.OutOfMemory, err);
                continue;
            };
            res.deinit();
            break;
        }
        try testing.expect(fail_idx > 0 and fail_idx < 64);
    }

    // 2. Parallel worker failure: 6 shards where shard 3 is truncated; all workers join cleanly with zero leaks.
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        for (0..6) |i| {
            var nbuf: [32]u8 = undefined;
            const name = try std.fmt.bufPrint(&nbuf, "model-{d:0>2}.safetensors", .{i});
            if (i == 3) {
                try writeRawShard(tmp.dir, name, "{\"bad\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}", &@as([8]u8, @splat(0)));
            } else {
                try writeRawShard(tmp.dir, name, "{\"ok\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", &@as([8]u8, @splat(0)));
            }
        }
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);
        try expectError(error.SafetensorsTensorOutOfBounds, CheckpointCatalog.open(a, io, root));
    }
}

test "checkpoint catalog: safetensors parser boundary matrix, 0D/0-len tensors, escaped keys, and flat shard validation" {
    const a = testing.allocator;
    const io = testing.io;

    // 1. Valid edge shapes: 0D scalar ([] -> elem_size), 0-element ([0, 4] -> 0), JSON-escaped name, null __metadata__.
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const hdr =
            \\{"__metadata__":null,
            \\"scalar":{"dtype":"F32","shape":[],"data_offsets":[0,4]},
            \\"empty":{"dtype":"BF16","shape":[0,4],"data_offsets":[4,4]},
            \\"a.\"b\"\\c":{"dtype":"U8","shape":[2],"data_offsets":[4,6]}}
        ;
        try writeRawShard(tmp.dir, "edge.safetensors", hdr, &@as([6]u8, @splat(0)));
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);
        var cat = try CheckpointCatalog.open(a, io, root);
        defer cat.deinit();
        const sc = cat.get("scalar").?;
        try testing.expectEqual(@as(u8, 0), sc.ndim);
        try testing.expectEqual(@as(u64, 4), sc.nbytes);
        const em = cat.get("empty").?;
        try testing.expectEqualSlices(u64, &.{ 0, 4 }, em.shapeSlice());
        try testing.expectEqual(@as(u64, 0), em.nbytes);
        const esc = cat.get("a.\"b\"\\c").?;
        try testing.expectEqual(@as(u64, 2), esc.nbytes);
    }

    // 2. Rejects header_len == 0, 8 + hlen > file_size, hi < lo, negative dim, non-string __metadata__, duplicate keys.
    const bad_raw_cases = [_]struct { data: []const u8, err: anyerror }{
        .{ .data = &.{ 0, 0, 0, 0, 0, 0, 0, 0 }, .err = error.InvalidSafetensorsHeader },
        .{ .data = &.{ 20, 0, 0, 0, 0, 0, 0, 0, '{', '}' }, .err = error.SafetensorsUnexpectedEof },
    };
    for (bad_raw_cases) |c| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "bad.safetensors", .data = c.data });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);
        try expectError(c.err, CheckpointCatalog.open(a, io, root));
    }
    const bad_hdr_cases = [_][]const u8{
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,4]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[-1,2],\"data_offsets\":[0,0]}}",
        "{\"__metadata__\":{\"bad\":123},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
    };
    for (bad_hdr_cases) |hdr| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try writeRawShard(tmp.dir, "bad.safetensors", hdr, &@as([8]u8, @splat(0)));
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);
        try expectError(error.InvalidSafetensorsHeader, CheckpointCatalog.open(a, io, root));
    }

    // 3. Unindexed directory: `a_fixture.safetensors` must not strip `model.safetensors` from shardTensors.
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try writeRawShard(tmp.dir, "a_fixture.safetensors", "{\"shared.w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", &@as([4]u8, @splat(0)));
        try writeRawShard(tmp.dir, "model.safetensors", "{\"shared.w\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}", &@as([4]u8, @splat(0)));
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);
        var cat = try CheckpointCatalog.open(a, io, root);
        defer cat.deinit();
        const model_idx = cat.shardIndex("model.safetensors").?;
        const model_tensors = cat.shardTensors(model_idx);
        try testing.expectEqual(@as(usize, 1), model_tensors.len);
        try testing.expectEqualStrings("shared.w", model_tensors[0].name);
        try testing.expectEqual(safetensors.WireDtype.bf16, model_tensors[0].wire_dtype);
    }

    // 4. `flat_shard_names = true` rejects path traversal BEFORE touching the filesystem, and
    //    `tolerate_bad_index = true` discards partial index when weight_map has a non-string entry.
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try writeRawShard(tmp.dir, "model.safetensors", "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", &@as([4]u8, @splat(0)));
        try tmp.dir.writeFile(io, .{
            .sub_path = "model.safetensors.index.json",
            .data = "{\"weight_map\":{\"keep\":\"../escape.safetensors\",\"skip\":123}}",
        });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try tmpDirPath(&tmp, &pbuf);
        const keepFn = struct {
            fn f(k: []const u8, _: void) bool {
                return std.mem.eql(u8, k, "keep");
            }
        }.f;
        try expectError(error.InvalidShardName, CheckpointCatalog.openSelectedWithOptions(
            a,
            io,
            root,
            .{ .require_index = true, .flat_shard_names = true },
            {},
            keepFn,
        ));

        try tmp.dir.writeFile(io, .{
            .sub_path = "model.safetensors.index.json",
            .data = "{\"weight_map\":{\"keep\":\"model.safetensors\",\"skip\":123}}",
        });
        var tolerated = try CheckpointCatalog.openWithOptions(a, io, root, .{ .tolerate_bad_index = true });
        defer tolerated.deinit();
        try testing.expect(!tolerated.has_index);
        try testing.expect(tolerated.index_raw != null);
        try testing.expectEqual(@as(usize, 1), tolerated.shards.len);
        try testing.expectEqualStrings("model.safetensors", tolerated.shards[0].name);
    }
}

test "checkpoint catalog: unowned duplicate tensor resolves to the later shard while indexed owner wins" {
    const z8: [8]u8 = @splat(0);
    const z12: [12]u8 = @splat(0);
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try writeRawShard(tmp.dir, "model-a.safetensors", "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}", &z8);
    try writeRawShard(tmp.dir, "model-b.safetensors", "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},\"y\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,12]}}", &z12);
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpDirPath(&tmp, &pbuf);
    {
        var cat = try CheckpointCatalog.open(a, io, root);
        defer cat.deinit();
        try testing.expectEqual(@as(usize, 2), cat.shards.len);
        const e = cat.get("w") orelse return error.TestUnexpectedResult;
        try testing.expectEqualStrings("model-b.safetensors", cat.shardOf(e).name);
    }
    // With an index that owns neither copy of `w`, both shards are opened and the later shard still wins.
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"x\":\"model-a.safetensors\",\"y\":\"model-b.safetensors\"}}" });
    {
        var cat = try CheckpointCatalog.open(a, io, root);
        defer cat.deinit();
        try testing.expectEqual(@as(usize, 2), cat.shards.len);
        try testing.expectEqual(@as(usize, 4), cat.tensors.len);
        const e = cat.get("w") orelse return error.TestUnexpectedResult;
        try testing.expectEqualStrings("model-b.safetensors", cat.shardOf(e).name);
    }
    // When the earlier shard is the indexed owner and the later shard is also opened (`y` mapped to `model-b`),
    // `model-b`'s copy of `w` is shadowed and the indexed owner wins.
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model-a.safetensors\",\"x\":\"model-a.safetensors\",\"y\":\"model-b.safetensors\"}}" });
    {
        var cat = try CheckpointCatalog.open(a, io, root);
        defer cat.deinit();
        try testing.expectEqual(@as(usize, 2), cat.shards.len);
        try testing.expectEqual(@as(usize, 3), cat.tensors.len);
        const e = cat.get("w") orelse return error.TestUnexpectedResult;
        try testing.expectEqualStrings("model-a.safetensors", cat.shardOf(e).name);
    }
}

test "R4M-03: CheckpointCatalog.open rejects traversal, absolute, backslash, and NUL shard paths while allowing clean subdirs" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "model_sub/mtp");
    const hdr = "{\"secret\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    const z4: [4]u8 = @splat(0);
    // Write a shard outside model_sub and a clean subdir shard inside model_sub/mtp.
    try writeRawShard(tmp.dir, "outside.safetensors", hdr, &z4);
    try writeRawShard(tmp.dir, "model_sub/mtp/weights.safetensors", hdr, &z4);

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpDirPath(&tmp, &pbuf);
    const model_dir = try std.fmt.allocPrint(a, "{s}/model_sub", .{root});
    defer a.free(model_dir);

    for ([_][]const u8{
        "{\"weight_map\":{\"secret\":\"../outside.safetensors\"}}",
        "{\"weight_map\":{\"secret\":\"mtp/../../outside.safetensors\"}}",
        "{\"weight_map\":{\"secret\":\"/etc/passwd\"}}",
        "{\"weight_map\":{\"secret\":\"mtp\\\\weights.safetensors\"}}",
        "{\"weight_map\":{\"secret\":\"mtp/weights\\u0000.safetensors\"}}",
        "{\"weight_map\":{\"secret\":\"mtp//weights.safetensors\"}}",
    }) |bad_index| {
        try tmp.dir.writeFile(io, .{ .sub_path = "model_sub/model.safetensors.index.json", .data = bad_index });
        try expectError(error.InvalidShardName, CheckpointCatalog.open(a, io, model_dir));
        try expectError(error.InvalidShardName, CheckpointCatalog.openWithOptions(a, io, model_dir, .{ .tolerate_bad_index = true }));
    }

    // Clean relative subdir paths remain allowed when !opts.flat_shard_names.
    try tmp.dir.writeFile(io, .{
        .sub_path = "model_sub/model.safetensors.index.json",
        .data = "{\"weight_map\":{\"secret\":\"mtp/weights.safetensors\"}}",
    });
    var ok_cat = try CheckpointCatalog.open(a, io, model_dir);
    defer ok_cat.deinit();
    try testing.expectEqual(@as(usize, 1), ok_cat.shards.len);
    try testing.expectEqualStrings("mtp/weights.safetensors", ok_cat.shards[0].name);
    try testing.expect(ok_cat.get("secret") != null);
}

test "pipeline manifest: plan pack tracks dtype, addPackFromCatalog and scoped addPack match addPack bit-for-bit across subdirs, stray shards, and symlinks" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const writeShard = struct {
        fn w(dir: std.Io.Dir, name: []const u8, payload_len: usize) !void {
            const hdr = "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
            const total = 8 + hdr.len + payload_len;
            const buf = try a.alloc(u8, total);
            defer a.free(buf);
            @memset(buf, 0);
            std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
            @memcpy(buf[8..][0..hdr.len], hdr);
            try dir.writeFile(io, .{ .sub_path = name, .data = buf });
        }
    }.w;
    const packHex = struct {
        fn h(dir: []const u8) ![16]u8 {
            var d: pipeline_manifest.Digest = .{};
            try pipeline_manifest.addPack(&d, a, io, dir);
            return d.hex();
        }
    }.h;

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"dsv41\"}" });
    try writeShard(tmp.dir, "model-01.safetensors", 16);
    try writeShard(tmp.dir, "stray.safetensors", 32);
    try tmp.dir.createDirPath(io, "mtp");
    try writeShard(tmp.dir, "mtp/model.safetensors", 24);
    try tmp.dir.symLink(io, "model-01.safetensors", "link.safetensors", .{});
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"weight_map\":{\"w\":\"model-01.safetensors\"}}",
    });

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    const direct = try packHex(root);

    var cat = try CheckpointCatalog.open(a, io, root);
    defer cat.deinit();
    const original = try pipeline_manifest.planPack(a, io, &cat);
    var changed = cat;
    var entries = [_]@TypeOf(cat.tensors[0]){cat.tensors[0]};
    changed.tensors = &entries;
    try testing.expectEqual(original, try pipeline_manifest.planPack(a, io, &changed));
    entries[0].wire_dtype = .i8;
    try testing.expect(!std.mem.eql(u8, &original, &try pipeline_manifest.planPack(a, io, &changed)));
    var d_cat: pipeline_manifest.Digest = .{};
    try pipeline_manifest.addPackFromCatalog(&d_cat, a, io, &cat);
    try testing.expectEqualSlices(u8, &direct, &d_cat.hex());

    const opens0 = shared().open_count.load(.monotonic);
    const parses0 = shared().shard_parse_count.load(.monotonic);
    const sc = cat.enter();
    defer sc.end();
    const scoped = try packHex(root);
    try testing.expectEqualSlices(u8, &direct, &scoped);
    try testing.expectEqual(opens0, shared().open_count.load(.monotonic));
    try testing.expectEqual(parses0, shared().shard_parse_count.load(.monotonic));
}

test "pipeline manifest: addPackFromCatalog matches packKey bit-for-bit across symlinked shards" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "blobs");
    try tmp.dir.createDirPath(io, "extdir");
    try tmp.dir.createDirPath(io, "snap/sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "snap/config.json", .data = "{\"a\":1}" });
    const hdr = "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
    var st_buf: [8 + hdr.len + 1]u8 = undefined;
    std.mem.writeInt(u64, st_buf[0..8], hdr.len, .little);
    @memcpy(st_buf[8..][0..hdr.len], hdr);
    st_buf[8 + hdr.len] = 0;
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/w1", .data = &st_buf });
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/w2", .data = &st_buf });
    try tmp.dir.writeFile(io, .{ .sub_path = "extdir/ext-1.safetensors", .data = &st_buf });
    try tmp.dir.symLink(io, "../blobs/w1", "snap/model-1.safetensors", .{});
    try tmp.dir.symLink(io, "../../blobs/w2", "snap/sub/sub-1.safetensors", .{});
    try tmp.dir.symLink(io, "../extdir", "snap/linkdir", .{});
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &root_buf);
    var snap_buf: [std.fs.max_path_bytes]u8 = undefined;
    const snap = try std.fmt.bufPrint(&snap_buf, "{s}/snap", .{root_buf[0..n]});

    var d_direct: pipeline_manifest.Digest = .{};
    try pipeline_manifest.addPack(&d_direct, a, io, snap);
    const direct = d_direct.hex();

    var cat = try CheckpointCatalog.open(a, io, snap);
    defer cat.deinit();
    var d_cat: pipeline_manifest.Digest = .{};
    try pipeline_manifest.addPackFromCatalog(&d_cat, a, io, &cat);
    try testing.expectEqualSlices(u8, &direct, &d_cat.hex());
}
