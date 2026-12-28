const std = @import("std");
const store = @import("mistral5_store.zig");
const schema = @import("mistral5_weights.zig");
const types = @import("mistral5_types.zig");
const fixtures = @import("mistral5_fixtures.zig");
const safetensors = @import("../safetensors.zig");
const expert_io = @import("../expert_io_types.zig");
const testing = std.testing;
const Config = @import("mistral5_config.zig").Config;
const ModelConfig = @import("../model.zig").ModelConfig;
const model_weights = @import("../model_weights.zig");
const expectError = @import("../test_expect.zig").expectError;
const Weights = model_weights.Weights;
const ResidentSplit = model_weights.ResidentSplit;
const CheckpointCatalog = @import("../checkpoint_catalog.zig").CheckpointCatalog;
const Allocator = std.mem.Allocator;

fn open(io: std.Io, allocator: Allocator, model_dir: []const u8) !store.Source {
    var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{});
    defer dir.close(io);
    return store.Source.open(io, allocator, dir);
}

/// True when this load streams trunk routed experts from SSD rather than keeping all 512 resident.
pub const isStreamingActive = @import("mistral5_types.zig").isStreamingActive;

fn selected(config: *const ModelConfig, mtp_on: bool) !Config {
    var c = Config.of(config) orelse return error.Mistral5ConfigMissing;
    if (!mtp_on) c.mtp = null;
    return c;
}

pub fn weights(io: std.Io, allocator: Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) !?Weights {
    const shard = try types.ShardInfo.fromModelConfig(config);
    const c = try selected(config, config.stream_mtp_head and !shard.isFollower());
    var src = try open(io, allocator, model_dir);
    defer src.deinit();
    var plan = try store.Plan.initWithShard(&src, &c, load_vision and !shard.isFollower(), isStreamingActive(config), shard);
    return try plan.load(allocator);
}

pub fn residentLoadBytes(io: std.Io, allocator: Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !?u64 {
    const shard = try types.ShardInfo.fromModelConfig(config);
    const c = try selected(config, mtp_on and !shard.isFollower());
    var src = try open(io, allocator, model_dir);
    defer src.deinit();
    const plan = try store.Plan.initWithShard(&src, &c, load_vision and !shard.isFollower(), isStreamingActive(config), shard);
    const draft_bytes: u64 = if (shard.isFollower()) 0 else weight_bill.draftTableBytes(&c);
    var lora_bytes: u64 = config.lora.residentBytes();
    if (lora_bytes == 0 and config.lora.spec.isRequested() and !config.lora.probed and !shard.isFollower()) {
        if (config.lora.spec.dir) |dir| {
            const pr = try @import("mistral5_lora.zig").probeHeader(allocator, io, config, dir);
            lora_bytes = pr.resident_bytes;
        }
    }
    return (try plan.residentBytes()) +| draft_bytes +| lora_bytes;
}

// ── Dynamic Vision Manifest & Unpinned F_NOCACHE Loader ──────────────────────────────────────────

const VisionManifest = struct {
    dir_path: []u8,
    dim: u32,
    shards: []ShardEntry,
    tensors: []TensorRead,

    const ShardEntry = struct {
        name: []u8,
        file_size: u64,
    };

    const TensorRead = struct {
        name: []u8,
        shard_idx: u16,
        file_offset: u64,
        nbytes: usize,
        shape: [4]c_int,
        ndim: u8,
        dtype: api.Dtype,
    };

    fn deinit(self: *VisionManifest, a: Allocator) void {
        a.free(self.dir_path);
        for (self.shards) |s| a.free(s.name);
        a.free(self.shards);
        for (self.tensors) |t| a.free(t.name);
        a.free(self.tensors);
        self.* = undefined;
    }

    fn clone(self: *const VisionManifest, a: Allocator) !VisionManifest {
        const dir_copy = try a.dupe(u8, self.dir_path);
        errdefer a.free(dir_copy);
        const shards = try a.alloc(ShardEntry, self.shards.len);
        var shards_done: usize = 0;
        errdefer {
            for (shards[0..shards_done]) |s| a.free(s.name);
            a.free(shards);
        }
        for (self.shards, shards) |src, *dst| {
            dst.* = .{ .name = try a.dupe(u8, src.name), .file_size = src.file_size };
            shards_done += 1;
        }
        const tensors = try a.alloc(TensorRead, self.tensors.len);
        var tensors_done: usize = 0;
        errdefer {
            for (tensors[0..tensors_done]) |t| a.free(t.name);
            a.free(tensors);
        }
        for (self.tensors, tensors) |src, *dst| {
            dst.* = src;
            dst.name = try a.dupe(u8, src.name);
            tensors_done += 1;
        }
        return .{ .dir_path = dir_copy, .dim = self.dim, .shards = shards, .tensors = tensors };
    }
};

var vision_manifest_mu: std.Io.Mutex = .init;
var vision_manifest_cache: [4]?VisionManifest = @splat(null);
var vision_manifest_next_slot: usize = 0;

fn trimTrailingSlashes(path: []const u8) []const u8 {
    var end = path.len;
    while (end > 1 and path[end - 1] == '/') end -= 1;
    return path[0..end];
}

fn isSafeShardName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".safetensors") and std.mem.indexOfAny(u8, name, "/\\\x00") == null;
}

fn cacheGetVisionManifest(a: Allocator, model_dir: []const u8, dim: u32) !?VisionManifest {
    const key = trimTrailingSlashes(model_dir);
    const io = std.Io.Threaded.global_single_threaded.io();
    vision_manifest_mu.lockUncancelable(io);
    defer vision_manifest_mu.unlock(io);
    for (vision_manifest_cache) |maybe| {
        if (maybe) |m| {
            if (m.dim == dim and std.mem.eql(u8, m.dir_path, key)) {
                return try m.clone(a);
            }
        }
    }
    return null;
}

fn cachePutVisionManifest(src: *const VisionManifest) void {
    const io = std.Io.Threaded.global_single_threaded.io();
    const copy = src.clone(std.heap.c_allocator) catch return;
    vision_manifest_mu.lockUncancelable(io);
    defer vision_manifest_mu.unlock(io);
    for (&vision_manifest_cache) |*slot| {
        if (slot.*) |*m| {
            if (m.dim == copy.dim and std.mem.eql(u8, m.dir_path, copy.dir_path)) {
                m.deinit(std.heap.c_allocator);
                slot.* = copy;
                return;
            }
        }
    }
    for (&vision_manifest_cache) |*slot| {
        if (slot.* == null) {
            slot.* = copy;
            return;
        }
    }
    const idx = vision_manifest_next_slot % vision_manifest_cache.len;
    vision_manifest_next_slot +%= 1;
    if (vision_manifest_cache[idx]) |*old| old.deinit(std.heap.c_allocator);
    vision_manifest_cache[idx] = copy;
}

fn cacheInvalidateVisionManifest(model_dir: []const u8, dim: u32) void {
    const key = trimTrailingSlashes(model_dir);
    const io = std.Io.Threaded.global_single_threaded.io();
    vision_manifest_mu.lockUncancelable(io);
    defer vision_manifest_mu.unlock(io);
    for (&vision_manifest_cache) |*slot| {
        if (slot.*) |*m| {
            if (m.dim == dim and std.mem.eql(u8, m.dir_path, key)) {
                m.deinit(std.heap.c_allocator);
                slot.* = null;
            }
        }
    }
}

fn visionExpectedBytes(shape: []const c_int, elem: usize) !usize {
    var total: usize = elem;
    for (shape) |d| {
        if (d <= 0) return error.InvalidVisionWeight;
        total = std.math.mul(usize, total, @intCast(d)) catch return error.InvalidVisionWeight;
    }
    return total;
}

fn shapeMatchesU64(entry_dims: []const u64, expected: []const c_int) bool {
    if (entry_dims.len != expected.len) return false;
    for (entry_dims, expected) |got, want| {
        if (want <= 0 or got != @as(u64, @intCast(want))) return false;
    }
    return true;
}

fn shapeToArray4(dims: []const c_int) [4]c_int {
    var out: [4]c_int = .{ 0, 0, 0, 0 };
    for (dims, 0..) |d, i| out[i] = d;
    return out;
}

const CatalogVisionBuilder = struct {
    a: Allocator,
    catalog: *const CheckpointCatalog,
    shard_map: std.StringHashMapUnmanaged(u16) = .empty,
    shards: std.ArrayList(VisionManifest.ShardEntry) = .empty,
    tensors: std.ArrayList(VisionManifest.TensorRead) = .empty,

    fn internShard(self: *CatalogVisionBuilder, shard_name: []const u8, file_size: u64) !u16 {
        if (!isSafeShardName(shard_name)) return error.InvalidShardName;
        if (self.shard_map.get(shard_name)) |idx| return idx;
        const idx: u16 = std.math.cast(u16, self.shards.items.len) orelse return error.InvalidVisionWeight;
        const owned = try self.a.dupe(u8, shard_name);
        try self.shards.append(self.a, .{ .name = owned, .file_size = file_size });
        try self.shard_map.put(self.a, owned, idx);
        return idx;
    }

    pub fn get(self: *CatalogVisionBuilder, prefix: []const u8, suffix: []const u8, shape: []const c_int, _: schema.Kind) !api.Arr {
        const name = try std.mem.concat(self.a, u8, &.{ prefix, suffix });
        const e = self.catalog.get(name) orelse return error.MissingVisionWeights;
        const is_linear = shape.len == 2 and @rem(shape[1], 128) == 0;
        const quantized = is_linear and e.wire_dtype == .i8;
        const want_wire: safetensors.WireDtype = if (quantized) .i8 else .bf16;
        const want_bytes = try visionExpectedBytes(shape, if (quantized) 1 else 2);
        if (e.wire_dtype != want_wire or !shapeMatchesU64(e.shapeSlice(), shape) or e.nbytes != want_bytes)
            return error.InvalidVisionWeight;
        const shard = self.catalog.shardOf(e);
        if (shard.file_size > 0 and e.file_offset + e.nbytes > shard.file_size) return error.TruncatedVisionWeight;
        const shard_idx = try self.internShard(shard.name, shard.file_size);
        try self.tensors.append(self.a, .{
            .name = name,
            .shard_idx = shard_idx,
            .file_offset = e.file_offset,
            .nbytes = want_bytes,
            .shape = shapeToArray4(shape),
            .ndim = @intCast(shape.len),
            .dtype = want_wire.toTensor(),
        });
        if (quantized) {
            if (!std.mem.endsWith(u8, name, ".weight")) return error.InvalidVisionWeight;
            const sname = try std.mem.concat(self.a, u8, &.{ name[0 .. name.len - ".weight".len], ".scales" });
            const se = self.catalog.get(sname) orelse return error.MissingVisionWeights;
            const sshape = [_]c_int{ @divExact(shape[1], 128), shape[0] };
            const sbytes = try visionExpectedBytes(&sshape, 2);
            if (se.wire_dtype != .f16 or !shapeMatchesU64(se.shapeSlice(), &sshape) or se.nbytes != sbytes)
                return error.InvalidVisionWeight;
            const sshard = self.catalog.shardOf(se);
            if (sshard.file_size > 0 and se.file_offset + se.nbytes > sshard.file_size) return error.TruncatedVisionWeight;
            const sshard_idx = try self.internShard(sshard.name, sshard.file_size);
            try self.tensors.append(self.a, .{
                .name = sname,
                .shard_idx = sshard_idx,
                .file_offset = se.file_offset,
                .nbytes = sbytes,
                .shape = shapeToArray4(&sshape),
                .ndim = 2,
                .dtype = .float16,
            });
        }
        return api.none;
    }
};

fn buildVisionManifestFromCatalog(a: Allocator, catalog: *const CheckpointCatalog, c: *const Config) !VisionManifest {
    var vc = c.*;
    vc.pack = null;
    var b: CatalogVisionBuilder = .{ .a = a, .catalog = catalog };
    try schema.describeVision(&vc, &b);
    return .{
        .dir_path = try a.dupe(u8, trimTrailingSlashes(catalog.dir_path)),
        .dim = c.dim,
        .shards = try b.shards.toOwnedSlice(a),
        .tensors = try b.tensors.toOwnedSlice(a),
    };
}

const DiskVisionBuilder = struct {
    a: Allocator,
    model_dir: []const u8,
    weight_map: std.json.ObjectMap,
    shard_map: std.StringHashMapUnmanaged(u16) = .empty,
    shards: std.ArrayList(OpenedShard) = .empty,
    tensors: std.ArrayList(VisionManifest.TensorRead) = .empty,

    const OpenedShard = struct {
        name: []u8,
        fd: std.c.fd_t,
        file_size: u64,
        header: safetensors.ParsedHeader,
    };

    fn deinitFds(self: *DiskVisionBuilder) void {
        for (self.shards.items) |s| _ = std.c.close(s.fd);
    }

    fn openShard(self: *DiskVisionBuilder, shard_name: []const u8) !u16 {
        if (!isSafeShardName(shard_name)) return error.InvalidShardName;
        if (self.shard_map.get(shard_name)) |idx| return idx;
        const idx: u16 = std.math.cast(u16, self.shards.items.len) orelse return error.InvalidVisionWeight;
        const path_z = try std.fs.path.joinZ(self.a, &.{ self.model_dir, shard_name });
        const fd = try expert_io.openHinted(path_z, .{ .nocache = true, .readahead_off = false });
        errdefer _ = std.c.close(fd);
        const hdr = try safetensors.readHeaderFd(self.a, fd);
        const owned = try self.a.dupe(u8, shard_name);
        try self.shards.append(self.a, .{
            .name = owned,
            .fd = fd,
            .file_size = hdr.file_size,
            .header = hdr,
        });
        try self.shard_map.put(self.a, owned, idx);
        return idx;
    }

    pub fn get(self: *DiskVisionBuilder, prefix: []const u8, suffix: []const u8, shape: []const c_int, _: schema.Kind) !api.Arr {
        const name = try std.mem.concat(self.a, u8, &.{ prefix, suffix });
        const shard_val = self.weight_map.get(name) orelse return error.MissingVisionWeights;
        if (shard_val != .string) return error.InvalidShardName;
        const shard_idx = try self.openShard(shard_val.string);
        const shard = &self.shards.items[shard_idx];
        const e = shard.header.find(name) orelse return error.MissingVisionWeights;
        const is_linear = shape.len == 2 and @rem(shape[1], 128) == 0;
        const quantized = is_linear and e.wire_dtype == .i8;
        const want_wire: safetensors.WireDtype = if (quantized) .i8 else .bf16;
        const want_bytes = try visionExpectedBytes(shape, if (quantized) 1 else 2);
        if (e.wire_dtype != want_wire or !std.mem.eql(c_int, e.shape, shape) or e.nbytes != want_bytes)
            return error.InvalidVisionWeight;
        const file_off = std.math.add(u64, shard.header.data_start, e.offset) catch return error.TruncatedVisionWeight;
        const file_end = std.math.add(u64, file_off, want_bytes) catch return error.TruncatedVisionWeight;
        if (shard.file_size > 0 and file_end > shard.file_size) return error.TruncatedVisionWeight;
        try self.tensors.append(self.a, .{
            .name = name,
            .shard_idx = shard_idx,
            .file_offset = file_off,
            .nbytes = want_bytes,
            .shape = shapeToArray4(shape),
            .ndim = @intCast(shape.len),
            .dtype = want_wire.toTensor(),
        });
        if (quantized) {
            if (!std.mem.endsWith(u8, name, ".weight")) return error.InvalidVisionWeight;
            const sname = try std.mem.concat(self.a, u8, &.{ name[0 .. name.len - ".weight".len], ".scales" });
            const sval = self.weight_map.get(sname) orelse return error.MissingVisionWeights;
            if (sval != .string) return error.InvalidShardName;
            const sshard_idx = try self.openShard(sval.string);
            const sshard = &self.shards.items[sshard_idx];
            const se = sshard.header.find(sname) orelse return error.MissingVisionWeights;
            const sshape = [_]c_int{ @divExact(shape[1], 128), shape[0] };
            const sbytes = try visionExpectedBytes(&sshape, 2);
            if (se.wire_dtype != .f16 or !std.mem.eql(c_int, se.shape, &sshape) or se.nbytes != sbytes)
                return error.InvalidVisionWeight;
            const sfile_off = std.math.add(u64, sshard.header.data_start, se.offset) catch return error.TruncatedVisionWeight;
            const sfile_end = std.math.add(u64, sfile_off, sbytes) catch return error.TruncatedVisionWeight;
            if (sshard.file_size > 0 and sfile_end > sshard.file_size) return error.TruncatedVisionWeight;
            try self.tensors.append(self.a, .{
                .name = sname,
                .shard_idx = sshard_idx,
                .file_offset = sfile_off,
                .nbytes = sbytes,
                .shape = shapeToArray4(&sshape),
                .ndim = 2,
                .dtype = .float16,
            });
        }
        return api.none;
    }
};

fn loadVisionWithFds(
    allocator: Allocator,
    aa: Allocator,
    tensors: []const VisionManifest.TensorRead,
    fds: []const std.c.fd_t,
) !Weights {
    const slots = try aa.alloc(model_weights.WeightArena.Slot, tensors.len);
    var arena = model_weights.WeightArena.init(allocator);
    defer arena.deinit();
    for (tensors, slots) |t, *slot| {
        slot.* = try arena.reserve(t.nbytes);
    }
    try arena.allocateRegionsUnpinned();
    const ops = try aa.alloc(store.ReadOp, tensors.len);
    for (tensors, slots, ops) |t, slot, *op| {
        op.* = .{
            .fd = fds[t.shard_idx],
            .offset = t.file_offset,
            .dst = arena.sliceBytes(slot, t.nbytes),
        };
    }
    if (ops.len > 0) try store.readBatch(allocator, ops);
    try arena.commitToEngine();
    var out = Weights.init(allocator);
    errdefer out.deinit();
    try out.map.ensureTotalCapacity(@intCast(tensors.len));
    for (tensors, slots) |t, slot| {
        const key = try allocator.dupe(u8, t.name);
        errdefer allocator.free(key);
        const arr = try arena.wrapSlot(slot, t.nbytes, t.shape[0..t.ndim], t.dtype);
        errdefer api.free(arr.array);
        out.map.putAssumeCapacityNoClobber(key, arr.array);
    }
    return out;
}

fn loadVisionFromManifest(allocator: Allocator, aa: Allocator, model_dir: []const u8, m: *const VisionManifest) !Weights {
    const fds = try aa.alloc(std.c.fd_t, m.shards.len);
    var opened: usize = 0;
    defer for (fds[0..opened]) |fd| {
        _ = std.c.close(fd);
    };
    const stat_sizes = try aa.alloc(u64, m.shards.len);
    for (m.shards, 0..) |sh, i| {
        if (!isSafeShardName(sh.name)) return error.InvalidShardName;
        const path_z = try std.fs.path.joinZ(aa, &.{ model_dir, sh.name });
        const fd = try expert_io.openHinted(path_z, .{ .nocache = true, .readahead_off = false });
        fds[i] = fd;
        opened = i + 1;
        var st_buf: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st_buf) != 0 or st_buf.size < 0) return error.TruncatedVisionWeight;
        const sz: u64 = @intCast(st_buf.size);
        if (sh.file_size > 0 and sz != sh.file_size) return error.StaleVisionManifest;
        stat_sizes[i] = sz;
    }
    for (m.tensors) |t| {
        const end = std.math.add(u64, t.file_offset, t.nbytes) catch return error.TruncatedVisionWeight;
        if (end > stat_sizes[t.shard_idx]) return error.TruncatedVisionWeight;
    }
    return loadVisionWithFds(allocator, aa, m.tensors, fds);
}

/// Loads ONLY the Pixtral vision tower weights directly from the 1–3 vision shards using `F_NOCACHE=1`
/// and parallel `IoPool.readBatch` into unpinned `WeightArena` slabs (zero `mlock`, zero 77K index re-parse
/// when cached from `CheckpointCatalog` or a prior attach). Maps `error.MissingWeight` -> `error.MissingVisionWeights`.
pub fn visionWeights(io: std.Io, allocator: Allocator, model_dir: []const u8, config: *const ModelConfig) !Weights {
    return visionWeightsInner(io, allocator, model_dir, config) catch |err| switch (err) {
        error.MissingWeight => return error.MissingVisionWeights,
        else => return err,
    };
}

fn visionWeightsInner(io: std.Io, allocator: Allocator, model_dir: []const u8, config: *const ModelConfig) !Weights {
    const shard = try types.ShardInfo.fromModelConfig(config);
    if (shard.isFollower()) return error.MissingVisionWeights;
    const c = Config.of(config) orelse return error.Mistral5ConfigMissing;
    if (c.vision == null) return error.MissingVisionWeights;
    _ = try types.VisionConfig.init(config.hidden_size, config.rms_norm_eps);

    var tmp = std.heap.ArenaAllocator.init(allocator);
    defer tmp.deinit();
    const aa = tmp.allocator();

    // Fast path: cached `VisionManifest` (populated during load-time `visionAttachBytes` or prior attach).
    if (try cacheGetVisionManifest(aa, model_dir, c.dim)) |cached| {
        if (loadVisionFromManifest(allocator, aa, model_dir, &cached)) |w| {
            return w;
        } else |err| switch (err) {
            error.StaleVisionManifest, error.FileNotFound, error.TruncatedVisionWeight => cacheInvalidateVisionManifest(model_dir, c.dim),
            else => return err,
        }
    }

    // Second path: reuse active TLS `CheckpointCatalog` if open for this `model_dir` (zero index parse).
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        if (cat.tensors.len > 0) {
            const m = try buildVisionManifestFromCatalog(aa, cat, &c);
            cachePutVisionManifest(&m);
            return loadVisionFromManifest(allocator, aa, model_dir, &m);
        }
    }

    // Cold fallback: parse index once, open ONLY vision shards with F_NOCACHE=1, cache manifest, and read.
    var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, store.index_name, aa, .limited(64 << 20));
    const root = try std.json.parseFromSliceLeaky(std.json.Value, aa, raw, .{});
    if (root != .object) return error.InvalidSafetensorsIndex;
    const wm = root.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
    if (wm != .object) return error.InvalidSafetensorsIndex;

    var vc = c;
    vc.pack = null;
    var db: DiskVisionBuilder = .{ .a = aa, .model_dir = model_dir, .weight_map = wm.object };
    defer db.deinitFds();
    try schema.describeVision(&vc, &db);

    const shard_entries = try aa.alloc(VisionManifest.ShardEntry, db.shards.items.len);
    const fds = try aa.alloc(std.c.fd_t, db.shards.items.len);
    for (db.shards.items, shard_entries, fds) |sh, *dst, *fd_dst| {
        dst.* = .{ .name = sh.name, .file_size = sh.file_size };
        fd_dst.* = sh.fd;
    }
    const m = VisionManifest{
        .dir_path = try aa.dupe(u8, trimTrailingSlashes(model_dir)),
        .dim = c.dim,
        .shards = shard_entries,
        .tensors = db.tensors.items,
    };
    cachePutVisionManifest(&m);
    return loadVisionWithFds(allocator, aa, m.tensors, fds);
}

const VisionSizeCollector = struct {
    sizes: [600]u64 = undefined,
    len: usize = 0,

    pub fn get(self: *VisionSizeCollector, _: []const u8, _: []const u8, shape: []const c_int, kind: schema.Kind) !api.Arr {
        if (self.len >= self.sizes.len) return error.OutOfMemory;
        self.sizes[self.len] = try store.outputBytes(shape, kind);
        self.len += 1;
        return api.none;
    }
};

/// Zero-I/O exact peak attach bytes `B_attach` (`WeightArena.plannedMappedBytes`) for Pixtral vision weights
/// from the open `CheckpointCatalog` (`~1.70–1.72 GB` FAST8 or `~3.34–3.39 GB` BF16; `0` on TP follower rank;
/// `null` when vision weights are absent). Opportunistically snapshots `VisionManifest` when `catalog` holds
/// parsed shard headers so subsequent dynamic attaches perform 0 index parses and 0 header reads.
pub fn visionAttachBytes(catalog: *const CheckpointCatalog, config: *const ModelConfig, vision_bf16: bool) ?u64 {
    _ = vision_bf16;
    if (!catalog.hasWeight("vision_encoder.patch_conv.weight")) return null;
    const c = Config.of(config) orelse return null;
    if (c.vision == null) return null;
    const shard = types.ShardInfo.fromModelConfig(config) catch return null;
    if (shard.isFollower()) return 0;

    if (catalog.dir_path.len > 0 and catalog.tensors.len > 0) {
        var tmp = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer tmp.deinit();
        if (buildVisionManifestFromCatalog(tmp.allocator(), catalog, &c)) |m| {
            cachePutVisionManifest(&m);
            var sizes_buf: [600]u64 = undefined;
            if (m.tensors.len <= sizes_buf.len) {
                for (m.tensors, sizes_buf[0..m.tensors.len]) |t, *dst| dst.* = t.nbytes;
                return model_weights.WeightArena.plannedMappedBytes(sizes_buf[0..m.tensors.len]);
            }
        } else |_| {}
    }

    const is_fast8: bool = if (catalog.get("vision_encoder.transformer.layers.0.attention.wq.weight")) |e|
        e.wire_dtype == .i8
    else if (catalog.hasWeight("vision_encoder.transformer.layers.0.attention.wq.scales"))
        true
    else if (c.pack) |meta|
        meta.vision_codec == .fast8
    else
        false;

    var vc = c;
    var pk = vc.pack orelse @import("mistral5_config.zig").PackConfig{};
    pk.vision_codec = if (is_fast8) .fast8 else .bf16;
    vc.pack = pk;
    var col: VisionSizeCollector = .{};
    schema.describeVision(&vc, &col) catch return null;
    return model_weights.WeightArena.plannedMappedBytes(col.sizes[0..col.len]);
}

const weight_bill = @import("mistral5_bill.zig");

const api = @import("../tensor/api.zig");
const es_store = @import("../expert_store_types.zig");

// The schema selects dense banks only when the reader omits pair1Sizes.
const RawArenaBill = struct {
    bill: *ArenaBill,

    pub fn get(self: *RawArenaBill, p: []const u8, suffix: []const u8, shape: []const c_int, kind: schema.Kind) !api.Arr {
        return self.bill.get(p, suffix, shape, kind);
    }

    pub const conv = ArenaBill.conv;
    pub const fusedFast6G1 = ArenaBill.fusedFast6G1;
};

const ArenaBill = struct {
    a: Allocator,
    catalog: *const CheckpointCatalog,
    config: *const Config,
    full: std.ArrayList(u64) = .empty,
    partial: std.ArrayList(u64) = .empty,
    trunk_end: ?[2]usize = null,

    fn append(self: *ArenaBill, size: u64, routed: bool) !void {
        try self.full.append(self.a, size);
        if (!routed) try self.partial.append(self.a, size);
    }

    pub fn get(self: *ArenaBill, p: []const u8, suffix: []const u8, shape: []const c_int, kind: schema.Kind) !api.Arr {
        if (self.trunk_end == null and (std.mem.startsWith(u8, p, "mtp_") or std.mem.startsWith(u8, suffix, "mtp_")))
            self.trunk_end = self.lengths();
        try self.append(try store.outputBytes(shape, kind), kind == .experts and std.mem.startsWith(u8, p, "layers."));
        return api.none;
    }

    pub fn conv(self: anytype, p: []const u8, rows: [3]c_int, k: c_int) !api.Arr {
        return self.get(p, "attention.conv", &.{ try schema.convRows(rows), k }, .bf16);
    }

    pub fn fusedFast6G1(self: anytype, p: []const u8, name: []const u8, _: []const []const u8, rows: []const c_int, k: c_int) !schema.DenseLin {
        const total = try schema.projectionRows(rows);
        _ = try self.get(p, name, &.{ total, schema.fast6Words(k) }, .i32);
        _ = try self.get(p, name, &.{ 1, total }, .f32);
        return .{ .mode = .fast6_g1, .weight = api.none };
    }

    // The schema calls this hook for every packed bank, including hybrid layers.
    pub fn pair1Sizes(self: *ArenaBill, p: []const u8, experts: u32) !void {
        return self.pair1SizesRange(p, experts, 0, experts);
    }

    pub fn pair1SizesRange(self: *ArenaBill, p: []const u8, experts: u32, e_lo: usize, e_hi: usize) !void {
        const routed = std.mem.startsWith(u8, p, "layers.");
        const range: ?es_store.TpExpertRange = if (routed and (e_lo > 0 or e_hi < experts))
            .{ .lo = @intCast(e_lo), .hi = @intCast(e_hi), .total = @intCast(experts) }
        else
            null;
        var buf: [192]u8 = undefined;
        if (weight_bill.isPair1(self.config)) {
            const key = try std.fmt.bufPrint(&buf, "{s}experts.pair1_meta", .{p});
            if (self.catalog.get(key)) |meta| {
                const layer = try es_store.pair1LayerRange(self.catalog, meta, experts, range);
                for (layer.sizes) |size| try self.append(size, routed);
                return;
            }
            if (!self.config.hybridProbe()) return error.MissingWeight;
        }
        const key = try std.fmt.bufPrint(&buf, "{s}experts.expert_h", .{p});
        const heights = self.catalog.get(key) orelse return error.MissingWeight;
        const full_e: u64 = experts;
        if (heights.nbytes != 4 * full_e) return error.InvalidWeightShape;
        const e: u64 = if (range) |r| @as(u64, r.hi - r.lo) else full_e;
        const prefix = key[0 .. key.len - "expert_h".len];
        const Projection = struct {
            weights: u64 = 0,
            raw: u64 = 0,
            bases: u64 = 0,
            codes: u64 = 0,
            escapes: u64 = 0,
        };
        var projections = [2]Projection{ .{}, .{} };
        for (self.catalog.shardTensors(heights.shard_idx)) |*part| {
            const name = part.name;
            if (!std.mem.startsWith(u8, name, prefix) or self.catalog.get(name) != part) continue;
            if (range) |r| {
                const rest = name[prefix.len..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
                const id = std.fmt.parseInt(u16, rest[0..dot], 10) catch continue;
                if (id < r.lo or id >= r.hi) continue;
            }
            const proj = &projections[@intFromBool(std.mem.indexOf(u8, name, ".w2.") != null)];
            if (std.mem.endsWith(u8, name, ".weight")) {
                const neutral: u64 = if (part.nbytes == 0) self.config.moe.latent_dim else 0;
                proj.weights +|= part.nbytes +| neutral * 16;
                proj.raw +|= neutral;
            } else if (std.mem.endsWith(u8, name, ".weight_scale")) {
                proj.raw +|= part.nbytes;
            } else if (std.mem.endsWith(u8, name, ".row_base")) {
                proj.bases +|= part.nbytes;
            } else if (std.mem.endsWith(u8, name, ".codes")) {
                proj.codes +|= part.nbytes;
            } else if (std.mem.endsWith(u8, name, ".esc_val")) {
                proj.escapes +|= part.nbytes;
            }
        }

        // Match planBankRange and Projection.finish order. Empty streams bind one element.
        try self.append(4 * e, routed);
        for (projections) |proj| {
            const vector = 4 * e;
            const escapes = @max(1, proj.escapes);
            const sizes = [_]u64{
                proj.weights,
                vector, // weight offsets
                vector, // scale offsets
                e, // scale modes
                vector, // LUTs
                vector, // row offsets
                vector + 4, // escape offsets with sentinel
                @max(1, proj.raw),
                @max(1, proj.bases),
                @max(1, proj.codes),
                4 *| escapes,
                escapes,
            };
            for (sizes) |size| try self.append(size, routed);
        }
    }

    fn lengths(self: *const ArenaBill) [2]usize {
        return .{ self.partial.items.len, self.full.items.len };
    }

    fn describe(self: *ArenaBill, reader: anytype, streamed: bool, vision: bool, shard: types.ShardInfo) !ResidentSplit {
        _ = try schema.describeWithShard(self.a, self.config, reader, false, shard);
        const end = self.lengths();
        if (vision and !shard.isFollower() and self.catalog.hasWeight("vision_encoder.patch_conv.weight")) try schema.describeVision(self.config, reader);
        return self.split(streamed, end);
    }

    fn split(self: *const ArenaBill, streamed: bool, end: [2]usize) ResidentSplit {
        const mapped = model_weights.WeightArena.plannedMappedBytes;
        const i = @intFromBool(!streamed);
        const sizes = if (streamed) self.partial.items else self.full.items;
        const trunk = mapped(sizes[0..(self.trunk_end orelse end)[i]]);
        const text = mapped(sizes[0..end[i]]);
        const total = mapped(sizes);
        const exp_text = mapped(self.full.items[0..end[1]]) -| text;
        const exp_vision = mapped(self.full.items) -| total;
        return .{
            .trunk = trunk,
            .mtp = text - trunk +| weight_bill.draftTableBytes(self.config),
            .vision = total - text,
            .resident_experts = if (streamed and exp_text > 0 and (total == text or exp_vision > 0)) .{
                .text = exp_text,
                .vision = exp_vision,
            } else null,
        };
    }
};

/// Pure header-only `(trunk, mtp, vision)` resident weight split over `catalog` for `memory-bill` and streaming plans.
pub fn catalogResidentSplit(
    allocator: Allocator,
    catalog: *const CheckpointCatalog,
    config: *const ModelConfig,
    streamed: bool,
    want_vision: bool,
    mtp_on: bool,
    _: bool,
) !?ResidentSplit {
    var c = Config.of(config) orelse return null;
    const shard = try types.ShardInfo.fromModelConfig(config);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    if (!mtp_on or shard.isFollower() or !catalog.hasWeight("mtp_linear.weight")) c.mtp = null;
    var bill = ArenaBill{ .a = a, .catalog = catalog, .config = &c };
    if (c.pack == null) {
        var raw = RawArenaBill{ .bill = &bill };
        return try bill.describe(&raw, streamed, want_vision, shard);
    }
    return try bill.describe(&bill, streamed and !c.hybridProbe(), want_vision, shard);
}

pub fn streamedSplit(io: std.Io, allocator: Allocator, model_dir: []const u8, config: *const ModelConfig) !?ResidentSplit {
    const mtp = config.stream_mtp_head;
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return catalogResidentSplit(allocator, cat, config, true, true, mtp, true);
    }
    var cat = try CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .tolerate_bad_index = true });
    defer cat.deinit();
    return catalogResidentSplit(allocator, &cat, config, true, true, mtp, true);
}

const ManifestCollector = struct {
    arena: Allocator,
    keys: std.StringHashMapUnmanaged(void) = .empty,
    qscales: usize = 0,
    experts: usize = 0,
    vision: usize = 0,

    pub fn get(self: *ManifestCollector, prefix: []const u8, suffix: []const u8, shape: []const c_int, kind: schema.Kind) !@import("../tensor/api.zig").Arr {
        if (kind == .experts) {
            const count: usize = @intCast(shape[0]);
            const tail = suffix["experts.".len..];
            for (0..count) |id| {
                const name = try std.fmt.allocPrint(self.arena, "{s}experts.{d}.{s}", .{ prefix, id, tail });
                const gop = try self.keys.getOrPut(self.arena, name);
                if (gop.found_existing) return error.DuplicateWeight;
                self.experts += 1;
            }
            return @import("../tensor/api.zig").none;
        }
        const name = try std.mem.concat(self.arena, u8, &.{ prefix, suffix });
        const gop = try self.keys.getOrPut(self.arena, name);
        if (gop.found_existing) return error.DuplicateWeight;
        if (kind == .scale) self.qscales += 1;
        if (store.isVisionKey(name)) self.vision += 1;
        return @import("../tensor/api.zig").none;
    }
};

fn collectManifest(a: Allocator, c: *const Config, with_vision: bool) !ManifestCollector {
    var col = ManifestCollector{ .arena = a };
    var mw = try schema.describe(a, c, &col, with_vision);
    mw.deinit(a);
    if (with_vision) try schema.describeVision(c, &col);
    return col;
}

fn verifyRealIndexIfPresent(a: Allocator, dir_path: []const u8, c: *const Config, expected_total: usize) !void {
    const io = testing.io;
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch |err| switch (err) {
        error.FileNotFound, error.AccessDenied => return,
        else => return err,
    };
    defer dir.close(io);
    var tmp = std.heap.ArenaAllocator.init(a);
    defer tmp.deinit();
    const aa = tmp.allocator();
    const raw = dir.readFileAlloc(io, store.index_name, aa, .limited(64 << 20)) catch |err| switch (err) {
        error.FileNotFound, error.AccessDenied => return,
        else => return err,
    };
    const root = try std.json.parseFromSliceLeaky(std.json.Value, aa, raw, .{});
    const map = root.object.get("weight_map").?.object;
    const col = try collectManifest(aa, c, true);
    try testing.expectEqual(expected_total, map.count());
    try testing.expectEqual(expected_total, col.keys.count());
    for (map.keys()) |key| {
        try testing.expect(col.keys.contains(key));
    }
}

test "mistral5 consolidated shards stack MXFP4 by numeric expert id" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    const index =
        \\{"weight_map":{"layers.5.experts.1.w1.weight":"a.safetensors","layers.5.experts.0.w1.weight":"b.safetensors","pre_mm_projector_norm.weight":"a.safetensors"}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = store.index_name, .data = index });
    const a =
        \\{"layers.5.experts.1.w1.weight":{"dtype":"U8","shape":[1,2],"data_offsets":[0,2]},"pre_mm_projector_norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}
    ;
    const b =
        \\{"layers.5.experts.0.w1.weight":{"dtype":"U8","shape":[1,2],"data_offsets":[0,2]}}
    ;
    inline for (.{ a, b }, .{ "a.safetensors", "b.safetensors" }, .{ "\x80\x7f\x00\x00", "\xab\xcd" }) |header, name, data| {
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, header.len, .little);
        try tmp.dir.writeFile(io, .{ .sub_path = name, .data = &(len ++ header.* ++ data.*) });
    }
    var src = try store.Source.open(io, testing.allocator, tmp.dir);
    defer src.deinit();
    try testing.expect(src.has_vision);
    try testing.expect(src.entries.contains("pre_mm_projector_norm.weight"));
    var dst: [4]u8 = undefined;
    var ops: [2]store.ReadOp = undefined;
    try expectError(error.InvalidWeightShape, src.stack("layers.5.", "w1.weight", &.{ 2, 2, 1 }));
    try expectError(error.MissingWeight, src.stack("layers.5.", "w1.weight", &.{ 3, 1, 2 }));
    const parts = try src.stack("layers.5.", "w1.weight", &.{ 2, 1, 2 });
    store.enqueue(parts, &dst, &ops);
    try store.readBatch(testing.allocator, &ops);
    try testing.expectEqualSlices(u8, &.{ 0xab, 0xcd, 0x80, 0x7f }, &dst);
}

test "mistral5 Nano-95B and Flash-422B manifests match exact tensor counts and checkpoint indices" {
    var tmp = std.heap.ArenaAllocator.init(testing.allocator);
    defer tmp.deinit();
    const aa = tmp.allocator();

    const nano = try Config.parseParamsJson(aa, fixtures.config);
    const nano_col = try collectManifest(aa, &nano, true);
    try testing.expectEqual(60861, nano_col.keys.count());
    try testing.expectEqual(112, nano_col.qscales);
    try testing.expectEqual(276, nano_col.vision);
    try testing.expect(nano_col.keys.contains("mtp_layers.0.shortcut_moe_pre_norm.weight"));
    try testing.expect(nano_col.keys.contains("mtp_linear.qscale_weight"));

    const nano_text = try collectManifest(aa, &nano, false);
    try testing.expectEqual(60585, nano_text.keys.count());
    try testing.expectEqual(0, nano_text.vision);

    const flash = try Config.parseParamsJson(aa, fixtures.flash_config);
    const flash_col = try collectManifest(aa, &flash, true);
    try testing.expectEqual(77432, flash_col.keys.count());
    try testing.expectEqual(0, flash_col.qscales);
    try testing.expectEqual(276, flash_col.vision);
    try testing.expect(!flash_col.keys.contains("mtp_layers.0.shortcut_moe_pre_norm.weight"));
    try testing.expect(!flash_col.keys.contains("mtp_linear.qscale_weight"));
    try testing.expect(flash_col.keys.contains("layers.5.shortcut_moe_pre_norm.weight"));

    const flash_text = try collectManifest(aa, &flash, false);
    try testing.expectEqual(77156, flash_text.keys.count());
    try testing.expectEqual(0, flash_text.vision);

    if (std.c.getenv("SUSHI_MISTRAL5_NANO_REF_DIR")) |p| {
        try verifyRealIndexIfPresent(testing.allocator, std.mem.span(p), &nano, 60861);
    }
    if (std.c.getenv("SUSHI_MISTRAL5_FLASH_REF_DIR")) |p| {
        try verifyRealIndexIfPresent(testing.allocator, std.mem.span(p), &flash, 77432);
    }
}

test "mistral5_stream: cache bias resolves presets and raw router units" {
    var c = ModelConfig{ .model_type = "mistral5" };
    c.overrides.expert_cache_bias = .{ .preset = .medium };
    try std.testing.expect(c.effectiveExpertCacheBias() > 0);
    c.overrides.expert_cache_bias = .{ .raw = 0.375 };
    try std.testing.expectEqual(@as(f32, 0.375), c.effectiveExpertCacheBias());
}

// Emit a real safetensors shard + index from the schema itself.
pub const TestWriter = struct {
    aa: Allocator,
    scale: []const u8 = "F32",
    hdr: std.ArrayList(u8) = .empty,
    idx: std.ArrayList(u8) = .empty,
    offset: usize = 0,
    first: bool = true,
    live: std.ArrayList([2]usize) = .empty,
    frame: std.ArrayList(usize) = .empty,
    scales: std.ArrayList([2]usize) = .empty,
    readout: usize = 0,
    conv: [3]usize = undefined,

    meta_offsets: std.ArrayList(usize) = .empty,
    pair1_meta: []const u32 = &.{},
    extra_group: bool = false,

    pub fn pair1Meta(self: *TestWriter, prefix: []const u8) !schema.Pair1Meta {
        const stride = self.pair1_meta.len / 2;
        try self.meta_offsets.append(self.aa, self.offset);
        try self.emit(try std.mem.concat(self.aa, u8, &.{ prefix, "experts.pair1_meta" }), &.{ 2, @intCast(stride) }, "U32", 4);
        return .{ .words = self.pair1_meta, .stride = stride };
    }

    pub fn makeShard(w: *TestWriter, dir: std.Io.Dir, cfg: *const Config, vision: bool) ![]u8 {
        const aa = w.aa;
        try w.hdr.append(aa, '{');
        try w.idx.appendSlice(aa, "{\"weight_map\":{");
        var dummy = try schema.describe(aa, cfg, w, vision);
        dummy.deinit(aa);
        if (vision) try schema.describeVision(cfg, w);
        if (w.extra_group) try w.emit("layers.0.experts.g2.w1.suh", &.{ 1, 128 }, "F16", 2);
        try w.hdr.append(aa, '}');
        try w.idx.appendSlice(aa, "}}");
        try dir.writeFile(testing.io, .{ .sub_path = store.index_name, .data = w.idx.items });
        const shard = try aa.alloc(u8, 8 + w.hdr.items.len + w.offset);
        std.mem.writeInt(u64, shard[0..8], w.hdr.items.len, .little);
        @memcpy(shard[8..][0..w.hdr.items.len], w.hdr.items);
        const payload = shard[8 + w.hdr.items.len ..];
        @memset(payload, 0);
        if (w.pair1_meta.len != 0) {
            for (payload, 8 + w.hdr.items.len..) |*byte, offset| byte.* = @truncate(offset / 256);
        }
        const meta_bytes = std.mem.sliceAsBytes(w.pair1_meta);
        for (w.meta_offsets.items) |offset| @memcpy(payload[offset..][0..meta_bytes.len], meta_bytes);
        // Unit block scales: a zero scale is refused wherever it is applied.
        for (w.scales.items) |span| {
            const bytes = payload[span[0]..span[1]];
            if (std.mem.eql(u8, w.scale, "F32")) {
                for (std.mem.bytesAsSlice(f32, bytes)) |*v| v.* = 1;
            } else @memset(bytes, 127);
        }
        return shard;
    }

    fn emit(self: *@This(), name: []const u8, shape: []const c_int, wire: []const u8, elem: usize) !void {
        var nbytes: usize = elem;
        for (shape) |d| nbytes *= @intCast(d);
        if (!self.first) {
            try self.hdr.append(self.aa, ',');
            try self.idx.append(self.aa, ',');
        }
        self.first = false;
        try self.idx.print(self.aa, "\"{s}\":\"s.safetensors\"", .{name});
        try self.hdr.print(self.aa, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ name, wire });
        for (shape, 0..) |d, i| {
            if (i > 0) try self.hdr.append(self.aa, ',');
            try self.hdr.print(self.aa, "{d}", .{d});
        }
        try self.hdr.print(self.aa, "],\"data_offsets\":[{d},{d}]}}", .{ self.offset, self.offset + nbytes });
        self.offset += nbytes;
    }

    pub fn get(self: *@This(), prefix: []const u8, suffix: []const u8, shape: []const c_int, kind: schema.Kind) !@import("../tensor/api.zig").Arr {
        if (kind == .experts) {
            const cnt: usize = @intCast(shape[0]);
            const tail = suffix["experts.".len..];
            for (0..cnt) |id| {
                const name = try std.fmt.allocPrint(self.aa, "{s}experts.{d}.{s}", .{ prefix, id, tail });
                if (id == 1 and std.mem.eql(u8, tail, "w1.weight_scale")) try self.frame.append(self.aa, self.offset);
                if (id == 1) try self.live.append(self.aa, .{ self.offset, self.offset + @as(usize, @intCast(shape[1] * shape[2])) });
                try self.emit(name, shape[1..], "U8", 1);
            }
            return @import("../tensor/api.zig").none;
        }
        const name = try std.mem.concat(self.aa, u8, &.{ prefix, suffix });
        if (std.mem.eql(u8, name, "wide_residual_readout.read_logit")) self.readout = self.offset;
        for (schema.convNames, 0..) |key, i| {
            if (std.mem.eql(u8, suffix, key)) self.conv[i] = self.offset;
        }
        const wire: []const u8 = switch (kind) {
            .bf16, .widen, .fp8 => "BF16",
            .f32 => "F32",
            .i32 => "I32",
            .u16 => "U16",
            .f16 => "F16",
            .scale => self.scale,
            else => unreachable,
        };
        const elem: usize = switch (kind) {
            .bf16, .widen, .fp8 => 2,
            .f32, .i32 => 4,
            .u16, .f16 => 2,
            .scale => if (std.mem.eql(u8, self.scale, "F32")) 4 else 1,
            else => unreachable,
        };
        const start = self.offset;
        try self.emit(name, shape, wire, elem);
        if (kind == .scale) try self.scales.append(self.aa, .{ start, self.offset });
        return @import("../tensor/api.zig").none;
    }
};

test "mistral5 model_discovery parseStubMeta counts hybrid blocks" {
    const parseStubMeta = @import("../model_discovery.zig").parseStubMeta;
    const a = testing.allocator;
    const nano = parseStubMeta(a, fixtures.config, false);
    const flash = parseStubMeta(a, fixtures.flash_config, false);
    try testing.expectEqual(@as(u32, 40), nano.num_hidden_layers);
    try testing.expectEqual(@as(u32, 52), flash.num_hidden_layers);
}

fn tinyPair1(a: Allocator, temp: Allocator) !Config {
    const meta =
        \\{"sushi_mistral5_pack":{"format":"mistral5_stq_v1","pack_version":1,"expert_format":"pair1","embedding_codec":"fast6_g1","output_codec":"fast6_g1"},
    ;
    var c = try Config.parseParamsJson(a, meta ++ fixtures.config[1..]);
    try testing.expect(c.pack.?.output_codec == .fast6_g1 and c.pack.?.embedding_codec == .fast6_g1);
    const layout = try @import("mistral5_config.zig").parseHybridPattern(temp, "ME");
    c.n_blocks = 1;
    c.n_sublayers = 2;
    c.layers_buf[0] = layout.layers[0];
    @memcpy(c.sublayer_buf[0..2], layout.sublayer_to_block);
    c.dim = 128;
    c.vocab_size = 1024;
    c.moe.num_experts = 10;
    c.moe.expert_hidden_dim = 256;
    c.moe.latent_dim = 128;
    c.gdp.n_qk_heads = 2;
    c.gdp.n_v_heads = 2;
    c.n_heads = 2;
    return c;
}

test "mistral5 PAIR1 consolidated index discovery" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "params.json", .data = fixtures.config });
    try tmp.dir.writeFile(io, .{ .sub_path = store.index_name, .data =
        \\{"weight_map":{"layers.6.experts.pair1_meta":"s.safetensors","layers.6.experts.g0.w1.trellis_pm":"s.safetensors"}}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "s.safetensors", .data = "" });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try tmp.dir.realPath(io, &path)];
    const discover = @import("../model_discovery.zig").streamingIndexComplete;
    try testing.expectEqual(.pair1_w12, discover(io, testing.allocator, dir));
    try tmp.dir.deleteFile(io, "s.safetensors");
    try testing.expect(discover(io, testing.allocator, dir) == null);
}

test "mistral5 PAIR1 undeclared group fails resident and streamed plans" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const c = try tinyPair1(a, arena.allocator());
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var writer = TestWriter{ .aa = arena.allocator(), .pair1_meta = &.{ 4, 128, 32, 6, 256, 44 }, .extra_group = true };
    const shard = try writer.makeShard(tmp.dir, &c, false);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "s.safetensors", .data = shard });
    var src = try store.Source.open(testing.io, a, tmp.dir);
    defer src.deinit();
    for ([_]bool{ false, true }) |skip|
        try testing.expectError(error.UnknownWeight, store.Plan.initWithOptions(&src, &c, false, skip));
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try tmp.dir.realPath(testing.io, &path)];
    try testing.expectError(error.UnknownWeight, @import("mistral5_stream.zig").testPair1Slots(&src, dir, c.moe, 0));
    var cat = try CheckpointCatalog.open(a, testing.io, dir);
    defer cat.deinit();
    try testing.expectError(error.UnknownWeight, @import("../expert_plan_types.zig").expertBillFromCatalog(a, &cat, .{
        .layers = 1,
        .experts = 10,
        .hidden = 128,
        .intermediate = 256,
    }, .pair1_w12));
}

test "mistral5 PAIR1 catalog charges resident groups and FAST6 vocabulary tables" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const c = try tinyPair1(a, arena.allocator());
    for ([_][]const u32{ &.{ 4, 128, 32, 6, 256, 44 }, &.{ 4, 128, 40, 24, 6, 256, 36, 28 } }) |words| {
        const legacy = words.len == 6;
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var writer = TestWriter{ .aa = arena.allocator(), .pair1_meta = words };
        const shard = try writer.makeShard(tmp.dir, &c, false);
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "s.safetensors", .data = shard });
        var src = try store.Source.open(testing.io, a, tmp.dir);
        defer src.deinit();
        const plan = try store.Plan.init(&src, &c, false);
        var path: [std.fs.max_path_bytes]u8 = undefined;
        var cat = try CheckpointCatalog.open(a, testing.io, path[0..try tmp.dir.realPath(testing.io, &path)]);
        defer cat.deinit();
        var config = ModelConfig{ .model_type = "mistral5" };
        Config.set(&config, c);
        const split = (try catalogResidentSplit(a, &cat, &config, false, false, true, false)).?;
        const poolBytes = @import("../tensor/pool_class.zig").poolBytes;
        const coarse = poolBytes(1024 * 128 / 8) + poolBytes(1024 * 2);
        try testing.expect(split.mtp > coarse);
        try testing.expectEqual(try plan.residentBytes() + coarse, split.trunk + split.mtp);
        const dir = path[0..try tmp.dir.realPath(testing.io, &path)];
        try testing.expectEqual(try plan.residentBytes() + coarse, (try residentLoadBytes(testing.io, a, dir, &config, false, true)).?);
        const partial = (try catalogResidentSplit(a, &cat, &config, true, false, true, false)).?;
        try testing.expect(partial.trunk < split.trunk);

        const streaming_plan = try store.Plan.initWithOptions(&src, &c, false, true);
        for (streaming_plan.outputs.items) |out| try testing.expect(!store.isTrunkExpertKey(out.name));
        const es = @import("../expert_store_types.zig");
        const layout_kind = try es.streamingLayoutOfCatalogRange(&cat, config.model_type, 1, 0, null);
        try testing.expectEqual(es.Layout.pair1_w12, layout_kind);
        const bill = try @import("../expert_plan_types.zig").expertBillFromCatalog(a, &cat, .{
            .layers = 1,
            .experts = 10,
            .hidden = 128,
            .intermediate = 256,
        }, layout_kind);
        try testing.expectEqual(try streaming_plan.residentBytes() + coarse, partial.trunk + partial.mtp);
        const budget = @import("../billing/budget.zig");
        var cfg = config;
        cfg.num_hidden_layers = c.n_blocks;
        cfg.num_experts = c.moe.num_experts;
        cfg.num_experts_per_tok = c.moe.top_k;
        cfg.expert_hidden = c.moe.latent_dim;
        cfg.moe_intermediate_size = c.moe.expert_hidden_dim;
        cfg.stream_mtp_head = true;
        const pack = budget.packFromGeometry(&.{ .layout = layout_kind, .raw_split = partial, .bill = bill }, &cfg, 0);
        const full_bytes = try plan.residentBytes() + coarse;
        const full = try budget.planFromPack(&pack, full_bytes, false);
        try testing.expect(full.cache.resident);
        try testing.expectEqual(full_bytes, full.split.trunk + full.split.mtp + full.cache.cache_bytes);
        const slab = bill.shape.pair1_slabs.?.bytesFor(2, 10);
        const cached = try budget.planFromPack(&pack, try streaming_plan.residentBytes() + coarse + slab, false);
        try testing.expect(!cached.cache.resident);
        try testing.expectEqual(2, cached.cache.slots_per_layer);
        try testing.expectEqual(slab, cached.cache.cache_bytes);
        try @import("mistral5_stream.zig").testPair1Slots(&src, dir, c.moe, slab);
        try testing.expectEqual(0, (try catalogResidentSplit(a, &cat, &config, false, false, false, false)).?.mtp);
        try testing.expectEqualSlices(c_int, &.{ 6, 8, 8, 2, if (legacy) 44 else 36 }, src.entries.get("layers.0.experts.g1.w1.trellis_pm").?.entry.shape);
        try testing.expectEqualSlices(c_int, &.{ 6, 4, 16, 2, if (legacy) 44 else 28 }, src.entries.get("mtp_layers.0.experts.g1.w2.trellis_pm").?.entry.shape);
        const up = cat.get("layers.0.experts.g0.w1.trellis_pm").?;
        const down = cat.get("layers.0.experts.g0.w2.trellis_pm").?;
        try testing.expectEqual(@as(u64, if (legacy) 32 else 40) * 4 * 128 * 128 / 128, weight_bill.heldTensorBytes(&cat, up, &c));
        try testing.expectEqual(@as(u64, if (legacy) 32 else 24) * 4 * 128 * 128 / 128, weight_bill.heldTensorBytes(&cat, down, &c));
        try testing.expectEqualSlices(c_int, &.{ 1024, schema.fast6Words(128) }, src.entries.get("tok_embeddings.weight").?.entry.shape);
        try testing.expectEqualSlices(c_int, &.{ 1, 1024 }, src.entries.get("output.scales").?.entry.shape);
    }
    for ([_][]const u32{ &.{ 4, 128, 25, 24, 6, 256, 36, 28 }, &.{ 4, 128, 40, 25, 6, 256, 36, 28 } }) |bad| {
        var writer = TestWriter{ .aa = arena.allocator(), .pair1_meta = bad };
        try expectError(error.InvalidWeightShape, schema.describe(arena.allocator(), &c, &writer, false));
    }
    try expectError(error.InvalidWeightShape, schema.Pair1Meta.length(&.{ 2, 5 }));
}

test "mistral5 PAIR1 draft head codec selection" {
    const draft = @import("mistral5_shortlist.zig");
    try testing.expect(draft.supportsCoarse(.fast6_g1, 131072, 5632));
    try testing.expect(draft.supportsCoarse(.fast8, 4096, 128));
    try testing.expectEqual(draft.bf16Coarse(), draft.supportsCoarse(.bf16, 4096, 128));
    try testing.expect(!draft.supportsCoarse(.mxfp8, 4096, 128));
    try testing.expect(!draft.supportsCoarse(.fast6_g1, 512, 128));
    try testing.expect(!draft.supportsCoarse(.fast6_g1, 4096, 129));
}

test "mistral5 calibration resumes binary rows and preserves prompt windows" {
    const capture = @import("mistral5_calib_capture.zig");
    try capture.testCaptureLayout();
    try capture.testDisabledRows();
    try capture.testPromptWindows();
}

test "mistral5 PAIR1 streams trunk and keeps hybrid probes resident" {
    const a = testing.allocator;
    const meta =
        \\{"sushi_mistral5_pack":{"format":"mistral5_stq_v1","pack_version":1,"expert_format":"pair1"},
    ;
    var config = try @import("../model_parse.zig").parseConfigFromJson(a, meta ++ fixtures.config[1..]);
    defer config.deinit(a);
    const bf16 = try std.mem.replaceOwned(u8, a, meta ++ fixtures.config[1..], "\"experts_fake_quant\": \"mxfp4\"", "\"experts_fake_quant\": null");
    defer a.free(bf16);
    var from_bf16 = try @import("../model_parse.zig").parseConfigFromJson(a, bf16);
    defer from_bf16.deinit(a);
    try testing.expect(from_bf16.supportsExpertStreaming());
    try testing.expect(config.supportsExpertStreaming() and config.expertStreamingRequired());
    Config.ofMut(&config).?.pack.?.hybrid_probe = true;
    const budget = @import("../billing/budget.zig");
    for ([_]u32{ 0, 640 }) |limit| {
        const checked = try budget.resolveBudgetChecked(&config, limit, 0, null, null);
        try testing.expect(!checked.streamed);
    }
    try testing.expect(!config.expertStreamingRequired());
    Config.ofMut(&config).?.pack.?.hybrid_probe = false;
    Config.ofMut(&config).?.pack.?.expert_format = .mxfp4;
    try testing.expect(config.supportsExpertStreaming() and config.expertStreamingRequired());
}

test "mistral5 PAIR1 group plan validates both matrices and rejects invalid metadata" {
    try schema.testPair1GroupPlan();
}

test "M5 PAIR1 shared windows recover adjacent and NAX pairs across tile wrap" {
    try @import("mistral5_pair1_moe.zig").testPairWindows();
}

test "M5 PAIR1 lane funnels match the canonical tile across all supported rates" {
    try @import("mistral5_pair1_moe.zig").testPairDecode();
}

test "mistral5 Flash non-NAX parity checks execute under test-host" {
    try @import("mistral5_pair1_moe.zig").testFlashNonNaxPair1();
    try @import("mistral5_lossless_kernels.zig").testFlashNonNaxRaggedTiles();
    try @import("mistral5_moe.zig").testFlashNonNaxMoeShapes();
    try @import("mistral5_model.zig").testFlashFast8HeadWarmWidth();
}

test "mistral5 calibration separates Flash trunk and MTP Fisher rows" {
    try @import("mistral5_calib_capture.zig").testFlashCapture();
}

test "mistral5 PAIR1 multi-wave sentinels and mixed catalog refusal" {
    try @import("../expert_store_types.zig").testPair1Markers();
    try @import("mistral5_stream.zig").testPair1Waves();
}

test "mistral5 PAIR1 Nano and Flash stock RAM tiers choose partial or resident experts" {
    const budget = @import("../billing/budget.zig");
    const es = @import("../expert_store_types.zig");
    const status = @import("../status.zig");
    const old = status.shared().total_mem_override;
    defer status.shared().total_mem_override = old;
    const gib: u64 = 1 << 30;
    const meta =
        \\{"sushi_mistral5_pack":{"format":"mistral5_stq_v1","pack_version":1,"expert_format":"pair1"},
    ;
    inline for (.{ fixtures.config, fixtures.flash_config }, 0..) |json, model_idx| {
        const flash = model_idx == 1;
        var mc = try @import("../model_parse.zig").parseConfigFromJson(testing.allocator, meta ++ json[1..]);
        defer mc.deinit(testing.allocator);
        try testing.expect(@import("../arch/config.zig").streamedMtpHead(&mc, .pair1_w12));
        mc.stream_mtp_head = true;
        var cat = CheckpointCatalog{ .arena = .init(testing.allocator), .dir_path = "", .has_index = true };
        defer cat.deinit();
        const a = cat.arena.allocator();
        const geom = mc.expertGeometry();
        const layers = es.moeLayerCount(geom);
        try testing.expectEqual(if (flash) 36 else 28, layers);
        const entries = try a.alloc(@import("../checkpoint_catalog.zig").TensorEntry, layers * 7);
        cat.tensors = entries;
        var pos: usize = 0;
        for (Config.ofPtr(&mc).?.layerSlice()) |spec| {
            if (spec.ffn != .moe) continue;
            const l: u64 = geom.hidden;
            const h: u64 = geom.intermediate;
            const trellis = l * h * (if (flash) @as(u64, 38) else 32) / 128;
            for ([_][]const u8{ "pair1_meta", "g0.w1.trellis_pm", "g0.w1.suh", "g0.w1.svh", "g0.w2.trellis_pm", "g0.w2.suh", "g0.w2.svh" }, [_]u64{ 0, trellis, l * 2, h * 2, trellis, h * 2, l * 2 }) |field, bytes| {
                const name = try std.fmt.allocPrint(a, "layers.{d}.experts.{s}", .{ spec.mixer_sublayer, field });
                try cat.weight_map.put(a, name, "s");
                try cat.by_name.put(a, name, @intCast(pos));
                entries[pos] = .{ .name = name, .shard_idx = 0, .wire_dtype = .u32, .dtype = undefined, .rel_offset = 0, .file_offset = 0, .nbytes = if (bytes == 0) 16 else bytes * 512, .ndim = 2 };
                entries[pos].shape[0] = if (bytes == 0) 1 else 512;
                entries[pos].shape[1] = if (bytes == 0) 4 else bytes / 4;
                pos += 1;
            }
        }
        const layout = try es.streamingLayoutOfCatalogRange(&cat, mc.model_type, geom.layers, geom.first_moe_layer, geom.last_moe_layer_excl);
        try testing.expectEqual(es.Layout.pair1_w12, layout);
        const bill = try @import("../expert_plan_types.zig").expertBillFromCatalog(a, &cat, geom, layout);
        const g = budget.StreamingGeometry{
            .layout = layout,
            .raw_split = .{ .trunk = if (flash) 11 * gib else 4 * gib, .mtp = if (flash) 6 * gib else 2 * gib, .vision = 0 },
            .bill = bill,
        };
        for (if (flash) [_]u64{ 96, 128, 256 } else [_]u64{ 32, 36, 48 }, 0..) |ram, i| {
            status.shared().total_mem_override = ram * gib;
            const tier = budget.ramDefaultTierFor(&mc) orelse return error.MissingRamTier;
            const choice = budget.ramDefaultBudget(tier, g.raw_split.trunk + g.raw_split.mtp + bill.shape.all_bytes, 2 * gib, .{
                .ceiling = ram * gib * 3 / 4,
                .ceiling_name = "working set",
                .margin = gib,
                .user_wire = 0,
                .user_wire_name = "",
                .user_wire_margin = 0,
            }, .{ .need_at = undefined });
            const plan = try budget.planFromGeometry(&g, &mc, choice.bytes, false, 0, false);
            try testing.expectEqual(i == 2, plan.cache.resident);
            try testing.expectEqual(plan.cache.slots_per_layer, plan.resolved.ledger.?.slots_per_layer);
            if (i == 2) {
                try testing.expectEqual(512, plan.cache.slots_per_layer);
            } else {
                try testing.expect(plan.cache.slots_per_layer >= 2 and plan.cache.slots_per_layer < 512);
                try testing.expectEqual(bill.shape.pair1_slabs.?.bytesFor(plan.cache.slots_per_layer, 512), plan.cache.cache_bytes);
            }
        }
    }
}

test "mistral5 catalogResidentSplit matches WeightArena plannedMappedBytes on raw and lossless MXFP4" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var c = try tinyPair1(a, arena.allocator());
    c.pack = null;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var writer = TestWriter{ .aa = arena.allocator() };
    const shard = try writer.makeShard(tmp.dir, &c, false);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "s.safetensors", .data = shard });
    var src = try store.Source.open(testing.io, a, tmp.dir);
    defer src.deinit();
    var path: [std.fs.max_path_bytes]u8 = undefined;
    var cat = try CheckpointCatalog.open(a, testing.io, path[0..try tmp.dir.realPath(testing.io, &path)]);
    defer cat.deinit();
    var config = ModelConfig{ .model_type = "mistral5" };
    Config.set(&config, c);
    const plan = try store.Plan.init(&src, &c, false);
    const full = try plan.residentBytes() + weight_bill.draftTableBytes(&c);
    const split = (try catalogResidentSplit(a, &cat, &config, false, false, true, false)).?;
    try testing.expectEqual(full, split.trunk + split.mtp);
    const partial = (try catalogResidentSplit(a, &cat, &config, true, false, true, false)).?;
    const streamed = try store.Plan.initWithOptions(&src, &c, false, true);
    try testing.expectEqual(try streamed.residentBytes() + weight_bill.draftTableBytes(&c), partial.trunk + partial.mtp);
    try testing.expectEqual(full, partial.trunk + partial.mtp + partial.resident_experts.?.text);

    // A zero-height expert expands to 32 neutral rows in each projection.
    c.pack = .{ .expert_format = .mxfp4 };
    c.mtp = null;
    c.moe.num_experts = 1;
    c.moe.latent_dim = 32;
    const prefix = "layers.0.experts.";
    var lossless = CheckpointCatalog{
        .arena = .init(a),
        .dir_path = "",
        .shards = &.{.{ .name = "bank", .file_size = 4, .data_start = 0, .meta = &.{}, .tensor_count = 3 }},
        .tensors = &.{
            .{ .name = prefix ++ "0.w1.weight", .ndim = 2, .shape = .{ 0, 16, 0, 0, 0, 0, 0, 0 }, .shard_idx = 0, .nbytes = 0, .wire_dtype = .u8, .dtype = .uint8, .file_offset = 0, .rel_offset = 0 },
            .{ .name = prefix ++ "0.w2.weight", .ndim = 2, .shape = .{ 32, 0, 0, 0, 0, 0, 0, 0 }, .shard_idx = 0, .nbytes = 0, .wire_dtype = .u8, .dtype = .uint8, .file_offset = 0, .rel_offset = 0 },
            .{ .name = prefix ++ "expert_h", .shard_idx = 0, .nbytes = 4, .wire_dtype = .u32, .dtype = .uint32, .file_offset = 0, .rel_offset = 0 },
        },
    };
    defer lossless.arena.deinit();
    for (lossless.tensors, 0..) |entry, i| try lossless.by_name.put(lossless.arena.allocator(), entry.name, @intCast(i));
    const shape = es_store.StoreShape{ .all_bytes = es_store.mxfp4RaggedResidentBytes(&lossless, lossless.get(prefix ++ "expert_h").?) };
    var bill = ArenaBill{ .a = arena.allocator(), .catalog = &lossless, .config = &c };
    try bill.append(8192, false);
    try bill.pair1Sizes("layers.0.", 1);
    const projection = [_]u64{ 512, 4, 4, 1, 4, 4, 8, 32, 1, 1, 4, 1 };
    try testing.expectEqualSlices(u64, &([_]u64{ 8192, 4 } ++ projection ++ projection), bill.full.items);
    const slack = bill.split(true, bill.lengths());
    try testing.expectEqual(16384, slack.trunk);
    try testing.expect(slack.resident_experts == null);
    try testing.expectEqual(shape.all_bytes, slack.expertCharge(false, shape.all_bytes));

    // The payload fits in 4 KiB, but its 25 independently aligned outputs do not.
    try testing.expect(shape.all_bytes > 0 and shape.all_bytes < 4096);
    try bill.append(4096, false);
    bill.trunk_end = bill.lengths();
    try bill.append(16384, false);
    const end = bill.lengths();
    try bill.append(2, false);
    const ragged = bill.split(true, end);
    try testing.expectEqual(16384, ragged.trunk);
    try testing.expectEqual(16384, ragged.mtp);
    try testing.expectEqual(0, ragged.vision);
    try testing.expectEqual(16384, ragged.resident_experts.?.text);
    try testing.expectEqual(16384, ragged.resident_experts.?.vision);
}
