//! Hy4.1-Flash's own load (the `load` slot of `arch.zig`): the release's tensors read by name, as stored, each placed by
//! the census (`hy4_census.roleOf`). A streamed load leaves the routed banks to the expert stream; the vision tower
//! loads when asked; the DFly2.1 stages wait for their drafter. A name the census does not know refuses the load.
const std = @import("std");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const log = @import("../log.zig");
const census = @import("hy4_census.zig");
const hy4_tp = @import("hy4_tp.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const catalog_loader = @import("../arch/catalog_loader.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const ModelConfig = model.ModelConfig;

const BankPart = enum { trellis, scale };

/// An STQ bank the model decodes once at load and drops (`hy4_weights.denseOf`): absorbed MLA's `kv_b`, which the forward
/// slices by head (the embedding stays a bank, read by 128-id block). Null for every other tensor.
pub fn decodedAtLoad(key: []const u8) ?BankPart {
    const base = for ([_][]const u8{ ".trellis", ".suh", ".svh" }) |suffix| {
        if (std.mem.endsWith(u8, key, suffix)) break key[0 .. key.len - suffix.len];
    } else return null;
    if (!std.mem.endsWith(u8, base, ".self_attn.kv_b_proj")) return null;
    return if (std.mem.endsWith(u8, key, ".trellis")) .trellis else .scale;
}

pub fn entryHeldBytes(entry: *const catalog_mod.TensorEntry) !u64 {
    if (decodedAtLoad(entry.name)) |part| {
        if (part == .trellis) {
            if (entry.ndim != 3) return error.InvalidSafetensorsHeader;
            if (entry.shape[0] == 0 or entry.shape[1] == 0 or entry.shape[2] == 0) return error.InvalidSafetensorsHeader;
            const in = std.math.mul(u64, 16, entry.shape[0]) catch return error.InvalidSafetensorsHeader;
            const out = std.math.mul(u64, 16, entry.shape[1]) catch return error.InvalidSafetensorsHeader;
            const elems = std.math.mul(u64, in, out) catch return error.InvalidSafetensorsHeader;
            return std.math.mul(u64, elems, 2) catch return error.InvalidSafetensorsHeader;
        }
        return 0;
    }
    return entry.nbytes;
}

pub fn isFollowerConfig(config: *const ModelConfig) bool {
    const rs = hy4_tp.resolvedRankSizeOrSingle(config);
    return rs.size > 1 and rs.rank > 0;
}

/// Whether `key` is a TP-sharded tensor whose per-rank resident footprint scales by `1 / tp_size`.
pub fn isTpShardedKey(c: *const @import("hy4_config.zig").Config, key: []const u8) bool {
    const entry = census.roleOf(c, key) catch return false;
    return switch (entry.role) {
        .routed_experts, .dense_ffn, .shared_experts => true,
        .attention => std.mem.indexOf(u8, key, ".self_attn.q_b_proj.") != null or
            std.mem.indexOf(u8, key, ".self_attn.kv_b_proj.") != null or
            std.mem.indexOf(u8, key, ".self_attn.linear_gate.") != null or
            std.mem.indexOf(u8, key, ".self_attn.o_proj.") != null or
            std.mem.endsWith(u8, key, ".self_attn.learnable_sink_param"),
        else => false,
    };
}

/// Whether `key` is kept on this TP rank's load: skips `lm_head`, `dfly2`, and `vision` on TP followers
/// (`head_locality = .rank0_local`, `drafter_locality = .rank0_local`).
pub fn keptForConfig(config: *const ModelConfig, load_vision: bool, mtp: bool, key: []const u8) !bool {
    const c = @import("hy4_config.zig").ofPtr(config) orelse return error.InvalidModelConfig;
    if (std.mem.startsWith(u8, key, @import("sushi_trellis").group_layout.pad_prefix)) return false;
    const role = (try census.roleOf(c, key)).role;
    if (isFollowerConfig(config)) {
        return switch (role) {
            .engram_table, .lm_head, .dfly2, .vision => false,
            .routed_experts => !config.expert_streaming,
            else => true,
        };
    }
    return Loader.keptWith(c, config.expert_streaming, load_vision and config.has_vision, mtp, key);
}

/// Matches DFly2.1 gate/up STQ bank leaves stacked into owned `MappedRegion`s during `Drafter.init`
/// (`hy4_weights.fuseStqPair`) so their source shards load unpinned and unmap on `trunk_stq.drop`.
fn isFusedDflyStqKey(name: []const u8, rows_max: c_int) bool {
    if (!std.mem.startsWith(u8, name, "model.dfly_layers.")) return false;
    const is_stq_leaf = std.mem.endsWith(u8, name, ".trellis") or
        std.mem.endsWith(u8, name, ".suh") or
        std.mem.endsWith(u8, name, ".svh");
    if (!is_stq_leaf) return false;
    const body = name["model.dfly_layers.".len..];
    if (std.mem.startsWith(u8, body, "logit_correction.gate_proj.") or
        std.mem.startsWith(u8, body, "logit_correction.up_proj."))
    {
        return rows_max >= @as(c_int, @intCast(@import("hy4_config.zig").max_concurrent_slots));
    }
    const dot = std.mem.indexOfScalar(u8, body, '.') orelse return false;
    if (dot == 0) return false;
    for (body[0..dot]) |ch| if (ch < '0' or ch > '9') return false;
    const after = body[dot + 1 ..];
    if (std.mem.startsWith(u8, after, "mlp.gate_proj.") or
        std.mem.startsWith(u8, after, "mlp.up_proj."))
    {
        return rows_max >= 64;
    }
    return false;
}

const CatalogSpec = struct {
    pub const OwnConfig = @import("hy4_config.zig").Config;
    pub const log_name = "hy_v4_flash";
    pub const load_tag = "hy4";
    pub const UnknownErr = error.Hy4TensorUnknown;
    pub const index_head_markers: []const []const u8 = &.{"\"model.dfly_layers.0."};

    pub fn ownConfig(config: *const ModelConfig) ?*const OwnConfig {
        return @import("hy4_config.zig").ofPtr(config);
    }

    pub fn hasMtpConfig(c: *const OwnConfig) bool {
        return c.dfly.layers > 0;
    }

    pub fn drafterOn(config: *const ModelConfig) bool {
        return @import("arch.zig").drafterOn(config);
    }

    pub fn bucketOf(c: *const OwnConfig, key: []const u8) !catalog_loader.Bucket {
        return switch ((try census.roleOf(c, key)).role) {
            .engram_table => .skip,
            .routed_experts => .routed_expert,
            .vision => .vision,
            .dfly2 => .mtp,
            else => .trunk,
        };
    }

    pub fn isTransientEntry(entry: *const catalog_mod.TensorEntry, config: *const ModelConfig) bool {
        if (decodedAtLoad(entry.name) != null) return true;
        if (!config.expert_streaming and std.mem.indexOf(u8, entry.name, ".mlp.switch_mlp.") != null) return true;
        if (!@import("../tensor/api.zig").noGpuBackend()) {
            const rows_max = @import("sushi_trellis").project_rows.rowsMax(.{ .exact = true, .wide = true });
            if (isFusedDflyStqKey(entry.name, rows_max)) return true;
        }
        if (hy4_tp.resolvedRankSizeOrSingle(config).size > 1) {
            if (ownConfig(config)) |c| {
                if (isTpShardedKey(c, entry.name)) return true;
            }
        }
        return false;
    }

    pub const entryHeldBytes = @import("hy4_load.zig").entryHeldBytes;

    pub fn shipsHeadFromCatalog(catalog: *const CheckpointCatalog) bool {
        return catalog.hasPrefix("model.dfly_layers.0.");
    }

    pub fn embedCacheBytes(config: *const ModelConfig, embed_bank: bool) u64 {
        if (!embed_bank or !@import("../tensor/api.zig").noGpuBackend()) return 0;
        const stq = @import("hy4_forward_call.zig").stq;
        return stq.EmbedGather.cacheBytes(@import("hy4_config.zig").ofPtr(config).?.dim, stq.EmbedGather.block_cache_bytes);
    }
};

const Loader = catalog_loader.CatalogLoader(CatalogSpec);

pub const kept = Loader.kept;
pub const keptWith = Loader.keptWith;

fn scanTpSplit(
    catalog: *const CheckpointCatalog,
    config: *const ModelConfig,
    streamed: bool,
    want_vision: bool,
    want_mtp: bool,
    log_unknown: bool,
) !Loader.SplitResult {
    const c = CatalogSpec.ownConfig(config) orelse return error.InvalidModelConfig;
    const rs = try hy4_tp.resolvedRankSize(config);
    const tp_size: u64 = @max(1, rs.size);
    const follower = rs.size > 1 and rs.rank > 0;
    const pad_prefix = @import("sushi_trellis").group_layout.pad_prefix;
    var trunk_bytes: u64 = 0;
    var mtp_bytes: u64 = 0;
    var vision_bytes: u64 = 0;
    var embed_bank = false;
    var unknown: usize = 0;
    var matched_shards: usize = 0;
    for (catalog.shards, 0..) |shard, si| {
        if (!catalog.uses_index and (!std.mem.startsWith(u8, shard.name, "model") or !std.mem.endsWith(u8, shard.name, ".safetensors")))
            continue;
        matched_shards += 1;
        for (catalog.shardTensors(@intCast(si))) |*entry| {
            if (catalog.get(entry.name) != entry) continue;
            const key = entry.name;
            if (std.mem.startsWith(u8, key, pad_prefix)) continue;
            const role = (census.roleOf(c, key) catch |err| {
                if (!log_unknown) return err;
                log.err(CatalogSpec.log_name ++ ": the pack holds {s}, a tensor the release does not ship\n", .{key});
                unknown += 1;
                continue;
            }).role;
            if (follower and (role == .lm_head or role == .dfly2 or role == .vision)) continue;
            const dst: ?*u64 = switch (role) {
                .engram_table => null,
                .routed_experts => if (!streamed) &trunk_bytes else null,
                .vision => if (want_vision) &vision_bytes else null,
                .dfly2 => if (want_mtp) &mtp_bytes else null,
                else => &trunk_bytes,
            };
            const out = dst orelse continue;
            if (std.mem.eql(u8, key, "model.embed_tokens.trellis")) embed_bank = true;
            var held = try entryHeldBytes(entry);
            if (tp_size > 1 and isTpShardedKey(c, key)) held = (held + tp_size - 1) / tp_size;
            out.* +|= held;
        }
    }
    if (matched_shards == 0) return error.NoWeightFiles;
    if (unknown > 0) return CatalogSpec.UnknownErr;
    return .{
        .split = .{ .trunk = trunk_bytes, .mtp = mtp_bytes, .vision = vision_bytes },
        .embed_bank = embed_bank,
    };
}

pub fn catalogResidentSplit(
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    config: *const ModelConfig,
    streamed: bool,
    want_vision: bool,
    mtp_on: bool,
    log_unknown: bool,
) !?model_weights.ResidentSplit {
    if ((try hy4_tp.resolvedRankSize(config)).size <= 1) {
        return Loader.catalogResidentSplit(allocator, catalog, config, streamed, want_vision, mtp_on, log_unknown);
    }
    const c = CatalogSpec.ownConfig(config) orelse return error.InvalidModelConfig;
    const res = try scanTpSplit(catalog, config, streamed, want_vision, mtp_on and CatalogSpec.hasMtpConfig(c), false);
    var split = res.split;
    split.trunk +|= CatalogSpec.embedCacheBytes(config, res.embed_bank);
    return split;
}

pub fn streamedSplitFromCatalog(catalog: *const CheckpointCatalog, config: *const ModelConfig) !model_weights.ResidentSplit {
    if ((try hy4_tp.resolvedRankSize(config)).size <= 1) return Loader.streamedSplitFromCatalog(catalog, config);
    const c = CatalogSpec.ownConfig(config) orelse return error.InvalidModelConfig;
    const res = try scanTpSplit(catalog, config, true, config.has_vision, CatalogSpec.hasMtpConfig(c), true);
    return .{
        .trunk = res.split.trunk +| CatalogSpec.embedCacheBytes(config, res.embed_bank),
        .mtp = res.split.mtp,
        .vision = res.split.vision,
    };
}

pub fn streamedSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig) !model_weights.ResidentSplit {
    return catalog_loader.withCatalog(io, allocator, model_dir, config, streamedSplitFromCatalog);
}

pub fn residentLoadBytesFromCatalog(catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !u64 {
    if ((try hy4_tp.resolvedRankSize(config)).size <= 1) return Loader.residentLoadBytesFromCatalog(catalog, config, load_vision, mtp_on);
    const c = CatalogSpec.ownConfig(config) orelse return error.InvalidModelConfig;
    const res = try scanTpSplit(
        catalog,
        config,
        config.expert_streaming,
        load_vision and config.has_vision,
        mtp_on and CatalogSpec.hasMtpConfig(c),
        true,
    );
    return res.split.trunk +| res.split.mtp +| res.split.vision +| CatalogSpec.embedCacheBytes(config, res.embed_bank);
}

pub fn residentLoadBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !?u64 {
    const Ctx = struct { config: *const ModelConfig, load_vision: bool, mtp_on: bool };
    return try catalog_loader.withCatalog(io, allocator, model_dir, Ctx{ .config = config, .load_vision = load_vision, .mtp_on = mtp_on }, struct {
        fn run(cat: *const CheckpointCatalog, ctx: Ctx) !u64 {
            return residentLoadBytesFromCatalog(cat, ctx.config, ctx.load_vision, ctx.mtp_on);
        }
    }.run);
}

pub const shipsHeadFromCatalog = Loader.shipsHeadFromCatalog;
pub const shipsHead = Loader.shipsHead;

pub fn weightsFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool) !model_weights.Weights {
    if (!isFollowerConfig(config)) {
        return @import("../arch/cooler_kit.zig").CatalogWeights(CatalogSpec).weightsFromCatalog(allocator, catalog, config, load_vision);
    }
    const weights_where = @import("../weights_where.zig");
    const Keep = struct {
        config: *const ModelConfig,
        unknown: usize = 0,
    };
    const helpers = struct {
        fn keeps(key: []const u8, k: *Keep) bool {
            return keptForConfig(k.config, false, false, key) catch {
                log.err(CatalogSpec.log_name ++ ": the pack holds {s}, a tensor the release does not ship\n", .{key});
                k.unknown += 1;
                return false;
            };
        }
        fn isTransient(entry: *const catalog_mod.TensorEntry, k: *Keep) bool {
            return CatalogSpec.isTransientEntry(entry, k.config);
        }
    };
    var k: Keep = .{ .config = config };
    var w = try weights_where.loadWhereFromCatalogWithTransient(CatalogSpec.load_tag, allocator, catalog, &k, helpers.keeps, helpers.isTransient);
    errdefer w.deinit();
    if (k.unknown > 0) return CatalogSpec.UnknownErr;
    return w;
}

pub fn weights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) !?model_weights.Weights {
    const Ctx = struct { allocator: std.mem.Allocator, config: *const ModelConfig, load_vision: bool };
    return try catalog_loader.withCatalog(io, allocator, model_dir, Ctx{
        .allocator = allocator,
        .config = config,
        .load_vision = load_vision,
    }, struct {
        fn run(cat: *const CheckpointCatalog, ctx: Ctx) !model_weights.Weights {
            return weightsFromCatalog(ctx.allocator, cat, ctx.config, ctx.load_vision);
        }
    }.run);
}

pub const canonical_vision_weight = "vit.embeddings.patch_embedding.weight";

fn isVisionPrefix(key: []const u8, _: void) bool {
    return std.mem.startsWith(u8, key, "vit.");
}

/// Zero-I/O check against the open `CheckpointCatalog` for whether the pack ships Hy4.1 vision weights.
pub fn hasVisionWeights(catalog: *const CheckpointCatalog, config: *const ModelConfig) bool {
    const c = @import("hy4_config.zig").ofPtr(config) orelse return false;
    if (c.vision == null) return false;
    return catalog.get(canonical_vision_weight) != null;
}

/// Zero-I/O exact peak attach bytes `B_attach` for Hy4.1 dynamic vision mode (`~530 MB` FAST8 or `~933 MB` BF16
/// summed directly from the pack's `vit.*` catalog entries), or `null` when vision weights are absent.
pub fn visionAttachBytes(catalog: *const CheckpointCatalog, config: *const ModelConfig, _: bool) ?u64 {
    const c = @import("hy4_config.zig").ofPtr(config) orelse return null;
    if (c.vision == null) return null;
    if (!hasVisionWeights(catalog, config)) return null;
    var total: u64 = 0;
    for (catalog.shards, 0..) |shard, si| {
        if (!catalog.uses_index and (!std.mem.startsWith(u8, shard.name, "model") or !std.mem.endsWith(u8, shard.name, ".safetensors")))
            continue;
        for (catalog.shardTensors(@intCast(si))) |*entry| {
            if (catalog.get(entry.name) != entry) continue;
            if (!std.mem.startsWith(u8, entry.name, "vit.")) continue;
            const role = census.roleOf(c, entry.name) catch continue;
            if (role.role == .vision) total +|= entry.nbytes;
        }
    }
    return if (total > 0) total else null;
}

/// Returns the thread-local active `CheckpointCatalog` for `config` (zero disk I/O), or null when none is open.
pub fn activeCatalogFor(config: *const ModelConfig) ?*const CheckpointCatalog {
    if (config.expert_source_dir) |dir| {
        if (CheckpointCatalog.currentFor(dir)) |cat| return cat;
    }
    if (catalog_mod.active_catalog_tls.get().*) |raw| {
        return @ptrCast(@alignCast(raw));
    }
    return null;
}

/// Loads ONLY Hy4.1 vision tower & merger (`vit.*`) tensors from `catalog` into unpinned
/// `WeightArena.allocateRegionsUnpinned()` slabs (and unpinned dedicated regions for large tensors),
/// with zero `mlock(2)` calls and zero `scheduleAsyncPin()`, so `deinit_tower` returns 100% of pages immediately.
pub fn loadVisionWeightsUnpinnedFromCatalog(
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    config: *const ModelConfig,
) !model_weights.Weights {
    const c = @import("hy4_config.zig").ofPtr(config) orelse return error.MissingVisionWeights;
    if (c.vision == null) return error.MissingVisionWeights;
    if (!hasVisionWeights(catalog, config)) return error.MissingVisionWeights;

    const expert_io = @import("../expert_io_types.zig");
    const mlx = @import("../tensor.zig");
    const load_clock = @import("../load_clock.zig");

    var w = model_weights.Weights.init(allocator);
    errdefer w.deinit();

    const Pending = struct {
        fd_idx: u32,
        entry: catalog_mod.TensorEntry,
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

    var unknown: usize = 0;
    for (catalog.shards, 0..) |shard, si| {
        if (!catalog.uses_index and (!std.mem.startsWith(u8, shard.name, "model") or !std.mem.endsWith(u8, shard.name, ".safetensors")))
            continue;
        const tensors = catalog.shardTensors(@intCast(si));
        var fd_idx: ?u32 = null;
        for (tensors) |*orig_entry| {
            if (catalog.get(orig_entry.name) != orig_entry) continue;
            if (!std.mem.startsWith(u8, orig_entry.name, "vit.")) continue;
            const role = census.roleOf(c, orig_entry.name) catch {
                log.err("hy_v4_flash: the pack holds {s}, a tensor the release does not ship\n", .{orig_entry.name});
                unknown += 1;
                continue;
            };
            if (role.role != .vision) continue;
            if (fd_idx == null) {
                const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ catalog.dir_path, shard.name }, 0);
                defer allocator.free(path);
                const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = false });
                errdefer _ = std.c.close(fd);
                const next_idx: u32 = @intCast(open_fds.items.len);
                try open_fds.append(allocator, fd);
                fd_idx = next_idx;
            }
            try pending.append(allocator, .{ .fd_idx = fd_idx.?, .entry = orig_entry.* });
        }
    }
    if (unknown > 0) return error.Hy4TensorUnknown;
    if (pending.items.len == 0) return error.MissingVisionWeights;

    std.mem.sortUnstable(Pending, pending.items, {}, struct {
        fn lt(_: void, a: Pending, b: Pending) bool {
            if (a.fd_idx != b.fd_idx) return a.fd_idx < b.fd_idx;
            if (a.entry.file_offset != b.entry.file_offset) return a.entry.file_offset < b.entry.file_offset;
            return std.mem.lessThan(u8, a.entry.name, b.entry.name);
        }
    }.lt);

    // Dynamic attach runs after model load (when `mlx.engine.ownWeights()` is false and D97 has closed
    // Cooler's buffer pool with `.refuse`): always pack all non-empty tensors into unpinned `WeightArena`
    // slabs (or dedicated unpinned regions) so zero tensors fall through to pool-allocated `wrapSmallHostBytes`.
    const own = true;
    const floor = model_weights.importFloor(own);
    var arena = model_weights.WeightArena.init(allocator);
    defer arena.deinit();

    var total_bytes: u64 = 0;
    for (pending.items) |*p| {
        const nbytes: usize = @intCast(p.entry.nbytes);
        if (nbytes == 0 or nbytes < floor) {
            p.host = try allocator.alloc(u8, @max(nbytes, 1));
        } else if (own and model_weights.WeightArena.packsSize(nbytes)) {
            p.slot = try arena.reserve(nbytes);
        } else {
            p.region = try model_weights.ownedRegionUnpinned(nbytes);
        }
        total_bytes += nbytes;
    }

    try arena.allocateRegionsUnpinned();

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
        try reads.append(allocator, .{ .fd = open_fds.items[p.fd_idx], .offset = p.entry.file_offset, .dst = dst });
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
        if (read.bytes.len >= model.shared().import_min_bytes and read.mapped == null) {
            log.err("[hy4-mem] {s}: MLX refused the no-copy import of its {d} bytes\n", .{ p.entry.name, read.bytes.len });
            return error.OwnedImportCopied;
        }
        const owned = try allocator.dupe(u8, p.entry.name);
        var key_owned = true;
        defer if (key_owned) allocator.free(owned);
        const gop = try w.map.getOrPut(owned);
        if (gop.found_existing) return error.DuplicateTensor;
        gop.value_ptr.* = value;
        value_owned = false;
        key_owned = false;
    }

    log.info("[hy4-vision] attached {d} unpinned vision tensors ({d} MB) from {d} shards\n", .{ w.count(), total_bytes >> 20, open_fds.items.len });
    return w;
}

/// Loads ONLY Hy4.1 `vit.*` vision shards from `model_dir` into unpinned `WeightArena` slabs.
/// Uses the active `CheckpointCatalog` if open, otherwise opens only the vision shard(s) via `openSelected`.
pub fn loadVisionWeightsUnpinned(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    config: *const ModelConfig,
) !model_weights.Weights {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return loadVisionWeightsUnpinnedFromCatalog(allocator, cat, config);
    }
    var cat = try CheckpointCatalog.openSelected(allocator, io, model_dir, {}, isVisionPrefix);
    defer cat.deinit();
    return loadVisionWeightsUnpinnedFromCatalog(allocator, &cat, config);
}

fn putDryVisionTensor(
    allocator: std.mem.Allocator,
    w: *model_weights.Weights,
    catalog: ?*const CheckpointCatalog,
    name: []const u8,
    default_shape: []const c_int,
    default_dtype: @import("../tensor/api.zig").Dtype,
) !struct { dtype: @import("../tensor/api.zig").Dtype, dims: [catalog_mod.MAX_DIMS]c_int, ndim: usize } {
    const mlx = @import("../tensor.zig");
    var shape_buf: [catalog_mod.MAX_DIMS]c_int = @splat(0);
    var dtype = default_dtype;
    var ndim: usize = default_shape.len;
    @memcpy(shape_buf[0..ndim], default_shape);
    if (catalog) |cat| {
        if (cat.get(name)) |entry| {
            dtype = entry.dtype;
            const sh = entry.shapeCInt(&shape_buf);
            ndim = sh.len;
        }
    }
    var arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(arr);
    try mlx.check(mlx.engine.freshArray(&arr, shape_buf[0..ndim], dtype));
    const owned = try allocator.dupe(u8, name);
    errdefer allocator.free(owned);
    const gop = try w.map.getOrPut(owned);
    if (gop.found_existing) return error.DuplicateTensor;
    gop.value_ptr.* = arr;
    return .{ .dtype = dtype, .dims = shape_buf, .ndim = ndim };
}

/// Synthesizes zero-byte Cooler `.dry` phantom vision weights matching `catalog`'s exact FAST8 vs BF16
/// shapes and dtypes (with canonical BF16 fallback if no catalog is open). Zero SSD I/O and zero GPU RAM.
pub fn initDryVisionWeights(
    allocator: std.mem.Allocator,
    config: *const ModelConfig,
    catalog: ?*const CheckpointCatalog,
) !model_weights.Weights {
    const c = @import("hy4_config.zig").ofPtr(config) orelse return error.MissingVisionWeights;
    const v = c.vision orelse return error.MissingVisionWeights;
    if (catalog) |cat| {
        if (!hasVisionWeights(cat, config)) return error.MissingVisionWeights;
    }

    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const ledger = @import("hy4_ledger.zig");

    var w = model_weights.Weights.init(allocator);
    errdefer w.deinit();

    var rec = plan.Recorder.begin(allocator);
    defer rec.deinit();
    var driver: plan.Driver = .{ .gpa = allocator };
    defer driver.deinit();
    try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
    defer core.endRecording() catch {};

    const d: c_int = @intCast(v.hidden);
    const inter: c_int = @intCast(v.inter);
    const patch: c_int = @intCast(v.patch);
    const dm: c_int = @intCast(@as(u64, v.hidden) * v.merge * v.merge);
    const out_h: c_int = @intCast(v.out_hidden);
    const pos_rows: c_int = @intCast(ledger.default_vision_pos_rows);

    _ = try putDryVisionTensor(allocator, &w, catalog, "vit.embeddings.patch_embedding.weight", &.{ d, 3, patch, patch }, .bfloat16);
    _ = try putDryVisionTensor(allocator, &w, catalog, "vit.embeddings.patch_embedding.bias", &.{d}, .bfloat16);
    _ = try putDryVisionTensor(allocator, &w, catalog, "vit.embeddings.position_embedding.weight", &.{ pos_rows, d }, .bfloat16);
    _ = try putDryVisionTensor(allocator, &w, catalog, "vit.perceive.norm.weight", &.{d}, .bfloat16);
    _ = try putDryVisionTensor(allocator, &w, catalog, "vit.perceive.proj.0.weight", &.{ dm, dm }, .bfloat16);
    _ = try putDryVisionTensor(allocator, &w, catalog, "vit.perceive.proj.0.bias", &.{dm}, .bfloat16);
    _ = try putDryVisionTensor(allocator, &w, catalog, "vit.perceive.proj.2.weight", &.{ out_h, dm }, .bfloat16);
    _ = try putDryVisionTensor(allocator, &w, catalog, "vit.perceive.proj.2.bias", &.{out_h}, .bfloat16);
    _ = try putDryVisionTensor(allocator, &w, catalog, "vit.perceive.image_newline", &.{out_h}, .bfloat16);

    const ProjSpec = struct { stem: []const u8, out_dim: c_int, in_dim: c_int };
    const projs = [_]ProjSpec{
        .{ .stem = "self_attn.q_proj", .out_dim = d, .in_dim = d },
        .{ .stem = "self_attn.k_proj", .out_dim = d, .in_dim = d },
        .{ .stem = "self_attn.v_proj", .out_dim = d, .in_dim = d },
        .{ .stem = "self_attn.o_proj", .out_dim = d, .in_dim = d },
        .{ .stem = "mlp.dense_h_to_4h", .out_dim = inter, .in_dim = d },
        .{ .stem = "mlp.dense_4h_to_h", .out_dim = d, .in_dim = inter },
    };

    var name_buf: [160]u8 = undefined;
    for (0..v.layers) |i| {
        const ln_names = [_][]const u8{
            "input_layernorm.weight",
            "input_layernorm.bias",
            "post_attention_layernorm.weight",
            "post_attention_layernorm.bias",
        };
        for (ln_names) |ln| {
            const k = try std.fmt.bufPrint(&name_buf, "vit.layers.{d}.{s}", .{ i, ln });
            _ = try putDryVisionTensor(allocator, &w, catalog, k, &.{d}, .bfloat16);
        }
        for (projs) |pr| {
            const wk = try std.fmt.bufPrint(&name_buf, "vit.layers.{d}.{s}.weight", .{ i, pr.stem });
            const info = try putDryVisionTensor(allocator, &w, catalog, wk, &.{ pr.out_dim, pr.in_dim }, .bfloat16);
            if (info.dtype == .int8) {
                const groups: c_int = if (info.ndim >= 2 and info.dims[1] > 0) @divTrunc(info.dims[1], 128) else @divTrunc(pr.in_dim + 127, 128);
                const rows: c_int = if (info.ndim >= 1 and info.dims[0] > 0) info.dims[0] else pr.out_dim;
                const sk = try std.fmt.bufPrint(&name_buf, "vit.layers.{d}.{s}.scales", .{ i, pr.stem });
                _ = try putDryVisionTensor(allocator, &w, catalog, sk, &.{ groups, rows }, .float16);
            }
            const bk = try std.fmt.bufPrint(&name_buf, "vit.layers.{d}.{s}.bias", .{ i, pr.stem });
            _ = try putDryVisionTensor(allocator, &w, catalog, bk, &.{pr.out_dim}, .bfloat16);
        }
    }

    return w;
}

/// DIAGNOSTIC (`SUSHI_HY4_DFLY_PROBE=<tokens>[,<every>]`, `SUSHI_HY4_DFLY_PROBE_TEXT=<abs path>`, read once at load):
/// DFly2.1's teacher-forced acceptance on a load that keeps its drafter (`hy4_dfly.probe`), logged as `[dfly-probe]`.
pub fn warmUbench(allocator: std.mem.Allocator, xfm: *@import("../trunk.zig").Trunk, kv: @import("../kv_quant.zig").KVQuantConfig, tok: *@import("../text/tokenizer_types.zig").TokenizerOpaque) void {
    const raw = std.c.getenv("SUSHI_HY4_DFLY_PROBE") orelse return;
    dflyProbe(allocator, xfm, kv, std.mem.sliceTo(raw, 0), tok) catch |err| log.warn("[dfly-probe] failed: {s}\n", .{@errorName(err)});
}

const UbenchSpec = struct {
    pub const arch_field = "hy4flash";
    pub const state_mod = @import("hy4_state.zig");
    pub const Model = @import("hy4_model.zig").Model;
    pub const ModelMissingErr = error.Hy4ModelMissing;
    pub const PointMismatchErr = error.Hy4PointMismatch;
};

pub fn ubenchMark(xfm: *@import("../trunk.zig").Trunk) !bool {
    return @import("../arch/cooler_kit.zig").UbenchMarks(UbenchSpec).ubenchMark(xfm);
}

pub fn ubenchRollback(xfm: *@import("../trunk.zig").Trunk, ctx: *@import("../trunk.zig").ForwardCtx) !void {
    return @import("../arch/cooler_kit.zig").UbenchMarks(UbenchSpec).ubenchRollback(xfm, ctx);
}

pub fn ubenchDropMark(xfm: *@import("../trunk.zig").Trunk) void {
    @import("../arch/cooler_kit.zig").UbenchMarks(UbenchSpec).ubenchDropMark(xfm);
}

fn dflyProbe(gpa: std.mem.Allocator, xfm: *@import("../trunk.zig").Trunk, kv: @import("../kv_quant.zig").KVQuantConfig, spec: []const u8, tok_op: *@import("../text/tokenizer_types.zig").TokenizerOpaque) !void {
    const dfly = @import("hy4_dfly.zig");
    var tok = @import("../text_chat.zig").tokenizer.Tokenizer.fromOpaqueHandle(tok_op);
    const st = @import("hy4_state.zig").of(xfm);
    const m = st.model orelse return error.Hy4ModelMissing;
    const d = &(st.drafter orelse return error.Hy4DflyMissing);
    const own = m.lendOwn();
    defer own.end();
    var fields = std.mem.splitScalar(u8, spec, ',');
    const tokens = try std.fmt.parseInt(usize, fields.first(), 10);
    const every = if (fields.next()) |f| try std.fmt.parseInt(usize, f, 10) else 1;
    if (@import("hy4_flags.zig").storesKv(kv)) m.req().kv = kv;
    m.dropLive();
    const io = std.Io.Threaded.global_single_threaded.io();
    const text: ?[]u8 = if (std.c.getenv("SUSHI_HY4_DFLY_PROBE_TEXT")) |path| try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(path), gpa, .limited(64 << 20)) else null;
    defer if (text) |t| gpa.free(t);
    const prompts: []const []const u8 = if (text) |t| &.{t} else &dfly.probe_prompts;
    const slots: usize = m.config.dfly.draft;
    var all: dfly.Tally = .{};
    for (prompts, 1..) |p, i| {
        const ids = if (text != null) try tok.encodeRequest(gpa, p) else try tok.encode(gpa, p);
        defer gpa.free(ids);
        var tally: dfly.Tally = .{};
        try dfly.probe(d, m, ids, tokens, every, &tally);
        var buf: [32]u8 = undefined;
        tally.log(try std.fmt.bufPrint(&buf, "prompt {d}", .{i}), slots);
        all.add(&tally);
    }
    all.log("all", slots);
}

test "hy4 load: V3-16 entryHeldBytes rejects overflow and zero dimensions on kv_b_proj.trellis" {
    const t = std.testing;
    const expectError = @import("../test_expect.zig").expectError;

    var base: catalog_mod.TensorEntry = .{
        .name = "model.layers.0.self_attn.kv_b_proj.trellis",
        .shard_idx = 0,
        .wire_dtype = .u16,
        .dtype = .uint16,
        .shape = .{ 32, 64, 4, 0, 0, 0, 0, 0 },
        .ndim = 3,
        .rel_offset = 0,
        .file_offset = 0,
        .nbytes = 0,
    };
    try t.expectEqual(@as(u64, (16 * 32) * (16 * 64) * 2), try entryHeldBytes(&base));

    // Zero in any of shape[0..3] must be rejected.
    for ([_][3]u64{ .{ 0, 1, 1 }, .{ 1, 0, 1 }, .{ 1, 1, 0 } }) |sh| {
        var e = base;
        e.shape[0] = sh[0];
        e.shape[1] = sh[1];
        e.shape[2] = sh[2];
        try expectError(error.InvalidSafetensorsHeader, entryHeldBytes(&e));
    }

    // Overflowing products must return InvalidSafetensorsHeader without panicking.
    for ([_][3]u64{
        .{ @as(u64, 1) << 60, 1, 1 },
        .{ 1, @as(u64, 1) << 60, 1 },
        .{ @as(u64, 1) << 30, @as(u64, 1) << 30, 1 },
        .{ @as(u64, 1) << 28, @as(u64, 1) << 28, 1 },
    }) |sh| {
        var e = base;
        e.shape[0] = sh[0];
        e.shape[1] = sh[1];
        e.shape[2] = sh[2];
        try expectError(error.InvalidSafetensorsHeader, entryHeldBytes(&e));
    }

    // Scales stay 0 and regular weights return nbytes.
    var suh = base;
    suh.name = "model.layers.0.self_attn.kv_b_proj.suh";
    try t.expectEqual(@as(u64, 0), try entryHeldBytes(&suh));
    var other = base;
    other.name = "model.layers.0.self_attn.q_a_proj.weight";
    other.nbytes = 4096;
    try t.expectEqual(@as(u64, 4096), try entryHeldBytes(&other));
}

test "hy4 load: TP follower skips lm_head, dfly2, and vision while identifying sharded vs replicated tensors" {
    const t = std.testing;
    const hy4_cfg = @import("hy4_config.zig");
    const c = try hy4_cfg.parseText(hy4_cfg.release_config);
    var mc: ModelConfig = .{
        .model_type = "hy_v4_flash",
        .hidden_size = c.dim,
        .num_hidden_layers = c.layers,
        .vocab_size = c.vocab,
        .has_vision = true,
        .stream_mtp_head = true,
        .expert_streaming = false,
        .tp = .{ .rank = 0, .size = 2 },
    };
    hy4_cfg.set(&mc, c);

    // Rank 0 keeps lm_head, dfly2, vision, routed experts, and trunk.
    try t.expect(!isFollowerConfig(&mc));
    try t.expect(try keptForConfig(&mc, true, true, "lm_head.trellis"));
    try t.expect(try keptForConfig(&mc, true, true, "model.dfly_layers.0.self_attn.q_a_proj.trellis"));
    try t.expect(try keptForConfig(&mc, true, true, canonical_vision_weight));
    try t.expect(try keptForConfig(&mc, true, true, "model.layers.1.mlp.switch_mlp.gate_proj.g0.trellis_pm"));

    // Rank 1 (follower) skips lm_head, dfly2, and vision, while keeping trunk & routed experts.
    mc.tp.rank = 1;
    try t.expect(isFollowerConfig(&mc));
    try t.expect(!(try keptForConfig(&mc, true, true, "lm_head.trellis")));
    try t.expect(!(try keptForConfig(&mc, true, true, "lm_head.weight")));
    try t.expect(!(try keptForConfig(&mc, true, true, "model.dfly_layers.0.self_attn.q_a_proj.trellis")));
    try t.expect(!(try keptForConfig(&mc, true, true, canonical_vision_weight)));
    try t.expect(try keptForConfig(&mc, true, true, "model.embed_tokens.trellis"));
    try t.expect(try keptForConfig(&mc, true, true, "model.layers.1.self_attn.q_b_proj.trellis"));
    try t.expect(try keptForConfig(&mc, true, true, "model.layers.1.mlp.switch_mlp.gate_proj.g0.trellis_pm"));

    // Sharded vs replicated classification matches hy4_weights.resolveLayer.
    try t.expect(isTpShardedKey(&c, "model.layers.1.self_attn.q_b_proj.trellis"));
    try t.expect(isTpShardedKey(&c, "model.layers.1.self_attn.kv_b_proj.trellis"));
    try t.expect(isTpShardedKey(&c, "model.layers.1.self_attn.linear_gate.trellis"));
    try t.expect(isTpShardedKey(&c, "model.layers.1.self_attn.o_proj.trellis"));
    try t.expect(isTpShardedKey(&c, "model.layers.1.self_attn.learnable_sink_param"));
    try t.expect(isTpShardedKey(&c, "model.layers.0.mlp.gate_proj.trellis"));
    try t.expect(isTpShardedKey(&c, "model.layers.1.mlp.shared_experts.down_proj.trellis"));
    try t.expect(isTpShardedKey(&c, "model.layers.1.mlp.switch_mlp.gate_proj.g0.trellis_pm"));
    try t.expect(!isTpShardedKey(&c, "model.layers.1.self_attn.q_a_proj.trellis"));
    try t.expect(!isTpShardedKey(&c, "model.layers.1.self_attn.kv_a_proj_with_mqa.weight"));
    try t.expect(!isTpShardedKey(&c, "model.layers.1.mlp.routed_expert_down_proj.trellis"));
    try t.expect(!isTpShardedKey(&c, "model.layers.1.mlp.routed_expert_up_proj.trellis"));
    try t.expect(!isTpShardedKey(&c, "model.layers.1.mlp.gate.weight"));

    // Launching with `config.tp.size = null` and `--ibv-devices` resolves TP2 cleanly via `resolveRankSize`.
    var mc_ibv = mc;
    mc_ibv.tp = .{ .rank = null, .size = null, .ibv_devices = "[[null,\"rdma_en2\"],[\"rdma_en2\",null]]" };
    const sh0 = (try hy4_tp.activeShard(&c, &mc_ibv)).?;
    try t.expectEqual(@as(u32, 0), sh0.rank);
    try t.expectEqual(@as(u32, 16), sh0.localSparseHeads());
    try t.expectEqual(@as(u32, 32), sh0.localSlidingHeads());
    try t.expectEqual(@as(u32, 256), sh0.localExperts());
    try t.expect(!isFollowerConfig(&mc_ibv));
    mc_ibv.tp.rank = 1;
    const sh1 = (try hy4_tp.activeShard(&c, &mc_ibv)).?;
    try t.expectEqual(@as(u32, 1), sh1.rank);
    try t.expectEqual(@as(u32, 256), sh1.expert_lo);
    try t.expectEqual(@as(u32, 512), sh1.expert_hi);
    try t.expect(isFollowerConfig(&mc_ibv));
    try t.expect(!(try keptForConfig(&mc_ibv, true, true, "lm_head.trellis")));
    try t.expect(!(try keptForConfig(&mc_ibv, true, true, "model.dfly_layers.0.self_attn.q_a_proj.trellis")));
}

test "hy4 load: fused DFly2.1 STQ gate/up entries classify as transient per rowsMax cap" {
    const t = std.testing;
    // NAX (rows_max=64): both MLP and logit_correction gate/up STQ leaves are transient.
    for ([_][]const u8{
        "model.dfly_layers.0.mlp.gate_proj.trellis",
        "model.dfly_layers.4.mlp.up_proj.suh",
        "model.dfly_layers.2.mlp.up_proj.svh",
        "model.dfly_layers.logit_correction.gate_proj.trellis",
        "model.dfly_layers.logit_correction.up_proj.suh",
        "model.dfly_layers.logit_correction.up_proj.svh",
    }) |k| try t.expect(isFusedDflyStqKey(k, 64));

    // Non-NAX (rows_max=16): only logit_correction gate/up are fused/transient; MLP stays non-transient.
    try t.expect(isFusedDflyStqKey("model.dfly_layers.logit_correction.gate_proj.trellis", 16));
    try t.expect(!isFusedDflyStqKey("model.dfly_layers.0.mlp.gate_proj.trellis", 16));
    try t.expect(!isFusedDflyStqKey("model.dfly_layers.logit_correction.gate_proj.trellis", 8));

    // Dense BF16 weights and non-paired DFly2.1 projections remain non-transient.
    for ([_][]const u8{
        "model.dfly_layers.0.mlp.gate_proj.weight",
        "model.dfly_layers.0.mlp.down_proj.trellis",
        "model.dfly_layers.logit_correction.gate_proj.weight",
        "model.dfly_layers.logit_correction.down_proj.trellis",
        "model.dfly_layers.logit_correction.out_proj.trellis",
        "model.dfly_layers.mtp_fusion.eh_proj.trellis",
        "model.layers.0.mlp.gate_proj.trellis",
    }) |k| try t.expect(!isFusedDflyStqKey(k, 64));
}
