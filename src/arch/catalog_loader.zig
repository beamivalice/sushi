//! MLX-free checkpoint catalog split, resident-byte sizing, and head-presence helpers
//! shared by Cooler architectures across both `arch.zig:memory_bill` (host tier) and
//! `*_load.zig` (runtime weight loader).
//!
//! Parameterized over a per-arch `Spec` so each architecture keeps its own tensor census,
//! role classification, and per-entry byte transforms while sharing one catalog walk.
const std = @import("std");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const log = @import("../log.zig");
const expectError = @import("../test_expect.zig").expectError;
const pad_prefix = @import("sushi_trellis").group_layout.pad_prefix;

const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const TensorEntry = catalog_mod.TensorEntry;
const ModelConfig = model.ModelConfig;

/// Storage residency bucket for a checkpoint tensor entry.
pub const Bucket = enum {
    /// Never held in GPU/trunk RAM (e.g. disk-streamed Engram tables, unused tensors).
    skip,
    /// Always resident on the text trunk.
    trunk,
    /// Routed MoE expert bank: resident only when `!streamed`.
    routed_expert,
    /// Vision tower / projector: resident when `want_vision`.
    vision,
    /// Speculative drafter / MTP head: resident when `want_mtp`.
    mtp,
};

/// Resolves `model_dir` through the active thread-local `CheckpointCatalog` if present,
/// otherwise opens a temporary catalog and closes it on return.
pub fn withCatalog(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    ctx: anytype,
    comptime func: anytype,
) anyerror!@typeInfo(@typeInfo(@TypeOf(func)).@"fn".return_type.?).error_union.payload {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return try func(cat, ctx);
    }
    var cat = try CheckpointCatalog.open(allocator, io, model_dir);
    defer cat.deinit();
    return try func(&cat, ctx);
}

/// Checks whether a pack directory ships head tensors using the cached catalog first,
/// then a fast substring scan of `model.safetensors.index.json`, and finally a full
/// `CheckpointCatalog.open` fallback for unindexed single-file packs.
pub fn shipsHead(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    comptime index_markers: []const []const u8,
    comptime fromCatalog: fn (*const CheckpointCatalog) bool,
) bool {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| return fromCatalog(cat);
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return false;
    defer dir.close(io);
    if (dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 << 20))) |raw| {
        defer allocator.free(raw);
        inline for (index_markers) |marker| {
            if (std.mem.indexOf(u8, raw, marker) != null) return true;
        }
        return false;
    } else |_| {}
    var cat = CheckpointCatalog.open(allocator, io, model_dir) catch return false;
    defer cat.deinit();
    return fromCatalog(&cat);
}

/// Generates catalog-based `keptWith`, `kept`, `residentSplitFromCatalog`,
/// `catalogResidentSplit`, `streamedSplitFromCatalog`, `streamedSplit`,
/// `residentLoadBytesFromCatalog`, `residentLoadBytes`, and `shipsHead` for a Cooler arch.
///
/// `Spec` must provide:
/// - `pub const OwnConfig: type`
/// - `pub const log_name: []const u8`
/// - `pub const UnknownErr: anyerror`
/// - `pub const index_head_markers: []const []const u8`
/// - `pub fn ownConfig(config: *const ModelConfig) ?*const OwnConfig`
/// - `pub fn hasMtpConfig(c: *const OwnConfig) bool`
/// - `pub fn bucketOf(c: *const OwnConfig, key: []const u8) anyerror!Bucket`
/// - `pub fn entryHeldBytes(entry: *const TensorEntry) anyerror!u64`
/// - `pub fn shipsHeadFromCatalog(catalog: *const CheckpointCatalog) bool`
/// Optional:
/// - `pub const ConfigMissingErr: anyerror` (defaults to `error.InvalidModelConfig`)
/// - `pub fn embedCacheBytes(config: *const ModelConfig, embed_bank: bool) u64`
pub fn CatalogLoader(comptime Spec: type) type {
    const OwnConfig = Spec.OwnConfig;
    const ConfigMissingErr = if (@hasDecl(Spec, "ConfigMissingErr")) Spec.ConfigMissingErr else error.InvalidModelConfig;

    return struct {
        pub fn keptWith(c: *const OwnConfig, streamed: bool, vision: bool, mtp: bool, key: []const u8) !bool {
            if (std.mem.startsWith(u8, key, pad_prefix)) return false;
            return switch (try Spec.bucketOf(c, key)) {
                .skip => false,
                .trunk => true,
                .routed_expert => !streamed,
                .vision => vision,
                .mtp => mtp,
            };
        }

        pub fn kept(c: *const OwnConfig, streamed: bool, vision: bool, key: []const u8) !bool {
            return keptWith(c, streamed, vision, false, key);
        }

        pub const SplitResult = struct {
            split: model_weights.ResidentSplit,
            embed_bank: bool,
        };

        /// Walks `catalog` once and buckets resident bytes into trunk / mtp / vision.
        /// When `log_unknown` is true, logs each unknown tensor name and returns `Spec.UnknownErr`
        /// after finishing the scan; when false, propagates the first `Spec.bucketOf` error directly.
        pub fn scanSplit(
            catalog: *const CheckpointCatalog,
            c: *const OwnConfig,
            streamed: bool,
            want_vision: bool,
            want_mtp: bool,
            log_unknown: bool,
        ) !SplitResult {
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
                    const bucket = Spec.bucketOf(c, key) catch |err| {
                        if (!log_unknown) return err;
                        log.err(Spec.log_name ++ ": the pack holds {s}, a tensor the release does not ship\n", .{key});
                        unknown += 1;
                        continue;
                    };
                    const dst: ?*u64 = switch (bucket) {
                        .skip => null,
                        .routed_expert => if (!streamed) &trunk_bytes else null,
                        .vision => if (want_vision) &vision_bytes else null,
                        .mtp => if (want_mtp) &mtp_bytes else null,
                        .trunk => &trunk_bytes,
                    };
                    const out = dst orelse continue;
                    if (std.mem.eql(u8, key, "model.embed_tokens.trellis")) embed_bank = true;
                    out.* +|= try Spec.entryHeldBytes(entry);
                }
            }
            if (matched_shards == 0) return error.NoWeightFiles;
            if (unknown > 0) return Spec.UnknownErr;
            return .{
                .split = .{ .trunk = trunk_bytes, .mtp = mtp_bytes, .vision = vision_bytes },
                .embed_bank = embed_bank,
            };
        }

        /// Host-tier `arch.zig:memory_bill.catalogResidentSplit` implementation (MLX-free).
        pub fn catalogResidentSplit(
            _: std.mem.Allocator,
            catalog: *const CheckpointCatalog,
            config: *const ModelConfig,
            streamed: bool,
            want_vision: bool,
            mtp_on: bool,
            _: bool,
        ) !?model_weights.ResidentSplit {
            const c = Spec.ownConfig(config) orelse return error.InvalidModelConfig;
            const res = try scanSplit(catalog, c, streamed, want_vision, mtp_on and Spec.hasMtpConfig(c), false);
            var split = res.split;
            split.trunk +|= embedExtra(config, res.embed_bank);
            return split;
        }

        fn embedExtra(config: *const ModelConfig, embed_bank: bool) u64 {
            if (comptime @hasDecl(Spec, "embedCacheBytes")) {
                return Spec.embedCacheBytes(config, embed_bank);
            }
            return 0;
        }

        /// Pure in-memory streamed resident split over `catalog` (zero syscalls).
        pub fn streamedSplitFromCatalog(catalog: *const CheckpointCatalog, config: *const ModelConfig) !model_weights.ResidentSplit {
            const c = Spec.ownConfig(config) orelse return ConfigMissingErr;
            const res = try scanSplit(catalog, c, true, config.has_vision, Spec.hasMtpConfig(c), true);
            return .{
                .trunk = res.split.trunk +| embedExtra(config, res.embed_bank),
                .mtp = res.split.mtp,
                .vision = res.split.vision,
            };
        }

        pub fn streamedSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig) !model_weights.ResidentSplit {
            return withCatalog(io, allocator, model_dir, config, streamedSplitFromCatalog);
        }

        /// Stored bytes `weights` holds, computed purely in memory from `catalog` (zero syscalls).
        pub fn residentLoadBytesFromCatalog(catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !u64 {
            const c = Spec.ownConfig(config) orelse return ConfigMissingErr;
            const res = try scanSplit(
                catalog,
                c,
                config.expert_streaming,
                load_vision and config.has_vision,
                mtp_on and Spec.hasMtpConfig(c),
                true,
            );
            return res.split.trunk +| res.split.mtp +| res.split.vision +| embedExtra(config, res.embed_bank);
        }

        pub fn residentLoadBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !?u64 {
            const Ctx = struct { config: *const ModelConfig, load_vision: bool, mtp_on: bool };
            return try withCatalog(io, allocator, model_dir, Ctx{ .config = config, .load_vision = load_vision, .mtp_on = mtp_on }, struct {
                fn run(cat: *const CheckpointCatalog, ctx: Ctx) !u64 {
                    return residentLoadBytesFromCatalog(cat, ctx.config, ctx.load_vision, ctx.mtp_on);
                }
            }.run);
        }

        pub const shipsHeadFromCatalog = Spec.shipsHeadFromCatalog;

        pub fn shipsHead(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) bool {
            return @import("catalog_loader.zig").shipsHead(io, allocator, model_dir, Spec.index_head_markers, Spec.shipsHeadFromCatalog);
        }
    };
}

// ── Host-tier unit tests ──

const testing = std.testing;

const FakeOwn = struct { mtp_layers: u32 = 2 };
const FakeSpec = struct {
    pub const OwnConfig = FakeOwn;
    pub const log_name = "fake_arch";
    pub const UnknownErr = error.FakeTensorUnknown;
    pub const index_head_markers: []const []const u8 = &.{"\"mtp.0."};

    pub fn ownConfig(_: *const ModelConfig) ?*const FakeOwn {
        return &.{};
    }
    pub fn hasMtpConfig(c: *const FakeOwn) bool {
        return c.mtp_layers > 0;
    }
    pub fn bucketOf(_: *const FakeOwn, key: []const u8) !Bucket {
        if (std.mem.startsWith(u8, key, "skip.")) return .skip;
        if (std.mem.startsWith(u8, key, "exp.")) return .routed_expert;
        if (std.mem.startsWith(u8, key, "vis.")) return .vision;
        if (std.mem.startsWith(u8, key, "mtp.")) return .mtp;
        if (std.mem.startsWith(u8, key, "trunk.")) return .trunk;
        return error.FakeTensorUnknown;
    }
    pub fn entryHeldBytes(entry: *const TensorEntry) !u64 {
        return entry.nbytes;
    }
    pub fn shipsHeadFromCatalog(cat: *const CheckpointCatalog) bool {
        return cat.hasPrefix("mtp.");
    }
};

test "CatalogLoader: buckets trunk, routed_expert, vision, mtp, skip, and pad_prefix cleanly" {
    const Loader = CatalogLoader(FakeSpec);
    const own: FakeOwn = .{ .mtp_layers = 2 };

    try testing.expect(try Loader.keptWith(&own, true, false, false, "trunk.w"));
    try testing.expect(!(try Loader.keptWith(&own, true, false, false, "exp.w")));
    try testing.expect(try Loader.keptWith(&own, false, false, false, "exp.w"));
    try testing.expect(!(try Loader.keptWith(&own, true, false, false, "vis.w")));
    try testing.expect(try Loader.keptWith(&own, true, true, false, "vis.w"));
    try testing.expect(!(try Loader.keptWith(&own, true, false, false, "mtp.w")));
    try testing.expect(try Loader.keptWith(&own, true, false, true, "mtp.w"));
    try testing.expect(!(try Loader.keptWith(&own, false, true, true, "skip.w")));
    try testing.expect(!(try Loader.keptWith(&own, false, true, true, pad_prefix ++ "0")));
    try expectError(error.FakeTensorUnknown, Loader.kept(&own, true, false, "unknown.w"));
}

test "CatalogLoader: scanSplit sums buckets for streamed vs resident without double counting" {
    const Loader = CatalogLoader(FakeSpec);
    const own: FakeOwn = .{ .mtp_layers = 2 };
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const hdr =
        "{\"trunk.a\":{\"dtype\":\"BF16\",\"shape\":[50],\"data_offsets\":[0,100]}," ++
        "\"exp.a\":{\"dtype\":\"BF16\",\"shape\":[250],\"data_offsets\":[100,600]}," ++
        "\"vis.a\":{\"dtype\":\"BF16\",\"shape\":[100],\"data_offsets\":[600,800]}," ++
        "\"mtp.0.w\":{\"dtype\":\"BF16\",\"shape\":[25],\"data_offsets\":[800,850]}," ++
        "\"skip.a\":{\"dtype\":\"BF16\",\"shape\":[10],\"data_offsets\":[850,870]}," ++
        "\"" ++ pad_prefix ++ "0\":{\"dtype\":\"U8\",\"shape\":[16],\"data_offsets\":[870,886]}}";
    const payload_len: usize = 886;
    const raw = try a.alloc(u8, 8 + hdr.len + payload_len);
    defer a.free(raw);
    std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
    @memcpy(raw[8..][0..hdr.len], hdr);
    @memset(raw[8 + hdr.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var cat = try CheckpointCatalog.open(a, io, dir_path);
    defer cat.deinit();

    const streamed = try Loader.scanSplit(&cat, &own, true, true, true, false);
    try testing.expectEqual(@as(u64, 100), streamed.split.trunk);
    try testing.expectEqual(@as(u64, 200), streamed.split.vision);
    try testing.expectEqual(@as(u64, 50), streamed.split.mtp);
    try testing.expect(!streamed.embed_bank);

    const resident = try Loader.scanSplit(&cat, &own, false, false, false, false);
    try testing.expectEqual(@as(u64, 600), resident.split.trunk);
    try testing.expectEqual(@as(u64, 0), resident.split.vision);
    try testing.expectEqual(@as(u64, 0), resident.split.mtp);
    try testing.expect(Loader.shipsHead(io, a, dir_path));
}

test "CatalogLoader: catalogResidentSplit adds embedExtra identically to streamedSplitFromCatalog and residentLoadBytesFromCatalog" {
    const EmbedCacheExtra: u64 = 4096;
    const EmbedSpec = struct {
        pub const OwnConfig = FakeOwn;
        pub const log_name = "fake_embed_arch";
        pub const UnknownErr = error.FakeTensorUnknown;
        pub const index_head_markers: []const []const u8 = &.{"\"mtp.0."};

        pub fn ownConfig(_: *const ModelConfig) ?*const FakeOwn {
            return &.{};
        }
        pub fn hasMtpConfig(c: *const FakeOwn) bool {
            return c.mtp_layers > 0;
        }
        pub fn bucketOf(_: *const FakeOwn, key: []const u8) !Bucket {
            if (std.mem.eql(u8, key, "model.embed_tokens.trellis")) return .trunk;
            if (std.mem.startsWith(u8, key, "trunk.")) return .trunk;
            if (std.mem.startsWith(u8, key, "exp.")) return .routed_expert;
            return error.FakeTensorUnknown;
        }
        pub fn entryHeldBytes(entry: *const TensorEntry) !u64 {
            return entry.nbytes;
        }
        pub fn shipsHeadFromCatalog(_: *const CheckpointCatalog) bool {
            return false;
        }
        pub fn embedCacheBytes(_: *const ModelConfig, embed_bank: bool) u64 {
            return if (embed_bank) EmbedCacheExtra else 0;
        }
    };
    const Loader = CatalogLoader(EmbedSpec);
    const a = testing.allocator;
    const io = testing.io;
    var config: ModelConfig = .{ .expert_streaming = true };

    // 1. Pack with STQ `model.embed_tokens.trellis`: all three entry points must include EmbedCacheExtra.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const hdr =
            "{\"model.embed_tokens.trellis\":{\"dtype\":\"U8\",\"shape\":[100],\"data_offsets\":[0,100]}," ++
            "\"exp.a\":{\"dtype\":\"BF16\",\"shape\":[250],\"data_offsets\":[100,600]}}";
        const payload_len: usize = 600;
        const raw = try a.alloc(u8, 8 + hdr.len + payload_len);
        defer a.free(raw);
        std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
        @memcpy(raw[8..][0..hdr.len], hdr);
        @memset(raw[8 + hdr.len ..], 0);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw });

        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
        var cat = try CheckpointCatalog.open(a, io, dir_path);
        defer cat.deinit();

        const cat_streamed = (try Loader.catalogResidentSplit(a, &cat, &config, true, false, false, false)).?;
        const streamed = try Loader.streamedSplitFromCatalog(&cat, &config);
        const load_bytes = try Loader.residentLoadBytesFromCatalog(&cat, &config, false, false);
        try testing.expectEqual(@as(u64, 100 + EmbedCacheExtra), cat_streamed.trunk);
        try testing.expectEqual(streamed.trunk, cat_streamed.trunk);
        try testing.expectEqual(load_bytes, cat_streamed.trunk);

        const cat_resident = (try Loader.catalogResidentSplit(a, &cat, &config, false, false, false, false)).?;
        try testing.expectEqual(@as(u64, 600 + EmbedCacheExtra), cat_resident.trunk);
    }

    // 2. Pack without `model.embed_tokens.trellis`: embedExtra must be 0.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const hdr = "{\"trunk.a\":{\"dtype\":\"BF16\",\"shape\":[50],\"data_offsets\":[0,100]}}";
        const payload_len: usize = 100;
        const raw = try a.alloc(u8, 8 + hdr.len + payload_len);
        defer a.free(raw);
        std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
        @memcpy(raw[8..][0..hdr.len], hdr);
        @memset(raw[8 + hdr.len ..], 0);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw });

        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
        var cat = try CheckpointCatalog.open(a, io, dir_path);
        defer cat.deinit();

        const cat_split = (try Loader.catalogResidentSplit(a, &cat, &config, true, false, false, false)).?;
        try testing.expectEqual(@as(u64, 100), cat_split.trunk);
    }
}

test "CatalogLoader: scanSplit deduplicates shadowed tensors across unindexed shards" {
    const a = testing.allocator;
    const io = testing.io;
    const Loader = CatalogLoader(FakeSpec);
    const own: FakeOwn = .{ .mtp_layers = 1 };

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const hdr =
        "{\"trunk.a\":{\"dtype\":\"BF16\",\"shape\":[50],\"data_offsets\":[0,100]}," ++
        "\"vis.a\":{\"dtype\":\"BF16\",\"shape\":[100],\"data_offsets\":[100,300]}," ++
        "\"mtp.0.a\":{\"dtype\":\"U8\",\"shape\":[50],\"data_offsets\":[300,350]}}";
    const payload_len: usize = 350;
    const raw = try a.alloc(u8, 8 + hdr.len + payload_len);
    defer a.free(raw);
    std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
    @memcpy(raw[8..][0..hdr.len], hdr);
    @memset(raw[8 + hdr.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001.safetensors", .data = raw });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00002.safetensors", .data = raw });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var cat = try CheckpointCatalog.open(a, io, dir_path);
    defer cat.deinit();

    const split = try Loader.scanSplit(&cat, &own, true, true, true, false);
    try testing.expectEqual(@as(u64, 100), split.split.trunk);
    try testing.expectEqual(@as(u64, 200), split.split.vision);
    try testing.expectEqual(@as(u64, 50), split.split.mtp);
}
