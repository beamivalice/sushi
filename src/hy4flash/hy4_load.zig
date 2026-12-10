//! Hy4-Flash's own load (the `load` slot of `arch.zig`): the release's tensors read by name, as stored, each placed by
//! the census (`hy4_census.roleOf`). A streamed load leaves the routed banks to the expert stream; the vision tower
//! loads when asked; the DFly stages wait for their drafter. A name the census does not know refuses the load.
const std = @import("std");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const log = @import("../log.zig");
const census = @import("hy4_census.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const catalog_loader = @import("../arch/catalog_loader.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const ModelConfig = model.ModelConfig;

const BankPart = enum { trellis, scale };

/// An STQ bank the model decodes once at load and drops (`Model.denseOf`): absorbed MLA's `kv_b`, which the forward
/// slices by head (the embedding stays a bank, read by 128-id block). Null for every other tensor.
pub fn decodedAtLoad(key: []const u8) ?BankPart {
    const base = for ([_][]const u8{ ".trellis", ".suh", ".svh" }) |suffix| {
        if (std.mem.endsWith(u8, key, suffix)) break key[0 .. key.len - suffix.len];
    } else return null;
    if (!std.mem.endsWith(u8, base, ".self_attn.kv_b_proj")) return null;
    return if (std.mem.endsWith(u8, key, ".trellis")) .trellis else .scale;
}

pub fn entryHeldBytes(entry: *const catalog_mod.TensorEntry) !u64 {
    // A bank the model decodes at load (`decodedAtLoad`) is held as its BF16 [out, in] rows, not as stored.
    if (decodedAtLoad(entry.name)) |part| {
        if (part == .trellis) {
            if (entry.ndim != 3) return error.InvalidSafetensorsHeader;
            const in = 16 * entry.shape[0];
            const out = 16 * entry.shape[1];
            return in * out * 2;
        }
        return 0;
    }
    return entry.nbytes;
}

const CatalogSpec = struct {
    pub const OwnConfig = @import("hy4_config.zig").Config;
    pub const log_name = "hy_v4_flash";
    pub const load_tag = "hy4";
    pub const UnknownErr = error.Hy4TensorUnknown;
    pub const index_head_markers: []const []const u8 = &.{"\"model.dfly_layers.0."};

    pub fn ownConfig(config: *const ModelConfig) ?*const OwnConfig {
        return if (config.hy4flash) |*c| c else null;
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
        return false;
    }

    pub const entryHeldBytes = @import("hy4_load.zig").entryHeldBytes;

    pub fn shipsHeadFromCatalog(catalog: *const CheckpointCatalog) bool {
        return catalog.hasPrefix("model.dfly_layers.0.");
    }

    pub fn embedCacheBytes(config: *const ModelConfig, embed_bank: bool) u64 {
        if (!embed_bank or !@import("../tensor/api.zig").noGpuBackend()) return 0;
        const stq = @import("hy4_stq.zig");
        return stq.EmbedGather.cacheBytes(config.hy4flash.?.dim, stq.EmbedGather.block_cache_bytes);
    }
};

const Loader = catalog_loader.CatalogLoader(CatalogSpec);

pub const kept = Loader.kept;
pub const keptWith = Loader.keptWith;
pub const catalogResidentSplit = Loader.catalogResidentSplit;
pub const streamedSplitFromCatalog = Loader.streamedSplitFromCatalog;
pub const streamedSplit = Loader.streamedSplit;
pub const residentLoadBytesFromCatalog = Loader.residentLoadBytesFromCatalog;
pub const residentLoadBytes = Loader.residentLoadBytes;
pub const shipsHeadFromCatalog = Loader.shipsHeadFromCatalog;
pub const shipsHead = Loader.shipsHead;

pub fn weightsFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool) !model_weights.Weights {
    return @import("../arch/cooler_kit.zig").CatalogWeights(CatalogSpec).weightsFromCatalog(allocator, catalog, config, load_vision);
}

pub fn weights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) !?model_weights.Weights {
    return @import("../arch/cooler_kit.zig").CatalogWeights(CatalogSpec).weights(io, allocator, model_dir, config, load_vision);
}

/// DIAGNOSTIC (`SUSHI_HY4_DFLY_PROBE=<tokens>[,<every>]`, `SUSHI_HY4_DFLY_PROBE_TEXT=<abs path>`, read once at load):
/// DFly2's teacher-forced acceptance on a load that keeps its drafter (`hy4_dfly.probe`), logged as `[dfly-probe]`.
pub fn warmUbench(allocator: std.mem.Allocator, xfm: *@import("../trunk.zig").Trunk, kv: @import("../kv_quant.zig").KVQuantConfig, tok: *@import("../text/tokenizer.zig").Tokenizer) void {
    const raw = std.c.getenv("SUSHI_HY4_DFLY_PROBE") orelse return;
    dflyProbe(allocator, xfm, kv, std.mem.sliceTo(raw, 0), tok) catch |err| log.warn("[dfly-probe] failed: {s}\n", .{@errorName(err)});
}

const UbenchSpec = struct {
    pub const arch_field = "hy4flash";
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

fn dflyProbe(gpa: std.mem.Allocator, xfm: *@import("../trunk.zig").Trunk, kv: @import("../kv_quant.zig").KVQuantConfig, spec: []const u8, tok: *@import("../text/tokenizer.zig").Tokenizer) !void {
    const dfly = @import("hy4_dfly.zig");
    const st = &xfm.arch_state.hy4flash;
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

test "hy4 load: the release's resident bytes, streamed and resident, from its 1,964 tensors" {
    const hy4_config = @import("hy4_config.zig");
    const c = try hy4_config.parseText(hy4_config.release_config);
    var sums: [2]u64 = .{ 0, 0 };
    var tower: u64 = 0;
    var lines = std.mem.tokenizeScalar(u8, @embedFile("fixtures/hy4_tensors.txt"), '\n');
    while (lines.next()) |line| {
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const name = f.next().?;
        const dt = f.next().?;
        var n: u64 = if (std.mem.eql(u8, dt, "BF16")) 2 else 4;
        var dims = std.mem.tokenizeScalar(u8, f.next().?, ',');
        while (dims.next()) |d| n *= try std.fmt.parseInt(u64, d, 10);
        for (&sums, [_]bool{ true, false }) |*sum, streamed| {
            if (try kept(&c, streamed, false, name)) sum.* += n;
        }
        if (try kept(&c, true, true, name) and !try kept(&c, true, false, name)) tower += n;
    }
    // Streamed: the census's total less the routed banks, Engram's tables, DFly2 and the tower.
    try std.testing.expectEqual(@as(u64, 14_016_920_660), sums[0]);
    // Resident experts add the routed banks; Engram's tables stay on disk either way.
    try std.testing.expectEqual(@as(u64, 311_174_970_452), sums[1]);
    // A load asked for the tower adds its 441 tensors, as stored.
    try std.testing.expectEqual(@as(u64, 933_258_720), tower);
}

test "hy4 load: a streamed load keeps images on by default, its tower resident beside the experts as the rest but Engram" {
    const model_load_settings = @import("../model_load/settings.zig");
    const config = ModelConfig{ .model_type = "hy_v4_flash", .has_vision = true };
    try std.testing.expect(model_load_settings.visionDefaultOn(&config, true));
    try std.testing.expect(model_load_settings.coldLoadVision(&config, true));
}

test "hy4 load: DFly2 drafts by default: a launch with no --mtp and no setting turns it on, --no-mtp turns it off" {
    const model_load_settings = @import("../model_load/settings.zig");
    const config = ModelConfig{ .model_type = "hy_v4_flash" };
    try std.testing.expect(model_load_settings.mtpChoiceFor(null, &config).on);
    try std.testing.expect(!model_load_settings.mtpChoiceFor(false, &config).on);
}

test "hy4 load: a pack shipped without an index still reports the DFly2 head its shard header carries" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    // Single safetensors shard carrying a DFly2 tensor and no `model.safetensors.index.json`.
    const hdr = "{\"model.dfly_layers.0.input_layernorm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    var buf: [8 + hdr.len + 8]u8 = @splat(0);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8..][0..hdr.len], hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &buf });

    try t.expect(shipsHead(io, t.allocator, dir));

    // A headless unindexed shard still answers false.
    const headless_hdr = "{\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    var hbuf: [8 + headless_hdr.len + 8]u8 = @splat(0);
    std.mem.writeInt(u64, hbuf[0..8], headless_hdr.len, .little);
    @memcpy(hbuf[8..][0..headless_hdr.len], headless_hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &hbuf });
    try t.expect(!shipsHead(io, t.allocator, dir));
}
