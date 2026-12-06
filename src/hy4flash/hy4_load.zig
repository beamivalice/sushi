//! Hy4-Flash's own load (the `load` slot of `arch.zig`): the release's tensors read by name, as stored, each placed by
//! the census (`hy4_census.roleOf`). A streamed load leaves the routed banks to the expert stream; the vision tower
//! loads when asked; the DFly stages wait for their drafter. A name the census does not know refuses the load.
const std = @import("std");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const log = @import("../log.zig");
const census = @import("hy4_census.zig");
const weights_where = @import("../weights_where.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const ModelConfig = model.ModelConfig;

/// What a load keeps beside the trunk: the tower, and DFly2 when it drafts with it.
const Keep = struct { config: *const ModelConfig, vision: bool, dfly: bool, unknown: usize = 0 };

fn isTransientEntry(entry: *const catalog_mod.TensorEntry, k: *Keep) bool {
    if (decodedAtLoad(entry.name) != null) return true;
    if (!k.config.expert_streaming and std.mem.indexOf(u8, entry.name, ".mlp.switch_mlp.") != null) return true;
    return false;
}

pub fn weightsFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool) !model_weights.Weights {
    var k: Keep = .{ .config = config, .vision = load_vision and config.has_vision, .dfly = @import("arch.zig").drafterOn(config) };
    var w = try weights_where.loadWhereFromCatalogWithTransient("hy4", allocator, catalog, &k, keeps, isTransientEntry);
    errdefer w.deinit();
    if (k.unknown > 0) return error.Hy4TensorUnknown;
    return w;
}

pub fn weights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) !?model_weights.Weights {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return try weightsFromCatalog(allocator, cat, config, load_vision);
    }
    var cat = try CheckpointCatalog.open(allocator, io, model_dir);
    defer cat.deinit();
    return try weightsFromCatalog(allocator, &cat, config, load_vision);
}

fn entryHeldBytes(entry: *const catalog_mod.TensorEntry) !u64 {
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

/// The stored bytes `weights` holds, computed purely in memory from `catalog` (zero syscalls).
pub fn residentLoadBytesFromCatalog(catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !u64 {
    var k: Keep = .{ .config = config, .vision = load_vision and config.has_vision, .dfly = mtp_on and config.hy4flash.?.dfly.layers > 0 };
    var total: u64 = 0;
    var embed_bank = false;
    var matched_shards: usize = 0;
    for (catalog.shards, 0..) |shard, si| {
        if (!catalog.uses_index and (!std.mem.startsWith(u8, shard.name, "model") or !std.mem.endsWith(u8, shard.name, ".safetensors")))
            continue;
        matched_shards += 1;
        for (catalog.shardTensors(@intCast(si))) |*entry| {
            if (!keeps(entry.name, &k)) continue;
            if (std.mem.eql(u8, entry.name, "model.embed_tokens.trellis")) embed_bank = true;
            total += try entryHeldBytes(entry);
        }
    }
    if (matched_shards == 0) return error.NoWeightFiles;
    if (k.unknown > 0) return error.Hy4TensorUnknown;
    return total + embedCacheBytes(config, embed_bank);
}

/// The stored bytes `weights` holds: every tensor it keeps, as its shard headers size it, DFly2's when `mtp_on`.
pub fn residentLoadBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !?u64 {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return try residentLoadBytesFromCatalog(cat, config, load_vision, mtp_on);
    }
    var cat = try CheckpointCatalog.open(allocator, io, model_dir);
    defer cat.deinit();
    return try residentLoadBytesFromCatalog(&cat, config, load_vision, mtp_on);
}

/// The decoded blocks a load keeps beside its embedding bank where it gathers that bank on the host
/// (`hy4_stq.EmbedGather`): no GPU, as `Model` chooses.
fn embedCacheBytes(config: *const ModelConfig, embed_bank: bool) u64 {
    if (!embed_bank or !@import("../mlx.zig").noGpuBackend()) return 0;
    const stq = @import("hy4_stq.zig");
    return stq.EmbedGather.cacheBytes(config.hy4flash.?.dim, stq.EmbedGather.block_cache_bytes);
}

const BankPart = enum { trellis, scale };

const pad_prefix = @import("sushi_exl3").group_layout.pad_prefix;

/// An STQ bank the model decodes once at load and drops (`Model.denseOf`): absorbed MLA's `kv_b`, which the forward
/// slices by head (the embedding stays a bank, read by 128-id block). Null for every other tensor.
pub fn decodedAtLoad(key: []const u8) ?BankPart {
    const base = for ([_][]const u8{ ".trellis", ".suh", ".svh" }) |suffix| {
        if (std.mem.endsWith(u8, key, suffix)) break key[0 .. key.len - suffix.len];
    } else return null;
    if (!std.mem.endsWith(u8, base, ".self_attn.kv_b_proj")) return null;
    return if (std.mem.endsWith(u8, key, ".trellis")) .trellis else .scale;
}

fn keeps(key: []const u8, k: *Keep) bool {
    return keptWith(&k.config.hy4flash.?, k.config.expert_streaming, k.vision, k.dfly, key) catch {
        log.err("hy_v4_flash: the pack holds {s}, a tensor the release does not ship\n", .{key});
        k.unknown += 1;
        return false;
    };
}

/// Whether the catalog ships DFly2's layers (zero syscalls).
pub fn shipsHeadFromCatalog(catalog: *const CheckpointCatalog) bool {
    return catalog.hasPrefix("model.dfly_layers.0.");
}

/// Whether the pack ships DFly2's layers, which a load drafting with them reads.
/// Handles both indexed multi-shard packs and unindexed single-file packs via `CheckpointCatalog` fallback.
pub fn shipsHead(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) bool {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| return shipsHeadFromCatalog(cat);
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return false;
    defer dir.close(io);
    if (dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 << 20))) |raw| {
        defer allocator.free(raw);
        return std.mem.indexOf(u8, raw, "\"model.dfly_layers.0.") != null;
    } else |_| {}
    var cat = CheckpointCatalog.open(allocator, io, model_dir) catch return false;
    defer cat.deinit();
    return shipsHeadFromCatalog(&cat);
}

/// Pure in-memory streamed resident split over `catalog` (zero syscalls).
pub fn streamedSplitFromCatalog(catalog: *const CheckpointCatalog, config: *const ModelConfig) !model_weights.ResidentSplit {
    const c = &config.hy4flash.?;
    const want_vision = config.has_vision;
    const want_dfly = c.dfly.layers > 0;
    var trunk: u64 = 0;
    var mtp: u64 = 0;
    var vision_bytes: u64 = 0;
    var embed_bank = false;
    var unknown: usize = 0;
    var matched_shards: usize = 0;
    for (catalog.shards, 0..) |shard, si| {
        if (!catalog.uses_index and (!std.mem.startsWith(u8, shard.name, "model") or !std.mem.endsWith(u8, shard.name, ".safetensors")))
            continue;
        matched_shards += 1;
        for (catalog.shardTensors(@intCast(si))) |*entry| {
            const key = entry.name;
            if (std.mem.startsWith(u8, key, pad_prefix)) continue;
            const role = (census.roleOf(c, key) catch {
                log.err("hy_v4_flash: the pack holds {s}, a tensor the release does not ship\n", .{key});
                unknown += 1;
                continue;
            }).role;
            const bucket: ?*u64 = switch (role) {
                .routed_experts, .engram_table => null,
                .vision => if (want_vision) &vision_bytes else null,
                .dfly2 => if (want_dfly) &mtp else null,
                else => &trunk,
            };
            const dst = bucket orelse continue;
            if (std.mem.eql(u8, key, "model.embed_tokens.trellis")) embed_bank = true;
            dst.* += try entryHeldBytes(entry);
        }
    }
    if (matched_shards == 0) return error.NoWeightFiles;
    if (unknown > 0) return error.Hy4TensorUnknown;
    return .{ .trunk = trunk + embedCacheBytes(config, embed_bank), .mtp = mtp, .vision = vision_bytes };
}

/// What a streamed load of `config` keeps resident, for the preflight: the trunk as `weights` keeps it (the routed
/// banks and Engram's tables stay on SSD), DFly2 as the head (the planner drops it when the load does not draft), and the
/// tower as stored where the release ships one.
pub fn streamedSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig) !model_weights.ResidentSplit {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return streamedSplitFromCatalog(cat, config);
    }
    var cat = try CheckpointCatalog.open(allocator, io, model_dir);
    defer cat.deinit();
    return streamedSplitFromCatalog(&cat, config);
}

/// Whether a load keeps `key` resident. A streamed load reads the routed banks through the expert stream and Engram's
/// tables by row; the tower loads when asked; the DFly stages wait for their drafter.
pub fn kept(c: *const @import("hy4_config.zig").Config, streamed: bool, vision: bool, key: []const u8) !bool {
    return keptWith(c, streamed, vision, false, key);
}

/// `kept`, with DFly2's tensors kept when the load drafts with it (`drafterOn`).
pub fn keptWith(c: *const @import("hy4_config.zig").Config, streamed: bool, vision: bool, dfly: bool, key: []const u8) !bool {
    // The zero tensors a repack lays between pair-major trellises (docs/pack-format.md#tile-order): never loaded or billed.
    if (std.mem.startsWith(u8, key, pad_prefix)) return false;
    return switch ((try census.roleOf(c, key)).role) {
        // A streamed load reads the routed banks through the expert stream; Engram's tables are read by row from the
        // shards on every load, never held in memory.
        .routed_experts => !streamed,
        .engram_table => false,
        .vision => vision,
        .dfly2 => dfly,
        else => true,
    };
}

/// DIAGNOSTIC (`SUSHI_HY4_DFLY_PROBE=<tokens>[,<every>]`, `SUSHI_HY4_DFLY_PROBE_TEXT=<abs path>`, read once at load):
/// DFly2's teacher-forced acceptance on a load that keeps its drafter (`hy4_dfly.probe`), logged as `[dfly-probe]`.
pub fn warmUbench(allocator: std.mem.Allocator, xfm: *@import("../trunk.zig").Trunk, kv: @import("../kv_quant.zig").KVQuantConfig, tok: *@import("../text/tokenizer.zig").Tokenizer) void {
    const raw = std.c.getenv("SUSHI_HY4_DFLY_PROBE") orelse return;
    dflyProbe(allocator, xfm, kv, std.mem.sliceTo(raw, 0), tok) catch |err| log.warn("[dfly-probe] failed: {s}\n", .{@errorName(err)});
}

/// The prefill meter's mark (`arch/load.zig` `ubenchMark`): the model's state after its `_KV` tokens.
pub fn ubenchMark(xfm: *@import("../trunk.zig").Trunk) !bool {
    const st = &xfm.arch_state.hy4flash;
    const m = st.model orelse return false;
    const own: ?@import("hy4_model.zig").Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
    defer if (own) |l| l.end();
    st.ubench_mark = try m.mark();
    return true;
}

/// Back to the meter's mark, the forward's step with it.
pub fn ubenchRollback(xfm: *@import("../trunk.zig").Trunk, ctx: *@import("../trunk.zig").ForwardCtx) !void {
    const st = &xfm.arch_state.hy4flash;
    const m = st.model orelse return error.Hy4ModelMissing;
    const own: ?@import("hy4_model.zig").Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
    defer if (own) |l| l.end();
    const mk = &(st.ubench_mark orelse return error.Hy4PointMismatch);
    try m.rollbackTo(mk, &.{});
    ctx.cache.step = m.reqConst().pos;
}

/// Frees the meter's mark.
pub fn ubenchDropMark(xfm: *@import("../trunk.zig").Trunk) void {
    const st = &xfm.arch_state.hy4flash;
    if (st.ubench_mark) |*mk| {
        if (st.model) |m| {
            const own: ?@import("hy4_model.zig").Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
            defer if (own) |l| l.end();
            m.dropMark(mk);
        }
        st.ubench_mark = null;
    }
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
