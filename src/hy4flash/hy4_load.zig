//! Hy4.1-Flash's own load (the `load` slot of `arch.zig`): the release's tensors read by name, as stored, each placed by
//! the census (`hy4_census.roleOf`). A streamed load leaves the routed banks to the expert stream; the vision tower
//! loads when asked; the DFly2.1 stages wait for their drafter. A name the census does not know refuses the load.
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
