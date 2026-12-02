//! Step-5-Preview loader (`arch.zig` `load` slot): reads checkpoint/STQ tensors classified by `step5_census.roleOf`,
//! keeping the non-routed text trunk resident, streaming routed experts on streamed loads, loading vision + projector
//! when requested, and skipping MTP layers `92..94` and unused `ssmax_s` in Phase 1. Unknown tensor names refuse load.
const std = @import("std");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const log = @import("../log.zig");
const census = @import("step5_census.zig");
const step5_config = @import("step5_config.zig");
const weights_where = @import("../weights_where.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const ModelConfig = model.ModelConfig;

const pad_prefix = @import("sushi_exl3").group_layout.pad_prefix;

const Keep = struct { config: *const ModelConfig, vision: bool, mtp: bool, unknown: usize = 0 };

fn isTransientEntry(entry: *const catalog_mod.TensorEntry, k: *Keep) bool {
    if (!k.config.expert_streaming and std.mem.indexOf(u8, entry.name, ".mlp.switch_mlp.") != null) return true;
    // Dense BF16 Q/K/V weights are packed into `qkv_packed`/`kv_packed` on GPU and dropped during `Model.initWith`;
    // keep them out of shared WeightArena slabs so their pages unmap immediately on drop.
    if (entry.dtype == .bfloat16 and (std.mem.endsWith(u8, entry.name, ".self_attn.q_proj.weight") or
        std.mem.endsWith(u8, entry.name, ".self_attn.k_proj.weight") or
        std.mem.endsWith(u8, entry.name, ".self_attn.v_proj.weight"))) return true;
    if (std.mem.endsWith(u8, entry.name, ".self_attn.sparse_indexer_w.weight")) return true;
    return false;
}

/// Net resident bytes held after `Model.initWith` transforms `entry` (F32 `sparse_indexer_w` is cached as BF16
/// in `fwd.Indexer.w_bf16`, and BF16 Q/K/V packed views drop their originals with zero net delta).
/// Delegates to `arch.memory_bill.entryHeldBytes` as the single source of truth so host-tier `arch.memory_bill`
/// stays MLX-free while loader and bill accounting never drift.
pub fn entryHeldBytes(entry: *const catalog_mod.TensorEntry) u64 {
    const mb = @import("arch.zig").memory_bill;
    if (comptime @hasDecl(mb, "entryHeldBytes")) return mb.entryHeldBytes(entry);
    if (entry.dtype == .float32 and std.mem.endsWith(u8, entry.name, ".self_attn.sparse_indexer_w.weight")) {
        return entry.nbytes / 2;
    }
    return entry.nbytes;
}

pub fn weightsFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool) !model_weights.Weights {
    var k: Keep = .{ .config = config, .vision = load_vision and config.has_vision, .mtp = @import("arch.zig").drafterOn(config) };
    var w = try weights_where.loadWhereFromCatalogWithTransient("step5", allocator, catalog, &k, keeps, isTransientEntry);
    errdefer w.deinit();
    if (k.unknown > 0) return error.Step5TensorUnknown;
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

/// The stored bytes `weights` holds, computed purely in memory from `catalog` (zero syscalls).
pub fn residentLoadBytesFromCatalog(catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !u64 {
    const c = config.step5 orelse return error.Step5ConfigMissing;
    var k: Keep = .{ .config = config, .vision = load_vision and config.has_vision, .mtp = mtp_on and c.num_nextn_predict_layers > 0 };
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
            total +|= entryHeldBytes(entry);
        }
    }
    if (matched_shards == 0) return error.NoWeightFiles;
    if (k.unknown > 0) return error.Step5TensorUnknown;
    return total +| embedCacheBytes(config, embed_bank);
}

pub fn residentLoadBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !?u64 {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return try residentLoadBytesFromCatalog(cat, config, load_vision, mtp_on);
    }
    var cat = try CheckpointCatalog.open(allocator, io, model_dir);
    defer cat.deinit();
    return try residentLoadBytesFromCatalog(&cat, config, load_vision, mtp_on);
}

fn embedCacheBytes(config: *const ModelConfig, embed_bank: bool) u64 {
    if (!embed_bank or !@import("../mlx.zig").noGpuBackend()) return 0;
    const stq = @import("step5_stq.zig");
    return stq.EmbedGather.cacheBytes(config.step5.?.hidden_size, stq.EmbedGather.block_cache_bytes);
}

fn keeps(key: []const u8, k: *Keep) bool {
    return keptWith(&k.config.step5.?, k.config.expert_streaming, k.vision, k.mtp, key) catch {
        log.err("step5_vl: the pack holds {s}, a tensor the release does not ship\n", .{key});
        k.unknown += 1;
        return false;
    };
}

/// Whether `catalog` ships Step-5 MTP layers (`eh_proj.{weight,trellis}` exists only on MTP layers).
pub fn shipsHeadFromCatalog(catalog: *const CheckpointCatalog) bool {
    for (catalog.tensors) |*entry| {
        if (std.mem.endsWith(u8, entry.name, ".eh_proj.weight") or std.mem.endsWith(u8, entry.name, ".eh_proj.trellis")) {
            return true;
        }
    }
    return false;
}

/// Whether the pack in `model_dir` ships Step-5 MTP weights (handles both indexed multi-shard packs and single-file fixtures).
pub fn shipsHead(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) bool {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| return shipsHeadFromCatalog(cat);
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return false;
    defer dir.close(io);
    if (dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 << 20))) |raw| {
        defer allocator.free(raw);
        return std.mem.indexOf(u8, raw, ".eh_proj.weight\"") != null or std.mem.indexOf(u8, raw, ".eh_proj.trellis\"") != null;
    } else |_| {}
    var cat = CheckpointCatalog.open(allocator, io, model_dir) catch return false;
    defer cat.deinit();
    return shipsHeadFromCatalog(&cat);
}

/// Pure in-memory streamed resident split over `catalog` (zero syscalls).
pub fn streamedSplitFromCatalog(catalog: *const CheckpointCatalog, config: *const ModelConfig) !model_weights.ResidentSplit {
    const c = &config.step5.?;
    const want_vision = config.has_vision;
    const want_mtp = c.num_nextn_predict_layers > 0;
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
                log.err("step5_vl: the pack holds {s}, a tensor the release does not ship\n", .{key});
                unknown += 1;
                continue;
            }).role;
            const bucket: ?*u64 = switch (role) {
                .routed_expert, .ssmax_unused => null,
                .vision, .projector => if (want_vision) &vision_bytes else null,
                .mtp => if (want_mtp) &mtp else null,
                else => &trunk,
            };
            const dst = bucket orelse continue;
            if (std.mem.eql(u8, key, "model.embed_tokens.trellis")) embed_bank = true;
            dst.* +|= entryHeldBytes(entry);
        }
    }
    if (matched_shards == 0) return error.NoWeightFiles;
    if (unknown > 0) return error.Step5TensorUnknown;
    return .{ .trunk = trunk +| embedCacheBytes(config, embed_bank), .mtp = mtp, .vision = vision_bytes };
}

/// What a streamed load of `config` keeps resident, for preflight sizing.
pub fn streamedSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig) !model_weights.ResidentSplit {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return streamedSplitFromCatalog(cat, config);
    }
    var cat = try CheckpointCatalog.open(allocator, io, model_dir);
    defer cat.deinit();
    return streamedSplitFromCatalog(&cat, config);
}

/// Whether a load keeps `key` resident without MTP (`keptWith(..., false, key)`).
pub fn kept(c: *const step5_config.Config, streamed: bool, vision: bool, key: []const u8) !bool {
    return keptWith(c, streamed, vision, false, key);
}

/// Whether a load keeps `key` resident: routed experts stream when `streamed`, vision + projector follow `vision`,
/// MTP layers `num_hidden_layers..total` follow `mtp`, and unused `ssmax_s` is always excluded.
pub fn keptWith(c: *const step5_config.Config, streamed: bool, vision: bool, mtp: bool, key: []const u8) !bool {
    if (std.mem.startsWith(u8, key, pad_prefix)) return false;
    return switch ((try census.roleOf(c, key)).role) {
        .routed_expert => !streamed,
        .vision, .projector => vision,
        .mtp => mtp,
        .ssmax_unused => false,
        else => true,
    };
}

/// The prefill meter's mark (`arch/load.zig` `ubenchMark`).
pub fn ubenchMark(xfm: *@import("../trunk.zig").Trunk) !bool {
    const st = &xfm.arch_state.step5;
    const m = st.model orelse return false;
    const own: ?@import("step5_model.zig").Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
    defer if (own) |l| l.end();
    st.ubench_mark = try m.mark();
    return true;
}

pub fn ubenchRollback(xfm: *@import("../trunk.zig").Trunk, ctx: *@import("../trunk.zig").ForwardCtx) !void {
    const st = &xfm.arch_state.step5;
    const m = st.model orelse return error.Step5ModelMissing;
    const own: ?@import("step5_model.zig").Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
    defer if (own) |l| l.end();
    const mk = &(st.ubench_mark orelse return error.Step5PointMismatch);
    try m.rollbackTo(mk, &.{});
    ctx.cache.step = m.reqConst().pos;
}

pub fn ubenchDropMark(xfm: *@import("../trunk.zig").Trunk) void {
    const st = &xfm.arch_state.step5;
    if (st.ubench_mark) |*mk| {
        if (st.model) |m| {
            const own: ?@import("step5_model.zig").Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
            defer if (own) |l| l.end();
            m.dropMark(mk);
        }
        st.ubench_mark = null;
    }
}

test "step5 load: release resident bytes across all 2,449 tensors match census (streamed, resident, vision)" {
    const c = try step5_config.parseText(@import("step5_fixtures.zig").config);
    var sums: [2]u64 = .{ 0, 0 };
    var tower: u64 = 0;
    var count: usize = 0;
    var lines = std.mem.tokenizeScalar(u8, @import("step5_fixtures.zig").tensors, '\n');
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
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2449), count);
    // Streamed non-routed text trunk (~25.75 GiB), resident adds 1089.00 GiB routed experts, tower adds 3.69 GiB.
    try std.testing.expect(sums[0] > 27_000_000_000 and sums[0] < 28_000_000_000);
    try std.testing.expectEqual(@as(u64, 88 * 352 * 3 * 1536 * 4096 * 2), sums[1] - sums[0]);
    try std.testing.expect(tower > 3_900_000_000 and tower < 4_000_000_000);
}

test "step5 load: streamed load keeps vision on by default and supports streamed MTP-3 on bf16_split and exl3_k4" {
    const model_load_settings = @import("../model_load/settings.zig");
    const admission = @import("../arch/admission.zig");
    const config = ModelConfig{ .model_type = "step5_vl", .has_vision = true };
    try std.testing.expect(model_load_settings.visionDefaultOn(&config, true));
    try std.testing.expect(model_load_settings.coldLoadVision(&config, true));
    try std.testing.expect(!config.fact("no_mtp_head"));
    try std.testing.expect(config.fact("skips_mtp_weights_when_off"));
    try std.testing.expect(admission.streamedMtpHead(&config, .exl3_k4));
    try std.testing.expect(admission.streamedMtpHead(&config, .bf16_split));
    try std.testing.expect(!admission.streamedMtpHead(&config, .mxfp4_individual));
}

test "step5 load: streamedSplitFromCatalog, residentLoadBytesFromCatalog, and arch.memory_bill.catalogResidentSplit agree" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const c = try step5_config.parseText(@import("step5_fixtures.zig").config);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // Build one tiny synthetic indexed checkpoint containing trunk, F32 sparse_indexer_w (halved to BF16 on load),
    // unused ssmax_s, routed expert bank, vision conv1, and MTP layer 92.
    const hdr =
        \\{"model.embed_tokens.weight":{"dtype":"BF16","shape":[16],"data_offsets":[0,32]},
        \\"model.layers.3.self_attn.sparse_indexer_w.weight":{"dtype":"F32","shape":[16],"data_offsets":[32,96]},
        \\"model.layers.3.self_attn.ssmax_s":{"dtype":"F32","shape":[4],"data_offsets":[96,112]},
        \\"model.layers.3.moe.gate_proj.weight":{"dtype":"BF16","shape":[2,4,4],"data_offsets":[112,176]},
        \\"vision_model.conv1.weight":{"dtype":"BF16","shape":[8],"data_offsets":[176,192]},
        \\"model.layers.92.eh_proj.weight":{"dtype":"BF16","shape":[12],"data_offsets":[192,216]}}
    ;
    const payload_len: usize = 216;
    var raw = try a.alloc(u8, 8 + hdr.len + payload_len);
    defer a.free(raw);
    std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
    @memcpy(raw[8..][0..hdr.len], hdr);
    @memset(raw[8 + hdr.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = raw });
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data =
        \\{"weight_map":{
        \\"model.embed_tokens.weight":"model-00001-of-00001.safetensors",
        \\"model.layers.3.self_attn.sparse_indexer_w.weight":"model-00001-of-00001.safetensors",
        \\"model.layers.3.self_attn.ssmax_s":"model-00001-of-00001.safetensors",
        \\"model.layers.3.moe.gate_proj.weight":"model-00001-of-00001.safetensors",
        \\"vision_model.conv1.weight":"model-00001-of-00001.safetensors",
        \\"model.layers.92.eh_proj.weight":"model-00001-of-00001.safetensors"}}
        ,
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var cat = try CheckpointCatalog.open(a, io, dir_path);
    defer cat.deinit();

    const cfg_streamed: ModelConfig = .{ .model_type = "step5_vl", .step5 = c, .has_vision = true, .expert_streaming = true };
    const split_load = try streamedSplitFromCatalog(&cat, &cfg_streamed);
    const split_cli = (try @import("arch.zig").memory_bill.catalogResidentSplit(a, &cat, &cfg_streamed, true, true, true, false)).?;
    // embed (32) + F32 sparse_indexer_w halved (64 / 2 = 32) = 64 trunk; ssmax_s excluded; routed excluded when streamed; vision = 16; mtp = 24.
    try std.testing.expectEqual(@as(u64, 64), split_load.trunk);
    try std.testing.expectEqual(@as(u64, 16), split_load.vision);
    try std.testing.expectEqual(@as(u64, 24), split_load.mtp);
    try std.testing.expectEqual(split_load, split_cli);

    // Resident mode adds routed expert bank (64 B): load residentLoadBytesFromCatalog matches CLI catalogResidentSplit sum.
    const cfg_res: ModelConfig = .{ .model_type = "step5_vl", .step5 = c, .has_vision = true, .expert_streaming = false };
    for ([_]bool{ false, true }) |vis| for ([_]bool{ false, true }) |mtp_on| {
        const res_load = try residentLoadBytesFromCatalog(&cat, &cfg_res, vis, mtp_on);
        const res_cli = (try @import("arch.zig").memory_bill.catalogResidentSplit(a, &cat, &cfg_res, false, vis, mtp_on, false)).?;
        try std.testing.expectEqual(res_load, res_cli.trunk + res_cli.vision + res_cli.mtp);
    };
}
