//! Step-5-Preview loader (`arch.zig` `load` slot): reads checkpoint/STQ tensors classified by `step5_census.roleOf`,
//! keeping the non-routed text trunk resident, streaming routed experts on streamed loads, loading vision + projector
//! when requested, and skipping MTP layers `92..94` and unused `ssmax_s` in Phase 1. Unknown tensor names refuse load.
const std = @import("std");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const census = @import("step5_census.zig");
const step5_config = @import("step5_config.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const catalog_loader = @import("../arch/catalog_loader.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const ModelConfig = model.ModelConfig;

/// Net resident bytes held after `Model.initWith` transforms `entry` (F32 `sparse_indexer_w` is cached as BF16
/// in `fwd.Indexer.w_bf16`, and BF16 Q/K/V packed views drop their originals with zero net delta).
pub fn entryHeldBytes(entry: *const catalog_mod.TensorEntry) u64 {
    if (entry.dtype == .float32 and std.mem.endsWith(u8, entry.name, ".self_attn.sparse_indexer_w.weight")) {
        return entry.nbytes / 2;
    }
    return entry.nbytes;
}

const CatalogSpec = struct {
    pub const OwnConfig = step5_config.Config;
    pub const log_name = "step5_vl";
    pub const load_tag = "step5";
    pub const UnknownErr = error.Step5TensorUnknown;
    pub const ConfigMissingErr = error.Step5ConfigMissing;
    pub const index_head_markers: []const []const u8 = &.{ ".eh_proj.weight\"", ".eh_proj.trellis\"" };

    pub fn ownConfig(config: *const ModelConfig) ?*const OwnConfig {
        return step5_config.ofPtr(config);
    }

    pub fn hasMtpConfig(c: *const OwnConfig) bool {
        return c.num_nextn_predict_layers > 0;
    }

    pub fn drafterOn(config: *const ModelConfig) bool {
        return @import("arch.zig").drafterOn(config);
    }

    pub fn bucketOf(c: *const OwnConfig, key: []const u8) !catalog_loader.Bucket {
        return switch ((try census.roleOf(c, key)).role) {
            .ssmax_unused => .skip,
            .routed_expert => .routed_expert,
            .vision, .projector => .vision,
            .mtp => .mtp,
            else => .trunk,
        };
    }

    pub fn isTransientEntry(entry: *const catalog_mod.TensorEntry, config: *const ModelConfig) bool {
        if (!config.expert_streaming and std.mem.indexOf(u8, entry.name, ".mlp.switch_mlp.") != null) return true;
        // Dense BF16 Q/K/V weights are packed into `qkv_packed`/`kv_packed` on GPU and dropped during `Model.initWith`;
        // keep them out of shared WeightArena slabs so their pages unmap immediately on drop.
        if (entry.dtype == .bfloat16 and (std.mem.endsWith(u8, entry.name, ".self_attn.q_proj.weight") or
            std.mem.endsWith(u8, entry.name, ".self_attn.k_proj.weight") or
            std.mem.endsWith(u8, entry.name, ".self_attn.v_proj.weight"))) return true;
        if (std.mem.endsWith(u8, entry.name, ".self_attn.sparse_indexer_w.weight")) return true;
        return false;
    }

    pub fn entryHeldBytes(entry: *const catalog_mod.TensorEntry) !u64 {
        return @import("step5_load.zig").entryHeldBytes(entry);
    }

    pub fn shipsHeadFromCatalog(catalog: *const CheckpointCatalog) bool {
        for (catalog.tensors) |*entry| {
            if (std.mem.endsWith(u8, entry.name, ".eh_proj.weight") or std.mem.endsWith(u8, entry.name, ".eh_proj.trellis")) {
                return true;
            }
        }
        return false;
    }

    pub fn embedCacheBytes(config: *const ModelConfig, embed_bank: bool) u64 {
        if (!embed_bank or !@import("../tensor/api.zig").noGpuBackend()) return 0;
        const stq = @import("step5_stq.zig");
        return stq.EmbedGather.cacheBytes(step5_config.ofPtr(config).?.hidden_size, stq.EmbedGather.block_cache_bytes);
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

const UbenchSpec = struct {
    pub const arch_field = "step5";
    pub const state_mod = @import("step5_state.zig");
    pub const Model = @import("step5_model.zig").Model;
    pub const ModelMissingErr = error.Step5ModelMissing;
    pub const PointMismatchErr = error.Step5PointMismatch;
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

test "step5 load: streamed load keeps vision on by default and supports streamed MTP-3 on bf16_split and trellis_k4" {
    const model_load_settings = @import("../model_load/settings.zig");
    const admission = @import("../arch/config.zig");
    const config = ModelConfig{ .model_type = "step5_vl", .has_vision = true };
    try std.testing.expect(model_load_settings.visionDefaultOn(&config, true));
    try std.testing.expect(model_load_settings.coldLoadVision(&config, true));
    try std.testing.expect(!config.fact("no_mtp_head"));
    try std.testing.expect(config.fact("skips_mtp_weights_when_off"));
    try std.testing.expect(admission.streamedMtpHead(&config, .trellis_k4));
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

    const cfg_streamed = (ModelConfig{ .model_type = "step5_vl", .has_vision = true, .expert_streaming = true }).withOwnConfig(c);
    const split_load = try streamedSplitFromCatalog(&cat, &cfg_streamed);
    const split_cli = (try @import("arch.zig").memory_bill.catalogResidentSplit(a, &cat, &cfg_streamed, true, true, true, false)).?;
    // embed (32) + F32 sparse_indexer_w halved (64 / 2 = 32) = 64 trunk; ssmax_s excluded; routed excluded when streamed; vision = 16; mtp = 24.
    try std.testing.expectEqual(@as(u64, 64), split_load.trunk);
    try std.testing.expectEqual(@as(u64, 16), split_load.vision);
    try std.testing.expectEqual(@as(u64, 24), split_load.mtp);
    try std.testing.expectEqual(split_load, split_cli);

    // Resident mode adds routed expert bank (64 B): load residentLoadBytesFromCatalog matches CLI catalogResidentSplit sum.
    const cfg_res = (ModelConfig{ .model_type = "step5_vl", .has_vision = true, .expert_streaming = false }).withOwnConfig(c);
    for ([_]bool{ false, true }) |vis| for ([_]bool{ false, true }) |mtp_on| {
        const res_load = try residentLoadBytesFromCatalog(&cat, &cfg_res, vis, mtp_on);
        const res_cli = (try @import("arch.zig").memory_bill.catalogResidentSplit(a, &cat, &cfg_res, false, vis, mtp_on, false)).?;
        try std.testing.expectEqual(res_load, res_cli.trunk + res_cli.vision + res_cli.mtp);
    };
}

test "L9 differential parity: SIMD f32SliceToBf16Rne matches scalar RNE across NaN, Inf, subnormals, ties, overflow, and tail lengths" {
    const step5_model = @import("step5_model.zig");
    const scalarRne = struct {
        fn f(v: f32) u16 {
            const bits: u32 = @bitCast(v);
            if ((bits & 0x7f80_0000) == 0x7f80_0000) {
                const low = bits & 0x007f_ffff;
                return @truncate((bits >> 16) | (if (low != 0) @as(u32, 0x0040) else 0));
            }
            const lsb = (bits >> 16) & 1;
            const rounded = bits +% (0x7fff + lsb);
            return @truncate(rounded >> 16);
        }
    }.f;

    const edge_bits = [_]u32{
        0x0000_0000, 0x8000_0000, // +0, -0
        0x0000_0001, 0x0000_7fff, 0x0000_8000, 0x0000_8001, // subnormal ties (even LSB)
        0x0001_7fff, 0x0001_8000, 0x0001_8001, // subnormal ties (odd LSB)
        0x8000_7fff, 0x8000_8000, 0x8001_8000, // negative subnormal ties
        0x3f80_0000, 0x3f80_7fff, 0x3f80_8000, 0x3f80_8001, // 1.0 ties (even LSB)
        0x3f81_7fff, 0x3f81_8000, 0x3f81_8001, // odd LSB ties
        0xbf80_8000, 0xbf81_8000, // negative normal ties
        0x7f7f_7fff, 0x7f7f_8000, 0x7f7f_ffff, // max finite -> overflow to +Inf
        0xff7f_7fff, 0xff7f_8000, 0xff7f_ffff, // -max finite -> overflow to -Inf
        0x7f80_0000, 0xff80_0000, // +Inf, -Inf
        0x7f80_0001, 0x7f80_7fff, 0x7f80_ffff, 0x7fc0_0000, 0x7fff_ffff, // +sNaN/+qNaN
        0xff80_0001, 0xff80_ffff, 0xffc0_0000, 0xffff_ffff, // -sNaN/-qNaN
    };

    // 1. All lengths 0..edge_bits.len (exercises empty, tail-only, exact multiples of 8, and unaligned dst).
    var src_edge: [edge_bits.len]f32 = undefined;
    for (edge_bits, 0..) |b, i| src_edge[i] = @bitCast(b);
    var dst_raw: [edge_bits.len * 2 + 2]u8 = undefined;
    for (0..edge_bits.len + 1) |len| {
        const dst = std.mem.bytesAsSlice(u16, dst_raw[1 .. 1 + len * 2]); // intentionally align(1)
        step5_model.f32SliceToBf16Rne(dst, src_edge[0..len]);
        for (0..len) |i| {
            try std.testing.expectEqual(scalarRne(src_edge[i]), dst[i]);
        }
    }

    // 2. Broad PRNG differential sweep (4099 elements, non-multiple of 8).
    const a = std.testing.allocator;
    const n: usize = 4099;
    const src = try a.alloc(f32, n);
    defer a.free(src);
    const got = try a.alloc(u16, n);
    defer a.free(got);
    var rng = std.Random.DefaultPrng.init(0xbf16_2026);
    for (src) |*v| v.* = @bitCast(rng.random().int(u32));
    step5_model.f32SliceToBf16Rne(got, src);
    for (src, got) |v, g| {
        try std.testing.expectEqual(scalarRne(v), g);
    }
}
