//! Host-tier unit tests for DeepSeek-V4.1 dynamic vision (`--vision-dynamic`):
//! - `Parts.vision_bias` vs `Parts.vision_tower` split and resident split accounting
//! - `has_vision_weights` missing-weights degradation
//! - `vision_attach_bytes` exact affine-8 (incl. transient `aligner.w1`) vs `--vision-bf16` footprints
//! - `.tp_vision_rank0_only = true` fact and `tpConfigDigest()` cross-rank compatibility
const std = @import("std");
const testing = std.testing;
const arch_config = @import("../arch/config.zig");
const arch_media = @import("../arch/media.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const expert_io = @import("../expert_io_types.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_media = @import("dsv41_media.zig");
const dsv41_source = @import("dsv41_source.zig");

fn makeReleaseConfig() !model.ModelConfig {
    const own = try dsv41_config.parseText(dsv41_config.release_config);
    var cfg: model.ModelConfig = .{
        .model_type = "deepseek_v41",
        .has_vision = true,
        .vocab_size = own.vocab,
        .hidden_size = own.dim,
        .num_hidden_layers = own.layers,
        .num_attention_heads = own.heads,
        .moe_intermediate_size = own.moe_inter,
        .num_experts = own.experts,
        .num_experts_per_tok = own.top_k,
    };
    cfg.setOwnConfig(own);
    return cfg;
}

fn writeSafetensorsShard(
    dir: std.Io.Dir,
    name: []const u8,
    tensors: []const struct { key: []const u8, dtype: []const u8, shape: []const u64, nbytes: usize },
) !void {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(testing.allocator);
    var total: usize = 0;
    try header.append(testing.allocator, '{');
    for (tensors, 0..) |t, i| {
        if (i > 0) try header.append(testing.allocator, ',');
        try header.appendSlice(testing.allocator, "\"");
        try header.appendSlice(testing.allocator, t.key);
        try header.appendSlice(testing.allocator, "\":{\"dtype\":\"");
        try header.appendSlice(testing.allocator, t.dtype);
        try header.appendSlice(testing.allocator, "\",\"shape\":[");
        for (t.shape, 0..) |d, di| {
            if (di > 0) try header.append(testing.allocator, ',');
            var dbuf: [32]u8 = undefined;
            try header.appendSlice(testing.allocator, try std.fmt.bufPrint(&dbuf, "{d}", .{d}));
        }
        var obuf: [64]u8 = undefined;
        try header.appendSlice(testing.allocator, try std.fmt.bufPrint(&obuf, "],\"data_offsets\":[{d},{d}]}}", .{ total, total + t.nbytes }));
        total += t.nbytes;
    }
    try header.append(testing.allocator, '}');
    const file = try testing.allocator.alloc(u8, 8 + header.items.len + total);
    defer testing.allocator.free(file);
    std.mem.writeInt(u64, file[0..8], header.items.len, .little);
    @memcpy(file[8..][0..header.items.len], header.items);
    @memset(file[8 + header.items.len ..], 0);
    try dir.writeFile(testing.io, .{ .sub_path = name, .data = file });
}

test "dsv41 dynamic vision: Parts splits vision_bias (resident on trunk) from vision_tower (detachable)" {
    // Role classification & filter predicates.
    const tower_keys = [_][]const u8{
        "vision.patch_embed.proj.weight",
        "vision.blocks.0.attn.wqkv.weight",
        "vision.norm.weight",
        "aligner.w1.weight",
        "aligner.w2.bias",
        "image_start",
        "image_end",
        "image_newline",
    };
    for (tower_keys) |k| {
        try testing.expectEqual(dsv41_source.Role.vision_tower, dsv41_source.roleOf(k));
        try testing.expect(dsv41_source.isVisionKey(k));
        try testing.expect(dsv41_source.isVisionTowerKey(k));
        try testing.expect(!dsv41_source.isVisionBiasKey(k));
        try testing.expect(dsv41_source.keeps(k, .{ .vision_tower = true }));
        try testing.expect(!dsv41_source.keeps(k, .{ .vision_bias = true }));
        try testing.expect(!dsv41_source.keeps(k, .{}));
    }

    const bias_key = "layers.17.ffn.gate.bias_vl";
    try testing.expectEqual(dsv41_source.Role.vision_bias, dsv41_source.roleOf(bias_key));
    try testing.expect(dsv41_source.isVisionKey(bias_key));
    try testing.expect(!dsv41_source.isVisionTowerKey(bias_key));
    try testing.expect(dsv41_source.isVisionBiasKey(bias_key));
    try testing.expect(dsv41_source.keeps(bias_key, .{ .vision_bias = true }));
    try testing.expect(!dsv41_source.keeps(bias_key, .{ .vision_tower = true }));
    try testing.expect(!dsv41_source.keeps(bias_key, .{}));

    // DSpark stage bias_vl stays excluded under all part combinations.
    try testing.expectEqual(dsv41_source.Role.dspark_vision_bias, dsv41_source.roleOf("mtp.0.ffn.gate.bias_vl"));
    try testing.expect(!dsv41_source.keeps("mtp.0.ffn.gate.bias_vl", .{ .dspark = true, .vision_tower = true, .vision_bias = true }));

    // Resident split accounting separates detachable tower from permanently resident bias_vl.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeSafetensorsShard(tmp.dir, "model-00001-of-00001.safetensors", &.{
        .{ .key = "embed.weight", .dtype = "U8", .shape = &.{20_000}, .nbytes = 20_000 },
        .{ .key = "layers.3.ffn.gate.bias_vl", .dtype = "F32", .shape = &.{384}, .nbytes = 1536 },
        .{ .key = "vision.patch_embed.proj.weight", .dtype = "BF16", .shape = &.{ 16, 588 }, .nbytes = 16 * 588 * 2 },
        .{ .key = "aligner.w1.weight", .dtype = "BF16", .shape = &.{ 128, 256 }, .nbytes = 128 * 256 * 2 },
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    var cat = try catalog_mod.CheckpointCatalog.open(testing.allocator, testing.io, root);
    defer cat.deinit();

    const text_only = try dsv41_source.streamedSplitFromCatalogWithParts(testing.allocator, &cat, false, false, false, false, null);
    const dynamic_or_rank1 = try dsv41_source.streamedSplitFromCatalogWithParts(testing.allocator, &cat, false, false, true, false, null);
    const resident_rank0 = try dsv41_source.streamedSplitFromCatalogWithParts(testing.allocator, &cat, false, true, true, false, null);

    try testing.expectEqual(@as(u64, 0), text_only.vision);
    try testing.expectEqual(@as(u64, 0), dynamic_or_rank1.vision);
    try testing.expectEqual(model_weights.WeightArena.plannedMappedBytes(&.{20_000}), text_only.trunk);
    try testing.expectEqual(model_weights.WeightArena.plannedMappedBytes(&.{ 20_000, 1536 }), dynamic_or_rank1.trunk);
    try testing.expectEqual(dynamic_or_rank1.trunk, resident_rank0.trunk);
    try testing.expectEqual(
        expert_io.pageRoundUp(16 * 588 * 2) + dsv41_config.visionQuantizedHeldBytes(128, 256),
        resident_rank0.vision,
    );
}

test "dsv41 dynamic vision: has_vision_weights and vision_attach_bytes degrade cleanly when tower weights are missing" {
    const cfg = try makeReleaseConfig();

    // Missing vision tower (even when trunk + bias_vl are present).
    var tmp_missing = testing.tmpDir(.{});
    defer tmp_missing.cleanup();
    try writeSafetensorsShard(tmp_missing.dir, "model-00001-of-00001.safetensors", &.{
        .{ .key = "embed.weight", .dtype = "BF16", .shape = &.{ 8, 8 }, .nbytes = 128 },
        .{ .key = "layers.0.ffn.gate.bias_vl", .dtype = "F32", .shape = &.{384}, .nbytes = 1536 },
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_missing = path_buf[0..try tmp_missing.dir.realPath(testing.io, &path_buf)];
    var cat_missing = try catalog_mod.CheckpointCatalog.open(testing.allocator, testing.io, root_missing);
    defer cat_missing.deinit();

    try testing.expect(!dsv41_media.hasVisionWeights(&cat_missing, &cfg));
    try testing.expect(!arch_media.hasVisionWeights(&cat_missing, &cfg));
    try testing.expectEqual(@as(?u64, null), dsv41_media.visionAttachBytes(&cat_missing, &cfg, false));
    try testing.expectEqual(@as(?u64, null), dsv41_media.visionAttachBytes(&cat_missing, &cfg, true));
    try testing.expectEqual(@as(?u64, null), arch_media.visionAttachBytes(&cat_missing, &cfg, false));

    // Present vision tower: returns true and non-null attach bytes (excluding bias_vl).
    var tmp_present = testing.tmpDir(.{});
    defer tmp_present.cleanup();
    try writeSafetensorsShard(tmp_present.dir, "model-00001-of-00001.safetensors", &.{
        .{ .key = "layers.0.ffn.gate.bias_vl", .dtype = "F32", .shape = &.{384}, .nbytes = 1536 },
        .{ .key = "vision.patch_embed.proj.weight", .dtype = "BF16", .shape = &.{ 16, 588 }, .nbytes = 16 * 588 * 2 },
        .{ .key = "vision.blocks.0.attn.wqkv.weight", .dtype = "BF16", .shape = &.{ 384, 256 }, .nbytes = 384 * 256 * 2 },
        .{ .key = "vision.blocks.1.attn.wqkv.weight", .dtype = "BF16", .shape = &.{ 384, 256 }, .nbytes = 384 * 256 * 2 },
        .{ .key = "aligner.w1.weight", .dtype = "BF16", .shape = &.{ 256, 512 }, .nbytes = 256 * 512 * 2 },
    });
    const root_present = path_buf[0..try tmp_present.dir.realPath(testing.io, &path_buf)];
    var cat_present = try catalog_mod.CheckpointCatalog.open(testing.allocator, testing.io, root_present);
    defer cat_present.deinit();

    try testing.expect(dsv41_media.hasVisionWeights(&cat_present, &cfg));
    try testing.expect(arch_media.hasVisionWeights(&cat_present, &cfg));

    const want_q8 =
        model_weights.WeightArena.plannedMappedBytes(&.{16 * 588 * 2}) +
        2 * dsv41_config.visionQuantizedHeldBytes(384, 256) +
        dsv41_config.visionQuantizedHeldBytes(256, 512) +
        expert_io.pageRoundUp(256 * 512 * 2) +
        2 * expert_io.pageRoundUp(384 * 256 * 2); // all 3 tiny matrices share one 64 MiB transient batch
    const want_bf16 = model_weights.WeightArena.plannedMappedBytes(&.{
        16 * 588 * 2,
        384 * 256 * 2,
        384 * 256 * 2,
        256 * 512 * 2,
    });
    try testing.expectEqual(@as(?u64, want_q8), arch_media.visionAttachBytes(&cat_present, &cfg, false));
    try testing.expectEqual(@as(?u64, want_bf16), arch_media.visionAttachBytes(&cat_present, &cfg, true));
}

test "dsv41 dynamic vision: vision_attach_bytes matches release ~595 MB affine-8 and ~970 MB bf16 footprints" {
    const cfg = try makeReleaseConfig();
    const own = dsv41_config.ofPtr(&cfg).?;
    const v = own.vision.?;

    // Synthesize a zero-I/O in-memory CheckpointCatalog with exact release vision tensor shapes.
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    var entries: std.ArrayList(catalog_mod.TensorEntry) = .empty;
    defer entries.deinit(testing.allocator);

    const addEntry = struct {
        fn f(
            alloc: std.mem.Allocator,
            str_alloc: std.mem.Allocator,
            list: *std.ArrayList(catalog_mod.TensorEntry),
            name: []const u8,
            shape: []const u64,
        ) !void {
            var sh: [catalog_mod.MAX_DIMS]u64 = @splat(0);
            var elems: u64 = 1;
            for (shape, 0..) |d, i| {
                sh[i] = d;
                elems *= d;
            }
            try list.append(alloc, .{
                .name = try str_alloc.dupe(u8, name),
                .shard_idx = 0,
                .wire_dtype = .bf16,
                .dtype = .bfloat16,
                .shape = sh,
                .ndim = @intCast(shape.len),
                .rel_offset = 0,
                .file_offset = 0,
                .nbytes = elems * 2,
            });
        }
    }.f;

    const d: u64 = v.hidden;
    const feat: u64 = 3 * @as(u64, v.patch) * v.patch;
    const fold: u64 = d * v.downsample * v.downsample;
    try addEntry(testing.allocator, aa, &entries, "vision.patch_embed.proj.weight", &.{ d, feat });
    try addEntry(testing.allocator, aa, &entries, "vision.patch_embed.proj.bias", &.{d});
    for (0..v.layers) |i| {
        var buf: [96]u8 = undefined;
        try addEntry(testing.allocator, aa, &entries, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.norm1.weight", .{i}), &.{d});
        try addEntry(testing.allocator, aa, &entries, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.norm2.weight", .{i}), &.{d});
        try addEntry(testing.allocator, aa, &entries, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wqkv.weight", .{i}), &.{ 3 * d, d });
        try addEntry(testing.allocator, aa, &entries, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wqkv.bias", .{i}), &.{3 * d});
        try addEntry(testing.allocator, aa, &entries, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wo.weight", .{i}), &.{ d, d });
        try addEntry(testing.allocator, aa, &entries, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wo.bias", .{i}), &.{d});
        try addEntry(testing.allocator, aa, &entries, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.mlp.w1.weight", .{i}), &.{ 2 * @as(u64, v.inter), d });
        try addEntry(testing.allocator, aa, &entries, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.mlp.w2.weight", .{i}), &.{ d, v.inter });
    }
    try addEntry(testing.allocator, aa, &entries, "vision.norm.weight", &.{d});
    try addEntry(testing.allocator, aa, &entries, "aligner.w1.weight", &.{ own.dim, fold });
    try addEntry(testing.allocator, aa, &entries, "aligner.w1.bias", &.{own.dim});
    try addEntry(testing.allocator, aa, &entries, "aligner.w2.weight", &.{ own.dim, own.dim });
    try addEntry(testing.allocator, aa, &entries, "aligner.w2.bias", &.{own.dim});
    try addEntry(testing.allocator, aa, &entries, "image_start", &.{own.dim});
    try addEntry(testing.allocator, aa, &entries, "image_end", &.{own.dim});
    try addEntry(testing.allocator, aa, &entries, "image_newline", &.{own.dim});
    // Also add all 40 trunk vision_bias tensors to verify they are excluded from vision_attach_bytes.
    for (0..own.layers) |li| {
        var buf: [96]u8 = undefined;
        try addEntry(testing.allocator, aa, &entries, try std.fmt.bufPrint(&buf, "layers.{d}.ffn.gate.bias_vl", .{li}), &.{own.experts});
    }

    var shards = [_]catalog_mod.ShardMeta{.{
        .name = "model-00001-of-00001.safetensors",
        .file_size = 2 << 30,
        .data_start = 0,
        .meta = &.{},
        .tensor_start = 0,
        .tensor_count = @intCast(entries.items.len),
    }};
    var cat = catalog_mod.CheckpointCatalog{
        .arena = std.heap.ArenaAllocator.init(testing.allocator),
        .dir_path = "/virtual",
        .uses_index = true,
        .shards = &shards,
        .tensors = entries.items,
    };
    defer cat.by_name.deinit(testing.allocator);
    defer cat.arena.deinit();
    for (entries.items, 0..) |e, idx| {
        try cat.by_name.put(testing.allocator, e.name, @intCast(idx));
    }

    try testing.expect(arch_media.hasVisionWeights(&cat, &cfg));
    const q8_bytes = arch_media.visionAttachBytes(&cat, &cfg, false).?;
    const bf16_bytes = arch_media.visionAttachBytes(&cat, &cfg, true).?;

    // Release DSv4.1: ~595 MB affine-8 (incl. 94.4 MB transient aligner.w1) vs ~970 MB --vision-bf16.
    const mb: u64 = 1_000_000;
    try testing.expect(q8_bytes >= 585 * mb and q8_bytes <= 615 * mb);
    try testing.expect(bf16_bytes >= 960 * mb and bf16_bytes <= 985 * mb);
    try testing.expect(q8_bytes < bf16_bytes);

    // Under TP2 (`tp_vision_rank0_only = true`), rank 0 bills the full attach footprint while
    // follower rank > 0 bills 0 B (keeps 60 KB `vision_bias` + `follower_media`, never attaches tower).
    var rank0_tp = cfg;
    rank0_tp.tp = .{ .rank = 0, .size = 2 };
    var rank1_tp = cfg;
    rank1_tp.tp = .{ .rank = 1, .size = 2 };
    try testing.expectEqual(@as(?u64, q8_bytes), arch_media.visionAttachBytes(&cat, &rank0_tp, false));
    try testing.expectEqual(@as(?u64, bf16_bytes), arch_media.visionAttachBytes(&cat, &rank0_tp, true));
    try testing.expectEqual(@as(?u64, 0), arch_media.visionAttachBytes(&cat, &rank1_tp, false));
    try testing.expectEqual(@as(?u64, 0), arch_media.visionAttachBytes(&cat, &rank1_tp, true));
}

test "dsv41 dynamic vision: tp_vision_rank0_only is enabled and keeps TP2 rank0/rank1 digests compatible across resident and dynamic modes" {
    const base = try makeReleaseConfig();
    try testing.expect(arch_config.fact(&base, "tp_vision_rank0_only"));

    var rank0_resident = base;
    rank0_resident.keeps_tower = true;
    rank0_resident.vision_dynamic = false;
    rank0_resident.vision_attach_bytes = 0;

    var rank0_dynamic = base;
    rank0_dynamic.keeps_tower = false;
    rank0_dynamic.vision_dynamic = true;
    rank0_dynamic.vision_attach_bytes = 595_000_000;

    var rank1_follower = base;
    rank1_follower.keeps_tower = false;
    rank1_follower.vision_dynamic = false;
    rank1_follower.vision_attach_bytes = 0;

    const d_res = rank0_resident.tpConfigDigest();
    const d_dyn = rank0_dynamic.tpConfigDigest();
    const d_fol = rank1_follower.tpConfigDigest();
    try testing.expectEqualSlices(u8, &d_res, &d_dyn);
    try testing.expectEqualSlices(u8, &d_res, &d_fol);

    // Explicit --no-vision via overrides or CLI flag changes the TP config digest so mismatched ranks fail handshake.
    var no_vision = base;
    no_vision.overrides.vision = false;
    no_vision.keeps_tower = false;
    no_vision.vision_dynamic = false;
    try testing.expect(!std.mem.eql(u8, &d_res, &no_vision.tpConfigDigest()));

    const model_settings = @import("../model_settings.zig");
    const saved_vis_flag = model_settings.shared().vision_flag;
    defer model_settings.shared().vision_flag = saved_vis_flag;
    model_settings.shared().vision_flag = false;
    try testing.expect(!std.mem.eql(u8, &d_res, &rank1_follower.tpConfigDigest()));
}

test "dsv41 dynamic vision: TP2 rank 1 keeps bias_vl through streamedResidentSplit -> resolveStreamedVision -> applyStreamingPlan -> dsv41_load.partsFor" {
    const budget = @import("../billing/budget.zig");
    const model_settings = @import("../model_settings.zig");
    const dsv41_arch = @import("arch.zig");
    const dsv41_load = @import("dsv41_load.zig");
    const saved_vis_flag = model_settings.shared().vision_flag;
    const saved_dyn_flag = model_settings.shared().vision_dynamic_flag;
    defer {
        model_settings.shared().vision_flag = saved_vis_flag;
        model_settings.shared().vision_dynamic_flag = saved_dyn_flag;
    }

    // 1. Non-indexed `vision.safetensors` parity between hasVisionWeights and visionAttachBytes.
    {
        var tmp_vis = testing.tmpDir(.{});
        defer tmp_vis.cleanup();
        try writeSafetensorsShard(tmp_vis.dir, "vision.safetensors", &.{
            .{ .key = "vision.patch_embed.proj.weight", .dtype = "BF16", .shape = &.{ 16, 588 }, .nbytes = 16 * 588 * 2 },
            .{ .key = "aligner.w1.weight", .dtype = "BF16", .shape = &.{ 128, 256 }, .nbytes = 128 * 256 * 2 },
        });
        var vis_buf: [std.fs.max_path_bytes]u8 = undefined;
        const vis_root = vis_buf[0..try tmp_vis.dir.realPath(testing.io, &vis_buf)];
        var cat = try catalog_mod.CheckpointCatalog.open(testing.allocator, testing.io, vis_root);
        defer cat.deinit();
        const cfg_base = try makeReleaseConfig();
        try testing.expect(dsv41_media.hasVisionWeights(&cat, &cfg_base));
        try testing.expect(dsv41_media.visionAttachBytes(&cat, &cfg_base, false) != null);
    }

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeSafetensorsShard(tmp.dir, "model-00001-of-00001.safetensors", &.{
        .{ .key = "embed.weight", .dtype = "U8", .shape = &.{20_000}, .nbytes = 20_000 },
        .{ .key = "layers.0.ffn.gate.bias_vl", .dtype = "F32", .shape = &.{384}, .nbytes = 1536 },
        .{ .key = "vision.patch_embed.proj.weight", .dtype = "BF16", .shape = &.{ 16, 588 }, .nbytes = 16 * 588 * 2 },
        .{ .key = "aligner.w1.weight", .dtype = "BF16", .shape = &.{ 128, 256 }, .nbytes = 128 * 256 * 2 },
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    // Trace TP2 rank 1 in both resident and --vision-dynamic modes.
    for ([_]bool{ false, true }) |is_dyn| {
        model_settings.shared().vision_flag = null;
        model_settings.shared().vision_dynamic_flag = if (is_dyn) true else null;
        var rank1 = try makeReleaseConfig();
        rank1.expert_streaming = true;
        rank1.tp = .{ .rank = 1, .size = 2 };
        rank1.vision_dynamic = is_dyn;
        rank1.vision_attach_bytes = 0; // rank 1 bills 0 B attach

        const split = (try dsv41_arch.streamedResidentSplit(testing.io, testing.allocator, root, &rank1)).?;
        // Rank 1 excludes the detachable vision tower (`split.vision == 0`) while keeping `bias_vl` in `split.trunk`.
        try testing.expectEqual(@as(u64, 0), split.vision);
        try testing.expectEqual(model_weights.WeightArena.plannedMappedBytes(&.{ 20_000, 1536 }), split.trunk);

        // `resolveStreamedVision` sees `split.vision == 0` and returns `cost.on == false`, clearing `load_vision` / `keeps_tower` / `vision_dynamic`.
        const rv = try budget.resolveStreamedVision(64 << 30, &rank1, split, 8 << 20, true);
        try testing.expect(!rv.cost.on);
        const load_vision = rv.cost.on;
        rank1.keeps_tower = load_vision and !rv.cost.dynamic;
        rank1.vision_dynamic = load_vision and rv.cost.dynamic;

        // `dsv41_load.partsFor` MUST still load `bias_vl` on rank 1 while skipping the vision tower!
        const parts = try dsv41_load.partsFor(&rank1, load_vision);
        try testing.expect(!parts.vision_tower);
        try testing.expect(parts.vision_bias);
    }

    // Under CLI `--no-vision`, TP2 rank 1 drops BOTH `vision_tower` and `vision_bias` (and excludes bias_vl from split.trunk).
    model_settings.shared().vision_flag = false;
    model_settings.shared().vision_dynamic_flag = null;
    var rank1_off = try makeReleaseConfig();
    rank1_off.expert_streaming = true;
    rank1_off.tp = .{ .rank = 1, .size = 2 };
    const split_off = (try dsv41_arch.streamedResidentSplit(testing.io, testing.allocator, root, &rank1_off)).?;
    try testing.expectEqual(@as(u64, 0), split_off.vision);
    try testing.expectEqual(model_weights.WeightArena.plannedMappedBytes(&.{20_000}), split_off.trunk);
    const parts_off = try dsv41_load.partsFor(&rank1_off, false);
    try testing.expect(!parts_off.vision_tower);
    try testing.expect(!parts_off.vision_bias);
}

test "dsv41 dynamic vision: visionAttachBytes batches sub-64 MiB matrices with aligners first" {
    const cfg = try makeReleaseConfig();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // Place aligners last in the shard to verify they are still scheduled into the first batch.
    // Batch 1: aligner.w1 (24 MiB) + aligner.w2 (24 MiB) + block 0 (12 MiB) = 60 MiB <= 64 MiB.
    // Batch 2: block 1 (12 MiB) + block 2 (12 MiB) = 24 MiB.
    try writeSafetensorsShard(tmp.dir, "model-00001-of-00001.safetensors", &.{
        .{ .key = "vision.patch_embed.proj.weight", .dtype = "BF16", .shape = &.{ 16, 588 }, .nbytes = 16 * 588 * 2 },
        .{ .key = "vision.blocks.0.attn.wqkv.weight", .dtype = "BF16", .shape = &.{ 2048, 3072 }, .nbytes = 2048 * 3072 * 2 },
        .{ .key = "vision.blocks.1.attn.wqkv.weight", .dtype = "BF16", .shape = &.{ 2048, 3072 }, .nbytes = 2048 * 3072 * 2 },
        .{ .key = "vision.blocks.2.attn.wqkv.weight", .dtype = "BF16", .shape = &.{ 2048, 3072 }, .nbytes = 2048 * 3072 * 2 },
        .{ .key = "aligner.w1.weight", .dtype = "BF16", .shape = &.{ 4096, 3072 }, .nbytes = 4096 * 3072 * 2 },
        .{ .key = "aligner.w2.weight", .dtype = "BF16", .shape = &.{ 4096, 3072 }, .nbytes = 4096 * 3072 * 2 },
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    var cat = try catalog_mod.CheckpointCatalog.open(testing.allocator, testing.io, root);
    defer cat.deinit();

    const held =
        model_weights.WeightArena.plannedMappedBytes(&.{16 * 588 * 2}) +
        3 * dsv41_config.visionQuantizedHeldBytes(2048, 3072) +
        2 * dsv41_config.visionQuantizedHeldBytes(4096, 3072);
    const batch1_peak =
        expert_io.pageRoundUp(4096 * 3072 * 2) +
        expert_io.pageRoundUp(4096 * 3072 * 2) +
        expert_io.pageRoundUp(2048 * 3072 * 2);
    try testing.expectEqual(@as(u64, 60 << 20), batch1_peak);
    try testing.expectEqual(@as(?u64, held + batch1_peak), arch_media.visionAttachBytes(&cat, &cfg, false));
}

test "dsv41 media: maxImagePatches saturates when max_tokens < 2" {
    var text_cfg = try makeReleaseConfig();
    var own = try dsv41_config.parseText(dsv41_config.release_config);
    own.vision = null;
    text_cfg.setOwnConfig(own);
    const vp = dsv41_media.preproc(&text_cfg);
    try testing.expectEqual(@as(u32, 0), vp.max_tokens);
    try testing.expectEqual(@as(u64, 0), dsv41_media.maxImagePatches(vp));
}

test "dsv41 media: decodeImage returns null on truncated rgb slice or overflowing dims" {
    const cfg = try makeReleaseConfig();
    const vp = dsv41_media.preproc(&cfg);
    const short_rgb = [_]u8{ 0, 128, 255 };
    try testing.expectEqual(@as(?@import("../text_chat.zig").chat.ImageData, null), dsv41_media.decodeImage(testing.allocator, &short_rgb, 16, 16, vp));
    try testing.expectEqual(@as(?@import("../text_chat.zig").chat.ImageData, null), dsv41_media.decodeImage(testing.allocator, &short_rgb, std.math.maxInt(u32), std.math.maxInt(u32), vp));
}
