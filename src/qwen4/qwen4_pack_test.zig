//! Flash-Next's pack preflight: a rate-grouped pack's router widths and the streaming refusal.
const std = @import("std");
const model = @import("../model.zig");
const pack_index = @import("../pack_index.zig");
const expectError = @import("../test_expect.zig").expectError;
const Allocator = std.mem.Allocator;
const TestTensor = pack_index.TestTensor;
const TestIndexEntry = pack_index.TestIndexEntry;
const testBf16Bytes = pack_index.testBf16Bytes;
const writeTestShard = pack_index.writeTestShard;
const writeTestIndex = pack_index.writeTestIndex;
const validateTrellisPack = pack_index.validateTrellisPack;

/// A two-group Flash-Next pack: trunk layers 0 and 1, then the MTP head, with a router `layer_experts[i]` wide each.
fn writeRaggedQwenFixture(io: std.Io, alloc: Allocator, dir: std.Io.Dir, layer_experts: [3]u64) !void {
    var tensors: std.ArrayList(TestTensor) = .empty;
    var entries: std.ArrayList(TestIndexEntry) = .empty;
    for ([_][]const u8{ "language_model.model.layers.0", "language_model.model.layers.1", "language_model.mtp.layers.0" }, 0..) |base, layer| {
        const e = layer_experts[layer];
        try tensors.append(alloc, .{
            .key = try std.fmt.allocPrint(alloc, "{s}.mlp.gate.weight", .{base}),
            .dtype = "BF16",
            .shape = try alloc.dupe(u64, &.{ e, 128 }),
            .bytes = try testBf16Bytes(alloc, @intCast(e * 128), 0x3f80),
        });
        for (0..2) |group| {
            const count: u64 = if (group == 0) 1 else e - 1;
            for ([_][]const u8{ "gate", "up", "down" }, 0..) |projection, p| {
                for ([_][]const u8{ "trellis", "suh", "svh" }, 0..) |part, i| {
                    const n: u64 = @intCast(32 + 16 * ((group + p) % 3));
                    try tensors.append(alloc, .{
                        .key = try std.fmt.allocPrint(alloc, "{s}.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{ base, projection, group, part }),
                        .dtype = if (i == 0) "U16" else "F16",
                        .shape = if (i == 0) try alloc.dupe(u64, &.{ count, 8, 8, n }) else try alloc.dupe(u64, &.{ count, 128 }),
                        .bytes = try testBf16Bytes(alloc, @intCast(if (i == 0) count * 8 * 8 * n else count * 128), 0),
                    });
                }
            }
        }
    }
    for (tensors.items) |tensor| try entries.append(alloc, .{ .key = tensor.key, .file = "ragged.safetensors" });
    try writeTestShard(io, alloc, dir, "ragged.safetensors", tensors.items);
    try writeTestIndex(io, alloc, dir, entries.items);
}

test "sushi coder qwen trunk and MTP preflight use each router width" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeRaggedQwenFixture(t.io, alloc, tmp.dir, .{ 3, 2, 3 });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try tmp.dir.realPath(t.io, &buf);
    var cfg = model.ModelConfig{ .model_type = "qwen4_exp", .expert_layout = .trellis_k4, .num_hidden_layers = 2, .num_experts = 512, .num_experts_per_tok = 2, .hidden_size = 128, .moe_intermediate_size = 128 };
    try validateTrellisPack(t.io, alloc, buf[0..len], &cfg);
    cfg.num_experts_per_tok = 3;
    try expectError(error.TrellisTopKExceedsExperts, validateTrellisPack(t.io, alloc, buf[0..len], &cfg));
    cfg.num_experts_per_tok = 2;
    cfg.expert_streaming = true;
    try expectError(error.TrellisRaggedStreamingUnsupported, validateTrellisPack(t.io, alloc, buf[0..len], &cfg));
}

test "sushi coder a rate-grouped Flash-Next pack passes the streaming preflight, a pruned one does not" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeRaggedQwenFixture(t.io, alloc, tmp.dir, .{ 3, 3, 3 });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try tmp.dir.realPath(t.io, &buf);
    var cfg = model.ModelConfig{ .model_type = "qwen4_exp", .expert_layout = .trellis_k4, .num_hidden_layers = 2, .num_experts = 3, .num_experts_per_tok = 2, .hidden_size = 128, .moe_intermediate_size = 128, .expert_streaming = true };
    try validateTrellisPack(t.io, alloc, buf[0..len], &cfg);
    cfg.num_experts = 512;
    try expectError(error.TrellisRaggedStreamingUnsupported, validateTrellisPack(t.io, alloc, buf[0..len], &cfg));
}

test "sushi coder qwen mtp_expert_quant validates an MTP head wider than trunk expert_quant" {
    const t = std.testing;
    const exl3 = @import("sushi_trellis");
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    var tensors: std.ArrayList(TestTensor) = .empty;
    var entries: std.ArrayList(TestIndexEntry) = .empty;
    for ([_]struct { base: []const u8, n: u64 }{
        .{ .base = "language_model.model.layers.0", .n = 40 },
        .{ .base = "language_model.mtp.layers.0", .n = 64 },
    }) |item| {
        try tensors.append(alloc, .{
            .key = try std.fmt.allocPrint(alloc, "{s}.mlp.gate.weight", .{item.base}),
            .dtype = "BF16",
            .shape = try alloc.dupe(u64, &.{ 4, 128 }),
            .bytes = try testBf16Bytes(alloc, 4 * 128, 0x3f80),
        });
        for ([_][]const u8{ "gate", "up", "down" }) |proj| {
            for ([_][]const u8{ "trellis", "suh", "svh" }, 0..) |part, i| {
                try tensors.append(alloc, .{
                    .key = try std.fmt.allocPrint(alloc, "{s}.mlp.switch_mlp.{s}_proj.{s}", .{ item.base, proj, part }),
                    .dtype = if (i == 0) "U16" else "F16",
                    .shape = if (i == 0) try alloc.dupe(u64, &.{ 4, 8, 8, item.n }) else try alloc.dupe(u64, &.{ 4, 128 }),
                    .bytes = try testBf16Bytes(alloc, @intCast(if (i == 0) 4 * 8 * 8 * item.n else 4 * 128), 0),
                });
            }
        }
    }
    for (tensors.items) |tensor| try entries.append(alloc, .{ .key = tensor.key, .file = "mixed.safetensors" });
    try writeTestShard(t.io, alloc, tmp.dir, "mixed.safetensors", tensors.items);
    try writeTestIndex(t.io, alloc, tmp.dir, entries.items);

    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try tmp.dir.realPath(t.io, &buf);
    var cfg = model.ModelConfig{
        .model_type = "qwen4_exp",
        .expert_layout = .trellis_k4,
        .expert_quant_rate = .{ .n = 40 },
        .expert_quant_codebook = .pair1,
        .expert_quant_window = .w16,
        .num_hidden_layers = 1,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .hidden_size = 128,
        .moe_intermediate_size = 128,
    };
    try expectError(error.TrellisGeometry, validateTrellisPack(t.io, alloc, buf[0..len], &cfg));
    cfg.mtp_expert_quant = .{
        .rate = .{ .n = 64 },
        .codebook = .spec1,
        .window = .w15,
        .table = exl3.codebook_tables.indexOf("spec1-w15"),
        .rates = exl3.codebook_tables.lookup("spec1-w15").?.rates(),
    };
    try validateTrellisPack(t.io, alloc, buf[0..len], &cfg);

    // Both K2.5 and K4 are valid in v3. A shared v1 shard still cannot serve a v3 head.
    cfg.mtp_expert_quant = .{
        .rate = .{ .n = 64 },
        .codebook = .pair1,
        .window = .w18,
        .table = exl3.codebook_tables.indexOf("pair1-w18-v3"),
        .rates = exl3.codebook_tables.lookup("pair1-w18-v3").?.rates(),
    };
    try expectError(error.TrellisShardStampMismatch, validateTrellisPack(t.io, alloc, buf[0..len], &cfg));
}

test "PAIR1 W18 v3 checks the configured MTP table on each routed shard" {
    const t = std.testing;
    const tables = @import("sushi_trellis").codebook_tables;
    const v3 = tables.indexOf("pair1-w18-v3");
    const v1 = tables.indexOf("pair1-w16-v1");
    var cfg = model.ModelConfig{
        .model_type = "qwen4_exp",
        .hidden_size = 128,
        .moe_intermediate_size = 128,
        .expert_layout = .trellis_k4,
        .expert_quant_rate = .{ .n = 48 },
        .expert_quant_codebook = .pair1,
        .expert_quant_window = .w18,
        .expert_quant_table = v1,
        .mtp_expert_quant = .{ .rate = .{ .n = 48 }, .codebook = .pair1, .window = .w18, .table = v3 },
    };
    const head = "language_model.mtp.layers.0";
    const key = head ++ ".mlp.switch_mlp.gate_proj.trellis";
    const stamp = "\"codebook_table\":\"pair1-w18-v3\",\"codebook_digest\":\"9ed5fd49\"";
    for ([_]?[]const u8{ null, stamp }) |metadata| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
        const data: [8 * 8 * 48 * 2]u8 = @splat(0);
        try pack_index.writeTestShardStamped(t.io, t.allocator, tmp.dir, "mtp.safetensors", &.{
            .{ .key = key, .dtype = "U16", .shape = &.{ 1, 8, 8, 48 }, .bytes = &data },
        }, metadata);
        try writeTestIndex(t.io, t.allocator, tmp.dir, &.{.{ .key = key, .file = "mtp.safetensors" }});
        var cat = try @import("../checkpoint_catalog.zig").CheckpointCatalog.openWithOptions(t.allocator, t.io, path, .{ .require_index = true });
        defer cat.deinit();
        const v3_head = cfg.mtp_expert_quant;
        defer cfg.mtp_expert_quant = v3_head;
        const check = pack_index.validateTileOrderCatalog;
        if (metadata != null) {
            try check(&cat, &cfg, .pack, 128, 128);
            cfg.mtp_expert_quant = null;
            try expectError(error.TrellisShardStampMismatch, check(&cat, &cfg, .pack, 128, 128));
        } else {
            try expectError(error.TrellisShardStampMismatch, check(&cat, &cfg, .pack, 128, 128));
            cfg.mtp_expert_quant = null;
            try check(&cat, &cfg, .pack, 128, 128);
        }
    }
}
