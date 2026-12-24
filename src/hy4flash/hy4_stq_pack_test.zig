//! Consolidated zero-MLX Hy4.1-flash STQ pack & repack tests (replaces legacy `hy4_pm_pack_test.zig`,
//! `hy4_repack_test.zig`, and MLX-heavy `hy4_stq_test.zig`). Uses `sushi_trellis` directly.
const std = @import("std");
const testing = std.testing;
const trellis = @import("sushi_trellis");
const repack = @import("../repack.zig");

const tile_layout = trellis.group_layout;
const page: usize = 16384;
const hidden: u64 = 128;
const inter: u64 = 128;

fn io() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

const config_text =
    \\{
    \\ "model_type": "hy_v4_flash",
    \\ "text_config": {
    \\   "model_type": "hy_v4_flash",
    \\   "hidden_size": 256,
    \\   "moe_intermediate_size": 128,
    \\   "routed_expert_hidden_size": 128,
    \\   "n_routed_experts": 8
    \\ },
    \\ "expert_quant": {"format": "stq", "k": 4, "codebook": "pair1", "window": 16, "codebook_table": "pair1-w16-v1", "codebook_digest": "c089b4eb", "encoder": "sushi-encoder-1"},
    \\ "trunk_quant": {"format": "stq", "k": 6, "codebook": "spec1", "window": 15, "codebook_table": "spec1-w15", "codebook_digest": "37f72431"}
    \\}
    \\
;

const Tensor = struct { key: []const u8, dtype: []const u8, shape: []const u64, bytes: []u8 };

var seed_state: u64 = 0x9e3779b97f4a7c15;

fn push(a: std.mem.Allocator, list: *std.ArrayList(Tensor), key: []const u8, dtype: []const u8, shape: []const u64, elem: u64) !void {
    var len: u64 = elem;
    for (shape) |d| len *= d;
    const bytes = try a.alloc(u8, @intCast(len));
    for (bytes) |*b| {
        seed_state ^= seed_state << 13;
        seed_state ^= seed_state >> 7;
        seed_state ^= seed_state << 17;
        b.* = @truncate(seed_state >> 24);
    }
    try list.append(a, .{ .key = try a.dupe(u8, key), .dtype = dtype, .shape = try a.dupe(u64, shape), .bytes = bytes });
}

fn pushRouted(a: std.mem.Allocator, list: *std.ArrayList(Tensor), layer: usize, groups: []const struct { experts: u64, n_gate: u64, n_down: u64 }) !void {
    const projs = [_][]const u8{ "down_proj", "gate_proj", "up_proj" };
    var buf: [160]u8 = undefined;
    for (projs) |proj| for (groups, 0..) |g, gi| {
        const down = std.mem.eql(u8, proj, "down_proj");
        const key = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.{s}.g{d}.trellis", .{ layer, proj, gi });
        try push(a, list, key, "U16", &.{ g.experts, (if (down) inter else hidden) / 16, (if (down) hidden else inter) / 16, if (down) g.n_down else g.n_gate }, 2);
    };
    for ([_][]const u8{ "suh", "svh" }) |leaf| for (projs) |proj| for (groups, 0..) |g, gi| {
        const down = std.mem.eql(u8, proj, "down_proj");
        const width = if (std.mem.eql(u8, leaf, "suh")) (if (down) inter else hidden) else (if (down) hidden else inter);
        const key = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.{s}.g{d}.{s}", .{ layer, proj, gi, leaf });
        try push(a, list, key, "F16", &.{ g.experts, width }, 2);
    };
}

fn writeFile(dir: []const u8, name: []const u8, data: []const u8) !void {
    var d = try std.Io.Dir.openDirAbsolute(io(), dir, .{});
    defer d.close(io());
    try d.writeFile(io(), .{ .sub_path = name, .data = data });
}

fn readFile(a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]u8 {
    var d = try std.Io.Dir.openDirAbsolute(io(), dir, .{});
    defer d.close(io());
    return d.readFileAlloc(io(), name, a, .limited(64 << 20));
}

fn writeShardFile(a: std.mem.Allocator, dir: []const u8, name: []const u8, meta: []const [2][]const u8, tensors: []const Tensor) !void {
    var header: std.ArrayList(u8) = .empty;
    try header.appendSlice(a, "{\"__metadata__\":{");
    for (meta, 0..) |kv, i| try header.print(a, "{s}\"{s}\":\"{s}\"", .{ if (i > 0) "," else "", kv[0], kv[1] });
    try header.append(a, '}');
    var at: usize = 0;
    for (tensors) |t| {
        try header.print(a, ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.key, t.dtype });
        for (t.shape, 0..) |d, i| try header.print(a, "{s}{d}", .{ if (i > 0) "," else "", d });
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ at, at + t.bytes.len });
        at += t.bytes.len;
    }
    try header.append(a, '}');
    var raw: std.ArrayList(u8) = .empty;
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, header.items.len, .little);
    try raw.appendSlice(a, &len_le);
    try raw.appendSlice(a, header.items);
    for (tensors) |t| try raw.appendSlice(a, t.bytes);
    try writeFile(dir, name, raw.items);
}

test "hy4 stq pack: tileMajor and tileMajorInverse round-trip exactly for PAIR1 rate groups" {
    const a = testing.allocator;
    const it: usize = 8;
    const ot: usize = 8;
    const n: usize = 36; // 2.25 bpw (36 u16/tile)
    const src = try a.alloc(u16, it * ot * n);
    defer a.free(src);
    const pm = try a.alloc(u16, it * ot * n);
    defer a.free(pm);
    const back = try a.alloc(u16, it * ot * n);
    defer a.free(back);
    for (src, 0..) |*w, i| w.* = @truncate(i *% 2654435761 +% 17);
    tile_layout.tileMajor(u16, pm, src, it, ot, n);
    tile_layout.tileMajorInverse(u16, back, pm, it, ot, n);
    try testing.expectEqualSlices(u16, src, back);
}

test "hy4 stq pack: repack converts 3-group PAIR1 routed shards while preserving DFly2.1 logit_correction tensors" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io(), ".", a);
    try writeFile(dir, "config.json", config_text);

    // 3-group Robust Fisher routed shard (2.0 / 2.25 / 2.5 bpw -> 32 / 36 / 40 u16/tile).
    var layer_tensors: std.ArrayList(Tensor) = .empty;
    try pushRouted(a, &layer_tensors, 1, &.{
        .{ .experts = 2, .n_gate = 32, .n_down = 32 },
        .{ .experts = 4, .n_gate = 36, .n_down = 36 },
        .{ .experts = 2, .n_gate = 40, .n_down = 40 },
    });
    try writeShardFile(a, dir, "model-00001-of-00002.safetensors", &.{}, layer_tensors.items);

    // DFly2.1 shard with logit_correction dense tensors (no pair-major conversion).
    var dfly_tensors: std.ArrayList(Tensor) = .empty;
    try push(a, &dfly_tensors, "model.dfly_layers.logit_correction.out_proj.trellis", "U16", &.{ 1, 8, 8, 96 }, 2);
    try push(a, &dfly_tensors, "model.dfly_layers.logit_correction.slot_scale", "BF16", &.{7}, 2);
    try push(a, &dfly_tensors, "model.dfly_layers.mtp_fusion.gate1", "BF16", &.{256}, 2);
    try push(a, &dfly_tensors, "model.dfly_layers.mtp_fusion.gate2", "BF16", &.{256}, 2);
    try push(a, &dfly_tensors, "model.dfly_layers.confidence_head.proj.weight", "BF16", &.{ 1, 384 }, 2);
    try writeShardFile(a, dir, "model-00002-of-00002.safetensors", &.{}, dfly_tensors.items);

    var index: std.ArrayList(u8) = .empty;
    try index.appendSlice(a, "{\"metadata\":{},\"weight_map\":{");
    var first = true;
    for (layer_tensors.items) |t| {
        try index.print(a, "{s}\"{s}\":\"model-00001-of-00002.safetensors\"", .{ if (first) "" else ",", t.key });
        first = false;
    }
    for (dfly_tensors.items) |t| {
        try index.print(a, "{s}\"{s}\":\"model-00002-of-00002.safetensors\"", .{ if (first) "" else ",", t.key });
        first = false;
    }
    try index.appendSlice(a, "}}");
    try writeFile(dir, "model.safetensors.index.json", index.items);

    const outcome = try repack.repackPack(a, io(), dir, .{});
    try testing.expectEqual(repack.Outcome.repacked, outcome);
    try testing.expectEqual(repack.Outcome.already_pair_major, try repack.repackPack(a, io(), dir, .{}));

    const idx_after = try readFile(a, dir, "model.safetensors.index.json");
    try testing.expect(std.mem.indexOf(u8, idx_after, "switch_mlp.gate_proj.g0.trellis_pm") != null);
    try testing.expect(std.mem.indexOf(u8, idx_after, "logit_correction.out_proj.trellis\"") != null);
    try testing.expect(std.mem.indexOf(u8, idx_after, "mtp_fusion.gate1\"") != null);
    try testing.expect(std.mem.indexOf(u8, idx_after, "logit_correction.slot_scale\"") != null);
    try testing.expect(page == 16384);
}
