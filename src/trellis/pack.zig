//! Reading an EXL3/STQ pack's routed experts off its safetensors index: tensor keys, bank completeness, tile order and
//! the span plan of a rate-grouped layer. Std only, so a host that streams the pack from disk can share it.
const std = @import("std");
const sources = @import("sushi_trellis_sources");
const format = sources.format;
const gl = @import("layout.zig");
const expectError = sources.test_expect.expectError;

pub const Component = enum(u4) {
    gate_w,
    gate_s,
    gate_b,
    up_w,
    up_s,
    up_b,
    down_w,
    down_s,
    down_b,
};

pub const component_count: usize = 9;

pub const Projection = enum { gate, up, down };
pub const Part = enum { weight, scales, biases };

pub fn projectionOf(c: Component) Projection {
    return switch (c) {
        .gate_w, .gate_s, .gate_b => .gate,
        .up_w, .up_s, .up_b => .up,
        .down_w, .down_s, .down_b => .down,
    };
}

pub fn partOf(c: Component) Part {
    return switch (c) {
        .gate_w, .up_w, .down_w => .weight,
        .gate_s, .up_s, .down_s => .scales,
        .gate_b, .up_b, .down_b => .biases,
    };
}

pub fn weightOf(p: Projection) Component {
    return switch (p) {
        .gate => .gate_w,
        .up => .up_w,
        .down => .down_w,
    };
}

pub fn scalesOf(p: Projection) Component {
    return switch (p) {
        .gate => .gate_s,
        .up => .up_s,
        .down => .down_s,
    };
}

pub fn biasesOf(p: Projection) Component {
    return switch (p) {
        .gate => .gate_b,
        .up => .up_b,
        .down => .down_b,
    };
}

/// On-the-fly TP strided read inside one expert component: `outer` strips of `piece` bytes spaced by `stride` bytes.
pub const Strided = struct { outer: u32, stride: u64, piece: u64 };

pub const SourceSpan = struct {
    file: u16,
    offset: u64,
    len: u64,
    strided: ?Strided = null,
};

/// `language_model.model.layers.` is the qwen4 pack's nesting, `model.layers.`
/// MiMo's; a pack uses one of them for every routed layer it owns.
pub const TRELLIS_PREFIXES = [_][]const u8{ "language_model.model.layers.", "model.layers.", "model.language_model.layers." };

pub fn trellisTensorKey(buf: []u8, layer: u16, c: Component) ![]const u8 {
    return trellisTensorKeyWithPrefix(buf, TRELLIS_PREFIXES[0], layer, c);
}

pub fn trellisTensorKeyWithPrefix(buf: []u8, prefix: []const u8, layer: u16, c: Component) ![]const u8 {
    const suffix: []const u8 = switch (partOf(c)) {
        .weight => "trellis",
        .scales => "suh",
        .biases => "svh",
    };
    return std.fmt.bufPrint(buf, "{s}{d}.mlp.switch_mlp.{s}_proj.{s}", .{ prefix, layer, @tagName(projectionOf(c)), suffix });
}

pub fn trellisBankComplete(map: std.json.ObjectMap, prefix: []const u8, first_moe_layer: u16, layers: u16) bool {
    if (first_moe_layer >= layers) return false;
    for (first_moe_layer..layers) |layer| {
        var buf: [192]u8 = undefined;
        const start = std.fmt.bufPrint(&buf, "{s}{d}.mlp.switch_mlp.", .{ prefix, layer }) catch return false;
        var masks: [gl.max_groups]u16 = @splat(0);
        var count: usize = 0;
        var grouped: ?bool = null;
        var it = map.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (!std.mem.startsWith(u8, key, start)) continue;
            if (entry.value_ptr.* != .string) return false;
            const name = gl.Name.parse(key[start.len..]) catch return false;
            if (grouped) |g| if (g != name.grouped) return false;
            grouped = name.grouped;
            masks[name.group] |= @as(u16, 1) << @intCast(name.projection * 3 + name.part);
            count = @max(count, name.group + 1);
        }
        if (count == 0) return false;
        for (masks[0..count]) |mask| if (mask != 511) return false;
    }
    return true;
}

pub fn hasAnyTrellisKey(map: std.json.ObjectMap, layers: u16) bool {
    _ = layers;
    var it = map.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        for (TRELLIS_PREFIXES) |prefix| {
            if (!std.mem.startsWith(u8, key, prefix)) continue;
            const at = std.mem.indexOf(u8, key, ".mlp.switch_mlp.") orelse continue;
            _ = gl.Name.parse(key[at + ".mlp.switch_mlp.".len ..]) catch continue;
            return true;
        }
    }
    return false;
}

pub fn trellisLayerGrouped(map: std.json.ObjectMap, prefix: []const u8, layer: u16) bool {
    var buf: [192]u8 = undefined;
    for ([_][]const u8{ "trellis", "trellis_pm" }) |leaf| {
        const key = std.fmt.bufPrint(&buf, "{s}{d}.mlp.switch_mlp.gate_proj.g0.{s}", .{ prefix, layer, leaf }) catch return false;
        if (map.get(key) != null) return true;
    }
    return false;
}

pub fn hasGroupedTrellisIndex(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) bool {
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return false;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 * 1024 * 1024)) catch return false;
    defer allocator.free(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const map = parsed.value.object.get("weight_map") orelse return false;
    if (map != .object) return false;
    for (map.object.keys()) |key| {
        for (TRELLIS_PREFIXES) |prefix| {
            if (!std.mem.startsWith(u8, key, prefix)) continue;
            for ([_][]const u8{ ".mlp.switch_mlp.gate_proj.g", ".mlp.switch_mlp.up_proj.g", ".mlp.switch_mlp.down_proj.g" }) |marker| {
                if (std.mem.indexOf(u8, key, marker) != null) return true;
            }
        }
    }
    return false;
}

/// The tile order every routed trellis key of `map` (the layers' and a DSpark stage's) names; a map naming both is
/// mixed, and one naming neither is the pack order.
pub fn tileOrderOfMap(map: std.json.ObjectMap) !format.TileOrder {
    const marker = ".mlp.switch_mlp.";
    var seen_pack = false;
    var seen_major = false;
    for (map.keys()) |key| {
        const at = std.mem.indexOf(u8, key, marker) orelse continue;
        const name = gl.Name.parse(key[at + marker.len ..]) catch continue;
        if (name.part != 0) continue;
        if (name.pair_major) seen_major = true else seen_pack = true;
    }
    if (seen_pack and seen_major) return error.TrellisTileOrderMixed;
    return if (seen_major) .pair_major else .pack;
}

const WeightMap = struct {
    parsed: std.json.Parsed(std.json.Value),
    map: std.json.ObjectMap,
};

fn readWeightMap(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) !WeightMap {
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(64 * 1024 * 1024));
    defer allocator.free(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{ .allocate = .alloc_always }) catch return error.InvalidSafetensorsIndex;
    errdefer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensorsIndex;
    const map = parsed.value.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
    if (map != .object) return error.InvalidSafetensorsIndex;
    return .{ .parsed = parsed, .map = map.object };
}

pub fn tileOrderOfDir(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) !format.TileOrder {
    const index = try readWeightMap(allocator, io, model_dir);
    defer index.parsed.deinit();
    return tileOrderOfMap(index.map);
}

/// The most rate groups one layer's routed experts span: a layer's groups are `g0` to `g<count - 1>`. 1 when no layer
/// is grouped.
pub fn widestRateGroupsOfMap(map: std.json.ObjectMap) u8 {
    const marker = ".mlp.switch_mlp.";
    var widest: u32 = 1;
    for (map.keys()) |key| {
        const at = std.mem.indexOf(u8, key, marker) orelse continue;
        const name = gl.Name.parse(key[at + marker.len ..]) catch continue;
        if (name.grouped) widest = @max(widest, name.group + 1);
    }
    return @intCast(widest);
}

pub fn widestRateGroupsOfDir(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) !u8 {
    const index = try readWeightMap(allocator, io, model_dir);
    defer index.parsed.deinit();
    return widestRateGroupsOfMap(index.map);
}

pub const rate_group_limit = gl.max_groups;

/// A rate-grouped layer's experts: contiguous runs, each at its own gate, up and down rate.
pub const LayerGroups = struct {
    count: u8 = 0,
    experts: [rate_group_limit]u16 = @splat(0),
    base: [rate_group_limit]u16 = @splat(0),
    n: [rate_group_limit][3]u32 = @splat(@splat(0)),
    /// Experts of each group `--drop-expert` leaves unloaded; they keep their ids and positions in the pack.
    dropped: [rate_group_limit]u16 = @splat(0),
    /// Each pool's trellis starts at a multiple of this many bytes (a pair-major pack's page, for direct reads); 0: packed.
    align_bytes: u32 = 0,

    /// What alignment can add to a layer's trellis storage: under one `align_bytes` before each pool but the first,
    /// for each projection.
    pub fn padBytes(self: *const LayerGroups) u64 {
        return if (self.align_bytes == 0 or self.count == 0) 0 else 3 * @as(u64, self.count - 1) * self.align_bytes;
    }

    pub fn keptOf(self: *const LayerGroups, g: usize) u16 {
        return self.experts[g] - self.dropped[g];
    }

    pub fn groupOf(self: *const LayerGroups, expert: u16) u8 {
        var g: u8 = 0;
        while (g + 1 < self.count and expert >= self.base[g + 1]) g += 1;
        return g;
    }

    /// Bytes of one expert of group g: its trellises and scale planes.
    pub fn expertBytes(self: *const LayerGroups, g: usize, hidden: u32, inter: u32) u64 {
        const tiles = @as(u64, hidden / 16) * (inter / 16);
        var total: u64 = 0;
        for (0..3) |pi| total += tiles * self.n[g][pi] * 2 + (@as(u64, hidden) + inter) * 2;
        return total;
    }

    /// Every kept expert of every group.
    pub fn allBytes(self: *const LayerGroups, hidden: u32, inter: u32) u64 {
        var total: u64 = 0;
        for (0..self.count) |g| total += @as(u64, self.keptOf(g)) * self.expertBytes(g, hidden, inter);
        return total + self.padBytes();
    }

    /// One expert of every group that still has one: the least a cache of this layer can hold.
    pub fn floorBytes(self: *const LayerGroups, hidden: u32, inter: u32) u64 {
        var total: u64 = 0;
        for (0..self.count) |g| total += self.expertBytes(g, hidden, inter);
        return total + self.padBytes();
    }
};

/// Where one tensor of a group sits: its shard, first byte, sliced bytes per expert, full bytes per
/// expert (`per_expert_file`, 0 = `per_expert`), optional intra-expert strided slice (`strided`), and expert count.
pub const GroupPiece = struct { file: u16 = 0, base: u64 = 0, per_expert: u64 = 0, per_expert_file: u64 = 0, strided: ?Strided = null, experts: u32 = 0 };

/// A layer's pieces by group, then by component (weight, scales, biases per projection, as trellis, suh, svh).
pub const GroupPieces = [rate_group_limit][component_count]GroupPiece;

pub const LayerDims = struct { experts: u16, hidden: u32, intermediate: u32 };

pub const GroupedSpans = struct {
    groups: LayerGroups,
    /// Bytes of each projection's trellis over the kept experts of every group.
    weight_total: [3]u64,
};

/// Cuts a validated rate-group `plan` into the layer's `LayerGroups` and one span per expert and component, the
/// groups in order, into `spans` (`experts * component_count` long). `drop` is null or points at a set with
/// `droppedIn(layer, lo, hi)`; a group it leaves with no expert is refused.
pub fn groupedLayerSpans(
    plan: *const gl.Layout,
    pieces: *const GroupPieces,
    dims: LayerDims,
    drop: anytype,
    layer: u16,
    align_bytes: u32,
    spans: []SourceSpan,
) !GroupedSpans {
    if (plan.count > rate_group_limit) return error.TrellisGroupGeometry;
    var lg: LayerGroups = .{ .count = @intCast(plan.count), .align_bytes = align_bytes };
    var at: u32 = 0;
    var weight_total: [3]u64 = @splat(0);
    const tiles: u64 = (@as(u64, dims.hidden) / 16) * (dims.intermediate / 16);
    for (0..plan.count) |g| {
        const g_experts = std.math.cast(u16, plan.groups[g].experts) orelse return error.TrellisGroupGeometry;
        const g_base = std.math.cast(u16, at) orelse return error.TrellisGroupGeometry;
        const next_at = std.math.add(u32, at, plan.groups[g].experts) catch return error.TrellisGroupGeometry;
        const needed_spans = std.math.mul(usize, @intCast(next_at), component_count) catch return error.TrellisGroupGeometry;
        if (spans.len < needed_spans) return error.TrellisGroupGeometry;
        lg.experts[g] = g_experts;
        lg.base[g] = g_base;
        if (drop) |d| {
            const dropped = d.droppedIn(layer, at, next_at);
            if (dropped > g_experts) return error.DropEmptiesRateGroup;
            lg.dropped[g] = @intCast(dropped);
            if (lg.keptOf(g) == 0) return error.DropEmptiesRateGroup;
        }
        for (0..3) |pi| {
            lg.n[g][pi] = plan.groups[g].rates[pi].n;
            const kept_tiles = std.math.mul(u64, @as(u64, lg.keptOf(g)), tiles) catch return error.InvalidExpertTensor;
            const kept_halfwords = std.math.mul(u64, kept_tiles, lg.n[g][pi]) catch return error.InvalidExpertTensor;
            const kept_bytes = std.math.mul(u64, kept_halfwords, 2) catch return error.InvalidExpertTensor;
            weight_total[pi] = std.math.add(u64, weight_total[pi], kept_bytes) catch return error.InvalidExpertTensor;
        }
        for (0..component_count) |ci| {
            const piece = pieces[g][ci];
            if (piece.experts != plan.groups[g].experts) return error.TrellisGroupGeometry;
            const step = if (piece.per_expert_file != 0) piece.per_expert_file else piece.per_expert;
            for (0..piece.experts) |local| {
                const off = std.math.mul(u64, @intCast(local), step) catch return error.InvalidExpertTensor;
                spans[(at + local) * component_count + ci] = .{
                    .file = piece.file,
                    .offset = std.math.add(u64, piece.base, off) catch return error.InvalidExpertTensor,
                    .len = piece.per_expert,
                    .strided = piece.strided,
                };
            }
        }
        at = next_at;
    }
    return .{ .groups = lg, .weight_total = weight_total };
}

const TestDrop = struct {
    from: usize,
    to: usize,

    fn droppedIn(self: *const TestDrop, layer: usize, lo: usize, hi: usize) usize {
        _ = layer;
        return @min(hi, self.to) -| @max(lo, self.from);
    }
};

const projections = [_][]const u8{ "gate", "up", "down" };

test "a grouped layer is cut into one span per expert and component, groups in order" {
    const t = std.testing;
    var plan = gl.Layout.init(128, 128, .{ .n = 64 });
    var pieces: GroupPieces = @splat(@splat(.{}));
    for ([_]u32{ 2, 1 }, 0..) |e, g| {
        for (0..3) |p| {
            const n: u32 = @intCast(32 + 16 * ((g + p) % 3));
            const proj = projections[p];
            var buf: [96]u8 = undefined;
            _ = try plan.add(try std.fmt.bufPrint(&buf, "{s}_proj.g{d}.trellis", .{ proj, g }), &.{ e, 8, 8, n }, .u16);
            _ = try plan.add(try std.fmt.bufPrint(&buf, "{s}_proj.g{d}.suh", .{ proj, g }), &.{ e, 128 }, .f16);
            _ = try plan.add(try std.fmt.bufPrint(&buf, "{s}_proj.g{d}.svh", .{ proj, g }), &.{ e, 128 }, .f16);
            for (0..3) |part| pieces[g][p * 3 + part] = .{ .file = @intCast(g), .base = 1000 * (g + 1) + 100 * (p * 3 + part), .per_expert = 10, .experts = e };
        }
    }
    try plan.finish(3, 2, false, 3);
    var spans: [3 * component_count]SourceSpan = undefined;
    const dims: LayerDims = .{ .experts = 3, .hidden = 128, .intermediate = 128 };
    const none: ?*const TestDrop = null;
    const out = try groupedLayerSpans(&plan, &pieces, dims, none, 5, 0, &spans);
    try t.expectEqual(@as(u8, 2), out.groups.count);
    try t.expectEqual(@as(u16, 2), out.groups.base[1]);
    try t.expectEqual(@as(u32, 32), out.groups.n[0][0]);
    try t.expectEqual(@as(u32, 48), out.groups.n[1][0]);
    try t.expectEqual(@as(u64, (2 * 32 + 48) * 64 * 2), out.weight_total[0]);
    // Expert 1 is the second of group 0, expert 2 the first of group 1.
    try t.expectEqual(SourceSpan{ .file = 0, .offset = 1010, .len = 10 }, spans[1 * component_count + 0]);
    try t.expectEqual(SourceSpan{ .file = 1, .offset = 2100, .len = 10 }, spans[2 * component_count + 1]);

    const one_gone: TestDrop = .{ .from = 1, .to = 2 };
    const dropped = try groupedLayerSpans(&plan, &pieces, dims, @as(?*const TestDrop, &one_gone), 5, 0, &spans);
    try t.expectEqual(@as(u16, 1), dropped.groups.dropped[0]);
    try t.expectEqual(@as(u64, (1 * 32 + 48) * 64 * 2), dropped.weight_total[0]);
    const all_gone: TestDrop = .{ .from = 2, .to = 3 };
    try expectError(error.DropEmptiesRateGroup, groupedLayerSpans(&plan, &pieces, dims, @as(?*const TestDrop, &all_gone), 5, 0, &spans));

    pieces[1][0].experts = 2;
    try expectError(error.TrellisGroupGeometry, groupedLayerSpans(&plan, &pieces, dims, none, 5, 0, &spans));
}

test "sushi coder index recognizes grouped qwen4 and mimo layouts" {
    const t = std.testing;
    for (TRELLIS_PREFIXES) |prefix| {
        var map: std.json.ObjectMap = .empty;
        defer {
            for (map.keys()) |key| t.allocator.free(key);
            map.deinit(t.allocator);
        }
        for (0..2) |layer| {
            for (0..2) |group| {
                for ([_][]const u8{ "gate", "up", "down" }) |proj| {
                    for ([_][]const u8{ "trellis", "suh", "svh" }) |part| {
                        const key = try std.fmt.allocPrint(t.allocator, "{s}{d}.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{ prefix, layer, proj, group, part });
                        try map.put(t.allocator, key, .{ .string = "experts.safetensors" });
                    }
                }
            }
        }
        try t.expect(trellisBankComplete(map, prefix, 0, 2));
        try t.expect(hasAnyTrellisKey(map, 2));
    }
}

test "a pack's widest rate-grouped layer is the most groups any one layer spans, and an ungrouped pack spans one" {
    const t = std.testing;
    var map: std.json.ObjectMap = .empty;
    defer {
        for (map.keys()) |key| t.allocator.free(key);
        map.deinit(t.allocator);
    }
    try map.put(t.allocator, try t.allocator.dupe(u8, "language_model.model.layers.0.mlp.switch_mlp.down_proj.weight"), .{ .string = "a" });
    try t.expectEqual(@as(u8, 1), widestRateGroupsOfMap(map));
    for ([_]u32{ 3, 11 }, 0..) |count, layer| for (0..count) |g| {
        const key = try std.fmt.allocPrint(t.allocator, "language_model.model.layers.{d}.mlp.switch_mlp.down_proj.g{d}.trellis", .{ layer + 1, g });
        try map.put(t.allocator, key, .{ .string = "a" });
    };
    try t.expectEqual(@as(u8, 11), widestRateGroupsOfMap(map));
}

test "exl3 pack: R3W-10 groupedLayerSpans rejects overflowing local*step and undersized spans" {
    var plan = gl.Layout.init(128, 128, .{ .n = 64 });
    var pieces: GroupPieces = @splat(@splat(.{}));
    for (0..3) |p| {
        var buf: [96]u8 = undefined;
        _ = try plan.add(try std.fmt.bufPrint(&buf, "{s}_proj.g0.trellis", .{projections[p]}), &.{ 3, 8, 8, 32 }, .u16);
        _ = try plan.add(try std.fmt.bufPrint(&buf, "{s}_proj.g0.suh", .{projections[p]}), &.{ 3, 128 }, .f16);
        _ = try plan.add(try std.fmt.bufPrint(&buf, "{s}_proj.g0.svh", .{projections[p]}), &.{ 3, 128 }, .f16);
        for (0..3) |part| {
            pieces[0][p * 3 + part] = .{ .file = 0, .base = 0, .per_expert = 10, .experts = 3 };
        }
    }
    try plan.finish(3, 2, false, 3);
    pieces[0][0].per_expert_file = (std.math.maxInt(u64) / 2) + 1;
    var spans: [3 * component_count]SourceSpan = undefined;
    const dims: LayerDims = .{ .experts = 3, .hidden = 128, .intermediate = 128 };
    const none: ?*const TestDrop = null;
    try expectError(error.InvalidExpertTensor, groupedLayerSpans(&plan, &pieces, dims, none, 0, 0, &spans));
    // Undersized spans buffer is also rejected cleanly.
    pieces[0][0].per_expert_file = 0;
    try expectError(error.TrellisGroupGeometry, groupedLayerSpans(&plan, &pieces, dims, none, 0, 0, spans[0 .. 3 * component_count - 1]));
}
