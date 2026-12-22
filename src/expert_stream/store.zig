//! Shard/safetensors store (`ExpertStore`, `SlabSpec`, `Component`) and profile-weighted per-layer allotment (`profiledAllotForVisits`).
//!
//! Kept strictly acyclic under `src/expert_stream/`: never imports `expert_stream.zig`,
//! higher `expert_stream/` leaves (`slabs`, `txn`, `prefetch`), `tensor/core.zig`, or arch modules.
const std = @import("std");
const mlx = @import("../tensor.zig");
const io_mod = @import("../expert_io.zig");
const quant = @import("../expert_quant.zig");
const plan_mod = @import("../expert_plan.zig");
const cache_mod = @import("cache.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const fixtures = @import("../expert_stream_fixtures_test.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;

const Geometry = quant.Geometry;
const SourceSpan = quant.SourceSpan;
const readExact = io_mod.readExact;

pub const Component = enum(u1) {
    gate_up,
    down,
};

const SourceFile = struct {
    name: []u8,
    fd: std.c.fd_t,
};

fn tensorLayoutFromCatalog(catalog: *const CheckpointCatalog, shard_name: []const u8, key: []const u8, shape_expected: [3]u64) !plan_mod.TensorLayout {
    const shard = catalog.shardByName(shard_name) orelse return error.MissingExpertShard;
    const entry = catalog.get(key) orelse return error.MissingExpertTensor;
    if (!std.mem.eql(u8, catalog.shardOf(entry).name, shard_name)) return error.MissingExpertTensor;
    const region = io_mod.tensorRegionFromEntry(shard, entry) catch return error.InvalidExpertTensor;
    if (region.dtype != .bf16 or region.rank != 3 or !std.mem.eql(u64, region.shape[0..3], &shape_expected)) return error.InvalidExpertTensor;
    if (region.tensor_bytes != 2 * shape_expected[0] * shape_expected[1] * shape_expected[2]) return error.InvalidExpertTensor;
    return .{ .data_offset = region.data_offset, .tensor_offset = region.tensor_offset, .tensor_bytes = region.tensor_bytes, .experts = @intCast(shape_expected[0]) };
}

pub const SlabSpec = struct {
    rows: u32,
    cols: u32,
    dtype: mlx.mlx_dtype,
    elem_bytes: u8,
    slot_bytes: u64,
    exl3: bool = false,
    packed_n: u32 = 0,
};

pub const ExpertStore = struct {
    allocator: std.mem.Allocator,
    geometry: Geometry,
    files: []SourceFile,
    spans: []SourceSpan,
    quantized: ?quant.QuantStore = null,

    fn sourceIndex(self: *const ExpertStore, layer: u16, expert: u16, component: Component) usize {
        return (@as(usize, layer) * self.geometry.experts + expert) * 2 + @backingInt(component);
    }

    pub fn span(self: *const ExpertStore, layer: u16, expert: u16, component: Component) SourceSpan {
        return self.spans[self.sourceIndex(layer, expert, component)];
    }

    pub fn layout(self: *const ExpertStore) quant.Layout {
        return if (self.quantized) |*q| q.layout else .bf16_fused;
    }

    pub fn componentCount(self: *const ExpertStore) usize {
        return if (self.quantized == null) 2 else quant.component_count;
    }

    pub fn spanAt(self: *const ExpertStore, layer: u16, expert: u16, ci: usize) SourceSpan {
        if (self.quantized) |*q| return q.span(layer, expert, @fromBackingInt(@intCast(ci)));
        return self.spans[(@as(usize, layer) * self.geometry.experts + expert) * 2 + ci];
    }

    pub fn hasExpertLayer(self: *const ExpertStore, layer: u16) bool {
        if (self.quantized) |*q| return q.hasExpertLayer(layer);
        return self.geometry.isMoeLayer(layer);
    }

    pub fn componentPresent(self: *const ExpertStore, ci: usize) bool {
        if (self.quantized) |*q| return q.componentPresent(@fromBackingInt(@intCast(ci)));
        return ci < 2;
    }

    pub fn slabSpec(self: *const ExpertStore, ci: usize) SlabSpec {
        if (self.quantized) |*q| {
            const c: quant.Component = @fromBackingInt(@intCast(ci));
            const dtype: mlx.mlx_dtype = switch (q.dtypeOf(c)) {
                .bf16 => .bfloat16,
                .f16 => .float16,
                .u16 => .uint16,
                .u8, .f8e4m3 => .uint8,
                .u32 => .uint32,
                .f32 => .float32,
                .other => .bfloat16,
            };
            const elem: u8 = switch (q.dtypeOf(c)) {
                .u8, .f8e4m3 => 1,
                .u32, .f32 => 4,
                .bf16, .f16, .u16 => 2,
                .other => 0,
            };
            return .{ .rows = q.rowsOf(c), .cols = q.colsOf(c), .dtype = dtype, .elem_bytes = elem, .slot_bytes = q.slotBytes(c), .exl3 = q.layout == .trellis_k4, .packed_n = q.packed_n[ci] };
        }
        const rows: u32 = if (ci == 0) 2 * self.geometry.intermediate else self.geometry.hidden;
        const cols: u32 = if (ci == 0) self.geometry.hidden else self.geometry.intermediate;
        return .{ .rows = rows, .cols = cols, .dtype = .bfloat16, .elem_bytes = 2, .slot_bytes = @as(u64, rows) * cols * 2 };
    }

    pub fn slabSpecAt(self: *const ExpertStore, layer: u16, ci: usize) SlabSpec {
        var spec = self.slabSpec(ci);
        if (!spec.exl3) return spec;
        spec.slot_bytes = self.spanAt(layer, 0, ci).len;
        if (spec.packed_n != 0) {
            const tiles = @as(u64, spec.rows) * (spec.cols / spec.packed_n);
            spec.packed_n = @intCast(spec.slot_bytes / (tiles * spec.elem_bytes));
            spec.cols = @intCast(spec.slot_bytes / (spec.rows * spec.elem_bytes));
        }
        return spec;
    }

    pub fn perExpertBytes(self: *const ExpertStore) u64 {
        if (self.quantized) |*q| return q.expertBytes();
        var total: u64 = 0;
        for (0..2) |ci| total += self.slabSpec(ci).slot_bytes;
        return total;
    }

    /// Largest single source span across every layer, expert, and component in the store.
    /// Uses the on-disk file span for strided TP slices so bounce/coalesce caps never
    /// under-size a single strided read.
    pub fn maxSpanBytes(self: *const ExpertStore) u64 {
        const spans = if (self.quantized) |*q| q.spans else self.spans;
        var max_len: u64 = 0;
        for (spans) |s| {
            const fl = if (s.strided) |st| io_mod.checkedStridedFileLen(s.len, st) orelse s.len else s.len;
            max_len = @max(max_len, fl);
        }
        return max_len;
    }

    pub fn fileCount(self: *const ExpertStore) usize {
        if (self.quantized) |*q| return q.files.len;
        return self.files.len;
    }

    pub fn fdAt(self: *const ExpertStore, i: usize) std.c.fd_t {
        if (self.quantized) |*q| return q.files[i].fd;
        return self.files[i].fd;
    }

    pub fn openLayoutFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: Geometry, chosen: quant.Layout) !ExpertStore {
        if (chosen == .bf16_fused) return openFromCatalog(allocator, catalog, geometry);
        const q = try quant.QuantStore.openForLayoutFromCatalog(allocator, catalog, geometry, chosen);
        return .{ .allocator = allocator, .geometry = geometry, .files = &.{}, .spans = &.{}, .quantized = q };
    }

    pub fn openLayout(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry, chosen: quant.Layout) !ExpertStore {
        if (CheckpointCatalog.currentFor(model_dir)) |cat| {
            return openLayoutFromCatalog(allocator, cat, geometry, chosen);
        }
        if (chosen == .bf16_fused) return open(allocator, model_dir, geometry);
        const q = try quant.QuantStore.openForLayout(allocator, model_dir, geometry, chosen);
        return .{ .allocator = allocator, .geometry = geometry, .files = &.{}, .spans = &.{}, .quantized = q };
    }

    pub fn openFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: Geometry) !ExpertStore {
        if (geometry.drop_n != 0) return error.ExpertDropUnsupported;
        const moe_end = geometry.moeEnd();
        if (geometry.layers == 0 or geometry.experts == 0 or geometry.hidden == 0 or geometry.intermediate == 0 or
            moe_end > geometry.layers or geometry.first_moe_layer > moe_end) return error.InvalidExpertGeometry;
        if (!catalog.has_index) return if (catalog.index_raw != null) error.InvalidSafetensorsIndex else error.FileNotFound;
        const weight_map = &catalog.weight_map;

        var files_list: std.ArrayList(SourceFile) = .empty;
        errdefer {
            for (files_list.items) |file| {
                _ = std.c.close(file.fd);
                allocator.free(file.name);
            }
            files_list.deinit(allocator);
        }
        const span_count = std.math.mul(usize, std.math.mul(usize, geometry.layers, geometry.experts) catch return error.InvalidExpertGeometry, 2) catch return error.InvalidExpertGeometry;
        const spans = try allocator.alloc(SourceSpan, span_count);
        errdefer allocator.free(spans);

        const openSource = struct {
            fn call(a: std.mem.Allocator, list: *std.ArrayList(SourceFile), dir_path: []const u8, name: []const u8) !u16 {
                for (list.items, 0..) |file, i| {
                    if (std.mem.eql(u8, file.name, name)) return @intCast(i);
                }
                if (list.items.len >= std.math.maxInt(u16)) return error.TooManyExpertShards;
                const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, name }, 0);
                defer a.free(path);
                const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
                if (fd < 0) return error.MissingExpertShard;
                errdefer _ = std.c.close(fd);
                _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
                const owned_name = try a.dupe(u8, name);
                errdefer a.free(owned_name);
                try list.append(a, .{ .name = owned_name, .fd = fd });
                return @intCast(list.items.len - 1);
            }
        }.call;

        var key_buf: [192]u8 = undefined;
        @memset(spans, .{ .file = 0, .offset = 0, .len = 0 });
        for (geometry.first_moe_layer..moe_end) |layer_usize| {
            const layer: u16 = @intCast(layer_usize);
            const gate_key = std.fmt.bufPrint(&key_buf, "{s}{d}.mlp.experts.gate_up_proj", .{ geometry.fused_prefix, layer }) catch return error.InvalidExpertGeometry;
            const gate_shard = weight_map.get(gate_key) orelse return error.MissingExpertTensor;
            const gate_layout = try tensorLayoutFromCatalog(catalog, gate_shard, gate_key, .{ geometry.experts, 2 * @as(u64, geometry.intermediate), geometry.hidden });
            const gate_file = try openSource(allocator, &files_list, catalog.dir_path, gate_shard);

            const down_key = std.fmt.bufPrint(&key_buf, "{s}{d}.mlp.experts.down_proj", .{ geometry.fused_prefix, layer }) catch return error.InvalidExpertGeometry;
            const down_shard = weight_map.get(down_key) orelse return error.MissingExpertTensor;
            const down_layout = try tensorLayoutFromCatalog(catalog, down_shard, down_key, .{ geometry.experts, geometry.hidden, geometry.intermediate });
            const down_file = try openSource(allocator, &files_list, catalog.dir_path, down_shard);

            for (0..geometry.experts) |expert_usize| {
                const expert: u16 = @intCast(expert_usize);
                const gate_span = try gate_layout.expertSpan(expert);
                const down_span = try down_layout.expertSpan(expert);
                const base = (@as(usize, layer) * geometry.experts + expert) * 2;
                spans[base] = .{ .file = gate_file, .offset = gate_span.offset, .len = gate_span.len };
                spans[base + 1] = .{ .file = down_file, .offset = down_span.offset, .len = down_span.len };
            }
        }

        return .{ .allocator = allocator, .geometry = geometry, .files = try files_list.toOwnedSlice(allocator), .spans = spans };
    }

    pub fn open(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry) !ExpertStore {
        if (geometry.drop_n != 0) return error.ExpertDropUnsupported;
        if (geometry.layers == 0 or geometry.experts == 0 or geometry.hidden == 0 or geometry.intermediate == 0) return error.InvalidExpertGeometry;
        if (CheckpointCatalog.currentFor(model_dir)) |cat| {
            return openFromCatalog(allocator, cat, geometry);
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        var cat = CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .require_index = true }) catch |err| return switch (err) {
            error.SafetensorsTensorOutOfBounds => error.ExpertTensorOutOfBounds,
            error.SafetensorsHeaderTooLarge,
            error.InvalidSafetensorsHeader,
            error.SafetensorsPayloadMismatch,
            error.SafetensorsUnexpectedEof,
            => error.InvalidExpertTensor,
            else => err,
        };
        defer cat.deinit();
        return openFromCatalog(allocator, &cat, geometry);
    }

    pub fn deinit(self: *ExpertStore) void {
        if (self.quantized) |*q| q.deinit();
        for (self.files) |file| {
            _ = std.c.close(file.fd);
            self.allocator.free(file.name);
        }
        if (self.files.len != 0) self.allocator.free(self.files);
        if (self.spans.len != 0) self.allocator.free(self.spans);
        self.* = undefined;
    }

    pub fn readSpan(self: *const ExpertStore, span_value: SourceSpan, dst: []u8) !void {
        if (span_value.file >= self.files.len or span_value.len != dst.len) return error.InvalidExpertRead;
        try readExact(self.files[span_value.file].fd, dst, span_value.offset);
    }

    pub fn readExpert(self: *const ExpertStore, layer: u16, expert: u16, dst: []u8) !void {
        if (self.quantized) |*q| return q.readExpert(layer, expert, dst);
        if (layer >= self.geometry.layers or expert >= self.geometry.experts) return error.ExpertOutOfRange;
        if (!self.hasExpertLayer(layer)) return error.ExpertLayerAbsent;
        const gate = self.span(layer, expert, .gate_up);
        const down = self.span(layer, expert, .down);
        if (dst.len != gate.len + down.len) return error.InvalidExpertRead;
        try self.readSpan(gate, dst[0..@intCast(gate.len)]);
        try self.readSpan(down, dst[@intCast(gate.len)..]);
    }
};

pub const visitWeightsFromSchedule = cache_mod.visitWeightsFromSchedule;
pub const visitWeightedAllot = cache_mod.visitWeightedAllot;

/// Each layer's cache bytes under the pack's profile and optional `--loop` visit schedule (`visit_layers`), indexed by
/// layer, or null for the uniform split. When `visit_layers` is null or every routed layer is visited equally (`depth <= 1`),
/// behavior is the plain per-layer allotment. When `--loop` visits core layers multiple times (`depth >= 2`), weights
/// per-layer demand by visit count (both with and without `expert_cache_profile.json`) so core layers promote toward
/// 100% residency within the same total cache byte budget.
pub fn profiledAllotForVisits(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    store: *const ExpertStore,
    geometry: Geometry,
    plan: plan_mod.CachePlan,
    visit_layers: ?[]const u16,
) !?[]u64 {
    const q = if (store.quantized) |*q| q else return null;
    var routed: usize = 0;
    for (0..geometry.layers) |li| {
        if (!store.hasExpertLayer(@intCast(li))) continue;
        if (q.groupsOf(@intCast(li)) == null) return null;
        routed += 1;
    }
    if (routed == 0) return null;

    const routed_visits = try allocator.alloc(u32, routed);
    defer allocator.free(routed_visits);
    const has_loop = blk: {
        const vl = visit_layers orelse {
            @memset(routed_visits, 1);
            break :blk false;
        };
        const layer_visits = try allocator.alloc(u32, geometry.layers);
        defer allocator.free(layer_visits);
        _ = visitWeightsFromSchedule(layer_visits, vl);
        var min_v: u32 = std.math.maxInt(u32);
        var max_v: u32 = 0;
        var ri: usize = 0;
        for (0..geometry.layers) |li| {
            if (!store.hasExpertLayer(@intCast(li))) continue;
            routed_visits[ri] = layer_visits[li];
            min_v = @min(min_v, routed_visits[ri]);
            max_v = @max(max_v, routed_visits[ri]);
            ri += 1;
        }
        break :blk max_v > min_v;
    };

    var profile_opt = plan_mod.readCacheProfile(allocator, model_dir, routed, geometry.experts);
    defer if (profile_opt) |*p| p.deinit(allocator);
    if (!has_loop and profile_opt == null) return null;

    const uniform = @as(u64, plan.slots_per_layer) * plan.expert_bytes;
    const per = try allocator.alloc(u64, 4 * routed);
    defer allocator.free(per);
    const mean = per[0..routed];
    const full = per[routed .. 2 * routed];
    const floor = per[2 * routed .. 3 * routed];
    const split = per[3 * routed ..];
    var r: usize = 0;
    for (0..geometry.layers) |li| {
        const g = if (store.hasExpertLayer(@intCast(li))) q.groupsOf(@intCast(li)).? else continue;
        var raw_full: u64 = 0;
        for (0..g.count) |gi| raw_full += @as(u64, g.keptOf(gi)) * g.expertBytes(gi, geometry.hidden, geometry.intermediate);
        // Include `padBytes()` in `full[r]` (`g.allBytes`) unconditionally so `GroupedLayer.sizePools(full[r])`
        // awards every rate group all `keptOf(gi)` slots (100% resident) and enables per-layer resident GPU bypass
        // (`buildFullLayerResidentMaps`) on both looped and non-looped profiled loads within the same cache budget.
        full[r] = g.allBytes(geometry.hidden, geometry.intermediate);
        mean[r] = raw_full / geometry.kept();
        // A quarter of the uniform share keeps a cold layer from thrashing on a prompt unlike the calibration routes.
        floor[r] = @max(g.floorBytes(geometry.hidden, geometry.intermediate), uniform / 4);
        r += 1;
    }
    const counts: ?[]const []const u64 = if (profile_opt) |p| p.counts else null;
    if (!visitWeightedAllot(split, counts, routed_visits, mean, full, floor, uniform, uniform * routed)) return null;
    const out = try allocator.alloc(u64, geometry.layers);
    @memset(out, 0);
    r = 0;
    for (0..geometry.layers) |li| {
        if (!store.hasExpertLayer(@intCast(li))) continue;
        out[li] = split[r];
        r += 1;
    }
    return out;
}

test "expert store maps fused safetensors spans and reads identical bytes" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const header = "{\"model.language_model.layers.0.mlp.experts.gate_up_proj\":{\"dtype\":\"BF16\",\"shape\":[3,2,2],\"data_offsets\":[0,24]},\"model.language_model.layers.0.mlp.experts.down_proj\":{\"dtype\":\"BF16\",\"shape\":[3,2,1],\"data_offsets\":[24,36]}}";
    const file_bytes = try t.allocator.alloc(u8, 8 + header.len + 36);
    defer t.allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    for (file_bytes[8 + header.len ..], 0..) |*b, i| b.* = @intCast(i);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = file_bytes });
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"weight_map\":{\"model.language_model.layers.0.mlp.experts.gate_up_proj\":\"model-00001-of-00001.safetensors\",\"model.language_model.layers.0.mlp.experts.down_proj\":\"model-00001-of-00001.safetensors\"}}",
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    var store = try ExpertStore.open(t.allocator, path_buf[0..path_len], .{ .layers = 1, .experts = 3, .hidden = 2, .intermediate = 1 });
    defer store.deinit();
    const data_offset: u64 = 8 + header.len;
    try t.expectEqual(SourceSpan{ .file = 0, .offset = data_offset, .len = 8 }, store.span(0, 0, .gate_up));
    try t.expectEqual(SourceSpan{ .file = 0, .offset = data_offset + 16, .len = 8 }, store.span(0, 2, .gate_up));
    try t.expectEqual(SourceSpan{ .file = 0, .offset = data_offset + 24 + 8, .len = 4 }, store.span(0, 2, .down));
    var got: [12]u8 = undefined;
    try store.readExpert(0, 1, &got);
    try t.expectEqualSlices(u8, file_bytes[8 + header.len + 8 .. 8 + header.len + 16], got[0..8]);
    try t.expectEqualSlices(u8, file_bytes[8 + header.len + 28 .. 8 + header.len + 32], got[8..12]);
}

test "real qwen expert store spans and source bytes are exact" {
    const t = std.testing;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try @import("../test_models.zig").packPath(&path_buf, "Qwen/Qwen3.8-Flash-Next");
    var dir = std.Io.Dir.openDirAbsolute(t.io, path, .{}) catch return error.SkipZigTest;
    dir.close(t.io);
    var store = try ExpertStore.open(t.allocator, path, .{ .layers = 48, .experts = 512, .hidden = 2560, .intermediate = 640 });
    defer store.deinit();
    const gate_first = store.span(2, 0, .gate_up);
    const gate_last = store.span(2, 511, .gate_up);
    const down_first = store.span(2, 0, .down);
    const down_last = store.span(2, 511, .down);
    try t.expectEqual(@as(u64, 6_553_600), gate_first.len);
    try t.expectEqual(@as(u64, 3_276_800), down_first.len);
    try t.expectEqual(@as(u64, 511 * 6_553_600), gate_last.offset - gate_first.offset);
    try t.expectEqual(@as(u64, 511 * 3_276_800), down_last.offset - down_first.offset);
    const combined = try t.allocator.alloc(u8, 9_830_400);
    defer t.allocator.free(combined);
    const direct = try t.allocator.alloc(u8, 9_830_400);
    defer t.allocator.free(direct);
    try store.readExpert(2, 17, combined);
    const gate = store.span(2, 17, .gate_up);
    const down = store.span(2, 17, .down);
    try readExact(store.files[gate.file].fd, direct[0..@intCast(gate.len)], gate.offset);
    try readExact(store.files[down.file].fd, direct[@intCast(gate.len)..], down.offset);
    try t.expectEqualSlices(u8, direct, combined);
}

test "expert stream MXFP4 header spans and fills preserve native bytes" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try fixtures.writeTinyMxfp4Checkpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const geometry = Geometry{
        .layers = 2,
        .experts = 2,
        .hidden = 32,
        .intermediate = 32,
        .first_moe_layer = 1,
    };
    var store = try ExpertStore.openLayout(t.allocator, path_buf[0..path_len], geometry, .mxfp4_split);
    defer store.deinit();

    try t.expectEqual(quant.Layout.mxfp4_split, store.layout());
    try t.expect(!store.hasExpertLayer(0));
    try t.expect(store.hasExpertLayer(1));
    try t.expectEqual(@as(usize, quant.component_count), store.componentCount());
    for (0..quant.component_count) |ci| {
        const c: quant.Component = @fromBackingInt(@intCast(ci));
        try t.expectEqual(@as(u64, 0), store.spanAt(0, 0, ci).len);
        if (quant.partOf(c) == .biases) {
            try t.expect(!store.componentPresent(ci));
            try t.expectEqual(@as(u64, 0), store.slabSpec(ci).slot_bytes);
            try t.expectEqual(@as(u8, 0), store.slabSpec(ci).elem_bytes);
        } else if (quant.partOf(c) == .scales) {
            try t.expectEqual(mlx.mlx_dtype.uint8, store.slabSpec(ci).dtype);
            try t.expectEqual(@as(u8, 1), store.slabSpec(ci).elem_bytes);
        }
    }

    var destination = try t.allocator.alloc(u8, @intCast(store.perExpertBytes()));
    defer t.allocator.free(destination);
    var fills: std.ArrayList(io_mod.FillSpan) = .empty;
    defer fills.deinit(t.allocator);
    var at: usize = 0;
    for (0..quant.component_count) |ci| {
        if (!store.componentPresent(ci)) continue;
        const source = store.spanAt(1, 1, ci);
        const len: usize = @intCast(source.len);
        try fills.append(t.allocator, .{ .file = source.file, .offset = source.offset, .len = source.len, .dst = destination[at..][0..len].ptr });
        at += len;
    }
    try t.expectEqual(destination.len, at);

    const fds = try t.allocator.alloc(std.c.fd_t, store.fileCount());
    defer t.allocator.free(fds);
    for (fds, 0..) |*fd, i| fd.* = store.fdAt(i);
    var fill_plan = try io_mod.FillPlan.init(t.allocator, fills.items, 64 * 1024 * 1024, 1, false);
    defer fill_plan.deinit();
    const pool = try io_mod.FillPool.create(t.allocator, .{ .workers = 1 });
    defer pool.destroy();
    try pool.run(fds, &fill_plan);

    at = 0;
    for (0..quant.component_count) |ci| {
        if (!store.componentPresent(ci)) continue;
        const source = store.spanAt(1, 1, ci);
        const len: usize = @intCast(source.len);
        try t.expectEqualSlices(u8, raw[@intCast(source.offset)..][0..len], destination[at..][0..len]);
        at += len;
    }
}

test "a uniform EXL3 layout reaches its shards: only grouped or pruned packs refuse streaming" {
    const t = std.testing;
    const opened = ExpertStore.openLayout(t.allocator, "/missing-sushi-coder-pack", .{ .layers = 2, .experts = 4, .hidden = 128, .intermediate = 128 }, .trellis_k4);
    if (opened) |store| {
        var s = store;
        s.deinit();
        return error.TestUnexpectedResult;
    } else |err| try t.expect(err != error.TrellisRaggedStreamingUnsupported and err != error.TrellisRateGroupsStreamingUnsupported);
}

test "expert stream profiledAllotForVisits: non-loop full layer includes padBytes within total budget" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // Heavily skewed profile: routed layer 0 reaches full capacity, layer 1 takes the remainder.
    try tmp.dir.writeFile(io, .{
        .sub_path = plan_mod.cache_profile_file,
        .data = "{\"version\":1,\"layers\":[[1000,1000,1000,1000,1000,1000,0],[10,1,0,0,0,0,0]]}",
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var lg: quant.LayerGroups = .{ .count = 2, .align_bytes = 16384 };
    lg.base[0..2].* = .{ 0, 3 };
    lg.experts[0..2].* = .{ 3, 3 };
    lg.n[0] = .{ 48, 48, 48 };
    lg.n[1] = .{ 32, 32, 32 };

    const geometry: Geometry = .{ .layers = 2, .experts = 6, .hidden = 1024, .intermediate = 1024, .first_moe_layer = 0 };
    var raw_full: u64 = 0;
    for (0..lg.count) |gi| raw_full += @as(u64, lg.keptOf(gi)) * lg.expertBytes(gi, geometry.hidden, geometry.intermediate);
    const full_with_pad = lg.allBytes(geometry.hidden, geometry.intermediate);
    try t.expect(full_with_pad > raw_full);

    var layer_groups = [_]quant.LayerGroups{ lg, lg };
    const qstore: quant.QuantStore = .{
        .allocator = t.allocator,
        .geometry = geometry,
        .layout = .trellis_k4,
        .files = &.{},
        .spans = &.{},
        .slot_bytes = @splat(0),
        .rows = @splat(0),
        .cols = @splat(0),
        .dtypes = @splat(.u16),
        .geoms = @splat(.{ .bits = 4, .group_size = 16 }),
        .layer_groups = &layer_groups,
    };
    const store: ExpertStore = .{
        .allocator = t.allocator,
        .geometry = geometry,
        .files = &.{},
        .spans = &.{},
        .quantized = qstore,
    };
    const expert_bytes = raw_full / geometry.kept();
    // 5 slots/layer uniform budget across 2 layers (10 * expert_bytes): enough to give layer 0 all 6 experts + padBytes
    // while keeping layer 1 above its floor, without exceeding `uniform * routed`.
    const plan: plan_mod.CachePlan = .{
        .slots_per_layer = 5,
        .expert_bytes = expert_bytes,
        .cache_bytes = 10 * expert_bytes,
        .workspace_bytes = 0,
        .bounce_bytes = 0,
        .layer_bytes = 5 * expert_bytes,
        .prefill_peak_bytes = 0,
    };
    const out = (try profiledAllotForVisits(t.allocator, path, &store, geometry, plan, null)).?;
    defer t.allocator.free(out);
    try t.expectEqual(full_with_pad, out[0]);
    try t.expect(out[0] + out[1] <= 10 * expert_bytes);
}

test "ExpertStore.maxSpanBytes uses strided on-disk file length for TP slices" {
    const t = std.testing;
    const geometry: Geometry = .{ .layers = 1, .experts = 1, .hidden = 1024, .intermediate = 1024, .first_moe_layer = 0 };
    // Logical TP4 slice: 4 outer strips * 4 MiB = 16 MiB, strided across 16 MiB rows -> 3 * 16 + 4 = 52 MiB on disk.
    const piece: u64 = 4 * 1024 * 1024;
    const stride: u64 = 16 * 1024 * 1024;
    var spans = [_]SourceSpan{
        .{ .file = 0, .offset = 0, .len = 4 * piece, .strided = .{ .outer = 4, .piece = piece, .stride = stride } },
    };
    const store: ExpertStore = .{
        .allocator = t.allocator,
        .geometry = geometry,
        .files = &.{},
        .spans = &spans,
        .quantized = null,
    };
    try t.expectEqual(@as(u64, 3 * stride + piece), store.maxSpanBytes());
}
