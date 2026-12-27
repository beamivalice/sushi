// Unit tests extracted from src/expert_stream.zig.
const std = @import("std");
const fixtures = @import("expert_stream_fixtures_test.zig");
const expert_stats = @import("expert_stats.zig");
const fill_marks = @import("fill_marks.zig");
const mlx = @import("tensor.zig");
const core = @import("tensor/core.zig");
const io_mod = @import("expert_io.zig");
const kernels = @import("expert_bf16_kernels.zig");
const quant = @import("expert_quant.zig");
const plan_mod = @import("expert_plan.zig");
const sushi_trellis = @import("sushi_trellis");
const cache_mod = @import("expert_stream/cache.zig");
const slabs_mod = @import("expert_stream/slabs.zig");
const sut = @import("expert_stream.zig");
const AsyncTask = sut.AsyncTask;
const BREAKDOWN_EVERY = sut.BREAKDOWN_EVERY;
const CacheSnapshot = sut.CacheSnapshot;
const Component = sut.Component;
const Engine = sut.Engine;
const ExpertStore = sut.ExpertStore;
const FILL_WORKERS = sut.FILL_WORKERS;
const FillWaitHook = sut.FillWaitHook;
const Geometry = sut.Geometry;
const GroupCache = sut.GroupCache;
const GroupResolution = sut.GroupResolution;
const Options = sut.Options;
const PrefetchCredit = sut.PrefetchCredit;
const RouteScratch = sut.RouteScratch;
const activeFillWaitHook = sut.activeFillWaitHook;
const armFillWaitHook = sut.armFillWaitHook;

const expectError = @import("test_expect.zig").expectError;

fn markResolvedReady(cache: *GroupCache, resolution: *const GroupResolution) void {
    for (resolution.bindings) |binding| {
        if (binding.hit) continue;
        if (binding.slot) |slot| cache.markReady(slot);
    }
}

test "expert stream slab operand preserves direct gather output" {
    try mlx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const gate_key = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    const down_key = "model.language_model.layers.0.mlp.experts.down_proj";
    const header = try std.fmt.allocPrint(t.allocator, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[2,2,2],\"data_offsets\":[0,16]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[2,2,1],\"data_offsets\":[16,24]}}}}", .{ gate_key, down_key });
    defer t.allocator.free(header);
    const file_bytes = try t.allocator.alloc(u8, 8 + header.len + 24);
    defer t.allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    const weights = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080, 0x4100, 0x4110, 0x4120, 0x4130, 0x40a0, 0x40c0, 0x4140, 0x4150 };
    @memcpy(file_bytes[8 + header.len ..], std.mem.sliceAsBytes(&weights));
    try tmp.dir.writeFile(io, .{ .sub_path = "experts.safetensors", .data = file_bytes });
    const index = try std.fmt.allocPrint(t.allocator, "{{\"weight_map\":{{\"{s}\":\"experts.safetensors\",\"{s}\":\"experts.safetensors\"}}}}", .{ gate_key, down_key });
    defer t.allocator.free(index);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    const s = mlx.gpuStream();
    var engine = try Engine.initWithOptions(t.allocator, path_buf[0..path_len], .{ .layers = 1, .experts = 2, .hidden = 2, .intermediate = 1 }, 12, s, .{ .bounce_size = 1 << 20 });
    defer engine.deinit();
    {
        var prepared = try engine.prepareHost(0, &.{0});
        defer prepared.deinit();
        const x_data = [_]u16{ 0x3f80, 0x3f80 };
        const x = mlx.mlx_array_new_data(&x_data, &[_]c_int{ 1, 1, 1, 1, 2 }, 5, .bfloat16);
        defer _ = mlx.mlx_array_free(x);
        const ids_data = [_]u32{0};
        const ids = mlx.mlx_array_new_data(&ids_data, &[_]c_int{ 1, 1, 1 }, 3, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        const no_idx = mlx.mlx_array{ .ctx = null };
        var streamed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(streamed);
        try mlx.check(mlx.mlx_gather_mm(&streamed, x, prepared.gate, no_idx, ids, false, s));
        const direct_raw = mlx.mlx_array_new_data(std.mem.sliceAsBytes(weights[0..2]).ptr, &[_]c_int{ 1, 1, 2 }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(direct_raw);
        var direct_w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(direct_w);
        try mlx.check(mlx.mlx_transpose_axes(&direct_w, direct_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        var direct = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(direct);
        try mlx.check(mlx.mlx_gather_mm(&direct, x, direct_w, no_idx, ids, false, s));
        try mlx.check(mlx.mlx_array_eval(streamed));
        try mlx.check(mlx.mlx_array_eval(direct));
        const direct_bytes = mlx.mlx_array_size(direct) * @sizeOf(u16);
        const streamed_bytes = mlx.mlx_array_size(streamed) * @sizeOf(u16);
        try t.expectEqual(direct_bytes, streamed_bytes);
        try t.expectEqualSlices(u8, @as([*]const u8, @ptrCast(mlx.mlx_array_data_bfloat16(direct).?))[0..direct_bytes], @as([*]const u8, @ptrCast(mlx.mlx_array_data_bfloat16(streamed).?))[0..streamed_bytes]);
    }
    var workspace = try engine.prepareHost(0, &.{ 0, 1 });
    defer workspace.deinit();
    try t.expect(workspace.workspace);
    try t.expectEqualSlices(u16, &.{ 0, 1 }, workspace.remapped);
    var workspace_gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(workspace_gate);
    try mlx.check(mlx.mlx_contiguous(&workspace_gate, workspace.gate, false, s));
    try mlx.check(mlx.mlx_array_eval(workspace_gate));
    try t.expectEqualSlices(u16, &.{ 0x3f80, 0x4000, 0x4100, 0x4110 }, mlx.mlx_array_data_bfloat16(workspace_gate).?[0..4]);
}

fn writeTinyExpertCheckpointLayers(allocator: std.mem.Allocator, dir: std.Io.Dir, layers: u16, experts: u16, hidden: u32, inter: u32) ![]u8 {
    const io = std.testing.io;
    if (layers == 0 or experts == 0 or hidden == 0 or inter == 0) return error.InvalidTestGeometry;
    const gate_bytes = @as(usize, experts) * 2 * @as(usize, inter) * @as(usize, hidden) * 2;
    const down_bytes = @as(usize, experts) * @as(usize, hidden) * @as(usize, inter) * 2;
    const per_layer = gate_bytes + down_bytes;

    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);
    try header.append(allocator, '{');
    for (0..layers) |layer_usize| {
        if (layer_usize != 0) try header.append(allocator, ',');
        const layer = @as(u16, @intCast(layer_usize));
        const layer_offset = layer_usize * per_layer;
        const piece = try std.fmt.allocPrint(
            allocator,
            "\"model.language_model.layers.{d}.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}},\"model.language_model.layers.{d}.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}",
            .{
                layer,
                experts,
                2 * inter,
                hidden,
                layer_offset,
                layer_offset + gate_bytes,
                layer,
                experts,
                hidden,
                inter,
                layer_offset + gate_bytes,
                layer_offset + per_layer,
            },
        );
        defer allocator.free(piece);
        try header.appendSlice(allocator, piece);
    }
    try header.append(allocator, '}');

    const payload_bytes = @as(usize, layers) * per_layer;
    const file_bytes = try allocator.alloc(u8, 8 + header.items.len + payload_bytes);
    errdefer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.items.len, .little);
    @memcpy(file_bytes[8..][0..header.items.len], header.items);
    for (file_bytes[8 + header.items.len ..], 0..) |*b, i| b.* = @intCast(i % 251);
    try dir.writeFile(io, .{ .sub_path = "experts.safetensors", .data = file_bytes });

    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(allocator);
    try index.appendSlice(allocator, "{\"weight_map\":{");
    for (0..layers) |layer_usize| {
        if (layer_usize != 0) try index.append(allocator, ',');
        const layer = @as(u16, @intCast(layer_usize));
        const piece = try std.fmt.allocPrint(
            allocator,
            "\"model.language_model.layers.{d}.mlp.experts.gate_up_proj\":\"experts.safetensors\",\"model.language_model.layers.{d}.mlp.experts.down_proj\":\"experts.safetensors\"",
            .{ layer, layer },
        );
        defer allocator.free(piece);
        try index.appendSlice(allocator, piece);
    }
    try index.appendSlice(allocator, "}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    return file_bytes;
}

test "expert stream zero copy hit refills nothing and keeps the slab operand" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try fixtures.writeTinyExpertCheckpoint(t.allocator, tmp.dir, 4, 64, 64);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const path = path_buf[0..path_len];
    const geom = Geometry{ .layers = 1, .experts = 4, .hidden = 64, .intermediate = 64 };
    const s = mlx.gpuStream();
    var zero = try Engine.initWithOptions(t.allocator, path, geom, 2 * 24576, s, .{ .bounce_size = 1 << 20 });
    defer zero.deinit();
    try t.expectEqual(@as(u64, 0), zero.fallback_imports);
    try t.expectEqual(@as(u64, 2 * @as(u64, geom.layers) + 2), zero.slab_imports);

    var first = try zero.prepareHost(0, &.{1});
    const slot = first.remapped[0];
    try t.expect(slot < 2);
    const slab_ptr = zero.cacheSlotBytes(0, slot, .gate_up).ptr;
    first.deinit();
    try t.expectEqual(@as(u64, 1), zero.fill_experts_total);
    try t.expect(zero.slotReady(0, slot));

    var second = try zero.prepareHost(0, &.{1});
    defer second.deinit();
    try t.expectEqual(@as(u64, 1), zero.fill_experts_total);
    try t.expectEqual(slot, second.remapped[0]);
    try t.expectEqual(slab_ptr, zero.cacheSlotBytes(0, slot, .gate_up).ptr);

    const gate_span = zero.store.span(0, 1, .gate_up);
    try t.expectEqualSlices(u8, raw[@intCast(gate_span.offset)..][0..@intCast(gate_span.len)], zero.cacheSlotBytes(0, slot, .gate_up));
    const down_span = zero.store.span(0, 1, .down);
    try t.expectEqualSlices(u8, raw[@intCast(down_span.offset)..][0..@intCast(down_span.len)], zero.cacheSlotBytes(0, slot, .down));
    try t.expectEqual(@as(u64, 0), slabs_mod.shared().slab_release_timeouts.load(.monotonic));
}

const TinyEngine = struct {
    tmp: std.testing.TmpDir,
    raw: []u8,
    engine: Engine,

    fn open(slots: u16, experts: u16) !TinyEngine {
        const t = std.testing;
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const raw = try fixtures.writeTinyExpertCheckpoint(t.allocator, tmp.dir, experts, 64, 64);
        errdefer t.allocator.free(raw);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try tmp.dir.realPath(t.io, &path_buf);
        const geom = Geometry{ .layers = 1, .experts = experts, .hidden = 64, .intermediate = 64 };
        const engine = try Engine.initWithOptions(t.allocator, path_buf[0..path_len], geom, @as(u64, slots) * 24576, mlx.gpuStream(), .{ .io_workers = 2, .bounce_size = 1 << 20 });
        return .{ .tmp = tmp, .raw = raw, .engine = engine };
    }

    fn close(self: *TinyEngine) void {
        self.engine.deinit();
        std.testing.allocator.free(self.raw);
        self.tmp.cleanup();
    }

    fn anyReady(self: *const TinyEngine) bool {
        for (self.engine.layers[0].cache.ready) |flag| {
            if (flag) return true;
        }
        return false;
    }
};

const TinyLayersEngine = struct {
    tmp: std.testing.TmpDir,
    raw: []u8,
    engine: Engine,

    fn open(slots: u16, layers: u16, first_moe_layer: u16, experts: u16) !TinyLayersEngine {
        const t = std.testing;
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const raw = try writeTinyExpertCheckpointLayers(t.allocator, tmp.dir, layers, experts, 64, 64);
        errdefer t.allocator.free(raw);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try tmp.dir.realPath(t.io, &path_buf);
        const geom = Geometry{
            .layers = layers,
            .experts = experts,
            .hidden = 64,
            .intermediate = 64,
            .first_moe_layer = first_moe_layer,
        };
        const requested = @as(u64, slots) * @as(u64, plan_mod.moeLayerCount(geom)) * 24576;
        const engine = try Engine.initWithOptions(t.allocator, path_buf[0..path_len], geom, requested, mlx.gpuStream(), .{ .io_workers = 2, .bounce_size = 1 << 20 });
        return .{ .tmp = tmp, .raw = raw, .engine = engine };
    }

    fn close(self: *TinyLayersEngine) void {
        self.engine.deinit();
        std.testing.allocator.free(self.raw);
        self.tmp.cleanup();
    }
};

test "expert stream warm cache floors 80 percent, including zero and one slot" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 0), plan_mod.warmSlotCount(0));
    try t.expectEqual(@as(u16, 0), plan_mod.warmSlotCount(1));
    try t.expectEqual(@as(u16, 1), plan_mod.warmSlotCount(2));
    try t.expectEqual(@as(u16, 3), plan_mod.warmSlotCount(4));
    try t.expectEqual(@as(u16, 4), plan_mod.warmSlotCount(5));

    var fixture = try TinyEngine.open(1, 4);
    defer fixture.close();
    try t.expectEqual(@as(u16, 0), fixture.engine.warmSlotsPerLayer());
    try fixture.engine.warmCache();
    try t.expectEqual(@as(u64, 0), fixture.engine.fill_experts_total);
    for (fixture.engine.layers[0].cache.ready) |ready| try t.expect(!ready);
}

test "expert stream warm cache fills lowest experts in every active layer and is a hit thereafter" {
    const t = std.testing;
    var fixture = try TinyLayersEngine.open(5, 3, 1, 8);
    defer fixture.close();
    const engine = &fixture.engine;
    try t.expectEqual(@as(u16, 5), engine.plan.slots_per_layer);
    const warm_count = plan_mod.warmSlotCount(engine.plan.slots_per_layer);
    try t.expectEqual(warm_count, engine.warmSlotsPerLayer());
    try t.expectEqual(@as(u16, 4), warm_count);

    engine.layers[1].stats = .{ .groups = 71, .hits = 72, .misses = 73, .fill_bytes = 74, .host_sync_ns = 75, .fill_ns = 76, .compute_ns = 77 };
    try engine.warmCache();
    try t.expectEqual(@as(u64, 8), engine.fill_experts_total);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    try t.expect(!engine.layers[0].active);
    try t.expectEqual(@as(u64, 1), engine.layers[0].cache.tick);
    try t.expectEqual(@as(u64, 71), engine.layers[1].stats.groups);
    try t.expectEqual(@as(u64, 72), engine.layers[1].stats.hits);
    try t.expectEqual(@as(u64, 73), engine.layers[1].stats.misses);
    try t.expectEqual(@as(u64, 74), engine.layers[1].stats.fill_bytes);
    try t.expectEqual(@as(u64, 75), engine.layers[1].stats.host_sync_ns);
    try t.expectEqual(@as(u64, 76), engine.layers[1].stats.fill_ns);
    try t.expectEqual(@as(u64, 77), engine.layers[1].stats.compute_ns);

    for (1..3) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        try t.expectEqual(@as(u64, 1) + warm_count, engine.layers[layer].cache.tick);
        for (0..warm_count) |expert_usize| {
            const expert: u16 = @intCast(expert_usize);
            const raw_slot = engine.layers[layer].cache.expert_to_slot[expert];
            try t.expect(raw_slot >= 0);
            const slot: u16 = @intCast(raw_slot);
            try t.expect(engine.slotReady(layer, slot));
            for ([_]Component{ .gate_up, .down }) |component| {
                const source = engine.store.span(layer, expert, component);
                const want = fixture.raw[@intCast(source.offset)..][0..@intCast(source.len)];
                try t.expectEqualSlices(u8, want, engine.cacheSlotBytes(layer, slot, component));
            }
        }
        try t.expectEqual(std.math.maxInt(u16), engine.layers[layer].cache.slot_to_expert[4]);
        try t.expect(!engine.layers[layer].cache.ready[4]);
    }

    const fills = engine.fill_experts_total;
    const fill_bytes = engine.fill_bytes_total;
    var hit = try engine.prepareHost(1, &.{ 0, 1, 2, 3 });
    hit.deinit();
    try engine.warmCache();
    try t.expectEqual(fills, engine.fill_experts_total);
    try t.expectEqual(fill_bytes, engine.fill_bytes_total);
}

test "expert stream warm cache leaves an active layer reusable after a fill error" {
    const t = std.testing;
    var fixture = try TinyLayersEngine.open(5, 3, 1, 8);
    defer fixture.close();
    const engine = &fixture.engine;
    const bad_index = (1 * @as(usize, 8) + 0) * 2 + @backingInt(Component.down);
    const good = engine.store.spans[bad_index];
    engine.store.spans[bad_index] = .{ .file = good.file, .offset = 1 << 40, .len = good.len };
    try expectError(error.FillSpanPastEof, engine.warmCache());
    engine.store.spans[bad_index] = good;

    try t.expectEqual(@as(u64, 0), engine.fill_experts_total);
    for (engine.layers[1].cache.ready) |ready| try t.expect(!ready);
    for (engine.layers[1].cache.expert_to_slot) |slot| try t.expectEqual(@as(i32, -1), slot);

    try engine.warmCache();
    try t.expectEqual(@as(u64, 8), engine.fill_experts_total);
}

test "expert stream a failed component fill leaves no ready slot" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    const down_index = (0 * @as(usize, 4) + 1) * 2 + 1;
    const good = engine.store.spans[down_index];
    engine.store.spans[down_index] = .{ .file = good.file, .offset = 1 << 40, .len = good.len };
    try expectError(error.FillSpanPastEof, engine.prepareHost(0, &.{1}));
    try t.expect(!fixture.anyReady());
    try t.expectEqual(@as(i32, -1), engine.layers[0].cache.expert_to_slot[1]);

    engine.store.spans[down_index] = good;
    var recovered = try engine.prepareHost(0, &.{1});
    defer recovered.deinit();
    const slot = recovered.remapped[0];
    try t.expect(engine.slotReady(0, slot));
    try t.expectEqualSlices(u8, fixture.raw[@intCast(good.offset)..][0..@intCast(good.len)], engine.cacheSlotBytes(0, slot, .down));
}

test "expert stream a failed fill never serves the expert whose slot it took" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    var warm = try engine.prepareHost(0, &.{ 0, 1 });
    warm.deinit();
    try t.expectEqual(@as(u64, 2), engine.fill_experts_total);
    const victim_slot: u16 = @intCast(engine.layers[0].cache.expert_to_slot[0]);
    try t.expect(engine.slotReady(0, victim_slot));

    const down_index = (0 * @as(usize, 4) + 2) * 2 + 1;
    const good = engine.store.spans[down_index];
    engine.store.spans[down_index] = .{ .file = good.file, .offset = 1 << 40, .len = good.len };
    try expectError(error.FillSpanPastEof, engine.prepareHost(0, &.{2}));
    engine.store.spans[down_index] = good;

    try t.expect(!engine.slotReady(0, victim_slot));
    try t.expectEqual(@as(i32, -1), engine.layers[0].cache.expert_to_slot[0]);

    var again = try engine.prepareHost(0, &.{0});
    defer again.deinit();
    try t.expectEqual(@as(u64, 3), engine.fill_experts_total);
    const gate_span = engine.store.span(0, 0, .gate_up);
    try t.expectEqualSlices(u8, fixture.raw[@intCast(gate_span.offset)..][0..@intCast(gate_span.len)], engine.cacheSlotBytes(0, again.remapped[0], .gate_up));
}

test "expert stream never serves a hit from a slab that is still filling" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    var warm = try engine.prepareHost(0, &.{1});
    const slot = warm.remapped[0];
    warm.deinit();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);

    engine.layers[0].cache.ready[slot] = false;
    var refilled = try engine.prepareHost(0, &.{1});
    try t.expectEqual(@as(u64, 2), engine.fill_experts_total);
    refilled.deinit();
    engine.drainPendingReaders();

    _ = try engine.layers[0].slabs[0].slab.?.tryBeginFill();
    try expectError(error.SlabFilling, engine.prepareHost(0, &.{2}));
    slabs_mod.abortFill(&engine.layers[0].slabs[0]);
}

test "expert stream a failure after the first lease leaves every slab reusable" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    const real = engine.layers[0].slabs[1].slab.?.allocator;
    engine.layers[0].slabs[1].slab.?.allocator = failing.allocator();
    try expectError(error.OutOfMemory, engine.prepareHost(0, &.{1}));
    engine.layers[0].slabs[1].slab.?.allocator = real;

    var after = try engine.prepareHost(0, &.{2});
    defer after.deinit();
    const slot = after.remapped[0];
    const gate_span = engine.store.span(0, 2, .gate_up);
    try t.expectEqualSlices(u8, fixture.raw[@intCast(gate_span.offset)..][0..@intCast(gate_span.len)], engine.cacheSlotBytes(0, slot, .gate_up));
}

test "expert stream union workspace refuses reuse while the previous reader holds it" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    var held = try engine.prepareHost(0, &.{ 0, 1, 2 });
    defer held.deinit();
    try t.expect(held.workspace);
    try expectError(error.SlabLeased, engine.prepareHost(0, &.{ 0, 1, 3 }));
}

test "expert stream a cancelled fill drains before the slab is reused" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    const canceller = try std.Thread.spawn(.{}, struct {
        fn call(e: *Engine) void {
            e.cancelFills();
        }
    }.call, .{engine});
    const outcome = engine.prepareHost(0, &.{ 0, 1, 2 });
    canceller.join();
    if (outcome) |ok| {
        var prepared = ok;
        defer prepared.deinit();
    } else |err| {
        try t.expect(err == error.FillCancelled);
        try t.expect(!fixture.anyReady());
    }

    var after = try engine.prepareHost(0, &.{3});
    defer after.deinit();
    const slot = after.remapped[0];
    const gate_span = engine.store.span(0, 3, .gate_up);
    try t.expectEqualSlices(u8, fixture.raw[@intCast(gate_span.offset)..][0..@intCast(gate_span.len)], engine.cacheSlotBytes(0, slot, .gate_up));
}

test "expert stream prefill union copies hits and fills only the misses" {
    const t = std.testing;
    var fixture = try TinyEngine.open(4, 8);
    defer fixture.close();
    const engine = &fixture.engine;

    var warm = try engine.prepareHost(0, &.{ 0, 1, 2 });
    try t.expect(!warm.workspace);
    warm.deinit();
    try t.expectEqual(@as(u64, 3), engine.fill_experts_total);

    var chunk = try engine.prepareHost(0, &.{ 0, 1, 2, 3, 4, 4 });
    defer chunk.deinit();
    try t.expect(chunk.workspace);
    try t.expectEqual(@as(u64, 5), engine.fill_experts_total);
    try t.expectEqualSlices(u16, &.{ 0, 1, 2, 3, 4, 4 }, chunk.remapped);

    for ([_]u16{ 0, 1, 2 }) |expert| {
        const slot: u16 = @intCast(engine.layers[0].cache.expert_to_slot[expert]);
        try t.expectEqualSlices(u8, engine.cacheSlotBytes(0, slot, .gate_up), engine.unionSlotBytes(expert, .gate_up));
        try t.expectEqualSlices(u8, engine.cacheSlotBytes(0, slot, .down), engine.unionSlotBytes(expert, .down));
    }
    for ([_]u16{ 3, 4 }) |expert| {
        const source = engine.store.span(0, expert, .gate_up);
        try t.expectEqualSlices(u8, fixture.raw[@intCast(source.offset)..][0..@intCast(source.len)], engine.unionSlotBytes(expert, .gate_up));
    }

    try t.expect(engine.layers[0].cache.expert_to_slot[4] >= 0);
    try t.expectEqual(@as(i32, -1), engine.layers[0].cache.expert_to_slot[3]);
    const admitted: u16 = @intCast(engine.layers[0].cache.expert_to_slot[4]);
    try t.expect(engine.slotReady(0, admitted));
    try t.expectEqualSlices(u8, engine.unionSlotBytes(4, .gate_up), engine.cacheSlotBytes(0, admitted, .gate_up));
}

fn bf16Of(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "expert stream bf16 kernels read the imported slab operand" {
    try mlx.requireGpu();
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;
    const s = engine.s;

    var prepared = try engine.prepareHost(0, &.{ 1, 2, 2, 1 });
    defer prepared.deinit();
    try t.expect(!prepared.workspace);

    var x_bits: [128]u16 = undefined;
    for (&x_bits, 0..) |*v, i| v.* = 0x3f00 +% @as(u16, @intCast(i % 97));
    const x2 = mlx.mlx_array_new_data(&x_bits, &[_]c_int{ 2, 64 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x2);
    const x5 = mlx.mlx_array_new_data(&x_bits, &[_]c_int{ 1, 2, 1, 1, 64 }, 5, .bfloat16);
    defer _ = mlx.mlx_array_free(x5);
    var ids: [4]i32 = undefined;
    for (prepared.remapped, 0..) |slot, i| ids[i] = slot;
    const slots2 = mlx.mlx_array_new_data(&ids, &[_]c_int{ 2, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(slots2);
    const ids3 = mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, 2, 2 }, 3, .int32);
    defer _ = mlx.mlx_array_free(ids3);
    const weights: [4]f32 = .{ 0.75, 0.25, 0.4, 0.6 };
    const w2 = mlx.mlx_array_new_data(&weights, &[_]c_int{ 2, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(w2);

    const h = try kernels.gateUpSwiglu(s, x2, prepared.raw_gate_up, slots2);
    defer _ = mlx.mlx_array_free(h);
    const y = try kernels.downReduce(s, h, prepared.raw_down, slots2, w2);
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));

    const no_idx = mlx.mlx_array{ .ctx = null };
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_gather_mm(&gate, x5, prepared.gate, no_idx, ids3, false, s));
    var up = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up);
    try mlx.check(mlx.mlx_gather_mm(&up, x5, prepared.up, no_idx, ids3, false, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_sigmoid(&act, gate, s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, act, gate, s));
    var hidden_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden_ref);
    try mlx.check(mlx.mlx_multiply(&hidden_ref, silu, up, s));
    var down_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(down_ref);
    try mlx.check(mlx.mlx_gather_mm(&down_ref, hidden_ref, prepared.down, no_idx, ids3, false, s));
    var squeezed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(squeezed);
    try mlx.check(mlx.mlx_squeeze(&squeezed, down_ref, s));
    const wexp = mlx.mlx_array_new_data(&weights, &[_]c_int{ 2, 2, 1 }, 3, .float32);
    defer _ = mlx.mlx_array_free(wexp);
    var weighted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weighted);
    try mlx.check(mlx.mlx_multiply(&weighted, squeezed, wexp, s));
    var reference = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(reference);
    try mlx.check(mlx.mlx_sum_axis(&reference, weighted, -2, false, s));
    try mlx.check(mlx.mlx_array_eval(reference));

    const got = mlx.mlx_array_data_bfloat16(y) orelse return error.KernelOutputUnreadable;
    var ref_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_f32);
    try mlx.check(mlx.mlx_astype(&ref_f32, reference, .float32, s));
    try mlx.check(mlx.mlx_array_eval(ref_f32));
    const want = mlx.mlx_array_data_float32(ref_f32) orelse return error.KernelOutputUnreadable;
    var num: f64 = 0;
    var den: f64 = 0;
    for (0..128) |i| {
        const diff = @as(f64, bf16Of(got[i])) - @as(f64, want[i]);
        num += diff * diff;
        den += @as(f64, want[i]) * @as(f64, want[i]);
    }
    try t.expect(den > 0);
    const rel = @sqrt(num / den);
    try t.expect(rel < 0.01);
}

test "expert stream route detail buckets by attention class and probes off the print cadence" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    engine.beginForward();
    try t.expect(engine.routeProbeActive());
    engine.noteRoute(0, false, .{ .build_ns = 1, .x_wait_ns = 2, .ids_wait_ns = 3, .read_ns = 4 });
    engine.noteRoute(0, true, .{ .build_ns = 10, .x_wait_ns = 20, .ids_wait_ns = 30, .read_ns = 40 });
    engine.finishForward(1);
    const first = engine.breakdown();
    try t.expectEqual(@as(u32, 1), first.route_linear.layers);
    try t.expectEqual(@as(u64, 3), first.route_linear.ids_wait_ns);
    try t.expectEqual(@as(u64, 2), first.route_linear.x_wait_ns);
    try t.expectEqual(@as(u32, 1), first.route_full.layers);
    try t.expectEqual(@as(u64, 30), first.route_full.ids_wait_ns);
    try t.expectEqual(@as(u64, 110), first.route_ns);
    try t.expect(first.probe);

    engine.beginForward();
    engine.noteRoute(0, false, .{ .ids_wait_ns = 7 });
    engine.finishForward(1);
    const second = engine.breakdown();
    try t.expectEqual(@as(u64, 7), second.route_linear.ids_wait_ns);
    try t.expectEqual(@as(u32, 0), second.route_full.layers);

    engine.forward_count = BREAKDOWN_EVERY - 1;
    try t.expect(!engine.routeProbeActive());
    engine.forward_count = BREAKDOWN_EVERY + BREAKDOWN_EVERY / 2 - 1;
    try t.expect(engine.routeProbeActive());
}

test "expert stream: every forward and the engine's cache reach the process counters" {
    const t = std.testing;
    const before = expert_stats.shared().process.snapshot();
    var fixture = try TinyEngine.open(2, 4);
    errdefer fixture.close();
    const engine = &fixture.engine;
    const open = expert_stats.shared().process.snapshot();
    try t.expectEqual(before.engines + 1, open.engines);
    try t.expectEqual(before.cache_bytes + engine.plan.cache_bytes, open.cache_bytes);

    engine.beginForward();
    var cold = try engine.prepareHost(0, &.{ 0, 2 });
    cold.deinit();
    engine.finishForward(1);
    const after_cold = expert_stats.shared().process.snapshot();
    try t.expectEqual(open.forwards + 1, after_cold.forwards);
    try t.expectEqual(open.routes + 2, after_cold.routes);
    try t.expectEqual(open.hits, after_cold.hits);
    try t.expect(after_cold.fill_bytes > open.fill_bytes);
    try t.expect(after_cold.ssd_read_bytes - open.ssd_read_bytes >= after_cold.fill_bytes - open.fill_bytes);

    engine.beginForward();
    var warm = try engine.prepareHost(0, &.{ 0, 2 });
    warm.deinit();
    engine.finishForward(1);
    const after_warm = expert_stats.shared().process.snapshot();
    try t.expectEqual(after_cold.routes + 2, after_warm.routes);
    try t.expectEqual(after_cold.hits + 2, after_warm.hits);
    try t.expectEqual(after_cold.fill_bytes, after_warm.fill_bytes);

    fixture.close();
    const closed = expert_stats.shared().process.snapshot();
    try t.expectEqual(before.engines, closed.engines);
    try t.expectEqual(before.cache_bytes, closed.cache_bytes);
}

test "expert stream a streamed reader holds its slab lease until the next route readback" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;
    const slab = engine.layers[0].slabs[0].slab.?;

    var first = try engine.prepareHost(0, &.{1});
    first.deinit();
    try t.expectEqual(@as(usize, 2), engine.pendingReaders());
    try t.expectEqual(@as(usize, 1), slab.readerCount());
    try expectError(error.SlabLeased, slab.tryBeginFill());

    var second = try engine.prepareHost(0, &.{2});
    try t.expectEqual(@as(usize, 0), engine.pendingReaders());
    try t.expectEqual(@as(usize, 1), slab.readerCount());
    second.deinit();
    try t.expectEqual(@as(usize, 2), engine.pendingReaders());
    engine.drainPendingReaders();
    try t.expectEqual(@as(usize, 0), engine.pendingReaders());
    try t.expectEqual(@as(usize, 0), slab.readerCount());
}

test "expert stream original MiMo source warms exact MXFP4 bytes" {
    const t = std.testing;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try quant.writeTinyMxfp4IndividualCheckpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(t.io, &path_buf);
    const geometry = Geometry{ .layers = 2, .experts = 2, .hidden = 32, .intermediate = 32, .first_moe_layer = 1 };
    const per_expert = try plan_mod.mxfp4ExpertBytes(32, 32);
    var engine = try Engine.initWithOptions(t.allocator, path_buf[0..n], geometry, 2 * per_expert, mlx.gpuStream(), .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .mxfp4_individual,
    });
    defer engine.deinit();
    try engine.warmCache();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);
    try t.expectEqual(@as(u64, 12), engine.slab_imports);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    var prepared = try engine.prepareHost(1, &.{0});
    defer prepared.deinit();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);
    for (0..quant.component_count) |ci| {
        if (!engine.store.componentPresent(ci)) continue;
        const source = engine.store.spanAt(1, 0, ci);
        try t.expectEqualSlices(u8, raw[@intCast(source.offset)..][0..@intCast(source.len)], engine.cacheSlotBytesAt(1, prepared.remapped[0], ci));
    }
}

test "expert stream MXFP4 keeps nine component ids but imports and leases only six" {
    const t = std.testing;
    try mlx.requireGpu();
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
    const per_expert = try plan_mod.expertBytesFor(t.allocator, path_buf[0..path_len], geometry, .mxfp4_split);
    var engine = try Engine.initWithOptions(t.allocator, path_buf[0..path_len], geometry, 2 * per_expert, mlx.gpuStream(), .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .mxfp4_split,
    });
    defer engine.deinit();

    try t.expectEqual(@as(u64, 12), engine.slab_imports);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    try t.expectEqual(@as(usize, quant.component_count), engine.layers[1].slabs.len);
    try expectError(error.ExpertLayerAbsent, engine.prepareHost(0, &.{1}));

    try engine.warmCache();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);
    try t.expect(engine.slotReady(1, 0));
    try t.expect(!engine.slotReady(1, 1));
    var warm_hit = try engine.prepareHost(1, &.{0});
    warm_hit.deinit();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);
    for (0..quant.component_count) |ci| {
        if (!engine.store.componentPresent(ci)) continue;
        const source = engine.store.spanAt(1, 0, ci);
        try t.expectEqualSlices(u8, raw[@intCast(source.offset)..][0..@intCast(source.len)], engine.cacheSlotBytesAt(1, 0, ci));
    }

    var prepared = try engine.prepareHost(1, &.{1});
    const slot = prepared.remapped[0];
    try t.expect(prepared.quantized);
    for (0..quant.component_count) |ci| {
        const c: quant.Component = @fromBackingInt(@intCast(ci));
        const operand = prepared.quantOperand(c);
        if (quant.partOf(c) == .biases) {
            try t.expect(operand.ctx == null);
            try t.expect(!engine.layers[1].slabs[ci].present);
        } else {
            try t.expect(operand.ctx != null);
            try t.expect(engine.layers[1].slabs[ci].present);
        }
    }
    prepared.deinit();
    try t.expectEqual(@as(usize, 6), engine.pendingReaders());
    engine.drainPendingReaders();
    for (0..quant.component_count) |ci| {
        if (!engine.store.componentPresent(ci)) continue;
        const source = engine.store.spanAt(1, 1, ci);
        try t.expectEqualSlices(
            u8,
            raw[@intCast(source.offset)..][0..@intCast(source.len)],
            engine.cacheSlotBytesAt(1, slot, ci),
        );
    }
}

test "expert stream quantized slabs alias the nine pack tensors and remap ids" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var pack = try fixtures.writeTinyQuantCheckpoint(t.allocator, tmp.dir, 0x51ab, 4, 64, 64, 32, .{ 4, 8, 4 });
    defer pack.deinit();
    const raw = pack.file;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const path = path_buf[0..path_len];
    const geom = Geometry{ .layers = 1, .experts = 4, .hidden = 64, .intermediate = 64 };
    const s = mlx.gpuStream();

    const per_expert = try plan_mod.expertBytesFor(t.allocator, path, geom, .quantized_split);
    try t.expectEqual(@as(u64, 2 * (64 * 8 * 4 + 2 * 64 * 2 * 2) + (64 * 16 * 4 + 2 * 64 * 2 * 2)), per_expert);

    var engine = try Engine.initWithOptions(t.allocator, path, geom, 2 * per_expert, s, .{
        .bounce_size = 1 << 20,
        .layout = .quantized_split,
    });
    defer engine.deinit();
    try t.expectEqual(@as(u64, 0), engine.fallback_imports);
    try t.expectEqual(@as(u64, quant.component_count * (@as(usize, geom.layers) + 1)), engine.slab_imports);

    var prepared = try engine.prepareHost(0, &.{ 0, 2 });
    try t.expect(prepared.quantized);
    try t.expect(prepared.gate.ctx == null);
    try t.expectEqual(@as(u64, 2), engine.fill_experts_total);
    for (0..quant.component_count) |ci| {
        const operand = prepared.quantOperand(@fromBackingInt(@intCast(ci)));
        try t.expect(operand.ctx != null);
        const shape = mlx.getShape(operand);
        try t.expectEqual(@as(usize, 3), shape.len);
        try t.expectEqual(@as(c_int, 2), shape[0]);
        const spec = engine.store.slabSpec(ci);
        try t.expectEqual(@as(c_int, @intCast(spec.rows)), shape[1]);
        try t.expectEqual(@as(c_int, @intCast(spec.cols)), shape[2]);
        try t.expectEqual(spec.dtype, mlx.mlx_array_dtype(operand));
    }
    for ([_]u16{ 0, 2 }, 0..) |expert, i| {
        const slot = prepared.remapped[i];
        for (0..quant.component_count) |ci| {
            const source = engine.store.spanAt(0, expert, ci);
            try t.expectEqualSlices(
                u8,
                raw[@intCast(source.offset)..][0..@intCast(source.len)],
                engine.cacheSlotBytesAt(0, slot, ci),
            );
        }
    }

    var handles: [quant.component_count]?*anyopaque = undefined;
    for (&handles, 0..) |*handle, ci| handle.* = prepared.quantOperand(@fromBackingInt(@intCast(ci))).ctx;
    prepared.deinit();
    try t.expectEqual(quant.component_count, engine.pendingReaders());
    engine.beginForward();
    var again = try engine.prepareHost(0, &.{ 0, 2 });
    defer again.deinit();
    try t.expectEqual(@as(u64, 2), engine.fill_experts_total);
    for (handles, 0..) |handle, ci| try t.expectEqual(handle, again.quantOperand(@fromBackingInt(@intCast(ci))).ctx);
}

fn writeMimoTrellisStreamFixture(dir: std.Io.Dir) !void {
    const a = std.testing.allocator;
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try header.append(a, '{');
    try index.appendSlice(a, "{\"weight_map\":{");
    var offset: usize = 0;
    for (1..3) |layer| {
        for (0..9) |ci| {
            const c: quant.Component = @fromBackingInt(@intCast(ci));
            const weight = ci % 3 == 0;
            const n: usize = if (layer == 1) 36 else 64;
            const bytes: usize = 4 * (if (weight) 8 * 8 * n * 2 else 128 * 2);
            const key = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.switch_mlp.{s}_proj.{s}", .{ layer, @tagName(quant.projectionOf(c)), if (weight) "trellis" else if (ci % 3 == 1) "suh" else "svh" });
            defer a.free(key);
            const shape = if (weight) try std.fmt.allocPrint(a, "4,8,8,{d}", .{n}) else try a.dupe(u8, "4,128");
            defer a.free(shape);
            const sep = if (offset == 0) "" else ",";
            const item = try std.fmt.allocPrint(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{ sep, key, if (weight) "U16" else "F16", shape, offset, offset + bytes });
            defer a.free(item);
            try header.appendSlice(a, item);
            const entry = try std.fmt.allocPrint(a, "{s}\"{s}\":\"experts.safetensors\"", .{ sep, key });
            defer a.free(entry);
            try index.appendSlice(a, entry);
            offset += bytes;
        }
    }
    try header.append(a, '}');
    try index.appendSlice(a, "}}");
    const file = try a.alloc(u8, 8 + header.items.len + offset);
    defer a.free(file);
    std.mem.writeInt(u64, file[0..8], header.items.len, .little);
    @memcpy(file[8..][0..header.items.len], header.items);
    for (file[8 + header.items.len ..], 0..) |*byte, i| byte.* = @truncate(i *% 13 +% i / 251);
    try dir.writeFile(std.testing.io, .{ .sub_path = "experts.safetensors", .data = file });
    try dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
}

fn checkMimoTrellisStreaming(model_type: []const u8, runtime: bool) !void {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeMimoTrellisStreamFixture(tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try tmp.dir.realPath(t.io, &buf);
    const path = buf[0..len];
    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .trellis_n = 64 };
    try t.expectEqual(quant.Layout.trellis_k4, try quant.streamingLayoutOfDir(t.allocator, t.io, model_type, path, 3, 1));
    const per = try plan_mod.expertBytesFor(t.allocator, path, geometry, .trellis_k4);
    try t.expectEqual(try plan_mod.trellisExpertBytes(geometry), per);
    const fixed = (1 << 20) + 4 * per + 2 * per + plan_mod.BOUNCE_BYTES;
    const ledger = try plan_mod.budgetLedger(fixed + 4 * per, 1 << 20, 0, 0, plan_mod.moeLayerCount(geometry), 4, 2, per, plan_mod.BOUNCE_BYTES, .{});
    try t.expectEqual(@as(u16, 2), ledger.slots_per_layer);
    try t.expectEqual(fixed + ledger.cache_bytes, ledger.budget_bytes);
    var store = try ExpertStore.openLayout(t.allocator, path, geometry, .trellis_k4);
    defer store.deinit();
    try t.expect(!store.hasExpertLayer(0));
    const source_file = try tmp.dir.readFileAlloc(t.io, "experts.safetensors", t.allocator, .limited(1 << 20));
    defer t.allocator.free(source_file);
    for (1..3) |layer| {
        var cache = try GroupCache.init(t.allocator, 2, 4);
        defer cache.deinit();
        const routes = [_]u16{ 3, 0, 3, 2, 1 };
        var resolved = try cache.resolve(t.allocator, &routes);
        defer resolved.deinit(t.allocator);
        for (routes, resolved.remapped) |expert, slot| try t.expectEqual(expert, resolved.union_ids[slot]);
        for (0..9) |ci| {
            const spec = store.slabSpecAt(@intCast(layer), ci);
            if (ci % 3 == 0) try t.expectEqual(@as(u32, if (layer == 1) 36 else 64), spec.packed_n);
            for (0..4) |expert| {
                const span_value = store.spanAt(@intCast(layer), @intCast(expert), ci);
                try t.expectEqual(spec.slot_bytes, span_value.len);
                const bytes = try t.allocator.alloc(u8, @intCast(span_value.len));
                defer t.allocator.free(bytes);
                try io_mod.readExact(store.fdAt(span_value.file), bytes, span_value.offset);
                try t.expectEqualSlices(u8, source_file[@intCast(span_value.offset)..][0..bytes.len], bytes);
            }
        }
    }
    if (!runtime) return;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    var engine = try Engine.initWithOptions(t.allocator, path, geometry, ledger.cache_bytes, s, .{ .layout = .trellis_k4, .bounce_size = 1 << 20 });
    defer engine.deinit();
    try t.expect(!engine.layers[0].active);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    try t.expectEqual(@as(u64, 0), engine.fallback_imports);
    try expectError(error.ExpertLayerAbsent, engine.prepareHost(0, &.{0}));
    try engine.warmCache();
    for ([_]u16{ 1, 2 }) |layer| {
        const before = engine.fill_bytes_total;
        var warm = try engine.prepareHost(layer, &.{0});
        warm.deinit();
        try t.expectEqual(before, engine.fill_bytes_total);
    }
    for ([_]u16{ 1, 2, 1 }) |layer| {
        for ([_][]const u16{ &.{ 3, 0, 3 }, &.{ 0, 2, 3, 1, 2 } }) |routes| {
            var prepared = try engine.prepareHost(layer, routes);
            defer prepared.deinit();
            try t.expectEqual(routes.len > 3, prepared.workspace);
            for (0..9) |ci| {
                const arr = prepared.quantOperand(@fromBackingInt(@intCast(ci)));
                const shape = mlx.getShape(arr);
                if (ci % 3 == 0) try t.expectEqual(@as(c_int, if (layer == 1) 36 else 64), shape[3]);
                try mlx.check(mlx.mlx_array_eval(arr));
                const data: [*]const u8 = if (ci % 3 == 0) @ptrCast(mlx.mlx_array_data_uint16(arr).?) else @ptrCast(mlx.mlx_array_data_float16(arr).?);
                for (routes, prepared.remapped) |expert, slot| {
                    const source = engine.store.spanAt(layer, expert, ci);
                    const bytes = try t.allocator.alloc(u8, @intCast(source.len));
                    defer t.allocator.free(bytes);
                    try io_mod.readExact(engine.store.fdAt(source.file), bytes, source.offset);
                    const actual = if (prepared.workspace) engine.unionSlotBytesAt(slot, ci) else engine.cacheSlotBytesAt(layer, slot, ci);
                    try t.expectEqualSlices(u8, bytes, actual);
                    try t.expectEqualSlices(u8, bytes, data[@as(usize, slot) * bytes.len ..][0..bytes.len]);
                }
            }
        }
    }
    var allocated: u64 = 0;
    for (engine.layers) |layer| for (layer.slabs) |slab| {
        allocated += slab.slab.?.bytes.len;
    };
    for (engine.union_slabs) |slab| allocated += slab.slab.?.bytes.len;
    try t.expect(allocated <= ledger.cache_bytes + ledger.workspace_bytes + ledger.selected_bytes + ledger.bounce_bytes - 4 * (1 << 20));
}

fn expectCacheIs(want: *const CacheSnapshot, cache: *const GroupCache) !void {
    const t = std.testing;
    try t.expectEqualSlices(i32, want.expert_to_slot, cache.expert_to_slot);
    try t.expectEqualSlices(u16, want.slot_to_expert, cache.slot_to_expert);
    try t.expectEqualSlices(u64, want.ages, cache.ages);
    try t.expectEqualSlices(bool, want.ready, cache.ready);
    try t.expectEqualSlices(u64, want.prefetch_seq, cache.prefetch_seq);
    try t.expectEqualSlices(u8, want.segments, cache.segments);
    try t.expectEqual(want.tick, cache.tick);
    try t.expectEqual(want.next_prefetch_seq, cache.next_prefetch_seq);
    try t.expectEqual(want.protected_count, cache.protected_count);
}

fn writeGroupedTrellisFixture(dir: std.Io.Dir) !void {
    try writeGroupedTrellisFixtureWith(dir, 2);
}

fn writeGroupedTrellisFixtureWith(dir: std.Io.Dir, experts_per_group: usize) !void {
    const a = std.testing.allocator;
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try header.append(a, '{');
    try index.appendSlice(a, "{\"weight_map\":{");
    var offset: usize = 0;
    // 2 active layers (layers 1..2), 2 rate groups per layer (group 0: n=32, group 1: n=48).
    const group_n = [_]usize{ 32, 48 };
    for (1..3) |layer| {
        for (0..2) |g| {
            for (0..9) |ci| {
                const c: quant.Component = @fromBackingInt(@intCast(ci));
                const weight = ci % 3 == 0;
                const n = group_n[g];
                const bytes: usize = experts_per_group * (if (weight) 8 * 8 * n * 2 else 128 * 2);
                const key = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{
                    layer,
                    @tagName(quant.projectionOf(c)),
                    g,
                    if (weight) "trellis" else if (ci % 3 == 1) "suh" else "svh",
                });
                defer a.free(key);
                const shape = if (weight)
                    try std.fmt.allocPrint(a, "{d},8,8,{d}", .{ experts_per_group, n })
                else
                    try std.fmt.allocPrint(a, "{d},128", .{experts_per_group});
                defer a.free(shape);
                const sep = if (offset == 0) "" else ",";
                const item = try std.fmt.allocPrint(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{
                    sep,
                    key,
                    if (weight) "U16" else "F16",
                    shape,
                    offset,
                    offset + bytes,
                });
                defer a.free(item);
                try header.appendSlice(a, item);
                const entry = try std.fmt.allocPrint(a, "{s}\"{s}\":\"grouped.safetensors\"", .{ sep, key });
                defer a.free(entry);
                try index.appendSlice(a, entry);
                offset += bytes;
            }
        }
    }
    try header.append(a, '}');
    try index.appendSlice(a, "}}");
    const file = try a.alloc(u8, 8 + header.items.len + offset);
    defer a.free(file);
    std.mem.writeInt(u64, file[0..8], header.items.len, .little);
    @memcpy(file[8..][0..header.items.len], header.items);
    for (file[8 + header.items.len ..], 0..) |*byte, i| byte.* = @truncate((i *% 37) +% (i / 19) +% 7);
    try dir.writeFile(std.testing.io, .{ .sub_path = "grouped.safetensors", .data = file });
    try dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
}

test "expert stream bulkFillGrouped: resident and async warm fill byte-identical grouped slabs with zero bounce" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedTrellisFixture(tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(1 << 20));
    defer t.allocator.free(source_file);

    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .trellis_n = 48 };
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    // 1. Deferred async resident load via bulkFillGrouped.
    var eng = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .trellis_k4, .defer_resident_load = true });
    defer eng.deinit();
    try t.expect(eng.plan.resident);
    try t.expect(eng.canBulkFillGrouped());
    try t.expect(!eng.allResident());
    try eng.startAsyncResidentLoad();
    try eng.awaitAsyncResidentLoad();
    try t.expect(eng.allResident());
    try t.expectEqual(@as(u64, 0), eng.fillStats().bytes_bounced);
    for ([_]u16{ 1, 2 }) |li| {
        const layer = &eng.layers[li];
        const gl = layer.grouped.?;
        for (0..4) |e| {
            const g = gl.groups.groupOf(@intCast(e));
            const local = gl.caches[g].expert_to_slot[e - gl.groups.base[g]];
            try t.expect(local >= 0 and gl.caches[g].ready[@intCast(local)]);
            for (0..quant.component_count) |ci| {
                const span = eng.store.spanAt(li, @intCast(e), ci);
                const got = gl.cacheRegion(&layer.slabs[ci], g, ci, @intCast(local));
                const want = source_file[@intCast(span.offset)..][0..@intCast(span.len)];
                try t.expectEqualSlices(u8, want, got);
            }
        }
    }

    // 2. Async warmCache on a streamed budget with keepScales enabled.
    const streamed_budget = eng.plan.cache_bytes / 2;
    var streamed = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
    defer streamed.deinit();
    try t.expect(!streamed.plan.resident);
    try streamed.keepScales();
    try streamed.startAsyncWarmCache();
    try streamed.warmCache();
    try t.expect(streamed.fill_experts_total > 0);
    try t.expect(streamed.kept.?.read > 0);
    try t.expectEqual(@as(u64, 0), streamed.fillStats().bytes_bounced);
}

test "expert stream: a streamed warm preloads every routed expert's kept scales, a resident pack's never misses so keeps none" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedTrellisFixture(tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];

    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .trellis_n = 48 };
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    // 1. Resident pack: preloadKeptScales is a strict no-op even if keepScales() was called.
    var full = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .trellis_k4, .defer_resident_load = true });
    const streamed_budget = full.plan.cache_bytes / 2;
    try t.expect(full.plan.resident);
    try full.keepScales();
    try full.preloadKeptScales();
    try t.expect(!full.kept_scales_preloaded);
    try t.expectEqual(@as(u64, 0), full.kept.?.bytes);
    try t.expectEqual(@as(u64, 0), full.kept.?.read);
    full.deinit();

    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(1 << 20));
    defer t.allocator.free(source_file);

    // 2. Async streamed warm preloads every routed expert's scales inside the background warm thread.
    var async_streamed = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
    defer async_streamed.deinit();
    try t.expect(!async_streamed.plan.resident);
    try async_streamed.keepScales();
    try async_streamed.startAsyncWarmCache();
    try async_streamed.awaitAsyncWarmCache();
    try t.expect(async_streamed.kept_scales_preloaded);
    try t.expectEqual(@as(u64, 8), async_streamed.kept.?.read);

    // 3. Sync streamed warm preloads byte-identical scales, and a second call is an idempotent no-op.
    var streamed = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
    defer streamed.deinit();
    try t.expect(!streamed.plan.resident);
    try streamed.keepScales();
    try streamed.warmCache();
    try t.expect(streamed.kept_scales_preloaded);
    var want: u64 = 0;
    for ([_]u16{ 1, 2 }) |li| {
        for (0..4) |e| {
            const entry = streamed.kept.?.at(li, e).* orelse return error.TestUnexpectedResult;
            var expected: usize = 0;
            for (0..quant.component_count) |ci| {
                if (ci % 3 == 0) continue;
                const span = streamed.store.spanAt(li, @intCast(e), ci);
                const got = entry[expected..][0..@intCast(span.len)];
                const want_bytes = source_file[@intCast(span.offset)..][0..@intCast(span.len)];
                try t.expectEqualSlices(u8, want_bytes, got);
                expected += @intCast(span.len);
            }
            try t.expectEqual(expected, entry.len);
            want += entry.len;
        }
    }
    try t.expectEqual(want, streamed.kept.?.bytes);
    try t.expectEqual(@as(u64, 8), streamed.kept.?.read);
    try streamed.preloadKeptScales();
    try t.expectEqual(want, streamed.kept.?.bytes);
    try t.expectEqual(@as(u64, 8), streamed.kept.?.read);

    // 4. OOM sweep across every allocation in preloadKeptScales: zero double-frees, zero leaks, atomic rollback.
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var oom_eng = try Engine.initWithOptions(failing.allocator(), path, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
    defer oom_eng.deinit();
    try oom_eng.keepScales();
    var k: usize = 0;
    while (true) : (k += 1) {
        failing.has_induced_failure = false;
        failing.resize_fail_index = failing.resize_index;
        failing.fail_index = failing.alloc_index + k;
        const res = oom_eng.preloadKeptScales();
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        if (res) |_| {
            try t.expect(oom_eng.kept_scales_preloaded);
            try t.expectEqual(want, oom_eng.kept.?.bytes);
            try t.expectEqual(@as(u64, 8), oom_eng.kept.?.read);
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
            try t.expect(!oom_eng.kept_scales_preloaded);
            try t.expectEqual(@as(u64, 0), oom_eng.kept.?.bytes);
            try t.expectEqual(@as(u64, 0), oom_eng.kept.?.read);
            for (oom_eng.kept.?.entries) |entry| try t.expect(entry == null);
        }
        if (!failing.has_induced_failure) break;
    }
    try t.expect(k > 0);
}

test "awaitAsyncWarmCache charges load_clock.cache_ns without double-counting warmCache" {
    const t = std.testing;
    const load_clock = @import("load_clock.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedTrellisFixture(tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];

    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .trellis_n = 48 };
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    var full = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .trellis_k4, .defer_resident_load = true });
    const streamed_budget = full.plan.cache_bytes / 2;
    full.deinit();

    const saved = load_clock.shared().load;
    defer load_clock.shared().load = saved;

    // 1. awaitAsyncWarmCache charges load_clock.cache_ns when joining an active async warm task.
    var eng1 = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
    defer eng1.deinit();
    load_clock.begin();
    try eng1.startAsyncWarmCache();
    try eng1.awaitAsyncWarmCache();
    load_clock.end();
    try t.expect(load_clock.shared().load.cache_ns > 0);

    // 2. No-op awaitAsyncWarmCache and no-op awaitAsyncResidentLoad on a streamed engine charge nothing.
    load_clock.begin();
    try eng1.awaitAsyncWarmCache();
    try eng1.awaitAsyncResidentLoad();
    load_clock.end();
    try t.expectEqual(@as(u64, 0), load_clock.shared().load.cache_ns);

    // 3. warmCache() itself uses the untimed join so callers wrapping warmCache() in load_clock.cacheDone do not double-count.
    var eng2 = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
    defer eng2.deinit();
    load_clock.begin();
    try eng2.startAsyncWarmCache();
    try eng2.warmCache();
    load_clock.end();
    try t.expectEqual(@as(u64, 0), load_clock.shared().load.cache_ns);
}

/// Every slot a rate-grouped pool's map calls ready holds the file's bytes of the expert the map names there.
fn expectReadySlotsHoldTheirExperts(eng: *Engine, source_file: []const u8) !void {
    for (eng.layers, 0..) |*layer, li| {
        if (!layer.active) continue;
        const gl = layer.grouped orelse continue;
        for (0..gl.groups.count) |g| for (gl.caches[g].slot_to_expert, 0..) |local, slot| {
            if (local == std.math.maxInt(u16) or !gl.caches[g].ready[slot]) continue;
            for (0..quant.component_count) |ci| {
                const span = eng.store.spanAt(@intCast(li), gl.groups.base[g] + local, ci);
                const want = source_file[@intCast(span.offset)..][0..@intCast(span.len)];
                try std.testing.expectEqualSlices(u8, want, gl.cacheRegion(&layer.slabs[ci], g, ci, slot)[0..want.len]);
            }
        };
    }
}

/// The grouped fixture streamed with one slot a pool, each pool of both layers holding its group's second expert.
const OneSlotPools = struct {
    tmp: std.testing.TmpDir,
    source_file: []u8,
    s: mlx.mlx_stream,
    eng: Engine,

    fn open(self: *OneSlotPools, allocator: std.mem.Allocator) !void {
        const t = std.testing;
        self.tmp = t.tmpDir(.{});
        errdefer self.tmp.cleanup();
        try writeGroupedTrellisFixture(self.tmp.dir);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = buf[0..try self.tmp.dir.realPath(t.io, &buf)];
        self.source_file = try self.tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(1 << 20));
        errdefer t.allocator.free(self.source_file);
        const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .trellis_n = 48 };
        self.s = mlx.engine.stream();
        errdefer _ = mlx.mlx_stream_free(self.s);
        const whole = blk: {
            var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, self.s, .{ .layout = .trellis_k4, .defer_resident_load = true });
            defer resident.deinit();
            break :blk resident.plan.cache_bytes;
        };
        self.eng = try Engine.initWithOptions(allocator, path, geometry, whole / 2, self.s, .{ .layout = .trellis_k4 });
        errdefer self.eng.deinit();
        for ([_]u16{ 1, 2 }) |li| {
            const gl = self.eng.layers[li].grouped.?;
            for (gl.slots[0..gl.groups.count]) |slots| try t.expectEqual(@as(u32, 1), slots);
            var p = try self.eng.prepareHost(li, &.{ 1, 3 });
            p.deinit();
        }
        self.eng.drainPendingReaders();
    }

    fn close(self: *OneSlotPools) void {
        self.eng.deinit();
        _ = mlx.mlx_stream_free(self.s);
        std.testing.allocator.free(self.source_file);
        self.tmp.cleanup();
    }
};

test "expert stream: multi-rate-group routeMayOverflow reads only active caches, declines under union_within_cache, and prepareHost refuses wide routes" {
    const t = std.testing;
    // 1. union_within_cache = true: no union workspace is created, routeMayOverflow is false without reading
    // uninitialized cache slots past caches_made, prepareDry(..., false) succeeds, and a route overflowing a
    // rate group's pool fails with RouteWiderThanCache.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try writeGroupedTrellisFixture(tmp.dir);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
        const s = mlx.engine.stream();
        defer _ = mlx.mlx_stream_free(s);
        const geometry: Geometry = .{
            .layers = 3,
            .experts = 4,
            .hidden = 128,
            .intermediate = 128,
            .first_moe_layer = 1,
            .trellis_n = 48,
            .union_within_cache = true,
        };
        const whole = blk: {
            var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .trellis_k4, .defer_resident_load = true });
            defer resident.deinit();
            break :blk resident.plan.cache_bytes;
        };
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, whole / 2, s, .{ .layout = .trellis_k4 });
        defer eng.deinit();

        try t.expectEqual(@as(usize, 0), eng.grouped_union.len);
        const gl = eng.layers[1].grouped.?;
        try t.expectEqual(@as(usize, 2), gl.caches_made);
        for (gl.caches[gl.caches_made..]) |*uninit| uninit.slot_to_expert = &.{};

        try t.expect(!eng.routeMayOverflow(1, 1));
        try t.expect(!eng.routeMayOverflow(1, 2));

        var dry = try eng.prepareDry(1, &.{ 0, 2 }, false);
        defer dry.deinit();
        try t.expect(!dry.workspace);
        try t.expectEqualSlices(u16, &.{ 0, 1 }, dry.remapped);
        try expectError(error.ExpertDryNoWorkspace, eng.prepareDry(1, &.{ 0, 2 }, true));

        // Fitting route (1 expert per 1-slot group) succeeds; wide route (2 experts in 1-slot group 0) fails.
        var ok = try eng.prepareHost(1, &.{ 0, 2 });
        ok.deinit();
        eng.drainPendingReaders();
        try expectError(error.RouteWiderThanCache, eng.prepareHost(1, &.{ 0, 1 }));

        // layerPools exposes exact per-group capacity and membership.
        const pools = eng.layerPools(1);
        try t.expectEqual(@as(usize, 2), pools.groupCount());
        try t.expectEqual(@as(u32, 1), pools.slotsOf(0));
        try t.expectEqual(@as(u32, 1), pools.slotsOf(1));
        try t.expectEqual(@as(u32, 1), pools.minSlots());
        try t.expectEqual(@as(u8, 0), pools.groupOf(0));
        try t.expectEqual(@as(u8, 0), pools.groupOf(1));
        try t.expectEqual(@as(u8, 1), pools.groupOf(2));
        try t.expectEqual(@as(u8, 1), pools.groupOf(3));
    }

    // 2. union_within_cache = false with grouped_union present: routeMayOverflow must not inspect uninitialized
    // gl.caches[caches_made..] slots, and must report overflow only when picks can exceed a group's pool.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const gl = fx.eng.layers[1].grouped.?;
        try t.expectEqual(@as(usize, 2), gl.caches_made);
        for (gl.caches[gl.caches_made..]) |*uninit| uninit.slot_to_expert = &.{};
        // Both active pools hold 1 slot, so 1 pick cannot overflow either pool; poisoned tail has len 0.
        try t.expect(!fx.eng.routeMayOverflow(1, 1));
        try t.expect(fx.eng.routeMayOverflow(1, 2));

        // prepareDry remaps cache routes with gl.slot_base and workspace routes with gl.union_base.
        try t.expectEqual(@as(u32, 0), gl.slot_base[0]);
        try t.expectEqual(@as(u32, 1), gl.slot_base[1]);
        try t.expectEqual(@as(u32, 0), gl.union_base[0]);
        try t.expectEqual(@as(u32, 2), gl.union_base[1]);

        var dry_cache = try fx.eng.prepareDry(1, &.{ 0, 2 }, false);
        defer dry_cache.deinit();
        try t.expect(!dry_cache.workspace);
        try t.expectEqualSlices(u16, &.{ 0, 1 }, dry_cache.remapped);

        var dry_union = try fx.eng.prepareDry(1, &.{ 0, 2 }, true);
        defer dry_union.deinit();
        try t.expect(dry_union.workspace);
        try t.expectEqualSlices(u16, &.{ 0, 2 }, dry_union.remapped);
    }
}

test "expert stream a warm that fails before its read leaves each ready slot the bytes of its expert, kept scales included" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    // The scales of the experts the next warm picks are kept, so that warm copies them into the slots it takes.
    try eng.keepScales();
    for ([_]u16{ 1, 2 }) |li| {
        var p = try eng.prepareHost(li, &.{ 0, 2 });
        p.deinit();
        p = try eng.prepareHost(li, &.{ 1, 3 });
        p.deinit();
    }
    eng.drainPendingReaders();
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // Layer 2 cannot begin its fill: the warm ends after layer 1's slots are taken and before anything is read.
    _ = try eng.layers[2].slabs[0].slab.?.tryBeginFill();
    try expectError(error.SlabFilling, eng.warmCache());
    slabs_mod.abortFill(&eng.layers[2].slabs[0]);
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream a route that runs out of memory at any allocation leaves each ready slot the bytes of its expert" {
    const t = std.testing;
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();
    const eng = &fx.eng;
    try eng.keepScales();
    var k: usize = 0;
    while (true) : (k += 1) {
        // Each pool holds its group's second expert and both experts' scales are kept, so the route to the first
        // ones copies their scales into the slots it takes.
        for ([_][]const u16{ &.{ 0, 2 }, &.{ 1, 3 } }) |held| {
            var p = try eng.prepareHost(1, held);
            p.deinit();
        }
        eng.drainPendingReaders();
        // No list grows in place, so each growth is one of the allocations that fail.
        failing.has_induced_failure = false;
        failing.resize_fail_index = failing.resize_index;
        failing.fail_index = failing.alloc_index + k;
        var route = eng.prepareHost(1, &.{ 0, 2 });
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        if (route) |*p| p.deinit() else |_| {}
        eng.drainPendingReaders();
        try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        if (!failing.has_induced_failure) break;
    }
    try t.expect(k > 0);
}

test "expert stream a prefetch whose read fails leaves each ready slot the bytes of its expert" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    try eng.startPrefetch(PrefetchCredit.unmetered);
    const layer: u16 = 1;
    // The rows want experts 0 and 2: each takes its pool's one slot. Expert 0 is read, and expert 2's read fails.
    const bad_index = (@as(usize, layer) * 4 + 2) * quant.component_count;
    const spans = eng.store.quantized.?.spans;
    const good = spans[bad_index];
    spans[bad_index] = .{ .file = good.file, .offset = 1 << 40, .len = good.len };
    eng.prefetch(layer, &.{ 0, 2 }, &.{ 2, 1 }, 1, 2, 2);
    eng.prefetchWait(layer);
    spans[bad_index] = good;
    const pf = eng.prefetcher.?;
    try t.expectEqual(@as(u64, 1), pf.jobs_queued.load(.monotonic));
    try t.expectEqual(@as(u64, 0), pf.jobs_run.load(.monotonic));
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream prepareDry: quantized uniform MXFP4 supports cache and workspace slabs with zero fills" {
    const t = std.testing;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try quant.writeTinyMxfp4IndividualCheckpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(t.io, &path_buf);
    const geometry = Geometry{ .layers = 2, .experts = 2, .hidden = 32, .intermediate = 32, .first_moe_layer = 1 };
    const per_expert = try plan_mod.mxfp4ExpertBytes(32, 32);
    var engine = try Engine.initWithOptions(t.allocator, path_buf[0..n], geometry, per_expert, mlx.gpuStream(), .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .mxfp4_individual,
    });
    defer engine.deinit();

    var cache_route = try engine.prepareDry(1, &.{ 0, 1 }, false);
    defer cache_route.deinit();
    try t.expect(cache_route.quantized);
    try t.expect(!cache_route.workspace);
    try t.expect(!cache_route.owns_quant_views);
    try t.expectEqual(@as(u64, 0), engine.fill_bytes_total);
    for ([_]quant.Component{ .gate_w, .gate_s, .up_w, .up_s, .down_w, .down_s }) |c| {
        try t.expect(cache_route.quantOperand(c).ctx != null);
    }

    var union_route = try engine.prepareDry(1, &.{ 0, 1 }, true);
    defer union_route.deinit();
    try t.expect(union_route.quantized);
    try t.expect(union_route.workspace);
    try t.expect(union_route.owns_quant_views);
    try t.expectEqual(@as(u64, 0), engine.fill_bytes_total);
    for ([_]quant.Component{ .gate_w, .gate_s, .up_w, .up_s, .down_w, .down_s }) |c| {
        try t.expect(union_route.quantOperand(c).ctx != null);
    }
}

test "expert stream stageEnd partial lease OOM releases leases, aborts remaining slabs, and does not double-abort on deinit" {
    const t = std.testing;
    const base_marks = fill_marks.liveCount();
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();
    const eng = &fx.eng;
    const layer = &eng.layers[1];
    const gl = layer.grouped.?;

    // Fresh grouped_union slabs have zero live-lease capacity, so failing the 3rd allocation in stageEnd fails
    // PageSlab.lease() mid-loop after layer.slabs and the first 2 grouped_union slabs are already leased.
    try t.expectEqual(@as(usize, 0), eng.grouped_union[0].slab.?.live.capacity);

    // Reset caches so requesting all 4 experts both admits misses into layer.slabs (st.admitted.len == 2)
    // and spills into grouped_union (st.sets == 2).
    gl.resetCaches();
    var p = try eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3 });
    defer p.deinit();
    try t.expectEqual(@as(usize, 2), p.staged.?.sets);
    try t.expectEqual(@as(usize, 2), p.staged.?.admitted.items.len);
    try eng.stageScales(&p);
    for (0..p.staged.?.groups) |g| try eng.stageGroup(&p, g);

    failing.fail_index = failing.alloc_index + 2;
    const end_res = eng.stageEnd(&p);
    failing.fail_index = std.math.maxInt(usize);
    try expectError(error.OutOfMemory, end_res);

    // stageEnd must mark Staged as ended so p.deinit() does not double-abort, release all partial leases,
    // abort remaining filling slabs, and never promote unready slots on error.
    try t.expect(p.staged.?.ended);
    for (layer.slabs) |op| {
        try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
        try t.expectEqual(@as(usize, 0), op.slab.?.readerCount());
    }
    for (eng.grouped_union) |op| {
        try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
        try t.expectEqual(@as(usize, 0), op.slab.?.readerCount());
    }
    try t.expectEqual(base_marks, fill_marks.liveCount());
    for (gl.caches[0..gl.groups.count]) |*cache| {
        for (cache.ready) |flag| try t.expect(!flag);
    }
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // Calling stageEnd again on an aborted route must keep rejecting instead of silently succeeding,
    // and subsequent wide routes work cleanly.
    try expectError(error.StagedFillIncomplete, eng.stageEnd(&p));
    var ok = try eng.prepareHostWide(1, &.{ 0, 1, 2, 3 });
    ok.deinit();
    eng.drainPendingReaders();
    try t.expectEqual(base_marks, fill_marks.liveCount());
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

// Proof anchor: `proof/expert-stream/PrefetchGovernor.lean` (`premature_end`, `callback_gate`).
test "expert stream stageEnd rejects premature finalization when scales or required group stages are unread" {
    const t = std.testing;
    const base_marks = fill_marks.liveCount();
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    const layer = &eng.layers[1];
    const gl = layer.grouped.?;

    // 1. Calling stageEnd immediately (done == 0, scales + groups skipped) fails and aborts cleanly.
    {
        gl.resetCaches();
        var p = try eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3 });
        defer p.deinit();
        try t.expect(p.staged.?.admitted.items.len > 0);
        try expectError(error.StagedFillIncomplete, eng.stageEnd(&p));
        try t.expect(p.staged.?.ended);
        for (layer.slabs) |op| try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
        for (eng.grouped_union) |op| try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
        for (gl.caches[0..gl.groups.count]) |*cache| {
            for (cache.ready) |flag| try t.expect(!flag);
        }
        try t.expectEqual(base_marks, fill_marks.liveCount());
        // Second stageEnd keeps rejecting the aborted route; subsequent stageScales/stageGroup reject ended route.
        try expectError(error.StagedFillIncomplete, eng.stageEnd(&p));
        try expectError(error.StagedFillEnded, eng.stageScales(&p));
        try expectError(error.StagedFillEnded, eng.stageGroup(&p, 0));
    }

    // 2. Calling stageEnd after stageScales alone (required group reads skipped) fails and aborts cleanly.
    {
        gl.resetCaches();
        var p = try eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3 });
        defer p.deinit();
        try eng.stageScales(&p);
        try expectError(error.StagedFillIncomplete, eng.stageEnd(&p));
        try t.expect(p.staged.?.ended);
        for (gl.caches[0..gl.groups.count]) |*cache| {
            for (cache.ready) |flag| try t.expect(!flag);
        }
        try t.expectEqual(base_marks, fill_marks.liveCount());
    }

    // 3. Calling stageEnd after stageGroup alone (scales skipped) fails and aborts cleanly.
    {
        gl.resetCaches();
        var p = try eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3 });
        defer p.deinit();
        for (0..p.staged.?.groups) |g| try eng.stageGroup(&p, g);
        try expectError(error.StagedFillIncomplete, eng.stageEnd(&p));
        try t.expect(p.staged.?.ended);
        for (gl.caches[0..gl.groups.count]) |*cache| {
            for (cache.ready) |flag| try t.expect(!flag);
        }
        try t.expectEqual(base_marks, fill_marks.liveCount());
    }

    // 4. Subsequent properly ordered staged route succeeds cleanly.
    var ok = try eng.prepareHostWide(1, &.{ 0, 1, 2, 3 });
    ok.deinit();
    eng.drainPendingReaders();
    try t.expectEqual(base_marks, fill_marks.liveCount());
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

// Splithunt RED test for #1114 (`proof/expert-stream/ExpertRingSlabs.lean`):
// After `stageEnd` aborts with `error.StagedFillIncomplete`, it sets `st.ended = true`, so a second
// `stageEnd(&p)` call hits `if (st.ended) return;` and silently returns `void` (success) on an aborted route!
test "splithunt #1114: repeated stageEnd after StagedFillIncomplete must not silently succeed" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    const gl = eng.layers[1].grouped.?;
    gl.resetCaches();

    var p = try eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3 });
    defer p.deinit();
    try expectError(error.StagedFillIncomplete, eng.stageEnd(&p));
    // A second call on the aborted staged route MUST NOT silently return ok!
    try expectError(error.StagedFillIncomplete, eng.stageEnd(&p));
}

test "expert stream prepareSplit hitting SlabLeased mid-acquisition wedges zero slabs and preserves caches" {
    const t = std.testing;
    const base_marks = fill_marks.liveCount();
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    const layer = &eng.layers[1];
    const gl = layer.grouped.?;

    // Snapshot layer 1's warm caches (holding experts 1 and 3) before inducing SlabLeased on sets[1].
    var snap0 = try CacheSnapshot.take(t.allocator, &gl.caches[0]);
    defer snap0.deinit(t.allocator);
    var snap1 = try CacheSnapshot.take(t.allocator, &gl.caches[1]);
    defer snap1.deinit(t.allocator);

    // Lease grouped_union[3] directly (not in eng.pending, so drainPendingReaders won't drop it).
    // Requesting all 4 experts overflows both 1-slot pools -> prepareSplit needs sets[0] (layer.slabs) and sets[1] (grouped_union).
    const blocker_slab = eng.grouped_union[3].slab.?;
    _ = try blocker_slab.tryBeginFill();
    _ = try blocker_slab.publish();
    const blocker_lease = try blocker_slab.lease();

    try expectError(error.SlabLeased, eng.prepareHostStaged(1, &.{ 0, 1, 2, 3 }));

    // ZERO slabs in sets[0] or sets[1] may remain wedged in .filling, and zero fill_marks may leak!
    for (layer.slabs) |op| try t.expect(op.slab.?.stateOf() != .filling);
    for (eng.grouped_union) |op| try t.expect(op.slab.?.stateOf() != .filling);
    try t.expectEqual(io_mod.SlabState.leased, blocker_slab.stateOf());
    try t.expectEqual(base_marks, fill_marks.liveCount());
    // Nothing was written to cache slabs before SlabLeased, so pre-call caches stay intact!
    try expectCacheIs(&snap0, &gl.caches[0]);
    try expectCacheIs(&snap1, &gl.caches[1]);
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // Release the blocker and confirm subsequent wide fills succeed cleanly.
    try blocker_slab.release(blocker_lease);
    try blocker_slab.retire();
    var p = try eng.prepareHostWide(1, &.{ 0, 1, 2, 3 });
    p.deinit();
    eng.drainPendingReaders();
    try t.expectEqual(base_marks, fill_marks.liveCount());
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream prepareHostStagedRanged OOM sweep leaves zero wedged slabs, zero leaked marks, and consistent ready slots" {
    const t = std.testing;
    const base_marks = fill_marks.liveCount();
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();
    const eng = &fx.eng;
    try eng.keepScales();
    var k: usize = 0;
    while (true) : (k += 1) {
        for ([_][]const u16{ &.{ 0, 2 }, &.{ 1, 3 } }) |held| {
            var p = try eng.prepareHost(1, held);
            p.deinit();
        }
        eng.drainPendingReaders();
        failing.has_induced_failure = false;
        failing.resize_fail_index = failing.resize_index;
        failing.fail_index = failing.alloc_index + k;
        var route = eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3 });
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        if (route) |*p| p.deinit() else |_| {}
        eng.drainPendingReaders();
        for (eng.layers[1].slabs) |op| try t.expect(op.slab.?.stateOf() != .filling);
        for (eng.grouped_union) |op| try t.expect(op.slab.?.stateOf() != .filling);
        try t.expectEqual(base_marks, fill_marks.liveCount());
        try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        if (!failing.has_induced_failure) break;
    }
    try t.expect(k > 0);
}

test "expert stream installAliasedLayers rolls back cleanly on buildCacheBank failure and OOM with zero UAF or double-free" {
    const t = std.testing;
    const plan_bytes = blk: {
        var probe: OneSlotPools = undefined;
        try probe.open(t.allocator);
        defer probe.close();
        break :blk probe.eng.aliasPlan(1, null).total_bytes;
    };
    const tail_raw = try std.posix.mmap(
        null,
        @intCast(io_mod.pageRoundUp(plan_bytes)),
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(tail_raw);
    const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

    // 1. Fail buildCacheBank on layer 1 (0th staged) and on layer 2 (after layer 1 staged) -> all layers untouched.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const eng = &fx.eng;
        for ([_]usize{ 0, 1 }) |fail_after| {
            const orig_slabs_1 = eng.layers[1].slabs.ptr;
            const orig_slabs_2 = eng.layers[2].slabs.ptr;
            slabs_mod.alias_bank_fail_after_for_test = fail_after;
            defer slabs_mod.alias_bank_fail_after_for_test = null;
            try expectError(error.AliasCacheBankFailed, eng.installAliasedLayers(1, tail));
            for ([_]u16{ 1, 2 }) |li| {
                try t.expect(!eng.layers[li].aliased);
                try t.expectEqual(@as(usize, 0), eng.layers[li].alias_slices.len);
            }
            try t.expectEqual(orig_slabs_1, eng.layers[1].slabs.ptr);
            try t.expectEqual(orig_slabs_2, eng.layers[2].slabs.ptr);
            try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        }
        // Subsequent install succeeds and preserves all warm slab bytes in the aliased tail.
        try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));
        for ([_]u16{ 1, 2 }) |li| try t.expect(eng.layers[li].aliased);
        try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        eng.releaseAliasedLayers();
    }

    // 2. OOM sweep across every allocation in installAliasedLayers under std.testing.allocator leak/double-free checks.
    {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{});
        var fx: OneSlotPools = undefined;
        try fx.open(failing.allocator());
        defer fx.close();
        const eng = &fx.eng;
        var k: usize = 0;
        while (true) : (k += 1) {
            failing.has_induced_failure = false;
            failing.resize_fail_index = failing.resize_index;
            failing.fail_index = failing.alloc_index + k;
            const res = eng.installAliasedLayers(1, tail);
            failing.fail_index = std.math.maxInt(usize);
            failing.resize_fail_index = std.math.maxInt(usize);
            if (res) |installed| {
                try t.expectEqual(@as(usize, 2), installed);
                try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
                eng.releaseAliasedLayers();
                break;
            } else |_| {
                for ([_]u16{ 1, 2 }) |li| {
                    try t.expect(!eng.layers[li].aliased);
                    try t.expectEqual(@as(usize, 0), eng.layers[li].alias_slices.len);
                }
                try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
            }
            if (!failing.has_induced_failure) break;
        }
        try t.expect(k > 0);
    }

    // 3. When grouped_union did not exist beforehand, both 0-layer fit and buildCacheBank failure roll back created_union.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const eng = &fx.eng;
        eng.dropUnion();
        try t.expectEqual(@as(usize, 0), eng.grouped_union.len);

        // Tail smaller than one layer installs 0 layers and tears down the union created by the transaction.
        try t.expectEqual(@as(usize, 0), try eng.installAliasedLayers(1, tail[0..io_mod.align_bytes]));
        try t.expectEqual(@as(usize, 0), eng.grouped_union.len);

        // buildCacheBank failure after staging layer 1 tears down both layer 1's staging and created_union.
        slabs_mod.alias_bank_fail_after_for_test = 1;
        defer slabs_mod.alias_bank_fail_after_for_test = null;
        try expectError(error.AliasCacheBankFailed, eng.installAliasedLayers(1, tail));
        try t.expectEqual(@as(usize, 0), eng.grouped_union.len);
        for ([_]u16{ 1, 2 }) |li| try t.expect(!eng.layers[li].aliased);
    }
}

test "expert stream acquireAliasLease leaves zero layers borrowed or wiped on arenaTakeLease failure or OOM" {
    const t = std.testing;
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    const plan_bytes = blk: {
        var probe: OneSlotPools = undefined;
        try probe.open(t.allocator);
        defer probe.close();
        break :blk probe.eng.aliasPlan(1, null).total_bytes;
    };
    const tail_raw = try std.posix.mmap(
        null,
        @intCast(io_mod.pageRoundUp(plan_bytes)),
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(tail_raw);
    const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer {
        fx.eng.releaseAliasedLayers();
        fx.close();
    }
    const eng = &fx.eng;
    try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));

    // Snapshot every group's cache across both aliased layers.
    var snaps: [2][2]CacheSnapshot = undefined;
    for ([_]u16{ 1, 2 }, 0..) |li, idx| {
        const gl = eng.layers[li].grouped.?;
        snaps[idx][0] = try CacheSnapshot.take(t.allocator, &gl.caches[0]);
        snaps[idx][1] = try CacheSnapshot.take(t.allocator, &gl.caches[1]);
        eng.layers[li].spec_dirty = false;
    }
    defer for (&snaps) |*pair| {
        pair[0].deinit(t.allocator);
        pair[1].deinit(t.allocator);
    };

    // 1. Direct arenaTakeLease failure (no static arena mapped -> error.TensorUnsupported): zero layers mutated.
    try t.expect(!core.arenaLeaseHeld());
    try expectError(error.TensorUnsupported, eng.acquireAliasLease());
    for ([_]u16{ 1, 2 }, 0..) |li, idx| {
        const layer = &eng.layers[li];
        const gl = layer.grouped.?;
        try t.expect(!layer.borrowed);
        try t.expect(!layer.spec_dirty);
        try t.expectEqual(@as(usize, 0), layer.saved.len);
        try expectCacheIs(&snaps[idx][0], &gl.caches[0]);
        try expectCacheIs(&snaps[idx][1], &gl.caches[1]);
    }
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // 2. OOM at every allocation during acquireAliasLease (including mid-way after layer 1's saved slice): zero layers mutated.
    var k: usize = 0;
    while (true) : (k += 1) {
        failing.has_induced_failure = false;
        failing.resize_fail_index = failing.resize_index;
        failing.fail_index = failing.alloc_index + k;
        const outcome = eng.acquireAliasLease();
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        if (failing.has_induced_failure) {
            try expectError(error.OutOfMemory, outcome);
        } else {
            try expectError(error.TensorUnsupported, outcome);
        }
        for ([_]u16{ 1, 2 }, 0..) |li, idx| {
            const layer = &eng.layers[li];
            const gl = layer.grouped.?;
            try t.expect(!layer.borrowed);
            try t.expect(!layer.spec_dirty);
            try t.expectEqual(@as(usize, 0), layer.saved.len);
            try expectCacheIs(&snaps[idx][0], &gl.caches[0]);
            try expectCacheIs(&snaps[idx][1], &gl.caches[1]);
        }
        if (!failing.has_induced_failure) break;
    }
    try t.expect(k > 0);
}

test "expert stream unaliasToOwnedPools migrates warm and borrowed aliased layers back to live owned pools with atomic rollback" {
    const t = std.testing;
    const plan_bytes = blk: {
        var probe: OneSlotPools = undefined;
        try probe.open(t.allocator);
        defer probe.close();
        break :blk probe.eng.aliasPlan(1, null).total_bytes;
    };
    const tail_bytes: u64 = io_mod.pageRoundUp(plan_bytes);

    // 1. Warm unleased migration + makeCacheBank failure rollback: warm slab contents stay intact, aliased=false, borrowed=false.
    {
        const tail_raw = try std.posix.mmap(
            null,
            @intCast(tail_bytes),
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        defer std.posix.munmap(tail_raw);
        const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const eng = &fx.eng;
        try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));

        // Failure in makeCacheBank mid-way leaves BOTH layers aliased and warm.
        for ([_]usize{ 0, 1 }) |fail_after| {
            slabs_mod.alias_bank_fail_after_for_test = fail_after;
            defer slabs_mod.alias_bank_fail_after_for_test = null;
            try expectError(error.AliasCacheBankFailed, eng.unaliasToOwnedPools());
            for ([_]u16{ 1, 2 }) |li| {
                try t.expect(eng.layers[li].aliased);
                try t.expect(!eng.layers[li].borrowed);
            }
            try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        }

        // Successful warm migration moves slabs off `tail` onto owned pools with zero SSD loss.
        try eng.unaliasToOwnedPools();
        for ([_]u16{ 1, 2 }) |li| {
            try t.expect(!eng.layers[li].aliased);
            try t.expect(!eng.layers[li].borrowed);
            try t.expectEqual(@as(usize, 0), eng.layers[li].alias_slices.len);
            try t.expectEqual(@as(usize, quant.component_count), eng.layers[li].slabs.len);
            var dry = try eng.prepareDry(li, &.{0}, false);
            dry.deinit();
        }
        // Overwriting the old `tail` must not affect the migrated owned slabs.
        @memset(tail, 0xCC);
        try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
    }

    // 2. Borrowed (tail-leased) migration over a real static arena tail: returns lease, rebuilds owned slabs,
    //    refills saved experts, clears borrowed=false so prepareDry() and serving continue cleanly.
    {
        try mlx.requireGpu();
        try core.sync();
        if (core.arenaLayout() == null) {
            const page: u64 = @max(std.heap.pageSize(), std.heap.page_size_max);
            try core.arenaFor(.{ .g = page + tail_bytes, .h = page, .replicas = 2, .alignment = 256, .keep = page });
            defer core.arenaRelease() catch {};
            const tail = try core.arenaBindTail();
            var tail_bound = true;
            defer if (tail_bound) core.arenaUnbindTail();

            var fx: OneSlotPools = undefined;
            try fx.open(t.allocator);
            defer {
                fx.eng.releaseAliasedLayers();
                fx.close();
            }
            const eng = &fx.eng;
            try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));
            try eng.acquireAliasLease();
            try t.expect(core.arenaLeaseHeld());
            for ([_]u16{ 1, 2 }) |li| {
                try t.expect(eng.layers[li].borrowed);
                try expectError(error.ExpertDryBorrowed, eng.prepareDry(li, &.{0}, false));
            }
            // Simulate wide forward overwriting the leased tail.
            @memset(tail, 0xEE);

            try eng.unaliasToOwnedPools();
            core.arenaUnbindTail();
            tail_bound = false;
            try t.expect(!core.arenaLeaseHeld());
            for ([_]u16{ 1, 2 }) |li| {
                try t.expect(!eng.layers[li].aliased);
                try t.expect(!eng.layers[li].borrowed);
                try t.expectEqual(@as(usize, 0), eng.layers[li].saved.len);
                var dry = try eng.prepareDry(li, &.{0}, false);
                dry.deinit();
            }
            try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        }
    }

    // 3. OOM sweep across every allocation in unaliasToOwnedPools: zero layers mutated on failure, zero leaks.
    {
        const tail_raw = try std.posix.mmap(
            null,
            @intCast(tail_bytes),
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        defer std.posix.munmap(tail_raw);
        const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

        var failing = std.testing.FailingAllocator.init(t.allocator, .{});
        var fx: OneSlotPools = undefined;
        try fx.open(failing.allocator());
        defer {
            fx.eng.releaseAliasedLayers();
            fx.close();
        }
        const eng = &fx.eng;
        try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));

        var k: usize = 0;
        while (true) : (k += 1) {
            failing.has_induced_failure = false;
            failing.resize_fail_index = failing.resize_index;
            failing.fail_index = failing.alloc_index + k;
            const res = eng.unaliasToOwnedPools();
            failing.fail_index = std.math.maxInt(usize);
            failing.resize_fail_index = std.math.maxInt(usize);
            if (res) |_| {
                for ([_]u16{ 1, 2 }) |li| {
                    try t.expect(!eng.layers[li].aliased);
                    try t.expect(!eng.layers[li].borrowed);
                }
                try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
                break;
            } else |_| {
                for ([_]u16{ 1, 2 }) |li| {
                    try t.expect(eng.layers[li].aliased);
                    try t.expect(!eng.layers[li].borrowed);
                }
                try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
            }
            if (!failing.has_induced_failure) break;
        }
        try t.expect(k > 0);
    }

    // 4. Borrowed layer with a pre-lease resident_map whose warm refill fails MUST clear resident_map so
    //    residentRoute(li) returns null (loads on demand) instead of serving unpopulated owned slabs.
    {
        const tail_raw = try std.posix.mmap(
            null,
            @intCast(tail_bytes),
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        defer std.posix.munmap(tail_raw);
        const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const eng = &fx.eng;
        try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));

        // Simulate a resident layer that held a pre-lease resident_map, got borrowed, and whose refill fails.
        var dummy: [1]i32 = .{0};
        eng.plan.resident = true;
        eng.layers[1].resident_map = try mlx.newData(&dummy, &.{1}, .int32);
        eng.layers[1].grouped.?.resetCaches();
        eng.layers[1].saved = try t.allocator.dupe(u16, &.{std.math.maxInt(u16)});
        eng.layers[1].borrowed = true;

        try eng.unaliasToOwnedPools();
        try t.expect(!eng.layers[1].aliased);
        try t.expect(!eng.layers[1].borrowed);
        try t.expectEqual(@as(usize, 0), eng.layers[1].saved.len);
        try t.expect(eng.layers[1].resident_map.ctx == null);
        try t.expect(eng.residentRoute(1) == null);
    }
}

test "expert stream probeReadRate on a warmed cache never restores stale metadata over overwritten slabs" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    eng.warm_done_async = true;
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
    const probe = try eng.probeReadRate();
    try t.expect(probe.max_bps > 0);
    try t.expect(!eng.warm_done_async);
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
    try eng.warmCache();
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream: unranked warmCache and probeReadRate fit within rate-group pools under union_within_cache" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedTrellisFixtureWith(tmp.dir, 4);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(2 << 20));
    defer t.allocator.free(source_file);

    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const geometry: Geometry = .{
        .layers = 3,
        .experts = 8,
        .hidden = 128,
        .intermediate = 128,
        .first_moe_layer = 1,
        .trellis_n = 48,
        .union_within_cache = true,
    };
    const whole = blk: {
        var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .trellis_k4, .defer_resident_load = true });
        defer resident.deinit();
        break :blk resident.plan.cache_bytes;
    };
    const streamed_budget = whole / 2;

    // 1. Bulk warm path (sync warmCache + probeReadRate before warm): warm_count (3) > gl.slots[0] (2) and probe width (8) > gl.slots[g].
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
        defer eng.deinit();
        try t.expect(eng.warm_usage == null);
        try t.expect(eng.canBulkFillGrouped());
        const gl1 = eng.layers[1].grouped.?;
        try t.expectEqual(@as(u16, 3), eng.warmSlotsPerLayer());
        try t.expectEqual(@as(u32, 2), gl1.slots[0]);
        try t.expectEqual(@as(u32, 2), gl1.slots[1]);

        const probe = try eng.probeReadRate();
        try t.expect(probe.max_bps > 0);
        // Probe on an empty cache restores all slots to empty.
        for (0..gl1.groups.count) |g| {
            for (gl1.caches[g].ready) |r| try t.expect(!r);
        }

        const bounced_before = eng.fillStats().bytes_bounced;
        try eng.warmCache();
        try t.expect(eng.bulk_bytes_read > 0);
        try t.expectEqual(bounced_before, eng.fillStats().bytes_bounced);
        try expectReadySlotsHoldTheirExperts(&eng, source_file);
        for ([_]u16{ 1, 2 }) |li| {
            const gl = eng.layers[li].grouped.?;
            // 2 slots in group 0 (experts 0, 1) and 1 slot in group 1 (expert 4).
            try t.expect(gl.caches[0].expert_to_slot[0] >= 0 and gl.caches[0].ready[@intCast(gl.caches[0].expert_to_slot[0])]);
            try t.expect(gl.caches[0].expert_to_slot[1] >= 0 and gl.caches[0].ready[@intCast(gl.caches[0].expert_to_slot[1])]);
            try t.expect(gl.caches[1].expert_to_slot[0] >= 0 and gl.caches[1].ready[@intCast(gl.caches[1].expert_to_slot[0])]);
            // Hits without any SSD read.
            const before = eng.fill_bytes_total;
            var hit = try eng.prepareHost(li, &.{ 0, 1, 4 });
            hit.deinit();
            try t.expectEqual(before, eng.fill_bytes_total);
        }
    }

    // 2. Async bulk warm path (startAsyncWarmCache + warmCache).
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
        defer eng.deinit();
        try eng.startAsyncWarmCache();
        try eng.warmCache();
        try t.expect(eng.bulk_bytes_read > 0);
        try expectReadySlotsHoldTheirExperts(&eng, source_file);
    }

    // 3. Per-layer warmCache fallback loop (canBulkFillGrouped() == false via tile_major on a non-pair-major fixture).
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .trellis_k4, .tile_major = true });
        defer eng.deinit();
        try t.expect(!eng.canBulkFillGrouped());
        try eng.warmCache();
        try t.expectEqual(@as(u64, 0), eng.bulk_bytes_read);
        for ([_]u16{ 1, 2 }) |li| {
            const before = eng.fill_bytes_total;
            var hit = try eng.prepareHost(li, &.{ 0, 1, 4 });
            hit.deinit();
            try t.expectEqual(before, eng.fill_bytes_total);
        }
    }
}

test "expert stream: warm_cache_only clamps uncached picks per rate group with zero SSD fills and restores normal fills when off" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedTrellisFixtureWith(tmp.dir, 4);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(2 << 20));
    defer t.allocator.free(source_file);

    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const geometry: Geometry = .{
        .layers = 3,
        .experts = 8,
        .hidden = 128,
        .intermediate = 128,
        .first_moe_layer = 1,
        .trellis_n = 48,
        .union_within_cache = true,
    };
    const whole = blk: {
        var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .trellis_k4, .defer_resident_load = true });
        defer resident.deinit();
        break :blk resident.plan.cache_bytes;
    };
    const streamed_budget = whole / 2;

    // 1. Grouped union_within_cache engine: clamping keeps every pick inside its rate-group pool with 0 SSD reads.
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
        defer eng.deinit();
        try eng.warmCache();

        eng.setWarmCacheOnly(true);
        defer eng.setWarmCacheOnly(false);

        const all_experts = [_]u16{ 0, 1, 2, 3, 4, 5, 6, 7 };
        for ([_]u16{ 1, 2 }) |li| {
            const gl = eng.layers[li].grouped.?;
            const fill_before = eng.fill_bytes_total;
            const misses_before = eng.layers[li].stats.misses;
            var prep = try eng.prepareHost(li, &all_experts);
            defer prep.deinit();
            try t.expectEqual(fill_before, eng.fill_bytes_total);
            try t.expectEqual(misses_before, eng.layers[li].stats.misses);
            try t.expect(!prep.workspace);
            for (all_experts, prep.remapped) |orig, slot| {
                const g = gl.groups.groupOf(orig);
                const lo = gl.slot_base[g];
                const hi = lo + gl.slots[g];
                try t.expect(slot >= lo and slot < hi);
                try t.expect(gl.caches[g].ready[slot - lo]);
            }
            // Already-cached experts keep their exact slots.
            try t.expectEqual(@as(u16, @intCast(gl.slot_base[0] + @as(u32, @intCast(gl.caches[0].expert_to_slot[0])))), prep.remapped[0]);
            try t.expectEqual(@as(u16, @intCast(gl.slot_base[0] + @as(u32, @intCast(gl.caches[0].expert_to_slot[1])))), prep.remapped[1]);
            try t.expectEqual(@as(u16, @intCast(gl.slot_base[1] + @as(u32, @intCast(gl.caches[1].expert_to_slot[0])))), prep.remapped[4]);
        }
        try expectReadySlotsHoldTheirExperts(&eng, source_file);

        // Out-of-range expert ids are still rejected instead of clamped to a cached expert.
        try expectError(error.ExpertOutOfRange, eng.prepareHost(1, &.{8}));

        // Speculative route map rejects uncached picks even after clamping, and matches when all picks are ready.
        const spec = (try eng.specGrouped(1)).?;
        var mixed = try eng.prepareHost(1, &.{ 0, 2, 4 });
        try t.expect(!cache_mod.specMatches(spec.host, &.{ 0, 2, 4 }, mixed.remapped, mixed.workspace));
        mixed.deinit();
        var hit_only = try eng.prepareHost(1, &.{ 0, 1, 4 });
        try t.expect(cache_mod.specMatches(spec.host, &.{ 0, 1, 4 }, hit_only.remapped, hit_only.workspace));
        hit_only.deinit();

        // Background prefetch is suppressed while warm_cache_only is enabled and resumes when disabled.
        try eng.startPrefetch(PrefetchCredit.unmetered);
        const pf = eng.prefetcher.?;
        const queued_before = pf.jobs_queued.load(.monotonic);
        eng.prefetch(1, &.{ 2, 5 }, &.{ 2, 1 }, 1, 2, 2);
        try t.expectEqual(queued_before, pf.jobs_queued.load(.monotonic));
        eng.setWarmCacheOnly(false);
        eng.prefetch(1, &.{ 2, 5 }, &.{ 2, 1 }, 1, 2, 2);
        eng.prefetchWait(1);
        try t.expect(pf.jobs_queued.load(.monotonic) > queued_before);
        eng.setWarmCacheOnly(true);

        // Turning warm_cache_only off resumes normal SSD fills.
        eng.setWarmCacheOnly(false);
        const fill_before = eng.fill_bytes_total;
        var miss = try eng.prepareHost(1, &.{ 3, 6 });
        miss.deinit();
        try t.expect(eng.fill_bytes_total > fill_before);
    }

    // 2. Grouped engine with union workspace (`prepareHostWide`, `prepareHostStaged`, `prepareHostStagedRanged`):
    //    warm_cache_only avoids union spill and SSD reads.
    {
        var geo_union = geometry;
        geo_union.union_within_cache = false;
        var eng = try Engine.initWithOptions(t.allocator, path, geo_union, streamed_budget, s, .{ .layout = .trellis_k4 });
        defer eng.deinit();
        try eng.warmCache();

        eng.setWarmCacheOnly(true);
        defer eng.setWarmCacheOnly(false);

        const fill_before = eng.fill_bytes_total;
        {
            var wide_prep = try eng.prepareHostWide(1, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
            defer wide_prep.deinit();
            try t.expectEqual(fill_before, eng.fill_bytes_total);
            try t.expect(!wide_prep.workspace);
        }

        {
            var staged_prep = try eng.prepareHostStaged(1, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
            defer staged_prep.deinit();
            try t.expect(!staged_prep.workspace);
            try t.expectEqual(@as(u64, 0), staged_prep.staged.?.misses);
            var unused_ctx: u8 = 0;
            try eng.fillStaged(&staged_prep, &unused_ctx, Engine.noReady);
            try t.expectEqual(fill_before, eng.fill_bytes_total);
        }

        {
            var ranged_prep = try eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
            defer ranged_prep.deinit();
            try t.expect(!ranged_prep.workspace);
            try t.expectEqual(@as(u64, 0), ranged_prep.staged.?.misses);
            try eng.stageScales(&ranged_prep);
            for (0..ranged_prep.staged.?.groups) |g| try eng.stageGroup(&ranged_prep, g);
            _ = try eng.stageBankOn(&ranged_prep, eng.s);
            try eng.stageEnd(&ranged_prep);
            try t.expectEqual(fill_before, eng.fill_bytes_total);
        }
    }

    // 3. Unwarmed (empty) cache under warm_cache_only falls back cleanly to normal fill without panic.
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
        defer eng.deinit();
        eng.setWarmCacheOnly(true);
        defer eng.setWarmCacheOnly(false);
        const fill_before = eng.fill_bytes_total;
        var prep = try eng.prepareHost(1, &.{ 0, 4 });
        prep.deinit();
        try t.expect(eng.fill_bytes_total > fill_before);
    }

    // 4. Non-grouped GroupCache clamping spreads uncached ids across ready experts, preserves empty fallback,
    //    and rejects out-of-range expert ids.
    {
        var cache = try GroupCache.init(t.allocator, 2, 6);
        defer cache.deinit();
        var dst: [6]u16 = undefined;
        const src = [_]u16{ 0, 1, 2, 3, 4, 5 };
        // Empty cache -> unchanged, and out-of-range fails.
        try cache_mod.clampCacheToReady(t.allocator, &cache, &src, &dst);
        try t.expectEqualSlices(u16, &src, &dst);
        try expectError(error.ExpertOutOfRange, cache_mod.clampCacheToReady(t.allocator, &cache, &.{6}, dst[0..1]));
        // Mark experts 1 and 4 ready.
        cache.slot_to_expert[0] = 1;
        cache.expert_to_slot[1] = 0;
        cache.ready[0] = true;
        cache.slot_to_expert[1] = 4;
        cache.expert_to_slot[4] = 1;
        cache.ready[1] = true;
        try cache_mod.clampCacheToReady(t.allocator, &cache, &src, &dst);
        try t.expectEqual(@as(u16, 1), dst[1]);
        try t.expectEqual(@as(u16, 4), dst[4]);
        for (dst) |e| try t.expect(e == 1 or e == 4);
        // Deterministic spread hits both ready experts across uncached ids.
        try t.expect(dst[0] != dst[3]);
        try expectError(error.ExpertOutOfRange, cache_mod.clampCacheToReady(t.allocator, &cache, &.{6}, dst[0..1]));
    }
}

test "expert stream: FillWaitHook bypasses when idle and yields hosted ticks during runFill while excluding hosted_ns from fill_ns and wall_ns" {
    const t = std.testing;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedTrellisFixtureWith(tmp.dir, 4);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(2 << 20));
    defer t.allocator.free(source_file);

    const was_enabled = mlx.engine.setEnabled(true);
    defer {
        mlx.engine.close();
        _ = mlx.engine.setEnabled(was_enabled);
    }
    const s = mlx.engine.stream();
    const geometry: Geometry = .{
        .layers = 3,
        .experts = 8,
        .hidden = 128,
        .intermediate = 128,
        .first_moe_layer = 1,
        .trellis_n = 48,
        .union_within_cache = true,
    };
    const whole = blk: {
        var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .trellis_k4, .defer_resident_load = true });
        defer resident.deinit();
        break :blk resident.plan.cache_bytes;
    };
    var eng = try Engine.initWithOptions(t.allocator, path, geometry, whole / 2, s, .{ .layout = .trellis_k4 });
    defer eng.deinit();

    // Mount a tiny shared wide arena so `core.beginWide()` is suspendable during fill waits.
    try core.arenaFor(.{ .g = 256 << 10, .h = 64 << 10, .replicas = 2, .alignment = 256 });
    defer core.arenaRelease() catch {};

    // 1. Hook armed with has_ready == false: zero yield calls, synchronous path runs untouched.
    const IdleCtx = struct {
        has_calls: u64 = 0,
        yield_calls: u64 = 0,
        fn hasReady(p: *anyopaque, _: usize) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.has_calls += 1;
            return false;
        }
        fn yieldTick(p: *anyopaque, _: usize, out_ns: *u64) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.yield_calls += 1;
            out_ns.* = 1_000_000;
            return true;
        }
    };
    {
        var idle: IdleCtx = .{};
        const guard = armFillWaitHook(.{
            .ctx = &idle,
            .host_model = 0x1111,
            .has_ready = IdleCtx.hasReady,
            .yield_tick = IdleCtx.yieldTick,
        });
        defer guard.end();
        try core.beginWide();
        defer core.abortWide();
        var prep = try eng.prepareHost(1, &.{ 0, 1 });
        prep.deinit();
        try t.expect(idle.has_calls > 0);
        try t.expectEqual(@as(u64, 0), idle.yield_calls);
        try t.expectEqual(@as(u64, 0), eng.hosted_ticks_total.load(.acquire));
    }
    try t.expectEqual(@as(?FillWaitHook, null), activeFillWaitHook());

    // 2. Hook armed with has_ready == true and FillPool.job_hook holding the read open until 2 hosted ticks run,
    //    then waiting an extra 15ms so hosted work is strictly overlapped (`hosted_ns <= fill_ns`, 0 overshoot).
    const ActiveCtx = struct {
        var gate_release: std.atomic.Value(bool) = .init(false);
        var post_release_sleep_ms: std.atomic.Value(u64) = .init(0);
        var tick_sleep_ms: u64 = 0;
        ticks: u64 = 0,
        max_ticks: u64 = 2,
        overshoot_ns: u64 = 0,
        saw_suspended: bool = true,
        saw_hook_cleared: bool = true,
        saw_gemm_detached: bool = true,
        host_model_seen: usize = 0,

        fn holdJob(_: *io_mod.FillPool, idx: usize) void {
            if (idx != 0) return;
            var spins: usize = 0;
            while (!gate_release.load(.acquire) and spins < 500) : (spins += 1) {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
                _ = std.c.nanosleep(&ts, null);
            }
            const extra = post_release_sleep_ms.load(.acquire);
            if (extra > 0) {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(extra * std.time.ns_per_ms) };
                _ = std.c.nanosleep(&ts, null);
            }
        }
        fn hasReady(p: *anyopaque, _: usize) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(p));
            return self.ticks < self.max_ticks;
        }
        fn yieldTick(p: *anyopaque, host_model: usize, out_ns: *u64) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.host_model_seen = host_model;
            if (!core.isSuspended()) self.saw_suspended = false;
            if (activeFillWaitHook() != null) self.saw_hook_cleared = false;
            // Opening a fresh GemmScope inside hosted tick succeeds only because suspended GemmScope was detached!
            if (sushi_trellis.linear.GemmScope.begin()) |gs| {
                gs.end();
            } else |_| {
                self.saw_gemm_detached = false;
            }
            // Mutate decode params inside hosted tick; outer decode params must be restored on resume.
            sushi_trellis.kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
            self.ticks += 1;
            if (self.ticks >= self.max_ticks) gate_release.store(true, .release);
            if (tick_sleep_ms > 0) {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(tick_sleep_ms * std.time.ns_per_ms) };
                _ = std.c.nanosleep(&ts, null);
                out_ns.* = tick_sleep_ms * std.time.ns_per_ms;
                return true;
            }
            // Report 5 ms hosted tick (independent of SSD fill_ns).
            out_ns.* = 5 * std.time.ns_per_ms;
            return true;
        }
        fn noteOvershoot(p: *anyopaque, ns: u64) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.overshoot_ns +|= ns;
        }
    };
    ActiveCtx.gate_release.store(false, .release);
    ActiveCtx.post_release_sleep_ms.store(15, .release);
    ActiveCtx.tick_sleep_ms = 0;
    eng.io_pool.?.job_hook = ActiveCtx.holdJob;
    defer eng.io_pool.?.job_hook = null;

    var active_ctx: ActiveCtx = .{};
    const guard = armFillWaitHook(.{
        .ctx = &active_ctx,
        .host_model = 0x2222,
        .has_ready = ActiveCtx.hasReady,
        .yield_tick = ActiveCtx.yieldTick,
        .note_overshoot = ActiveCtx.noteOvershoot,
    });
    defer guard.end();

    const outer_decode: @TypeOf(sushi_trellis.kernels.activeDecode()) = .{ .codebook = .alpha, .window = .w15 };
    sushi_trellis.kernels.setDecodeParams(outer_decode);
    defer sushi_trellis.kernels.setDecodeParams(.mul1);

    eng.beginForward();
    try core.beginWide();
    {
        defer core.abortWide();
        const outer_gs = try sushi_trellis.linear.GemmScope.begin();
        defer outer_gs.end();
        // Evict/miss experts 2, 3 on layer 1 to force an SSD fill through `runFill`.
        var prep = try eng.prepareHost(1, &.{ 2, 3 });
        prep.deinit();
        // Verify suspended context, GemmScope, decode params, and hook are restored intact.
        try t.expect(!core.isSuspended());
        try t.expect(activeFillWaitHook() != null);
        try t.expectEqual(outer_decode, sushi_trellis.kernels.activeDecode());
    }
    eng.finishForward(4);

    try t.expectEqual(@as(u64, 2), active_ctx.ticks);
    try t.expectEqual(@as(usize, 0x2222), active_ctx.host_model_seen);
    try t.expect(active_ctx.saw_suspended);
    try t.expect(active_ctx.saw_hook_cleared);
    try t.expect(active_ctx.saw_gemm_detached);
    try t.expectEqual(@as(u64, 2), eng.hosted_ticks_total.load(.acquire));
    try t.expectEqual(@as(u64, 10 * std.time.ns_per_ms), eng.hosted_ns_total);
    try t.expectEqual(@as(u64, 10 * std.time.ns_per_ms), eng.breakdown().hosted_ns);
    // Overlapped case (`hosted_ns <= fill_ns`): 0 overshoot, wall_ns >= fill_ns, fill_wait_ns >= fill_ns.
    try t.expectEqual(@as(u64, 0), active_ctx.overshoot_ns);
    try t.expectEqual(@as(u64, 0), eng.hosted_overshoot_ns_forward);
    try t.expect(eng.breakdown().wall_ns >= eng.breakdown().fill_ns);
    try t.expect(eng.layers[1].stats.fill_wait_ns >= eng.layers[1].stats.fill_ns);

    // 3. Overshot case (`hosted_ns > fill_ns`): hosted tick sleeps 25ms after releasing the fast SSD read.
    //    Overshoot must be > 0, reported via `note_overshoot`, subtracted from `wall_ns`, while `wall_ns >= fill_ns`.
    ActiveCtx.gate_release.store(false, .release);
    ActiveCtx.post_release_sleep_ms.store(0, .release);
    ActiveCtx.tick_sleep_ms = 25;
    active_ctx = .{ .max_ticks = 1 };

    eng.beginForward();
    try core.beginWide();
    {
        defer core.abortWide();
        var prep = try eng.prepareHost(1, &.{ 4, 5 });
        prep.deinit();
    }
    eng.finishForward(4);

    try t.expectEqual(@as(u64, 1), active_ctx.ticks);
    try t.expect(active_ctx.overshoot_ns > 0);
    try t.expectEqual(active_ctx.overshoot_ns, eng.hosted_overshoot_ns_forward);
    try t.expect(eng.breakdown().wall_ns >= eng.breakdown().fill_ns);
    try t.expect(eng.layers[1].stats.fill_wait_ns >= eng.layers[1].stats.fill_ns + active_ctx.overshoot_ns);
    try t.expectEqual(@as(u64, 3), eng.hosted_ticks_total.load(.acquire));
    try expectReadySlotsHoldTheirExperts(&eng, source_file);
}

test "expert stream hit-only host route on OneSlotPools makes at most 1 allocation and zero scratch resizes" {
    const t = std.testing;
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();

    var first = try fx.eng.prepareHost(1, &.{ 1, 3 });
    first.deinit();

    const allocs_before = failing.alloc_index;
    const resizes_before = failing.resize_index;
    var second = try fx.eng.prepareHost(1, &.{ 1, 3 });
    const alloc_delta = failing.alloc_index - allocs_before;
    const resize_delta = failing.resize_index - resizes_before;
    defer second.deinit();

    try t.expect(!second.workspace);
    try t.expectEqual(@as(usize, 0), alloc_delta);
    try t.expectEqual(@as(usize, 0), resize_delta);
}

test "expert stream GroupCache.resolveInto skips union_slots and remapped when !workspace or !write_remapped and remaps partial-group union/borrowed routes" {
    const t = std.testing;
    // 1. resolveInto skips union_slots memset and remapped when !workspace or !write_remapped,
    //    populates remapped when workspace and write_remapped, and leaves the cache untouched on ExpertOutOfRange.
    {
        var cache = try GroupCache.init(t.allocator, 2, 5);
        defer cache.deinit();
        var scratch: RouteScratch = .{};
        defer scratch.deinit(t.allocator);

        {
            try scratch.begin(t.allocator, 2, 5);
            defer scratch.end();
            @memset(scratch.union_slots, 0xAA55);
            const non_union = try cache.resolveInto(&scratch, &.{ 1, 3 }, true);
            try t.expect(!non_union.workspace);
            try t.expectEqual(@as(usize, 0), non_union.remapped.len);
            for (scratch.union_slots) |v| try t.expectEqual(@as(u16, 0xAA55), v);
            markResolvedReady(&cache, &non_union);
        }

        {
            try scratch.begin(t.allocator, 4, 5);
            defer scratch.end();
            @memset(scratch.union_slots, 0xAA55);
            const no_remap = try cache.resolveInto(&scratch, &.{ 0, 3, 4, 0 }, false);
            try t.expect(no_remap.workspace);
            try t.expectEqual(@as(usize, 0), no_remap.remapped.len);
            try t.expectEqual(@as(usize, 0), scratch.remapped.items.len);
            for (scratch.union_slots) |v| try t.expectEqual(@as(u16, 0xAA55), v);
            try t.expectEqualSlices(u16, &.{ 3, 4, 0 }, no_remap.union_ids);
            markResolvedReady(&cache, &no_remap);
        }

        {
            try scratch.begin(t.allocator, 4, 5);
            defer scratch.end();
            const union_res = try cache.resolveInto(&scratch, &.{ 0, 3, 4, 0 }, true);
            try t.expect(union_res.workspace);
            try t.expectEqualSlices(u16, &.{ 2, 0, 1, 2 }, union_res.remapped);
            try t.expectEqualSlices(u16, &.{ 3, 4, 0 }, union_res.union_ids);

            var snap = try CacheSnapshot.take(t.allocator, &cache);
            defer snap.deinit(t.allocator);
            try expectError(error.ExpertOutOfRange, cache.resolveInto(&scratch, &.{ 1, 5 }, true));
            try expectCacheIs(&snap, &cache);
        }
    }

    // 2. Partial-group overflow in prepareGrouped (group 0 overflows, group 1 fits -> use_union == true while
    //    group 1's resolution has !workspace) skips scratch.remapped and remaps correctly via RouteScratch,
    //    and prepareBorrowed remaps cleanly via RouteScratch.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();

        const gl = fx.eng.layers[1].grouped.?;
        // Route {0, 1, 2}: group 0 has {0, 1} (overflows 1 slot), group 1 has {2} (fits 1 slot).
        {
            var partial = try fx.eng.prepareHost(1, &.{ 0, 1, 2 });
            defer partial.deinit();
            try t.expect(partial.workspace);
            try t.expectEqual(@as(usize, 0), fx.eng.route_scratch.remapped.items.len);
            try t.expectEqualSlices(u16, &.{ @intCast(gl.union_base[0] + 0), @intCast(gl.union_base[0] + 1), @intCast(gl.union_base[1] + 0) }, partial.remapped);
        }
        fx.eng.drainPendingReaders();

        // Borrow layer 1 and verify prepareBorrowed uses RouteScratch cleanly.
        _ = try fx.eng.borrowLayer(1);
        var borrowed = try fx.eng.prepareHost(1, &.{ 0, 2, 1, 2 });
        defer borrowed.deinit();
        try t.expect(borrowed.workspace);
        try t.expectEqualSlices(u16, &.{ @intCast(gl.union_base[0] + 0), @intCast(gl.union_base[1] + 0), @intCast(gl.union_base[0] + 1), @intCast(gl.union_base[1] + 0) }, borrowed.remapped);
    }
}

test "expert stream: visit schedule isolates per-visit speculative picks and prefetches repeated layers without thrashing" {
    const t = std.testing;
    var pools: OneSlotPools = undefined;
    try pools.open(t.allocator);
    defer pools.close();
    const eng = &pools.eng;

    // Default (visit_layers == null): 1:1 with physical layers, zero visit_spec allocations.
    try t.expectEqual(@as(?[]u16, null), eng.visit_layers);
    try t.expectEqual(@as(usize, 0), eng.visit_spec.entries.len);
    try t.expectEqual(@as(usize, 3), eng.visitCount());
    try t.expectEqual(@as(?u16, 1), eng.visitLayer(1));
    try t.expectEqual(@as(?u16, null), eng.visitLayer(3));
    try t.expectEqual(@as(usize, 2), eng.prefetchTargets(1));

    // Invalid physical layer or > 65536 visits in schedule is refused without mutating state.
    try expectError(error.InvalidVisitSchedule, eng.setVisitSchedule(&.{ 0, 1, 9 }));
    const too_many = try t.allocator.alloc(u16, @as(usize, std.math.maxInt(u16)) + 2);
    defer t.allocator.free(too_many);
    @memset(too_many, 0);
    try expectError(error.InvalidVisitSchedule, eng.setVisitSchedule(too_many));
    try t.expectEqual(@as(?[]u16, null), eng.visit_layers);

    // Install repeated-layer visit schedule: physical layers 1 and 2 each run twice.
    const sched = [_]u16{ 0, 1, 2, 1, 2 };
    try eng.setVisitSchedule(&sched);
    try t.expectEqual(@as(usize, 5), eng.visitCount());
    try t.expectEqual(@as(?u16, 1), eng.visitLayer(1));
    try t.expectEqual(@as(?u16, 1), eng.visitLayer(3));
    try t.expectEqual(@as(usize, 4), eng.prefetchTargets(1));
    // With lead = 2 only visit 0 -> visit 2 (L2) avoids active-layer collision.
    try t.expectEqual(@as(usize, 1), eng.prefetchTargets(2));

    // Prefetch L1 pass 0 (visit 1) with expert 0, then L1 pass 1 (visit 3) with the distinct expert 2.
    try eng.startPrefetch(PrefetchCredit.unmetered);
    eng.prefetchVisit(1, &.{0}, &.{0.9}, 1, 1, 1);
    eng.prefetchWait(1);
    const gl1 = eng.layers[1].grouped.?;
    try t.expect(gl1.caches[gl1.groups.groupOf(0)].expert_to_slot[0 - gl1.groups.base[gl1.groups.groupOf(0)]] >= 0);

    eng.prefetchVisit(3, &.{2}, &.{0.8}, 1, 1, 1);
    eng.prefetchWait(1);
    try t.expect(gl1.caches[gl1.groups.groupOf(2)].expert_to_slot[2 - gl1.groups.base[gl1.groups.groupOf(2)]] >= 0);

    // Clearing the schedule frees visit_layers & visit_spec cleanly and restores 1:1 behavior.
    try eng.setVisitSchedule(null);
    try t.expectEqual(@as(?[]u16, null), eng.visit_layers);
    try t.expectEqual(@as(usize, 0), eng.visit_spec.entries.len);
    try t.expectEqual(@as(usize, 3), eng.visitCount());
    try t.expectEqual(@as(usize, 2), eng.prefetchTargets(1));
}

test "expert stream: bf16_fused cachePenalty and cachePenaltyHost score cached vs uncached experts" {
    const t = std.testing;
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try fixtures.writeTinyExpertCheckpoint(t.allocator, tmp.dir, 6, 32, 16);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    const geom: Geometry = .{ .layers = 1, .experts = 6, .hidden = 32, .intermediate = 16 };
    const per_expert = try plan_mod.expertBytes(2 * geom.intermediate, geom.hidden, geom.intermediate);
    const bias: f32 = 0.5;
    const saved_tol = plan_mod.shared().pick_tolerance;
    defer plan_mod.shared().pick_tolerance = saved_tol;
    plan_mod.shared().pick_tolerance = 0;

    // Non-resident bf16_fused engine (2 slots of 6 experts): warmCache fills 1 slot (expert 0).
    var eng = try Engine.initWithOptions(t.allocator, path, geom, 2 * per_expert, cpu, .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .bf16_fused,
        .cache_bias = bias,
    });
    defer eng.deinit();
    try t.expect(eng.store.quantized == null);
    try t.expect(!eng.plan.resident);
    try eng.warmCache();

    var host_pen: [6]f32 = undefined;
    try t.expect(try eng.cachePenaltyHost(0, &host_pen));
    try t.expectEqualSlices(f32, &.{ 0, -bias, -bias, -bias, -bias, -bias }, &host_pen);

    const gpu_pen = (try eng.cachePenalty(0)) orelse return error.TestUnexpectedResult;
    try mlx.check(mlx.mlx_array_eval(gpu_pen));
    try t.expectEqualSlices(f32, &host_pen, mlx.mlx_array_data_float32(gpu_pen).?[0..6]);

    // Filling expert 3 into the second slot updates both host and GPU penalties.
    var prep = try eng.prepareHost(0, &.{3});
    prep.deinit();
    eng.drainPendingReaders();
    try t.expect(try eng.cachePenaltyHost(0, &host_pen));
    try t.expectEqualSlices(f32, &.{ 0, -bias, -bias, 0, -bias, -bias }, &host_pen);
    const gpu_pen2 = (try eng.cachePenalty(0)) orelse return error.TestUnexpectedResult;
    try mlx.check(mlx.mlx_array_eval(gpu_pen2));
    try t.expectEqualSlices(f32, &host_pen, mlx.mlx_array_data_float32(gpu_pen2).?[0..6]);

    // Pick tolerance and bias == 0 both turn off the penalty.
    plan_mod.shared().pick_tolerance = 0.2;
    try t.expect((try eng.cachePenalty(0)) == null);
    try t.expect(!try eng.cachePenaltyHost(0, &host_pen));
    plan_mod.shared().pick_tolerance = 0;
    eng.cache_bias = 0;
    try t.expect((try eng.cachePenalty(0)) == null);
    try t.expect(!try eng.cachePenaltyHost(0, &host_pen));

    // Resident bf16_fused engine never applies cache bias.
    var res_geom = geom;
    res_geom.shape.all_bytes = 6 * per_expert;
    var res = try Engine.initWithOptions(t.allocator, path, res_geom, 6 * per_expert, cpu, .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .bf16_fused,
        .cache_bias = bias,
    });
    defer res.deinit();
    try t.expect(res.plan.resident);
    try t.expect((try res.cachePenalty(0)) == null);
    try t.expect(!try res.cachePenaltyHost(0, &host_pen));
}

test "expert stream: Cooler fixSpecMaps pins bf16_fused spec_pen in place only when bias is active and non-resident" {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.setEnabled(true);
    defer _ = mlx.engine.setEnabled(was);
    const s = mlx.engine.stream();

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try fixtures.writeTinyExpertCheckpoint(t.allocator, tmp.dir, 6, 32, 16);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    const geom: Geometry = .{ .layers = 1, .experts = 6, .hidden = 32, .intermediate = 16 };
    const per_expert = try plan_mod.expertBytes(2 * geom.intermediate, geom.hidden, geom.intermediate);
    const bias: f32 = 0.5;
    const saved_tol = plan_mod.shared().pick_tolerance;
    defer plan_mod.shared().pick_tolerance = saved_tol;
    plan_mod.shared().pick_tolerance = 0;

    // 1. Active bias + non-resident bf16_fused: fixSpecMaps pins spec_pen and subsequent cachePenalty updates in place.
    var eng = try Engine.initWithOptions(t.allocator, path, geom, 2 * per_expert, s, .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .bf16_fused,
        .cache_bias = bias,
    });
    defer eng.deinit();
    try eng.warmCache();
    try eng.fixSpecMaps();
    try t.expect(eng.layers[0].spec_fixed);
    try t.expect(eng.layers[0].spec_pen.ctx != null);
    try t.expect(eng.layers[0].spec_pen_idle.ctx != null);
    const pen1 = (try eng.cachePenalty(0)) orelse return error.TestUnexpectedResult;
    const pen_ctx = pen1.ctx;
    const pen_idle_ctx = eng.layers[0].spec_pen_idle.ctx;
    try t.expect(pen_ctx != pen_idle_ctx);
    try t.expectEqualSlices(f32, &.{ 0, -bias, -bias, -bias, -bias, -bias }, std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(try mlx.engine.hostWritable(pen1)))));

    var prep = try eng.prepareHost(0, &.{3});
    prep.deinit();
    eng.drainPendingReaders();
    const pen2 = blk: {
        mlx.engine.gatePool(.refuse);
        defer mlx.engine.gatePool(.open);
        break :blk (try eng.cachePenalty(0)) orelse return error.TestUnexpectedResult;
    };
    try t.expectEqual(pen_idle_ctx, pen2.ctx);
    try t.expectEqual(pen_ctx, eng.layers[0].spec_pen_idle.ctx);
    try t.expectEqualSlices(f32, &.{ 0, -bias, -bias, 0, -bias, -bias }, std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(try mlx.engine.hostWritable(pen2)))));

    // 2. bias == 0 on bf16_fused: fixSpecMaps leaves spec_fixed false and allocates no spec_pen.
    var exact = try Engine.initWithOptions(t.allocator, path, geom, 2 * per_expert, s, .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .bf16_fused,
        .cache_bias = 0,
    });
    defer exact.deinit();
    try exact.fixSpecMaps();
    try t.expect(!exact.layers[0].spec_fixed);
    try t.expect(exact.layers[0].spec_pen.ctx == null);

    // 3. Resident bf16_fused with bias > 0: fixSpecMaps leaves spec_fixed false and allocates no spec_pen.
    var res_geom = geom;
    res_geom.shape.all_bytes = 6 * per_expert;
    var res = try Engine.initWithOptions(t.allocator, path, res_geom, 6 * per_expert, s, .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .bf16_fused,
        .cache_bias = bias,
    });
    defer res.deinit();
    try t.expect(res.plan.resident);
    try res.fixSpecMaps();
    try t.expect(!res.layers[0].spec_fixed);
    try t.expect(res.layers[0].spec_pen.ctx == null);
}

test "expert stream isolates lent_total and Engine.hosted_ticks_total on dedicated cache lines" {
    const t = std.testing;
    const cl = std.atomic.cache_line;

    try t.expectEqual(@as(usize, 0), @intFromPtr(sut.lentTotal()) % cl);
    try t.expect(@alignOf(Engine) >= cl);
    const ticks_line = @offsetOf(Engine, "hosted_ticks_total") / cl;
    inline for (.{
        "allocator",
        "hosted_ns_forward",
        "hosted_overshoot_ns_forward",
        "hosted_ns_total",
        "fill_ns_total",
        "layers",
        "io_pool",
        "prefetcher",
        "prefill_task",
    }) |field_name| {
        try t.expect(ticks_line != @offsetOf(Engine, field_name) / cl);
    }
}

test "expert stream: loop visit_layers allotment promotes core layer to per-layer resident bypass with exact GPU slot map" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedTrellisFixtureWith(tmp.dir, 4);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const s = mlx.gpuStream();
    const geometry: Geometry = .{ .layers = 3, .experts = 8, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .trellis_n = 48 };
    const resident_bytes = blk: {
        var full = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .trellis_k4, .defer_resident_load = true });
        defer full.deinit();
        try t.expect(full.plan.resident);
        break :blk full.plan.cache_bytes;
    };
    const streamed_budget = (resident_bytes * 3) / 4;

    // 1. Non-loop (`visit_layers == null`): uniform split keeps both active layers partial and non-resident.
    {
        var non_loop = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
        defer non_loop.deinit();
        try t.expect(!non_loop.plan.resident);
        try t.expect(!non_loop.layerFitsAll(1));
        try t.expect(!non_loop.layerFitsAll(2));
        try non_loop.warmCache();
        try t.expect(!non_loop.layerResident(1));
        try t.expect(!non_loop.layerResident(2));
        try t.expect(!non_loop.allResident());
        try t.expectEqual(@as(u16, 2), non_loop.aliasPlan(1, null).layer_count);
    }

    // 2. Loop-3 schedule (layer 2 visited 3x, layer 1 visited 1x): sync and async warm both pin layer 2 on GPU.
    const visit_sched = [_]u16{ 1, 2, 2, 2 };
    for ([_]bool{ false, true }) |use_async| {
        const leaks0 = slabs_mod.shared().slab_release_timeouts.load(.monotonic);
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{
            .layout = .trellis_k4,
            .visit_layers = &visit_sched,
        });
        defer {
            eng.deinit();
            std.debug.assert(slabs_mod.shared().slab_release_timeouts.load(.monotonic) == leaks0);
        }
        try t.expect(!eng.plan.resident);
        try t.expect(!eng.layerFitsAll(1));
        try t.expect(eng.layerFitsAll(2));
        // Must NEVER report resident before warm loads all experts.
        try t.expect(!eng.layerResident(2));
        try t.expect(eng.residentRoute(2) == null);

        if (use_async) {
            try eng.startAsyncWarmCache();
            try eng.awaitAsyncWarmCache();
            try eng.warmCache();
        } else {
            try eng.warmCache();
        }

        // Layer 2 is 100% resident on GPU; layer 1 remains streamed.
        try t.expect(!eng.layerResident(1));
        try t.expect(eng.residentRoute(1) == null);
        try t.expect(eng.prefetchable(1));
        try t.expect((try eng.specGrouped(1)) != null);
        try t.expect(eng.layerResident(2));
        try t.expect(eng.residentRoute(2) != null);
        try t.expect(!eng.prefetchable(2));
        try t.expect((try eng.specGrouped(2)) == null);
        try t.expect(!eng.allResident());
        // Wide-arena tail aliasing must skip per-layer resident layer 2 so wide prefill never wipes it off GPU.
        const ap = eng.aliasPlan(1, null);
        try t.expectEqual(@as(u16, 1), ap.layer_count);
        try t.expectEqual(slabs_mod.layerSlabBytes(eng.layers[1].grouped.?), ap.total_bytes);

        // Verify GPU resident_map on layer 2 matches the exact verified pool slots (never assuming identity blindly).
        const rr = eng.residentRoute(2).?;
        const gl = eng.layers[2].grouped.?;
        const host_map = try mlx.hostResult(i32, rr.map, null);
        try t.expectEqual(@as(usize, geometry.experts), host_map.len);
        for (0..geometry.experts) |e| {
            const eid: u16 = @intCast(e);
            const g = gl.groups.groupOf(eid);
            const local = gl.caches[g].expert_to_slot[eid - gl.groups.base[g]];
            try t.expect(local >= 0);
            try t.expect(gl.caches[g].ready[@intCast(local)]);
            try t.expectEqual(@as(i32, @intCast(gl.slot_base[g])) + local, host_map[e]);
        }
    }
}

test "expert stream: non-loop profiled allotment includes padBytes and triggers per-layer resident GPU bypass" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedTrellisFixture(tmp.dir);
    try tmp.dir.writeFile(t.io, .{
        .sub_path = plan_mod.cache_profile_file,
        .data = "{\"version\":1,\"layers\":[[1000,1000,1000,1000,0],[10,1,0,0,0]]}",
    });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .trellis_n = 48 };
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    var full = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .trellis_k4, .defer_resident_load = true });
    const full_bytes = full.plan.cache_bytes;
    full.deinit();

    // 75% streamed budget with visit_layers = null (non-loop): skewed profile promotes layer 1 to 100% resident.
    const streamed_budget = full_bytes * 3 / 4;
    var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .trellis_k4 });
    defer eng.deinit();
    try t.expect(!eng.plan.resident);
    try t.expect(eng.layerFitsAll(1));
    try t.expect(!eng.layerFitsAll(2));
    try eng.warmCache();
    try t.expect(eng.layerResident(1));
    try t.expect(!eng.layerResident(2));
}

test "expert stream: tryConfirmSpecHit and prepareGrouped zero-miss route skip fill_marks and preserve exact LRU/stats" {
    const t = std.testing;
    const base_marks = fill_marks.liveCount();
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();
    const eng = &fx.eng;
    const layer = &eng.layers[1];
    const gl = layer.grouped.?;

    // Warm experts 1 (group 0) and 3 (group 1) and drain any pending readers.
    {
        var p = try eng.prepareHost(1, &.{ 1, 3 });
        p.deinit();
    }
    eng.drainPendingReaders();
    try t.expectEqual(@as(usize, 0), eng.pendingReaders());
    try t.expectEqual(base_marks, fill_marks.liveCount());

    // Build exact flat slot map matching `refreshGroupedSpecMap`.
    var map = [_]i32{ -1, -1, -1, -1 };
    const slot1: u16 = @intCast(gl.slot_base[0] + @as(u32, @intCast(gl.caches[0].expert_to_slot[1])));
    const slot3: u16 = @intCast(gl.slot_base[1] + @as(u32, @intCast(gl.caches[1].expert_to_slot[1])));
    map[1] = slot1;
    map[3] = slot3;

    // 1. Confirmed spec hit with duplicates: 0 heap allocations, 0 fill_marks, 0 pendingReaders, exact LRU & stats.
    const stats_before = layer.stats;
    const tick0_before = gl.caches[0].tick;
    const tick1_before = gl.caches[1].tick;
    const allocs_before = failing.alloc_index;
    failing.fail_index = failing.alloc_index;
    const confirmed = eng.tryConfirmSpecHit(1, &.{ 1, 3, 1 }, &map);
    failing.fail_index = std.math.maxInt(usize);
    try t.expect(confirmed);
    try t.expectEqual(allocs_before, failing.alloc_index);
    try t.expectEqual(base_marks, fill_marks.liveCount());
    try t.expectEqual(@as(usize, 0), eng.pendingReaders());
    try t.expectEqual(stats_before.hits + 2, layer.stats.hits);
    try t.expectEqual(stats_before.union_members + 2, layer.stats.union_members);
    try t.expectEqual(stats_before.groups + 1, layer.stats.groups);
    try t.expectEqual(tick0_before + 1, gl.caches[0].tick);
    try t.expectEqual(tick1_before + 1, gl.caches[1].tick);

    // 2. Stale map entry, miss, out-of-range, and borrowed layer all return false without mutating stats or ticks.
    const stats_mid = layer.stats;
    const t0_mid = gl.caches[0].tick;
    var stale_map = map;
    stale_map[1] = slot1 + 1;
    try t.expect(!eng.tryConfirmSpecHit(1, &.{ 1, 3 }, &stale_map));
    try t.expect(!eng.tryConfirmSpecHit(1, &.{ 0, 3 }, &map));
    try t.expect(!eng.tryConfirmSpecHit(1, &.{99}, &map));
    try t.expect(!eng.tryConfirmSpecHit(99, &.{1}, &map));
    try t.expectEqual(stats_mid.groups, layer.stats.groups);
    try t.expectEqual(t0_mid, gl.caches[0].tick);

    // 3. prepareGrouped 0-miss non-spec route skips beginSlabs/publishAndLease (0 pendingReaders, 0 fill_marks).
    {
        var hit = try eng.prepareHost(1, &.{ 1, 3 });
        defer hit.deinit();
        try t.expect(!hit.workspace);
        try t.expectEqualSlices(u16, &.{ slot1, slot3 }, hit.remapped);
        try t.expectEqual(base_marks, fill_marks.liveCount());
    }
    try t.expectEqual(@as(usize, 0), eng.pendingReaders());
    try t.expectEqual(base_marks, fill_marks.liveCount());

    // 4. Active `.filling` slab causes tryConfirmSpecHit to bail out (no stat/tick mutation) and
    //    0-miss prepareHost to return error.SlabFilling with zero extra CacheSnapshots.
    {
        const stats_pre = layer.stats;
        const tick_pre = gl.caches[0].tick;
        const snaps_pre = eng.cache_snapshots;
        const slab = layer.slabs[0].slab.?;
        _ = try slab.tryBeginFill();
        defer {
            _ = slab.publish() catch {};
            slab.retire() catch {};
        }
        try t.expect(!eng.tryConfirmSpecHit(1, &.{ 1, 3 }, &map));
        try t.expectEqual(stats_pre.groups, layer.stats.groups);
        try t.expectEqual(tick_pre, gl.caches[0].tick);
        try expectError(error.SlabFilling, eng.prepareHost(1, &.{ 1, 3 }));
        try t.expectEqual(snaps_pre, eng.cache_snapshots);
        try t.expectEqual(tick_pre, gl.caches[0].tick);
    }
    try t.expectEqual(base_marks, fill_marks.liveCount());

    // 5. Confirmed spec hit drains deferred reader leases left by an earlier miss (so slabs return to
    //    reclaimable and Prefetcher/tryBeginFill is never blocked by stale `.leased` leases) with 0 allocs.
    {
        var missed = try eng.prepareHost(1, &.{ 0, 2 });
        missed.deinit();
        try t.expect(eng.pendingReaders() > 0);
        try t.expect(layer.slabs[0].slab.?.stateOf() == .leased);
        var map02 = [_]i32{ -1, -1, -1, -1 };
        map02[0] = @intCast(gl.slot_base[0] + @as(u32, @intCast(gl.caches[0].expert_to_slot[0])));
        map02[2] = @intCast(gl.slot_base[1] + @as(u32, @intCast(gl.caches[1].expert_to_slot[0])));
        const allocs_pre = failing.alloc_index;
        failing.fail_index = failing.alloc_index;
        const ok = eng.tryConfirmSpecHit(1, &.{ 0, 2 }, &map02);
        failing.fail_index = std.math.maxInt(usize);
        try t.expect(ok);
        try t.expectEqual(allocs_pre, failing.alloc_index);
        try t.expectEqual(@as(usize, 0), eng.pendingReaders());
        try t.expect(layer.slabs[0].slab.?.stateOf() != .leased);
        try t.expectEqual(base_marks, fill_marks.liveCount());
    }

    // 6. Borrowed layer returns false from tryConfirmSpecHit.
    _ = try eng.borrowLayer(1);
    try t.expect(!eng.tryConfirmSpecHit(1, &.{ 1, 3 }, &map));
}

test "expert stream: DecodeOverlap keeps layer.slabs unmarked during async union pread, admits misses, and rolls back cleanly" {
    const t = std.testing;
    const base_marks = fill_marks.liveCount();
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    const layer = &eng.layers[1];
    const gl = layer.grouped.?;

    // Warm experts 0 (g0) and 2 (g1).
    {
        var p = try eng.prepareHost(1, &.{ 0, 2 });
        p.deinit();
    }
    eng.drainPendingReaders();
    try t.expectEqual(base_marks, fill_marks.liveCount());

    // All-hit, all-miss, and overflowing routes cleanly return null from beginDecodeOverlap.
    try t.expect((try eng.beginDecodeOverlap(1, &.{ 0, 2 })) == null);
    try t.expect((try eng.beginDecodeOverlap(1, &.{ 1, 3 })) == null);
    try t.expect((try eng.beginDecodeOverlap(1, &.{ 0, 1, 2 })) == null);

    // Partial hit+miss route with duplicate hits and misses {0 (HIT g0), 3 (MISS g1), 0 (HIT g0), 3 (MISS g1)}:
    {
        var ov = (try eng.beginDecodeOverlap(1, &.{ 0, 3, 0, 3 })).?;
        defer ov.deinit();

        // CRITICAL INVARIANT: grouped_union is marked filling, while layer.slabs has ZERO fill_marks (ReadsFillingSlab-safe!).
        const snap = fill_marks.snapshot();
        for (eng.grouped_union) |op| try t.expect(snap.meets(@intFromPtr(op.slab.?.bytes.ptr), op.slab.?.bytes.len));
        for (layer.slabs) |op| try t.expect(!snap.meets(@intFromPtr(op.slab.?.bytes.ptr), op.slab.?.bytes.len));

        // Both miss positions (1 and 3) use hit slot 0 in hitSlots() (never a victim slot!) and appear in missPositions().
        try t.expectEqualSlices(u32, &.{ 1, 3 }, ov.missPositions());
        try t.expectEqual(ov.hitSlots()[0], ov.hitSlots()[1]);
        try t.expectEqual(ov.hitSlots()[0], ov.hitSlots()[2]);
        try t.expectEqual(ov.hitSlots()[0], ov.hitSlots()[3]);

        var prepared = try eng.finishDecodeOverlap(&ov);
        defer prepared.deinit();
        try t.expect(prepared.workspace);
        try t.expectEqual(&gl.union_ragged, prepared.ragged.?);
        try t.expectEqual(prepared.remapped[0], prepared.remapped[2]);
        try t.expectEqual(prepared.remapped[1], prepared.remapped[3]);
        try t.expectEqual(base_marks, fill_marks.liveCount());

        // H2-1 invariant: BOTH `grouped_union` and `layer.slabs` stay reader-leased across `finishDecodeOverlap`
        // so `stqRoutedNoLora` fallback reads of `ov.cacheBank()` cannot race with a concurrent `Prefetcher` fill.
        for (eng.grouped_union) |op| try t.expectEqual(io_mod.SlabState.leased, op.slab.?.stateOf());
        for (layer.slabs) |op| try t.expectEqual(io_mod.SlabState.leased, op.slab.?.stateOf());
        try expectError(error.SlabLeased, layer.slabs[0].slab.?.tryBeginFill());

        // Verify missed expert 3 landed byte-exact in both grouped_union and admitted layer.slabs, and cache is ready.
        const g1_slot = gl.caches[1].expert_to_slot[1];
        try t.expect(g1_slot >= 0 and gl.caches[1].ready[@intCast(g1_slot)]);
        for (0..quant.component_count) |ci| {
            const sp = eng.store.spanAt(1, 3, ci);
            const want = fx.source_file[@intCast(sp.offset)..][0..@intCast(sp.len)];
            try t.expectEqualSlices(u8, want, gl.cacheRegion(&layer.slabs[ci], 1, ci, @intCast(g1_slot)));
        }
        // Verify HIT expert 0's down_svh (ci == 8) was copied to grouped_union for stqRoutedRedo's reduceFused.
        const svh_ci: usize = 6 + 2;
        const g0_slot = gl.caches[0].expert_to_slot[0];
        const u0_pos = prepared.remapped[0] - gl.union_base[0];
        try t.expectEqualSlices(
            u8,
            gl.cacheRegion(&layer.slabs[svh_ci], 0, svh_ci, @intCast(g0_slot)),
            gl.unionRegion(&eng.grouped_union[svh_ci], 0, svh_ci, u0_pos),
        );
    }
    // Even after `prepared.deinit()`, deferred GPU reader leases keep `layer.slabs` leased (blocking concurrent
    // `Prefetcher` fills on repeated loop visits) until the next router sync calls `drainPendingReaders()`.
    try t.expectEqual(@as(usize, 2 * quant.component_count), eng.pendingReaders());
    for (eng.grouped_union) |op| try t.expectEqual(io_mod.SlabState.leased, op.slab.?.stateOf());
    for (layer.slabs) |op| try t.expectEqual(io_mod.SlabState.leased, op.slab.?.stateOf());
    try expectError(error.SlabLeased, layer.slabs[0].slab.?.tryBeginFill());
    eng.drainPendingReaders();
    try t.expectEqual(@as(usize, 0), eng.pendingReaders());
    for (eng.grouped_union) |op| try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
    for (layer.slabs) |op| try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
    try t.expectEqual(base_marks, fill_marks.liveCount());

    // Filling slab in layer.slabs causes beginDecodeOverlap to return null cleanly without mutating caches.
    {
        const slab = layer.slabs[0].slab.?;
        _ = try slab.tryBeginFill();
        defer {
            _ = slab.publish() catch {};
            slab.retire() catch {};
        }
        try t.expect((try eng.beginDecodeOverlap(1, &.{ 0, 2 })) == null);
    }
    try t.expectEqual(base_marks, fill_marks.liveCount());

    // Leased or filling slab in grouped_union also causes beginDecodeOverlap to return null cleanly
    // (allowing applyScored to fall back to prepareHost on layer.slabs) instead of failing with SlabLeased.
    {
        const uslab = eng.grouped_union[0].slab.?;
        _ = try uslab.tryBeginFill();
        _ = try uslab.publish();
        const lease = try uslab.lease();
        defer {
            uslab.release(lease) catch {};
            uslab.retire() catch {};
        }
        try t.expect((try eng.beginDecodeOverlap(1, &.{ 0, 2 })) == null);
        // Non-overflowing prepareHost fallback on layer.slabs still succeeds while grouped_union is leased.
        var fb = try eng.prepareHost(1, &.{ 0, 2 });
        fb.deinit();
        eng.drainPendingReaders();
    }
    {
        // Re-warm {0, 3} so {0, 2} is a partial hit+miss again before testing grouped_union `.filling`.
        var p = try eng.prepareHost(1, &.{ 0, 3 });
        p.deinit();
        eng.drainPendingReaders();
        const uslab = eng.grouped_union[0].slab.?;
        _ = try uslab.tryBeginFill();
        defer {
            _ = uslab.publish() catch {};
            uslab.retire() catch {};
        }
        try t.expect((try eng.beginDecodeOverlap(1, &.{ 0, 2 })) == null);
    }
    try t.expectEqual(base_marks, fill_marks.liveCount());

    // Abort before finishDecodeOverlap: joins background task, clears all fill_marks, and restores GroupCache.
    var snap0 = try CacheSnapshot.take(t.allocator, &gl.caches[0]);
    defer snap0.deinit(t.allocator);
    var snap1 = try CacheSnapshot.take(t.allocator, &gl.caches[1]);
    defer snap1.deinit(t.allocator);
    {
        var ov = (try eng.beginDecodeOverlap(1, &.{ 0, 2 })).?;
        ov.deinit();
    }
    try expectCacheIs(&snap0, &gl.caches[0]);
    try expectCacheIs(&snap1, &gl.caches[1]);
    for (eng.grouped_union) |op| try t.expect(op.slab.?.stateOf() != .filling);
    for (layer.slabs) |op| try t.expect(op.slab.?.stateOf() != .filling);
    try t.expectEqual(base_marks, fill_marks.liveCount());

    // setVisitSchedule must refuse concurrent mutation while an async bulk load/warm task is active.
    var dummy_task: AsyncTask = undefined;
    dummy_task.kind = .warm_cache;
    eng.async_task = &dummy_task;
    defer eng.async_task = null;
    try expectError(error.AsyncLoadActive, eng.setVisitSchedule(&.{ 0, 1 }));
    eng.async_task = null;
    try eng.setVisitSchedule(&.{ 0, 1 });
    try eng.setVisitSchedule(null);
}

test "expert stream: the bounce bill covers the default serving pool and the prefetch pool" {
    const opts: Options = .{};
    try std.testing.expect((opts.io_workers + FILL_WORKERS) * opts.bounce_size <= plan_mod.BOUNCE_BYTES);
}

test "expert stream: CPU-only refill paths (probeReadRate, restoreLayer, releaseAliasLease, warmCache) release slab leases immediately" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;

    // 1. probeReadRate must leave zero pending deferred reader leases so Prefetcher never hits SlabLeased.
    _ = try eng.probeReadRate();
    try t.expectEqual(@as(usize, 0), eng.pendingReaders());
    for ([_]u16{ 1, 2 }) |li| {
        for (eng.layers[li].slabs) |op| {
            try t.expect(op.slab.?.stateOf() != .leased);
        }
    }

    // 2. Non-resident restoreLayer refills layer 1 via prepareHost and must leave zero pending leases.
    {
        var p = try eng.prepareHost(1, &.{ 0, 2 });
        p.deinitImmediate();
    }
    _ = try eng.borrowLayer(1);
    try eng.restoreLayer(1);
    try t.expectEqual(@as(usize, 0), eng.pendingReaders());
    for (eng.layers[1].slabs) |op| {
        try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
    }

    // 3. warmCache fallback loop (when bulk fill is unavailable) must leave zero pending leases.
    eng.layers[1].grouped.?.resetCaches();
    eng.layers[2].grouped.?.resetCaches();
    const saved_io = eng.io_pool;
    eng.io_pool = null;
    defer eng.io_pool = saved_io;
    try eng.warmCache();
    eng.io_pool = saved_io;
    try t.expectEqual(@as(usize, 0), eng.pendingReaders());
    for ([_]u16{ 1, 2 }) |li| {
        for (eng.layers[li].slabs) |op| {
            try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
        }
    }

    // 4. releaseAliasLease refills aliased layers and must leave zero pending leases.
    const plan = eng.aliasPlan(1, null);
    const tail_bytes = std.mem.alignForward(usize, @intCast(plan.total_bytes), io_mod.align_bytes);
    const tail_raw = try std.posix.mmap(
        null,
        tail_bytes,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(tail_raw);
    const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);
    try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));
    eng.layers[1].borrowed = true;
    eng.layers[1].saved = try t.allocator.dupe(u16, &.{ 0, 2 });
    eng.layers[1].grouped.?.resetCaches();
    try eng.releaseAliasLease();
    try t.expectEqual(@as(usize, 0), eng.pendingReaders());
    for (eng.layers[1].slabs) |op| {
        try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
    }
    try eng.unaliasToOwnedPools();
}

test "expert stream: resident ensureUnionFrom initializes union_ragged below borrow_from, expands downward, and guards prepareDry" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedTrellisFixture(tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];

    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .trellis_n = 48 };
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    // 1. Default borrow_from (maxInt(u16)) on a resident engine: borrowing layer 1 must build layer 1's union_ragged.
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .trellis_k4 });
        defer eng.deinit();
        try t.expect(eng.plan.resident);
        try t.expectEqual(std.math.maxInt(u16), eng.borrow_from);

        _ = try eng.borrowLayer(1);
        try t.expect(eng.layers[1].grouped.?.union_ragged.meta.ctx != null);
        {
            var prepared = try eng.prepareHost(1, &.{ 0, 2 });
            defer prepared.deinitImmediate();
            try t.expect(prepared.ragged != null);
            try t.expect(prepared.ragged.?.meta.ctx != null);
            try t.expect(prepared.ragged.?.count > 0);
        }
        try eng.restoreLayer(1);
    }

    // 2. Borrow layer 2 first (building union_ragged only for [2..)), check prepareDry(1, ..., true) refuses
    //    uninitialized union_ragged, then borrow layer 1 (expanding downward) and verify layer 1 works cleanly.
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .trellis_k4 });
        defer eng.deinit();
        eng.borrow_from = 2;

        _ = try eng.borrowLayer(2);
        try t.expect(eng.layers[2].grouped.?.union_ragged.meta.ctx != null);
        try t.expect(eng.layers[1].grouped.?.union_ragged.meta.ctx == null);
        try expectError(error.ExpertDryNoWorkspace, eng.prepareDry(1, &.{0}, true));
        try expectError(error.ExpertDryNoWorkspace, eng.prepareDrySplit(1, &.{0}));
        try t.expect((try eng.beginDecodeOverlap(1, &.{ 0, 1 })) == null);

        _ = try eng.borrowLayer(1);
        try t.expect(eng.layers[1].grouped.?.union_ragged.meta.ctx != null);
        var prepared = try eng.prepareHost(1, &.{0});
        defer prepared.deinitImmediate();
        try t.expect(prepared.ragged.?.meta.ctx != null);
        try t.expect(prepared.ragged.?.count > 0);
    }

    // 3. With live grouped_union slabs but null layer-local union_ragged (e.g., partial/deinited union bank),
    //    prepareDrySplit, overflow prepareHost, split prepareHostWide, and beginDecodeOverlap all refuse cleanly.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const eng = &fx.eng;
        eng.layers[1].grouped.?.union_ragged.deinit();
        try t.expect(eng.grouped_union.len == quant.component_count);
        try t.expect(eng.layers[1].grouped.?.union_ragged.meta.ctx == null);
        try expectError(error.ExpertDryNoWorkspace, eng.prepareDrySplit(1, &.{ 0, 1 }));
        try expectError(error.MissingExpertSlab, eng.prepareHost(1, &.{ 0, 1 }));
        try expectError(error.MissingExpertSlab, eng.prepareHostWide(1, &.{ 0, 1 }));
        try t.expect((try eng.beginDecodeOverlap(1, &.{ 1, 2 })) == null);
    }
}

test "expert stream: borrowLayer and restoreLayer refuse aliased layers with ExpertLayerAliased without corrupting state" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;

    const plan = eng.aliasPlan(1, null);
    const tail_bytes = std.mem.alignForward(usize, @intCast(plan.total_bytes), io_mod.align_bytes);
    const tail_raw = try std.posix.mmap(
        null,
        tail_bytes,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(tail_raw);
    const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

    try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));
    try t.expect(eng.layers[1].aliased);

    // borrowLayer refuses aliased layer and leaves slabs intact.
    try expectError(error.ExpertLayerAliased, eng.borrowLayer(1));
    try t.expect(eng.layers[1].aliased);
    try t.expect(!eng.layers[1].borrowed);
    try t.expectEqual(@as(usize, quant.component_count), eng.layers[1].slabs.len);

    // restoreLayer refuses aliased+borrowed layer without leaking slabs or clearing borrowed.
    eng.layers[1].borrowed = true;
    try expectError(error.ExpertLayerAliased, eng.restoreLayer(1));
    try t.expect(eng.layers[1].aliased);
    try t.expect(eng.layers[1].borrowed);
    try t.expectEqual(@as(usize, quant.component_count), eng.layers[1].slabs.len);
    eng.layers[1].borrowed = false;
    try eng.unaliasToOwnedPools();
}

test "expert stream: Prepared inline remapped pool (K <= 32), heap fallback (K > 32), and empty rate-group skip parity" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    const gl = eng.layers[1].grouped.?;

    // 1. Single rate group hit (group 1 is empty -> skipped with zero cache_snapshots / resolveInto work)
    //    uses inline pool slot (remapped_slot != null) and returns it cleanly on deinit.
    {
        var warm = try eng.prepareHost(1, &.{0});
        try t.expect(warm.remapped_slot != null);
        try t.expectEqual(@as(usize, 1), warm.remapped.len);
        const expected_slot: u16 = @intCast(gl.slot_base[0] + @as(u32, @intCast(gl.caches[0].expert_to_slot[0])));
        try t.expectEqual(expected_slot, warm.remapped[0]);
        warm.deinitImmediate();
        try t.expectEqual(std.math.maxInt(u32), eng.remapped_pool_free.load(.acquire));

        const snaps_before = eng.cache_snapshots;
        var hit = try eng.prepareHost(1, &.{ 0, 0 });
        try t.expect(hit.remapped_slot != null);
        try t.expectEqualSlices(u16, &.{ expected_slot, expected_slot }, hit.remapped);
        // Empty group 1 is skipped: only 1 active group can snapshot/touch cache (never 2).
        try t.expect(eng.cache_snapshots - snaps_before <= 1);
        hit.deinitImmediate();
        try t.expectEqual(std.math.maxInt(u32), eng.remapped_pool_free.load(.acquire));
    }

    // 2. K > 32 falls back cleanly to heap allocation (remapped_slot == null) with exact slot parity.
    {
        var wide_occ: [40]u16 = @splat(0);
        var p = try eng.prepareHost(1, &wide_occ);
        defer p.deinitImmediate();
        try t.expect(p.remapped_slot == null);
        try t.expectEqual(@as(usize, 40), p.remapped.len);
        const expected_slot: u16 = @intCast(gl.slot_base[0] + @as(u32, @intCast(gl.caches[0].expert_to_slot[0])));
        for (p.remapped) |slot| try t.expectEqual(expected_slot, slot);
    }
    try t.expectEqual(std.math.maxInt(u32), eng.remapped_pool_free.load(.acquire));
}

test "expert stream: Engine remapped_pool >32 simultaneous buffers (64 alive), scrambled reuse, and 8-thread lock-free stress" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;

    // 1. Hold 64 simultaneous remapped buffers (first 32 inline slots, next 32 heap fallback),
    //    write unique patterns to verify zero aliasing, free in scrambled order, re-acquire 16 inline slots, then release all.
    var bufs: [64]Engine.RemappedBuf = undefined;
    var slot_seen: u32 = 0;
    for (0..64) |i| {
        const len: usize = (i % 32) + 1;
        bufs[i] = try eng.allocRemapped(len);
        if (i < 32) {
            const sl = bufs[i].slot orelse return error.TestUnexpectedResult;
            const bit: u32 = @as(u32, 1) << @intCast(sl);
            try t.expect((slot_seen & bit) == 0);
            slot_seen |= bit;
        } else {
            try t.expect(bufs[i].slot == null);
        }
        @memset(bufs[i].slice, @intCast(0x1000 + i));
    }
    try t.expectEqual(@as(u32, 0), eng.remapped_pool_free.load(.acquire));
    // Verify no slot aliased any other buffer.
    for (0..64) |i| {
        for (bufs[i].slice) |v| try t.expectEqual(@as(u16, @intCast(0x1000 + i)), v);
    }
    // Free even indices first (releases 16 inline slots + 16 heap buffers).
    var idx: usize = 0;
    while (idx < 64) : (idx += 2) eng.releaseRemappedBuf(bufs[idx]);
    try t.expectEqual(@as(u32, 16), @popCount(eng.remapped_pool_free.load(.acquire)));
    // Re-allocate 16 buffers: all 16 must land in inline slots!
    var reused: [16]Engine.RemappedBuf = undefined;
    for (0..16) |i| {
        reused[i] = try eng.allocRemapped(8);
        try t.expect(reused[i].slot != null);
        @memset(reused[i].slice, @intCast(0x2000 + i));
    }
    try t.expectEqual(@as(u32, 0), eng.remapped_pool_free.load(.acquire));
    // Verify odd buffers still intact!
    idx = 1;
    while (idx < 64) : (idx += 2) {
        for (bufs[idx].slice) |v| try t.expectEqual(@as(u16, @intCast(0x1000 + idx)), v);
    }
    for (reused) |b| eng.releaseRemappedBuf(b);
    idx = 1;
    while (idx < 64) : (idx += 2) eng.releaseRemappedBuf(bufs[idx]);
    try t.expectEqual(std.math.maxInt(u32), eng.remapped_pool_free.load(.acquire));

    // 2. 8-thread concurrent lock-free allocRemapped / releaseRemappedBuf stress with atomic double-claim detector!
    // Note: pass page_allocator via thread-local heap fallback? Wait: eng.allocator is testing.allocator (which is thread-safe in Zig!).
    const Ctx = struct {
        eng: *Engine,
        claimed: std.atomic.Value(u32) = .init(0),
        collision: std.atomic.Value(bool) = .init(false),
        corrupted: std.atomic.Value(bool) = .init(false),
    };
    var ctx: Ctx = .{ .eng = eng };
    const worker = struct {
        fn run(c: *Ctx, tid: usize) void {
            var held: [6]?Engine.RemappedBuf = @splat(null);
            var rng: u64 = 0x123456789ABCDEF0 ^ (@as(u64, tid + 1) *% 0x9E3779B97F4A7C15);
            for (0..2000) |step| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                const pos = step % held.len;
                if (held[pos]) |old| {
                    // Check our sentinel stayed intact before releasing.
                    const want: u16 = @intCast(((tid & 0xF) << 12) | (pos & 0xF));
                    for (old.slice) |v| {
                        if (v != want) c.corrupted.store(true, .release);
                    }
                    if (old.slot) |sl| {
                        const bit: u32 = @as(u32, 1) << @intCast(sl);
                        _ = c.claimed.fetchAnd(~bit, .acq_rel);
                    }
                    c.eng.releaseRemappedBuf(old);
                    held[pos] = null;
                }
                const len: usize = @intCast((rng % 36) + 1); // exercises both <= 32 inline and > 32 heap fallback!
                const b = c.eng.allocRemapped(len) catch continue;
                if (b.slot) |sl| {
                    const bit: u32 = @as(u32, 1) << @intCast(sl);
                    const prev = c.claimed.fetchOr(bit, .acq_rel);
                    if ((prev & bit) != 0) c.collision.store(true, .release);
                }
                const want: u16 = @intCast(((tid & 0xF) << 12) | (pos & 0xF));
                @memset(b.slice, want);
                held[pos] = b;
            }
            for (held) |maybe| {
                if (maybe) |old| {
                    if (old.slot) |sl| {
                        const bit: u32 = @as(u32, 1) << @intCast(sl);
                        _ = c.claimed.fetchAnd(~bit, .acq_rel);
                    }
                    c.eng.releaseRemappedBuf(old);
                }
            }
        }
    }.run;

    var threads: [8]std.Thread = undefined;
    for (&threads, 0..) |*th, tid| th.* = try std.Thread.spawn(.{}, worker, .{ &ctx, tid });
    for (threads) |th| th.join();
    try t.expect(!ctx.collision.load(.acquire));
    try t.expect(!ctx.corrupted.load(.acquire));
    try t.expectEqual(@as(u32, 0), ctx.claimed.load(.acquire));
    try t.expectEqual(std.math.maxInt(u32), eng.remapped_pool_free.load(.acquire));
}

const Phase1Gate = struct {
    var entered: std.atomic.Value(bool) = .init(false);
    var release: std.atomic.Value(bool) = .init(false);
    var wait_done: std.atomic.Value(bool) = .init(false);

    fn reset() void {
        entered.store(false, .release);
        release.store(false, .release);
        wait_done.store(false, .release);
    }

    fn hook(_: *io_mod.FillPool, _: usize) void {
        entered.store(true, .release);
        while (!release.load(.acquire)) {
            const req: std.c.timespec = .{ .sec = 0, .nsec = 100_000 };
            _ = std.c.nanosleep(&req, null);
        }
    }

    fn waitEntered() !void {
        var ms: usize = 0;
        while (!entered.load(.acquire) and ms < 2000) : (ms += 1) {
            const req: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
            _ = std.c.nanosleep(&req, null);
        }
        try std.testing.expect(entered.load(.acquire));
    }

    fn waitIdle(pf: anytype) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var ms: usize = 0;
        while (ms < 2000) : (ms += 1) {
            pf.mu.lockUncancelable(io);
            const done = pf.reading_layer == -1 and pf.committing_layer == -1;
            pf.mu.unlock(io);
            if (done) break;
            const req: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
            _ = std.c.nanosleep(&req, null);
        }
    }

    fn releaseSoon() void {
        const req: std.c.timespec = .{ .sec = 0, .nsec = 5_000_000 };
        _ = std.c.nanosleep(&req, null);
        release.store(true, .release);
    }

    fn waiter(e: *Engine, layer: u16) void {
        e.prefetchWait(layer);
        wait_done.store(true, .release);
    }
};

test "expert stream prefetch: specGrouped holds Phase-1 without waiting and Spec HIT drops stale commit" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    try eng.startPrefetch(PrefetchCredit.unmetered);
    const pf = eng.prefetcher.?;
    const layer: u16 = 1;

    Phase1Gate.reset();
    pf.pool.job_hook = Phase1Gate.hook;
    defer {
        Phase1Gate.release.store(true, .release);
        pf.pool.job_hook = null;
        eng.prefetchQuiesce();
    }

    eng.prefetch(layer, &.{0}, &.{1.0}, 1, 1, 1);
    try Phase1Gate.waitEntered();

    const spec = (try eng.specGrouped(layer)).?;
    try t.expectEqual(@as(u64, 1), pf.claims_detached_encode.load(.acquire));
    try t.expectEqual(@as(u64, 0), pf.host_wait_ns.load(.acquire));
    try t.expect(eng.tryConfirmSpecHit(layer, &.{ 1, 3 }, spec.host));
    try t.expect(pf.claims_fast_hit.load(.acquire) >= 1);

    Phase1Gate.release.store(true, .release);
    eng.prefetchQuiesce();
    try t.expectEqual(@as(u64, 1), pf.jobs_stale_dropped.load(.acquire));
    try t.expectEqual(@as(u64, 0), pf.jobs_run.load(.acquire));
    const gl = eng.layers[layer].grouped.?;
    try t.expectEqual(@as(i32, -1), gl.caches[0].expert_to_slot[0]);
    try t.expect(gl.caches[0].expert_to_slot[1] >= 0);
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream prefetch: prepareHost joins matching active Phase-1 read" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    try eng.startPrefetch(PrefetchCredit.unmetered);
    const pf = eng.prefetcher.?;
    const layer: u16 = 1;

    Phase1Gate.reset();
    pf.pool.job_hook = Phase1Gate.hook;
    defer {
        Phase1Gate.release.store(true, .release);
        pf.pool.job_hook = null;
        eng.prefetchQuiesce();
    }

    eng.prefetch(layer, &.{0}, &.{1.0}, 1, 1, 1);
    try Phase1Gate.waitEntered();

    const releaser = try std.Thread.spawn(.{}, Phase1Gate.releaseSoon, .{});
    defer releaser.join();
    var prep = try eng.prepareHost(layer, &.{0});
    defer prep.deinit();
    try t.expect(pf.claims_hit_inflight.load(.acquire) >= 1);
    try t.expectEqual(@as(u64, 1), pf.jobs_run.load(.acquire));
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream prefetch: waitLayer blocks until held Phase-1 worker exits cleanly" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    try eng.startPrefetch(PrefetchCredit.unmetered);
    const pf = eng.prefetcher.?;
    const layer: u16 = 1;

    Phase1Gate.reset();
    pf.pool.job_hook = Phase1Gate.hook;
    defer {
        Phase1Gate.release.store(true, .release);
        pf.pool.job_hook = null;
        eng.prefetchQuiesce();
    }

    eng.prefetch(layer, &.{0}, &.{1.0}, 1, 1, 1);
    try Phase1Gate.waitEntered();

    _ = (try eng.specGrouped(layer)).?;
    const th = try std.Thread.spawn(.{}, Phase1Gate.waiter, .{ eng, layer });
    const sleep_10ms: std.c.timespec = .{ .sec = 0, .nsec = 10_000_000 };
    _ = std.c.nanosleep(&sleep_10ms, null);
    try t.expect(!Phase1Gate.wait_done.load(.acquire));

    Phase1Gate.release.store(true, .release);
    th.join();
    try t.expect(Phase1Gate.wait_done.load(.acquire));
    try t.expectEqual(@as(u64, 1), pf.jobs_stale_dropped.load(.acquire));
}

test "expert stream prefetch: parked encode-hold harvests on Spec MISS with zero SSD reads and pins current hits" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    try eng.startPrefetch(PrefetchCredit.unmetered);
    const pf = eng.prefetcher.?;
    const layer: u16 = 1;

    Phase1Gate.reset();
    pf.pool.job_hook = Phase1Gate.hook;
    defer {
        Phase1Gate.release.store(true, .release);
        pf.pool.job_hook = null;
        eng.prefetchQuiesce();
    }

    eng.prefetch(layer, &.{0}, &.{1.0}, 1, 1, 1);
    try Phase1Gate.waitEntered();

    const spec = (try eng.specGrouped(layer)).?;
    try t.expectEqual(@as(u64, 1), pf.claims_detached_encode.load(.acquire));
    try t.expectEqual(@as(u64, 0), pf.host_wait_ns.load(.acquire));

    Phase1Gate.release.store(true, .release);
    Phase1Gate.waitIdle(pf);
    const gl = eng.layers[layer].grouped.?;
    try t.expectEqual(@as(i32, -1), gl.caches[0].expert_to_slot[0]);
    try t.expect(gl.caches[0].expert_to_slot[1] >= 0);

    try t.expect(!eng.tryConfirmSpecHit(layer, &.{ 0, 3 }, spec.host));
    const fill_before = eng.fill_bytes_total;
    var prep = try eng.prepareHost(layer, &.{ 0, 3 });
    defer prep.deinit();
    try t.expectEqual(fill_before, eng.fill_bytes_total);
    try t.expectEqual(@as(u64, 1), pf.claims_parked_harvest.load(.acquire));
    try t.expectEqual(@as(u64, 1), pf.claims_hit_inflight.load(.acquire));
    try t.expectEqual(@as(u64, 1), pf.jobs_run.load(.acquire));
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // Harvesting parked expert 1 while routing {0, 1} must pin hit 0 and promote to union rather than evict 0.
    Phase1Gate.reset();
    eng.prefetch(layer, &.{1}, &.{1.0}, 1, 1, 1);
    try Phase1Gate.waitEntered();
    const spec2 = (try eng.specGrouped(layer)).?;
    Phase1Gate.release.store(true, .release);
    Phase1Gate.waitIdle(pf);
    try t.expect(!eng.tryConfirmSpecHit(layer, &.{ 0, 1 }, spec2.host));
    var prep2 = try eng.prepareHost(layer, &.{ 0, 1 });
    defer prep2.deinit();
    try t.expect(prep2.workspace);
    try t.expect(gl.caches[0].expert_to_slot[0] >= 0);
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream prefetch: two-phase staged prefetch supports non-contiguous strided source spans" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    const layer: u16 = 1;
    const expert: u16 = 0;
    const ci: usize = 0;

    const q = &eng.store.quantized.?;
    const idx = (@as(usize, layer) * q.geometry.experts + expert) * quant.component_count + ci;
    const orig = q.spans[idx];
    try t.expect(orig.len >= 2 and orig.len % 2 == 0);
    const half: usize = @intCast(orig.len / 2);
    const gap: usize = 4096;
    const pad_off: u64 = fx.source_file.len;
    const orig_bytes = fx.source_file[@intCast(orig.offset)..][0..@intCast(orig.len)];
    const padded = try t.allocator.alloc(u8, half + gap + half);
    defer t.allocator.free(padded);
    @memcpy(padded[0..half], orig_bytes[0..half]);
    @memset(padded[half .. half + gap], 0xDD);
    @memcpy(padded[half + gap ..], orig_bytes[half..]);
    {
        const wf = try fx.tmp.dir.openFile(t.io, "grouped.safetensors", .{ .mode = .read_write });
        defer wf.close(t.io);
        try wf.writePositionalAll(t.io, padded, pad_off);
    }
    q.spans[idx].offset = pad_off;
    q.spans[idx].strided = .{ .outer = 2, .piece = @intCast(half), .stride = @intCast(half + gap) };

    try eng.startPrefetch(PrefetchCredit.unmetered);
    const pf = eng.prefetcher.?;
    eng.prefetch(layer, &.{expert}, &.{1.0}, 1, 1, 1);
    eng.prefetchWait(layer);

    try t.expectEqual(@as(u64, 1), pf.jobs_run.load(.acquire));
    const gl = eng.layers[layer].grouped.?;
    try t.expect(gl.caches[0].expert_to_slot[0] >= 0);
    q.spans[idx] = orig;
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream prefetch: consumeLanded splits on-time landings into hits and waste per routed picks" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    try eng.startPrefetch(PrefetchCredit.unmetered);
    const pf = eng.prefetcher.?;
    const layer: u16 = 1;

    eng.beginForward();
    // Both 0 (group 0) and 2 (group 1) are uncached initially ({1, 3} sit ready); both admit on time.
    eng.prefetch(layer, &.{ 0, 2 }, &.{ 2.0, 1.0 }, 1, 2, 2);
    eng.prefetchWait(layer);
    try t.expectEqual(@as(u64, 1), pf.jobs_run.load(.acquire));

    // Route picks {0, 3}: 0 was prefetched and routed (hit), 2 was prefetched and unused (waste).
    var prep = try eng.prepareHost(layer, &.{ 0, 3 });
    prep.deinit();
    // A second claim on the same layer in the same forward must not double-count claims or landings.
    var prep2 = try eng.prepareHost(layer, &.{ 0, 3 });
    prep2.deinit();
    eng.finishForward(1);

    const bd = eng.breakdown();
    try t.expectEqual(@as(u64, 1), bd.pf_hit);
    try t.expectEqual(@as(u64, 1), bd.pf_wasted);
    try t.expectEqual(@as(u64, 0), bd.pf_late);
    try t.expectEqual(@as(u64, 1), pf.claims_total.load(.acquire));
    try t.expectEqual(@as(u64, 0), pf.claims_nowork.load(.acquire));
}

test "expert stream prefetch: commitStaged partial admit publishes only admitted ids and counts unadmitted reads as waste" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    try eng.startPrefetch(PrefetchCredit.unmetered);
    const pf = eng.prefetcher.?;
    const layer: u16 = 1;

    Phase1Gate.reset();
    pf.pool.job_hook = Phase1Gate.hook;
    defer {
        Phase1Gate.release.store(true, .release);
        pf.pool.job_hook = null;
        eng.prefetchQuiesce();
    }

    eng.beginForward();
    eng.prefetch(layer, &.{ 0, 2 }, &.{ 2.0, 1.0 }, 1, 2, 2);
    try Phase1Gate.waitEntered();

    // While Phase 1 reads {0, 2}, mark expert 0 already ready in group 0's cache without bumping layer_gen:
    // Phase 2 must admit only expert 2, publish only {2} into layer_landed_want, and count 0 as unadmitted waste.
    const gl = eng.layers[layer].grouped.?;
    {
        var res = try gl.caches[0].resolve(t.allocator, &.{0});
        defer res.deinit(t.allocator);
        markResolvedReady(&gl.caches[0], &res);
    }

    Phase1Gate.release.store(true, .release);
    eng.prefetchWait(layer);

    // Routing {0, 3} picks neither admitted landing ({2}): expert 0 must NOT be credited as a hit;
    // waste = 1 (unadmitted expert 0) + 1 (unused admitted expert 2) = 2.
    var prep = try eng.prepareHost(layer, &.{ 0, 3 });
    prep.deinit();
    eng.finishForward(1);

    const bd = eng.breakdown();
    try t.expectEqual(@as(u64, 0), bd.pf_hit);
    try t.expectEqual(@as(u64, 2), bd.pf_wasted);
    try t.expectEqual(@as(u64, 0), bd.pf_late);
}

test "expert stream prefetch: resetClaimed epoch guard drops stale landings across forward boundary" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    try eng.startPrefetch(PrefetchCredit.unmetered);
    const pf = eng.prefetcher.?;
    const layer: u16 = 1;

    Phase1Gate.reset();
    pf.pool.job_hook = Phase1Gate.hook;
    defer {
        Phase1Gate.release.store(true, .release);
        pf.pool.job_hook = null;
        eng.prefetchQuiesce();
    }

    eng.beginForward();
    eng.prefetch(layer, &.{0}, &.{1.0}, 1, 1, 1);
    try Phase1Gate.waitEntered();

    // Advance into a new forward while the previous forward's job is still in flight.
    eng.beginForward();
    Phase1Gate.release.store(true, .release);
    eng.prefetchWait(layer);

    try t.expectEqual(@as(u64, 0), pf.jobs_run.load(.acquire));
    try t.expectEqual(@as(u64, 1), pf.jobs_stale_dropped.load(.acquire));
    var prep = try eng.prepareHost(layer, &.{0});
    prep.deinit();
    eng.finishForward(1);

    const bd = eng.breakdown();
    try t.expectEqual(@as(u64, 0), bd.pf_hit);
    try t.expectEqual(@as(u64, 0), bd.pf_wasted);
    try t.expectEqual(@as(u64, 1), pf.claims_nowork.load(.acquire));
}

test "expert stream: finishForward rescales adaptive profile in place, warming gates it, and resetBiasAdaptive restores start" {
    const t = std.testing;
    const bias_auto_mod = @import("expert_stream/bias_auto.zig");
    const a = t.allocator;

    var layers = [_]@import("expert_stream/slabs.zig").LayerState{
        .{ .cache = GroupCache.empty(a) },
        .{ .cache = GroupCache.empty(a) },
    };
    const ratios = try a.dupe(f32, &.{ 0.5, 1.5 });
    defer a.free(ratios);
    const prof = try bias_auto_mod.scaleProfile(a, ratios, 0.70);
    defer a.free(prof);

    var eng: Engine = .{
        .allocator = a,
        .geometry = .{ .layers = 2, .experts = 8, .hidden = 64, .intermediate = 64 },
        .plan = .{ .resident = false, .cache_bytes = 1, .expert_bytes = 1, .slots_per_layer = 2, .workspace_bytes = 0, .bounce_bytes = 0, .layer_bytes = 0, .prefill_peak_bytes = 0 },
        .store = undefined,
        .layers = &layers,
        .s = .{ .ctx = null },
        .forward_clock = @import("expert_stream/metrics.zig").Clock.init(),
        .cache_bias = 0.70,
        .cache_bias_label = "auto",
        .cache_bias_per_layer = prof,
        .bias_auto_ratios = ratios,
        .bias_adaptive = bias_auto_mod.Adaptive.init(0.70),
    };

    // Synthetic warmup forwards never feed `bias_adaptive`, even when `warm_cache_only` is false.
    eng.setWarming(true);
    for (0..bias_auto_mod.Adaptive.adjust_every + 4) |_| {
        eng.beginForward();
        layers[0].stats.union_members = 10;
        layers[0].stats.hits = 5;
        eng.finishForward(1);
    }
    try t.expectEqual(@as(u64, 0), eng.bias_adaptive.?.forwards);
    try t.expectApproxEqAbs(@as(f32, 0.70), eng.cache_bias, 1e-6);
    eng.setWarming(false);

    // 64 real decode forwards under miss pressure raise `cache_bias` and rescale `cache_bias_per_layer` in place.
    const prof_ptr = eng.cache_bias_per_layer.?.ptr;
    for (0..bias_auto_mod.Adaptive.adjust_every) |_| {
        eng.beginForward();
        layers[0].stats.union_members = 10;
        layers[0].stats.hits = 5;
        eng.finishForward(1);
    }
    const want_up: f32 = 0.70 * bias_auto_mod.Adaptive.up_mult;
    try t.expectEqual(@as(u64, bias_auto_mod.Adaptive.adjust_every), eng.bias_adaptive.?.forwards);
    try t.expectEqual(prof_ptr, eng.cache_bias_per_layer.?.ptr);
    try t.expectApproxEqAbs(want_up, eng.bias_adaptive.?.target, 1e-6);
    try t.expectApproxEqAbs(want_up, eng.cache_bias, 1e-6);
    try t.expectApproxEqAbs(want_up * 0.5, eng.layerBias(0), 1e-6);
    try t.expectApproxEqAbs(want_up * 1.5, eng.layerBias(1), 1e-6);

    // `resetBiasAdaptive()` restores `target`, `cache_bias`, and `cache_bias_per_layer` back to `start`.
    eng.resetBiasAdaptive();
    try t.expectEqual(@as(u64, 0), eng.bias_adaptive.?.forwards);
    try t.expectApproxEqAbs(@as(f32, 0.70), eng.bias_adaptive.?.target, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.70), eng.cache_bias, 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.35), eng.layerBias(0), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.05), eng.layerBias(1), 1e-6);
}

test "real qwen expert store spans and source bytes are exact" {
    const t = std.testing;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try @import("test_models.zig").packPath(&path_buf, "Qwen/Qwen3.8-Flash-Next");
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
    try io_mod.readExact(store.fdAt(gate.file), direct[0..@intCast(gate.len)], gate.offset);
    try io_mod.readExact(store.fdAt(down.file), direct[@intCast(gate.len)..], down.offset);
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

test "expert stream drop mask follows wide prefill and decode logits dtype" {
    try mlx.requireGpu();
    const drop = @import("expert_drop.zig");
    var bits = [_][drop.words]u64{@splat(0)};
    bits[0][0] = 2;
    const set = drop.DropSet{ .allocator = std.testing.allocator, .n = 1, .first_layer = 0, .rows = &bits, .source = &.{} };
    var engine: Engine = undefined;
    engine.geometry = .{ .layers = 1, .experts = 2, .hidden = 2, .intermediate = 1, .drop = &set };
    engine.allocator = std.testing.allocator;
    engine.s = mlx.gpuStream();
    engine.drop_masks = &.{};
    defer {
        for (engine.drop_masks) |m| if (m.ctx != null) {
            _ = mlx.mlx_array_free(m);
        };
        engine.allocator.free(engine.drop_masks);
    }
    const f32_first = (try engine.dropMask(0, .float32)).?;
    const bf16_first = (try engine.dropMask(0, .bfloat16)).?;
    const f32_second = (try engine.dropMask(0, .float32)).?;
    const bf16_second = (try engine.dropMask(0, .bfloat16)).?;
    try std.testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(f32_first));
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(bf16_first));
    try std.testing.expectEqual(f32_first.ctx, f32_second.ctx);
    try std.testing.expectEqual(bf16_first.ctx, bf16_second.ctx);

    // Under an active D97 plan, cached slots hit and an uncached dtype reuses a cached mask without PlanEscape.
    const plan_api = @import("tensor/plan/plan_api.zig");
    const saved = plan_api.current().*;
    defer plan_api.current().* = saved;
    plan_api.current().* = .{ .mode = .wide };
    try std.testing.expectEqual(f32_first.ctx, (try engine.dropMask(0, .float32)).?.ctx);
    try std.testing.expect((try engine.dropMask(0, .float16)) != null);
}

test "fillStats: Engine.fillStats aggregates serving direct reads, prefetch direct and bounce reads, and bulk bytes" {
    const t = std.testing;
    const page: usize = io_mod.pageSize();
    const total_file_bytes: usize = 4 * page;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const payload = try t.allocator.alloc(u8, total_file_bytes);
    defer t.allocator.free(payload);
    for (payload, 0..) |*b, idx| b.* = @truncate((idx * 31) ^ 0x5a);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "experts.bin", .data = payload });

    const f = try tmp.dir.openFile(t.io, "experts.bin", .{});
    defer f.close(t.io);
    const fds = [_]std.c.fd_t{f.handle};

    const serving_pool = try io_mod.FillPool.create(t.allocator, .{ .workers = 1, .queue_capacity = 2 });
    defer serving_pool.destroy();
    const prefetch_pool = try io_mod.FillPool.create(t.allocator, .{ .workers = 1, .queue_capacity = 2, .priority = .prefetch });
    defer prefetch_pool.destroy();

    const dst_serving = try t.allocator.alignedAlloc(u8, .fromByteUnits(io_mod.align_bytes), page);
    defer t.allocator.free(dst_serving);
    const dst_pf_direct = try t.allocator.alignedAlloc(u8, .fromByteUnits(io_mod.align_bytes), page);
    defer t.allocator.free(dst_pf_direct);
    const bounce_len: usize = 1024;
    const dst_pf_bounce = try t.allocator.alloc(u8, bounce_len);
    defer t.allocator.free(dst_pf_bounce);

    // 1. Serving pool: 1 page-aligned direct read.
    {
        const spans = [_]io_mod.FillSpan{.{ .file = 0, .offset = 0, .len = page, .dst = dst_serving.ptr }};
        var plan = try io_mod.FillPlan.init(t.allocator, &spans, 1 << 20, 1, false);
        defer plan.deinit();
        try serving_pool.run(&fds, &plan);
    }
    // 2. Prefetch pool: 1 page-aligned direct read + 1 unaligned bounce read.
    {
        const spans = [_]io_mod.FillSpan{
            .{ .file = 0, .offset = page, .len = page, .dst = dst_pf_direct.ptr },
            .{ .file = 0, .offset = 2 * page + 128, .len = bounce_len, .dst = dst_pf_bounce.ptr },
        };
        var plan = try io_mod.FillPlan.init(t.allocator, &spans, 1 << 20, 1, false);
        defer plan.deinit();
        try prefetch_pool.run(&fds, &plan);
    }

    const a = serving_pool.stats();
    const b = prefetch_pool.stats();
    try t.expectEqualSlices(u8, payload[0..page], dst_serving);
    try t.expectEqualSlices(u8, payload[page .. 2 * page], dst_pf_direct);
    try t.expectEqualSlices(u8, payload[2 * page + 128 .. 2 * page + 128 + bounce_len], dst_pf_bounce);
    try t.expectEqual(@as(u64, 1), a.reads_issued);
    try t.expectEqual(@as(u64, 1), a.reads_direct);
    try t.expectEqual(@as(u64, 0), a.bytes_bounced);
    try t.expectEqual(@as(u64, 2), b.reads_issued);
    try t.expectEqual(@as(u64, 1), b.reads_direct);
    try t.expect(b.bytes_bounced >= bounce_len);

    var pf: sut.Prefetcher = undefined;
    pf.pool = prefetch_pool;
    var eng: Engine = undefined;
    eng.io_pool = serving_pool;
    eng.prefetcher = &pf;
    const bulk_bytes: u64 = 512;
    eng.bulk_bytes_read = bulk_bytes;

    const all = eng.fillStats();
    try t.expectEqual(a.bytes_read + b.bytes_read + bulk_bytes, all.bytes_read);
    try t.expectEqual(a.bytes_issued + b.bytes_issued + bulk_bytes, all.bytes_issued);
    try t.expectEqual(a.bytes_bounced + b.bytes_bounced, all.bytes_bounced);
    try t.expectEqual(a.bytes_reshuffled + b.bytes_reshuffled, all.bytes_reshuffled);
    try t.expectEqual(a.reads_issued + b.reads_issued, all.reads_issued);
    try t.expectEqual(a.reads_direct + b.reads_direct, all.reads_direct);
    try t.expectEqual(a.pread_ns + b.pread_ns, all.pread_ns);
    try t.expectEqual(@as(u64, 3), all.reads_issued);
    try t.expectEqual(@as(u64, 2), all.reads_direct);
    try t.expect(all.bytes_bounced >= bounce_len);
    try t.expectEqual(a.add(b).add(.{ .bytes_read = bulk_bytes, .bytes_issued = bulk_bytes }), all);
}

test "expert stream: BiasController mirror sync, legacy settings_api edits, reconfigureCacheBias, and SUSHI_BIAS_PROFILE lock" {
    const t = std.testing;
    const a = t.allocator;
    const bias_auto_mod = @import("expert_stream/bias_auto.zig");

    var layers = [_]slabs_mod.LayerState{
        .{ .cache = GroupCache.empty(a), .active = true },
        .{ .cache = GroupCache.empty(a), .active = true },
    };
    var eng: Engine = .{
        .allocator = a,
        .geometry = .{ .layers = 2, .experts = 4, .hidden = 64, .intermediate = 64 },
        .plan = .{ .resident = false, .cache_bytes = 1, .expert_bytes = 1, .slots_per_layer = 2, .workspace_bytes = 0, .bounce_bytes = 0, .layer_bytes = 0, .prefill_peak_bytes = 0 },
        .store = undefined,
        .layers = &layers,
        .s = .{ .ctx = null },
        .forward_clock = @import("expert_stream/metrics.zig").Clock.init(),
        .bias_ctrl = sut.BiasController.init(a, .{
            .layers = 2,
            .experts = 4,
            .score_kind = .positive_score_with_bias,
            .scale = sut.CacheBiasScale.unified,
            .target_delta = 0.0,
            .auto_calibrate = false,
            .adaptive = false,
            .load_env_profile = false,
            .use_disk_cache = false,
        }),
    };
    defer eng.bias_ctrl.deinit();

    // 1. Reconfigure syncs `bias_ctrl` -> legacy mirrors and enforces `[0.20, 1.20]` adaptive bounds.
    try eng.reconfigureCacheBias(.{
        .target_delta = 0.70,
        .label = "auto",
        .auto_calibrate = true,
        .adaptive = true,
        .use_disk_cache = false,
    });
    try t.expectApproxEqAbs(@as(f32, 0.70), eng.cache_bias, 1e-6);
    try t.expect(eng.bias_auto != null);
    try t.expect(eng.bias_adaptive != null);
    try t.expectEqual(@as(f32, 0.20), eng.bias_adaptive.?.floor);
    try t.expectEqual(@as(f32, 1.20), eng.bias_adaptive.?.ceiling);

    // 2. Simulate untouched legacy `settings_api.zig` directly freeing `bias_auto` and swapping in ratios/per_layer.
    eng.bias_auto.?.deinit();
    eng.bias_auto = null;
    eng.bias_auto_ratios = try a.dupe(f32, &.{ 0.5, 1.5 });
    eng.cache_bias_per_layer = try bias_auto_mod.scaleProfile(a, eng.bias_auto_ratios.?, 0.70);
    eng.cache_bias = 0.70;

    // 3. `reconfigureCacheBias` pulls mirrors into `bias_ctrl` (zero double-free), rescales in place, and
    //    `setBiasWarmup` mirrors `warming` cleanly.
    const pl_ptr = eng.cache_bias_per_layer.?.ptr;
    try eng.reconfigureCacheBias(.{
        .target_delta = 1.20,
        .label = "high",
        .auto_calibrate = true,
        .adaptive = false,
        .use_disk_cache = false,
    });
    try t.expectEqual(pl_ptr, eng.cache_bias_per_layer.?.ptr);
    try t.expect(eng.bias_adaptive == null);
    try t.expectApproxEqAbs(@as(f32, 0.60), eng.layerDelta(0), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.80), eng.layerDelta(1), 1e-6);
    eng.setBiasWarmup(true);
    try t.expect(eng.warming and eng.bias_ctrl.warming);
    eng.setBiasWarmup(false);
    try t.expect(!eng.warming and !eng.bias_ctrl.warming);

    // 4. Transactional OOM rollback on `reconfigureCacheBias` leaves live mirrors & controller untouched.
    try eng.reconfigureCacheBias(.{
        .target_delta = 0.50,
        .label = null,
        .auto_calibrate = false,
        .adaptive = false,
        .use_disk_cache = false,
    });
    try t.expect(eng.cache_bias_per_layer == null);
    var failing = t.FailingAllocator.init(a, .{ .fail_index = 0 });
    eng.bias_ctrl.allocator = failing.allocator();
    try expectError(error.OutOfMemory, eng.reconfigureCacheBias(.{
        .target_delta = 0.70,
        .label = "auto",
        .auto_calibrate = true,
        .adaptive = true,
        .use_disk_cache = false,
    }));
    eng.bias_ctrl.allocator = a;
    try t.expectApproxEqAbs(@as(f32, 0.50), eng.cache_bias, 1e-6);
    try t.expect(eng.cache_bias_per_layer == null);

    // 5. `SUSHI_BIAS_PROFILE` lock: `layerDelta` stays active even when `cache_bias == 0`, and live
    //    `reconfigureCacheBias` refuses with `error.EnvProfileLocked`.
    eng.cache_bias = 0.0;
    eng.cache_bias_per_layer = try a.dupe(f32, &.{ 0.45, 0.95 });
    eng.bias_ctrl.env_profile_locked = true;
    try t.expectApproxEqAbs(@as(f32, 0.45), eng.layerDelta(0), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.95), eng.layerDelta(1), 1e-6);
    try expectError(error.EnvProfileLocked, eng.reconfigureCacheBias(.{
        .target_delta = 0.70,
        .label = "medium",
        .auto_calibrate = true,
        .adaptive = false,
        .use_disk_cache = false,
    }));
    // Sync mirrors back into `bias_ctrl` so `defer eng.bias_ctrl.deinit()` frees the env profile cleanly.
    eng.setBiasWarmup(false);
}
