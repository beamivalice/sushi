//! Unit tests extracted from `hy4_model.zig` covering latent row stores, streamed STQ batching & scratch reuse,
//! prefetch ranking, `wideClass`, `rollbackFrom`, `openFrom`/`writeFixed` validation, and `pushRowsLmHeadNax`.
const std = @import("std");
const plan = @import("../tensor/plan/plan_api.zig");
const fixed_ring = plan.fixed_ring;
const mlx = @import("../mlx.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const expert_plan = @import("../expert_plan.zig");
const expert_stream = @import("../expert_stream.zig");
const expert_stream_fixtures = @import("../expert_stream_fixtures_test.zig");
const kv_quant = @import("../kv_quant.zig");
const fwd = @import("hy4_forward.zig");
const hy4_kv = @import("hy4_kv.zig");
const hy4_moe = @import("hy4_moe.zig");
const hy4_model = @import("hy4_model.zig");

const Arr = mlx.mlx_array;
const Model = hy4_model.Model;
const LayerState = hy4_kv.LayerState;
const Picks = hy4_kv.Picks;
const StreamScratch = hy4_moe.StreamScratch;

fn expectSame(o: *Ops, got: Arr, want: Arr) !void {
    const g = try o.contiguous(got);
    const w = try o.contiguous(want);
    try mlx.check(mlx.mlx_array_eval(g));
    try mlx.check(mlx.mlx_array_eval(w));
    const gv = (mlx.mlx_array_data_float32(g) orelse return error.HostRead)[0..mlx.mlx_array_size(g)];
    const wv = (mlx.mlx_array_data_float32(w) orelse return error.HostRead)[0..mlx.mlx_array_size(w)];
    try std.testing.expectEqualSlices(f32, wv, gv);
}

test "hy4 latent store: at the 8-bit width, rows appended in two chunks read back by range and by gather as one affine round trip" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const cpu = mlx.engine.stream();
    const scope = mlx.engine.enter(cpu);
    defer scope.end();
    var o: Ops = .{ .s = cpu };
    defer o.deinit();
    var vals: [10 * 128]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37) * @as(f32, @floatFromInt(1 + i % 7));
    const all = try o.own(mlx.mlx_array_new_data(&vals, &[_]c_int{ 10, 128 }, 2, .float32));
    const pe = try o.slice(all, 1, 0, 64);
    const kv: kv_quant.KVQuantConfig = .engine_default;
    var st: LayerState = .{};
    defer hy4_kv.freeLayer(&st);
    try hy4_kv.appendLatent(kv, &o, &st, try o.slice(all, 0, 0, 3), try o.slice(pe, 0, 0, 3));
    try hy4_kv.appendLatent(kv, &o, &st, try o.slice(all, 0, 3, 10), try o.slice(pe, 0, 3, 10));
    try std.testing.expectEqual(@as(usize, 10), st.rows.?.used);
    var whole = try kv_quant.quantizeAffine(cpu, try o.cast(all, .bfloat16), 64, 8);
    defer whole.deinit();
    const want = try o.cast(try o.own(try kv_quant.dequantizeAffine(cpu, whole.q, whole.scales, whole.biases, 64, 8)), .float32);
    var keys = hy4_kv.sparseKeys(kv, &st);
    try expectSame(&o, try hy4_kv.latentRange(kv, &o, &keys, 2, 9), try o.slice(want, 0, 2, 9));
    const idx_v = [_]u32{ 9, 0, 4, 4, 7 };
    const idx = try o.own(mlx.mlx_array_new_data(&idx_v, &[_]c_int{5}, 1, .uint32));
    try expectSame(&o, try hy4_kv.latentAt(kv, &o, &keys, idx), try o.take(want, idx, 0));
    try expectSame(&o, try o.cast(try o.slice(keys.k_pe.?, 0, 0, 10), .float32), try o.cast(try o.cast(pe, .bfloat16), .float32));
}

test "hy4 expert groups: a chunk's picks through a cache of fewer slots than its experts group every expert once, so its groups are its experts over the slots" {
    const a = std.testing.allocator;
    const picks = try a.alloc(u32, 4096 * 16);
    defer a.free(picks);
    for (picks, 0..) |*p, i| p.* = @intCast(i % 16);
    for ([_]struct { slots: u16, groups: u32 }{ .{ .slots = 1, .groups = 16 }, .{ .slots = 3, .groups = 6 }, .{ .slots = 16, .groups = 1 } }) |c| {
        const groups = try hy4_moe.expertGroups(a, picks, c.slots);
        defer a.free(groups);
        try std.testing.expectEqual(c.groups, hy4_moe.groupCount(groups));
        // The picks of an expert are one group's, however far apart they fall.
        for (picks, groups) |p, g| try std.testing.expectEqual(@as(u32, p / c.slots), g);
    }
}

test "hy4 streamed STQ expert batches respect each rate group's pool capacity on multi-rate and narrow-pool layers" {
    const a = std.testing.allocator;
    var scratch: StreamScratch = .{};
    defer scratch.deinit(a);
    // Multi-rate-group layer: 3 rate groups with distinct pool sizes [2, 3, 1] (total 6 = slots_per_layer).
    var pools: expert_stream.Engine.LayerPools = .{};
    pools.groups.count = 3;
    pools.groups.base[0..3].* = .{ 0, 4, 12 };
    pools.groups.experts[0..3].* = .{ 4, 8, 4 };
    pools.slots[0..3].* = .{ 2, 3, 1 };

    // 1. Wide multi-rate pick list (all 16 experts with repeats): no batch may exceed any group's gl.slots[g],
    // every pick of the same expert lands in the same batch, and groupCount(groups) <= max_groups.
    const wide_picks = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 5, 12, 15 };
    const wide = try hy4_moe.planStqBatches(a, &scratch, pools, &wide_picks);
    const n_wide = hy4_moe.groupCount(wide.groups);
    try std.testing.expect(n_wide >= 4);
    try std.testing.expect(n_wide <= wide.max_groups);
    try std.testing.expectEqual(@as(u32, 4), wide.max_groups);
    var gi: u32 = 0;
    while (gi < n_wide) : (gi += 1) {
        var seen = std.AutoHashMap(u32, void).init(a);
        defer seen.deinit();
        var per_group = [_]u32{ 0, 0, 0 };
        for (wide_picks, wide.groups) |p, gv| {
            if (gv != gi) continue;
            const res = try seen.getOrPut(p);
            if (!res.found_existing) per_group[pools.groupOf(@intCast(p))] += 1;
        }
        for (0..3) |g| try std.testing.expect(per_group[g] <= pools.slotsOf(g));
    }
    // Every pick of an expert lands in one batch.
    for (wide_picks, wide.groups, 0..) |p, gv, i| {
        for (wide_picks[i + 1 ..], wide.groups[i + 1 ..]) |q, qv| {
            if (p == q) try std.testing.expectEqual(gv, qv);
        }
    }

    // 2. Decode-width pick list (4 picks <= slots_per_layer = 6, but all in group 0 whose pool holds only 2 slots):
    // must NOT take max_groups == 1 fast path, and each batch must hold <= 2 experts from group 0.
    const decode_picks = [_]u32{ 0, 1, 2, 3 };
    const dec = try hy4_moe.planStqBatches(a, &scratch, pools, &decode_picks);
    try std.testing.expect(dec.max_groups > 1);
    try std.testing.expectEqual(@as(u32, 2), hy4_moe.groupCount(dec.groups));

    // 3. Single-group fast path (`max_groups == 1`) holds when every group fits: e.g. 1 pick <= min_g(slots[g]) = 1,
    // or a layer where a smaller group is fully cached (`keptOf(0) == slots[0]`) and larger groups hold `picks.len`.
    const one_pick = [_]u32{12};
    const one = try hy4_moe.planStqBatches(a, &scratch, pools, &one_pick);
    try std.testing.expectEqual(@as(u32, 1), one.max_groups);
    try std.testing.expectEqual(@as(u32, 1), hy4_moe.groupCount(one.groups));

    var resident_small: expert_stream.Engine.LayerPools = .{};
    resident_small.groups.count = 2;
    resident_small.groups.base[0..2].* = .{ 0, 2 };
    resident_small.groups.experts[0..2].* = .{ 2, 12 };
    resident_small.slots[0..2].* = .{ 2, 6 };
    const four_picks = [_]u32{ 0, 1, 2, 5 };
    const fit_one = try hy4_moe.planStqBatches(a, &scratch, resident_small, &four_picks);
    try std.testing.expectEqual(@as(u32, 1), fit_one.max_groups);
    try std.testing.expectEqual(@as(u32, 1), hy4_moe.groupCount(fit_one.groups));

    // 4. Cold layer under profiledAllot / page-padded single-group pool where gl.slots[0] < slots_per_layer:
    var cold: expert_stream.Engine.LayerPools = .{};
    cold.groups.count = 1;
    cold.groups.base[0] = 0;
    cold.groups.experts[0] = 16;
    cold.slots[0] = 3;
    const six_picks = [_]u32{ 0, 1, 2, 3, 4, 5 };
    const cold_plan = try hy4_moe.planStqBatches(a, &scratch, cold, &six_picks);
    try std.testing.expectEqual(@as(u32, 2), cold_plan.max_groups);
    try std.testing.expectEqual(@as(u32, 2), hy4_moe.groupCount(cold_plan.groups));
}

test "hy4 caller scratch: planStqBatches and StreamScratch steady-state calls make 0 allocations and match reference grouping" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const a = failing.allocator();
    var scratch: StreamScratch = .{};
    defer scratch.deinit(a);
    var pools: expert_stream.Engine.LayerPools = .{};
    pools.groups.count = 3;
    pools.groups.base[0..3].* = .{ 0, 4, 12 };
    pools.groups.experts[0..3].* = .{ 4, 8, 4 };
    pools.slots[0..3].* = .{ 2, 3, 1 };

    const picks1 = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 5, 12, 15 };
    const want1 = [_]u32{ 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 2, 2, 0, 1, 2, 3, 0, 0, 0, 3 };
    const first = try hy4_moe.planStqBatches(a, &scratch, pools, &picks1);
    _ = try StreamScratch.ensure(u16, &scratch.occurrences, a, picks1.len);
    _ = try StreamScratch.ensure(u32, &scratch.slots, a, picks1.len);
    _ = try StreamScratch.ensure(u32, &scratch.row_ids, a, 4);
    _ = try StreamScratch.ensure(f32, &scratch.mask_v, a, picks1.len);
    try std.testing.expectEqual(@as(u32, 4), first.max_groups);
    try std.testing.expectEqualSlices(u32, &want1, first.groups);

    const picks2 = [_]u32{ 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 10, 3, 0 };
    const want2 = [_]u32{ 0, 1, 2, 3, 0, 0, 0, 1, 1, 1, 2, 2, 0, 0, 1, 1, 0, 0, 0, 1 };
    const groups_ptr_before = scratch.groups.items.ptr;
    const seen_ptr_before = scratch.seen.items.ptr;
    const occ_ptr_before = scratch.occurrences.items.ptr;
    const slots_ptr_before = scratch.slots.items.ptr;
    const allocs_before = failing.alloc_index;
    const resizes_before = failing.resize_index;
    const second = try hy4_moe.planStqBatches(a, &scratch, pools, &picks2);
    const occ = try StreamScratch.ensure(u16, &scratch.occurrences, a, picks2.len);
    const slots = try StreamScratch.ensure(u32, &scratch.slots, a, picks2.len);
    const row_ids = try StreamScratch.ensure(u32, &scratch.row_ids, a, 4);
    const mask_v = try StreamScratch.ensure(f32, &scratch.mask_v, a, picks2.len);
    const alloc_delta = failing.alloc_index - allocs_before;
    const resize_delta = failing.resize_index - resizes_before;

    try std.testing.expectEqual(@as(usize, picks2.len), occ.len);
    try std.testing.expectEqual(@as(usize, picks2.len), slots.len);
    try std.testing.expectEqual(@as(usize, 4), row_ids.len);
    try std.testing.expectEqual(@as(usize, picks2.len), mask_v.len);
    try std.testing.expectEqual(groups_ptr_before, scratch.groups.items.ptr);
    try std.testing.expectEqual(seen_ptr_before, scratch.seen.items.ptr);
    try std.testing.expectEqual(occ_ptr_before, occ.ptr);
    try std.testing.expectEqual(slots_ptr_before, slots.ptr);
    try std.testing.expectEqual(@as(u32, 4), second.max_groups);
    try std.testing.expectEqualSlices(u32, &want2, second.groups);
    try std.testing.expectEqual(@as(usize, 0), alloc_delta);
    try std.testing.expectEqual(@as(usize, 0), resize_delta);
}

test "hy4 caller scratch: cachePenalty with cache_bias == 0 makes 0 allocations" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const cpu = mlx.engine.stream();
    const scope = mlx.engine.enter(cpu);
    defer scope.end();
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var scratch: StreamScratch = .{};
    defer scratch.deinit(failing.allocator());
    var o: Ops = .{ .s = cpu };
    defer o.deinit();
    const w = mlx.mlx_array_new_data(&[_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 }, &[_]c_int{ 4, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(w);
    var eng: expert_stream.Engine = undefined;
    eng.allocator = failing.allocator();
    eng.layers = &.{};
    eng.cache_bias = 0;

    const allocs_before = failing.alloc_index;
    const pen = try hy4_moe.cachePenalty(failing.allocator(), &scratch, &o, &eng, 0, .{ .weight = w, .bias = w });
    const alloc_delta = failing.alloc_index - allocs_before;
    try std.testing.expect(pen == null);
    try std.testing.expectEqual(@as(usize, 0), alloc_delta);
}

test "hy4 caller scratch: cachePenalty with cache_bias > 0 reuses StreamScratch.penalty with 0 steady-state allocations" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const cpu = mlx.engine.stream();
    const scope = mlx.engine.enter(cpu);
    defer scope.end();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pack = try expert_stream_fixtures.writeTinyQuantCheckpoint(std.testing.allocator, tmp.dir, 0x51ab, 4, 64, 64, 32, .{ 4, 8, 4 });
    defer pack.deinit();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(std.testing.io, &path_buf)];
    const geom: expert_plan.Geometry = .{ .layers = 1, .experts = 4, .hidden = 64, .intermediate = 64 };
    const per_expert = try expert_plan.expertBytesFor(std.testing.allocator, path, geom, .quantized_split);

    const saved_tol = expert_plan.pick_tolerance;
    defer expert_plan.pick_tolerance = saved_tol;
    expert_plan.pick_tolerance = 0;

    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const bias: f32 = 0.75;
    var eng = try expert_stream.Engine.initWithOptions(failing.allocator(), path, geom, 2 * per_expert, cpu, .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .quantized_split,
        .cache_bias = bias,
    });
    defer eng.deinit();
    try eng.warmCache();

    var scratch: StreamScratch = .{};
    defer scratch.deinit(failing.allocator());
    var o: Ops = .{ .s = cpu };
    defer o.deinit();
    const w = mlx.mlx_array_new_data(&[_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 }, &[_]c_int{ 4, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(w);

    // Call 1 warms StreamScratch.penalty and Engine.layers[0].spec_host.
    const pen1 = (try hy4_moe.cachePenalty(failing.allocator(), &scratch, &o, &eng, 0, .{ .weight = w, .bias = w })) orelse return error.TestUnexpectedResult;
    try mlx.check(mlx.mlx_array_eval(pen1));
    const got1 = (mlx.mlx_array_data_float32(pen1) orelse return error.HostRead)[0..4];
    try std.testing.expectEqualSlices(f32, &.{ 0, -bias, -bias, -bias }, got1);

    // Load expert 2 into the remaining slot so call 2 writes updated penalty values into the reused buffer.
    var prep = try eng.prepareHost(0, &.{2});
    prep.deinit();
    eng.drainPendingReaders();

    const ptr_before = scratch.penalty.items.ptr;
    const cap_before = scratch.penalty.capacity;
    const allocs_before = failing.alloc_index;
    const resizes_before = failing.resize_index;
    const pen2 = (try hy4_moe.cachePenalty(failing.allocator(), &scratch, &o, &eng, 0, .{ .weight = w, .bias = w })) orelse return error.TestUnexpectedResult;
    const alloc_delta = failing.alloc_index - allocs_before;
    const resize_delta = failing.resize_index - resizes_before;

    try std.testing.expectEqual(@as(usize, 0), alloc_delta);
    try std.testing.expectEqual(@as(usize, 0), resize_delta);
    try std.testing.expectEqual(ptr_before, scratch.penalty.items.ptr);
    try std.testing.expectEqual(cap_before, scratch.penalty.capacity);
    try mlx.check(mlx.mlx_array_eval(pen2));
    // First penalty array keeps its initial copy (no aliasing with StreamScratch.penalty).
    try std.testing.expectEqualSlices(f32, &.{ 0, -bias, -bias, -bias }, got1);
    const got2 = (mlx.mlx_array_data_float32(pen2) orelse return error.HostRead)[0..4];
    try std.testing.expectEqualSlices(f32, &.{ 0, -bias, 0, -bias }, got2);
}

test "hy4 prefetch ranking: NaN logits leave no uninitialized candidate or score in the unfilled tail" {
    const nan = std.math.nan(f32);
    const logits = [_]f32{ nan, 1.0, nan, nan };
    const bias = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    // Poison output buffers as uninitialized stack memory would look (valid expert ID + NaN score).
    var out = [_]u16{ 2, 3, 0 };
    var best = [_]f32{ nan, nan, nan };
    hy4_moe.rankHy4Picks(&logits, &bias, null, &out, &best);
    try std.testing.expectEqual(@as(u16, 1), out[0]);
    try std.testing.expect(std.math.isFinite(best[0]));
    // Unfilled slots must hold sentinel expert IDs (skipped as out-of-range by rankedWanted) and -inf scores.
    try std.testing.expectEqual(std.math.maxInt(u16), out[1]);
    try std.testing.expectEqual(std.math.maxInt(u16), out[2]);
    try std.testing.expectEqual(-std.math.inf(f32), best[1]);
    try std.testing.expectEqual(-std.math.inf(f32), best[2]);
}

test "hy4 streamed prefill split: async overlap declines when dropped while keep_acc_live stays active in dry and live (N392-04)" {
    try std.testing.expect(hy4_moe.prefillSplitAsync(true, 512, true, false, false, false));
    try std.testing.expect(!hy4_moe.prefillSplitAsync(true, 512, true, false, true, false));
    try std.testing.expect(!hy4_moe.prefillSplitAsync(true, 512, true, false, false, true));
    try std.testing.expect(!hy4_moe.prefillSplitAsync(true, 511, true, false, false, false));
    try std.testing.expect(!hy4_moe.prefillSplitAsync(true, 512, true, true, false, false));
    try std.testing.expect(!hy4_moe.prefillSplitAsync(false, 512, true, false, false, false));
    try std.testing.expect(!hy4_moe.prefillSplitAsync(true, 512, false, false, false, false));

    // N392-04: cross-layer `last_moe_acc` retention mirrors live `prefillSplitAsync(..., dry=false, ...)`
    // so dry planning measures the exact live cross-layer overlap.
    for ([_]bool{ false, true }) |use_split| {
        for ([_]c_int{ 511, 512, 4096 }) |rows| {
            for ([_]bool{ false, true }) |on_engine| {
                for ([_]bool{ false, true }) |has_drop| {
                    for ([_]bool{ false, true }) |warm_cache_only| {
                        const keep = hy4_moe.prefillSplitKeepAccLive(use_split, rows, on_engine, has_drop, warm_cache_only);
                        try std.testing.expectEqual(keep, hy4_moe.prefillSplitAsync(use_split, rows, on_engine, false, has_drop, warm_cache_only));
                        try std.testing.expect(!hy4_moe.prefillSplitAsync(use_split, rows, on_engine, true, has_drop, warm_cache_only));
                    }
                }
            }
        }
    }
}

test "hy4 model: wideClass ignores inactive layers beyond config.layers and rollbackFrom drops stale last_picks" {
    var m: Model = undefined;
    m.config = .{};
    m.config.layers = 2;
    m.config.window = 8;
    m.config.indexer = .{ .heads = 2, .head_dim = 64, .group = 2, .group_topk = 2 };
    m.span_rows = 64;
    m.layers[0].indexer = null;
    m.layers[1].indexer = null;
    m.layers[2].indexer = null;
    const h_clean = m.wideClass(4, 2, Model.Readout.last);
    // Setting an unused layer slot past `config.layers` to non-null must not affect `wideClass`.
    m.layers[2].indexer = std.mem.zeroes(fwd.Indexer);
    try std.testing.expectEqual(h_clean, m.wideClass(4, 2, Model.Readout.last));

    // Verify `rollbackFrom` clears stale DFly2 `last_picks` on rollback.
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const cpu = mlx.engine.stream();
    const scope = mlx.engine.enter(cpu);
    defer scope.end();
    m.s = cpu;
    m.gpa = std.testing.allocator;
    m.bound = null;
    m.own = .{ .gpa = std.testing.allocator };
    defer m.own.deinit();
    m.own.pos = 2;
    try m.own.history.appendSlice(std.testing.allocator, &.{ 1, 2 });
    const dummy = [_]u32{ 0, 1 };
    m.own.last_picks[0] = .{
        .rows = mlx.mlx_array_new_data(&dummy, &[_]c_int{ 1, 2 }, 2, .uint32),
        .keep = mlx.mlx_array_new_data(&[_]bool{ true, true }, &[_]c_int{ 1, 2 }, 2, .bool_),
    };
    const empty_arrays = [_][hy4_kv.point_arrays]?Arr{ @splat(null), @splat(null) };
    try m.rollbackFrom(.{ .pos = 1, .arrays = &empty_arrays, .hidden = null }, 1);
    try std.testing.expectEqual(@as(usize, 1), m.own.pos);
    try std.testing.expectEqual(@as(?Picks, null), m.own.last_picks[0]);
}

test "hy4 writeFixed and openFrom reject null, rank-mismatched, rank>4, and out-of-bounds shapes" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const cpu = mlx.engine.stream();
    const scope = mlx.engine.enter(cpu);
    defer scope.end();
    var buf: ?Arr = null;
    defer if (buf) |b| {
        _ = mlx.mlx_array_free(b);
    };

    // Null array must be refused before any MLX dtype/shape access.
    try std.testing.expectError(error.TensorShape, fixed_ring.writeFixed(&buf, .{ .ctx = null }, &.{ 2, 4 }, cpu));

    // Rank > 4 must be refused rather than slicing past `start: [4]c_int`.
    const v5_data = [_]f32{1.0};
    const v5 = mlx.mlx_array_new_data(&v5_data, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, .float32);
    defer _ = mlx.mlx_array_free(v5);
    try std.testing.expectError(error.TensorShape, fixed_ring.writeFixed(&buf, v5, &.{ 1, 1, 1, 1, 1 }, cpu));

    // Rank mismatch (`sh.len != full.len`) and extent overflow (`d > f`) must be refused.
    const v2_data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const v2 = mlx.mlx_array_new_data(&v2_data, &[_]c_int{ 3, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(v2);
    try std.testing.expectError(error.TensorShape, fixed_ring.writeFixed(&buf, v2, &.{ 3, 2, 1 }, cpu));
    try std.testing.expectError(error.TensorShape, fixed_ring.writeFixed(&buf, v2, &.{ 2, 2 }, cpu));
    try std.testing.expectError(error.TensorShape, fixed_ring.writeFixed(&buf, v2, &.{ -1, 2 }, cpu));

    // Zero-size tensor allocates/matches the fixed buffer cleanly without issuing a zero-extent write.
    var z = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z);
    try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ 0, 2 }, 2, .float32, cpu));
    try fixed_ring.writeFixed(&buf, z, &.{ 3, 2 }, cpu);
    try std.testing.expect(buf != null);

    // `openFrom` and `openBlockFrom` reject null, rank-1, rank-3, and oversized open groups cleanly.
    var cfg: @import("hy4_config.zig").Config = .{};
    cfg.indexer = .{ .heads = 2, .head_dim = 64, .group = 4, .group_topk = 2 };
    var st: LayerState = .{};
    defer hy4_kv.freeLayer(&st);

    const v1_data = [_]f32{ 1, 2, 3, 4 };
    const v1 = mlx.mlx_array_new_data(&v1_data, &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(v1);
    const v3 = mlx.mlx_array_new_data(&v1_data, &[_]c_int{ 1, 2, 2 }, 3, .float32);
    defer _ = mlx.mlx_array_free(v3);
    const v_over = mlx.mlx_array_new_data(&[_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 }, &[_]c_int{ 4, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(v_over);

    try std.testing.expectError(error.Hy4PointMismatch, hy4_kv.openFrom(cfg, cpu, &st, .{ .ctx = null }));
    try std.testing.expectError(error.Hy4PointMismatch, hy4_kv.openFrom(cfg, cpu, &st, v1));
    try std.testing.expectError(error.Hy4PointMismatch, hy4_kv.openFrom(cfg, cpu, &st, v3));
    try std.testing.expectError(error.Hy4PointMismatch, hy4_kv.openFrom(cfg, cpu, &st, v_over));
    try std.testing.expectError(error.Hy4PointMismatch, hy4_kv.openBlockFrom(cpu, &st, .{ .ctx = null }, 1));
    try std.testing.expectError(error.Hy4PointMismatch, hy4_kv.openBlockFrom(cpu, &st, v1, 1));
    try std.testing.expectError(error.Hy4PointMismatch, hy4_kv.openBlockFrom(cpu, &st, v2, 4));

    // Zero-row open group allocates/matches `st.open_buf` and leaves `st.open == null`.
    try hy4_kv.openFrom(cfg, cpu, &st, v2);
    try std.testing.expect(st.open != null);
    try hy4_kv.openFrom(cfg, cpu, &st, z);
    try std.testing.expect(st.open_buf != null);
    try std.testing.expect(st.open == null);
}

test "hy4 model: pushRowsLmHeadNax scopes rows_lm_head_nax override and restores prior state" {
    var m: Model = undefined;
    m.rows_lm_head_nax = null;
    try std.testing.expectEqual(@as(?bool, null), m.rows_lm_head_nax);
    {
        const p1 = m.pushRowsLmHeadNax(true);
        defer p1.end();
        try std.testing.expectEqual(@as(?bool, true), m.rows_lm_head_nax);
        {
            const p2 = m.pushRowsLmHeadNax(false);
            defer p2.end();
            try std.testing.expectEqual(@as(?bool, false), m.rows_lm_head_nax);
        }
        try std.testing.expectEqual(@as(?bool, true), m.rows_lm_head_nax);
    }
    try std.testing.expectEqual(@as(?bool, null), m.rows_lm_head_nax);
}

test "hy4 engram: initEngram wires headroom-gated BF16 RowCache, tryReadCached hits with zero SSD reads, and freeEngram leaks nothing" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const engram_mod = @import("../engram.zig");
    const hy4_config = @import("hy4_config.zig");
    const hy4_weights = @import("hy4_weights.zig");
    const model_weights = @import("../model_weights.zig");
    const status_mod = @import("../status.zig");

    // Tiny synthetic 1-module BF16 Engram shard on disk: 1 head, 2-gram, head_dim=8, prime=29 rows.
    const rows: u64 = 29;
    const head_dim: u32 = 8;
    const layer: u32 = 1;
    const tbl_name = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    {
        const data_bytes: usize = @intCast(rows * head_dim * 2);
        const hdr = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ tbl_name, rows, head_dim, data_bytes });
        defer a.free(hdr);
        const raw = try a.alloc(u8, 8 + hdr.len + data_bytes);
        defer a.free(raw);
        std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
        @memcpy(raw[8 .. 8 + hdr.len], hdr);
        for (0..rows * head_dim) |idx| {
            std.mem.writeInt(u16, raw[8 + hdr.len + idx * 2 ..][0..2], @truncate(0x3F80 +% idx *% 7), .little);
        }
        try tmp.dir.writeFile(io, .{ .sub_path = "engram-model-00001.safetensors", .data = raw });
    }
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const dir = path_buf[0..dir_len];

    // Minimal weights map (no Engram table tensor -> forces disk openBf16).
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const cpu = mlx.engine.stream();
    const scope = mlx.engine.enter(cpu);
    defer scope.end();
    var w = model_weights.Weights.init(a);
    defer w.deinit();
    var lookup_vals: [16]i32 = undefined;
    for (&lookup_vals, 0..) |*v, i| v.* = @intCast(i);
    try w.map.put(try a.dupe(u8, "model.layers.1.engram_layer.lookup_table"), mlx.mlx_array_new_data(&lookup_vals, &[_]c_int{16}, 1, .int32));
    const dummy_f32 = [_]f32{1.0};
    for ([_][]const u8{
        "model.layers.1.engram_layer.lookup_per_head_norms.0.weight",
        "model.layers.1.engram_layer.key_projs.0.weight",
        "model.layers.1.engram_layer.key_projs.0.bias",
        "model.layers.1.engram_layer.norm_key.0.weight",
        "model.layers.1.engram_layer.norm_query.0.weight",
        "model.layers.1.engram_layer.unified_per_hc_scales.0",
        "model.layers.1.engram_layer.value_proj.weight",
        "model.layers.1.engram_layer.value_proj.bias",
        "model.layers.1.engram_layer.unified_pre_gamma",
    }) |k| {
        try w.map.put(try a.dupe(u8, k), mlx.mlx_array_new_data(&dummy_f32, &[_]c_int{1}, 1, .float32));
    }

    var cfg: hy4_config.Config = .{ .layers = 2, .hc_mult = 1 };
    cfg.engram = .{
        .n = 1,
        .seed = 0,
        .max_ngram = 2,
        .heads = 1,
        .head_dim = head_dim,
        .vocab_size = 24,
        .pad_id = 0,
    };
    cfg.engram.layers[0] = layer;
    cfg.engram.hash_ids[0] = layer + 1;
    cfg.engram.rows[0] = rows;

    const saved_mem = status_mod.total_mem_override;
    defer status_mod.total_mem_override = saved_mem;

    // 1. Normal Mac headroom (64 GiB): RowCache is created, billed identically, and serves repeat lookups with 0 SSD reads.
    {
        status_mod.total_mem_override = 64 << 30;
        var layers: [hy4_config.max_layers]hy4_weights.Layer = undefined;
        var hash: ?engram_mod.Hash = null;
        var token_map: []u32 = &.{};
        var engram_store: []hy4_weights.EngramW = &.{};
        var engram_pool: ?*engram_mod.ReadPool = null;
        defer hy4_weights.freeEngram(a, &engram_pool, &token_map, &engram_store);

        try hy4_weights.initEngram(.{
            .gpa = a,
            .config = cfg,
            .layers = &layers,
            .hash = &hash,
            .token_map = &token_map,
            .engram_store = &engram_store,
            .engram_pool = &engram_pool,
        }, &w, dir);

        const d = &(engram_store[0].disk orelse return error.TestExpectedDiskTable);
        const cache = d.cache orelse return error.TestExpectedRowCache;
        try std.testing.expectEqual(
            hy4_config.engramCacheBytesForRam(cfg.engram, 64 << 30),
            engram_mod.RowCache.bytesFor(cache.keys.len, d.w_row, d.sdim),
        );
        try std.testing.expectEqual(
            engram_mod.RowCache.bytesFor(cache.keys.len, d.w_row, d.sdim),
            @sizeOf(engram_mod.RowCache) + cache.keys.len * 4 + cache.ages.len * 4 + cache.w.len + cache.s.len + cache.filter.len * 8,
        );

        var reads = std.atomic.Value(u64).init(0);
        d.rows_read = &reads;
        const query = [_]u32{ 0, 5, 13, 28, 5 };
        // Cold cache: tryReadCached returns null, read pulls 4 unique rows from shard and populates cache.
        try std.testing.expect((try d.tryReadCached(a, &query)) == null);
        const first = try d.read(a, &query);
        defer first.deinit(a);
        try std.testing.expectEqual(@as(u64, 4), reads.load(.monotonic));
        // Warm cache: tryReadCached hits 100% with 0 additional shard reads and bit-exact payload.
        const second = (try d.tryReadCached(a, &query)) orelse return error.TestExpectedCacheHit;
        defer second.deinit(a);
        try std.testing.expectEqual(@as(u64, 4), reads.load(.monotonic));
        try std.testing.expectEqualSlices(u8, first.w, second.w);
        try std.testing.expectEqual(@as(usize, 0), second.s.len);
        // BF16 RowCache omits `s` allocation completely (`s.len == 0`).
        try std.testing.expectEqual(@as(usize, 0), cache.s.len);
    }

    // 1b. Scan-resistant 2-hit doorkeeper on an 8-row (1-set) Hy4 BF16 RowCache protects hot rows from 1-hit scans.
    {
        status_mod.total_mem_override = 64 << 30;
        var layers: [hy4_config.max_layers]hy4_weights.Layer = undefined;
        var hash: ?engram_mod.Hash = null;
        var token_map: []u32 = &.{};
        var engram_store: []hy4_weights.EngramW = &.{};
        var engram_pool: ?*engram_mod.ReadPool = null;
        defer hy4_weights.freeEngram(a, &engram_pool, &token_map, &engram_store);

        try hy4_weights.initEngram(.{
            .gpa = a,
            .config = cfg,
            .layers = &layers,
            .hash = &hash,
            .token_map = &token_map,
            .engram_store = &engram_store,
            .engram_pool = &engram_pool,
            .engram_cache_rows = engram_mod.RowCache.WAYS,
        }, &w, dir);

        const d = &(engram_store[0].disk orelse return error.TestExpectedDiskTable);
        const cache = d.cache orelse return error.TestExpectedRowCache;
        const hot = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        const warm_hot = try d.read(a, &hot);
        defer warm_hot.deinit(a);
        try std.testing.expect(cache.hasAll(&hot));
        // 1-hit scan of cold rows 8..28 must not evict hot rows on first sighting.
        const cold = [_]u32{ 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 };
        const scan = try d.read(a, &cold);
        defer scan.deinit(a);
        try std.testing.expect(cache.admit_rejects >= 10);
        var hot_kept: usize = 0;
        for (hot) |id| {
            if (cache.hasAll(&.{id})) hot_kept += 1;
        }
        try std.testing.expect(hot_kept >= 7);
    }

    // 2. Tight RAM headroom (32 GiB < 48 GiB): RowCache stays null and freeEngram cleans up cleanly.
    {
        status_mod.total_mem_override = 32 << 30;
        var layers: [hy4_config.max_layers]hy4_weights.Layer = undefined;
        var hash: ?engram_mod.Hash = null;
        var token_map: []u32 = &.{};
        var engram_store: []hy4_weights.EngramW = &.{};
        var engram_pool: ?*engram_mod.ReadPool = null;
        defer hy4_weights.freeEngram(a, &engram_pool, &token_map, &engram_store);

        try hy4_weights.initEngram(.{
            .gpa = a,
            .config = cfg,
            .layers = &layers,
            .hash = &hash,
            .token_map = &token_map,
            .engram_store = &engram_store,
            .engram_pool = &engram_pool,
        }, &w, dir);

        const d = &(engram_store[0].disk orelse return error.TestExpectedDiskTable);
        try std.testing.expect(d.cache == null);
    }
}
