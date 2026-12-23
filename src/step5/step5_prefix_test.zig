//! Step-5-Preview prefix cache, live restore points, SSD write-through & incremental restore,
//! multi-turn rollback across `region_block_size = 8`, seat eviction, `Request.truncate` atomicity,
//! `restorePoint` validation, and `step5_sched.initRequest` KV width tests.
const std = @import("std");
const testing = std.testing;
const mlx = @import("../tensor.zig");
const test_support = @import("../test_support.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const core = @import("../tensor/core.zig");
const kv_quant = @import("../kv_quant.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const ssm_cache = @import("../ssm_cache.zig");
const pc = @import("../prefix_cache_client.zig");
const launch_state = @import("../runtime_state.zig");
const KVCache = @import("../kv_cache.zig").KVCache;
const step5_config = @import("step5_config.zig");
const step5_model = @import("step5_model.zig");
const step5_prefix = @import("step5_prefix.zig");
const step5_bill = @import("step5_bill.zig");
const step5_sched = @import("step5_sched.zig");
const step5_held = @import("step5_held.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = mlx.mlx_array;

const Tiny = struct {
    pack: model_weights.Weights,
    config: step5_config.Config,
    cpu: mlx.mlx_stream,

    fn open() !Tiny {
        try mlx.requireGpu();
        const dir = std.mem.span(std.c.getenv("STEP5_BF16_TINY") orelse return error.SkipZigTest);
        const a = testing.allocator;
        var t: Tiny = .{
            .pack = model_weights.Weights.init(a),
            .config = undefined,
            .cpu = mlx.engine.stream(),
        };
        errdefer _ = mlx.mlx_stream_free(t.cpu);
        errdefer t.pack.deinit();
        const path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
        defer a.free(path);
        const es = mlx.engine.stream();
        const was = mlx.engine.enabled;
        const was_own = mlx.engine.ownWeights();
        mlx.engine.enabled = true;
        mlx.engine.setOwnWeights(true);
        defer {
            mlx.engine.setOwnWeights(was_own);
            mlx.engine.enabled = was;
        }
        const sc = mlx.engine.enter(es);
        defer sc.end();
        try model_weights.loadSafetensorsFile(a, &t.pack, path.ptr, es, true);
        const io = std.Io.Threaded.global_single_threaded.io();
        var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
        defer d.close(io);
        const text = try d.readFileAlloc(io, "config.json", a, .limited(1 << 20));
        defer a.free(text);
        t.config = try step5_config.parseText(text);
        return t;
    }

    fn close(t: *Tiny) void {
        t.pack.deinit();
        _ = mlx.mlx_stream_free(t.cpu);
    }
};

fn closedAsks(comptime f: anytype, args: anytype) !u64 {
    try core.closePool(.census);
    defer core.closePool(.open) catch {};
    const before = core.stats().closed_asks;
    try @call(.auto, f, args);
    return core.stats().closed_asks - before;
}

fn logitsOf(o: *Ops, m: *step5_model.Model, ids: []const u32) ![]f32 {
    const l = try o.own(try m.forwardReadout(ids, .last));
    const c = try o.contiguous(try o.cast(l, .float32));
    try mlx.check(mlx.mlx_array_eval(c));
    const p = mlx.mlx_array_data_float32(c) orelse return error.HostRead;
    return testing.allocator.dupe(f32, p[0..mlx.mlx_array_size(c)]);
}

fn stateBytes(o: *Ops, m: *step5_model.Model, out: *std.ArrayList(u8)) !void {
    const a = testing.allocator;
    const rows = try a.alloc([step5_model.point_arrays]?Arr, m.config.num_hidden_layers);
    defer a.free(rows);
    try m.capturePoint(rows);
    defer step5_model.Model.freeArrays(rows);
    for (rows) |row| for (row) |maybe| if (maybe) |x| {
        const c = try o.contiguous(x);
        try mlx.check(mlx.mlx_array_eval(c));
        const n = mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c);
        const p: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(c) orelse return error.HostRead);
        try out.appendSlice(a, p[0..n]);
    };
}

fn fillPrompt(c: *const step5_config.Config, buf: []u32, seed: usize) void {
    for (buf, 0..) |*d, i| {
        var v: u32 = @intCast(((i + seed * 37) * 131 + 7) % c.vocab_size);
        if (c.vision_config != null and v == c.image_token_id) v = (v + 1) % c.vocab_size;
        d.* = v;
    }
}

fn diskCache(io: std.Io, base: []const u8, c: *const step5_config.Config, span: u32, kv_bits: u64) !pc.HotPrefixCache {
    var hc = pc.HotPrefixCache.initWithMem(testing.allocator, 0, 0);
    errdefer hc.deinit();
    hc.ssd_first = true;
    hc.hybrid = true;
    hc.cp_thin = .min_span_recency;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "step5-prefix-test", 0, 128);
    hc.disk.?.ssd_first = true;
    hc.disk.?.cp_thin = .min_span_recency;
    hc.disk.?.ssm_max_per_entry = kv_disk_cache.SSM_DISK_MAX_PER_ENTRY;
    hc.disk.?.armTestSpace(256 << 30, 1 << 40);
    hc.disk.?.enableBackgroundWriter();
    hc.disk.?.points_hold_state = true;
    try step5_prefix.setRowSpan(testing.allocator, c, &hc.disk.?, span, kv_bits);
    hc.arrays_on = mlx.engine.stream();
    hc.disk.?.arrays_on = hc.arrays_on;
    return hc;
}

fn expectF32Close(a_vals: []const f32, b_vals: []const f32, tol: f32) !void {
    try testing.expectEqual(a_vals.len, b_vals.len);
    for (a_vals, b_vals) |x, y| {
        try testing.expect(@abs(x - y) <= tol);
    }
}

test "step5 prefix: multi-turn rollback across region_block_size=8 matches cold prefill with zero closed-pool asks (STEP5_BF16_TINY)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    var tiny = try Tiny.open();
    defer tiny.close();
    const was = mlx.engine.enabled;
    defer test_support.restoreEngine(was);
    mlx.engine.enabled = true;
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var m = try step5_model.Model.initWith(testing.allocator, tiny.config, &tiny.pack, es, .{});
    defer m.deinit();

    var ids: [32]u32 = undefined;
    fillPrompt(&tiny.config, &ids, 1);

    for ([_]kv_quant.KVQuantConfig{ .dense, .engine_default }) |kv| {
        m.own.kv = kv;
        m.reset();
        try m.reserveFor(64);

        var o: Ops = .{ .s = es };
        defer o.deinit();

        // Cold reference at pos 11 (1 complete region + 3 pending) and continuing 11..12, 12..19 (matching rollback chunking).
        _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..11], .none));
        var cold11: std.ArrayList(u8) = .empty;
        defer cold11.deinit(testing.allocator);
        try stateBytes(&o, m, &cold11);
        const cold_lg11 = try logitsOf(&o, m, ids[11..12]);
        defer testing.allocator.free(cold_lg11);
        _ = mlx.mlx_array_free(try m.forwardReadout(ids[12..19], .none));
        const cold_lg19 = try logitsOf(&o, m, ids[19..20]);
        defer testing.allocator.free(cold_lg19);

        // Live multi-turn run: 0..11 (point p11), 11..21 (crosses region boundary 16, point p21), 21..26 (crosses 24).
        m.reset();
        try m.reserveFor(64);
        var hc = pc.HotPrefixCache.init(testing.allocator, 0);
        defer hc.deinit();

        _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..11], .none));
        try m.keepLivePoint();
        step5_prefix.publishLive(&hc, m, ids[0..11], false, .{});

        _ = mlx.mlx_array_free(try m.forwardReadout(ids[11..21], .none));
        try m.keepLivePoint();
        step5_prefix.publishLive(&hc, m, ids[0..21], false, .{});

        _ = mlx.mlx_array_free(try m.forwardReadout(ids[21..26], .none));
        try m.keepLivePoint();
        step5_prefix.publishLive(&hc, m, ids[0..26], false, .{});

        // Next turn diverges at token 11: must roll back across TWO region boundaries (26 -> 11) with 0 closed-pool asks.
        var prompt_t2: [24]u32 = undefined;
        @memcpy(prompt_t2[0..19], ids[0..19]);
        prompt_t2[11] = (ids[11] + 5) % tiny.config.vocab_size;
        for (19..24) |i| prompt_t2[i] = ids[i];

        var target = try KVCache.initWithConfig(testing.allocator, m.config.num_hidden_layers, kv);
        defer target.deinit();
        var moe_off: usize = 0;
        var res: ?pc.LookupResult = null;
        const Roll = struct {
            fn go(h: *pc.HotPrefixCache, mdl: *step5_model.Model, tc: *KVCache, mo: *usize, s: mlx.mlx_stream, p: []const u32, out: *?pc.LookupResult) !void {
                out.* = step5_prefix.rollbackLive(h, mdl, tc, mo, s, p, false, .{}, null);
            }
        };
        const asks = try closedAsks(Roll.go, .{ &hc, m, &target, &moe_off, es, prompt_t2[0..15], &res });
        try testing.expectEqual(@as(u64, 0), asks);
        try testing.expect(res != null);
        try testing.expectEqual(@as(usize, 11), res.?.matched);
        try testing.expectEqual(@as(usize, 11), m.own.pos);

        // Rolled-back state at 11 must match cold prefill bit-for-bit, and continuing through region boundary 16 must match cold.
        var rb11: std.ArrayList(u8) = .empty;
        defer rb11.deinit(testing.allocator);
        try stateBytes(&o, m, &rb11);
        try testing.expectEqualSlices(u8, cold11.items, rb11.items);

        const rb_lg11 = try logitsOf(&o, m, ids[11..12]);
        defer testing.allocator.free(rb_lg11);
        try expectF32Close(cold_lg11, rb_lg11, 1e-4);

        _ = mlx.mlx_array_free(try m.forwardReadout(ids[12..19], .none));
        const rb_lg19 = try logitsOf(&o, m, ids[19..20]);
        defer testing.allocator.free(rb_lg19);
        try expectF32Close(cold_lg19, rb_lg19, 1e-4);
    }
}

test "step5 prefix: SSD write-through, restoreDisk, and stepped planDiskRestore match cold state and logits (STEP5_BF16_TINY)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    var tiny = try Tiny.open();
    defer tiny.close();
    const was = mlx.engine.enabled;
    defer test_support.restoreEngine(was);
    mlx.engine.enabled = true;
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const base = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var m = try step5_model.Model.initWith(testing.allocator, tiny.config, &tiny.pack, es, .{});
    defer m.deinit();
    m.own.kv = .engine_default;

    var ids: [620]u32 = undefined;
    fillPrompt(&tiny.config, &ids, 2);

    // Cold reference at pos 587 (587 = 73*8 + 3: exercises both grown summaries and ragged pending tail!)
    // using the same chunk split (0..512, 512..587) as the write-through run so BF16 GEMM reduction matches bit-for-bit.
    const tip: usize = 587;
    m.reset();
    try m.reserveFor(640);
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..512], .none));
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[512..tip], .none));
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var cold_state: std.ArrayList(u8) = .empty;
    defer cold_state.deinit(testing.allocator);
    try stateBytes(&o, m, &cold_state);
    const cold_lg = try logitsOf(&o, m, ids[tip .. tip + 1]);
    defer testing.allocator.free(cold_lg);

    // Write-through at 512 (on row_span=256 grid) + live flush at 587.
    var hc = try diskCache(testing.io, base, &tiny.config, 256, 8);
    defer hc.deinit();
    const d = &hc.disk.?;

    m.reset();
    try m.reserveFor(640);
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..512], .none));
    {
        var kv = try KVCache.initWithConfig(testing.allocator, m.config.num_hidden_layers, .engine_default);
        defer kv.deinit();
        kv.step = 512;
        var cps: [1]ssm_cache.SSMCheckpoint = .{try step5_prefix.captureKept(testing.allocator, m, 512)};
        defer cps[0].deinit(testing.allocator);
        step5_prefix.writeThrough(&hc, m, &kv, ids[0..512], false, .{}, null, &cps, .chunk, es);
        d.drainWriter();
    }
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[512..tip], .none));
    try m.keepLivePoint();
    step5_prefix.publishLive(&hc, m, ids[0..tip], false, .{});
    step5_prefix.flushLive(&hc, m, "test");
    d.drainWriter();
    try testing.expectEqual(@as(usize, 1), d.entryCount());

    // 1. Direct `restoreDisk` into a clean model matches cold state & logits.
    m.reset();
    try m.reserveFor(640);
    {
        var target = try KVCache.initWithConfig(testing.allocator, m.config.num_hidden_layers, .engine_default);
        defer target.deinit();
        const res = step5_prefix.restoreDisk(&hc, d, m, &target, 0, ids[0 .. tip + 5], false, .{}, es) orelse return error.TestNoDiskRestore;
        try testing.expectEqual(tip, res.matched);
        try testing.expectEqual(tip, m.own.pos);
    }
    var got_state: std.ArrayList(u8) = .empty;
    defer got_state.deinit(testing.allocator);
    try stateBytes(&o, m, &got_state);
    try testing.expectEqualSlices(u8, cold_state.items, got_state.items);
    const got_lg = try logitsOf(&o, m, ids[tip .. tip + 1]);
    defer testing.allocator.free(got_lg);
    try expectF32Close(cold_lg, got_lg, 1e-4);

    // 2. Stepped `planDiskRestore` (incremental stepRestore + finishRestore) matches cold state & logits,
    //    and cancellation mid-restore cleanly resets state without poisoning the disk entry.
    m.reset();
    try m.reserveFor(640);
    {
        var target = try KVCache.initWithConfig(testing.allocator, m.config.num_hidden_layers, .engine_default);
        defer target.deinit();
        const planned = step5_prefix.planDiskRestore(&hc, d, m, &target, 0, ids[0 .. tip + 5], false, .{}) orelse return error.TestNoDiskRestore;
        try testing.expect(planned.pending and hc.pending_restore != null);
        var off: usize = 0;
        try testing.expect(try hc.stepRestore(4096));
        try testing.expect(hc.finishRestore(&off, error.Cancelled) == null);
        try testing.expectEqual(@as(usize, 0), m.own.pos);
        try testing.expectEqual(@as(usize, 1), d.entryCount());
    }
    {
        var target = try KVCache.initWithConfig(testing.allocator, m.config.num_hidden_layers, .engine_default);
        defer target.deinit();
        const planned = step5_prefix.planDiskRestore(&hc, d, m, &target, 0, ids[0 .. tip + 5], false, .{}) orelse return error.TestNoDiskRestore;
        try testing.expect(planned.pending);
        var steps: usize = 0;
        while (try hc.stepRestore(16384)) : (steps += 1) {}
        try testing.expect(steps >= 1);
        var off: usize = 0;
        const done = hc.finishRestore(&off, null) orelse return error.TestNoDiskRestore;
        try testing.expectEqual(tip, done.matched);
        try testing.expectEqual(tip, m.own.pos);
    }
    var step_state: std.ArrayList(u8) = .empty;
    defer step_state.deinit(testing.allocator);
    try stateBytes(&o, m, &step_state);
    try testing.expectEqualSlices(u8, cold_state.items, step_state.items);
    const step_lg = try logitsOf(&o, m, ids[tip .. tip + 1]);
    defer testing.allocator.free(step_lg);
    try expectF32Close(cold_lg, step_lg, 1e-4);
}

test "step5 prefix: media chain truncates on rollback to images still covered (STEP5_BF16_TINY)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    var tiny = try Tiny.open();
    defer tiny.close();
    const was = mlx.engine.enabled;
    defer test_support.restoreEngine(was);
    mlx.engine.enabled = true;
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var m = try step5_model.Model.initWith(testing.allocator, tiny.config, &tiny.pack, es, .{});
    defer m.deinit();
    m.own.kv = .engine_default;
    try m.reserveFor(64);

    var ids: [36]u32 = undefined;
    fillPrompt(&tiny.config, &ids, 3);

    const k1: u64 = 0x1111_2222_3333_4444;
    const k2: u64 = 0x5555_6666_7777_8888;
    const chain = [_]pc.MediaSpan{
        .{ .start = 4, .key = k1 },
        .{ .start = 18, .key = k2 },
    };

    var hc = pc.HotPrefixCache.init(testing.allocator, 0);
    defer hc.deinit();
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..3], .none));
    try m.keepLivePoint();
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[3..14], .none));
    try m.keepLivePoint();
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[14..26], .none));
    hc.commit_media_chain = &chain;
    step5_prefix.publishLive(&hc, m, ids[0..26], false, .{ .key = k2, .start = 4 });

    const live = step5_prefix.liveOf(&hc);
    try testing.expectEqual(k2, live.vision_key);
    try testing.expectEqual(@as(?u32, 4), live.media_start);

    // Rollback to pos 14 (past image 1 at 4, before image 2 at 18): vision_key restamps to k1.
    var p_mid: [20]u32 = undefined;
    @memcpy(p_mid[0..16], ids[0..16]);
    p_mid[16] = (ids[16] + 3) % tiny.config.vocab_size;
    for (17..20) |i| p_mid[i] = ids[i];
    var target = try KVCache.initWithConfig(testing.allocator, m.config.num_hidden_layers, .engine_default);
    defer target.deinit();
    var moe: usize = 0;
    const r1 = step5_prefix.rollbackLive(&hc, m, &target, &moe, es, &p_mid, false, .{}, null) orelse return error.TestExpectedRollback;
    try testing.expectEqual(@as(usize, 14), r1.matched);
    try testing.expectEqual(k1, live.vision_key);
    try testing.expectEqual(@as(?u32, 4), live.media_start);

    // Rollback to pos 3 (before image 1 at 4): vision_key clears to 0 and media_start to null.
    var p_pre: [8]u32 = undefined;
    @memcpy(p_pre[0..3], ids[0..3]);
    p_pre[3] = (ids[3] + 7) % tiny.config.vocab_size;
    for (4..8) |i| p_pre[i] = ids[i];
    const r2 = step5_prefix.rollbackLive(&hc, m, &target, &moe, es, &p_pre, false, .{}, null) orelse return error.TestExpectedRollback;
    try testing.expectEqual(@as(usize, 3), r2.matched);
    try testing.expectEqual(@as(u64, 0), live.vision_key);
    try testing.expectEqual(@as(?u32, null), live.media_start);
}

test "step5 prefix: seat lifecycle, parkedBytes, and LRU eviction preserving own conversation (STEP5_BF16_TINY)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    var tiny = try Tiny.open();
    defer tiny.close();
    const was = mlx.engine.enabled;
    defer test_support.restoreEngine(was);
    mlx.engine.enabled = true;
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var m = try step5_model.Model.initWith(testing.allocator, tiny.config, &tiny.pack, es, .{ .served = true });
    defer m.deinit();
    m.own.kv = .engine_default;
    try m.setSeats(2);

    var hc = pc.HotPrefixCache.init(testing.allocator, 0);
    defer hc.deinit();

    var prompt_a: [20]u32 = undefined;
    var prompt_b: [20]u32 = undefined;
    fillPrompt(&tiny.config, &prompt_a, 10);
    fillPrompt(&tiny.config, &prompt_b, 20);
    prompt_b[0] = (prompt_a[0] + 1) % tiny.config.vocab_size;

    // Conversation A takes seat 0, prefills, publishes, and parks.
    {
        var req_a = step5_model.Request.initServed(testing.allocator, tiny.config, .engine_default);
        defer req_a.deinit();
        step5_prefix.seatRequest(&hc, m, &req_a, .engine_default, prompt_a[0..12], false, .{}, 1);
        try testing.expectEqual(@as(?u8, 0), req_a.seat);
        const lent = m.lend(&req_a);
        try m.reserveFor(32);
        _ = mlx.mlx_array_free(try m.forwardReadout(prompt_a[0..12], .none));
        step5_prefix.publishLive(&hc, m, prompt_a[0..12], false, .{});
        lent.end();
        m.parkSeat(&req_a);
    }
    const parked_one = step5_prefix.parkedBytes(m, &hc);
    try testing.expect(parked_one > 0);

    // Conversation B takes seat 1, prefills, publishes, and parks.
    {
        var req_b = step5_model.Request.initServed(testing.allocator, tiny.config, .engine_default);
        defer req_b.deinit();
        step5_prefix.seatRequest(&hc, m, &req_b, .engine_default, prompt_b[0..12], false, .{}, 2);
        try testing.expectEqual(@as(?u8, 1), req_b.seat);
        const lent = m.lend(&req_b);
        try m.reserveFor(32);
        _ = mlx.mlx_array_free(try m.forwardReadout(prompt_b[0..12], .none));
        step5_prefix.publishLive(&hc, m, prompt_b[0..12], false, .{});
        lent.end();
        m.parkSeat(&req_b);
    }
    const parked_two = step5_prefix.parkedBytes(m, &hc);
    try testing.expect(parked_two > parked_one);

    // Requesting memory for conversation A's next turn must evict seat 1 (B) and preserve seat 0 (A)!
    const freed = step5_prefix.releaseSeats(&hc, m, parked_one, prompt_a[0..18], false, .{}, .engine_default);
    try testing.expect(freed > 0);
    try testing.expectEqual(@as(usize, 12), m.seats[0].req.pos);
    try testing.expectEqual(@as(usize, 0), m.seats[1].req.pos);

    // Unbounded release for an unrelated prompt drains all remaining parked seats.
    var unrelated: [16]u32 = undefined;
    fillPrompt(&tiny.config, &unrelated, 99);
    unrelated[0] = (prompt_a[0] + 2) % tiny.config.vocab_size;
    _ = step5_prefix.releaseSeats(&hc, m, std.math.maxInt(u64), &unrelated, false, .{}, .engine_default);
    try testing.expectEqual(@as(u64, 0), step5_prefix.parkedBytes(m, &hc));
}

test "step5 prefix: restorePoint rejects corrupted summary and pending arrays with Step5PointMismatch (STEP5_BF16_TINY)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    var tiny = try Tiny.open();
    defer tiny.close();
    const was = mlx.engine.enabled;
    defer test_support.restoreEngine(was);
    mlx.engine.enabled = true;
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var m = try step5_model.Model.initWith(testing.allocator, tiny.config, &tiny.pack, es, .{});
    defer m.deinit();
    m.own.kv = .dense;
    try m.reserveFor(32);

    var ids: [20]u32 = undefined;
    fillPrompt(&tiny.config, &ids, 4);

    // Prefill to pos 11 (region_block_size = 8 -> 1 summary row, 3 pending rows on sparse layers 3 & 7).
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..11], .none));
    const n = m.config.num_hidden_layers;
    const pts = try testing.allocator.alloc([step5_model.point_arrays]?Arr, n);
    defer testing.allocator.free(pts);
    try m.capturePoint(pts);
    defer step5_model.Model.freeArrays(pts);

    // Find first sparse layer (layer 3 on tiny).
    var sparse_l: usize = n;
    for (0..n) |l| if (m.config.isSparseLayer(l)) {
        sparse_l = l;
        break;
    };
    try testing.expect(sparse_l < n);
    try testing.expect(pts[sparse_l][6] != null);
    try testing.expect(pts[sparse_l][7] != null);
    try testing.expect(pts[sparse_l][8] != null);

    var o: Ops = .{ .s = es };
    defer o.deinit();

    // 1. Missing summary row when pos >= region_block_size -> Step5PointMismatch.
    {
        const saved = pts[sparse_l][6];
        pts[sparse_l][6] = null;
        defer pts[sparse_l][6] = saved;
        try expectError(error.Step5PointMismatch, m.restorePoint(pts, 11, &ids));
    }
    // 2. Wrong summary row count (2 rows instead of 1) -> Step5PointMismatch.
    {
        const bad_sum = try o.zeros(&.{ 2, @intCast(m.config.sparse_config.proxy_dim) }, .uint8);
        const saved = pts[sparse_l][6];
        pts[sparse_l][6] = bad_sum;
        defer pts[sparse_l][6] = saved;
        try expectError(error.Step5PointMismatch, m.restorePoint(pts, 11, &ids));
    }
    // 3. Missing pending_k or pending_z when pos % region_block_size != 0 -> Step5PointMismatch.
    {
        const saved = pts[sparse_l][7];
        pts[sparse_l][7] = null;
        defer pts[sparse_l][7] = saved;
        try expectError(error.Step5PointMismatch, m.restorePoint(pts, 11, &ids));
    }
    {
        const saved = pts[sparse_l][8];
        pts[sparse_l][8] = null;
        defer pts[sparse_l][8] = saved;
        try expectError(error.Step5PointMismatch, m.restorePoint(pts, 11, &ids));
    }
    // 4. Wrong pending row length (2 rows instead of 3) -> Step5PointMismatch.
    {
        const bad_pend = try o.zeros(&.{ 2, @intCast(m.config.sparse_config.proxy_dim) }, .bfloat16);
        const saved = pts[sparse_l][7];
        pts[sparse_l][7] = bad_pend;
        defer pts[sparse_l][7] = saved;
        try expectError(error.Step5PointMismatch, m.restorePoint(pts, 11, &ids));
    }
    // 5. Valid unmodified point restores cleanly.
    try m.restorePoint(pts, 11, &ids);
    try testing.expectEqual(@as(usize, 11), m.own.pos);

    // 6. Unexpected pending arrays at a region boundary (pos = 8 -> want_pend = 0) -> Step5PointMismatch.
    m.reset();
    try m.reserveFor(32);
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..8], .none));
    const pts8 = try testing.allocator.alloc([step5_model.point_arrays]?Arr, n);
    defer testing.allocator.free(pts8);
    try m.capturePoint(pts8);
    defer step5_model.Model.freeArrays(pts8);
    try testing.expect(pts8[sparse_l][7] == null and pts8[sparse_l][8] == null);
    {
        const extra_pend = try o.zeros(&.{ 1, @intCast(m.config.sparse_config.proxy_dim) }, .bfloat16);
        pts8[sparse_l][7] = extra_pend;
        pts8[sparse_l][8] = extra_pend;
        defer {
            pts8[sparse_l][7] = null;
            pts8[sparse_l][8] = null;
        }
        try expectError(error.Step5PointMismatch, m.restorePoint(pts8, 8, &ids));
    }
    // 7. Unexpected summary at pos = 5 (< region_block_size -> want_reg = 0) -> Step5PointMismatch.
    m.reset();
    try m.reserveFor(32);
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..5], .none));
    const pts5 = try testing.allocator.alloc([step5_model.point_arrays]?Arr, n);
    defer testing.allocator.free(pts5);
    try m.capturePoint(pts5);
    defer step5_model.Model.freeArrays(pts5);
    try testing.expect(pts5[sparse_l][6] == null);
    {
        const extra_sum = try o.zeros(&.{ 1, @intCast(m.config.sparse_config.proxy_dim) }, .uint8);
        pts5[sparse_l][6] = extra_sum;
        defer pts5[sparse_l][6] = null;
        try expectError(error.Step5PointMismatch, m.restorePoint(pts5, 5, &ids));
    }
}

test "step5 prefix: Request.truncate is atomic on sliding layers and mid-region DSA boundaries (STEP5_BF16_TINY)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    var tiny = try Tiny.open();
    defer tiny.close();
    const was = mlx.engine.enabled;
    defer test_support.restoreEngine(was);
    mlx.engine.enabled = true;
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var m = try step5_model.Model.initWith(testing.allocator, tiny.config, &tiny.pack, es, .{});
    defer m.deinit();
    m.own.kv = .dense;
    try m.reserveFor(32);

    var ids: [24]u32 = undefined;
    fillPrompt(&tiny.config, &ids, 5);
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..19], .none));

    // Tiny has sliding layers (0..2, 4..6) and DSA sparse layers (3, 7).
    // Even if a DSA layer were ordered before a sliding layer, truncate must not mutate ANY layer on failure.
    try expectError(error.Step5CannotTruncateSlidingRing, m.own.truncate(16));
    try testing.expectEqual(@as(usize, 19), m.own.pos);
    for (0..m.config.num_hidden_layers) |l| switch (m.own.state[l]) {
        .sliding => |sl| try testing.expectEqual(@as(usize, 19), sl.pos),
        .dsa => |d| {
            try testing.expectEqual(@as(usize, 19), d.pos);
            try testing.expectEqual(@as(usize, 2), d.summary.used);
            try testing.expectEqual(@as(usize, 3), d.pending_len);
        },
    };

    // Synthetic 2-layer DSA-only request: mid-region cross-boundary truncate must fail atomically leaving both layers intact.
    var dsa_cfg = tiny.config;
    dsa_cfg.num_hidden_layers = 2;
    dsa_cfg.layer_types[0] = .full;
    dsa_cfg.layer_types[1] = .full;
    var req = step5_model.Request.initServed(testing.allocator, dsa_cfg, .dense);
    defer req.deinit();
    for (0..2) |l| {
        try req.state[l].reserveFor(32, es);
        req.state[l].dsa.pos = 19;
        req.state[l].dsa.kv_bf16.?.used = 19;
        req.state[l].dsa.summary.used = 2;
        req.state[l].dsa.pending_len = 3;
    }
    req.pos = 19;
    try expectError(error.Step5TruncateMidRegion, req.truncate(11));
    try testing.expectEqual(@as(usize, 19), req.pos);
    for (0..2) |l| {
        try testing.expectEqual(@as(usize, 19), req.state[l].dsa.pos);
        try testing.expectEqual(@as(usize, 2), req.state[l].dsa.summary.used);
        try testing.expectEqual(@as(usize, 3), req.state[l].dsa.pending_len);
    }
    // Truncating to exact region boundary 16 succeeds on DSA-only request.
    try req.truncate(16);
    try testing.expectEqual(@as(usize, 16), req.pos);
    for (0..2) |l| {
        try testing.expectEqual(@as(usize, 16), req.state[l].dsa.pos);
        try testing.expectEqual(@as(usize, 2), req.state[l].dsa.summary.used);
        try testing.expectEqual(@as(usize, 0), req.state[l].dsa.pending_len);
    }
}

test "step5 prefix: pointsHeldBytes matches step5_bill.pointsBytes across kv16/kv8/kv6/kv4 and enforces Step5PointsFull (STEP5_BF16_TINY)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    var tiny = try Tiny.open();
    defer tiny.close();
    const was = mlx.engine.enabled;
    defer test_support.restoreEngine(was);
    mlx.engine.enabled = true;
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var m = try step5_model.Model.initWith(testing.allocator, tiny.config, &tiny.pack, es, .{});
    defer m.deinit();

    for ([_]struct { kv: kv_quant.KVQuantConfig, bits: u64 }{
        .{ .kv = .dense, .bits = 16 },
        .{ .kv = .engine_default, .bits = 8 },
        .{ .kv = kv_quant.KVQuantConfig.affine(6), .bits = 6 },
        .{ .kv = kv_quant.KVQuantConfig.affine(4), .bits = 4 },
    }) |tc| {
        m.own.kv = tc.kv;
        m.reset();
        try m.reserveFor(32);
        const got = try step5_prefix.pointsHeldBytes(m);
        const want = step5_bill.pointsBytes(&tiny.config, tc.bits);
        try testing.expectEqual(want, got);
        try testing.expect(got <= step5_prefix.ram_tier_max_bytes);
    }

    // Exhausting all `point_slots` fixed slots refuses an extra point with `Step5PointsFull`.
    m.own.kv = .engine_default;
    m.reset();
    try m.reserveFor(32);
    var taken: [step5_model.point_slots]step5_model.Model.Point = undefined;
    for (&taken) |*slot| slot.* = try m.point();
    try expectError(error.Step5PointsFull, m.point());
    for (&taken) |*slot| m.releasePoint(slot);
    const after = try m.point();
    m.releasePoint(&after);
}

test "step5 sched: initRequest uses configuredKvQuantFor (kv8 default) rather than hardcoding dense" {
    const prev_kv = launch_state.shared().configured_kv_quant;
    defer launch_state.shared().configured_kv_quant = prev_kv;
    launch_state.shared().configured_kv_quant = null;

    const c = try step5_config.parseText(@import("step5_fixtures.zig").config);

    // Default (no override): kv8 symmetric (.engine_default).
    const mc_default = (model_mod.ModelConfig{ .model_type = "step5_vl" }).withOwnConfig(c);
    var r_def = (try step5_sched.initRequest(testing.allocator, &mc_default)).?;
    defer r_def.deinit();
    try testing.expectEqual(kv_quant.KVQuantConfig.engine_default, r_def.kv);
    try testing.expectEqual(kv_quant.KVQuantConfig.engine_default, r_def.state[0].sliding.kv_cfg);
    try testing.expectEqual(kv_quant.KVQuantConfig.engine_default, r_def.state[3].dsa.kv_cfg);

    // Explicit dense override.
    const mc_dense = (model_mod.ModelConfig{ .model_type = "step5_vl", .overrides = .{ .kv_quant = .dense } }).withOwnConfig(c);
    var r_dense = (try step5_sched.initRequest(testing.allocator, &mc_dense)).?;
    defer r_dense.deinit();
    try testing.expectEqual(kv_quant.KVQuantConfig.dense, r_dense.kv);
    try testing.expectEqual(kv_quant.KVQuantConfig.dense, r_dense.state[0].sliding.kv_cfg);

    // Explicit kv4 override.
    const kv4 = kv_quant.KVQuantConfig.affine(4);
    const mc_q4 = (model_mod.ModelConfig{ .model_type = "step5_vl", .overrides = .{ .kv_quant = kv4 } }).withOwnConfig(c);
    var r_q4 = (try step5_sched.initRequest(testing.allocator, &mc_q4)).?;
    defer r_q4.deinit();
    try testing.expectEqual(kv4, r_q4.kv);
    try testing.expectEqual(kv4, r_q4.state[3].dsa.kv_cfg);
}

test "step5 prefix: release pointsBytes fits ram_tier_max_bytes tightly across kv16/kv8/kv6/kv4" {
    const c = try step5_config.parseText(@import("step5_fixtures.zig").config);
    const bf16_pts = step5_bill.pointsBytes(&c, 16);
    const kv8_pts = step5_bill.pointsBytes(&c, 8);
    const kv6_pts = step5_bill.pointsBytes(&c, 6);
    const kv4_pts = step5_bill.pointsBytes(&c, 4);

    // Exact release 7-slot point footprints (69 SWA-512 rings + 23 sparse pending buffers).
    try testing.expectEqual(@as(u64, 764_968_960), bf16_pts);
    try testing.expectEqual(@as(u64, 432_603_136), kv8_pts);
    try testing.expectEqual(@as(u64, 321_814_528), kv6_pts);
    try testing.expectEqual(@as(u64, 226_852_864), kv4_pts);

    for ([_]u64{ bf16_pts, kv8_pts, kv6_pts, kv4_pts }) |pts| {
        try testing.expect(pts <= step5_prefix.ram_tier_max_bytes);
    }
    try testing.expect(step5_prefix.ram_tier_max_bytes < bf16_pts + (64 << 20));
}
