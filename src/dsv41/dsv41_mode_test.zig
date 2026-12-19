const std = @import("std");
const mode = @import("dsv41_mode.zig");
const expectError = @import("../test_expect.zig").expectError;

test "adaptive trunk columns match physically split STQ projections on Cooler" {
    const mlx = @import("../mlx.zig");
    const exl3 = @import("sushi_exl3");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    if (!mlx.engine.matrixUnits()) return error.SkipZigTest;
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var rng = std.Random.DefaultPrng.init(0xa4c0);
    const random = rng.random();
    const it = 16;
    const ot = 32;
    const n = 64;
    const words = try std.testing.allocator.alloc(u16, it * ot * n);
    defer std.testing.allocator.free(words);
    exl3.synth.randomWords(random, words);
    const tr = try mlx.newData(words.ptr, &.{ 1, it, ot, n }, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    var scales: [ot * 16]f16 = undefined;
    for (&scales) |*v| v.* = if (random.boolean()) 0.125 else -0.125;
    const su = try mlx.newData(&scales, &.{ 1, it * 16 }, .float16);
    defer _ = mlx.mlx_array_free(su);
    var values: [64 * it * 16]f16 = undefined;
    for (&values) |*v| v.* = @floatCast(random.float(f32) - 0.5);
    for ([_]usize{ 2, 4 }) |size| {
        const width = ot / size;
        const shard_words = try std.testing.allocator.alloc(u16, it * width * n);
        defer std.testing.allocator.free(shard_words);
        for (0..size) |rank| {
            const lo = rank * width;
            for (0..it) |k| @memcpy(shard_words[k * width * n ..][0 .. width * n], words[(k * ot + lo) * n ..][0 .. width * n]);
            const local = try mlx.newData(shard_words.ptr, &.{ 1, it, @intCast(width), n }, .uint16);
            defer _ = mlx.mlx_array_free(local);
            const sv = try mlx.newData(scales[lo * 16 ..].ptr, &.{ 1, @intCast(width * 16) }, .float16);
            defer _ = mlx.mlx_array_free(sv);
            const reference: exl3.Proj = .{ .trellis = local, .suh = su, .svh = sv };
            const resident: exl3.Proj = .{ .trellis = tr, .suh = su, .svh = sv, .columns = .{ .it = it, .ot = @intCast(width), .ot_lo = @intCast(lo) } };
            for ([_]c_int{ 1, 6, 64 }) |rows| {
                const x = try mlx.newData(&values, &.{ rows, it * 16 }, .float16);
                defer _ = mlx.mlx_array_free(x);
                const expected = try exl3.linear.linear(s, x, reference, .mul1);
                defer _ = mlx.mlx_array_free(expected);
                const got = try exl3.linear.linear(s, x, resident, .mul1);
                defer _ = mlx.mlx_array_free(got);
                try mlx.check(mlx.mlx_array_eval(expected));
                try mlx.check(mlx.mlx_array_eval(got));
                try std.testing.expectEqualSlices(c_int, mlx.getShape(expected), mlx.getShape(got));
                const count = mlx.mlx_array_size(got);
                const a: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(expected) orelse return error.Unreadable);
                const b: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(got) orelse return error.Unreadable);
                try std.testing.expectEqualSlices(u16, a[0..count], b[0..count]);
            }
        }
    }
}

test "adaptive TP geometry partitions all weights at static shard boundaries" {
    const t = std.testing;
    const shard_ends = [_]u32{ 640, 1280, 1792, 2304 };
    const vocab_ends = [_]u32{ 32384, 64768, 97024, 129280 };
    for (0..4) |i| {
        const shard = try mode.geometry(.{ .size = 4, .rank = @intCast(i) }, 64, 8, 2304, 129280);
        try t.expectEqual(@as(u32, 16), shard.heads);
        try t.expectEqual(@as(u32, @intCast(i * 2)), shard.groups.lo);
        try t.expectEqual(@as(u32, @intCast(i * 2 + 2)), shard.groups.hi);
        try t.expectEqual(if (i == 0) 0 else shard_ends[i - 1], shard.inter.lo);
        try t.expectEqual(shard_ends[i], shard.inter.hi);
        try t.expectEqual(if (i == 0) 0 else vocab_ends[i - 1], shard.vocab.lo);
        try t.expectEqual(vocab_ends[i], shard.vocab.hi);
    }
    const full = try mode.geometry(.{ .rank = 0, .size = 1 }, 64, 8, 2304, 129280);
    try t.expectEqual(@as(u32, 2304), full.inter.hi);
    try t.expectEqual(@as(u32, 129280), full.vocab.hi);
    try expectError(error.SushiTpGeometry, mode.geometry(.{ .size = 3, .rank = 0 }, 64, 8, 2304, 129280));
    try expectError(error.SushiTpGeometry, mode.geometry(.{ .size = 2, .rank = 2 }, 64, 8, 2304, 129280));
}

const mlx_api = @import("../mlx.zig");
const codec = @import("sushi_exl3");
const W = @import("dsv41_weights.zig");
const M = @import("dsv41_model.zig").Model;
const Arr = mlx_api.mlx_array;

const FixtureBanks = struct {
    full: [4]codec.Ragged,
    active: ?[]const codec.Ragged = null,

    warm_visits: usize = 0,

    fn warm(ctx: *anyopaque, model_ctx: *const anyopaque) !void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        const m: *const M = @ptrCast(@alignCast(model_ctx));
        if (self.active) |banks| try std.testing.expectEqual(@as(c_int, @intCast(m.cfg.moe_inter)), banks[0].inter);
        self.warm_visits += 1;
    }

    fn bank(ctx: *anyopaque, layer: usize) !*const codec.Ragged {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        return &self.full[layer];
    }

    fn bind(ctx: *anyopaque, banks: ?[]const codec.Ragged) !void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        self.active = banks;
    }
};

// Build the static oracle from ordinary pack-order tensors before retiling it.
fn physicalSlice(x: Arr, axis: usize, lo: c_int, hi: c_int) !Arr {
    const shape = mlx_api.getShape(x);
    var start: [4]c_int = @splat(0);
    var end: [4]c_int = undefined;
    const one: [4]c_int = @splat(1);
    @memcpy(end[0..shape.len], shape);
    start[axis] = lo;
    end[axis] = hi;
    var view = mlx_api.mlx_array_new();
    defer _ = mlx_api.mlx_array_free(view);
    const s = mlx_api.engine.stream();
    try mlx_api.check(mlx_api.mlx_slice(&view, x, &start, shape.len, &end, shape.len, &one, shape.len, s));
    var compact = mlx_api.mlx_array_new();
    errdefer _ = mlx_api.mlx_array_free(compact);
    try mlx_api.check(mlx_api.mlx_contiguous(&compact, view, false, s));
    return compact;
}

fn physicalBank(full: codec.Bank, lo: c_int, hi: c_int, pm: bool) !codec.Ragged {
    const s = mlx_api.engine.stream();
    var sc = @import("dsv41_scope.zig").Scope.plain(std.testing.allocator, s);
    defer sc.deinit();
    var b = full;
    for ([_]*codec.Proj{ &b.gate, &b.up, &b.down }, 0..) |p, i| {
        p.trellis = try sc.keep(try physicalSlice(p.trellis, if (i == 2) 1 else 2, @divExact(lo, 16), @divExact(hi, 16)));
        const scale = if (i == 2) &p.suh else &p.svh;
        scale.* = try sc.keep(try physicalSlice(scale.*, 1, lo, hi));
    }
    var pack = try codec.Ragged.init(s, &.{b});
    if (!pm) return pack;
    defer pack.deinit();
    return codec.rate_groups.tileMajorCopy(s, &pack);
}

fn sameOutputEvaluated(reference: Arr, got: Arr) !void {
    try std.testing.expectEqualSlices(c_int, mlx_api.getShape(reference), mlx_api.getShape(got));
    const count = mlx_api.mlx_array_size(reference);
    const a = mlx_api.mlx_array_data_float16(reference) orelse return error.Unreadable;
    const b = mlx_api.mlx_array_data_float16(got) orelse return error.Unreadable;
    try std.testing.expectEqualSlices(f16, a[0..count], b[0..count]);
}

fn sameOutput(reference: Arr, got: Arr) !void {
    const vec = mlx_api.mlx_vector_array_new_data(&[_]Arr{ reference, got }, 2);
    defer _ = mlx_api.mlx_vector_array_free(vec);
    try mlx_api.check(mlx_api.mlx_eval(vec));
    try sameOutputEvaluated(reference, got);
}

fn routedOutput(rb: *const codec.Ragged, x: Arr, slots: Arr, scores: Arr, rows: c_int) !Arr {
    codec.kernels.setDecodeParams(.mul1);
    const s = mlx_api.engine.stream();
    return if (rows <= 6)
        codec.rate_groups.moeDecodeClamped(s, x, rb, slots, scores, 1, .float16, null, null, 6)
    else
        codec.rate_groups.moePrefillEarly(s, x, rb, slots, scores, 1, 6, null);
}

fn fusedOutput(rb: *const codec.Ragged, se: codec.rate_groups.SharedExpert, x: Arr, slots: Arr, scores: Arr, rows: c_int) !Arr {
    const old = codec.rate_groups.prepared_force;
    defer codec.rate_groups.prepared_force = old;
    codec.rate_groups.prepared_force = true;
    codec.kernels.setDecodeParams(se.dec);
    const s = mlx_api.engine.stream();
    return (if (rows <= 6)
        try codec.rate_groups.moeDecodeClampedSharedFused(s, x, rb, slots, scores, 1, .float32, se, 6)
    else
        try codec.rate_groups.moePrefillClampedSharedFused(s, x, rb, slots, scores, 1, 6, se)) orelse error.FusedArmMissing;
}

fn fixtureLin(p: codec.Proj) W.Lin {
    return .{ .w = .{ .ctx = null }, .stq = .{ .p = p, .dec = .tabled(.spec1, .w15) } };
}

fn checkAdaptiveArena(m: *M) !void {
    const plans = @import("dsv41_plan.zig");
    const core = @import("../tensor/core.zig");
    const tp = @import("../tp.zig");
    const Need = @import("../tensor/plan/plan_api.zig").region.Need;
    const Probe = struct {
        fn run(mdl: *M, visits: *u8, fail: bool) !Need {
            const size = tp.planned_size;
            try std.testing.expectEqual(@as(u32, 512) / size, mdl.cfg.moe_inter);
            const plan = @import("../tensor/plan/plan_api.zig");
            var rec = plan.Recorder.begin(std.testing.allocator);
            defer rec.deinit();
            var driver: plan.Driver = .{ .gpa = std.testing.allocator };
            defer driver.deinit();
            try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = .zeros } }, &rec);
            defer core.endRecording() catch {};
            var sc = @import("dsv41_scope.zig").Scope.plain(std.testing.allocator, mdl.s);
            defer sc.deinit();
            const gathered = try tp.allGather(&sc, try sc.zeros(&.{ 1, 128 }, .bfloat16));
            try std.testing.expectEqual(@as(c_int, @intCast(size)), mlx_api.getShape(gathered)[0]);
            visits.* |= @intCast(size);
            if (size == 4 and fail) return error.InjectedProbeFailure;
            return .{ .scratch = if (size == 2) 123 else 10, .host = if (size == 4) 87 else 12 };
        }
    };
    const saved = tp.planned_size;
    defer tp.setPlannedSize(saved);
    tp.setPlannedSize(3);
    var visits: u8 = 0;
    const need = try plans.measureModes(m, .{ &visits, false }, Probe.run);
    try std.testing.expectEqual(@as(u8, 7), visits);
    try std.testing.expectEqual(Need{ .scratch = 123, .host = 87 }, need);
    try expectError(error.InjectedProbeFailure, plans.measureModes(m, .{ &visits, true }, Probe.run));
    try std.testing.expectEqual(@as(u32, 3), tp.planned_size);
    try std.testing.expectEqual(@as(u32, 512), m.cfg.moe_inter);
    var mounted: plans.Plans = .{ .gpa = std.testing.allocator, .reach = 32 };
    var recorded: plans.Plans = .{ .gpa = std.testing.allocator, .reach = 32 };
    m.plans = &mounted;
    m.recorded = &recorded;
    defer {
        m.plans = null;
        m.recorded = null;
    }
    try m.makeIdsBlock();
    defer {
        _ = mlx_api.mlx_array_free(m.ids_fixed.?);
        m.ids_fixed = null;
    }
    const gate = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(gate) catch {};
    var trunk: @import("../trunk.zig").Trunk = undefined;
    trunk.arch_state = .{};
    trunk.arch_state.dsv41.model = m;
    for ([_]u32{ 2, 4, 1 }) |size| {
        try mode.rebindTpMode(m, 0, size);
        try std.testing.expect(m.plans == &mounted and m.recorded == &recorded);
        try std.testing.expectEqual(size == 1, m.route_spec);
        const ids = (try @import("arch.zig").forwardIds(&trunk, &.{ 3, 7 })) orelse return error.MissingPlannedIds;
        defer _ = mlx_api.mlx_array_free(ids);
        try mlx_api.check(mlx_api.mlx_array_eval(ids));
        const host_ids = mlx_api.mlx_array_data_uint32(ids) orelse return error.Unreadable;
        try std.testing.expectEqualSlices(u32, &.{ 3, 7 }, host_ids[0..2]);
    }
}

test "adaptive four-layer rebind matches physical pack and pair-major expert shards" {
    try mlx_api.requireGpu();
    const was = mlx_api.engine.enabled;
    mlx_api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    if (!mlx_api.engine.matrixUnits()) return error.SkipZigTest;
    const s = mlx_api.engine.stream();
    const host = mlx_api.engine.enter(s);
    defer host.end();
    const t = std.testing;
    const alloc = t.allocator;
    var prng = std.Random.DefaultPrng.init(0xa41);
    const rand = prng.random();
    var src: [4]codec.Bank = undefined;
    var fixture: FixtureBanks = .{ .full = undefined };
    var made: usize = 0;
    defer for (0..made) |i| {
        fixture.full[i].deinit();
        codec.synth.freeBank(&src[i]);
    };
    for (&src, 0..) |*b, li| {
        b.* = try codec.synth.makeBank(rand, 128, 512, .{ 64, 48, 80 }, 2, 0.5, 0.125);
        errdefer codec.synth.freeBank(b);
        fixture.full[li] = try physicalBank(b.*, 0, 512, li % 2 == 1);
        made += 1;
    }
    var trunk = try codec.synth.makeBank(rand, 128, 512, .{ 64, 64, 64 }, 1, 0.5, 0.125);
    defer codec.synth.freeBank(&trunk);
    var grouped = try codec.synth.makeBank(rand, 128, 128, .{ 64, 64, 64 }, 4, 0.5, 0.125);
    defer codec.synth.freeBank(&grouped);
    const sink = try mlx_api.newData(&[_]f32{ 0, 1, 2, 3 }, &.{ 1, 4, 1 }, .float32);
    defer _ = mlx_api.mlx_array_free(sink);
    var layers: [4]W.Layer = @splat(std.mem.zeroes(W.Layer));
    for (&layers) |*ly| {
        ly.sink = sink;
        ly.wq_b = fixtureLin(trunk.gate);
        ly.wo_a = fixtureLin(grouped.gate);
        ly.wo_b = fixtureLin(trunk.down);
        ly.shared = .{ fixtureLin(trunk.gate), fixtureLin(trunk.up), fixtureLin(trunk.down) };
    }
    const none: Arr = .{ .ctx = null };
    var m: M = .{
        .gpa = alloc,
        .s = s,
        .cfg = .{ .dim = 128, .hc_mult = 4, .top_k = 1, .heads = 4, .o_groups = 4, .moe_inter = 512, .vocab = 512, .head_dim = 128, .rope_dim = 64, .o_lora = 128, .layers = 4 },
        .on_engine = true,
        .adaptive_tp = true,
        .act = .float16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = fixtureLin(trunk.gate),
        .layers = &layers,
        .norm = none,
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .experts = .{ .hook = .{ .ctx = &fixture, .resident_views = .{ .bind = FixtureBanks.bind, .full_bank = FixtureBanks.bank, .warm = FixtureBanks.warm }, .apply = undefined, .lease = undefined, .release = undefined } },
    };
    defer {
        mode.releaseModes(&m);
        for (m.owned.items) |a| _ = mlx_api.mlx_array_free(a);
        m.owned.deinit(alloc);
    }
    try mode.rebindTpMode(&m, 0, 1);
    try checkAdaptiveArena(&m);
    const baseline = m.owned.items.len;
    m.drain_fault = error.AdaptiveTestDrain;
    try expectError(error.AdaptiveTestDrain, mode.rebindTpMode(&m, 1, 2));
    try t.expect(m.layers.ptr == &layers and fixture.active == null);
    try mode.rebindTpMode(&m, 0, 1);
    m.drain_fault = null;
    try mode.rebindTpMode(&m, 1, 2);
    const split_layers = m.layers.ptr;
    const split_banks = fixture.active.?.ptr;
    try mode.prewarmAdaptivePsos(&m);
    try mode.prewarmAdaptivePsos(&m);
    try t.expectEqual(@as(usize, 7), fixture.warm_visits);
    try t.expect(m.pass_fixed == null);
    try m.makePassFixed(4);
    defer m.freePassFixed();
    const scratch = m.pass_fixed.?;
    const scratch_x = scratch.x[0].?;
    try t.expect(mlx_api.mlx_array_size(scratch_x) > 0);
    try t.expect(m.layers.ptr == split_layers and fixture.active.?.ptr == split_banks);
    try mode.rebindTpMode(&m, 0, 1);

    try t.expect(m.pass_fixed == scratch and scratch.x[0].?.ctx == scratch_x.ctx);
    try @import("dsv41_model.zig").setSeats(&m, 1);
    defer alloc.free(m.seats);
    m.seats[0].req.state = .{ .gpa = alloc, .id = 39, .n = 1, .layers = &.{} };
    defer if (m.seats[0].req.state) |*st| st.deinit();
    const store = @import("dsv41_store.zig");
    const parked = try alloc.alloc(store.LState, 1);
    parked[0] = .{ .win = store.Ring.init(4, 2, .float16, s) catch |e| {
        alloc.free(parked);
        return e;
    } };
    m.dec_state = .{ .gpa = alloc, .layers = parked, .id = 37, .n = 1 };
    defer if (m.dec_state) |*st| st.deinit();
    var cached = @import("dsv41_scope.zig").Scope.plain(alloc, s);
    defer cached.deinit();
    const kv = try cached.keep(try mlx_api.newData(&[_]f16{ 3, 5 }, &.{ 1, 2 }, .float16));
    try parked[0].win.write(kv, 0, s);
    for ([_]u32{ 2, 4, 1 }) |size| {
        try mode.rebindTpMode(&m, 0, size);
        const st = &(m.dec_state orelse return error.ParkedStateLost);
        try t.expect(st.id == 37 and st.n == 1 and st.layers.ptr == parked.ptr);
        try t.expectEqual(size > 1, st.tp_sync_needed);
        const seat = m.seats[0].req.state orelse return error.ParkedSeatLost;
        try t.expect(seat.id == 39 and seat.n == 1);
        try t.expectEqual(size > 1, seat.tp_sync_needed);
        try sameOutput(kv, try st.layers[0].win.read(&cached, 0, 1));
    }
    const next = try cached.keep(try mlx_api.newData(&[_]f16{ 7, 11 }, &.{ 1, 2 }, .float16));
    try parked[0].win.write(next, m.dec_state.?.n, s);
    const continued = try cached.keep(try mlx_api.newData(&[_]f16{ 3, 5, 7, 11 }, &.{ 2, 2 }, .float16));
    try sameOutput(continued, try parked[0].win.read(&cached, 0, 2));

    var xvals: [64 * 128]f16 = undefined;
    for (&xvals) |*v| v.* = @floatCast(rand.float(f32) - 0.5);
    var ids: [64]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i % 2);
    const scores: [64]f32 = @splat(1);
    var inputs_sc = @import("dsv41_scope.zig").Scope.plain(alloc, s);
    defer inputs_sc.deinit();
    const x1 = try inputs_sc.keep(try mlx_api.newData(&xvals, &.{ 1, 128 }, .float16));
    const pick1 = try inputs_sc.keep(try mlx_api.newData(&ids, &.{1}, .uint32));
    const wts1 = try inputs_sc.keep(try mlx_api.newData(&scores, &.{1}, .float32));
    const x6 = try inputs_sc.keep(try mlx_api.newData(&xvals, &.{ 6, 128 }, .float16));
    const pick6 = try inputs_sc.keep(try mlx_api.newData(&ids, &.{6}, .uint32));
    const wts6 = try inputs_sc.keep(try mlx_api.newData(&scores, &.{6}, .float32));
    const x64 = try inputs_sc.keep(try mlx_api.newData(&xvals, &.{ 64, 128 }, .float16));
    const pick64 = try inputs_sc.keep(try mlx_api.newData(&ids, &.{64}, .uint32));
    const wts64 = try inputs_sc.keep(try mlx_api.newData(&scores, &.{64}, .float32));
    const bf1 = try inputs_sc.astype(x1, .bfloat16);
    const bf6 = try inputs_sc.astype(x6, .bfloat16);
    const bf64 = try inputs_sc.astype(x64, .bfloat16);
    for ([_]u32{ 2, 4 }) |size| {
        for (0..size) |rank| {
            try mode.rebindTpMode(&m, @intCast(rank), size);
            const saved = m.layers.ptr;
            const active = fixture.active.?;
            {
                const local = try mode.pushLocalFullWidth(&m);
                defer local.end();
                try t.expect(!@import("../tp.zig").on());
                try t.expectEqual(@as(u32, 1), @import("../tp.zig").effSize());
                try t.expect(m.layers.ptr == &layers and fixture.active == null);
            }
            try t.expect(m.layers.ptr == saved and fixture.active.?.ptr == active.ptr);
            const width: c_int = @intCast(512 / size);
            const lo: c_int = @as(c_int, @intCast(rank)) * width;
            var shared_ref = try physicalBank(trunk, lo, lo + width, false);
            defer shared_ref.deinit();
            var sc = @import("dsv41_scope.zig").Scope.plain(alloc, s);
            defer sc.deinit();
            var physicals: [4]codec.Ragged = undefined;
            var phys_made: usize = 0;
            defer for (physicals[0..phys_made]) |*p| p.deinit();
            var checks: [12][6]Arr = undefined;
            var n_checks: usize = 0;
            var ev_batch: [72]Arr = undefined;
            var n_ev: usize = 0;
            for (&src, active, 0..) |b, *rb, li| {
                for (0..3) |pi| try t.expect(rb.trellis[pi].ctx == fixture.full[li].trellis[pi].ctx);
                physicals[phys_made] = try physicalBank(b, lo, lo + width, li % 2 == 1);
                const physical = &physicals[phys_made];
                phys_made += 1;
                for ([_]c_int{ 1, 6, 64 }) |rows| {
                    const x = switch (rows) {
                        1 => x1,
                        6 => x6,
                        else => x64,
                    };
                    const pick = switch (rows) {
                        1 => pick1,
                        6 => pick6,
                        else => pick64,
                    };
                    const wts = switch (rows) {
                        1 => wts1,
                        6 => wts6,
                        else => wts64,
                    };
                    const bf = switch (rows) {
                        1 => bf1,
                        6 => bf6,
                        else => bf64,
                    };
                    const ref = try sc.keep(try routedOutput(physical, x, pick, wts, rows));
                    const actual = try sc.keep(try routedOutput(rb, x, pick, wts, rows));
                    const se = W.sharedBank(&m.layers[li]).?;
                    const fused_ref = try sc.keep(try fusedOutput(physical, .{ .bank = shared_ref.views[0], .dec = se.dec }, bf, pick, wts, rows));
                    const fused = try sc.keep(try fusedOutput(rb, se, bf, pick, wts, rows));
                    const projected = try m.layers[li].wq_b.stq.?.apply(&sc, x);
                    const expected = try fixtureLin(shared_ref.views[0].gate).stq.?.apply(&sc, x);
                    checks[n_checks] = .{ ref, actual, fused_ref, fused, expected, projected };
                    ev_batch[n_ev] = ref;
                    ev_batch[n_ev + 1] = actual;
                    ev_batch[n_ev + 2] = fused_ref;
                    ev_batch[n_ev + 3] = fused;
                    ev_batch[n_ev + 4] = expected;
                    ev_batch[n_ev + 5] = projected;
                    n_checks += 1;
                    n_ev += 6;
                }
            }
            const ev_vec = mlx_api.mlx_vector_array_new_data(&ev_batch, n_ev);
            defer _ = mlx_api.mlx_vector_array_free(ev_vec);
            try mlx_api.check(mlx_api.mlx_eval(ev_vec));
            for (checks[0..n_checks]) |ch| {
                try sameOutputEvaluated(ch[0], ch[1]);
                const a = mlx_api.mlx_array_data_float32(ch[2]) orelse return error.Unreadable;
                const bvals = mlx_api.mlx_array_data_float32(ch[3]) orelse return error.Unreadable;
                try t.expectEqualSlices(c_int, mlx_api.getShape(ch[2]), mlx_api.getShape(ch[3]));
                const count = mlx_api.mlx_array_size(ch[2]);
                try t.expectEqualSlices(f32, a[0..count], bvals[0..count]);
                try sameOutputEvaluated(ch[4], ch[5]);
            }
        }
        try mode.rebindTpMode(&m, 0, 1);
    }
    for (0..8) |_| for ([_]u32{ 1, 2, 1, 4, 1 }) |size| {
        try mode.rebindTpMode(&m, size - 1, size);
        try t.expectEqual(baseline, m.owned.items.len);
    };
    try t.expect(m.layers.ptr == &layers and fixture.active == null);
}

test "adaptive embedding writes match the projection oracle before hc broadcast" {
    const mlx = @import("../mlx.zig");
    const model = @import("dsv41_model.zig");
    const abl = @import("../ablation.zig");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    defer @import("dsv41_projection.zig").clearDirCache();
    const host = mlx.engine.enter(mlx.engine.stream());
    defer host.end();
    var sc = @import("dsv41_scope.zig").Scope.plain(std.testing.allocator, mlx.engine.stream());
    defer sc.deinit();
    var m: model.Model = undefined;
    m.cfg = try @import("dsv41_config.zig").releaseStqForTest();
    m.cfg.dim = 2;
    m.cfg.hc_mult = 2;
    const input = [4]f32{ 3, -2, 1, 4 };
    const emb = try sc.floats(&input, &.{ 2, 2 });
    const direction = [2]f32{ 0.6, 0.8 };
    const active: abl.Active = .{ .direction = &direction, .strength = 0.75, .profile_idx = 0, .hash = 3 };
    for ([_]?abl.Active{ null, active }) |selected| {
        var expected = input;
        if (selected) |a| abl.projectRows(&expected, 2, a.direction, a.strength);
        const stream, const pre = try model.startStreams(&sc, &m, emb, 2, selected);
        defer _ = mlx.mlx_array_free(stream);
        defer _ = mlx.mlx_array_free(pre);
        const draft = try @import("dsv41_forward.zig").draftStart(&sc, &m, emb, 2, selected);
        for ([_]mlx.mlx_array{ stream, draft }) |result| {
            try mlx.check(mlx.mlx_array_eval(result));
            const got = mlx.mlx_array_data_float32(result) orelse return error.Unreadable;
            for (0..2) |row| for (0..2) |copy| for (0..2) |col|
                try std.testing.expectApproxEqAbs(expected[row * 2 + col], got[(row * 2 + copy) * 2 + col], 1e-5);
        }
    }
}

test "mixed joined ablation projects only the selected row and preserves comb transport" {
    const mlx = @import("../mlx.zig");
    const proj = @import("dsv41_projection.zig");
    const abl = @import("../ablation.zig");
    const scopes = @import("dsv41_scope.zig");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const host = mlx.engine.enter(mlx.engine.stream());
    defer host.end();
    var sc = scopes.Scope.plain(std.testing.allocator, mlx.engine.stream());
    defer sc.deinit();
    const a: abl.Active = .{ .direction = &.{ 0.6, 0.8 }, .strength = 0.5, .hash = 7, .profile_idx = 0 };
    const saved = proj.spans;
    proj.spans = &.{ .{ .active = null, .rows = 1 }, .{ .active = a, .rows = 1 } };
    defer proj.spans = saved;
    const values = [4]f32{ 1, 2, 3, 4 };
    var expected = values;
    abl.project(expected[2..], a.direction, a.strength);
    var draft_model: @import("dsv41_model.zig").Model = undefined;
    draft_model.cfg = try @import("dsv41_config.zig").releaseStqForTest();
    draft_model.cfg.dim = 2;
    draft_model.cfg.hc_mult = 2;
    const emb = try sc.floats(&values, &.{ 2, 2 });
    const draft = try @import("dsv41_forward.zig").draftStart(&sc, &draft_model, emb, 2, null);
    const draft_values = try scopes.hostF32(draft);
    for (0..2) |row| for (0..2) |copy| for (0..2) |col|
        try std.testing.expectApproxEqAbs(expected[row * 2 + col], draft_values[(row * 2 + copy) * 2 + col], 1e-5);
    const rows = try proj.write(&sc, emb, null);
    for (expected, try scopes.hostF32(rows)) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-5);
    const x = [8]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const y = [4]f32{ 3, -1, 4, 5 };
    const post = [4]f32{ 0.5, 1.5, 0.75, 1.25 };
    const comb = [8]f32{ 1, 0, 0, 1, 0.25, 0.75, 0.5, 0.5 };
    var y_ablated = y;
    abl.project(y_ablated[2..], a.direction, a.strength);
    const yp = try proj.write(&sc, try sc.floats(&y, &.{ 2, 2 }), null);
    const x_arr = try sc.floats(&x, &.{ 2, 2, 2 });
    const post_arr = try sc.floats(&post, &.{ 2, 2 });
    const comb_arr = try sc.floats(&comb, &.{ 2, 2, 2 });
    const out = try W.hcExpand(&sc, false, x_arr, yp, post_arr, comb_arr);
    const want_out = try W.hcExpand(&sc, false, x_arr, try sc.floats(&y_ablated, &.{ 2, 2 }), post_arr, comb_arr);
    for (try scopes.hostF32(want_out), try scopes.hostF32(out)) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-5);
    // Defensive bounds checks on projection shape & span invariants.
    const bad_dir: abl.Active = .{ .direction = &.{ 1, 0, 0 }, .strength = 0.5, .hash = 8, .profile_idx = 0 };
    try expectError(error.Dsv41ProjectionShape, proj.project(&sc, emb, bad_dir));
    proj.spans = &.{.{ .active = a, .rows = 1 }};
    try expectError(error.Dsv41ProjectionShape, proj.write(&sc, emb, null));
    var too_many: [@import("dsv41_store.zig").max_joined_slots + 1]proj.Span = @splat(.{ .active = null, .rows = 0 });
    proj.spans = &too_many;
    try expectError(error.Dsv41ProjectionShape, proj.write(&sc, emb, null));
    proj.spans = saved;

    // Fused dsv41_abl_proj kernel parity at release D=5120 (vec4 cached path) across f32/bf16/f16 with one dispatch.
    defer proj.clearDirCache();
    const core = @import("../tensor/core.zig");
    const D: usize = 5120;
    const n_rows: usize = 4;
    const dir_buf = try std.testing.allocator.alloc(f32, D);
    defer std.testing.allocator.free(dir_buf);
    @memset(dir_buf, 0);
    const taps = [_]struct { idx: usize, val: f32 }{
        .{ .idx = 0, .val = 0.5 },
        .{ .idx = 1700, .val = -0.5 },
        .{ .idx = 3400, .val = 0.5 },
        .{ .idx = 5119, .val = -0.5 },
    };
    for (taps) |t| dir_buf[t.idx] = t.val;
    const x_buf = try std.testing.allocator.alloc(f32, n_rows * D);
    defer std.testing.allocator.free(x_buf);
    @memset(x_buf, 0);
    for (0..n_rows) |r| {
        const scale: f32 = @floatFromInt(r + 1);
        x_buf[r * D + 0] = 16.0 * scale;
        x_buf[r * D + 1700] = -8.0 * scale;
        x_buf[r * D + 3400] = 4.0 * scale;
        x_buf[r * D + 5119] = -2.0 * scale;
        x_buf[r * D + 7] = 3.0 * scale;
    }
    const want = try std.testing.allocator.dupe(f32, x_buf);
    defer std.testing.allocator.free(want);
    const act5120: abl.Active = .{ .direction = dir_buf, .strength = 0.75, .hash = 0x12345678, .profile_idx = 0 };
    abl.projectRows(want, D, dir_buf, act5120.strength);
    const old_prof = core.kernel_prof_hook;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = old_prof;
    for ([_]mlx_api.mlx_dtype{ .float32, .bfloat16, .float16 }) |dt| {
        const x_dt = try sc.astype(try sc.floats(x_buf, &.{ @intCast(n_rows), @intCast(D) }), dt);
        try core.sync();
        core.resetKernelProfile();
        defer core.resetKernelProfile();
        proj.spans = &.{ .{ .active = act5120, .rows = 2 }, .{ .active = act5120, .rows = 2 } };
        const abl_out = try proj.write(&sc, x_dt, null);
        proj.spans = saved;
        const got = try scopes.hostF32(try sc.astype(abl_out, .float32));
        try core.sync();
        var dispatches: u64 = 0;
        for (core.kernelProfile()) |k| {
            if (std.mem.indexOf(u8, k.name, "dsv41_abl_proj") != null) dispatches += k.dispatches;
        }
        try std.testing.expectEqual(@as(u64, 1), dispatches);
        const tol: f32 = if (dt == .float32) 1e-4 else 5e-2;
        for (want, got) |wv, gv| try std.testing.expectApproxEqAbs(wv, gv, tol);
    }

    // Two non-null spans differing in strength or direction must project each span independently (no uniform shortcut).
    const dir_b = try std.testing.allocator.alloc(f32, D);
    defer std.testing.allocator.free(dir_b);
    @memset(dir_b, 0);
    dir_b[0] = -0.5;
    dir_b[1700] = 0.5;
    dir_b[3400] = -0.5;
    dir_b[5119] = 0.5;
    const act_strong: abl.Active = .{ .direction = dir_buf, .strength = 1.0, .hash = 0x12345678, .profile_idx = 0 };
    const act_b: abl.Active = .{ .direction = dir_b, .strength = 0.75, .hash = 0x87654321, .profile_idx = 1 };
    const x_f32_5120 = try sc.floats(x_buf, &.{ @intCast(n_rows), @intCast(D) });
    for ([_]struct { a: abl.Active, b: abl.Active }{
        .{ .a = act5120, .b = act_strong },
        .{ .a = act5120, .b = act_b },
    }) |pair| {
        const want_pair = try std.testing.allocator.dupe(f32, x_buf);
        defer std.testing.allocator.free(want_pair);
        abl.projectRows(want_pair[0 .. 2 * D], D, pair.a.direction, pair.a.strength);
        abl.projectRows(want_pair[2 * D ..], D, pair.b.direction, pair.b.strength);
        proj.spans = &.{ .{ .active = pair.a, .rows = 2 }, .{ .active = pair.b, .rows = 2 } };
        const got_pair = try scopes.hostF32(try proj.write(&sc, x_f32_5120, null));
        proj.spans = saved;
        for (want_pair, got_pair) |wv, gv| try std.testing.expectApproxEqAbs(wv, gv, 1e-4);
    }

    // Same-length directions keyed by hash/ptr + ring eviction across 5 distinct entries (4-slot cache).
    var extra_dirs: [5][]f32 = undefined;
    var extra_acts: [5]abl.Active = undefined;
    for (&extra_dirs, &extra_acts, 0..) |*dslot, *aslot, idx| {
        dslot.* = try std.testing.allocator.alloc(f32, D);
        @memset(dslot.*, 0);
        dslot.*[idx * 17] = 1.0;
        aslot.* = .{ .direction = dslot.*, .strength = 1.0, .hash = 0x2000 + idx, .profile_idx = @intCast(idx) };
    }
    defer for (extra_dirs) |d| std.testing.allocator.free(d);
    const x_evict = try std.testing.allocator.alloc(f32, D);
    defer std.testing.allocator.free(x_evict);
    @memset(x_evict, 0);
    for (0..5) |idx| x_evict[idx * 17] = @floatFromInt(idx + 2);
    const x_evict_arr = try sc.floats(x_evict, &.{ 1, @intCast(D) });
    for (extra_acts) |a_ev| {
        const want_ev = try std.testing.allocator.dupe(f32, x_evict);
        defer std.testing.allocator.free(want_ev);
        abl.projectRows(want_ev, D, a_ev.direction, a_ev.strength);
        const got_ev = try scopes.hostF32(try proj.project(&sc, x_evict_arr, a_ev));
        for (want_ev, got_ev) |wv, gv| try std.testing.expectApproxEqAbs(wv, gv, 1e-4);
    }
    // Re-query entry 0 after eviction by entry 4 to prove both lookup key and evicted-slot replacement.
    const want_e0 = try std.testing.allocator.dupe(f32, x_evict);
    defer std.testing.allocator.free(want_e0);
    abl.projectRows(want_e0, D, extra_acts[0].direction, extra_acts[0].strength);
    const got_e0 = try scopes.hostF32(try proj.project(&sc, x_evict_arr, extra_acts[0]));
    for (want_e0, got_e0) |wv, gv| try std.testing.expectApproxEqAbs(wv, gv, 1e-4);
}

test "adaptive TP shards DSpark stages, STQ experts, and markov_head matching full-width bit-for-bit" {
    try mlx_api.requireGpu();
    const was = mlx_api.engine.enabled;
    mlx_api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    if (!mlx_api.engine.matrixUnits()) return error.SkipZigTest;
    const s = mlx_api.engine.stream();
    const host = mlx_api.engine.enter(s);
    defer host.end();
    const t = std.testing;
    const alloc = t.allocator;
    const kernels = @import("dsv41_kernels.zig");
    var prng = std.Random.DefaultPrng.init(0xd5a41);
    const rand = prng.random();

    var src: [4]codec.Bank = undefined;
    var fixture: FixtureBanks = .{ .full = undefined };
    var made: usize = 0;
    defer for (0..made) |i| {
        fixture.full[i].deinit();
        codec.synth.freeBank(&src[i]);
    };
    for (&src, 0..) |*b, li| {
        b.* = try codec.synth.makeBank(rand, 128, 512, .{ 64, 48, 80 }, 2, 0.5, 0.125);
        errdefer codec.synth.freeBank(b);
        fixture.full[li] = try physicalBank(b.*, 0, 512, li % 2 == 1);
        made += 1;
    }
    var ds_src = try codec.synth.makeBank(rand, 128, 512, .{ 64, 48, 80 }, 2, 0.5, 0.125);
    defer codec.synth.freeBank(&ds_src);
    var ds_full = try physicalBank(ds_src, 0, 512, true);
    defer ds_full.deinit();
    var ds_stq_buf = [_]codec.Ragged{ds_full};

    var trunk = try codec.synth.makeBank(rand, 128, 512, .{ 64, 64, 64 }, 1, 0.5, 0.125);
    defer codec.synth.freeBank(&trunk);
    var grouped = try codec.synth.makeBank(rand, 128, 128, .{ 64, 64, 64 }, 4, 0.5, 0.125);
    defer codec.synth.freeBank(&grouped);
    const sink = try mlx_api.newData(&[_]f32{ 0, 1, 2, 3 }, &.{ 1, 4, 1 }, .float32);
    defer _ = mlx_api.mlx_array_free(sink);

    var layers: [5]W.Layer = @splat(std.mem.zeroes(W.Layer));
    for (&layers) |*ly| {
        ly.sink = sink;
        ly.wq_b = fixtureLin(trunk.gate);
        ly.wo_a = fixtureLin(grouped.gate);
        ly.wo_b = fixtureLin(trunk.down);
        ly.shared = .{ fixtureLin(trunk.gate), fixtureLin(trunk.up), fixtureLin(trunk.down) };
    }

    const vocab: usize = 512;
    const rank_dim: usize = 16;
    var mh_vals: [vocab * rank_dim]f16 = undefined;
    var me_vals: [vocab * rank_dim]f16 = undefined;
    for (&mh_vals) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 0.5);
    for (&me_vals) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 0.5);
    var lg_vals: [vocab]f32 = undefined;
    for (&lg_vals, 0..) |*v, i| v.* = (rand.float(f32) - 0.5) * 2.0 + @as(f32, @floatFromInt(i % 7)) * 0.01;
    var hout_vals: [128]f16 = undefined;
    for (&hout_vals) |*v| v.* = @floatCast(rand.float(f32) - 0.5);
    var cw_vals: [128 + rank_dim]f32 = undefined;
    for (&cw_vals) |*v| v.* = rand.float(f32) - 0.5;

    var base_sc = @import("dsv41_scope.zig").Scope.plain(alloc, s);
    defer base_sc.deinit();
    const mh_full = try base_sc.astype(try base_sc.keep(try mlx_api.newData(&mh_vals, &.{ vocab, rank_dim }, .float16)), .bfloat16);
    const me_full = try base_sc.astype(try base_sc.keep(try mlx_api.newData(&me_vals, &.{ vocab, rank_dim }, .float16)), .bfloat16);
    const lg_full = try base_sc.keep(try mlx_api.newData(&lg_vals, &.{ 1, vocab }, .float32));
    const hout = try base_sc.astype(try base_sc.keep(try mlx_api.newData(&hout_vals, &.{ 1, 128 }, .float16)), .bfloat16);
    const cw = try base_sc.keep(try mlx_api.newData(&cw_vals, &.{ 1, 128 + rank_dim }, .float32));
    const prev_tok = try base_sc.ints(&.{17}, &.{1});

    const full_step = try kernels.markovStepWith(&base_sc, lg_full, mh_full, me_full, prev_tok, hout, cw, 0, false);
    try mlx_api.check(mlx_api.mlx_array_eval(full_step.pick));
    const want_pick = (mlx_api.mlx_array_data_int32(full_step.pick) orelse return error.Unreadable)[0];

    const none: Arr = .{ .ctx = null };
    var m: M = .{
        .gpa = alloc,
        .s = s,
        .cfg = .{
            .dim = 128,
            .hc_mult = 4,
            .top_k = 1,
            .heads = 4,
            .o_groups = 4,
            .moe_inter = 512,
            .vocab = vocab,
            .head_dim = 128,
            .o_lora = 128,
            .layers = 4,
            .n_mtp = 1,
            .dspark = .{ .block = 5, .experts = 2, .top_k = 1, .rank = rank_dim },
        },
        .on_engine = true,
        .adaptive_tp = true,
        .act = .float16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = fixtureLin(trunk.gate),
        .layers = &layers,
        .norm = none,
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .dspark = .{
            .main_proj = .{ .w = none },
            .main_norm = none,
            .norm = none,
            .markov_embed = me_full,
            .markov_head = mh_full,
            .conf = cw,
            .banks = &.{},
            .stq = &ds_stq_buf,
        },
        .experts = .{ .hook = .{ .ctx = &fixture, .resident_views = .{ .bind = FixtureBanks.bind, .full_bank = FixtureBanks.bank, .warm = FixtureBanks.warm }, .apply = undefined, .lease = undefined, .release = undefined } },
    };
    defer {
        mode.releaseModes(&m);
        for (m.owned.items) |a| _ = mlx_api.mlx_array_free(a);
        m.owned.deinit(alloc);
    }

    try t.expect(mode.dsparkSharded(&m));
    var xvals: [6 * 128]f16 = undefined;
    for (&xvals) |*v| v.* = @floatCast(rand.float(f32) - 0.5);
    const ids = [_]u32{ 0, 1, 0, 1, 0, 1 };
    const scores: [6]f32 = @splat(1);
    const x6 = try base_sc.keep(try mlx_api.newData(&xvals, &.{ 6, 128 }, .float16));
    const pick6 = try base_sc.keep(try mlx_api.newData(&ids, &.{6}, .uint32));
    const wts6 = try base_sc.keep(try mlx_api.newData(&scores, &.{6}, .float32));

    for ([_]u32{ 2, 4 }) |size| {
        var packs: [4]Arr = undefined;
        var gsc = @import("dsv41_scope.zig").Scope.plain(alloc, s);
        defer gsc.deinit();
        for (0..size) |rank| {
            try mode.rebindTpMode(&m, @intCast(rank), size);
            const width: c_int = @intCast(512 / size);
            const lo: c_int = @as(c_int, @intCast(rank)) * width;
            var ds_phys = try physicalBank(ds_src, lo, lo + width, true);
            defer ds_phys.deinit();
            const ref = try gsc.keep(try routedOutput(&ds_phys, x6, pick6, wts6, 6));
            const got = try gsc.keep(try routedOutput(&m.dspark.?.stq[0], x6, pick6, wts6, 6));
            try sameOutput(ref, got);

            try t.expectEqual(@as(usize, m.vocab_hi - m.vocab_lo), @as(usize, @intCast(mlx_api.getShape(m.dspark.?.markov_head)[0])));
            const lg_shard = try gsc.slice(lg_full, 1, m.vocab_lo, m.vocab_hi);
            const step = try kernels.markovStepPack(&gsc, lg_shard, m.dspark.?.markov_head, me_full, prev_tok, hout, cw, 0, m.vocab_lo);
            packs[rank] = step.packed_pair;
        }
        const gathered = try gsc.concat(packs[0..size], 0);
        const global_pick = try kernels.markovPickGlobal(&gsc, gathered);
        try mlx_api.check(mlx_api.mlx_array_eval(global_pick));
        try t.expectEqual(want_pick, (mlx_api.mlx_array_data_int32(global_pick) orelse return error.Unreadable)[0]);
    }
    try mode.rebindTpMode(&m, 0, 1);
    try t.expect(m.dspark.?.stq.ptr == &ds_stq_buf);
    try t.expect(m.dspark.?.markov_head.ctx == mh_full.ctx);
}

test "adaptive TP shards non-divisible DSpark dims, fused shared+routed output, attention projections, and prewarms DSpark safely" {
    try mlx_api.requireGpu();
    const was = mlx_api.engine.enabled;
    mlx_api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    if (!mlx_api.engine.matrixUnits()) return error.SkipZigTest;
    const s = mlx_api.engine.stream();
    const host = mlx_api.engine.enter(s);
    defer host.end();
    const t = std.testing;
    const alloc = t.allocator;
    const kernels = @import("dsv41_kernels.zig");
    var prng = std.Random.DefaultPrng.init(0xd5a42);
    const rand = prng.random();

    // Non-divisible by 4 in 128-channel grains: 640 = 5 * 128 -> TP4 shards [256, 128, 128, 128], TP2 shards [384, 256].
    const inter_full: u32 = 640;
    const vocab: usize = 640;
    const rank_dim: usize = 16;

    var src: [4]codec.Bank = undefined;
    var fixture: FixtureBanks = .{ .full = undefined };
    var made: usize = 0;
    defer for (0..made) |i| {
        fixture.full[i].deinit();
        codec.synth.freeBank(&src[i]);
    };
    for (&src, 0..) |*b, li| {
        b.* = try codec.synth.makeBank(rand, 128, inter_full, .{ 64, 48, 80 }, 2, 0.5, 0.125);
        errdefer codec.synth.freeBank(b);
        fixture.full[li] = try physicalBank(b.*, 0, @intCast(inter_full), li % 2 == 1);
        made += 1;
    }
    var ds_src = try codec.synth.makeBank(rand, 128, inter_full, .{ 64, 48, 80 }, 2, 0.5, 0.125);
    defer codec.synth.freeBank(&ds_src);
    var ds_full = try physicalBank(ds_src, 0, @intCast(inter_full), true);
    defer ds_full.deinit();
    var ds_stq_buf = [_]codec.Ragged{ds_full};

    var shared_bank = try codec.synth.makeBank(rand, 128, inter_full, .{ 64, 64, 64 }, 1, 0.5, 0.125);
    defer codec.synth.freeBank(&shared_bank);
    var attn_bank = try codec.synth.makeBank(rand, 128, 512, .{ 64, 64, 64 }, 1, 0.5, 0.125);
    defer codec.synth.freeBank(&attn_bank);
    var grouped = try codec.synth.makeBank(rand, 128, 128, .{ 64, 64, 64 }, 4, 0.5, 0.125);
    defer codec.synth.freeBank(&grouped);
    const sink = try mlx_api.newData(&[_]f32{ 0.25, 1.5, -0.75, 2.0 }, &.{ 1, 4, 1 }, .float32);
    defer _ = mlx_api.mlx_array_free(sink);

    // Leave `gate_w`, `gate_bias`, `hc_ffn.fn_w` zeroed on purpose to verify `prewarmAdaptivePsos` does not panic OOB.
    var layers: [5]W.Layer = @splat(std.mem.zeroes(W.Layer));
    for (&layers) |*ly| {
        ly.sink = sink;
        ly.wq_b = fixtureLin(attn_bank.gate);
        ly.wo_a = fixtureLin(grouped.gate);
        ly.wo_b = fixtureLin(attn_bank.down);
        ly.shared = .{ fixtureLin(shared_bank.gate), fixtureLin(shared_bank.up), fixtureLin(shared_bank.down) };
    }

    var mh_vals: [vocab * rank_dim]f16 = undefined;
    var me_vals: [vocab * rank_dim]f16 = undefined;
    for (&mh_vals) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 0.5);
    for (&me_vals) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 0.5);
    var lg_vals: [vocab]f32 = undefined;
    for (&lg_vals, 0..) |*v, i| v.* = (rand.float(f32) - 0.5) * 2.0 + @as(f32, @floatFromInt(i % 11)) * 0.01;
    var hout_vals: [128]f16 = undefined;
    for (&hout_vals) |*v| v.* = @floatCast(rand.float(f32) - 0.5);
    var cw_vals: [128 + rank_dim]f32 = undefined;
    for (&cw_vals) |*v| v.* = rand.float(f32) - 0.5;

    var base_sc = @import("dsv41_scope.zig").Scope.plain(alloc, s);
    defer base_sc.deinit();
    const mh_full = try base_sc.astype(try base_sc.keep(try mlx_api.newData(&mh_vals, &.{ vocab, rank_dim }, .float16)), .bfloat16);
    const me_full = try base_sc.astype(try base_sc.keep(try mlx_api.newData(&me_vals, &.{ vocab, rank_dim }, .float16)), .bfloat16);
    const lg_full = try base_sc.keep(try mlx_api.newData(&lg_vals, &.{ 1, vocab }, .float32));
    const hout = try base_sc.astype(try base_sc.keep(try mlx_api.newData(&hout_vals, &.{ 1, 128 }, .float16)), .bfloat16);
    const cw = try base_sc.keep(try mlx_api.newData(&cw_vals, &.{ 1, 128 + rank_dim }, .float32));
    const prev_tok = try base_sc.ints(&.{23}, &.{1});

    const full_step = try kernels.markovStepWith(&base_sc, lg_full, mh_full, me_full, prev_tok, hout, cw, 0, false);
    try mlx_api.check(mlx_api.mlx_array_eval(full_step.pick));
    const want_pick = (mlx_api.mlx_array_data_int32(full_step.pick) orelse return error.Unreadable)[0];

    const none: Arr = .{ .ctx = null };
    var m: M = .{
        .gpa = alloc,
        .s = s,
        .cfg = .{
            .dim = 128,
            .hc_mult = 4,
            .top_k = 1,
            .heads = 4,
            .o_groups = 4,
            .moe_inter = inter_full,
            .vocab = vocab,
            .head_dim = 128,
            .o_lora = 128,
            .layers = 4,
            .n_mtp = 1,
            .dspark = .{ .block = 5, .experts = 2, .top_k = 1, .rank = rank_dim },
        },
        .on_engine = true,
        .adaptive_tp = true,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = fixtureLin(shared_bank.gate),
        .layers = &layers,
        .norm = none,
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .dspark = .{
            .main_proj = .{ .w = none },
            .main_norm = none,
            .norm = none,
            .markov_embed = me_full,
            .markov_head = mh_full,
            .conf = cw,
            .banks = &.{},
            .stq = &ds_stq_buf,
        },
        .experts = .{ .hook = .{ .ctx = &fixture, .resident_views = .{ .bind = FixtureBanks.bind, .full_bank = FixtureBanks.bank, .warm = FixtureBanks.warm }, .apply = undefined, .lease = undefined, .release = undefined } },
    };
    defer {
        mode.releaseModes(&m);
        for (m.owned.items) |a| _ = mlx_api.mlx_array_free(a);
        m.owned.deinit(alloc);
    }

    // Must not panic OOB on null `gate_w`/`hc_ffn.fn_w`/`gate_bias` and must visit all 7 views.
    try mode.prewarmAdaptivePsos(&m);
    try t.expectEqual(@as(usize, 7), fixture.warm_visits);

    var xvals: [6 * 128]f16 = undefined;
    for (&xvals) |*v| v.* = @floatCast(rand.float(f32) - 0.5);
    var wob_vals: [6 * 512]f16 = undefined;
    for (&wob_vals) |*v| v.* = @floatCast(rand.float(f32) - 0.5);
    var woa_vals: [4 * 6 * 128]f16 = undefined;
    for (&woa_vals) |*v| v.* = @floatCast(rand.float(f32) - 0.5);
    const ids = [_]u32{ 0, 1, 0, 1, 0, 1 };
    const scores: [6]f32 = @splat(1);
    const x6 = try base_sc.keep(try mlx_api.newData(&xvals, &.{ 6, 128 }, .float16));
    const bf6 = try base_sc.astype(x6, .bfloat16);
    const wob_full = try base_sc.keep(try mlx_api.newData(&wob_vals, &.{ 6, 512 }, .float16));
    const woa_full = try base_sc.keep(try mlx_api.newData(&woa_vals, &.{ 4, 6, 128 }, .float16));
    const pick6 = try base_sc.keep(try mlx_api.newData(&ids, &.{6}, .uint32));
    const wts6 = try base_sc.keep(try mlx_api.newData(&scores, &.{6}, .float32));

    for ([_]u32{ 2, 4 }) |size| {
        var packs: [4]Arr = undefined;
        var gsc = @import("dsv41_scope.zig").Scope.plain(alloc, s);
        defer gsc.deinit();
        for (0..size) |rank| {
            const geo = try mode.geometry(.{ .rank = @intCast(rank), .size = size }, 4, 4, inter_full, vocab);
            try mode.rebindTpMode(&m, @intCast(rank), size);

            const ilo: c_int = @intCast(geo.inter.lo);
            const ihi: c_int = @intCast(geo.inter.hi);
            var ds_phys = try physicalBank(ds_src, ilo, ihi, true);
            defer ds_phys.deinit();
            var shared_ref = try physicalBank(shared_bank, ilo, ihi, false);
            defer shared_ref.deinit();

            const ds_ly = &m.layers[m.cfg.layers];
            const se = W.sharedBank(ds_ly).?;
            try sameOutput(try gsc.keep(try routedOutput(&ds_phys, x6, pick6, wts6, 6)), try gsc.keep(try routedOutput(&m.dspark.?.stq[0], x6, pick6, wts6, 6)));
            const fused_ref = try gsc.keep(try fusedOutput(&ds_phys, .{ .bank = shared_ref.views[0], .dec = se.dec }, bf6, pick6, wts6, 6));
            const fused_got = try gsc.keep(try fusedOutput(&m.dspark.?.stq[0], se, bf6, pick6, wts6, 6));
            try mlx_api.check(mlx_api.mlx_array_eval(fused_ref));
            try mlx_api.check(mlx_api.mlx_array_eval(fused_got));
            try t.expectEqualSlices(c_int, mlx_api.getShape(fused_ref), mlx_api.getShape(fused_got));
            const f_cnt = mlx_api.mlx_array_size(fused_ref);
            const f_a = mlx_api.mlx_array_data_float32(fused_ref) orelse return error.Unreadable;
            const f_b = mlx_api.mlx_array_data_float32(fused_got) orelse return error.Unreadable;
            try t.expectEqualSlices(f32, f_a[0..f_cnt], f_b[0..f_cnt]);

            // Verify sharded DSpark attention layer (`sink`, `wq_b`, `wo_a`, `wo_b`).
            const hlo: c_int = @intCast(geo.groups.lo);
            const hhi: c_int = @intCast(geo.groups.hi);
            const sink_ref = try gsc.keep(try physicalSlice(sink, 1, hlo, hhi));
            try sameOutput(sink_ref, ds_ly.sink);

            var attn_ref = try physicalBank(attn_bank, hlo * 128, hhi * 128, false);
            defer attn_ref.deinit();
            try sameOutput(try fixtureLin(attn_ref.views[0].gate).stq.?.apply(&gsc, x6), try ds_ly.wq_b.stq.?.apply(&gsc, x6));
            const wob_in = try gsc.slice(wob_full, 1, @intCast(hlo * 128), @intCast(hhi * 128));
            try sameOutput(try fixtureLin(attn_ref.views[0].down).stq.?.apply(&gsc, wob_in), try ds_ly.wo_b.stq.?.apply(&gsc, wob_in));

            const woa_in = try gsc.slice(woa_full, 0, @intCast(hlo), @intCast(hhi));
            const woa_ref_p: codec.Proj = .{
                .trellis = try gsc.keep(try physicalSlice(grouped.gate.trellis, 0, hlo, hhi)),
                .suh = try gsc.keep(try physicalSlice(grouped.gate.suh, 0, hlo, hhi)),
                .svh = try gsc.keep(try physicalSlice(grouped.gate.svh, 0, hlo, hhi)),
            };
            try sameOutput(try fixtureLin(woa_ref_p).stq.?.applyGrouped(&gsc, woa_in), try ds_ly.wo_a.stq.?.applyGrouped(&gsc, woa_in));

            // Non-divisible vocab shard for `markov_head`.
            try t.expectEqual(@as(usize, geo.vocab.hi - geo.vocab.lo), @as(usize, @intCast(mlx_api.getShape(m.dspark.?.markov_head)[0])));
            const lg_shard = try gsc.slice(lg_full, 1, geo.vocab.lo, geo.vocab.hi);
            const step = try kernels.markovStepPack(&gsc, lg_shard, m.dspark.?.markov_head, me_full, prev_tok, hout, cw, 0, geo.vocab.lo);
            packs[rank] = step.packed_pair;
        }
        const gathered = try gsc.concat(packs[0..size], 0);
        const global_pick = try kernels.markovPickGlobal(&gsc, gathered);
        try mlx_api.check(mlx_api.mlx_array_eval(global_pick));
        try t.expectEqual(want_pick, (mlx_api.mlx_array_data_int32(global_pick) orelse return error.Unreadable)[0]);
    }
    try mode.rebindTpMode(&m, 0, 1);
}

test "adaptive TP prewarm warms DSpark segFfnIn, attnDsparkNax[_ride], and sharded Markov PSOs with zero late compiles" {
    try mlx_api.requireGpu();
    const was = mlx_api.engine.enabled;
    mlx_api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    if (!mlx_api.engine.matrixUnits()) return error.SkipZigTest;
    const s = mlx_api.engine.stream();
    const host = mlx_api.engine.enter(s);
    defer host.end();
    const t = std.testing;
    const alloc = t.allocator;

    var sc = @import("dsv41_scope.zig").Scope.plain(alloc, s);
    defer sc.deinit();

    const dim: usize = 512;
    const hc: usize = 4;
    const mix: usize = (2 + hc) * hc;
    const main_experts: usize = 16;
    const experts: usize = 8;
    const rank_dim: usize = 16;
    const local_vocab: usize = 256;

    var layers: [2]W.Layer = @splat(std.mem.zeroes(W.Layer));
    const main_ly = &layers[0];
    main_ly.gate_w = try sc.zeros(&.{ main_experts, dim }, .bfloat16);
    main_ly.gate_bias = try sc.zeros(&.{main_experts}, .float32);
    main_ly.ffn_norm = try sc.zeros(&.{dim}, .bfloat16);
    main_ly.hc_ffn = .{
        .fn_w = try sc.zeros(&.{ mix, hc * dim }, .float32),
        .scale = try sc.zeros(&.{3}, .float32),
        .base = try sc.zeros(&.{mix}, .float32),
    };
    const ds_ly = &layers[1];
    ds_ly.sink = try sc.zeros(&.{ 1, 64, 1 }, .float32);
    ds_ly.gate_w = try sc.zeros(&.{ experts, dim }, .bfloat16);
    ds_ly.gate_bias = try sc.zeros(&.{experts}, .float32);
    ds_ly.ffn_norm = try sc.zeros(&.{dim}, .bfloat16);
    ds_ly.hc_ffn = .{
        .fn_w = try sc.zeros(&.{ mix, hc * dim }, .float32),
        .scale = try sc.zeros(&.{3}, .float32),
        .base = try sc.zeros(&.{mix}, .float32),
    };
    var ds_stq = [_]codec.Ragged{std.mem.zeroes(codec.Ragged)};

    const none: Arr = .{ .ctx = null };
    var m: M = .{
        .gpa = alloc,
        .s = s,
        .cfg = .{
            .dim = dim,
            .hc_mult = hc,
            .hc_iters = 20,
            .experts = main_experts,
            .top_k = 6,
            .heads = 64,
            .o_groups = 8,
            .moe_inter = 512,
            .vocab = 512,
            .head_dim = 256,
            .rope_dim = 64,
            .o_lora = 128,
            .layers = 1,
            .n_mtp = 1,
            .dspark = .{ .block = 5, .experts = experts, .top_k = 1, .rank = rank_dim },
        },
        .on_engine = true,
        .adaptive_tp = true,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .layers = &layers,
        .norm = none,
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .vocab_lo = 0,
        .vocab_hi = local_vocab,
        .head_plan = (try mode.geometry(.{ .rank = 0, .size = 2 }, 64, 8, 512, 512)).plan,
        .dspark = .{
            .main_proj = .{ .w = none },
            .main_norm = none,
            .norm = none,
            .markov_embed = try sc.zeros(&.{ 512, rank_dim }, .bfloat16),
            .markov_head = try sc.zeros(&.{ local_vocab, rank_dim }, .bfloat16),
            .conf = try sc.zeros(&.{ 1, dim + rank_dim }, .float32),
            .banks = &.{},
            .stq = &ds_stq,
        },
    };

    try mode.warmDsparkSegFfnIn(&m);
    var seen_og: [7]u32 = undefined;
    var seen_og_n: usize = 0;
    var warmed_markov = false;
    for ([_]struct { heads: u32, og: u32 }{ .{ .heads = 64, .og = 8 }, .{ .heads = 32, .og = 4 }, .{ .heads = 16, .og = 2 } }) |view| {
        m.cfg.heads = view.heads;
        m.cfg.o_groups = view.og;
        try mode.warmDsparkSlotKernels(&m, &seen_og, &seen_og_n, &warmed_markov);
    }
    try t.expectEqual(@as(usize, 3), seen_og_n);
    try t.expect(warmed_markov);

    // Re-running under `seal(true)` for sharded TP4 (`heads=16, o_groups=2`) must produce 0 late PSOs,
    // including explicit `segFfnIn` calls for DSpark (`HAS_MAP=0`, rows 1..8) and main layers (`HAS_MAP=1`, rows 1..8).
    const late0 = mlx_api.engine.latePipelines();
    mlx_api.engine.seal(true);
    defer mlx_api.engine.seal(false);
    m.cfg.heads = 16;
    m.cfg.o_groups = 2;
    seen_og_n = 0;
    warmed_markov = false;
    try mode.warmDsparkSegFfnIn(&m);
    try mode.warmDsparkSlotKernels(&m, &seen_og, &seen_og_n, &warmed_markov);

    const kernels = @import("dsv41_kernels.zig");
    const eps = try kernels.hcEps(&sc, m.cfg.eps, m.cfg.hc_eps);
    const main_map = try sc.zeros(&.{@intCast(main_experts)}, .int32);
    for (1..9) |rows| {
        const x = try sc.zeros(&.{ @intCast(rows), @intCast(hc), @intCast(dim) }, .bfloat16);
        const y = try sc.zeros(&.{ @intCast(rows), @intCast(dim) }, .bfloat16);
        const sa = kernels.HcSplit{
            .pre = try sc.zeros(&.{ @intCast(rows), @intCast(hc) }, .float32),
            .post = try sc.zeros(&.{ @intCast(rows), @intCast(hc) }, .float32),
            .comb = try sc.zeros(&.{ @intCast(rows), @intCast(hc), @intCast(hc) }, .float32),
        };
        {
            const ds_sfi = try kernels.segFfnIn(&sc, x, y, sa, .{ .fn_w = ds_ly.hc_ffn.fn_w, .scale = ds_ly.hc_ffn.scale, .base = ds_ly.hc_ffn.base }, ds_ly.ffn_norm, ds_ly.gate_w, ds_ly.gate_bias, m.cfg.dspark.top_k, false, m.cfg.route_scale, m.cfg.hc_iters, eps, mlx_api.mlx_array_new());
            const ev = mlx_api.mlx_vector_array_new();
            defer _ = mlx_api.mlx_vector_array_free(ev);
            try mlx_api.check(mlx_api.mlx_vector_array_append_value(ev, ds_sfi.x1));
            try mlx_api.check(mlx_api.mlx_vector_array_append_value(ev, ds_sfi.h2));
            try mlx_api.check(mlx_api.mlx_vector_array_append_value(ev, ds_sfi.split.pre));
            try mlx_api.check(mlx_api.mlx_vector_array_append_value(ev, ds_sfi.routes.wts));
            try mlx_api.check(mlx_api.mlx_eval(ev));
        }
        const main_sfi = try kernels.segFfnIn(&sc, x, y, sa, .{ .fn_w = main_ly.hc_ffn.fn_w, .scale = main_ly.hc_ffn.scale, .base = main_ly.hc_ffn.base }, main_ly.ffn_norm, main_ly.gate_w, main_ly.gate_bias, m.cfg.top_k, m.cfg.norm_topk and m.cfg.top_k > 1, m.cfg.route_scale, m.cfg.hc_iters, eps, main_map);
        const ev = mlx_api.mlx_vector_array_new();
        defer _ = mlx_api.mlx_vector_array_free(ev);
        try mlx_api.check(mlx_api.mlx_vector_array_append_value(ev, main_sfi.x1));
        try mlx_api.check(mlx_api.mlx_vector_array_append_value(ev, main_sfi.h2));
        try mlx_api.check(mlx_api.mlx_vector_array_append_value(ev, main_sfi.split.pre));
        try mlx_api.check(mlx_api.mlx_vector_array_append_value(ev, main_sfi.routes.wts));
        try mlx_api.check(mlx_api.mlx_eval(ev));
    }
    try t.expectEqual(late0, mlx_api.engine.latePipelines());
}
