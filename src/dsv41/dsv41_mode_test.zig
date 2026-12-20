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
        // 91 covers 2..16, 17..64 projectRowsI8, 65+ dense GEMM, linearGroupedRows, and fires the 32 MiB warmTrunkRows flush on wo_a.
        .joined_rows_cap = 91,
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
            var check_wq: [12]bool = undefined;
            var n_checks: usize = 0;
            var svh_checks: [3][2]Arr = undefined;
            var n_svh: usize = 0;
            var ev_batch: [80]Arr = undefined;
            var n_ev: usize = 0;
            for (&src, active, 0..) |b, *rb, li| {
                for (0..3) |pi| try t.expect(rb.trellis[pi].ctx == fixture.full[li].trellis[pi].ctx);
                if (li > 0) {
                    const q = m.layers[li].wq_b.stq.?;
                    const q0 = m.layers[0].wq_b.stq.?;
                    try t.expect(q.geo == null);
                    try t.expect(q.p.trellis.ctx == q0.p.trellis.ctx);
                    try t.expect(q.p.suh.ctx == q0.p.suh.ctx);
                    try t.expect(std.meta.eql(q.p.columns, q0.p.columns));
                    if (n_svh == 0) {
                        ev_batch[n_ev] = q0.p.svh;
                        n_ev += 1;
                    }
                    ev_batch[n_ev] = q.p.svh;
                    n_ev += 1;
                    svh_checks[n_svh] = .{ q0.p.svh, q.p.svh };
                    n_svh += 1;
                }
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
                    ev_batch[n_ev] = ref;
                    ev_batch[n_ev + 1] = actual;
                    ev_batch[n_ev + 2] = fused_ref;
                    ev_batch[n_ev + 3] = fused;
                    n_ev += 4;
                    if (li == 0) {
                        const projected = try m.layers[li].wq_b.stq.?.apply(&sc, x);
                        const expected = try fixtureLin(shared_ref.views[0].gate).stq.?.apply(&sc, x);
                        checks[n_checks] = .{ ref, actual, fused_ref, fused, expected, projected };
                        ev_batch[n_ev] = expected;
                        ev_batch[n_ev + 1] = projected;
                        n_ev += 2;
                        check_wq[n_checks] = true;
                    } else {
                        checks[n_checks] = .{ ref, actual, fused_ref, fused, ref, ref };
                        check_wq[n_checks] = false;
                    }
                    n_checks += 1;
                }
            }
            const ev_vec = mlx_api.mlx_vector_array_new_data(&ev_batch, n_ev);
            defer _ = mlx_api.mlx_vector_array_free(ev_vec);
            try mlx_api.check(mlx_api.mlx_eval(ev_vec));
            for (checks[0..n_checks], check_wq[0..n_checks]) |ch, has_wq| {
                try sameOutputEvaluated(ch[0], ch[1]);
                const a = mlx_api.mlx_array_data_float32(ch[2]) orelse return error.Unreadable;
                const bvals = mlx_api.mlx_array_data_float32(ch[3]) orelse return error.Unreadable;
                try t.expectEqualSlices(c_int, mlx_api.getShape(ch[2]), mlx_api.getShape(ch[3]));
                const count = mlx_api.mlx_array_size(ch[2]);
                try t.expectEqualSlices(f32, a[0..count], bvals[0..count]);
                if (has_wq) try sameOutputEvaluated(ch[4], ch[5]);
            }
            for (svh_checks[0..n_svh]) |sv| try sameOutputEvaluated(sv[0], sv[1]);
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
    defer proj.clearDirCache();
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

test "ablation projection kernel covers cached tail, uncached/non-vec4, 3D, 0-row, and legacy MLX GPU stream" {
    const mlx = @import("../mlx.zig");
    const proj = @import("dsv41_projection.zig");
    const abl = @import("../ablation.zig");
    const scopes = @import("dsv41_scope.zig");
    const t = std.testing;
    const alloc = t.allocator;
    try mlx.requireGpu();

    // (a) cached=true with extra > 0 (D = 4, 68, 5124), (b) cached=false with n_iters > 8 (D = 8196)
    // and TG > 32, (D & 3) != 0 (D = 67), (c) 3D [L, hc, D] and 0-row [0, D] shapes on Cooler.
    {
        const was = mlx.engine.enabled;
        mlx.engine.enabled = true;
        defer @import("../test_support.zig").restoreEngine(was);
        defer proj.clearDirCache();
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        var sc = scopes.Scope.plain(alloc, s);
        defer sc.deinit();

        var prng = std.Random.DefaultPrng.init(0xab1a_1296);
        const rand = prng.random();

        const cases = [_]struct { d: usize, rows: usize }{
            .{ .d = 4, .rows = 3 },
            .{ .d = 68, .rows = 2 },
            .{ .d = 5124, .rows = 2 },
            .{ .d = 8196, .rows = 2 },
            .{ .d = 67, .rows = 3 },
        };
        for (cases, 0..) |cs, ci| {
            const dir_buf = try alloc.alloc(f32, cs.d);
            defer alloc.free(dir_buf);
            var norm2: f64 = 0;
            for (dir_buf) |*v| {
                const x = rand.floatNorm(f32);
                v.* = x;
                norm2 += @as(f64, x) * @as(f64, x);
            }
            const inv: f32 = @floatCast(1.0 / @sqrt(norm2));
            for (dir_buf) |*v| v.* *= inv;

            const x_buf = try alloc.alloc(f32, cs.rows * cs.d);
            defer alloc.free(x_buf);
            for (x_buf) |*v| v.* = (rand.float(f32) - 0.5) * 4.0;
            const want = try alloc.dupe(f32, x_buf);
            defer alloc.free(want);
            const active: abl.Active = .{ .direction = dir_buf, .strength = 0.8, .hash = 0x3000 + ci, .profile_idx = 0 };
            abl.projectRows(want, cs.d, dir_buf, active.strength);

            for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
                const x_arr = try sc.astype(try sc.floats(x_buf, &.{ @intCast(cs.rows), @intCast(cs.d) }), dt);
                const out = try proj.project(&sc, x_arr, active);
                try t.expectEqualSlices(c_int, &.{ @intCast(cs.rows), @intCast(cs.d) }, mlx.getShape(out));
                try t.expectEqual(dt, mlx.mlx_array_dtype(out));
                const got = try scopes.hostF32(try sc.astype(out, .float32));
                const tol: f32 = if (dt == .float32) 1e-4 else 6e-2;
                for (want, got) |wv, gv| try t.expectApproxEqAbs(wv, gv, tol);
            }
        }

        // (c) 3D [L, hc, D] shape.
        {
            const L: usize = 2;
            const hc: usize = 4;
            const D3: usize = 68;
            const dir3 = try alloc.alloc(f32, D3);
            defer alloc.free(dir3);
            @memset(dir3, 0);
            dir3[0] = 0.6;
            dir3[67] = -0.8;
            const x3 = try alloc.alloc(f32, L * hc * D3);
            defer alloc.free(x3);
            for (x3, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 13)) - 6)) * 0.5;
            const want3 = try alloc.dupe(f32, x3);
            defer alloc.free(want3);
            const act3: abl.Active = .{ .direction = dir3, .strength = 0.75, .hash = 0x3100, .profile_idx = 0 };
            abl.projectRows(want3, D3, dir3, act3.strength);
            const x3_arr = try sc.floats(x3, &.{ @intCast(L), @intCast(hc), @intCast(D3) });
            const out3 = try proj.project(&sc, x3_arr, act3);
            try t.expectEqualSlices(c_int, &.{ @intCast(L), @intCast(hc), @intCast(D3) }, mlx.getShape(out3));
            const got3 = try scopes.hostF32(out3);
            for (want3, got3) |wv, gv| try t.expectApproxEqAbs(wv, gv, 1e-4);
        }

        // (c) 0-row [0, D] shape.
        {
            const dir0 = [_]f32{ 1, 0, 0, 0 };
            const act0: abl.Active = .{ .direction = &dir0, .strength = 1.0, .hash = 0x3200, .profile_idx = 0 };
            const x0 = try sc.zeros(&.{ 0, 4 }, .bfloat16);
            const out0 = try proj.project(&sc, x0, act0);
            try t.expectEqualSlices(c_int, &.{ 0, 4 }, mlx.getShape(out0));
            try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(out0));
            try t.expectEqual(@as(usize, 0), mlx.mlx_array_size(out0));
        }
    }

    // (d) Legacy MLX GPU stream at D = 4, rows = 1 (exercises VEC_LOAD_HEADER / constant address space).
    {
        const was = mlx.engine.enabled;
        mlx.engine.enabled = false;
        defer @import("../test_support.zig").restoreEngine(was);
        defer proj.clearDirCache();
        const s_mlx = mlx.gpuStream();
        try t.expect(!mlx.engine.isStream(s_mlx));
        try t.expect(mlx.streamIsGpu(s_mlx));
        var sc_mlx = scopes.Scope.plain(alloc, s_mlx);
        defer sc_mlx.deinit();

        const dir4 = [_]f32{ 0.5, -0.5, 0.5, -0.5 };
        const x4 = [_]f32{ 3.0, -1.0, 2.0, -4.0 };
        var want4 = x4;
        const act4: abl.Active = .{ .direction = &dir4, .strength = 0.75, .hash = 0x3300, .profile_idx = 0 };
        abl.projectRows(&want4, 4, &dir4, act4.strength);

        for ([_]mlx.mlx_dtype{ .float32, .bfloat16, .float16 }) |dt| {
            const x_dt = try sc_mlx.astype(try sc_mlx.floats(&x4, &.{ 1, 4 }), dt);
            const out = try proj.project(&sc_mlx, x_dt, act4);
            try t.expectEqualSlices(c_int, &.{ 1, 4 }, mlx.getShape(out));
            const got = try scopes.hostF32(try sc_mlx.astype(out, .float32));
            const tol: f32 = if (dt == .float32) 1e-4 else 5e-2;
            for (want4, got) |wv, gv| try t.expectApproxEqAbs(wv, gv, tol);
        }
    }
}

test "ablation dir_cache isolates MLX vs Cooler sides and hits read-only under narrow/wide arenas" {
    const mlx = @import("../mlx.zig");
    const proj = @import("dsv41_projection.zig");
    const abl = @import("../ablation.zig");
    const scopes = @import("dsv41_scope.zig");
    const core = @import("../tensor/core.zig");
    const plan_api = @import("../tensor/plan/plan_api.zig");
    const t = std.testing;
    const alloc = t.allocator;
    try mlx.requireGpu();

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    defer proj.clearDirCache();

    proj.clearDirCache();
    try t.expectEqual(@as(usize, 0), proj.dirCacheCountForTest(0));
    try t.expectEqual(@as(usize, 0), proj.dirCacheCountForTest(1));

    const dir_a = [_]f32{ 0.6, 0.8, 0.0, 0.0 };
    const dir_b = [_]f32{ 0.0, 0.0, 0.6, 0.8 };
    const act_a: abl.Active = .{ .direction = &dir_a, .strength = 0.5, .hash = 0x4001, .profile_idx = 0 };
    const act_b: abl.Active = .{ .direction = &dir_b, .strength = 0.5, .hash = 0x4002, .profile_idx = 1 };

    // Populate side 0 (MLX) while engine.active is false.
    {
        try t.expect(!mlx.engine.active);
        const s_mlx = mlx.gpuStream();
        var sc0 = scopes.Scope.plain(alloc, s_mlx);
        defer sc0.deinit();
        const d0 = try proj.directionArray(&sc0, act_a);
        try t.expect(!mlx.engine.isOurs(d0));
        try t.expectEqual(@as(usize, 1), proj.dirCacheCountForTest(0));
        try t.expectEqual(@as(usize, 0), proj.dirCacheCountForTest(1));
    }

    // Populate side 1 (Cooler engine) and verify dropSide(1) never touches side 0 or triggers mlx.rest_breaks.
    const s_eng = mlx.engine.stream();
    {
        const host = mlx.engine.enter(s_eng);
        defer host.end();
        try proj.warmDirection(s_eng, act_a);
        try t.expectEqual(@as(usize, 1), proj.dirCacheCountForTest(0));
        try t.expectEqual(@as(usize, 1), proj.dirCacheCountForTest(1));

        const was_rest = mlx.engine.mlx_at_rest.on.swap(true, .acq_rel);
        defer mlx.engine.mlx_at_rest.on.store(was_rest, .release);
        const breaks0 = mlx.rest_breaks.load(.monotonic);
        proj.dropSide(1);
        try t.expectEqual(breaks0, mlx.rest_breaks.load(.monotonic));
        try t.expectEqual(@as(usize, 1), proj.dirCacheCountForTest(0));
        try t.expectEqual(@as(usize, 0), proj.dirCacheCountForTest(1));
    }

    // Re-populate side 1, then dropSide(0) and verify side 1 stays intact.
    {
        const host = mlx.engine.enter(s_eng);
        defer host.end();
        try proj.warmDirection(s_eng, act_a);
        try t.expectEqual(@as(usize, 1), proj.dirCacheCountForTest(0));
        try t.expectEqual(@as(usize, 1), proj.dirCacheCountForTest(1));
    }
    proj.dropSide(0);
    try t.expectEqual(@as(usize, 0), proj.dirCacheCountForTest(0));
    try t.expectEqual(@as(usize, 1), proj.dirCacheCountForTest(1));

    // Under live .narrow and .wide arenas: pre-warmed act_a hits read-only (zero arena stores),
    // uncached act_b falls back to arena allocation without inserting into dir_cache (zero PlanEscape).
    {
        const host = mlx.engine.enter(s_eng);
        defer host.end();
        try core.arenaFor(.{ .g = 4 << 20, .h = 1 << 20, .guard = 256 });
        defer core.arenaRelease() catch {};

        for ([_]plan_api.Mode{ .narrow, .wide }) |m_mode| {
            if (m_mode == .narrow) try core.beginNarrow() else try core.beginWide();
            var open = true;
            errdefer if (open) {
                if (m_mode == .narrow) core.abortNarrow() else core.abortWide();
            };
            {
                var sc_a = scopes.Scope.plain(alloc, s_eng);
                defer sc_a.deinit();
                const st0 = core.stats();
                const hit = try proj.directionArray(&sc_a, act_a);
                const st1 = core.stats();
                try t.expect(core.of(hit).store.origin == .pool);
                try t.expectEqual(st0.arena_asks, st1.arena_asks);
                try t.expectEqual(st0.wide_asks, st1.wide_asks);
                try t.expectEqual(@as(usize, 1), proj.dirCacheCountForTest(1));

                const miss = try proj.directionArray(&sc_a, act_b);
                try t.expect(core.of(miss).store.origin == .arena);
                try t.expectEqual(@as(usize, 1), proj.dirCacheCountForTest(1));
                const got_b = try scopes.hostF32(miss);
                try t.expectEqualSlices(f32, &dir_b, got_b);
            }
            open = false;
            if (m_mode == .narrow) try core.endNarrow() else try core.endWide();
        }

        // Under .dry recording: cache is bypassed completely even for cached act_a.
        var rec = plan_api.Recorder.begin(alloc);
        defer rec.deinit();
        var drv: plan_api.Driver = .{ .gpa = alloc };
        defer drv.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &drv, .fill = .zeros } }, &rec);
        defer core.endRecording() catch {};
        var sc_dry = scopes.Scope.plain(alloc, s_eng);
        defer sc_dry.deinit();
        const dry_dir = try proj.directionArray(&sc_dry, act_a);
        try t.expect(core.of(dry_dir).store.origin == .dry);
        try t.expectEqual(@as(usize, 1), proj.dirCacheCountForTest(1));
    }
}

test "ablation RideSplit with allow_expand=false preserves TP1 decode, joined, and DSpark parity" {
    const mlx = @import("../mlx.zig");
    const proj = @import("dsv41_projection.zig");
    const abl = @import("../ablation.zig");
    const scopes = @import("dsv41_scope.zig");
    const mla = @import("dsv41_mla.zig");
    const kernels = @import("dsv41_kernels.zig");
    const qat = @import("dsv41_qat.zig");
    const store = @import("dsv41_store.zig");
    const cfg_mod = @import("dsv41_config.zig");
    const t = std.testing;
    const alloc = t.allocator;
    try mlx.requireGpu();

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    defer proj.clearDirCache();
    if (!mlx.engine.matrixUnits()) return error.SkipZigTest;
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();

    var sc = scopes.Scope.plain(alloc, s);
    defer sc.deinit();

    const D: usize = 128;
    const hc: usize = 4;
    const H: usize = 16;
    const hd: usize = 256;
    const rd: usize = 64;
    const og: usize = 4;
    const q_lora: usize = 128;
    const o_lora: usize = 128;
    const mix_dim: usize = (2 + hc) * hc;

    var prng = std.Random.DefaultPrng.init(0x51de_1296);
    const rand = prng.random();

    const mkBf16 = struct {
        fn run(lsc: *scopes.Scope, r: std.Random, shape: []const c_int, scale: f32) !Arr {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try lsc.a.alloc(f32, n);
            defer lsc.a.free(buf);
            for (buf) |*v| v.* = r.floatNorm(f32) * scale;
            return lsc.astype(try lsc.floats(buf, shape), .bfloat16);
        }
    }.run;

    // STQ wo_b (`og * o_lora = 512 -> D = 128`) so decodeOut / dsparkAttention fold hcExpand when allow_expand=true.
    var wob_bank = try codec.synth.makeBank(rand, D, og * o_lora, .{ 64, 64, 64 }, 1, 0.25, 0.125);
    defer codec.synth.freeBank(&wob_bank);

    const wq_a = try mkBf16(&sc, rand, &.{ q_lora, D }, 0.1);
    const wkv = try mkBf16(&sc, rand, &.{ hd, D }, 0.1);
    const wq_b = try mkBf16(&sc, rand, &.{ H * hd, q_lora }, 0.05);
    const wo_a = try mkBf16(&sc, rand, &.{ og, o_lora, (H * hd) / og }, 0.05);
    const q_norm = try mkBf16(&sc, rand, &.{q_lora}, 0.2);
    const kv_norm = try mkBf16(&sc, rand, &.{hd}, 0.2);
    const sink_vals = try alloc.alloc(f32, H);
    defer alloc.free(sink_vals);
    for (sink_vals) |*v| v.* = rand.float(f32) - 0.5;
    const sink = try sc.floats(sink_vals, &.{ 1, H, 1 });
    const freq_vals = try alloc.alloc(f32, rd / 2);
    defer alloc.free(freq_vals);
    for (freq_vals, 0..) |*v, i| v.* = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(rd)));
    const freqs = try sc.floats(freq_vals, &.{rd / 2});

    var ly: W.Layer = std.mem.zeroes(W.Layer);
    ly.wq_a = .{ .w = wq_a };
    ly.wkv = .{ .w = wkv };
    ly.wq_b = .{ .w = wq_b };
    ly.wo_a = .{ .w = wo_a };
    ly.wo_b = fixtureLin(wob_bank.down);
    ly.q_norm = q_norm;
    ly.kv_norm = kv_norm;
    ly.sink = sink;

    var cfg: cfg_mod.Config = .{
        .layers = 1,
        .dim = D,
        .hc_mult = hc,
        .hc_iters = 4,
        .heads = H,
        .head_dim = hd,
        .rope_dim = rd,
        .o_groups = og,
        .q_lora = q_lora,
        .o_lora = o_lora,
        .window = 8,
        .eps = 1e-6,
        .hc_eps = 1e-6,
    };
    const rope: W.Rope = .{ .freqs = freqs };
    const ctx: mla.AttnCtx = .{
        .gpa = alloc,
        .s = s,
        .cfg = &cfg,
        .layers = (&ly)[0..1],
        .rope_plain = &rope,
        .rope_yarn = &rope,
        .act = .bfloat16,
        .qat_on = false,
        .fused = true,
        .on_engine = true,
        .attn_f16 = false,
        .attn_nax = true,
        .index_nax = false,
        .index_nax_keys = 0,
        .index_stream_tile = 4096,
        .attn_epilogue = true,
        .attn_apart = false,
        .rows = .{},
        .prefill_int8 = false,
        .max_joined_rows = 16,
        .pass_fixed = null,
        .trace = null,
        .tap = null,
        .profile = null,
    };

    const dir_buf = try alloc.alloc(f32, D);
    defer alloc.free(dir_buf);
    var norm2: f64 = 0;
    for (dir_buf) |*v| {
        const x = rand.floatNorm(f32);
        v.* = x;
        norm2 += @as(f64, x) * @as(f64, x);
    }
    const inv: f32 = @floatCast(1.0 / @sqrt(norm2));
    for (dir_buf) |*v| v.* *= inv;
    const active: abl.Active = .{ .direction = dir_buf, .strength = 0.75, .hash = 0x5001, .profile_idx = 0 };

    const h2 = try mkBf16(&sc, rand, &.{ 2, D }, 0.3);
    const x2 = try mkBf16(&sc, rand, &.{ 2, hc, D }, 0.3);
    const z_buf = try alloc.alloc(f32, 2 * mix_dim);
    defer alloc.free(z_buf);
    for (z_buf) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
    const z2 = try sc.floats(z_buf, &.{ 2, mix_dim });
    const seed_kv = try mkBf16(&sc, rand, &.{ 3, hd }, 0.3);
    const eps = try kernels.hcEps(&sc, cfg.eps, cfg.hc_eps);

    const makeState = struct {
        fn run(allocator: std.mem.Allocator, stream: mlx.mlx_stream, seed: Arr, head_d: usize) !store.State {
            const ls = try allocator.alloc(store.LState, 1);
            errdefer allocator.free(ls);
            ls[0] = .{ .win = try store.Ring.init(16, head_d, .bfloat16, stream) };
            errdefer ls[0].deinit();
            try ls[0].win.write(seed, 0, stream);
            return .{ .gpa = allocator, .layers = ls, .n = 3 };
        }
    }.run;

    // 1. Solo decode `mla.attention` (L=1): allow_expand=true folds hcExpand, allow_expand=false rides split
    //    without expanding and matches unfused reference (`ride = null`) after ablation projection + hcExpand.
    {
        const h1 = try sc.slice(h2, 0, 0, 1);
        const x1 = try sc.slice(x2, 0, 0, 1);
        const z1 = try sc.slice(z2, 0, 0, 1);

        // Control: allow_expand = true folds hcExpand into wo_b.
        {
            var st = try makeState(alloc, s, seed_kv, hd);
            defer st.deinit();
            var sh = try W.Shared.init(alloc, 1);
            defer sh.deinit(alloc);
            var rode: ?qat.Split = null;
            var expanded = false;
            const o_ctrl = try mla.attention(&sc, ctx, &st, 0, h1, 3, &sh, 16, .{
                .z = z1,
                .out = &rode,
                .x = x1,
                .expanded = &expanded,
                .allow_expand = true,
            });
            try t.expect(rode != null);
            try t.expect(expanded);
            try t.expectEqualSlices(c_int, &.{ 1, hc, D }, mlx.getShape(o_ctrl));
        }

        // Ablated RideSplit (allow_expand = false) vs unfused reference (ride = null).
        var st_ride = try makeState(alloc, s, seed_kv, hd);
        defer st_ride.deinit();
        var sh_ride = try W.Shared.init(alloc, 1);
        defer sh_ride.deinit(alloc);
        var rode: ?qat.Split = null;
        var expanded = false;
        const o_ride = try mla.attention(&sc, ctx, &st_ride, 0, h1, 3, &sh_ride, 16, .{
            .z = z1,
            .out = &rode,
            .x = x1,
            .expanded = &expanded,
            .allow_expand = false,
        });
        try t.expect(rode != null);
        try t.expect(!expanded);
        try t.expectEqualSlices(c_int, &.{ 1, D }, mlx.getShape(o_ride));
        const a_ride = try proj.write(&sc, o_ride, active);
        const out_ride = try W.hcExpand(&sc, true, x1, a_ride, rode.?.post, rode.?.comb);

        var st_ref = try makeState(alloc, s, seed_kv, hd);
        defer st_ref.deinit();
        var sh_ref = try W.Shared.init(alloc, 1);
        defer sh_ref.deinit(alloc);
        const o_ref = try mla.attention(&sc, ctx, &st_ref, 0, h1, 3, &sh_ref, 16, null);
        const sp_ref = try kernels.hcSplitZ(&sc, z1, hc, cfg.hc_iters, eps);
        const a_ref = try proj.write(&sc, o_ref, active);
        const out_ref = try W.hcExpand(&sc, true, x1, a_ref, sp_ref.post, sp_ref.comb);

        const got_f = try scopes.hostF32(try sc.astype(out_ride, .float32));
        const ref_f = try scopes.hostF32(try sc.astype(out_ref, .float32));
        try t.expectEqual(ref_f.len, got_f.len);
        for (ref_f, got_f) |want_v, got_v| try t.expectApproxEqAbs(want_v, got_v, 1e-4);
    }

    // 2. Joined decode `mla.attentionRows` (2 segments): allow_expand=false rides split without expanding
    //    and matches unfused reference after ablation projection + hcExpand.
    {
        var st0_r = try makeState(alloc, s, seed_kv, hd);
        defer st0_r.deinit();
        var st1_r = try makeState(alloc, s, seed_kv, hd);
        defer st1_r.deinit();
        var sh0_r = try W.Shared.init(alloc, 1);
        defer sh0_r.deinit(alloc);
        var sh1_r = try W.Shared.init(alloc, 1);
        defer sh1_r.deinit(alloc);
        const segs_r = [_]mla.AttnSeg{
            .{ .st = &st0_r, .p0 = 3, .sh = &sh0_r, .span = 16, .row = 0, .rows = 1 },
            .{ .st = &st1_r, .p0 = 3, .sh = &sh1_r, .span = 16, .row = 1, .rows = 1 },
        };
        var rode: ?qat.Split = null;
        var expanded = false;
        const o_ride = try mla.attentionRows(&sc, ctx, 0, h2, &segs_r, .{
            .z = z2,
            .out = &rode,
            .x = x2,
            .expanded = &expanded,
            .allow_expand = false,
        });
        try t.expect(rode != null);
        try t.expect(!expanded);
        try t.expectEqualSlices(c_int, &.{ 2, D }, mlx.getShape(o_ride));
        const a_ride = try proj.write(&sc, o_ride, active);
        const out_ride = try W.hcExpand(&sc, true, x2, a_ride, rode.?.post, rode.?.comb);

        var st0_f = try makeState(alloc, s, seed_kv, hd);
        defer st0_f.deinit();
        var st1_f = try makeState(alloc, s, seed_kv, hd);
        defer st1_f.deinit();
        var sh0_f = try W.Shared.init(alloc, 1);
        defer sh0_f.deinit(alloc);
        var sh1_f = try W.Shared.init(alloc, 1);
        defer sh1_f.deinit(alloc);
        const segs_f = [_]mla.AttnSeg{
            .{ .st = &st0_f, .p0 = 3, .sh = &sh0_f, .span = 16, .row = 0, .rows = 1 },
            .{ .st = &st1_f, .p0 = 3, .sh = &sh1_f, .span = 16, .row = 1, .rows = 1 },
        };
        const o_ref = try mla.attentionRows(&sc, ctx, 0, h2, &segs_f, null);
        const sp_ref = try kernels.hcSplitZ(&sc, z2, hc, cfg.hc_iters, eps);
        const a_ref = try proj.write(&sc, o_ref, active);
        const out_ref = try W.hcExpand(&sc, true, x2, a_ref, sp_ref.post, sp_ref.comb);

        const got_f = try scopes.hostF32(try sc.astype(out_ride, .float32));
        const ref_f = try scopes.hostF32(try sc.astype(out_ref, .float32));
        for (ref_f, got_f) |want_v, got_v| try t.expectApproxEqAbs(want_v, got_v, 1e-4);
    }

    // 3. DSpark NAX `mla.dsparkAttention` (B=2): allow_expand=true folds hcExpand, allow_expand=false
    //    rides split without expanding and matches unfused reference after ablation projection + hcExpand.
    if (mla.dsparkNaxFits(&cfg, ctx.act, ctx.attn_nax, true)) {
        const ds_keys: mla.DsKeys = .{ .keys = seed_kv };
        {
            var rode_c: ?qat.Split = null;
            var exp_c = false;
            const o_ctrl = try mla.dsparkAttention(&sc, ctx, 0, h2, ds_keys, 3, .{
                .z = z2,
                .out = &rode_c,
                .x = x2,
                .expanded = &exp_c,
                .allow_expand = true,
            });
            try t.expect(rode_c != null);
            try t.expect(exp_c);
            try t.expectEqualSlices(c_int, &.{ 2, hc, D }, mlx.getShape(o_ctrl));
        }

        var rode: ?qat.Split = null;
        var expanded = false;
        const o_ride = try mla.dsparkAttention(&sc, ctx, 0, h2, ds_keys, 3, .{
            .z = z2,
            .out = &rode,
            .x = x2,
            .expanded = &expanded,
            .allow_expand = false,
        });
        try t.expect(rode != null);
        try t.expect(!expanded);
        try t.expectEqualSlices(c_int, &.{ 2, D }, mlx.getShape(o_ride));
        const a_ride = try proj.write(&sc, o_ride, active);
        const out_ride = try W.hcExpand(&sc, true, x2, a_ride, rode.?.post, rode.?.comb);

        const o_ref = try mla.dsparkAttention(&sc, ctx, 0, h2, ds_keys, 3, null);
        const sp_ref = try kernels.hcSplitZ(&sc, z2, hc, cfg.hc_iters, eps);
        const a_ref = try proj.write(&sc, o_ref, active);
        const out_ref = try W.hcExpand(&sc, true, x2, a_ref, sp_ref.post, sp_ref.comb);

        const got_f = try scopes.hostF32(try sc.astype(out_ride, .float32));
        const ref_f = try scopes.hostF32(try sc.astype(out_ref, .float32));
        for (ref_f, got_f) |want_v, got_v| try t.expectApproxEqAbs(want_v, got_v, 1e-4);
    }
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
        .joined_rows_cap = 17,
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
