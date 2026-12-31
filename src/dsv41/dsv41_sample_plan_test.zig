//! Tests for DeepSeek-V4.1's static-arena sample plan (`dsv41_sample_plan`): bit-exact parity vs pool across all
//! planned mixes (suppress, penalties, grammar, verdicts) and forced tokens under a closed pool.
const std = @import("std");
const testing = std.testing;
const mlx = @import("../tensor.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const contract = @import("../cooler_contract_test.zig");
const sampler = @import("../sampler.zig");
const scheduler = @import("../scheduler.zig");
const generate = @import("../generate.zig");
const cfg_mod = @import("dsv41_config.zig");
const dsv41_state = @import("dsv41_state.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_forward = @import("dsv41_forward.zig");
const dsv41_store = @import("dsv41_store.zig");
const dsv41_contract = @import("dsv41_contract.zig");
const dsv41_plan = @import("dsv41_plan.zig");
const dsv41_dspark = @import("dsv41_dspark.zig");
const dsv41_sched = @import("dsv41_sched.zig");
const sample_plan = @import("dsv41_sample_plan.zig");
const exl3 = @import("sushi_trellis");
const expectError = @import("../test_expect.zig").expectError;

const Packed = struct {
    loaded: contract.Load,
    mdl: *dsv41_model.Model,

    fn open(env_name: [:0]const u8, dspark: bool) !Packed {
        const raw = std.c.getenv(env_name) orelse return error.SkipZigTest;
        const dir = std.mem.span(raw);
        var loaded: contract.Load = undefined;
        try loaded.prepare(dsv41_contract, dir, true);
        loaded.config.stream_mtp_head = dspark;
        loaded.config.test_skip_warm = true;
        try loaded.load(dir);
        return .{
            .loaded = loaded,
            .mdl = dsv41_state.modelOf(loaded.xfm) orelse return error.Dsv41NoModel,
        };
    }

    fn deinit(self: *Packed) void {
        self.loaded.close();
    }
};

fn fillLogits(a: std.mem.Allocator, m: *dsv41_model.Model) !void {
    const rows: usize = @intCast(@max(m.logits_rows, cfg_mod.ring_slack));
    const vocab: usize = m.cfg.vocab;
    const host = try a.alloc(f32, rows * vocab);
    defer a.free(host);
    for (host, 0..) |*x, i| x.* = @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.37) * 6.0 + @as(f64, @floatFromInt(i % 7)) * 0.25);
    const s = dsv41_model.stateStream(m);
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const arr = try mlx.newData(host.ptr, &[_]c_int{ @intCast(rows), @intCast(vocab) }, .float32);
    defer _ = mlx.mlx_array_free(arr);
    try dsv41_store.writeFixed(&m.logits_fixed[0], arr, &.{ @intCast(rows), @intCast(vocab) }, s);
}

fn tokenOf(a: mlx.mlx_array) !u32 {
    try mlx.check(mlx.mlx_array_eval(a));
    var v: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&v, a));
    return @intCast(v);
}

const Heard = union(enum) {
    step: u32,
    sync: u32,
    verdict: @FieldType(sample_plan.Drawn, "verdict"),
};

fn heard(d: sample_plan.Drawn) !Heard {
    defer d.deinit();
    return switch (d) {
        .step => |t| .{ .step = try tokenOf(t) },
        .sync => |r| .{ .sync = r.token_id },
        .verdict => |v| .{ .verdict = v },
    };
}

fn expectSame(want: Heard, got: sample_plan.Drawn) !void {
    try testing.expectEqualStrings(@tagName(want), @tagName(got));
    switch (want) {
        .step => |w| try testing.expectEqual(w, try tokenOf(got.step)),
        .sync => |w| try testing.expectEqual(w, got.sync.token_id),
        .verdict => |w| try testing.expectEqual(w, got.verdict),
    }
}

test "dsv41 sample plan: every planned mix runs as one execution with pool parity, zero asks, and clean canaries (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const a = testing.allocator;
    var pack = try Packed.open("DSV41_STQ_TINY", true);
    defer pack.deinit();
    const m = pack.mdl;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 64);

    const s = dsv41_model.stateStream(m);
    const suppress = try sampler.buildSuppressMask(&.{ 5, 9 }, 0, m.cfg.vocab, s);
    defer _ = mlx.mlx_array_free(suppress);

    const p = try dsv41_plan.record(m, a, reach, @min(24, reach), 0);
    m.plans = p;
    try sample_plan.record(m, p, .{ .suppress = suppress });
    try dsv41_plan.makeArena(m, p);

    const st = &p.sample;
    try testing.expect(st.planned);
    try testing.expect(st.rows_max > 0);
    try fillLogits(a, m);

    const all = try sample_plan.mixes(a, st);
    defer a.free(all);

    const pool_was = core.poolGate();
    try core.closePool(.census);
    defer core.closePool(pool_was) catch {};
    core.testPtrs().arena_check_byte.* = 0xFF;
    defer core.testPtrs().arena_check_byte.* = null;
    const hits = core.testPtrs().arena_check_hits.*;

    var verdicts: usize = 0;
    for (all) |mix| for ([_]bool{ false, true }) |other| {
        verdicts += @intFromBool(mix.entry == .verdict);
        var in = try sample_plan.makeInputs(m, st, a, .{ .mix = mix, .other = other });
        defer in.deinit();
        const at = st.turn;
        st.planned = false;
        const pool_draw = sample_plan.draw(m, st, &in, mix);
        st.planned = true;
        st.turn = at;
        const want = try heard(try pool_draw);

        const before = core.stats();
        try testing.expect(try sample_plan.begin(m, mix));
        const got = sample_plan.draw(m, st, &in, mix) catch |e| {
            sample_plan.fail(m);
            return e;
        };
        defer got.deinit();
        try sample_plan.end(m);
        const after = core.stats();
        try testing.expectEqual(@as(u64, 1), after.executions - before.executions);
        try testing.expectEqual(before.closed_asks, after.closed_asks);
        try testing.expectEqual(before.asks, after.asks);
        try expectSame(want, got);
    };
    try testing.expect(verdicts > 0);
    try testing.expectEqual(hits, core.testPtrs().arena_check_hits.*);
}

test "dsv41 sample plan: forced tokens write in place under closed pool asking nothing (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const a = testing.allocator;
    var pack = try Packed.open("DSV41_STQ_TINY", false);
    defer pack.deinit();
    const m = pack.mdl;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 64);

    const p = try dsv41_plan.record(m, a, reach, @min(24, reach), 0);
    m.plans = p;
    try sample_plan.record(m, p, .{});
    try dsv41_plan.makeArena(m, p);

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    const before = core.stats().closed_asks;
    for ([_]u32{ 7, 11, 7 }) |id| {
        const t = (try sample_plan.forced(m, id)) orelse return error.TestUnplanned;
        defer _ = mlx.mlx_array_free(t);
        try testing.expectEqual(id, (try mlx.hostResult(u32, t, 1))[0]);
    }
    try testing.expectEqual(before, core.stats().closed_asks);
}

fn sliceLogitsView(m: *dsv41_model.Model, row_off: usize, rows: usize) !mlx.mlx_array {
    const s = dsv41_model.stateStream(m);
    const vocab: c_int = @intCast(m.cfg.vocab);
    var head = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(head);
    try mlx.check(mlx.mlx_slice(
        &head,
        m.logits_fixed[0].?,
        &[_]c_int{ @intCast(row_off), 0 },
        2,
        &[_]c_int{ @intCast(row_off + rows), vocab },
        2,
        &[_]c_int{ 1, 1 },
        2,
        s,
    ));
    var view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_reshape(&view, head, &[_]c_int{ 1, @intCast(rows), vocab }, 3, s));
    return view;
}

test "dsv41 sample plan: multi-slot batched verdicts run as ONE narrow execution with zero PlanEscape, clean canaries, and greedy/seeded parity (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const a = testing.allocator;
    var pack = try Packed.open("DSV41_STQ_TINY", true);
    defer pack.deinit();
    const m = pack.mdl;
    const joined = m.servedJoinedRows();
    if (joined < 4) return error.SkipZigTest;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 64);

    const s = dsv41_model.stateStream(m);
    const suppress = try sampler.buildSuppressMask(&.{ 5, 9 }, 0, m.cfg.vocab, s);
    defer _ = mlx.mlx_array_free(suppress);

    const p = try dsv41_plan.record(m, a, reach, @min(24, reach), joined);
    m.plans = p;
    try sample_plan.record(m, p, .{ .suppress = suppress });
    try dsv41_plan.makeArena(m, p);

    const st = &p.sample;
    try testing.expect(st.planned);
    try testing.expect(st.rows_max >= joined);
    try fillLogits(a, m);

    const max_slots = @import("dsv41_store.zig").max_joined_slots;
    const Case = struct {
        cuts: [max_slots]usize,
        n: usize,
    };
    var cases: [3]Case = undefined;
    var n_cases: usize = 0;

    // Case 0: max verifying slots (`min(joined / 2, max_slots)` x 2 rows).
    const n_max = @min(joined / 2, max_slots);
    @memset(cases[0].cuts[0..n_max], 2);
    cases[0].n = n_max;
    n_cases = 1;

    // Case 1: full-block wide verifying slots (`min(joined / v_max, max_slots)` x `v_max`, e.g. 32 x 6 = 192).
    const v_max = @min(@as(usize, m.cfg.dspark.block) + 1, @min(joined, @as(usize, @intCast(@max(m.logits_rows, 0)))));
    if (v_max > 2) {
        const n_wide = @min(joined / v_max, max_slots);
        if (n_wide >= 2) {
            @memset(cases[n_cases].cuts[0..n_wide], v_max);
            cases[n_cases].n = n_wide;
            n_cases += 1;
        }
    }

    // Case 2: strictly ascending widths [2, 3, 4, ...] up to v_max.
    const n_asc = plan_host.sample_arena.fillAscendingCuts(joined, v_max, &cases[n_cases].cuts);
    if (n_asc >= 2) {
        cases[n_cases].n = n_asc;
        n_cases += 1;
    } else if (v_max > 2 and 2 + v_max <= joined) {
        cases[n_cases].cuts[0] = 2;
        cases[n_cases].cuts[1] = v_max;
        cases[n_cases].n = 2;
        n_cases += 1;
    }

    var ids_buf: [cfg_mod.ring_slack]u32 = undefined;
    for (&ids_buf, 0..) |*id, i| id.* = @intCast(i + 1);

    for (cases[0..n_cases]) |cs| {
        var views: [max_slots]mlx.mlx_array = @splat(mlx.mlx_array_new());
        defer for (views[0..cs.n]) |v| if (v.ctx != null) {
            _ = mlx.mlx_array_free(v);
        };
        const arch_sched = @import("../arch/sched.zig");
        const slots = try a.alloc(scheduler.Slot, cs.n);
        defer a.free(slots);
        var slot_views: [max_slots]arch_sched.SlotView = undefined;
        var batch: [max_slots]*arch_sched.SlotView = undefined;
        var segs: [max_slots]dsv41_forward.Seg = undefined;
        var verify_idx: [max_slots]usize = undefined;
        var row_off: usize = 0;
        for (cs.cuts[0..cs.n], 0..) |cut, si| {
            if (row_off + cut > @as(usize, @intCast(m.logits_rows))) row_off = 0;
            views[si] = try sliceLogitsView(m, row_off, cut);
            row_off = (row_off + cut) % @as(usize, @intCast(m.logits_rows));
            slots[si] = scheduler.Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
            var g: generate.Generator = undefined;
            g.xfm = pack.loaded.xfm;
            g.generated_ids = .empty;
            g.sampling = if (si % 2 == 0)
                .{ .temperature = 0.0, .suppress_mask = suppress, .draw_root = 100 + si }
            else
                .{ .temperature = 0.8, .top_k = 40, .top_p = 0.95, .min_p = 0.05, .seed = 7, .suppress_mask = suppress, .draw_root = 200 + si };
            slots[si].legacy_gen = g;
            slot_views[si] = arch_sched.slotView(&slots[si], @intCast(si));
            batch[si] = &slot_views[si];
            segs[si] = .{ .request = undefined, .ids = ids_buf[0..cut] };
            verify_idx[si] = si;
        }

        // Reference pool verdicts.
        var want: [max_slots]dsv41_dspark.Verdict = undefined;
        for (0..cs.n) |si| {
            want[si] = try dsv41_dspark.verdictOf(dsv41_dspark.verdictInFor(&slots[si].legacy_gen.?, views[si], segs[si].ids, null));
        }

        // Planned batched verdicts: ONE narrow execution, zero wide fallbacks, zero pool asks, clean canaries.
        const pool_was = core.poolGate();
        try core.closePool(.census);
        defer core.closePool(pool_was) catch {};
        core.testPtrs().arena_check_byte.* = 0xFF;
        defer core.testPtrs().arena_check_byte.* = null;
        const hits = core.testPtrs().arena_check_hits.*;
        const before = core.stats();

        var got: [max_slots]dsv41_dspark.Verdict = undefined;
        var accepteds: [max_slots]usize = undefined;
        try dsv41_sched.evalGroupVerdicts(
            pack.loaded.xfm,
            batch[0..cs.n],
            views[0..cs.n],
            segs[0..cs.n],
            verify_idx[0..cs.n],
            true,
            got[0..cs.n],
            accepteds[0..cs.n],
        );

        const after = core.stats();
        try testing.expect(!plan.arenaActive());
        try testing.expectEqual(@as(u64, 1), after.executions - before.executions);
        try testing.expectEqual(before.wide_executions, after.wide_executions);
        try testing.expectEqual(before.closed_asks, after.closed_asks);
        try testing.expectEqual(before.asks, after.asks);
        try testing.expectEqual(hits, core.testPtrs().arena_check_hits.*);
        for (0..cs.n) |si| {
            try testing.expectEqual(want[si], got[si]);
            try testing.expectEqual(@as(usize, want[si].accepted), accepteds[si]);
        }
    }
}

test "dsv41 sample plan: batched verdict error before run.end cleans LazyVerdict and aborts narrow arena cleanly (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const a = testing.allocator;
    var pack = try Packed.open("DSV41_STQ_TINY", true);
    defer pack.deinit();
    const m = pack.mdl;
    const joined = m.servedJoinedRows();
    if (joined < 4) return error.SkipZigTest;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 64);

    const s = dsv41_model.stateStream(m);
    const suppress = try sampler.buildSuppressMask(&.{ 5, 9 }, 0, m.cfg.vocab, s);
    defer _ = mlx.mlx_array_free(suppress);

    const p = try dsv41_plan.record(m, a, reach, @min(24, reach), joined);
    m.plans = p;
    try sample_plan.record(m, p, .{ .suppress = suppress });
    try dsv41_plan.makeArena(m, p);
    try fillLogits(a, m);

    const pool_was = core.poolGate();
    try core.closePool(.census);
    defer core.closePool(pool_was) catch {};
    core.testPtrs().arena_check_byte.* = 0xFF;
    defer core.testPtrs().arena_check_byte.* = null;
    const hits = core.testPtrs().arena_check_hits.*;

    var views: [3]mlx.mlx_array = @splat(mlx.mlx_array_new());
    defer for (&views) |v| if (v.ctx != null) {
        _ = mlx.mlx_array_free(v);
    };
    const arch_sched = @import("../arch/sched.zig");
    var slots: [3]scheduler.Slot = undefined;
    var slot_views: [3]arch_sched.SlotView = undefined;
    var batch: [3]*arch_sched.SlotView = undefined;
    var segs: [3]dsv41_forward.Seg = undefined;
    const verify_idx = [_]usize{ 0, 1, 2 };
    const ids = [_]u32{ 1, 2 };
    for (0..3) |si| {
        // Slot 2 has only 1 logits row for 2 draft+t1 ids so verdictBegin fails with MtpVerifyBlockShape
        // after slots 0 and 1 already allocated LazyVerdict on the narrow arena.
        views[si] = try sliceLogitsView(m, si * 2, if (si == 2) 1 else 2);
        slots[si] = scheduler.Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
        var g: generate.Generator = undefined;
        g.xfm = pack.loaded.xfm;
        g.generated_ids = .empty;
        g.sampling = switch (si) {
            0 => .{ .temperature = 0.0, .suppress_mask = suppress, .draw_root = 10 },
            1 => .{ .temperature = 0.8, .top_p = 0.95, .seed = 7, .suppress_mask = suppress, .draw_root = 20 },
            else => .{ .temperature = 0.8, .top_p = 0.95, .suppress_mask = suppress, .draw_root = 30 },
        };
        slots[si].legacy_gen = g;
        slot_views[si] = arch_sched.slotView(&slots[si], @intCast(si));
        batch[si] = &slot_views[si];
        segs[si] = .{ .request = undefined, .ids = &ids };
    }

    var verdicts: [3]dsv41_dspark.Verdict = undefined;
    var accepteds: [3]usize = undefined;
    try expectError(
        error.MtpVerifyBlockShape,
        dsv41_sched.evalGroupVerdicts(pack.loaded.xfm, &batch, &views, &segs, &verify_idx, true, &verdicts, &accepteds),
    );
    try testing.expect(!plan.arenaActive());
    try testing.expectEqual(hits, core.testPtrs().arena_check_hits.*);

    // Fix slot 2 and verify the narrow arena recovers with zero PlanEscape on the next planned batched execution.
    _ = mlx.mlx_array_free(views[2]);
    views[2] = try sliceLogitsView(m, 4, 2);
    try dsv41_sched.evalGroupVerdicts(pack.loaded.xfm, &batch, &views, &segs, &verify_idx, true, &verdicts, &accepteds);
    try testing.expect(!plan.arenaActive());
    try testing.expectEqual(hits, core.testPtrs().arena_check_hits.*);

    // Also verify explicit sample_plan.begin -> LazyVerdict.deinit() -> sample_plan.fail() cleanup before end().
    try testing.expect(try sample_plan.begin(m, .{ .entry = .verdict, .rows = 4, .suppress = true, .greedy = false }));
    var lv = try dsv41_dspark.verdictBegin(dsv41_dspark.verdictInFor(&slots[1].legacy_gen.?, views[1], segs[1].ids, null));
    lv.deinit();
    sample_plan.fail(m);
    try testing.expect(!plan.arenaActive());
    try testing.expectEqual(hits, core.testPtrs().arena_check_hits.*);

    try testing.expect(try sample_plan.begin(m, .{ .entry = .verdict, .rows = 2, .suppress = true, .greedy = true }));
    try sample_plan.end(m);
    try testing.expect(!plan.arenaActive());
    try testing.expectEqual(hits, core.testPtrs().arena_check_hits.*);
}
