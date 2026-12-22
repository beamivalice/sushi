const std = @import("std");
const testing = std.testing;
const cfg = @import("dsv41_config.zig");
const sched = @import("dsv41_sched.zig");
const group_policy = @import("../group_spec_policy.zig");
const dsv41_plan = @import("dsv41_plan.zig");
const dsv41_model = @import("dsv41_model.zig");

test "dsv41 DSpark x64 reserves one base row per lane before drafting" {
    const t = std.testing;
    try t.expect(group_policy.max_rows >= 64 and sched.max_concurrent_slots >= 16);
    try t.expect(@import("sushi_trellis").kernels.DECODE_GROUP_MAX_SLOTS >= 64 * 6);
    const release = try cfg.parseText(cfg.release_config);
    inline for (.{ 1, 2, 3, 4, 8, 16 }) |n| {
        const block = if (n <= 4) release.dspark.block else 7;
        const width: usize = @min(block + 1, 64 / n);
        const mins: [n]usize = @splat(1);
        const maxs: [n]usize = @splat(block);
        const priors: [n]f32 = @splat(0.9);
        var drafts: [n]u32 = undefined;
        const budget = group_policy.dsparkDraftCapWithCopy(64, n, n, &.{});
        try t.expectEqual(@as(usize, 64 - n), budget);
        try t.expectEqual(@as(usize, width), sched.groupBudget(block, 64, n, n));
        sched.allocateDraftWidthsWithFloor(n, budget, &mins, &maxs, &priors, &.{}, 0, n - 1, &drafts);
        try t.expectEqual(@as([n]u32, @splat(@intCast(width - 1))), drafts);

        const confidence: [7]f32 = @splat(0.98);
        const probs: [n][]const f32 = @splat(&confidence);
        const min_rows: [n]usize = @splat(2);
        const max_verify: [n]usize = @splat(block + 1);
        var rows: [n]usize = undefined;
        group_policy.allocateGroupWidths(n, 64, 35, 0.8, &min_rows, &max_verify, &probs, &rows);
        try t.expectEqual(@as([n]usize, @splat(width)), rows);
    }
}

test "dsv41 DSpark x64 D97 measures draft, verify and full acceptance at both lane counts" {
    var m: dsv41_model.Model = undefined;
    m.cfg = try cfg.parseText(cfg.release_config);
    m.lazy_head = false;
    m.route_spec = false;
    m.dspark_exact = false;

    const Recorder = struct {
        lanes: usize,
        draft: bool = false,
        verify: bool = false,
        finish: bool = false,

        pub fn run(self: *@This(), _: *dsv41_model.Model, _: std.mem.Allocator, _: usize, p: dsv41_plan.Probe) !void {
            try testing.expect(p.rows <= 64);
            if (p.groups.len != self.lanes) return;
            const width = 64 / self.lanes;
            const expected = if (p.phase == .draft_batch) width - 1 else width;
            for (p.groups) |w| if (w != expected) return;
            try testing.expectEqual(expected * self.lanes, p.rows);
            switch (p.phase) {
                .draft_batch => self.draft = true,
                .joined => self.verify = true,
                .finish_verify_joined => {
                    try testing.expectEqual(self.lanes, p.accepteds.len);
                    for (p.accepteds) |a| if (a != width - 1) return;
                    self.finish = true;
                },
                else => unreachable,
            }
        }
    };
    for ([_]usize{ 8, 16 }) |lanes| {
        m.cfg.dspark.block = @intCast(64 / lanes - 1);
        var ticks: dsv41_plan.GroupTicks = .{ .m = &m, .gpa = testing.allocator, .reach = 4096, .joined = 64 };
        var rec: Recorder = .{ .lanes = lanes };
        try ticks.widest(&rec);
        try testing.expect(rec.draft and rec.verify and rec.finish);
    }
}

test "dsv41 DSpark x64 D97 distinguishes joined ceilings and draft blocks" {
    var key: dsv41_plan.EnvelopeKeyInput = .{
        .manifest_key = .{ .scope = @splat('d'), .build = @splat('1') },
        .reach = 32768,
        .joined = 64,
        .dspark_block = 7,
    };
    const full = dsv41_plan.envelopeKey(key);
    key.joined = 32;
    try testing.expect(!std.mem.eql(u8, &full, &dsv41_plan.envelopeKey(key)));
    key.joined = 64;
    key.dspark_block = 5;
    try testing.expect(!std.mem.eql(u8, &full, &dsv41_plan.envelopeKey(key)));
}

test "dsv41 DSpark x64 plan limits each probe to rollback storage" {
    var m: dsv41_model.Model = undefined;
    m.cfg = try cfg.parseText(cfg.release_config);
    try testing.expectEqual(@as(u32, 6), dsv41_plan.probeVerifyRows(&m, 64));
    m.cfg.dspark.block = cfg.max_block;
    try testing.expectEqual(cfg.ring_slack, dsv41_plan.probeVerifyRows(&m, 64));
    try testing.expectEqual(@as(u32, 4), dsv41_plan.probeVerifyRows(&m, 4));
}

test "dsv41 packed offsets gather the final decoder rows after independent CED cuts" {
    var layout: @import("dsv41_packed_prefill.zig").Layout = .{};
    for ([_]usize{ 294, 128, 27, 129 }, 0..) |len, i| layout.append(i, len, 128);
    try std.testing.expectEqual(578, layout.total);
    try std.testing.expectEqual(411, layout.kept);
    try std.testing.expectEqualSlices(i32, &.{ 127, 255, 282, 410 }, layout.last[0..4]);
    layout = .{};
    for (0..8) |i| layout.append(i, 294, null);
    try std.testing.expectEqual(2352, layout.kept);
    try std.testing.expectEqual(2351, layout.last[7]);
}

test "packed prefill forms at two eligible prompts and keeps a singleton solo" {
    const job = @import("../prefill_job.zig");
    try testing.expect(!job.canPackRows(1));
    try testing.expect(job.canPackRows(2));
    try testing.expect(job.canPackRows(3));
    const mode = @import("dsv41_packed_prefill.zig").packedMode;
    try testing.expect(mode(1, 0, 2048, 64, false) == null);
    try testing.expect(mode(2, 0, 4096, 64, false) == .prefill);
    try testing.expect(mode(2, 2, 2, 64, false) == .rows);
    try testing.expect(mode(2, 1, 2049, 64, true) == null);
}

test "dsv41 packed prefill fits eight 2048 spans within the load budget" {
    const limit = @import("dsv41_packed_prefill.zig").tokenLimit;
    const ids = dsv41_model.Model.ids_rows;
    try testing.expectEqual(8 * 2048, limit(16384, 16384, ids));
    try testing.expectEqual(8 * 1024, limit(8192, 8192, ids));
    try testing.expectEqual(4096, limit(4096, 8192, ids));
    try testing.expectEqual(2048, limit(8192, 2048, ids));
    try testing.expectEqual(1024, limit(8192, 8192, 1024));
}

test "dsv41 packed suffixes preserve solo step arithmetic at the projection boundary" {
    const mode = @import("dsv41_packed_prefill.zig").packedMode;
    try testing.expect(mode(8, 8, 8, 64, false) == .rows);
    try testing.expect(mode(3, 3, 8, 64, false) == .step);
    try testing.expect(mode(3, 3, 9, 64, false) == null);
    try testing.expect(mode(3, 3, 8, 64, true) == .prefill);
    try testing.expect(mode(3, 1, 294, 64, true) == null);
    try testing.expect(mode(8, 0, 2352, 64, true) == .prefill);
}

test "dsv41 packed checkpoint survives a suffix before stride-aligned write-through" {
    var row: @import("../prefill_job.zig").PackedRow = .{
        .tail = &.{42},
        .checkpoint = .{ .pos = 512, .layers = &.{} },
    };
    try testing.expect(!row.canShareCheckpoint(true));
    try testing.expect(row.takeCheckpoint(513) == null);
    try testing.expectEqual(512, row.takeCheckpoint(512).?.pos);
    try testing.expect(row.takeCheckpoint(512) == null);
}

test "dsv41 grouped Markov steps preserve slot order when interior lanes finish" {
    const forward = @import("dsv41_forward.zig");
    const widths = [_]u32{ 3, 1, 2, 3, 1, 4 };
    var step = forward.MarkovBatch.init(&widths);
    try testing.expectEqualSlices(i32, &.{ 0, 3, 4, 6, 9, 10 }, step.rows());
    step.advance(&widths);
    try testing.expectEqualSlices(i32, &.{ 1, 5, 7, 11 }, step.rows());
    try testing.expectEqualSlices(usize, &.{ 0, 2, 3, 5 }, step.slots[0..step.len]);
    step.advance(&widths);
    try testing.expectEqualSlices(i32, &.{ 2, 8, 12 }, step.rows());
    step.advance(&widths);
    try testing.expectEqualSlices(i32, &.{13}, step.rows());
    step.advance(&widths);
    try testing.expectEqual(@as(usize, 0), step.len);
}

test "dsv41 resident loop high priors keep every lane drafting at c4 through c8" {
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(sched.groupCostPolicy(40, 24), true);
    inline for (4..9) |n| {
        const mins: [n]usize = @splat(1);
        const maxs: [n]usize = @splat(7);
        for ([_]f32{ 0.70, 0.85 }) |p| {
            const priors: [n]f32 = @splat(p);
            const budget = group_policy.dsparkDraftCapWithCopy(32, n, n, &.{});
            var drafts: [n]u32 = undefined;
            sched.allocateDraftWidthsWithFloor(n, budget, &mins, &maxs, &priors, &.{}, 0, n - 1, &drafts);
            const confidence: [7]f32 = @splat(p);
            const probs: [n][]const f32 = @splat(&confidence);
            var limits: [n]usize = undefined;
            var total: usize = 0;
            for (drafts, &limits) |d, *limit| {
                try testing.expect(d >= 32 / n - 1);
                total += d;
                limit.* = d + 1;
            }
            try testing.expectEqual(32 - n, total);
            var rows: [n]usize = undefined;
            group_policy.allocateGroupWidthsPiecewise(&gs.cost, n, 32, &mins, &limits, &probs, &rows);
            for (rows, limits) |r, limit| try testing.expect(r >= 2 and r <= limit);
        }
    }
}

test "dsv41 grouped Markov batch tracks 32 concurrent slots with staggered retirement" {
    const forward = @import("dsv41_forward.zig");
    var widths: [32]u32 = undefined;
    for (&widths, 0..) |*w, i| w.* = @intCast((i % 5) + 1);
    var step = forward.MarkovBatch.init(&widths);
    try testing.expectEqual(@as(usize, 32), step.len);
    var offset: i32 = 0;
    for (widths, 0..) |w, i| {
        try testing.expectEqual(offset, step.rows()[i]);
        offset += @intCast(w);
    }
    var rounds: usize = 0;
    while (step.len > 0) : (rounds += 1) {
        step.advance(&widths);
    }
    try testing.expectEqual(@as(usize, 5), rounds);
}

test "dsv41 saturating MoE cost curve widens c32 cap=192 beyond linear cutoff" {
    var gs_sat: group_policy.GroupSchedState = .{};
    gs_sat.ensure(sched.groupCostPolicy(40, 0), true);
    gs_sat.cost.observePlain(32, 90.0);
    try testing.expect(gs_sat.cost.marginalRowMs(160) < gs_sat.cost.marginalRowMs(32));
    try testing.expect(gs_sat.cost.effExtraRows(32, 192) < 160.0);

    var gs_lin = gs_sat;
    gs_lin.cost.moe_row_decay = 1.0;
    try testing.expectEqual(@as(f64, 160.0), gs_lin.cost.effExtraRows(32, 192));

    const mins: [32]usize = @splat(1);
    const limits: [32]usize = @splat(6);
    const conf = [_]f32{ 0.82, 0.82, 0.82, 0.82, 0.82 };
    const probs: [32][]const f32 = @splat(&conf);
    var rows_sat: [32]usize = undefined;
    var rows_lin: [32]usize = undefined;
    group_policy.allocateGroupWidthsPiecewise(&gs_sat.cost, 32, 192, &mins, &limits, &probs, &rows_sat);
    group_policy.allocateGroupWidthsPiecewise(&gs_lin.cost, 32, 192, &mins, &limits, &probs, &rows_lin);
    var sum_sat: usize = 0;
    var sum_lin: usize = 0;
    for (rows_sat, rows_lin) |s, l| {
        sum_sat += s;
        sum_lin += l;
    }
    try testing.expect(sum_sat > sum_lin);
    try testing.expect(sum_sat >= 32 * 4);
}

test "dsv41 covering stride hits 65 then 32-row steps through 192" {
    var got: [6]usize = undefined;
    var cur: usize = 64;
    for (&got) |*slot| {
        cur = dsv41_plan.GroupTicks.nextCoveringTotal(cur, 192);
        slot.* = cur;
    }
    try testing.expectEqualSlices(usize, &.{ 65, 96, 128, 160, 192, 193 }, &got);
}

test "dsv41 packed prefill CED split coalesces adjacent pre rows and layer zero materializes the seed" {
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const forward = @import("dsv41_forward.zig");
    const scope = @import("dsv41_scope.zig");
    const hc = 4;
    const Capture = struct {
        var orig_pre_store: *core.Store = undefined;
        var pre_store: *core.Store = undefined;
        var pre_offset: usize = undefined;

        pub fn input(sc: *scope.Scope, total: usize) !scope.A {
            const pre = try sc.keep(core.handle(try core.fresh(.float32, &.{ scope.ci(total), hc })));
            orig_pre_store = core.of(pre).store;
            return pre;
        }

        pub fn check(li: usize, pre: scope.A) !void {
            const t = core.of(pre);
            try testing.expectEqualSlices(c_int, &.{ if (li == 0) 6 else 4, hc }, t.dims());
            try testing.expectEqualSlices(usize, &.{ hc, 1 }, t.strides[0..2]);
            pre_store = t.store;
            pre_offset = t.offset;
        }
    };
    var driver: plan.Driver = .{ .gpa = testing.allocator };
    defer driver.deinit();
    var rec = plan.Recorder.begin(testing.allocator);
    defer rec.deinit();
    try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
    defer core.endRecording() catch {};
    const ids1 = [_]u32{ 5, 6 };
    try forward.testPackedInputs(Capture, &ids1, 0);
    try forward.testPackedInputs(Capture, &ids1, 1);
    try testing.expectEqual(Capture.orig_pre_store, Capture.pre_store);
    try testing.expectEqual(2 * hc * @sizeOf(f32), Capture.pre_offset);
}

test "dsv41 joined capture fills both slots for duplicate programmatic DSpark targets" {
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    var driver: plan.Driver = .{ .gpa = testing.allocator };
    defer driver.deinit();
    var rec = plan.Recorder.begin(testing.allocator);
    defer rec.deinit();
    try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
    defer core.endRecording() catch {};
    try @import("dsv41_forward.zig").testJoinedTargets(&.{ 1, 1 });
}
