//! Tests for DeepSeek-V4.1's static bill plans (D97 Everywhere): two-fill determinism (`recordChecked`),
//! arena replay parity vs pool across decode, verify, DSpark draft, joined ticks, wide region measurement,
//! canary checking, and tail alias sharing.
const std = @import("std");
const testing = std.testing;
const mlx = @import("../tensor.zig");
const core = @import("../tensor/core.zig");
const contract = @import("../cooler_contract_test.zig");
const dsv41_state = @import("dsv41_state.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_weights = @import("dsv41_weights.zig");
const dsv41_forward = @import("dsv41_forward.zig");
const dsv41_contract = @import("dsv41_contract.zig");
const dsv41_plan = @import("dsv41_plan.zig");
const dsv41_macro = @import("dsv41_macro.zig");
const exl3 = @import("sushi_trellis");
const expectError = @import("../test_expect.zig").expectError;

const Packed = struct {
    loaded: contract.Load,
    mdl: *dsv41_model.Model,

    fn open(env_name: [:0]const u8, dspark: bool) !Packed {
        return openWithBudget(env_name, dspark, null);
    }

    fn openStreamed(env_name: [:0]const u8, dspark: bool) !Packed {
        const raw = std.c.getenv(env_name) orelse return error.SkipZigTest;
        const dir = std.mem.span(raw);
        var loaded: contract.Load = undefined;
        try loaded.prepare(dsv41_contract, dir, true);
        loaded.config.stream_mtp_head = dspark;
        loaded.config.test_skip_warm = true;
        loaded.config.expert_resident = false;
        const per_expert: u64 = 256 * 128 * 3 * 64 / 128;
        // Pack-order DSV41_STQ_TINY has all_bytes = 1,886,208 B (< 5*8*per_expert = 1,966,080 B),
        // while page-aligned pair_major (DSV41_STQ_TINY_PM) needs 5*8*per_expert to clear its floor.
        const slots: u64 = if (loaded.config.expert_tile_order == .pair_major) 5 else 3;
        loaded.config.expert_cache_bytes = slots * 8 * per_expert;
        try loaded.load(dir);
        return .{
            .loaded = loaded,
            .mdl = dsv41_state.modelOf(loaded.xfm) orelse return error.Dsv41NoModel,
        };
    }

    fn openWithBudget(env_name: [:0]const u8, dspark: bool, cache_bytes: ?u64) !Packed {
        const raw = std.c.getenv(env_name) orelse return error.SkipZigTest;
        const dir = std.mem.span(raw);
        var loaded: contract.Load = undefined;
        try loaded.prepare(dsv41_contract, dir, true);
        loaded.config.stream_mtp_head = dspark;
        loaded.config.test_skip_warm = true;
        if (cache_bytes) |b| {
            loaded.config.expert_cache_bytes = b;
            loaded.config.expert_resident = false;
        }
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

fn evalSlice(arr: mlx.mlx_array) ![]const f32 {
    try mlx.check(mlx.mlx_array_eval(arr));
    const ptr = mlx.mlx_array_data_float32(arr) orelse return error.InvalidTestOutput;
    return ptr[0..mlx.mlx_array_size(arr)];
}

test "dsv41 plan: recordChecked passes two-fill check across decode, narrow verify, joined, DSpark draft, and wide chunks (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    var pack = try Packed.open("DSV41_STQ_TINY", true);
    defer pack.deinit();
    const m = pack.mdl;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 128);

    // 1. Decode L = 1 & narrow L = 4
    var p1 = try dsv41_plan.recordChecked(m, testing.allocator, .{ .phase = .forward, .rows = 1, .n = @min(reach - 1, m.cfg.window), .want = .last, .route_spec = m.route_spec }, reach);
    defer p1.deinit();
    var p4 = try dsv41_plan.recordChecked(m, testing.allocator, .{ .phase = .forward, .rows = 4, .n = 0, .want = .last, .route_spec = m.route_spec }, reach);
    defer p4.deinit();

    // 2. Verify & finish_verify + draft if DSpark loaded
    if (m.dspark != null) {
        var pv = try dsv41_plan.recordChecked(m, testing.allocator, .{ .phase = .forward, .rows = 3, .n = 1, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = m.route_spec }, reach);
        defer pv.deinit();
        var pfv = try dsv41_plan.recordChecked(m, testing.allocator, .{ .phase = .finish_verify, .rows = 3, .n = 1, .keep = 2, .verify = true }, reach);
        defer pfv.deinit();
        var pd = try dsv41_plan.recordChecked(m, testing.allocator, .{ .phase = .draft, .rows = @min(m.cfg.dspark.block, 3), .n = 1, .draft_heads = .conf, .draft_short = true }, reach);
        defer pd.deinit();
    }

    // 3. Joined forward (2 rows)
    const groups = [_]u32{ 1, 1 };
    const ns = [_]usize{ 0, 4 };
    var pj = try dsv41_plan.recordChecked(m, testing.allocator, .{ .phase = .joined, .rows = 2, .groups = &groups, .ns = &ns, .lazy_head = true }, reach);
    defer pj.deinit();

    // 4. Wide chunk
    var pw = try dsv41_plan.recordChecked(m, testing.allocator, .{ .phase = .wide, .rows = 24, .n = 0, .want = .last, .route_spec = false }, reach);
    defer pw.deinit();
}

fn checkReplayParity(m: *dsv41_model.Model, reach: usize, chunk_max: usize) !void {
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    // Reference outputs on pool before installing plans
    const prompt = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69 };
    const prefill_ref = blk: {
        try dsv41_model.reserveNew(m, reach);
        const a_pre = m.arm(.prefill);
        defer a_pre.end();
        const lg = try dsv41_model.extendVision(m, &prompt, .last, dsv41_weights.SPAN, null);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(prefill_ref);
    const step_ref = blk: {
        const a_step = m.arm(.step);
        defer a_step.end();
        const lg = try dsv41_model.extend(m, &.{7}, .last);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(step_ref);
    var draft_ref = if (m.dspark != null) try dsv41_forward.draftMeasured(m, 7, .conf, null, null) else null;
    defer if (draft_ref) |*d| d.deinit();
    dsv41_model.resetState(m);

    // Record + makeArena
    const plans = try dsv41_plan.record(m, testing.allocator, reach, chunk_max, 0);
    m.plans = plans;
    try dsv41_plan.makeArena(m, plans);
    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    core.testPtrs().arena_check_byte.* = 0xFF;
    defer core.testPtrs().arena_check_byte.* = null;
    const hits = core.testPtrs().arena_check_hits.*;

    try dsv41_model.reserveNew(m, reach);
    {
        const wide_lg = try dsv41_plan.wide(m, &prompt, .last, null);
        defer _ = mlx.mlx_array_free(wide_lg);
        try testing.expectEqualSlices(f32, prefill_ref, try evalSlice(wide_lg));
    }

    {
        const step_lg = try dsv41_plan.run(m, &.{7}, .last, null);
        defer _ = mlx.mlx_array_free(step_lg);
        try testing.expectEqualSlices(f32, step_ref, try evalSlice(step_lg));
    }

    if (draft_ref) |*dr| {
        var got_d = try dsv41_plan.runDraft(m, 7, .conf, null, null);
        defer got_d.deinit();
        try testing.expectEqualSlices(u32, dr.ids, got_d.ids);
        try testing.expectEqualSlices(f32, dr.conf, got_d.conf);
        const v_ids = got_d.ids[0..@min(got_d.ids.len, 3)];
        const v_lg = try dsv41_plan.runVerify(m, v_ids);
        _ = mlx.mlx_array_free(v_lg);
        try dsv41_plan.runFinishVerify(m, 0);
    }
    try testing.expectEqual(hits, core.testPtrs().arena_check_hits.*);
    dsv41_model.resetState(m);
}

test "dsv41 plan: record, arena replay bit-exact parity vs pool, DSpark round, and wide chunk with clean canaries (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    var pack = try Packed.open("DSV41_STQ_TINY", true);
    defer pack.deinit();
    const m = pack.mdl;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 96);
    try checkReplayParity(m, reach, @min(32, reach));
}

test "dsv41 plan: record, arena replay bit-exact parity vs pool on FP8/MXFP4 pack with clean canaries (DSV41_TINY)" {
    try mlx.requireGpu();
    var pack = try Packed.open("DSV41_TINY", true);
    defer pack.deinit();
    const m = pack.mdl;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 96);
    try checkReplayParity(m, reach, @min(32, reach));
}

test "dsv41 plan: joined replay bit-exact parity vs pool under closed pool (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    var pack = try Packed.open("DSV41_STQ_TINY", false);
    defer pack.deinit();
    const m = pack.mdl;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 64);
    const chunk_max: usize = @min(24, reach);

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const serves_was = m.serves_rows;
    m.serves_rows = true;
    defer m.serves_rows = serves_was;

    var req0 = try dsv41_model.Request.init(testing.allocator, 0);
    defer req0.deinit();
    var req1 = try dsv41_model.Request.init(testing.allocator, 0);
    defer req1.deinit();
    try m.makeRequestLogits(&req0);
    try m.makeRequestLogits(&req1);

    const prompt0 = [_]u32{ 1, 5, 9, 13, 17, 21 };
    const prompt1 = [_]u32{ 2, 6, 10, 14 };
    const step0 = [_]u32{25};
    const step1 = [_]u32{18};
    const segs = [_]dsv41_forward.Seg{
        .{ .request = &req0, .ids = &step0 },
        .{ .request = &req1, .ids = &step1 },
    };

    const ref_rows = blk: {
        {
            const l0 = dsv41_model.lend(m, &req0);
            defer l0.end();
            try dsv41_model.reserveNew(m, reach);
            const ap = m.arm(.prefill);
            defer ap.end();
            _ = mlx.mlx_array_free(try dsv41_model.extendVision(m, &prompt0, .last, dsv41_weights.SPAN, null));
        }
        {
            const l1 = dsv41_model.lend(m, &req1);
            defer l1.end();
            try dsv41_model.reserveNew(m, reach);
            const ap = m.arm(.prefill);
            defer ap.end();
            _ = mlx.mlx_array_free(try dsv41_model.extendVision(m, &prompt1, .last, dsv41_weights.SPAN, null));
        }
        const ar = m.arm(.rows);
        defer ar.end();
        const jlg = try dsv41_forward.extendRows(m, &segs);
        defer _ = mlx.mlx_array_free(jlg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(jlg));
    };
    defer testing.allocator.free(ref_rows);

    {
        const l0 = dsv41_model.lend(m, &req0);
        defer l0.end();
        dsv41_model.resetState(m);
    }
    {
        const l1 = dsv41_model.lend(m, &req1);
        defer l1.end();
        dsv41_model.resetState(m);
    }

    const plans = try dsv41_plan.record(m, testing.allocator, reach, chunk_max, 2);
    m.plans = plans;
    try dsv41_plan.makeArena(m, plans);
    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};

    {
        const l0 = dsv41_model.lend(m, &req0);
        defer l0.end();
        try dsv41_model.reserveNew(m, reach);
        _ = mlx.mlx_array_free(try dsv41_plan.wide(m, &prompt0, .last, null));
    }
    {
        const l1 = dsv41_model.lend(m, &req1);
        defer l1.end();
        try dsv41_model.reserveNew(m, reach);
        _ = mlx.mlx_array_free(try dsv41_plan.wide(m, &prompt1, .last, null));
    }

    var views: [2]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (views) |v| if (v.ctx != null) {
        _ = mlx.mlx_array_free(v);
    };
    try dsv41_plan.runJoined(m, &segs, false, &views);
    const vocab = m.cfg.vocab;
    try testing.expectEqualSlices(f32, ref_rows[0..vocab], try evalSlice(views[0]));
    try testing.expectEqualSlices(f32, ref_rows[vocab .. 2 * vocab], try evalSlice(views[1]));
}

test "dsv41 plan: borrow-as-alias shares arena tail across wide prefill and narrow decode under closed pool (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    var pack = try Packed.open("DSV41_STQ_TINY", false);
    defer pack.deinit();
    const m = pack.mdl;
    try testing.expect(m.cfg.layers > 4);
    const stq = dsv41_state.stqExpertsOf(pack.loaded.xfm) orelse return error.MissingExpertStream;
    const engine = @import("dsv41_forward_call.zig").stqStreamEngine(stq);
    engine.borrow_from = 4;

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const reach: usize = @min(@as(usize, m.cfg.max_pos), 96);
    var prompt: [24]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast(1 + i * 4);

    // Reference outputs on pool before installing plans / alias slabs.
    const prefill_ref = blk: {
        try dsv41_model.reserveNew(m, reach);
        const a_pre = m.arm(.prefill);
        defer a_pre.end();
        const lg = try dsv41_model.extendVision(m, &prompt, .last, dsv41_weights.SPAN, null);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(prefill_ref);
    const step_ref = blk: {
        const a_step = m.arm(.step);
        defer a_step.end();
        const lg = try dsv41_model.extendVision(m, &.{7}, .last, dsv41_weights.SPAN, null);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(step_ref);
    dsv41_model.resetState(m);

    const plans = try dsv41_plan.record(m, testing.allocator, reach, 24, 0);
    m.plans = plans;
    try dsv41_plan.makeArenaWithBorrow(m, plans, engine);
    try testing.expect(core.arenaTail() != null);
    try testing.expect(!core.arenaLeaseHeld());
    try testing.expect(engine.layers[4].aliased);
    try testing.expect(!engine.layers[3].aliased);

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};

    for (0..2) |_| {
        try dsv41_model.reserveNew(m, reach);
        {
            const wide_lg = try dsv41_plan.wide(m, &prompt, .last, null);
            defer _ = mlx.mlx_array_free(wide_lg);
            try testing.expect(core.arenaLeaseHeld());
            try testing.expect(engine.layers[4].borrowed);
            try testing.expectEqualSlices(f32, prefill_ref, try evalSlice(wide_lg));
        }
        {
            const step_lg = try dsv41_plan.run(m, &.{7}, .last, null);
            defer _ = mlx.mlx_array_free(step_lg);
            try testing.expect(!core.arenaLeaseHeld());
            try testing.expect(!engine.layers[4].borrowed);
            try testing.expect(engine.layers[4].aliased);
            try testing.expectEqualSlices(f32, step_ref, try evalSlice(step_lg));
        }
        dsv41_model.resetState(m);
    }
}

test "dsv41 plan: held logits view with rotated logits_turn stays in-place without PlanEscape (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    var pack = try Packed.open("DSV41_STQ_TINY", false);
    defer pack.deinit();
    const m = pack.mdl;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 64);

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const prompt = [_]u32{ 1, 5, 9, 13, 17, 21 };
    const ref0 = blk: {
        try dsv41_model.reserveNew(m, reach);
        const ap = m.arm(.prefill);
        defer ap.end();
        _ = mlx.mlx_array_free(try dsv41_model.extendVision(m, &prompt, .last, dsv41_weights.SPAN, null));
        const as0 = m.arm(.step);
        defer as0.end();
        const lg = try dsv41_model.extend(m, &.{7}, .last);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(ref0);
    const ref1 = blk: {
        const as1 = m.arm(.step);
        defer as1.end();
        const lg = try dsv41_model.extend(m, &.{8}, .last);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(ref1);
    dsv41_model.resetState(m);

    const plans = try dsv41_plan.record(m, testing.allocator, reach, @min(16, reach), 0);
    m.plans = plans;
    try dsv41_plan.makeArena(m, plans);
    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};

    try dsv41_model.reserveNew(m, reach);
    defer dsv41_model.resetState(m);
    _ = mlx.mlx_array_free(try dsv41_plan.wide(m, &prompt, .last, null));

    const lg0 = try dsv41_plan.run(m, &.{7}, .last, null);
    defer _ = mlx.mlx_array_free(lg0);
    const blocks: *[2]?mlx.mlx_array = if (m.bound) |r| &r.logits_fixed else &m.logits_fixed;
    const turn_ptr: *u1 = if (m.bound) |r| &r.logits_turn else &m.logits_turn;
    // `lg0` holds the previously written slot (`turn_ptr.* ^ 1`); the other slot is still sole.
    const held_slot = turn_ptr.* ^ 1;
    try testing.expect(!try mlx.engine.sole(blocks[held_slot].?));
    try testing.expect(try mlx.engine.sole(blocks[turn_ptr.*].?));
    // Reproduce `queuedHead` + `settleLast` rollback: rotate `logits_turn` back onto the slot `lg0` still holds.
    turn_ptr.* = held_slot;

    const lg1 = try dsv41_plan.run(m, &.{8}, .last, null);
    defer _ = mlx.mlx_array_free(lg1);
    try testing.expect(!try mlx.engine.sole(blocks[held_slot].?));
    try testing.expect(!try mlx.engine.sole(blocks[held_slot ^ 1].?));
    try testing.expectEqualSlices(f32, ref0, try evalSlice(lg0));
    try testing.expectEqualSlices(f32, ref1, try evalSlice(lg1));
}

test "dsv41 plan: aliasEngineForServing gates tail aliasing to streamed loads unless force_alias_for_test is set" {
    const expert_plan = @import("../expert_plan_types.zig");
    const expert_stream = @import("../expert_stream_types.zig");
    const was_force = dsv41_plan.forceAliasForTestPtr().*;
    defer dsv41_plan.forceAliasForTestPtr().* = was_force;
    dsv41_plan.forceAliasForTestPtr().* = false;

    try testing.expect(dsv41_plan.aliasEngineForServing(null) == null);

    var eng: expert_stream.Engine = undefined;
    eng.plan = std.mem.zeroes(expert_plan.CachePlan);
    eng.plan.resident = false;
    try testing.expectEqual(@as(?*expert_stream.Engine, &eng), dsv41_plan.aliasEngineForServing(&eng));

    eng.plan.resident = true;
    try testing.expect(dsv41_plan.aliasEngineForServing(&eng) == null);

    dsv41_plan.forceAliasForTestPtr().* = true;
    try testing.expectEqual(@as(?*expert_stream.Engine, &eng), dsv41_plan.aliasEngineForServing(&eng));
}

test "dsv41 plan: resident planBuild skips tail aliasing and performs zero SSD fills across prefill and decode (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    {
        var pack = try Packed.open("DSV41_STQ_TINY", false);
        defer pack.deinit();
        const m = pack.mdl;
        try testing.expect(m.cfg.layers > 4);
        const stq = dsv41_state.stqExpertsOf(pack.loaded.xfm) orelse return error.MissingExpertStream;
        const engine = @import("dsv41_forward_call.zig").stqStreamEngine(stq);
        try testing.expect(engine.plan.resident);
        engine.borrow_from = 4;

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();

        const reach: usize = @min(@as(usize, m.cfg.max_pos), 96);
        var prompt: [24]u32 = undefined;
        for (&prompt, 0..) |*tok, i| tok.* = @intCast(1 + i * 4);

        // Reference outputs on pool before planBuild installs the static arena.
        const prefill_ref = blk: {
            try dsv41_model.reserveNew(m, reach);
            const a_pre = m.arm(.prefill);
            defer a_pre.end();
            const lg = try dsv41_model.extendVision(m, &prompt, .last, dsv41_weights.SPAN, null);
            defer _ = mlx.mlx_array_free(lg);
            break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
        };
        defer testing.allocator.free(prefill_ref);
        const step_ref = blk: {
            const a_step = m.arm(.step);
            defer a_step.end();
            const lg = try dsv41_model.extendVision(m, &.{7}, .last, dsv41_weights.SPAN, null);
            defer _ = mlx.mlx_array_free(lg);
            break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
        };
        defer testing.allocator.free(step_ref);
        dsv41_model.resetState(m);

        pack.loaded.xfm.config.static_prefill_chunk = 2048;
        const dsv41_arch = @import("arch.zig");
        try dsv41_arch.planBuild(pack.loaded.xfm);
        const plans = m.plans orelse return error.TestUnexpectedResult;
        try testing.expect(reach <= plans.reach);
        try testing.expect(plans.host.alias_engine == null);
        try testing.expect(core.arenaTail() == null);
        try testing.expect(!core.arenaLeaseHeld());
        try testing.expectEqual(@as(usize, 0), engine.grouped_union.len);
        for (engine.layers) |*layer| {
            try testing.expect(!layer.aliased);
            try testing.expect(!layer.borrowed);
        }
        // Non-vacuous check: `.within_wide` had enough tail budget to alias at least one layer if not gated.
        const base_l = plans.layout();
        const narrow_g = @import("../tensor/plan/plan_api.zig").region.withNarrowHeadroom(plans.narrow, plans.alignment).scratch;
        const page: u64 = @max(std.heap.pageSize(), std.heap.page_size_max);
        const h_bytes = base_l.h * base_l.replicas;
        const keep = std.mem.alignForward(u64, h_bytes + narrow_g, page) - h_bytes;
        try testing.expect(engine.aliasPlan(engine.borrow_from, base_l.g -| keep).layer_count > 0);

        const pool_was = core.poolGate();
        try core.closePool(.refuse);
        defer core.closePool(pool_was) catch {};

        const fills_before = engine.fill_experts_total;
        try dsv41_model.reserveNew(m, reach);
        defer dsv41_model.resetState(m);
        const wide_lg = try dsv41_plan.wide(m, &prompt, .last, null);
        defer _ = mlx.mlx_array_free(wide_lg);
        try testing.expectEqualSlices(f32, prefill_ref, try evalSlice(wide_lg));
        try testing.expect(!core.arenaLeaseHeld());
        try testing.expect(!engine.layers[4].borrowed);

        const step_lg = try dsv41_plan.run(m, &.{7}, .last, null);
        defer _ = mlx.mlx_array_free(step_lg);
        try testing.expectEqualSlices(f32, step_ref, try evalSlice(step_lg));
        try testing.expectEqual(fills_before, engine.fill_experts_total);
    }
    try testing.expect(core.arenaLayout() == null);
    try testing.expectEqual(@as(u64, 0), core.arenaTotal());
}

test "dsv41 plan: mid-wide abort and sample_plan.begin both release the wide-arena tail alias lease (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const aliased0 = core.aliasedMappedTotal();
    {
        var pack = try Packed.open("DSV41_STQ_TINY", false);
        defer pack.deinit();
        const m = pack.mdl;
        try testing.expect(m.cfg.layers > 4);
        const stq = dsv41_state.stqExpertsOf(pack.loaded.xfm) orelse return error.MissingExpertStream;
        const engine = @import("dsv41_forward_call.zig").stqStreamEngine(stq);
        engine.borrow_from = 4;

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();

        const reach: usize = @min(@as(usize, m.cfg.max_pos), 96);
        const plans = try dsv41_plan.record(m, testing.allocator, reach, 24, 0);
        m.plans = plans;
        try @import("dsv41_sample_plan.zig").record(m, plans, .{});
        const mapped_before = core.mappedTotal();
        try dsv41_plan.makeArenaWithBorrow(m, plans, engine);
        try testing.expect(core.arenaTail() != null);
        try testing.expect(plans.host.alias_bytes > 0);
        // Aliased expert slabs borrow the wide arena's single MTLBuffer at Store.at: zero duplicate Metal bytes.
        try testing.expectEqual(aliased0, core.aliasedMappedTotal());
        try testing.expect(core.mappedTotal() < mapped_before);
        try testing.expect(engine.layers[4].aliased);
        try testing.expect(!core.arenaLeaseHeld());

        // 1. Mid-wide failure (WideGuard.deinit without finish) MUST call abortWide AND release the alias lease.
        {
            var wg = try plans.host.beginWide();
            defer wg.deinit();
            try testing.expect(core.arenaLeaseHeld());
            try testing.expect(engine.layers[4].borrowed);
        }
        try testing.expect(!core.arenaLeaseHeld());
        try testing.expect(!engine.layers[4].borrowed);

        // 2. Narrow sample_plan.begin MUST release a held wide-arena tail lease before entering narrow.
        {
            var wg = try plans.host.beginWide();
            defer wg.deinit();
            try wg.finish();
        }
        try testing.expect(core.arenaLeaseHeld());
        try testing.expect(engine.layers[4].borrowed);
        const sample_plan = @import("dsv41_sample_plan.zig");
        try testing.expect(try sample_plan.begin(m, .{ .entry = .step, .greedy = true }));
        defer sample_plan.fail(m);
        try testing.expect(!core.arenaLeaseHeld());
        try testing.expect(!engine.layers[4].borrowed);
        try sample_plan.end(m);
    }
    try testing.expectEqual(aliased0, core.aliasedMappedTotal());
}

test "dsv41 plan: cached plan envelope matches cold probe bit-for-bit and runs forwards with zero PlanMiss (DSV41_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = testing.io;
    var pack = try Packed.open("DSV41_TINY", true);
    defer pack.deinit();

    const dsv41_arch = @import("arch.zig");
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const plan_region = @import("../tensor/plan/plan_region.zig");
    const reg = mlx.engine.pipeline_registry;
    const stock = mlx.engine.stock_kernels;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    cooler_pipelines.shared().root_hook = tmp.dir;
    defer cooler_pipelines.shared().root_hook = null;
    defer cooler_pipelines.forget();
    defer reg.resetForTest();
    cooler_pipelines.planEnvelopeForTestPtr().* = true;
    defer cooler_pipelines.planEnvelopeForTestPtr().* = false;

    const m = pack.mdl;
    const scope = dsv41_arch.coolerPipelineScope(&pack.loaded.config);
    const seed_recipe: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedbfloat16", .key = "rms_loopedbfloat16" };
    const chunk: u32 = @min(32, @as(u32, @intCast(m.cfg.max_pos)));

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const identity: manifest.Key = .{ .scope = scope, .build = @splat('a') };
    var cold_key: [32]u8 = undefined;
    // 1. Cold load: full dry probes + writes .plan.bin + manifest.bin.
    reg.resetForTest();
    var cold_narrow: plan_region.Need = undefined;
    var cold_encode: plan_region.Need = undefined;
    var cold_region: plan_region.Need = undefined;
    var cold_region_rows: usize = 0;
    var cold_layout: plan_region.Layout = undefined;
    var cold_logits: []f32 = &.{};
    defer a.free(cold_logits);
    {
        var pp = cooler_pipelines.beginScope(a, io, scope);
        defer pp.deinit();
        pp.plan_identity = identity;
        try testing.expect(!pp.settle());
        try testing.expect(!cooler_pipelines.planEnvelopeReadAllowed());

        try dsv41_arch.planRecord(pack.loaded.xfm, null);
        _ = try dsv41_arch.planArena(pack.loaded.xfm, chunk);
        try dsv41_arch.planBuild(pack.loaded.xfm);

        const p = m.plans orelse return error.MissingPlans;
        cold_key = p.envelope_key orelse return error.MissingEnvelopeKey;
        cold_narrow = p.narrow;
        cold_encode = p.encode;
        cold_region = p.region;
        cold_region_rows = p.region_rows;
        cold_layout = p.layout();

        dsv41_model.resetState(m);
        defer dsv41_model.resetState(m);
        try dsv41_model.reserveNew(m, chunk);
        mlx.engine.close();
        const prompt = [_]u32{ 1, 2, 3, 4, 5, 6 };
        const pre = try dsv41_plan.wide(m, &prompt, .last, null);
        _ = mlx.mlx_array_free(pre);
        const lg = try dsv41_plan.run(m, &.{7}, .last, null);
        defer _ = mlx.mlx_array_free(lg);
        cold_logits = try a.dupe(f32, try evalSlice(lg));

        reg.record(seed_recipe);
        pp.store();
    }

    // Tear down plans to simulate a fresh process.
    if (m.plans) |p| {
        p.deinit();
        a.destroy(p);
        m.plans = null;
    }
    reg.resetForTest();
    stock.forget(seed_recipe.key);

    // A different pipeline build can read the matching plan without skipping its own warm.
    {
        var pp = cooler_pipelines.begin(a, io, tmp.dir, "", .{ .scope = scope, .build = @splat('z') }, 0);
        defer pp.deinit();
        pp.plan_identity = identity;
        try testing.expectEqual(cooler_pipelines.Case.other_build, pp.case);
        try testing.expect(!pp.settle());
        try testing.expect(!cooler_pipelines.planEnvelopeReadAllowed());
        var hit = cooler_pipelines.loadHostPlan(a, dsv41_plan.envelope_arch, cold_key) orelse return error.ExpectedEnvelopeHit;
        defer hit.deinit(a);
        try testing.expectEqual(cold_narrow.scratch, hit.narrow.scratch);
    }
    reg.resetForTest();
    stock.forget(seed_recipe.key);

    // 2. Warm load: trusted .same manifest hit -> restores from cached envelope (skipping dry probes).
    {
        var pp = cooler_pipelines.beginScope(a, io, scope);
        defer pp.deinit();
        pp.plan_identity = identity;
        try testing.expect(pp.settle());
        try testing.expect(cooler_pipelines.planEnvelopeReadAllowed());

        try dsv41_arch.planRecord(pack.loaded.xfm, null);
        const rec_p = m.recorded orelse return error.MissingPlans;
        try testing.expect(!rec_p.envelope_dirty);
        _ = try dsv41_arch.planArena(pack.loaded.xfm, chunk);
        try testing.expect(!rec_p.envelope_dirty);
        try dsv41_arch.planBuild(pack.loaded.xfm);

        const p = m.plans orelse return error.MissingPlans;
        try testing.expectEqual(cold_narrow, p.narrow);
        try testing.expectEqual(cold_encode, p.encode);
        try testing.expectEqual(cold_region, p.region);
        try testing.expectEqual(cold_region_rows, p.region_rows);
        try testing.expectEqual(cold_layout, p.layout());

        dsv41_model.resetState(m);
        defer dsv41_model.resetState(m);
        try dsv41_model.reserveNew(m, chunk);
        mlx.engine.close();
        mlx.engine.trim();

        const prev_gate = core.poolGate();
        try core.closePool(.refuse);
        defer core.closePool(prev_gate) catch {};

        const before = core.stats();
        const prompt = [_]u32{ 1, 2, 3, 4, 5, 6 };
        const pre = try dsv41_plan.wide(m, &prompt, .last, null);
        _ = mlx.mlx_array_free(pre);
        const lg = try dsv41_plan.run(m, &.{7}, .last, null);
        defer _ = mlx.mlx_array_free(lg);
        try testing.expectEqual(@as(u64, 1), core.stats().executions - before.executions);
        try testing.expectEqualSlices(f32, cold_logits, try evalSlice(lg));
    }
}

/// Reference `.finish_verify_joined` trace whose prep runs a full `extendRows` forward, used to pin exact trace
/// and narrow-envelope parity against `dsv41_plan.recordPasses`'s direct dry verify seeding.
fn recordFinishVerifyJoinedViaExtendRows(
    m: *dsv41_model.Model,
    gpa: std.mem.Allocator,
    groups: []const u32,
    accepteds: []const usize,
    n: usize,
    reach: usize,
) !@import("../tensor/plan/plan_trace.zig").Trace {
    const plan = @import("../tensor/plan/plan_api.zig");
    const cfg_mod = @import("dsv41_config.zig");
    const store_mod = @import("dsv41_store.zig");
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const serves_was = m.serves_rows;
    defer m.serves_rows = serves_was;
    m.serves_rows = true;

    const held_logits = m.logits_fixed;
    const held_turn = m.logits_turn;
    const held_pick = m.pick_fixed;
    const held_pick_turn = m.pick_turn;
    const held_ids = m.ids_fixed;
    const held_pf = m.pass_fixed;
    m.logits_fixed = .{ null, null };
    m.pick_fixed = .{ null, null };
    m.ids_fixed = null;
    m.pass_fixed = null;
    defer {
        m.freeLogitsBlocks();
        if (m.ids_fixed) |a| _ = mlx.mlx_array_free(a);
        m.freePassFixed();
        m.logits_fixed = held_logits;
        m.logits_turn = held_turn;
        m.pick_fixed = held_pick;
        m.pick_turn = held_pick_turn;
        m.ids_fixed = held_ids;
        m.pass_fixed = held_pf;
    }

    var reqs: [16]dsv41_model.Request = undefined;
    var req_made: usize = 0;
    defer for (reqs[0..req_made]) |*r| {
        r.model = null;
        r.deinit();
    };
    var seg_ids: [16][cfg_mod.ring_slack]u32 = @splat(@splat(0));
    var segs: [16]dsv41_forward.Seg = undefined;
    var rptrs: [16]*dsv41_model.Request = undefined;

    dsv41_model.resetState(m);
    defer dsv41_model.resetState(m);

    {
        var prep_rec = plan.Recorder.begin(gpa);
        defer prep_rec.deinit();
        var prep_driver: plan.Driver = .{ .gpa = gpa };
        defer prep_driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &prep_driver } }, &prep_rec);
        defer core.endRecording() catch {};

        try m.makeLogitsBlocks();
        try m.makeIdsBlock();
        for (groups, 0..) |w, i| {
            reqs[i] = try dsv41_model.Request.init(gpa, 0);
            req_made = i + 1;
            const gl = dsv41_model.lend(m, &reqs[i]);
            defer gl.end();
            try dsv41_plan.dryState(m, n, reach);
            try m.makeRequestLogits(&reqs[i]);
            rptrs[i] = &reqs[i];
            segs[i] = .{ .request = &reqs[i], .ids = seg_ids[i][0..w] };
            if (w > 1) try dsv41_forward.beginVerifyReq(m, &reqs[i], w);
        }
        const armed = m.arm(.rows);
        defer armed.end();
        const jlg = try dsv41_forward.extendRows(m, segs[0..groups.len]);
        defer _ = mlx.mlx_array_free(jlg);
        const s = dsv41_model.stateStream(m);
        var start: usize = 0;
        for (segs[0..groups.len], 0..) |sg, i| {
            const v = try store_mod.writeGroupBlock(&reqs[i].logits_fixed, &reqs[i].logits_turn, jlg, @intCast(start), @intCast(start + sg.ids.len), m.logits_rows, s);
            _ = mlx.mlx_array_free(v);
            start += sg.ids.len;
        }
    }

    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    var driver: plan.Driver = .{ .gpa = gpa };
    defer driver.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = .zeros } }, &rec);
        defer core.endRecording() catch {};
        try dsv41_forward.finishVerifyJoined(m, rptrs[0..groups.len], accepteds);
    }
    return rec.end();
}

/// Reference `.finish_verify` trace whose prep runs a full `verify` forward.
fn recordFinishVerifyViaVerify(
    m: *dsv41_model.Model,
    gpa: std.mem.Allocator,
    rows: usize,
    keep: usize,
    n: usize,
    reach: usize,
) !@import("../tensor/plan/plan_trace.zig").Trace {
    const plan = @import("../tensor/plan/plan_api.zig");
    const cfg_mod = @import("dsv41_config.zig");
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const held_logits = m.logits_fixed;
    const held_turn = m.logits_turn;
    const held_pick = m.pick_fixed;
    const held_pick_turn = m.pick_turn;
    const held_ids = m.ids_fixed;
    const held_pf = m.pass_fixed;
    m.logits_fixed = .{ null, null };
    m.pick_fixed = .{ null, null };
    m.ids_fixed = null;
    m.pass_fixed = null;
    defer {
        m.freeLogitsBlocks();
        if (m.ids_fixed) |a| _ = mlx.mlx_array_free(a);
        m.freePassFixed();
        m.logits_fixed = held_logits;
        m.logits_turn = held_turn;
        m.pick_fixed = held_pick;
        m.pick_turn = held_pick_turn;
        m.ids_fixed = held_ids;
        m.pass_fixed = held_pf;
    }

    var ids: [cfg_mod.ring_slack]u32 = @splat(0);
    dsv41_model.resetState(m);
    defer dsv41_model.resetState(m);

    {
        var prep_rec = plan.Recorder.begin(gpa);
        defer prep_rec.deinit();
        var prep_driver: plan.Driver = .{ .gpa = gpa };
        defer prep_driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &prep_driver } }, &prep_rec);
        defer core.endRecording() catch {};

        try m.makeLogitsBlocks();
        try m.makeIdsBlock();
        try dsv41_plan.dryState(m, n, reach);
        const vlg = try dsv41_forward.verify(m, ids[0..rows]);
        _ = mlx.mlx_array_free(vlg);
    }

    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    var driver: plan.Driver = .{ .gpa = gpa };
    defer driver.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = .zeros } }, &rec);
        defer core.endRecording() catch {};
        try dsv41_forward.finishVerify(m, keep - 1);
    }
    return rec.end();
}

test "dsv41 plan: dry probes start zero Engram prefetches on uncached tables, cap dryState hist to max_ngram, and seed finish_verify without running extendRows (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const engram = @import("../engram.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const plan_trace = @import("../tensor/plan/plan_trace.zig");

    var pack = try Packed.open("DSV41_STQ_TINY", true);
    defer pack.deinit();
    const m = pack.mdl;
    if (m.engrams.len == 0 or m.hash == null or m.dspark == null) return error.SkipZigTest;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 128);

    // 1. Dry probes with uncached Engram tables must start 0 engram.Prefetch jobs and 0 shard reads.
    {
        const ahead_was = m.decode_engram_ahead;
        defer m.decode_engram_ahead = ahead_was;
        m.decode_engram_ahead = true;

        var saved_caches: [engram.max_modules]?*@import("../engram_store_types.zig").RowCache = @splat(null);
        var reads = std.atomic.Value(u64).init(0);
        for (m.engrams, 0..) |*e, i| {
            saved_caches[i] = e.table.cache;
            e.table.cache = null;
            e.table.rows_read = &reads;
        }
        defer for (m.engrams, 0..) |*e, i| {
            e.table.cache = saved_caches[i];
            e.table.rows_read = null;
        };

        const starts0 = engram.Prefetch.startsForTest().load(.monotonic);
        var p_fwd1 = try dsv41_plan.recordPasses(m, testing.allocator, .{ .phase = .forward, .rows = 1, .n = 8, .want = .last, .route_spec = m.route_spec }, reach, .zeros, .zeros);
        defer p_fwd1.deinit();
        var p_fwd4 = try dsv41_plan.recordPasses(m, testing.allocator, .{ .phase = .forward, .rows = 4, .n = 8, .want = .last, .route_spec = m.route_spec }, reach, .zeros, .zeros);
        defer p_fwd4.deinit();
        const jgroups = [_]u32{ 3, 2 };
        const jns = [_]usize{ 8, 8 };
        var p_joined = try dsv41_plan.recordPasses(m, testing.allocator, .{ .phase = .joined, .rows = 5, .groups = &jgroups, .ns = &jns, .lazy_head = m.lazy_head, .route_spec = m.route_spec }, reach, .zeros, .zeros);
        defer p_joined.deinit();
        var p_wide = try dsv41_plan.recordPasses(m, testing.allocator, .{ .phase = .wide, .rows = 24, .n = 0, .want = .last, .route_spec = false }, reach, .zeros, .zeros);
        defer p_wide.deinit();

        try testing.expectEqual(@as(u64, 0), engram.Prefetch.startsForTest().load(.monotonic) - starts0);
        try testing.expectEqual(@as(u64, 0), reads.load(.monotonic));
    }

    // 2. dryState caps st.hist to @min(n, max_ngram) even at large n = 100_000.
    {
        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        dsv41_model.resetState(m);
        defer dsv41_model.resetState(m);

        var rec = plan.Recorder.begin(testing.allocator);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = testing.allocator };
        defer driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
        defer core.endRecording() catch {};

        try dsv41_plan.dryState(m, 100_000, 100_000);
        const st = try dsv41_model.ensureState(m);
        try testing.expectEqual(@as(usize, 100_000), st.n);
        try testing.expect(st.hist.items.len <= m.cfg.engram.max_ngram);
        try testing.expectEqual(@as(usize, m.cfg.engram.max_ngram), st.hist.items.len);

        dsv41_model.resetState(m);
        try dsv41_plan.dryState(m, 2, 128);
        const st_small = try dsv41_model.ensureState(m);
        try testing.expectEqual(@as(usize, 2), st_small.hist.items.len);
        dsv41_model.resetState(m);
    }

    // 3. finish_verify_joined and finish_verify seed dry state with 0 prep dispatches AND match full-forward prep bit-for-bit.
    const joined_cases = [_]struct { groups: []const u32, accepteds: []const usize, n: usize }{
        .{ .groups = &.{4}, .accepteds = &.{0}, .n = 6 },
        .{ .groups = &.{4}, .accepteds = &.{3}, .n = 7 },
        .{ .groups = &.{ 3, 2 }, .accepteds = &.{ 0, 0 }, .n = 6 },
        .{ .groups = &.{ 3, 2 }, .accepteds = &.{ 1, 1 }, .n = 7 },
        .{ .groups = &.{ 3, 2 }, .accepteds = &.{ 2, 1 }, .n = 7 },
        .{ .groups = &.{ 2, 2, 2 }, .accepteds = &.{ 0, 1, 0 }, .n = 7 },
    };
    for (joined_cases) |tc| {
        var total: usize = 0;
        for (tc.groups) |w| total += w;
        var ns: [16]usize = @splat(tc.n);
        var got = try dsv41_plan.recordPasses(m, testing.allocator, .{
            .phase = .finish_verify_joined,
            .rows = total,
            .groups = tc.groups,
            .ns = ns[0..tc.groups.len],
            .accepteds = tc.accepteds,
        }, reach, .zeros, .zeros);
        defer got.deinit();
        try testing.expectEqual(@as(u32, 0), dsv41_plan.lastPrepDeathsForTestPtr().*);
        try testing.expectEqual(@as(usize, 1), got.traces.len);

        var ref = try recordFinishVerifyJoinedViaExtendRows(m, testing.allocator, tc.groups, tc.accepteds, tc.n, reach);
        defer ref.deinit();
        try testing.expect(plan_trace.firstDifference(got.traces[0].view(), ref.view()) == null);
        const got_need = try plan.region.needWithGuard(testing.allocator, &got.traces[0], plan.region.default_alignment, plan.region.test_guard);
        const ref_need = try plan.region.needWithGuard(testing.allocator, &ref, plan.region.default_alignment, plan.region.test_guard);
        try testing.expectEqual(ref_need, got_need);
    }

    const solo_cases = [_]struct { rows: usize, keep: usize, n: usize }{
        .{ .rows = 4, .keep = 1, .n = 6 },
        .{ .rows = 4, .keep = 2, .n = 7 },
        .{ .rows = 4, .keep = 4, .n = 7 },
    };
    for (solo_cases) |tc| {
        var got = try dsv41_plan.recordPasses(m, testing.allocator, .{
            .phase = .finish_verify,
            .rows = tc.rows,
            .n = tc.n,
            .keep = tc.keep,
            .verify = true,
        }, reach, .zeros, .zeros);
        defer got.deinit();
        try testing.expectEqual(@as(u32, 0), dsv41_plan.lastPrepDeathsForTestPtr().*);
        try testing.expectEqual(@as(usize, 1), got.traces.len);

        var ref = try recordFinishVerifyViaVerify(m, testing.allocator, tc.rows, tc.keep, tc.n, reach);
        defer ref.deinit();
        try testing.expect(plan_trace.firstDifference(got.traces[0].view(), ref.view()) == null);
        const got_need = try plan.region.needWithGuard(testing.allocator, &got.traces[0], plan.region.default_alignment, plan.region.test_guard);
        const ref_need = try plan.region.needWithGuard(testing.allocator, &ref, plan.region.default_alignment, plan.region.test_guard);
        try testing.expectEqual(ref_need, got_need);
    }
}

test "dsv41 plan: recordPasses preserves preallocated pick_fixed and logits_fixed blocks" {
    try mlx.requireGpu();
    var pk = try Packed.open("DSV41_STQ_TINY", false);
    defer pk.deinit();
    const m = pk.mdl;
    if (m.logits_fixed[0] == null or m.pick_fixed[0] == null) try m.makeLogitsBlocks();
    const l0 = m.logits_fixed[0].?;
    const p0 = m.pick_fixed[0].?;
    const p1 = m.pick_fixed[1].?;
    try testing.expect(l0.ctx != null and p0.ctx != null and p1.ctx != null);

    const reach: usize = if (m.plans) |p| p.reach else @min(@as(usize, m.cfg.max_pos), 128);
    var got = try dsv41_plan.recordPasses(m, testing.allocator, .{ .phase = .wide, .rows = 24, .n = 0, .want = .last, .route_spec = false }, reach, .zeros, .zeros);
    defer got.deinit();

    try testing.expect(m.logits_fixed[0] != null and m.logits_fixed[0].?.ctx == l0.ctx);
    try testing.expect(m.pick_fixed[0] != null and m.pick_fixed[0].?.ctx == p0.ctx);
    try testing.expect(m.pick_fixed[1] != null and m.pick_fixed[1].?.ctx == p1.ctx);
}

test "dsv41 plan: the wide region holds a chunk at every aligned start below reach (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const plan = @import("../tensor/plan/plan_api.zig");
    var pk = try Packed.open("DSV41_STQ_TINY", false);
    defer pk.deinit();
    const m = pk.mdl;
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    try @import("arch.zig").planRecord(pk.loaded.xfm, null);
    const p = m.recorded orelse return error.MissingPlans;
    const rows: usize = @min(@as(usize, 24), p.reach);
    const region = try dsv41_plan.regionAt(m, p, rows);
    // A cold prefill starts its chunks at every multiple of the chunk width: the region recorded at a few starts
    // must hold each of them.
    var start: usize = 0;
    while (start + rows <= p.reach) : (start += rows) {
        var passes = try dsv41_plan.recordPasses(m, testing.allocator, .{ .phase = .wide, .rows = rows, .n = start, .want = .last, .route_spec = false }, p.reach, .zeros, .zeros);
        defer passes.deinit();
        var one: plan.region.Need = .{};
        try plan.probe.foldNeedSplit(testing.allocator, &one, &passes, p.alignment, p.guard, plan.region.wide_band_limit);
        testing.expect(one.scratch <= region.scratch) catch |err| {
            std.log.err("chunk at {d}: scratch {d} past the region's {d}", .{ start, one.scratch, region.scratch });
            return err;
        };
    }
}

test "dsv41 plan: wideRefusalInfo reads state without allocating and reports matching scratch or host bound" {
    try mlx.requireGpu();
    var pk = try Packed.open("DSV41_STQ_TINY", false);
    defer pk.deinit();
    const m = pk.mdl;
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    dsv41_model.resetState(m);
    try testing.expect(m.dec_state == null);

    var plans: dsv41_plan.Plans = .{
        .gpa = testing.allocator,
        .reach = 128,
        .region = .{ .scratch = 123_456, .host = 7_890 },
        .region_rows = 24,
    };

    const scratch_info = dsv41_plan.wideRefusalInfo(m, &plans, .{ .asked = 200_000, .room = 123_456, .host = false });
    try testing.expect(m.dec_state == null);
    try testing.expectEqual(@as(usize, 0), scratch_info.start);
    try testing.expectEqual(@as(u64, 123_456), scratch_info.recorded);

    const host_info = dsv41_plan.wideRefusalInfo(m, &plans, .{ .asked = 9_000, .room = 7_890, .host = true });
    try testing.expect(m.dec_state == null);
    try testing.expectEqual(@as(usize, 0), host_info.start);
    try testing.expectEqual(@as(u64, 7_890), host_info.recorded);

    const st = try dsv41_model.ensureState(m);
    defer dsv41_model.resetState(m);
    st.n = 37;
    const active_info = dsv41_plan.wideRefusalInfo(m, &plans, .{ .asked = 200_000, .room = 123_456, .host = false });
    try testing.expectEqual(@as(usize, 37), active_info.start);
    try testing.expectEqual(@as(u64, 123_456), active_info.recorded);
}

test "dsv41 plan: bounded affine region sweep matches exhaustive full sweep and stays O(1) at 320k-1M reach" {
    try mlx.requireGpu();
    const plan = @import("../tensor/plan/plan_api.zig");
    var pk = try Packed.open("DSV41_STQ_TINY", false);
    defer pk.deinit();
    const m = pk.mdl;
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const saved_tile = m.index_stream_tile;
    const saved_pack = m.pack_kv;
    defer {
        m.index_stream_tile = saved_tile;
        m.pack_kv = saved_pack;
    }

    const bruteSweep = struct {
        fn run(mdl: *dsv41_model.Model, pl: *const dsv41_plan.Plans, rows: usize) !plan.region.Need {
            const p0_hi = pl.reach -| rows;
            const ced = mdl.ced_split != null and rows > mdl.cfg.window;
            var worst: plan.region.Need = .{};
            var start: usize = 0;
            while (start <= p0_hi) : (start += rows) {
                for ([_]bool{ false, true }) |ced_skip| {
                    if (ced_skip and !ced) continue;
                    var passes = try dsv41_plan.recordPasses(mdl, testing.allocator, .{
                        .phase = .wide,
                        .rows = rows,
                        .n = start,
                        .want = .last,
                        .ced_skip = ced_skip,
                        .route_spec = false,
                    }, pl.reach, .zeros, .zeros);
                    defer passes.deinit();
                    try plan.probe.foldNeedSplit(testing.allocator, &worst, &passes, pl.alignment, pl.guard, plan.region.wide_band_limit);
                }
            }
            return worst;
        }
    }.run;

    // 1. Streaming regime (`index_stream_tile = 64`, `reach = 1024`) across multiple widths, including odd `rows = 25`
    // where `ratio = 2` does not divide `rows`, proving exact equality against exhaustive brute-force sweep.
    m.index_stream_tile = 64;
    for ([_]usize{ 24, 25, 32, 64 }) |rows| {
        var pl: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 1024 };
        defer pl.deinit();
        const fast = try dsv41_plan.sweepRegionWithStats(m, &pl, rows);
        const brute = try bruteSweep(m, &pl, rows);
        try testing.expectEqual(brute.scratch, fast.need.scratch);
        try testing.expectEqual(brute.host, fast.need.host);
        try testing.expectEqual(((pl.reach -| rows) / rows) + 1, fast.starts);
    }

    // 2. Non-periodic growth path (`pack_kv = false`, so bool candidate masks grow linearly with position).
    m.pack_kv = false;
    {
        var pl: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 1024 };
        defer pl.deinit();
        const fast = try dsv41_plan.sweepRegionWithStats(m, &pl, 32);
        const brute = try bruteSweep(m, &pl, 32);
        try testing.expectEqual(brute.scratch, fast.need.scratch);
        try testing.expectEqual(brute.host, fast.need.host);
    }
    m.pack_kv = saved_pack;

    // 3. O(1) periodic scalability (`cand_source = -1`, `ced_split = null` so every layer runs wide `rows > 16`,
    // matching real DeepSeek-V4.1 where `window = 128 > 16` and NAX `ids_only` keeps candidate state constant-size):
    // dry probe count stays identical across 4k->16k (tile 64) and 600k->1M->2M (production tile 65536) while proving
    // 100% of aligned starts.
    const saved_cand = m.cfg.cand_source;
    const saved_ced = m.ced_split;
    m.cfg.cand_source = -1;
    m.ced_split = null;
    m.index_stream_tile = 64;
    {
        defer {
            m.cfg.cand_source = saved_cand;
            m.ced_split = saved_ced;
        }
        var pl_1k: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 1024 };
        defer pl_1k.deinit();
        const fast_1k = try dsv41_plan.sweepRegionWithStats(m, &pl_1k, 32);
        const brute_1k = try bruteSweep(m, &pl_1k, 32);
        try testing.expectEqual(brute_1k.scratch, fast_1k.need.scratch);
        try testing.expectEqual(brute_1k.host, fast_1k.need.host);

        var pl_4k: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 4096 };
        defer pl_4k.deinit();
        const s4k = try dsv41_plan.sweepRegionWithStats(m, &pl_4k, 32);

        var pl_16k: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 16384 };
        defer pl_16k.deinit();
        const s16k = try dsv41_plan.sweepRegionWithStats(m, &pl_16k, 32);

        try testing.expectEqual(@as(usize, (4096 - 32) / 32 + 1), s4k.starts);
        try testing.expectEqual(@as(usize, (16384 - 32) / 32 + 1), s16k.starts);
        try testing.expectEqual(s4k.dry_probes, s16k.dry_probes);
        try testing.expect(s16k.dry_probes < 80);
        try testing.expectEqual(s4k.need.scratch, s16k.need.scratch);

        m.index_stream_tile = saved_tile;
        var pl_p600k: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 600_000 };
        defer pl_p600k.deinit();
        const sp600k = try dsv41_plan.sweepRegionWithStats(m, &pl_p600k, 512);

        var pl_p1m: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 1_048_576 };
        defer pl_p1m.deinit();
        const sp1m = try dsv41_plan.sweepRegionWithStats(m, &pl_p1m, 512);

        var pl_p2m: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 2_097_152 };
        defer pl_p2m.deinit();
        const sp2m = try dsv41_plan.sweepRegionWithStats(m, &pl_p2m, 512);

        try testing.expectEqual(@as(usize, (600_000 - 512) / 512 + 1), sp600k.starts);
        try testing.expectEqual(@as(usize, (1_048_576 - 512) / 512 + 1), sp1m.starts);
        try testing.expectEqual(@as(usize, (2_097_152 - 512) / 512 + 1), sp2m.starts);
        try testing.expectEqual(sp600k.dry_probes, sp1m.dry_probes);
        try testing.expectEqual(sp1m.dry_probes, sp2m.dry_probes);
        try testing.expect(sp2m.dry_probes < 80);
        try testing.expectEqual(sp600k.need.scratch, sp2m.need.scratch);
    }

    // 4. Real-scale 320k -> 1M full tiny fixture (including CED split + non-periodic growing bool candidate mask):
    // still covers 100% of aligned starts with >10x fewer dry probes than brute force.
    m.index_stream_tile = saved_tile;
    var pl_320k: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 320_000 };
    defer pl_320k.deinit();
    const s320k = try dsv41_plan.sweepRegionWithStats(m, &pl_320k, 512);

    var pl_1m: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 1_048_576 };
    defer pl_1m.deinit();
    const s1m = try dsv41_plan.sweepRegionWithStats(m, &pl_1m, 512);

    try testing.expectEqual(@as(usize, (320_000 - 512) / 512 + 1), s320k.starts);
    try testing.expectEqual(@as(usize, (1_048_576 - 512) / 512 + 1), s1m.starts);
    try testing.expect(s320k.dry_probes < 160);
    try testing.expect(s1m.dry_probes < 300);
    try testing.expect(s1m.need.scratch >= s320k.need.scratch);
}

test "dsv41 plan: streamed STQ wide split-bank dry recording covers two-chunk wideState+wideAhead under closed pool with clean canaries (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    var pack = try Packed.openStreamed("DSV41_STQ_TINY", false);
    defer pack.deinit();
    const m = pack.mdl;
    const stq = dsv41_state.stqExpertsOf(pack.loaded.xfm) orelse return error.MissingExpertStream;
    const engine = @import("dsv41_forward_call.zig").stqStreamEngine(stq);
    try testing.expect(!engine.plan.resident);
    const gl0 = engine.layers[0].grouped orelse return error.MissingExpertStream;
    try testing.expect(gl0.cache_ragged.count > 1);
    try testing.expectEqual(gl0.cache_ragged.count, gl0.union_ragged.count);

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const rows: usize = 24;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 96);
    try testing.expect(reach >= 2 * rows);

    // 1. Wide dry probe explores all 3 DryBankKind arms (.cache, .union, .split) deterministically across fills.
    const plan_api = @import("../tensor/plan/plan_api.zig");
    var branch_need: plan_api.region.Need = .{};
    {
        var pw = try dsv41_plan.recordChecked(m, testing.allocator, .{
            .phase = .wide,
            .rows = rows,
            .n = rows,
            .want = .last,
            .route_spec = false,
        }, reach);
        defer pw.deinit();
        try testing.expect(pw.traces.len >= 3);
        try plan_api.probe.foldNeedSplit(
            testing.allocator,
            &branch_need,
            &pw,
            plan_api.region.default_alignment,
            plan_api.region.test_guard,
            plan_api.region.wide_band_limit,
        );
    }

    // 2. Reference logits on pool for a two-chunk `{rows, rows}` prefill (`extendState` at 0 + `extendAhead` at `rows`).
    var c0: [rows]u32 = undefined;
    var c1: [rows]u32 = undefined;
    for (&c0, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % m.cfg.vocab);
    for (&c1, 0..) |*t, i| t.* = @intCast(((i + rows) * 7 + 3) % m.cfg.vocab);
    const ref_logits = blk: {
        try dsv41_model.reserveNew(m, reach);
        const ap = m.arm(.prefill);
        defer ap.end();
        if (m.ced_split != null and rows > m.cfg.window) {
            try dsv41_forward.extendState(m, &c0, dsv41_weights.SPAN, null, &.{});
        } else {
            _ = mlx.mlx_array_free(try dsv41_model.extendAhead(m, &c0, .last, dsv41_weights.SPAN, null, &.{}));
        }
        const lg = try dsv41_model.extendAhead(m, &c1, .last, dsv41_weights.SPAN, null, &.{});
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(ref_logits);
    dsv41_model.resetState(m);

    // 3. Record plans, mount arena with tail-aliasing, close pool, and replay `{rows, rows}` with canaries armed.
    const plans = try dsv41_plan.record(m, testing.allocator, reach, rows, 0);
    m.plans = plans;
    try testing.expect(plans.region.scratch >= branch_need.withBranchHalves().scratch);
    try dsv41_plan.makeArenaWithBorrow(m, plans, engine);
    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    core.testPtrs().arena_check_byte.* = 0xFF;
    defer core.testPtrs().arena_check_byte.* = null;
    const hits0 = core.testPtrs().arena_check_hits.*;

    try dsv41_model.reserveNew(m, reach);
    defer dsv41_model.resetState(m);
    if (m.ced_split != null and rows > m.cfg.window) {
        try dsv41_plan.wideState(m, &c0, null, &.{});
    } else {
        _ = mlx.mlx_array_free(try dsv41_plan.wideAhead(m, &c0, .last, null, &.{}));
    }
    const got_lg = try dsv41_plan.wideAhead(m, &c1, .last, null, &.{});
    defer _ = mlx.mlx_array_free(got_lg);
    try testing.expectEqualSlices(f32, ref_logits, try evalSlice(got_lg));
    try testing.expectEqual(hits0, core.testPtrs().arena_check_hits.*);
}

test "R4P-01 dsv41 plan: non-STQ extendRows and record succeed for joined >= 3 under sealed pool (DSV41_TINY)" {
    try mlx.requireGpu();
    if (std.c.getenv("DSV41_TINY") == null) return error.SkipZigTest;
    var pack = try Packed.open("DSV41_TINY", true);
    defer pack.deinit();
    const m = pack.mdl;
    try testing.expect(m.head.stq == null);
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 96);
    const chunk_max: usize = @min(32, reach);
    const prev_serves = m.serves_rows;
    m.serves_rows = true;
    defer m.serves_rows = prev_serves;

    const plans = try dsv41_plan.record(m, testing.allocator, reach, chunk_max, 3);
    m.plans = plans;
    try dsv41_plan.makeArena(m, plans);

    var reqs: [3]dsv41_model.Request = undefined;
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    const ids_seed = [_]u32{ 1, 2, 3 };
    for (0..3) |i| {
        reqs[i] = try dsv41_model.Request.init(testing.allocator, 0);
        made = i + 1;
        const gl = dsv41_model.lend(m, &reqs[i]);
        defer gl.end();
        try dsv41_model.reserveNew(m, reach);
        try m.makeRequestLogits(&reqs[i]);
        const pre = try dsv41_plan.run(m, ids_seed[i .. i + 1], .last, null);
        try mlx.check(mlx.mlx_array_eval(pre));
        _ = mlx.mlx_array_free(pre);
    }

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    const ref0 = core.testPtrs().pool_refusals.*;

    const segs = [_]dsv41_forward.Seg{
        .{ .request = &reqs[0], .ids = &.{4} },
        .{ .request = &reqs[1], .ids = &.{5} },
        .{ .request = &reqs[2], .ids = &.{6} },
    };
    var out_views: [3]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (out_views) |v| if (v.ctx != null) {
        _ = mlx.mlx_array_free(v);
    };
    try dsv41_plan.runJoined(m, &segs, false, &out_views);
    for (out_views) |v| {
        try testing.expect(v.ctx != null);
        try mlx.check(mlx.mlx_array_eval(v));
    }
    try testing.expectEqual(ref0, core.testPtrs().pool_refusals.*);
}

test "R5A-02a dsv41 plan: runJoined refuses or handles unprobed p.joined==0 cleanly instead of narrow host WideFull (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    var pack = try Packed.open("DSV41_STQ_TINY", true);
    defer pack.deinit();
    const m = pack.mdl;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 96);
    const chunk_max: usize = @min(32, reach);
    const prev_serves = m.serves_rows;
    m.serves_rows = true;
    defer m.serves_rows = prev_serves;

    const plans = try dsv41_plan.record(m, testing.allocator, reach, chunk_max, 0);
    m.plans = plans;
    try dsv41_plan.makeArena(m, plans);

    var reqs: [4]dsv41_model.Request = undefined;
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    for (0..4) |i| {
        reqs[i] = try dsv41_model.Request.init(testing.allocator, 0);
        made = i + 1;
        const gl = dsv41_model.lend(m, &reqs[i]);
        defer gl.end();
        try dsv41_model.reserveNew(m, reach);
        try m.makeRequestLogits(&reqs[i]);
        const pre = try dsv41_plan.run(m, &.{@intCast(i + 1)}, .last, null);
        try mlx.check(mlx.mlx_array_eval(pre));
        _ = mlx.mlx_array_free(pre);
    }

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};

    const segs = [_]dsv41_forward.Seg{
        .{ .request = &reqs[0], .ids = &.{ 4, 5, 6 } },
        .{ .request = &reqs[1], .ids = &.{ 7, 8, 9 } },
        .{ .request = &reqs[2], .ids = &.{ 10, 11, 12 } },
        .{ .request = &reqs[3], .ids = &.{ 13, 14, 15 } },
    };
    var out_views: [4]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (out_views) |v| if (v.ctx != null) {
        _ = mlx.mlx_array_free(v);
    };
    // Expected: clean Dsv41RowsWidth guard, NOT narrow WideFull.
    try expectError(error.Dsv41RowsWidth, dsv41_plan.runJoined(m, &segs, false, &out_views));
}

test "dsv41 plan: verifyMax covers solo copy-round verify widths inside the narrow arena without entering wide (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    var pack = try Packed.open("DSV41_STQ_TINY", true);
    defer pack.deinit();
    const m = pack.mdl;
    const cfg_mod = @import("dsv41_config.zig");
    const v_max = dsv41_plan.verifyMax(m);
    try testing.expect(v_max >= @as(usize, m.cfg.dspark.block) + 1);
    try testing.expect(v_max <= cfg_mod.ring_slack);
    try testing.expectEqual(@min(@max(@as(usize, m.cfg.dspark.block) + 1, m.exactVerifyRows()), cfg_mod.ring_slack), v_max);
    // Single-request streamed/solo load (`serves_rows == false`): narrow plan still covers up to `v_max` rows.
    const prev_serves = m.serves_rows;
    m.serves_rows = false;
    defer m.serves_rows = prev_serves;

    const reach: usize = @min(@as(usize, m.cfg.max_pos), 96);
    const chunk_max: usize = @min(32, reach);
    const plans = try dsv41_plan.record(m, testing.allocator, reach, chunk_max, 0);
    m.plans = plans;
    try dsv41_plan.makeArena(m, plans);
    try dsv41_model.reserveNew(m, reach);
    try m.makeLogitsBlocks();

    // Prime state with a short prefill.
    const pre = try dsv41_plan.run(m, &.{ 1, 2, 3, 4 }, .last, null);
    try mlx.check(mlx.mlx_array_eval(pre));
    _ = mlx.mlx_array_free(pre);

    // Run solo copy-round verify (`v_max` rows, e.g. 8 on SIMD / 16 on NAX) with pool refused:
    // must stay inside narrow arena with zero pool refusals and zero arena overflows.
    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    const ref0 = core.testPtrs().pool_refusals.*;
    core.testPtrs().refused_wide.* = null;

    var verify_ids: [cfg_mod.ring_slack]u32 = undefined;
    for (0..v_max) |i| verify_ids[i] = @intCast(5 + i);
    const out = try dsv41_plan.runVerify(m, verify_ids[0..v_max]);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    try testing.expectEqual(ref0, core.testPtrs().pool_refusals.*);
    try testing.expect(core.testPtrs().refused_wide.* == null);

    // Finish verify at `v_max` rows (accepting 2 tokens) must also stay inside the narrow arena.
    try dsv41_plan.runFinishVerify(m, 2);
    try testing.expectEqual(ref0, core.testPtrs().pool_refusals.*);
    try testing.expect(core.testPtrs().refused_wide.* == null);
}

test "dsv41 plan: GroupTicks.covering collapses 3D Cartesian product to 1D orthogonal axes covering every specialization" {
    const nax = exl3.device.forceMatrix(true);
    defer nax.end();
    const dsv41_cfg = @import("dsv41_config.zig");
    const dsv41_mla = @import("dsv41_mla.zig");
    const own = try dsv41_cfg.parseText(dsv41_cfg.release_config);
    var m: dsv41_model.Model = undefined;
    m.cfg = own;
    m.act = .bfloat16;
    m.fused = true;
    m.lazy_head = true;
    m.route_spec = true;
    m.dspark_exact = true;
    m.attn_nax = true;
    try testing.expect(dsv41_mla.dsparkNaxFits(&m.cfg, m.act, m.attn_nax, m.fused));

    const Recorder = struct {
        fwd_total: [33]bool = @splat(false),
        fwd_nax: [33]bool = @splat(false),
        fin_kept: [33]bool = @splat(false),
        fin_k1: [17]bool = @splat(false),
        drf_total: [33]bool = @splat(false),
        drf_k: [10]bool = @splat(false),
        drf_first_k1: [10]bool = @splat(false),
        drf_first_k2: [10]bool = @splat(false),
        saw_plain0: bool = false,
        saw_plain2: bool = false,
        saw_n9: bool = false,
        saw_n10: bool = false,
        fwd_calls: usize = 0,
        fin_calls: usize = 0,
        drf_calls: usize = 0,

        pub fn run(self: *@This(), _: *dsv41_model.Model, _: std.mem.Allocator, _: usize, probe: dsv41_plan.Probe) !void {
            switch (probe.phase) {
                .joined => {
                    self.fwd_calls += 1;
                    if (probe.lm_head_nax) {
                        self.fwd_nax[probe.rows] = true;
                    } else {
                        self.fwd_total[probe.rows] = true;
                    }
                    var plain: usize = 0;
                    for (probe.groups) |g| if (g == 1) {
                        plain += 1;
                    };
                    if (plain == 0) self.saw_plain0 = true;
                    if (plain >= 2) self.saw_plain2 = true;
                    if (probe.groups.len == 9) self.saw_n9 = true;
                    if (probe.groups.len == 10) self.saw_n10 = true;
                },
                .finish_verify_joined => {
                    self.fin_calls += 1;
                    var kept: usize = 0;
                    for (probe.accepteds) |acc| kept += acc + 1;
                    if (probe.groups.len == 1) {
                        self.fin_k1[kept] = true;
                    } else {
                        self.fin_kept[kept] = true;
                    }
                },
                .draft_batch => {
                    self.drf_calls += 1;
                    if (probe.groups.len >= 2) self.drf_total[probe.rows] = true;
                    if (probe.groups.len < self.drf_k.len) self.drf_k[probe.groups.len] = true;
                    if (probe.ns.len > 0 and probe.ns[0] == 1) {
                        if (probe.groups.len == 1 and probe.groups[0] < self.drf_first_k1.len) self.drf_first_k1[probe.groups[0]] = true;
                        if (probe.groups.len == 2 and probe.groups[0] < self.drf_first_k2.len) self.drf_first_k2[probe.groups[0]] = true;
                    }
                },
                else => {},
            }
        }
    };

    var rec: Recorder = .{};
    var ticks: dsv41_plan.GroupTicks = .{ .m = &m, .gpa = testing.allocator, .reach = 1_000_000, .joined = 32 };
    try ticks.covering(&rec);

    // Collapsed from 3,852 3D Cartesian dry executions to ~174 1D orthogonal dry executions.
    try testing.expect(ticks.ran <= 250);
    try testing.expect(ticks.ran >= 100);
    try testing.expect(rec.saw_plain0);
    try testing.expect(rec.saw_plain2);
    try testing.expect(rec.saw_n9);
    try testing.expect(rec.saw_n10);
    for (3..33) |tot| try testing.expect(rec.fwd_total[tot]);
    for (2..33) |kept| try testing.expect(rec.fin_kept[kept]);
    for (1..ticks.blockMax() + 1) |k1| try testing.expect(rec.fin_k1[k1]);
    for (2..33) |tb| try testing.expect(rec.drf_total[tb]);
    for (1..10) |k| try testing.expect(rec.drf_k[k]);

    // Under composed fallback (`m.fused = false`, e.g. SUSHI_DSV41_COMPOSED=1), `dsparkNaxFits` is false
    // even when `m.attn_nax == true`, so `covering` must emit every `1..draftMax` width at `first` depth.
    m.fused = false;
    try testing.expect(!dsv41_mla.dsparkNaxFits(&m.cfg, m.act, m.attn_nax, m.fused));
    var rec_comp: Recorder = .{};
    var ticks_comp: dsv41_plan.GroupTicks = .{ .m = &m, .gpa = testing.allocator, .reach = 1_000_000, .joined = 32 };
    try ticks_comp.covering(&rec_comp);
    try testing.expect(ticks_comp.ran > ticks.ran);
    for (1..ticks_comp.draftMax(1) + 1) |w| try testing.expect(rec_comp.drf_first_k1[w]);
    for (1..ticks_comp.draftMax(2) + 1) |w| try testing.expect(rec_comp.drf_first_k2[w]);
}

test "dsv41 macro: GPU run() matches chunked wideState+wideAhead for both final and state-only modes, and kv_offload disables macro (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    // Pin MoE precision tier so sub_rows=24 (nslots<=16*E) and macro n_total=48/66 (nslots>16*E)
    // do not straddle the F16 KPAR <-> INT8 boundary on the 256-dim tiny fixture.
    const prev_i8 = exl3.kernels.int8MoeForcePtr().*;
    exl3.kernels.int8MoeForcePtr().* = true;
    defer exl3.kernels.int8MoeForcePtr().* = prev_i8;
    var pack = try Packed.openStreamed("DSV41_STQ_TINY", false);
    defer pack.deinit();
    const m = pack.mdl;
    const stq = dsv41_state.stqExpertsOf(pack.loaded.xfm) orelse return error.MissingExpertStream;
    const engine = @import("dsv41_forward_call.zig").stqStreamEngine(stq);
    try testing.expect(!engine.plan.resident);
    const split = m.ced_split orelse return error.SkipZigTest;
    try testing.expect(split > 0 and split < m.cfg.layers);

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const sub_rows: usize = @max(@as(usize, 24), m.cfg.window);
    const n_total: usize = 2 * sub_rows;
    const warm_p0: usize = 5;
    const tail_len: usize = 18; // > DECODE_ROWS_MAX (16), < sub_rows (24)
    const n_warm: usize = 2 * sub_rows + tail_len;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), warm_p0 + n_warm + 16);
    try testing.expect(reach >= warm_p0 + n_warm + 1);

    const plans = try dsv41_plan.record(m, testing.allocator, reach, sub_rows, 0);
    m.plans = plans;
    try dsv41_plan.makeArenaWithBorrow(m, plans, engine);

    // Verify geometry-derived macroMoeMaxRows enables merged MoE on DSV41_STQ_TINY so Band-1 merged MoE +
    // Band-2 li+1 SSD overlap are exercised live on GPU (not silently skipped).
    const moe_cap = dsv41_macro.macroMoeMaxRows(sub_rows, m.cfg.dim, m.cfg.moe_inter, m.layers[0].top_k, m.act, plans.layout().g, plans.layout().h);
    try testing.expect(moe_cap > sub_rows);

    const ids = try testing.allocator.alloc(u32, n_total);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*tok, i| tok.* = @intCast((i * 11 + 5) % m.cfg.vocab);
    const follow_tok = [_]u32{@intCast((n_total * 11 + 5) % m.cfg.vocab)};

    // 1. Reference chunked prefill (wideState on sub-batch 0 + wideAhead on sub-batch 1) + 1 decode step.
    try dsv41_model.reserveNew(m, reach);
    try dsv41_plan.wideState(m, ids[0..sub_rows], null, &.{});
    const ref_final = blk: {
        const lg = try dsv41_plan.wideAhead(m, ids[sub_rows..n_total], .last, null, &.{});
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(ref_final);
    const ref_next = blk: {
        const lg = try dsv41_plan.run(m, &follow_tok, .last, null);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(ref_next);
    dsv41_model.resetState(m);

    // 2. Macro final mode (want_opt = .last, use_merged_moe = true): matches chunked prefill logits & KV state.
    try dsv41_model.reserveNew(m, reach);
    const mac_final = blk: {
        const lg = try dsv41_macro.run(m, ids, null, .last, engine);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(mac_final);
    const mac_next = blk: {
        const lg = try dsv41_plan.run(m, &follow_tok, .last, null);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(mac_next);
    try testing.expectEqual(ref_final.len, mac_final.len);
    for (ref_final, mac_final) |a, b| try testing.expectApproxEqAbs(a, b, 1e-2);
    for (ref_next, mac_next) |a, b| try testing.expectApproxEqAbs(a, b, 1e-2);
    dsv41_model.resetState(m);

    // 3. Macro state-only mode (want_opt = null): leaves identical encoder + split-compressor KV state so a
    //    subsequent `> window`-row chunk (the CED state-only contract) produces identical logits.
    const follow_wide_len: usize = @min(sub_rows, @max(m.cfg.window + 4, 18));
    try testing.expect(follow_wide_len > m.cfg.window);
    try testing.expect(reach >= n_total + follow_wide_len);
    const follow_wide = try testing.allocator.alloc(u32, follow_wide_len);
    defer testing.allocator.free(follow_wide);
    for (follow_wide, 0..) |*tok, i| tok.* = @intCast(((n_total + i) * 11 + 5) % m.cfg.vocab);

    try dsv41_model.reserveNew(m, reach);
    try dsv41_plan.wideState(m, ids[0..sub_rows], null, &.{});
    try dsv41_plan.wideState(m, ids[sub_rows..n_total], null, &.{});
    const ref_state_next = blk: {
        const lg = try dsv41_plan.wideAhead(m, follow_wide, .last, null, &.{});
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(ref_state_next);
    dsv41_model.resetState(m);

    try dsv41_model.reserveNew(m, reach);
    const mac_state_lg = try dsv41_macro.run(m, ids, null, null, engine);
    try testing.expect(mac_state_lg.ctx == null);
    const mac_state_next = blk: {
        const lg = try dsv41_plan.wideAhead(m, follow_wide, .last, null, &.{});
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(mac_state_next);
    for (ref_state_next, mac_state_next) |a, b| try testing.expectApproxEqAbs(a, b, 1e-2);
    dsv41_model.resetState(m);

    // 4. Warm odd p0 > 0 + K = 3 non-multiple N (`subs = [24, 24, 18]`): exercises warm odd p0 pend_kv/pend_gate,
    //    merged MoE across K=3 sub-batches, Band-2 li+1 SSD overlap, and trailing partial sub-batch.
    const warm_ids = try testing.allocator.alloc(u32, warm_p0 + n_warm);
    defer testing.allocator.free(warm_ids);
    for (warm_ids, 0..) |*tok, i| tok.* = @intCast((i * 13 + 7) % m.cfg.vocab);
    const warm_follow = [_]u32{@intCast(((warm_p0 + n_warm) * 13 + 7) % m.cfg.vocab)};

    try dsv41_model.reserveNew(m, reach);
    {
        const pre = try dsv41_plan.run(m, warm_ids[0..warm_p0], .last, null);
        _ = mlx.mlx_array_free(pre);
    }
    try dsv41_plan.wideState(m, warm_ids[warm_p0 .. warm_p0 + sub_rows], null, &.{});
    try dsv41_plan.wideState(m, warm_ids[warm_p0 + sub_rows .. warm_p0 + 2 * sub_rows], null, &.{});
    const wref_final = blk: {
        const lg = try dsv41_plan.wideAhead(m, warm_ids[warm_p0 + 2 * sub_rows ..], .last, null, &.{});
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(wref_final);
    const wref_next = blk: {
        const lg = try dsv41_plan.run(m, &warm_follow, .last, null);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(wref_next);
    dsv41_model.resetState(m);

    try dsv41_model.reserveNew(m, reach);
    defer dsv41_model.resetState(m);
    {
        const pre = try dsv41_plan.run(m, warm_ids[0..warm_p0], .last, null);
        _ = mlx.mlx_array_free(pre);
    }
    const wmac_final = blk: {
        const lg = try dsv41_macro.run(m, warm_ids[warm_p0..], null, .last, engine);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(wmac_final);
    const wmac_next = blk: {
        const lg = try dsv41_plan.run(m, &warm_follow, .last, null);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(wmac_next);
    try testing.expectEqual(wref_final.len, wmac_final.len);
    for (wref_final, wmac_final) |a, b| try testing.expectApproxEqAbs(a, b, 1e-2);
    for (wref_next, wmac_next) |a, b| try testing.expectApproxEqAbs(a, b, 1e-2);

    // 5. Reject rem <= DECODE_ROWS_MAX directly in run() as well as staticEligible guards.
    try expectError(error.Dsv41NoCedSplit, dsv41_macro.run(m, warm_ids[0 .. 2 * sub_rows + 4], null, .last, engine));
    if (dsv41_macro.staticEligible(m, engine)) {
        {
            const saved_kv = m.kv_offload;
            defer m.kv_offload = saved_kv;
            var dummy_kv: @typeInfo(@typeInfo(@TypeOf(m.kv_offload)).optional.child).pointer.child = undefined;
            m.kv_offload = &dummy_kv;
            try testing.expect(!dsv41_macro.staticEligible(m, engine));
        }
        {
            const saved_ds = m.dspark;
            const saved_targets = m.cfg.dspark.targets;
            const saved_nt = m.cfg.dspark.n_targets;
            defer {
                m.dspark = saved_ds;
                m.cfg.dspark.targets = saved_targets;
                m.cfg.dspark.n_targets = saved_nt;
            }
            m.dspark = saved_ds orelse @as(@typeInfo(@TypeOf(m.dspark)).optional.child, undefined);
            // DSpark with every target layer in the CED decoder (`split..layers`) is eligible.
            for (&m.cfg.dspark.targets, 0..) |*t, ti| t.* = @intCast(split + (ti % (m.cfg.layers - split)));
            m.cfg.dspark.n_targets = @intCast(@min(@as(usize, 3), m.cfg.dspark.targets.len));
            try testing.expect(dsv41_macro.staticEligible(m, engine));
            // Empty target list must disable macro.
            m.cfg.dspark.n_targets = 0;
            try testing.expect(!dsv41_macro.staticEligible(m, engine));
            m.cfg.dspark.n_targets = @intCast(@min(@as(usize, 3), m.cfg.dspark.targets.len));
            // A DSpark target inside the encoder (`< split`) or out of range (`>= layers`) must disable macro.
            m.cfg.dspark.targets[0] = 0;
            try testing.expect(!dsv41_macro.staticEligible(m, engine));
            m.cfg.dspark.targets[0] = @intCast(m.cfg.layers);
            try testing.expect(!dsv41_macro.staticEligible(m, engine));
        }
        {
            const saved_al = engine.layers[0].aliased;
            defer engine.layers[0].aliased = saved_al;
            engine.layers[0].aliased = true;
            try testing.expect(!dsv41_macro.staticEligible(m, engine));
        }
        {
            const saved_gr = engine.layers[0].grouped;
            defer engine.layers[0].grouped = saved_gr;
            engine.layers[0].grouped = null;
            try testing.expect(!dsv41_macro.staticEligible(m, engine));
        }
        if (m.cfg.engram.n > 0) {
            const saved_h = m.hash;
            defer m.hash = saved_h;
            m.hash = null;
            try testing.expect(!dsv41_macro.staticEligible(m, engine));
        }
    }
}

test "dsv41 macro: GPU draft after macro prefill matches chunked wideState+wideAhead bit-for-bit without precision pinning (DSV41_STQ_TINY, DSV41_STQ_TINY_PM)" {
    try mlx.requireGpu();
    var ran_any = false;
    for ([_][:0]const u8{ "DSV41_STQ_TINY", "DSV41_STQ_TINY_PM" }) |env_name| {
        if (std.c.getenv(env_name) == null) continue;
        ran_any = true;
        var pack = try Packed.openStreamed(env_name, true);
        defer pack.deinit();
        const m = pack.mdl;
        if (m.dspark == null) continue;
        const stq = dsv41_state.stqExpertsOf(pack.loaded.xfm) orelse return error.MissingExpertStream;
        const engine = @import("dsv41_forward_call.zig").stqStreamEngine(stq);
        try testing.expect(!engine.plan.resident);
        const split = m.ced_split orelse continue;
        try testing.expect(split > 0 and split < m.cfg.layers);

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();

        const sub_rows: usize = @max(@as(usize, 24), m.cfg.window);
        const n_total: usize = 2 * sub_rows;
        const reach: usize = @min(@as(usize, m.cfg.max_pos), n_total + 16);
        try testing.expect(reach >= n_total + 1);

        const plans = try dsv41_plan.record(m, testing.allocator, reach, sub_rows, 0);
        m.plans = plans;
        try dsv41_plan.makeArenaWithBorrow(m, plans, engine);

        const ids = try testing.allocator.alloc(u32, n_total);
        defer testing.allocator.free(ids);
        for (ids, 0..) |*tok, i| tok.* = @intCast((i * 11 + 5) % m.cfg.vocab);
        const t1: u32 = ids[n_total - 1];

        // 1. Reference: chunked prefill, then a DSpark draft round over the rings wideState/wideAhead committed.
        try dsv41_model.reserveNew(m, reach);
        const st = try dsv41_model.ensureState(m);
        try testing.expect(m.drafting(st));

        // Verify `canRun` and `chunkMaxFor` remain active when `m.drafting(st) == true` (and `canRun` rejects `rem <= window`).
        {
            const saved_region = plans.region_rows;
            const saved_win = m.cfg.window;
            defer {
                plans.region_rows = saved_region;
                m.cfg.window = saved_win;
            }
            plans.region_rows = 512;
            m.cfg.window = 128;
            try testing.expect(dsv41_macro.canRun(m, 1024, null, engine));
            try testing.expect(dsv41_macro.canRun(m, 512 + 129, null, engine));
            try testing.expect(!dsv41_macro.canRun(m, 512 + 128, null, engine));
            try testing.expect(!dsv41_macro.canRun(m, 512 + 17, null, engine));
            const fctx = pack.loaded.xfm.defaultCtx();
            try testing.expect(dsv41_macro.chunkMaxFor(pack.loaded.xfm, &fctx, 512) > 512);
        }

        try dsv41_plan.wideState(m, ids[0..sub_rows], null, &.{});
        {
            const lg = try dsv41_plan.wideAhead(m, ids[sub_rows..n_total], .last, null, &.{});
            _ = mlx.mlx_array_free(lg);
        }
        var ref_draft = try dsv41_forward.draft(m, t1, true);
        defer ref_draft.deinit();
        dsv41_model.resetState(m);

        // 2. Macro prefill, then the same draft round: the trailing `window`-row dec_pass in macro.run
        //    must leave DSpark rings bit-identical to the chunked path (picks, biased scores, confidence)
        //    without any precision pinning.
        try dsv41_model.reserveNew(m, reach);
        {
            const armed = m.arm(.prefill);
            defer armed.end();
            const lg = try dsv41_macro.run(m, ids, null, .last, engine);
            _ = mlx.mlx_array_free(lg);
        }
        var mac_draft = try dsv41_forward.draft(m, t1, true);
        defer mac_draft.deinit();
        dsv41_model.resetState(m);

        try testing.expectEqualSlices(u32, ref_draft.ids, mac_draft.ids);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_draft.logits), std.mem.sliceAsBytes(mac_draft.logits));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_draft.conf), std.mem.sliceAsBytes(mac_draft.conf));
    }
    if (!ran_any) return error.SkipZigTest;
}

test "dsv41 macro: GPU rejects rem <= window and truncated macro + trailing chunk matches chunked CED (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const prev_i8 = exl3.kernels.int8MoeForcePtr().*;
    exl3.kernels.int8MoeForcePtr().* = true;
    defer exl3.kernels.int8MoeForcePtr().* = prev_i8;
    var pack = try Packed.openStreamed("DSV41_STQ_TINY", false);
    defer pack.deinit();
    const m = pack.mdl;
    const stq = dsv41_state.stqExpertsOf(pack.loaded.xfm) orelse return error.MissingExpertStream;
    const engine = @import("dsv41_forward_call.zig").stqStreamEngine(stq);
    try testing.expect(!engine.plan.resident);
    const split = m.ced_split orelse return error.SkipZigTest;
    try testing.expect(split > 0 and split < m.cfg.layers);

    // Set window=20 (> DECODE_ROWS_MAX=16, < sub_rows=24) so tail_len=18 has 16 < rem <= window.
    const saved_window = m.cfg.window;
    m.cfg.window = 20;
    defer m.cfg.window = saved_window;
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const sub_rows: usize = 24;
    const warm_p0: usize = 5;
    const tail_len: usize = 18;
    const n_warm: usize = 2 * sub_rows + tail_len; // 66 = 24 + 24 + 18 (rem=18 <= window=20)
    const reach: usize = @min(@as(usize, m.cfg.max_pos), warm_p0 + n_warm + 16);
    try testing.expect(reach >= warm_p0 + n_warm + 1);

    const plans = try dsv41_plan.record(m, testing.allocator, reach, sub_rows, 0);
    m.plans = plans;
    try dsv41_plan.makeArenaWithBorrow(m, plans, engine);
    try testing.expect(dsv41_macro.macroMoeMaxRows(sub_rows, m.cfg.dim, m.cfg.moe_inter, m.layers[0].top_k, m.act, plans.layout().g, plans.layout().h) > sub_rows);

    const ids = try testing.allocator.alloc(u32, warm_p0 + n_warm);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*tok, i| tok.* = @intCast((i * 17 + 3) % m.cfg.vocab);
    const follow = [_]u32{@intCast(((warm_p0 + n_warm) * 17 + 3) % m.cfg.vocab)};

    // Direct macro.run with rem=18 <= window=20 must reject to prevent CED `sh.floor` divergence.
    try dsv41_model.reserveNew(m, reach);
    try expectError(error.Dsv41NoCedSplit, dsv41_macro.run(m, ids[warm_p0..], null, .last, engine));
    dsv41_model.resetState(m);

    // Reference: standard chunked CED `24 (state-only) + 24 (full CED, floor=end-20) + 18 (<= window, floor=null)`.
    try dsv41_model.reserveNew(m, reach);
    {
        const pre = try dsv41_plan.run(m, ids[0..warm_p0], .last, null);
        _ = mlx.mlx_array_free(pre);
    }
    try dsv41_plan.wideState(m, ids[warm_p0 .. warm_p0 + sub_rows], null, &.{});
    {
        const lg = try dsv41_plan.wideAhead(m, ids[warm_p0 + sub_rows .. warm_p0 + 2 * sub_rows], .last, null, &.{});
        _ = mlx.mlx_array_free(lg);
    }
    const ref_final = blk: {
        const lg = try dsv41_plan.wideAhead(m, ids[warm_p0 + 2 * sub_rows ..], .last, null, &.{});
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(ref_final);
    const ref_next = blk: {
        const lg = try dsv41_plan.run(m, &follow, .last, null);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(ref_next);
    dsv41_model.resetState(m);

    // Truncated macro (`2 * 24 = 48`, want_opt=.last) + trailing `18`-row chunk (`floor=null`), matching prefill_job.zig.
    try dsv41_model.reserveNew(m, reach);
    defer dsv41_model.resetState(m);
    {
        const pre = try dsv41_plan.run(m, ids[0..warm_p0], .last, null);
        _ = mlx.mlx_array_free(pre);
    }
    {
        const armed = m.arm(.prefill);
        defer armed.end();
        const lg = try dsv41_macro.run(m, ids[warm_p0 .. warm_p0 + 2 * sub_rows], null, .last, engine);
        _ = mlx.mlx_array_free(lg);
    }
    const mac_final = blk: {
        const lg = try dsv41_plan.wideAhead(m, ids[warm_p0 + 2 * sub_rows ..], .last, null, &.{});
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(mac_final);
    const mac_next = blk: {
        const lg = try dsv41_plan.run(m, &follow, .last, null);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(mac_next);
    try testing.expectEqual(ref_final.len, mac_final.len);
    for (ref_final, mac_final) |a, b| try testing.expectApproxEqAbs(a, b, 1e-2);
    for (ref_next, mac_next) |a, b| try testing.expectApproxEqAbs(a, b, 1e-2);
}

test "dsv41 macro: GPU dryWarmMergedMoe warms under warm_cache_only=true and seals zero late compiles (DSV41_STQ_TINY, DSV41_STQ_TINY_PM)" {
    try mlx.requireGpu();
    const plan_api = @import("../tensor/plan/plan_api.zig");
    var ran_any = false;
    for ([_][:0]const u8{ "DSV41_STQ_TINY", "DSV41_STQ_TINY_PM" }) |env_name| {
        if (std.c.getenv(env_name) == null) continue;
        ran_any = true;
        var pack = try Packed.openStreamed(env_name, true);
        defer pack.deinit();
        const m = pack.mdl;
        const stq = dsv41_state.stqExpertsOf(pack.loaded.xfm) orelse return error.MissingExpertStream;
        const engine = @import("dsv41_forward_call.zig").stqStreamEngine(stq);
        try testing.expect(!engine.plan.resident);
        const split = m.ced_split orelse continue;
        try testing.expect(split > 0 and split < m.cfg.layers);

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();

        const sub_rows: usize = @max(@as(usize, 24), m.cfg.window);
        const n_total: usize = 2 * sub_rows;
        const reach: usize = @min(@as(usize, m.cfg.max_pos), n_total + 16);
        try testing.expect(reach >= n_total + 1);

        const plans = try dsv41_plan.record(m, testing.allocator, reach, sub_rows, 0);
        m.plans = plans;
        try dsv41_plan.makeArenaWithBorrow(m, plans, engine);
        try testing.expect(dsv41_macro.macroMoeMaxRows(sub_rows, m.cfg.dim, m.cfg.moe_inter, m.layers[0].top_k, m.act, plans.layout().g, plans.layout().h) > sub_rows);

        // Simulate cooler_warm: warm_cache_only=true disables runtime staticEligible,
        // while dryWarmMergedMoeAt must still run and warm union_ragged + splitBank.
        engine.setWarmCacheOnly(true);
        defer engine.setWarmCacheOnly(false);
        try testing.expect(!dsv41_macro.staticEligible(m, engine));
        try testing.expect(try dsv41_plan.makeWarmPipelines(m, testing.allocator, sub_rows, 0, engine));
        const merged_probes = blk: {
            const dry = plan_api.DryMakesGuard.begin();
            defer dry.end();
            break :blk try dsv41_macro.dryWarmMergedMoeAt(m, testing.allocator, engine, sub_rows, sub_rows);
        };
        const expect_merged = !exl3.policy.preferM16F16Kpar(
            exl3.device.current().class,
            m.cfg.expert_dec.?.codebook == .pair1,
            engine.layers[0].grouped.?.union_ragged.tile_major,
            @intCast(sub_rows),
            engine.layers[0].grouped.?.union_ragged.policyExperts(),
            @intCast(m.layers[0].top_k),
            exl3.kernels.m16F16KparForce(),
        );
        if (expect_merged) {
            try testing.expect(merged_probes > 0);
        } else {
            try testing.expectEqual(@as(usize, 0), merged_probes);
        }
        engine.setWarmCacheOnly(false);

        const ids = try testing.allocator.alloc(u32, n_total);
        defer testing.allocator.free(ids);
        for (ids, 0..) |*tok, i| tok.* = @intCast((i * 11 + 5) % m.cfg.vocab);

        try dsv41_model.reserveNew(m, reach);
        defer dsv41_model.resetState(m);

        // Seal pipelines and execute live merged-MoE macro prefill: must trigger 0 late PSO compiles.
        core.late_names.clear();
        const sealed_was = core.testPtrs().sealed.*;
        const late0 = core.testPtrs().pipelines_late.*;
        core.testPtrs().sealed.* = true;
        defer core.testPtrs().sealed.* = sealed_was;
        errdefer std.debug.print("late pipelines:\n{f}", .{core.late_names.snapshot()});
        {
            const armed = m.arm(.prefill);
            defer armed.end();
            const lg = try dsv41_macro.run(m, ids, null, .last, engine);
            defer _ = mlx.mlx_array_free(lg);
            _ = try evalSlice(lg);
        }
        try testing.expectEqual(late0, core.testPtrs().pipelines_late.*);
    }
    if (!ran_any) return error.SkipZigTest;
}

test "dsv41 macro: GPU vision parity matches chunked wideState+wideAhead across boundary span, warm offset, mixed tail, exhausted literal, and state-only (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const prev_i8 = exl3.kernels.int8MoeForcePtr().*;
    exl3.kernels.int8MoeForcePtr().* = true;
    defer exl3.kernels.int8MoeForcePtr().* = prev_i8;
    var pack = try Packed.openStreamed("DSV41_STQ_TINY", false);
    defer pack.deinit();
    const m = pack.mdl;
    const stq = dsv41_state.stqExpertsOf(pack.loaded.xfm) orelse return error.MissingExpertStream;
    const engine = @import("dsv41_forward_call.zig").stqStreamEngine(stq);
    try testing.expect(!engine.plan.resident);
    const split = m.ced_split orelse return error.SkipZigTest;
    try testing.expect(split > 0 and split < m.cfg.layers);

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const img_id: u32 = m.cfg.vocab - 1;
    const saved_img_id = m.cfg.image_token_id;
    const saved_window = m.cfg.window;
    m.cfg.image_token_id = img_id;
    // window=16 (< tail_len=18) so macro accepts 24+24+18 and shares exact CED floor with chunked 24+24+18.
    m.cfg.window = 16;
    defer {
        m.cfg.image_token_id = saved_img_id;
        m.cfg.window = saved_window;
    }

    const saved_vl = try testing.allocator.alloc(mlx.mlx_array, m.cfg.layers);
    defer testing.allocator.free(saved_vl);
    var vl_init: usize = 0;
    defer for (m.layers[0..vl_init], saved_vl[0..vl_init]) |*ly, prev| {
        if (ly.gate_bias_vl.ctx != null) _ = mlx.mlx_array_free(ly.gate_bias_vl);
        ly.gate_bias_vl = prev;
    };
    for (m.layers[0..m.cfg.layers], 0..) |*ly, li| {
        saved_vl[li] = ly.gate_bias_vl;
        try mlx.check(mlx.mlx_array_eval(ly.gate_bias));
        const bias = (mlx.mlx_array_data_float32(ly.gate_bias) orelse return error.InvalidTestOutput)[0..mlx.mlx_array_size(ly.gate_bias)];
        const shifted = try testing.allocator.alloc(f32, bias.len);
        defer testing.allocator.free(shifted);
        for (bias, shifted, 0..) |b, *o, e| o.* = b + (if (e % 2 == 0) @as(f32, 6) else -6);
        ly.gate_bias_vl = mlx.mlx_array_new_data(shifted.ptr, &[_]c_int{ 1, @intCast(bias.len) }, 2, .float32);
        vl_init = li + 1;
    }

    const n_vis: usize = 8;
    var vis_rows = mlx.mlx_array_new();
    defer if (vis_rows.ctx != null) {
        _ = mlx.mlx_array_free(vis_rows);
    };
    {
        const span = try testing.allocator.alloc(f32, n_vis * m.cfg.dim);
        defer testing.allocator.free(span);
        var rng: u32 = 0x1a6e;
        for (span) |*v| {
            rng = rng *% 1664525 +% 1013904223;
            v.* = @as(f32, @floatFromInt(rng >> 8)) / 16777216.0 - 0.5;
        }
        const wide = mlx.mlx_array_new_data(span.ptr, &[_]c_int{ @intCast(n_vis), @intCast(m.cfg.dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wide);
        try mlx.check(mlx.mlx_astype(&vis_rows, wide, m.act, m.s));
        try mlx.check(mlx.mlx_array_eval(vis_rows));
    }

    const sub_rows: usize = 24;
    const warm_p0: usize = 5;
    const tail_len: usize = 18;
    const n_macro: usize = 2 * sub_rows + tail_len; // 66 = 24 + 24 + 18 = 23 + 22 + 21
    const follow_wide_len: usize = 22; // > window=20, <= sub_rows=24
    const reach: usize = @min(@as(usize, m.cfg.max_pos), warm_p0 + n_macro + follow_wide_len + 4);
    try testing.expect(reach >= warm_p0 + n_macro + follow_wide_len);

    const plans = try dsv41_plan.record(m, testing.allocator, reach, sub_rows, 0);
    m.plans = plans;
    try dsv41_plan.makeArenaWithBorrow(m, plans, engine);
    try testing.expect(dsv41_macro.macroMoeMaxRows(sub_rows, m.cfg.dim, m.cfg.moe_inter, m.layers[0].top_k, m.act, plans.layout().g, plans.layout().h) > sub_rows);

    const Check = struct {
        fn finalParity(
            mdl: *dsv41_model.Model,
            eng: @TypeOf(engine),
            r: usize,
            vis: mlx.mlx_array,
            ids: []const u32,
            follow_tok: u32,
        ) ![]f32 {
            const off0 = dsv41_model.imageRows(mdl, ids[0..warm_p0]);
            const c0 = ids[warm_p0 .. warm_p0 + sub_rows];
            const c1 = ids[warm_p0 + sub_rows .. warm_p0 + 2 * sub_rows];
            const c2 = ids[warm_p0 + 2 * sub_rows ..];
            const off1 = off0 + dsv41_model.imageRows(mdl, c0);
            const off2 = off1 + dsv41_model.imageRows(mdl, c1);
            const off3 = off2 + dsv41_model.imageRows(mdl, c2);

            try dsv41_model.reserveNew(mdl, r);
            {
                const pre = try dsv41_plan.run(mdl, ids[0..warm_p0], .last, .{ .rows = vis, .offset = 0 });
                _ = mlx.mlx_array_free(pre);
            }
            try dsv41_plan.wideState(mdl, c0, .{ .rows = vis, .offset = off0 }, &.{});
            try dsv41_plan.wideState(mdl, c1, .{ .rows = vis, .offset = off1 }, &.{});
            const ref_final = blk: {
                const lg = try dsv41_plan.wideAhead(mdl, c2, .last, .{ .rows = vis, .offset = off2 }, &.{});
                defer _ = mlx.mlx_array_free(lg);
                break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
            };
            defer testing.allocator.free(ref_final);
            const ref_next = blk: {
                const lg = try dsv41_plan.run(mdl, &.{follow_tok}, .last, .{ .rows = vis, .offset = off3 });
                defer _ = mlx.mlx_array_free(lg);
                break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
            };
            defer testing.allocator.free(ref_next);
            dsv41_model.resetState(mdl);

            try dsv41_model.reserveNew(mdl, r);
            defer dsv41_model.resetState(mdl);
            {
                const pre = try dsv41_plan.run(mdl, ids[0..warm_p0], .last, .{ .rows = vis, .offset = 0 });
                _ = mlx.mlx_array_free(pre);
            }
            const mac_final = blk: {
                const armed = mdl.arm(.prefill);
                defer armed.end();
                const lg = try dsv41_macro.run(mdl, ids[warm_p0..], .{ .rows = vis, .offset = off0 }, .last, eng);
                defer _ = mlx.mlx_array_free(lg);
                break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
            };
            errdefer testing.allocator.free(mac_final);
            const mac_next = blk: {
                const lg = try dsv41_plan.run(mdl, &.{follow_tok}, .last, .{ .rows = vis, .offset = off3 });
                defer _ = mlx.mlx_array_free(lg);
                break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
            };
            defer testing.allocator.free(mac_next);

            try testing.expectEqual(ref_final.len, mac_final.len);
            for (ref_final, mac_final) |a, b| try testing.expectApproxEqAbs(a, b, 1e-2);
            for (ref_next, mac_next) |a, b| try testing.expectApproxEqAbs(a, b, 1e-2);
            return mac_final;
        }
    };

    var ids: [warm_p0 + n_macro]u32 = undefined;
    const text_mod = m.cfg.vocab - 1;

    // Case 1: warm p0=5 (offset=2), image span 21..27 crossing sb0/sb1 boundary (exhausting all 8 rows),
    // and trailing literal image_token_id at 50 and 65 in sb2.
    for (&ids, 0..) |*tok, i| tok.* = @intCast((i * 13 + 7) % text_mod);
    ids[1] = img_id;
    ids[3] = img_id;
    for (21..27) |k| ids[warm_p0 + k] = img_id;
    ids[warm_p0 + 50] = img_id;
    ids[warm_p0 + 65] = img_id;
    const follow_tok1: u32 = @intCast(((warm_p0 + n_macro) * 13 + 7) % text_mod);
    const mac_vis1 = try Check.finalParity(m, engine, reach, vis_rows, &ids, follow_tok1);
    defer testing.allocator.free(mac_vis1);

    // Non-vacuous check: splicing vision rows + gate_bias_vl changes the output vs vision == null.
    try dsv41_model.reserveNew(m, reach);
    {
        const pre = try dsv41_plan.run(m, ids[0..warm_p0], .last, null);
        _ = mlx.mlx_array_free(pre);
    }
    const mac_novis = blk: {
        const armed = m.arm(.prefill);
        defer armed.end();
        const lg = try dsv41_macro.run(m, ids[warm_p0..], null, .last, engine);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(mac_novis);
    dsv41_model.resetState(m);
    var max_vis_diff: f32 = 0;
    for (mac_vis1, mac_novis) |a, b| max_vis_diff = @max(max_vis_diff, @abs(a - b));
    try testing.expect(max_vis_diff > 1e-2);

    // State-only (want_opt = null) parity on Case 1 followed by a >window chunk.
    var follow_wide: [follow_wide_len]u32 = undefined;
    for (&follow_wide, 0..) |*tok, i| tok.* = @intCast(((warm_p0 + n_macro + i) * 13 + 7) % text_mod);
    try dsv41_model.reserveNew(m, reach);
    {
        const pre = try dsv41_plan.run(m, ids[0..warm_p0], .last, .{ .rows = vis_rows, .offset = 0 });
        _ = mlx.mlx_array_free(pre);
    }
    try dsv41_plan.wideState(m, ids[warm_p0 .. warm_p0 + sub_rows], .{ .rows = vis_rows, .offset = 2 }, &.{});
    try dsv41_plan.wideState(m, ids[warm_p0 + sub_rows .. warm_p0 + 2 * sub_rows], .{ .rows = vis_rows, .offset = 5 }, &.{});
    try dsv41_plan.wideState(m, ids[warm_p0 + 2 * sub_rows ..], .{ .rows = vis_rows, .offset = 8 }, &.{});
    const ref_state_next = blk: {
        const lg = try dsv41_plan.wideAhead(m, &follow_wide, .last, .{ .rows = vis_rows, .offset = 8 }, &.{});
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(ref_state_next);
    dsv41_model.resetState(m);

    try dsv41_model.reserveNew(m, reach);
    {
        const pre = try dsv41_plan.run(m, ids[0..warm_p0], .last, .{ .rows = vis_rows, .offset = 0 });
        _ = mlx.mlx_array_free(pre);
    }
    {
        const armed = m.arm(.prefill);
        defer armed.end();
        const st_lg = try dsv41_macro.run(m, ids[warm_p0..], .{ .rows = vis_rows, .offset = 2 }, null, engine);
        try testing.expect(st_lg.ctx == null);
    }
    const mac_state_next = blk: {
        const lg = try dsv41_plan.wideAhead(m, &follow_wide, .last, .{ .rows = vis_rows, .offset = 8 }, &.{});
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(mac_state_next);
    dsv41_model.resetState(m);
    for (ref_state_next, mac_state_next) |a, b| try testing.expectApproxEqAbs(a, b, 1e-2);

    // Case 2: cross-sub-batch decoder tail concat with splicing prev_sb (46, 47) and non-splicing last_sb.
    for (&ids, 0..) |*tok, i| tok.* = @intCast((i * 17 + 3) % text_mod);
    ids[2] = img_id;
    ids[warm_p0 + 46] = img_id;
    ids[warm_p0 + 47] = img_id;
    const mac_vis2 = try Check.finalParity(m, engine, reach, vis_rows, &ids, @intCast(((warm_p0 + n_macro) * 17 + 3) % text_mod));
    testing.allocator.free(mac_vis2);

    // Case 3: cross-sub-batch decoder tail concat with non-splicing prev_sb (sb1) and splicing last_sb (sb2),
    // plus splicing sb0 so sb1 is a text-only gap between two splicing sub-batches.
    for (&ids, 0..) |*tok, i| tok.* = @intCast((i * 19 + 11) % text_mod);
    ids[2] = img_id;
    ids[warm_p0 + 4] = img_id;
    ids[warm_p0 + 5] = img_id;
    ids[warm_p0 + 48] = img_id;
    ids[warm_p0 + 49] = img_id;
    ids[warm_p0 + 64] = img_id;
    const mac_vis3 = try Check.finalParity(m, engine, reach, vis_rows, &ids, @intCast(((warm_p0 + n_macro) * 19 + 11) % text_mod));
    testing.allocator.free(mac_vis3);
}

test "dsv41 plan: dry-measured unaliased wideAhead and wideState skip tail lease and gate non-standard modes (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    var pack = try Packed.open("DSV41_STQ_TINY", true);
    defer pack.deinit();
    const m = pack.mdl;
    try testing.expect(m.cfg.layers > 4);
    const stq = dsv41_state.stqExpertsOf(pack.loaded.xfm) orelse return error.MissingExpertStream;
    const engine = @import("dsv41_forward_call.zig").stqStreamEngine(stq);
    engine.borrow_from = 4;

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const reach: usize = @min(@as(usize, m.cfg.max_pos), 96);
    const small_rows: usize = exl3.kernels.DECODE_ROWS_MAX + 2;
    const large_rows: usize = @min(@as(usize, 64), reach);
    try testing.expect(small_rows < large_rows);

    var small0: [small_rows]u32 = undefined;
    var small1: [small_rows]u32 = undefined;
    for (&small0, 0..) |*tok, i| tok.* = @intCast((1 + i * 5) % m.cfg.vocab);
    for (&small1, 0..) |*tok, i| tok.* = @intCast((3 + i * 7) % m.cfg.vocab);

    var large_buf: [64]u32 = undefined;
    const large_ids = large_buf[0..large_rows];
    for (large_ids, 0..) |*tok, i| tok.* = @intCast((2 + i * 3) % m.cfg.vocab);

    const can_ced = m.ced_split != null and small_rows > m.cfg.window and 2 * small_rows + 1 <= reach;

    // Pool reference for small unaliased wide sequence + decode step.
    const small_ref = blk: {
        try dsv41_model.reserveNew(m, reach);
        const a_pre = m.arm(.prefill);
        defer a_pre.end();
        if (can_ced) {
            try dsv41_forward.extendState(m, &small0, dsv41_weights.SPAN, null, &.{});
            const lg = try dsv41_model.extendVision(m, &small1, .last, dsv41_weights.SPAN, null);
            defer _ = mlx.mlx_array_free(lg);
            break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
        }
        const lg = try dsv41_model.extendVision(m, &small0, .last, dsv41_weights.SPAN, null);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(small_ref);
    const step_ref = blk: {
        const a_step = m.arm(.step);
        defer a_step.end();
        const lg = try dsv41_model.extendVision(m, &.{7}, .last, dsv41_weights.SPAN, null);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(step_ref);
    dsv41_model.resetState(m);

    const large_ref = blk: {
        try dsv41_model.reserveNew(m, reach);
        const a_pre = m.arm(.prefill);
        defer a_pre.end();
        const lg = try dsv41_model.extendVision(m, large_ids, .last, dsv41_weights.SPAN, null);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(lg));
    };
    defer testing.allocator.free(large_ref);
    dsv41_model.resetState(m);

    // Record joined narrow envelope (`joined = 24`) so Layout.keep fits `small_rows` (18) while `large_rows` (64) needs the tail lease.
    const plans = try dsv41_plan.record(m, testing.allocator, reach, large_rows, 24);
    m.plans = plans;
    try dsv41_plan.makeArenaWithBorrow(m, plans, engine);
    try testing.expect(core.arenaTail() != null);
    try testing.expect(!core.arenaLeaseHeld());
    try testing.expect(engine.layers[4].aliased);

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};

    // Non-standard modes fail closed to `.lease` before probing or caching.
    try testing.expect(dsv41_plan.wideLeaseFor(m, plans, &small0, .all, false) == .lease);
    try testing.expect(dsv41_plan.wideLeaseFor(m, plans, &small0, .last, true) == .lease);
    const noop_tap: dsv41_model.Tap = dsv41_model.Tap.init(
        @ptrCast(m),
        struct {
            fn f(_: *anyopaque, _: usize, _: dsv41_model.TapKind, _: mlx.mlx_array) anyerror!void {}
        }.f,
        struct {
            fn f(_: *anyopaque, _: usize, _: mlx.mlx_array, _: mlx.mlx_array) anyerror!void {}
        }.f,
        struct {
            fn f(_: *anyopaque, _: usize, _: mlx.mlx_array, _: mlx.mlx_array) anyerror!void {}
        }.f,
    );
    m.tap = noop_tap;
    try testing.expect(dsv41_plan.wideLeaseFor(m, plans, &small0, .last, false) == .lease);
    m.tap = null;
    try testing.expectEqual(@as(usize, 0), plans.unaliased_cache.count());

    // Run twice to exercise both the cold exact dry probe and the cached O(1) lookup under closed pool.
    for (0..2) |_| {
        try dsv41_model.reserveNew(m, reach);
        if (can_ced) {
            try dsv41_plan.wideState(m, &small0, null, &.{});
            try testing.expect(!core.arenaLeaseHeld());
            try testing.expect(!engine.layers[4].borrowed);
            const lg = try dsv41_plan.wideAhead(m, &small1, .last, null, &.{});
            defer _ = mlx.mlx_array_free(lg);
            try testing.expect(!core.arenaLeaseHeld());
            try testing.expect(!engine.layers[4].borrowed);
            try testing.expectEqualSlices(f32, small_ref, try evalSlice(lg));
        } else {
            const lg = try dsv41_plan.wideAhead(m, &small0, .last, null, &.{});
            defer _ = mlx.mlx_array_free(lg);
            try testing.expect(!core.arenaLeaseHeld());
            try testing.expect(!engine.layers[4].borrowed);
            try testing.expectEqualSlices(f32, small_ref, try evalSlice(lg));
        }
        const step_lg = try dsv41_plan.run(m, &.{7}, .last, null);
        defer _ = mlx.mlx_array_free(step_lg);
        try testing.expect(!core.arenaLeaseHeld());
        try testing.expectEqualSlices(f32, step_ref, try evalSlice(step_lg));
        dsv41_model.resetState(m);
    }
    try testing.expect(plans.unaliased_cache.count() >= 1);

    // Wide chunk exceeding Layout.keep falls back to `.lease` cleanly without PlanNeedsLease.
    try dsv41_model.reserveNew(m, reach);
    {
        const lg = try dsv41_plan.wideAhead(m, large_ids, .last, null, &.{});
        defer _ = mlx.mlx_array_free(lg);
        try testing.expect(core.arenaLeaseHeld());
        try testing.expect(engine.layers[4].borrowed);
        try testing.expectEqualSlices(f32, large_ref, try evalSlice(lg));
    }
    dsv41_model.resetState(m);
    try plans.releaseAliasLease();
}

test "dsv41 plan: effectiveHoistMaxNc mirrors FP4 hoist eligibility across geometry and runtime toggles" {
    const cfg_mod = @import("dsv41_config.zig");
    const kernels = @import("dsv41_kernels.zig");
    const offload = @import("dsv41_offload.zig");

    const saved_cap = kernels.shared().hoist_fp4_max_nc_override;
    const saved_qtile = kernels.shared().attn_qtile_override;
    defer {
        kernels.shared().hoist_fp4_max_nc_override = saved_cap;
        kernels.shared().attn_qtile_override = saved_qtile;
    }
    kernels.shared().hoist_fp4_max_nc_override = null;
    kernels.shared().attn_qtile_override = null;

    var m: dsv41_model.Model = undefined;
    m.cfg = try cfg_mod.parseText(cfg_mod.release_config);
    m.kv_offload = null;
    m.qat_on = true;
    m.pack_kv = true;
    m.fused = true;
    m.act = .bfloat16;
    m.attn_nax = true;

    // Real DSv4.1 geometry (`head_dim = 512`, `heads = 64`, `index_topk = 512`):
    // Enabling NAX still takes the SIMD path when the device lacks matrix units.
    const nax = kernels.attnNaxFits(m.cfg.heads, m.cfg.head_dim);
    try testing.expectEqual(@as(usize, if (nax) 0 else 65_536), dsv41_plan.effectiveHoistMaxNc(&m, 512));
    try testing.expectEqual(if (nax) 0 else kernels.default_hoist_fp4_max_nc, dsv41_plan.effectiveHoistMaxNc(&m, 2048));
    try testing.expectEqual(@as(usize, 0), dsv41_plan.effectiveHoistMaxNc(&m, dsv41_weights.NARROW_ROWS));

    // Non-NAX M1-M4 Macs still hoist FP4 -> BF16:
    // 512 * 512 / 4 = 65536 (below 131072 cap); 2048 * 512 / 4 = 262144 -> clamped to 131072.
    m.attn_nax = false;
    try testing.expectEqual(@as(usize, 65_536), dsv41_plan.effectiveHoistMaxNc(&m, 512));
    try testing.expectEqual(kernels.default_hoist_fp4_max_nc, dsv41_plan.effectiveHoistMaxNc(&m, 2048));
    try testing.expectEqual(@as(usize, 0), dsv41_plan.effectiveHoistMaxNc(&m, dsv41_weights.NARROW_ROWS));

    // Offload, !pack_kv, !qat_on, !fused, non-bf16, and index_topk == 0 all disable hoisting.
    var dummy_rt: offload.Runtime = undefined;
    m.kv_offload = &dummy_rt;
    try testing.expectEqual(@as(usize, 0), dsv41_plan.effectiveHoistMaxNc(&m, 512));
    m.kv_offload = null;

    m.pack_kv = false;
    try testing.expectEqual(@as(usize, 0), dsv41_plan.effectiveHoistMaxNc(&m, 512));
    m.pack_kv = true;

    m.qat_on = false;
    try testing.expectEqual(@as(usize, 0), dsv41_plan.effectiveHoistMaxNc(&m, 512));
    m.qat_on = true;

    m.fused = false;
    try testing.expectEqual(@as(usize, 0), dsv41_plan.effectiveHoistMaxNc(&m, 512));
    m.fused = true;

    m.act = .float16;
    try testing.expectEqual(@as(usize, 0), dsv41_plan.effectiveHoistMaxNc(&m, 512));
    m.act = .bfloat16;

    const saved_topk = m.cfg.index_topk;
    m.cfg.index_topk = 0;
    try testing.expectEqual(@as(usize, 0), dsv41_plan.effectiveHoistMaxNc(&m, 512));
    m.cfg.index_topk = saved_topk;

    // Tiny fixture head_dim = 128 fails both NAX (`d % 256 == 0`) and non-NAX (`d == 256 or d == 512`).
    m.cfg.head_dim = 128;
    try testing.expectEqual(@as(usize, 0), dsv41_plan.effectiveHoistMaxNc(&m, 512));
    m.cfg.head_dim = 512;

    // Non-NAX path with D = 512 still hoists even if attn_qtile_override is false.
    m.attn_nax = false;
    kernels.shared().attn_qtile_override = false;
    try testing.expectEqual(@as(usize, 65_536), dsv41_plan.effectiveHoistMaxNc(&m, 512));

    // Explicit cap = 0 disables hoisting.
    kernels.shared().hoist_fp4_max_nc_override = 0;
    try testing.expectEqual(@as(usize, 0), dsv41_plan.effectiveHoistMaxNc(&m, 512));
}

test "dsv41 plan: DryStateCache matches uncached recordOnePassWith bit-for-bit across phases (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    var pk = try Packed.open("DSV41_STQ_TINY", false);
    defer pk.deinit();
    const m = pk.mdl;
    const reach: usize = 256;

    const groups_2 = [_]u32{ 1, 1 };
    const ns_2 = [_]usize{ 0, 32 };
    const probes = [_]dsv41_plan.Probe{
        .{ .phase = .forward, .rows = 1, .n = 0, .want = .last, .route_spec = m.route_spec },
        .{ .phase = .forward, .rows = 1, .n = 48, .want = .last, .route_spec = m.route_spec },
        .{ .phase = .wide, .rows = 24, .n = 0, .want = .last, .route_spec = false },
        .{ .phase = .wide, .rows = 24, .n = 32, .want = .last, .route_spec = false },
        .{ .phase = .joined, .rows = 2, .groups = &groups_2, .ns = &ns_2, .route_spec = m.route_spec },
    };

    var cached_passes: [probes.len]dsv41_plan.Passes = undefined;
    var n_cached: usize = 0;
    defer for (cached_passes[0..n_cached]) |*p| p.deinit();
    {
        var cache = try dsv41_plan.DryStateCache.init(m, testing.allocator, reach);
        defer cache.deinit();
        for (probes, 0..) |pr, i| {
            cached_passes[i] = try dsv41_plan.recordPassesCached(m, testing.allocator, pr, reach, .zeros, .zeros, &cache);
            n_cached = i + 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), core.dryStorePoolLen());

    for (probes, 0..) |pr, i| {
        var uncached = try dsv41_plan.recordPasses(m, testing.allocator, pr, reach, .zeros, .zeros);
        defer uncached.deinit();
        try testing.expectEqual(uncached.traces.len, cached_passes[i].traces.len);
        for (uncached.traces, cached_passes[i].traces) |u, c| {
            try testing.expectEqualSlices(@TypeOf(u.asks[0]), u.asks, c.asks);
            try testing.expectEqualSlices(@TypeOf(u.events[0]), u.events, c.events);
        }
    }
    try testing.expectEqual(@as(usize, 0), core.dryStorePoolLen());
}

test "dsv41 plan: ablated DryStateCache matches uncached and clears state ablation without UAF (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    var pk = try Packed.open("DSV41_STQ_TINY", true);
    defer pk.deinit();
    const m = pk.mdl;
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 96);

    const groups_2 = [_]u32{ 1, 1 };
    const ns_2 = [_]usize{ 0, 16 };
    const dgroups_2 = [_]u32{ 2, 2 };
    const dns_2 = [_]usize{ 4, 12 };
    const probes = [_]dsv41_plan.Probe{
        // Ablated single-state probe followed immediately by plain single-state probe:
        // proves `DryStateCache`'s reused `m.dec_state` clears `st.ablation = null` before freeing `dir_a`.
        .{ .phase = .forward, .rows = 1, .n = 16, .want = .last, .route_spec = false, .ablated = true },
        .{ .phase = .forward, .rows = 1, .n = 16, .want = .last, .route_spec = false, .ablated = false },
        .{ .phase = .forward, .rows = @min(@as(usize, 8), reach), .n = 8, .want = .last, .route_spec = false, .ablated = true },
        .{ .phase = .joined, .rows = 2, .groups = &groups_2, .ns = &ns_2, .route_spec = false, .ablated = true },
        .{ .phase = .joined, .rows = 2, .groups = &groups_2, .ns = &ns_2, .route_spec = false, .ablated = false },
        .{ .phase = .draft_batch, .rows = 4, .groups = &dgroups_2, .ns = &dns_2, .draft_heads = .conf, .route_spec = false, .ablated = true },
    };
    const count: usize = if (m.dspark != null) probes.len else probes.len - 1;

    var cached_passes: [probes.len]dsv41_plan.Passes = undefined;
    var n_cached: usize = 0;
    defer for (cached_passes[0..n_cached]) |*p| p.deinit();
    {
        var cache = try dsv41_plan.DryStateCache.init(m, testing.allocator, reach);
        defer cache.deinit();
        for (probes[0..count], 0..) |pr, i| {
            cached_passes[i] = try dsv41_plan.recordPassesCached(m, testing.allocator, pr, reach, .zeros, .zeros, &cache);
            n_cached = i + 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), core.dryStorePoolLen());

    for (probes[0..count], 0..) |pr, i| {
        var uncached = try dsv41_plan.recordPasses(m, testing.allocator, pr, reach, .zeros, .zeros);
        defer uncached.deinit();
        try testing.expectEqual(uncached.traces.len, cached_passes[i].traces.len);
        for (uncached.traces, cached_passes[i].traces) |u, c| {
            try testing.expectEqualSlices(@TypeOf(u.asks[0]), u.asks, c.asks);
            try testing.expectEqualSlices(@TypeOf(u.events[0]), u.events, c.events);
        }
    }
    try testing.expectEqual(@as(usize, 0), core.dryStorePoolLen());
}

test "dsv41 plan: ablation narrow run, draft, verify, finish, joined (uniform + mixed), and draftBatch stay on D97 arena with zero pool asks and exact parity (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    var pack = try Packed.open("DSV41_STQ_TINY", true);
    defer pack.deinit();
    const m = pack.mdl;
    const dsv41_projection = @import("dsv41_projection.zig");
    const ablation = @import("../ablation.zig");
    dsv41_projection.clearDirCache();
    defer dsv41_projection.clearDirCache();

    const reach: usize = @min(@as(usize, m.cfg.max_pos), 96);
    const chunk_max: usize = @min(@as(usize, 32), reach);
    const joined_cap: usize = @min(@as(usize, 16), reach);

    const dir_a = try testing.allocator.alloc(f32, m.cfg.dim);
    defer testing.allocator.free(dir_a);
    @memset(dir_a, 0);
    dir_a[0] = 0.6;
    if (m.cfg.dim > 1) dir_a[1] = 0.8;
    const dir_b = try testing.allocator.alloc(f32, m.cfg.dim);
    defer testing.allocator.free(dir_b);
    @memset(dir_b, 0);
    dir_b[0] = -0.8;
    if (m.cfg.dim > 1) dir_b[1] = 0.6;

    const abl_a: ablation.Active = .{ .direction = dir_a, .strength = 0.75, .profile_idx = 0, .hash = 0x1111_2222_3333_4444 };
    const abl_b: ablation.Active = .{ .direction = dir_b, .strength = 0.5, .profile_idx = 1, .hash = 0x5555_6666_7777_8888 };

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const serves_was = m.serves_rows;
    m.serves_rows = true;
    defer m.serves_rows = serves_was;

    const prompt = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69 };
    const step8 = [_]u32{ 3, 5, 7, 9, 11, 13, 15, 17 };
    const prompt0 = [_]u32{ 1, 5, 9, 13, 17, 21 };
    const prompt1 = [_]u32{ 2, 6, 10, 14 };
    const prompt2 = [_]u32{ 3, 7, 11, 15, 19 };
    const step_u0 = [_]u32{25};
    const step_u1 = [_]u32{18};
    const step_m0 = [_]u32{27};
    const step_m1 = [_]u32{22};
    const step_m2 = [_]u32{31};

    // ── Phase A: Un-planned reference outputs ──
    var ref_step1: []f32 = &.{};
    defer if (ref_step1.len > 0) testing.allocator.free(ref_step1);
    var ref_step8: []f32 = &.{};
    defer if (ref_step8.len > 0) testing.allocator.free(ref_step8);
    var ref_draft: ?dsv41_forward.Draft = null;
    defer if (ref_draft) |*d| d.deinit();
    var ref_verify: []f32 = &.{};
    defer if (ref_verify.len > 0) testing.allocator.free(ref_verify);
    var ref_post_fv: []f32 = &.{};
    defer if (ref_post_fv.len > 0) testing.allocator.free(ref_post_fv);
    {
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        defer dsv41_model.resetState(m);
        try dsv41_model.reserveNew(m, reach);
        (try dsv41_model.ensureState(m)).ablation = abl_a;
        {
            const ap = m.arm(.prefill);
            defer ap.end();
            _ = mlx.mlx_array_free(try dsv41_model.extendVision(m, &prompt, .last, dsv41_weights.SPAN, null));
        }
        {
            const as = m.arm(.step);
            defer as.end();
            const lg = try dsv41_model.extendVision(m, &.{7}, .last, dsv41_weights.SPAN, null);
            defer _ = mlx.mlx_array_free(lg);
            ref_step1 = try testing.allocator.dupe(f32, try evalSlice(lg));
        }
        {
            const as = m.arm(.step);
            defer as.end();
            const lg = try dsv41_model.extendVision(m, &step8, .last, dsv41_weights.SPAN, null);
            defer _ = mlx.mlx_array_free(lg);
            ref_step8 = try testing.allocator.dupe(f32, try evalSlice(lg));
        }
        if (m.dspark != null) {
            ref_draft = try dsv41_forward.draftMeasured(m, 7, .conf, null, null);
            const v_ids = ref_draft.?.ids[0..@min(ref_draft.?.ids.len, 3)];
            const vlg = try dsv41_forward.verify(m, v_ids);
            defer _ = mlx.mlx_array_free(vlg);
            ref_verify = try testing.allocator.dupe(f32, try evalSlice(vlg));
            try dsv41_forward.finishVerify(m, @min(v_ids.len - 1, 1));
            const as = m.arm(.step);
            defer as.end();
            const lg = try dsv41_model.extendVision(m, &.{19}, .last, dsv41_weights.SPAN, null);
            defer _ = mlx.mlx_array_free(lg);
            ref_post_fv = try testing.allocator.dupe(f32, try evalSlice(lg));
        }
    }

    var req_u0 = try dsv41_model.Request.init(testing.allocator, 0);
    defer req_u0.deinit();
    var req_u1 = try dsv41_model.Request.init(testing.allocator, 0);
    defer req_u1.deinit();
    req_u0.ablation = abl_a;
    req_u1.ablation = abl_a;
    try m.makeRequestLogits(&req_u0);
    try m.makeRequestLogits(&req_u1);
    const segs_u = [_]dsv41_forward.Seg{
        .{ .request = &req_u0, .ids = &step_u0 },
        .{ .request = &req_u1, .ids = &step_u1 },
    };

    const ref_joined_uniform = blk: {
        for ([_]*dsv41_model.Request{ &req_u0, &req_u1 }, [_][]const u32{ &prompt0, &prompt1 }) |req, pr| {
            const l = dsv41_model.lend(m, req);
            defer l.end();
            try dsv41_model.reserveNew(m, reach);
            const ap = m.arm(.prefill);
            defer ap.end();
            _ = mlx.mlx_array_free(try dsv41_model.extendVision(m, pr, .last, dsv41_weights.SPAN, null));
        }
        const ar = m.arm(.rows);
        defer ar.end();
        const jlg = try dsv41_forward.extendRows(m, &segs_u);
        defer _ = mlx.mlx_array_free(jlg);
        break :blk try testing.allocator.dupe(f32, try evalSlice(jlg));
    };
    defer testing.allocator.free(ref_joined_uniform);
    for ([_]*dsv41_model.Request{ &req_u0, &req_u1 }) |req| {
        const l = dsv41_model.lend(m, req);
        defer l.end();
        dsv41_model.resetState(m);
    }

    var req_m0 = try dsv41_model.Request.init(testing.allocator, 0);
    defer req_m0.deinit();
    var req_m1 = try dsv41_model.Request.init(testing.allocator, 0);
    defer req_m1.deinit();
    var req_m2 = try dsv41_model.Request.init(testing.allocator, 0);
    defer req_m2.deinit();
    req_m0.ablation = null;
    req_m1.ablation = abl_a;
    req_m2.ablation = abl_b;
    try m.makeRequestLogits(&req_m0);
    try m.makeRequestLogits(&req_m1);
    try m.makeRequestLogits(&req_m2);
    const segs_m = [_]dsv41_forward.Seg{
        .{ .request = &req_m0, .ids = &step_m0 },
        .{ .request = &req_m1, .ids = &step_m1 },
        .{ .request = &req_m2, .ids = &step_m2 },
    };
    const rptrs_m = [_]*dsv41_model.Request{ &req_m0, &req_m1, &req_m2 };
    const t1s_m = [_]u32{ 27, 22, 31 };
    const db_w: u32 = if (m.dspark != null) @min(m.cfg.dspark.block, 2) else 1;
    const widths_m = [_]u32{ db_w, db_w, db_w };

    var ref_db: [3]dsv41_forward.Draft = undefined;
    var has_ref_db = false;
    defer if (has_ref_db) for (&ref_db) |*d| d.deinit();

    const ref_joined_mixed = blk: {
        for (rptrs_m, [_][]const u32{ &prompt0, &prompt1, &prompt2 }) |req, pr| {
            const l = dsv41_model.lend(m, req);
            defer l.end();
            try dsv41_model.reserveNew(m, reach);
            const ap = m.arm(.prefill);
            defer ap.end();
            _ = mlx.mlx_array_free(try dsv41_model.extendVision(m, pr, .last, dsv41_weights.SPAN, null));
        }
        const ar = m.arm(.rows);
        defer ar.end();
        const jlg = try dsv41_forward.extendRows(m, &segs_m);
        defer _ = mlx.mlx_array_free(jlg);
        const dup = try testing.allocator.dupe(f32, try evalSlice(jlg));
        errdefer testing.allocator.free(dup);
        if (m.dspark != null) {
            try dsv41_forward.draftBatch(m, &rptrs_m, &t1s_m, &widths_m, .conf, &ref_db);
            has_ref_db = true;
        }
        break :blk dup;
    };
    defer testing.allocator.free(ref_joined_mixed);
    for (rptrs_m) |req| {
        const l = dsv41_model.lend(m, req);
        defer l.end();
        dsv41_model.resetState(m);
    }

    // ── Phase B: Record + makeArena + makeWarmPipelines (warms dsv41_abl_proj) ──
    dsv41_projection.clearDirCache();
    const plans = try dsv41_plan.record(m, testing.allocator, reach, chunk_max, joined_cap);
    m.plans = plans;
    try dsv41_plan.makeArena(m, plans);
    const warmed = try dsv41_plan.makeWarmPipelines(m, testing.allocator, chunk_max, 0, null);
    try testing.expect(warmed);

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    core.testPtrs().arena_check_byte.* = 0xFF;
    defer core.testPtrs().arena_check_byte.* = null;
    const hits0 = core.testPtrs().arena_check_hits.*;

    // ── Phase C1: Solo ablated narrow forwards (1-row cold dir_cache, 8-row cliff, draft, verify, finish_verify) ──
    {
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        defer dsv41_model.resetState(m);
        try dsv41_model.reserveNew(m, reach);
        (try dsv41_model.ensureState(m)).ablation = abl_a;
        _ = mlx.mlx_array_free(try dsv41_plan.wide(m, &prompt, .last, null));

        // Simulate prefix-cache restore: dir_cache is cold entering narrow decode step 0.
        dsv41_projection.clearDirCache();
        try testing.expectEqual(@as(usize, 0), dsv41_projection.dirCacheCountForTest(1));

        const sealed_was = core.testPtrs().sealed.*;
        const late0 = core.testPtrs().pipelines_late.*;
        core.testPtrs().sealed.* = true;
        defer core.testPtrs().sealed.* = sealed_was;

        {
            const lg = try dsv41_plan.run(m, &.{7}, .last, null);
            defer _ = mlx.mlx_array_free(lg);
            try testing.expectEqual(@as(usize, 1), dsv41_projection.dirCacheCountForTest(1));
            try testing.expectEqual(late0, core.testPtrs().pipelines_late.*);
            try testing.expectEqualSlices(f32, ref_step1, try evalSlice(lg));
        }

        // Direction is now cached: all subsequent narrow operations must take 0 pool asks and 0 PlanEscape.
        const asked0 = core.stats().pool_asked;
        {
            const lg = try dsv41_plan.run(m, &step8, .last, null);
            defer _ = mlx.mlx_array_free(lg);
            try testing.expectEqualSlices(f32, ref_step8, try evalSlice(lg));
            try testing.expectEqual(asked0, core.stats().pool_asked);
        }
        if (ref_draft) |*dr| {
            var got_d = try dsv41_plan.runDraft(m, 7, .conf, null, null);
            defer got_d.deinit();
            try testing.expectEqualSlices(u32, dr.ids, got_d.ids);
            try testing.expectEqualSlices(f32, dr.conf, got_d.conf);
            try testing.expectEqual(asked0, core.stats().pool_asked);

            const v_ids = got_d.ids[0..@min(got_d.ids.len, 3)];
            const vlg = try dsv41_plan.runVerify(m, v_ids);
            defer _ = mlx.mlx_array_free(vlg);
            try testing.expectEqualSlices(f32, ref_verify, try evalSlice(vlg));
            try testing.expectEqual(asked0, core.stats().pool_asked);

            try dsv41_plan.runFinishVerify(m, @min(v_ids.len - 1, 1));
            try testing.expectEqual(asked0, core.stats().pool_asked);

            const lg = try dsv41_plan.run(m, &.{19}, .last, null);
            defer _ = mlx.mlx_array_free(lg);
            try testing.expectEqualSlices(f32, ref_post_fv, try evalSlice(lg));
            try testing.expectEqual(asked0, core.stats().pool_asked);
        }
    }

    // ── Phase C2: Uniform ablated runJoined ──
    const vocab = m.cfg.vocab;
    {
        for ([_]*dsv41_model.Request{ &req_u0, &req_u1 }, [_][]const u32{ &prompt0, &prompt1 }) |req, pr| {
            const l = dsv41_model.lend(m, req);
            defer l.end();
            try dsv41_model.reserveNew(m, reach);
            _ = mlx.mlx_array_free(try dsv41_plan.wide(m, pr, .last, null));
        }
        defer for ([_]*dsv41_model.Request{ &req_u0, &req_u1 }) |req| {
            const l = dsv41_model.lend(m, req);
            defer l.end();
            dsv41_model.resetState(m);
        };
        const asked_u = core.stats().pool_asked;
        var views_u: [2]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (views_u) |v| if (v.ctx != null) {
            _ = mlx.mlx_array_free(v);
        };
        try dsv41_plan.runJoined(m, &segs_u, false, &views_u);
        try testing.expectEqual(asked_u, core.stats().pool_asked);
        try testing.expectEqualSlices(f32, ref_joined_uniform[0..vocab], try evalSlice(views_u[0]));
        try testing.expectEqualSlices(f32, ref_joined_uniform[vocab .. 2 * vocab], try evalSlice(views_u[1]));
    }

    // ── Phase C3: Mixed (plain + 2-profile ablated) runJoined and runDraftBatch ──
    {
        for (rptrs_m, [_][]const u32{ &prompt0, &prompt1, &prompt2 }) |req, pr| {
            const l = dsv41_model.lend(m, req);
            defer l.end();
            try dsv41_model.reserveNew(m, reach);
            _ = mlx.mlx_array_free(try dsv41_plan.wide(m, pr, .last, null));
        }
        defer for (rptrs_m) |req| {
            const l = dsv41_model.lend(m, req);
            defer l.end();
            dsv41_model.resetState(m);
        };
        try testing.expectEqual(@as(usize, 2), dsv41_projection.dirCacheCountForTest(1));
        const asked_m = core.stats().pool_asked;
        var views_m: [3]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (views_m) |v| if (v.ctx != null) {
            _ = mlx.mlx_array_free(v);
        };
        try dsv41_plan.runJoined(m, &segs_m, false, &views_m);
        try testing.expectEqual(asked_m, core.stats().pool_asked);
        try testing.expectEqualSlices(f32, ref_joined_mixed[0..vocab], try evalSlice(views_m[0]));
        try testing.expectEqualSlices(f32, ref_joined_mixed[vocab .. 2 * vocab], try evalSlice(views_m[1]));
        try testing.expectEqualSlices(f32, ref_joined_mixed[2 * vocab .. 3 * vocab], try evalSlice(views_m[2]));

        if (has_ref_db) {
            var got_db: [3]dsv41_forward.Draft = undefined;
            try dsv41_plan.runDraftBatch(m, &rptrs_m, &t1s_m, &widths_m, &got_db);
            defer for (&got_db) |*d| d.deinit();
            try testing.expectEqual(asked_m, core.stats().pool_asked);
            for (0..3) |i| {
                try testing.expectEqualSlices(u32, ref_db[i].ids, got_db[i].ids);
                try testing.expectEqualSlices(f32, ref_db[i].conf, got_db[i].conf);
            }
        }
    }

    try testing.expectEqual(hits0, core.testPtrs().arena_check_hits.*);
}

test "dsv41 plan: packed prefill CED split preserves non-adjacent pre rows from both prompts" {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enable();
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    const scope = @import("dsv41_scope.zig");
    const Capture = struct {
        const values = blk: {
            var rows: [8][4]f32 = undefined;
            for (&rows, 0..) |*row, i| {
                for (row, 0..) |*v, j| v.* = @floatFromInt(i * 4 + j);
            }
            break :blk rows;
        };

        pub fn input(sc: *scope.Scope, total: usize) !scope.A {
            try testing.expectEqual(8, total);
            return sc.floats(@ptrCast(&values), &.{ 8, 4 });
        }

        pub fn check(_: usize, pre: scope.A) !void {
            try testing.expectEqualSlices(c_int, &.{ 4, 4 }, core.of(pre).dims());
            const actual = try evalSlice(pre);
            for ([_]usize{ 2, 3, 6, 7 }, 0..) |src, i| {
                try testing.expectEqualSlices(f32, &values[src], actual[i * 4 ..][0..4]);
            }
        }
    };
    try dsv41_forward.testPackedInputs(Capture, &.{ 5, 6, 7, 8 }, 1);
}

test "dsv41 plan: sweepVisionRegionWithStats and regionAt cover unsplit vision dense boundaries and tails under simulated TP microbatching (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const plan = @import("../tensor/plan/plan_api.zig");
    var pk = try Packed.open("DSV41_STQ_TINY", false);
    defer pk.deinit();
    const m = pk.mdl;
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    // Enable vision splicing (`image_token_id` + per-layer `gate_bias_vl`) and force TP microbatching so
    // text-only chunks split into `32 + 32` microbatches while vision chunks disable microbatching (`mb_half = null`).
    const img_id: u32 = m.cfg.vocab - 1;
    const saved_img_id = m.cfg.image_token_id;
    const saved_tile = m.index_stream_tile;
    const saved_force = dsv41_model.forceTpMicrobatchForTestPtr().*;
    const saved_min = dsv41_model.tpMicrobatchMinRowsForTestPtr().*;
    m.cfg.image_token_id = img_id;
    m.index_stream_tile = 64;
    dsv41_model.forceTpMicrobatchForTestPtr().* = true;
    dsv41_model.tpMicrobatchMinRowsForTestPtr().* = 64;
    defer {
        m.cfg.image_token_id = saved_img_id;
        m.index_stream_tile = saved_tile;
        dsv41_model.forceTpMicrobatchForTestPtr().* = saved_force;
        dsv41_model.tpMicrobatchMinRowsForTestPtr().* = saved_min;
    }

    const saved_vl = try testing.allocator.alloc(mlx.mlx_array, m.cfg.layers);
    defer testing.allocator.free(saved_vl);
    var vl_init: usize = 0;
    defer for (m.layers[0..vl_init], saved_vl[0..vl_init]) |*ly, prev| {
        if (ly.gate_bias_vl.ctx != null) _ = mlx.mlx_array_free(ly.gate_bias_vl);
        ly.gate_bias_vl = prev;
    };
    for (m.layers[0..m.cfg.layers], 0..) |*ly, li| {
        saved_vl[li] = ly.gate_bias_vl;
        try mlx.check(mlx.mlx_array_eval(ly.gate_bias));
        const bias = (mlx.mlx_array_data_float32(ly.gate_bias) orelse return error.InvalidTestOutput)[0..mlx.mlx_array_size(ly.gate_bias)];
        const shifted = try testing.allocator.alloc(f32, bias.len);
        defer testing.allocator.free(shifted);
        for (bias, shifted, 0..) |b, *o, e| o.* = b + (if (e % 2 == 0) @as(f32, 4) else -4);
        ly.gate_bias_vl = mlx.mlx_array_new_data(shifted.ptr, &[_]c_int{ 1, @intCast(bias.len) }, 2, .float32);
        vl_init = li + 1;
    }

    const rows: usize = 64;
    const ced_split = m.ced_split orelse return error.Dsv41NoCedSplit;
    // Non-vacuous check: text-only 64-row chunks actively microbatch (`32 + 32`), whereas vision disables it.
    try testing.expectEqual(@as(?usize, 32), dsv41_model.microbatchSplit(m, rows, dsv41_weights.SPAN, ced_split));

    // 1. `sweepVisionRegionWithStats` matches exhaustive brute-force `has_img = true` sweep (plain + CED split)
    //    across dense-to-streaming boundaries (`index_stream_tile = 64`, `reach = 512`), populating `ced_worst_at`.
    {
        const reach: usize = 512;
        var pl: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = reach };
        defer pl.deinit();
        const fast = try dsv41_plan.sweepVisionRegionWithStats(m, &pl, rows);
        try testing.expectEqual((reach - rows) / rows + 1, fast.starts);
        try testing.expect(fast.ced_worst_at != null);

        var brute: plan.region.Need = .{};
        var start: usize = 0;
        while (start + rows <= reach) : (start += rows) {
            for ([_]bool{ false, true }) |ced_skip| {
                var passes = try dsv41_plan.recordPasses(m, testing.allocator, .{
                    .phase = .wide,
                    .rows = rows,
                    .n = start,
                    .want = .last,
                    .has_img = true,
                    .ced_skip = ced_skip,
                    .route_spec = false,
                }, reach, .zeros, .zeros);
                defer passes.deinit();
                try plan.probe.foldNeedSplit(testing.allocator, &brute, &passes, pl.alignment, pl.guard, plan.region.wide_band_limit);
            }
        }
        try testing.expectEqual(brute.scratch, fast.need.scratch);
        try testing.expectEqual(brute.host, fast.need.host);
    }

    // 2. O(1) periodic scalability of `sweepVisionRegionWithStats` across 4k -> 16k reach.
    {
        const saved_cand = m.cfg.cand_source;
        const saved_ced = m.ced_split;
        m.cfg.cand_source = -1;
        m.ced_split = null;
        defer {
            m.cfg.cand_source = saved_cand;
            m.ced_split = saved_ced;
        }
        var pl_4k: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 4096 };
        defer pl_4k.deinit();
        const v4k = try dsv41_plan.sweepVisionRegionWithStats(m, &pl_4k, rows);

        var pl_16k: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 16384 };
        defer pl_16k.deinit();
        const v16k = try dsv41_plan.sweepVisionRegionWithStats(m, &pl_16k, rows);

        try testing.expectEqual(@as(usize, (4096 - rows) / rows + 1), v4k.starts);
        try testing.expectEqual(@as(usize, (16384 - rows) / rows + 1), v16k.starts);
        try testing.expectEqual(v4k.dry_probes, v16k.dry_probes);
        try testing.expect(v16k.dry_probes < 80);
        try testing.expectEqual(v4k.need.scratch, v16k.need.scratch);
    }

    // 3. `regionAt` covers every aligned start, dense boundary, and `rows - 1` tail for BOTH text-only and
    //    vision-spliced chunks under BOTH `.zeros/.zeros` and `.ramp/.spread`, AND live GPU replay under a closed
    //    pool with canaries succeeds across dense-to-streaming vision chunks (`wideState` + `wideAhead`) + tail.
    {
        const reach: usize = 320;
        const plans = try dsv41_plan.record(m, testing.allocator, reach, rows, 0);
        defer {
            m.plans = null;
            plans.deinit();
            testing.allocator.destroy(plans);
        }
        const region = plans.region;

        // Dry verification across aligned starts (`0, 64, 128, 192, 256`) and `rows - 1 = 63` tail.
        const check_starts = [_]usize{ 0, 64, 128, 192, 256 };
        for (check_starts) |start| {
            for ([_]bool{ false, true }) |has_img| {
                for ([_]bool{ false, true }) |ced_skip| {
                    inline for (.{ .{ .zeros, .zeros }, .{ .ramp, .spread } }) |seed| {
                        var passes = try dsv41_plan.recordPasses(m, testing.allocator, .{
                            .phase = .wide,
                            .rows = rows,
                            .n = start,
                            .want = .last,
                            .has_img = has_img,
                            .ced_skip = ced_skip,
                            .route_spec = false,
                        }, reach, seed[0], seed[1]);
                        defer passes.deinit();
                        var one: plan.region.Need = .{};
                        try plan.probe.foldNeedSplit(testing.allocator, &one, &passes, plans.alignment, plans.guard, plan.region.wide_band_limit);
                        try testing.expect(one.scratch <= region.scratch);
                        try testing.expect(one.host <= region.host);
                    }
                }
            }
        }
        // Odd near-chunk vision tail (`rows - 1 = 63`).
        inline for (.{ .{ .zeros, .zeros }, .{ .ramp, .spread } }) |seed| {
            var passes = try dsv41_plan.recordPasses(m, testing.allocator, .{
                .phase = .wide,
                .rows = rows - 1,
                .n = reach - (rows - 1),
                .want = .last,
                .has_img = true,
                .route_spec = false,
            }, reach, seed[0], seed[1]);
            defer passes.deinit();
            var one: plan.region.Need = .{};
            try plan.probe.foldNeedSplit(testing.allocator, &one, &passes, plans.alignment, plans.guard, plan.region.wide_band_limit);
            try testing.expect(one.scratch <= region.scratch);
            try testing.expect(one.host <= region.host);
        }

        // Live GPU replay with sealed pool + canaries across text microbatched chunk (pos 0), unsplit dense-boundary
        // vision chunk (`wideState` at pos 64), streaming vision chunk (`wideState` at pos 128), and odd `rows - 1`
        // vision tail (`wideAhead` at pos 192).
        m.plans = plans;
        try dsv41_plan.makeArena(m, plans);

        var vis_rows = mlx.mlx_array_new();
        defer if (vis_rows.ctx != null) {
            _ = mlx.mlx_array_free(vis_rows);
        };
        {
            const buf = try testing.allocator.alloc(f32, rows * m.cfg.dim);
            defer testing.allocator.free(buf);
            for (buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) * 0.03 - 0.25;
            const raw = mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ @intCast(rows), @intCast(m.cfg.dim) }, 2, .float32);
            defer _ = mlx.mlx_array_free(raw);
            try mlx.check(mlx.mlx_astype(&vis_rows, raw, m.act, m.s));
            try mlx.check(mlx.mlx_array_eval(vis_rows));
        }

        var c_txt: [rows]u32 = undefined;
        var c_vis: [rows]u32 = undefined;
        const text_mod = m.cfg.vocab - 1;
        for (&c_txt, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % text_mod);
        for (&c_vis, 0..) |*t, i| t.* = if (i >= 4 and i < 20) img_id else @intCast((i * 11 + 5) % text_mod);

        try dsv41_model.reserveNew(m, reach);
        defer dsv41_model.resetState(m);

        const pool_was = core.poolGate();
        try core.closePool(.refuse);
        defer core.closePool(pool_was) catch {};
        core.testPtrs().arena_check_byte.* = 0xFF;
        defer core.testPtrs().arena_check_byte.* = null;
        const hits0 = core.testPtrs().arena_check_hits.*;
        const ref0 = core.testPtrs().pool_refusals.*;
        core.testPtrs().refused_wide.* = null;

        try dsv41_plan.wideState(m, &c_txt, null, &.{});
        try dsv41_plan.wideState(m, &c_vis, .{ .rows = vis_rows, .offset = 0 }, &.{});
        try dsv41_plan.wideState(m, &c_vis, .{ .rows = vis_rows, .offset = 0 }, &.{});
        const lg = try dsv41_plan.wideAhead(m, c_vis[0 .. rows - 1], .last, .{ .rows = vis_rows, .offset = 0 }, &.{});
        defer _ = mlx.mlx_array_free(lg);
        try mlx.check(mlx.mlx_array_eval(lg));

        try testing.expectEqual(hits0, core.testPtrs().arena_check_hits.*);
        try testing.expectEqual(ref0, core.testPtrs().pool_refusals.*);
        try testing.expect(core.testPtrs().refused_wide.* == null);
    }
}
