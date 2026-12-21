//! DeepSeek-V4.1-Flash Cooler/MLX kernel warmup (`warmKernels`, `warmKernelsFor`, `warmOwn*`, `warmLentRoutes`,
//! `warmBudget`).
//!
//! Tier-3 orchestrator of the `src/dsv41/` model split: imports `dsv41_model`, `dsv41_forward`, `dsv41_snapshot`,
//! `dsv41_borrow`, `dsv41_plan`, and lower leaves; never imported by `dsv41_weights`, `dsv41_mla`, `dsv41_moe`,
//! `dsv41_model`, `dsv41_forward`, `dsv41_snapshot`, `dsv41_borrow`, or `dsv41_plan`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const cfg_mod = @import("dsv41_config.zig");
const dsv41_borrow = @import("dsv41_borrow.zig");
const sc_mod = @import("dsv41_scope.zig");
const kernels = @import("dsv41_kernels.zig");
const exl3 = @import("sushi_exl3");
const store_mod = @import("dsv41_store.zig");
const w_mod = @import("dsv41_weights.zig");
const mla = @import("dsv41_mla.zig");
const mla_joined = @import("dsv41_mla_joined.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_forward = @import("dsv41_forward.zig");
const dsv41_snapshot = @import("dsv41_snapshot.zig");
const dsv41_plan = @import("dsv41_plan.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const core = @import("../tensor/core.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const tp = @import("../tp.zig");

const A = sc_mod.A;
const ci = sc_mod.ci;
const evalAll = sc_mod.evalAll;
const Slot = store_mod.Slot;
const nil_slot = store_mod.nil_slot;
const SPAN = w_mod.SPAN;
const Model = dsv41_model.Model;
const Request = dsv41_model.Request;
const Seg = dsv41_forward.Seg;
const Draft = dsv41_forward.Draft;

/// Every decode width a request can take (1..16 rows, after a short prefill so compressed rows exist), with DSpark a
/// draft and a verify of every width from one row to the block, and the prefill paths, run once on a throwaway state: a row count is a
/// template arg of the row kernels, so each variant compiles here instead of inside a request. Leaves no state.
pub fn warmKernels(m: *Model) !void {
    return warmKernelsFor(m, .all);
}

/// True when a Cooler D97 planned load (`plans != null`) can dry-discover Metal PSOs
/// under `core.dry_makes = true` instead of executing real GPU forwards.
pub fn canDryWarm(m: *const Model) bool {
    return plan_api.dryWarmEligibleNow(m.onEngine(), m.plans != null, tp.on());
}

/// What a warm runs: everything, or only the forwards on MLX, when the engine's pipelines come from a manifest.
pub const WarmScope = enum { all, mlx };

pub fn warmKernelsFor(m: *Model, scope: WarmScope) !void {
    dsv41_model.resetState(m);
    defer dsv41_model.resetState(m);
    defer if (m.loop) |lp| lp.resetEarlyExitStats();
    if (m.loop) |lp| if (scope == .all or !m.onEngine()) {
        const s = dsv41_model.stateStream(m);
        try loop_ops.warmLoopPipelines(s, m.act);
        if (lp.earlyExitActive()) {
            const host = mlx.engine.enter(s);
            defer host.end();
            for ([_]usize{ 1, 2, dsv41_model.loop_mod.early_exit_max_rows }) |rows| {
                var a = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(a);
                var b = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(b);
                const sh = [_]c_int{ ci(rows), ci(m.cfg.hc_mult), ci(m.cfg.dim) };
                try mlx.check(mlx.mlx_ones(&a, &sh, 3, m.act, s));
                try mlx.check(mlx.mlx_ones(&b, &sh, 3, m.act, s));
                _ = try dsv41_model.convergedRows(a, b, lp.early_exit_cos, s);
            }
        }
    };
    if (scope == .all or !m.onEngine()) {
        try warmOwnGreedyHead(m);
        try warmOwnMarkovRow(m);
    }
    var ids: [exl3.kernels.DECODE_ROWS_MAX]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast(i % m.cfg.vocab);
    if (scope == .all and canDryWarm(m)) {
        try warmEngineDry(m, ids[0]);
        return;
    }
    // With decode on the engine, MLX runs no forward, so only the engine's decode widths are warmed.
    if (!m.onEngine()) {
        // The first steps hold one compressed row a layer: an input under 8 elements binds as another library.
        for ([_]usize{ 1, 1, 2 }) |w| try warmRun(try dsv41_model.extend(m, ids[0..w], .last));
        for (1..ids.len + 1) |w| try warmRun(try dsv41_model.extend(m, ids[0..w], .last));
        // A round of one row is the plain step between drafted rounds: it takes the rows' arm of the trunk linears, which
        // a one-row forward outside a round does not. A copy round is wider than the block, up to the ring's slack.
        if (m.dspark != null) for (1..cfg_mod.ring_slack + 1) |w| try warmRound(m, ids[0], w);
        if (m.lookup_spec and m.dspark == null) for (1..dsv41_plan.verifyMax(m) + 1) |w| try warmVerifyRound(m, ids[0], w);
    } else if (scope == .all) try warmOwn(m, ids[0], .both);
    // The prefill path: a chunk past the window runs CED and its 256 rows fill 8 GEMM windows (an input of 8 binds as a
    // device array), a narrower chunk runs every layer over 2 windows; at the context they leave a decode step's rows
    // span two attention splits.
    dsv41_model.resetState(m);
    var wide: [256]u32 = undefined;
    for (&wide, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % m.cfg.vocab);
    const n = @min(wide.len, m.cfg.max_pos / 4);
    if (m.cfg.non_bos_mask.has_any and n > 1) {
        const bos = m.cfg.bos_token_id.?;
        const non_bos: u32 = @intFromBool(bos == 0);
        wide[0] = bos;
        wide[1] = non_bos;
        if (n > 2) {
            wide[n - 2] = non_bos;
            wide[n - 1] = bos;
        }
    }
    // Where prefill is the engine's, MLX runs no forward at all: with the engine's pipelines read from a manifest there
    // is nothing left to warm, and without one these chunks run on the engine and leave the state its other warms
    // start from.
    if (m.onEngine() and scope == .mlx) return;
    // The last is the held-back span a prompt's last forward runs (`prefill_plan.ssmSnapshotBackoff` + its last token).
    const bm64: usize = if (m.cfg.trunk_dec == null and n >= 64) 64 else 0;
    const wide_ws = [_]usize{ n, bm64, n / 6, @import("../prefill_plan.zig").SSM_SNAPSHOT_BACKOFF + 1 };
    {
        const armed = m.arm(.prefill);
        defer armed.end();
        for (wide_ws, 0..) |w, wi| {
            if (w == 0) continue;
            var dup = false;
            for (wide_ws[0..wi]) |prev| {
                if (prev == w) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const was = if (m.onEngine()) dsv41_model.ownBegin(m) else m.s;
            const chunk = blk: {
                defer if (m.onEngine()) dsv41_model.ownEnd(m, was);
                try warmBudget(m, w);
                break :blk try dsv41_model.extend(m, wide[0..w], .last);
            };
            try warmRun(chunk);
        }
    }
    if (!m.onEngine() and m.cfg.trunk_dec == null) {
        try @import("../fp8_int8_nax.zig").warmMlxKernels(m.s, .{ .dtype = m.act, .mxfp8_dense = true });
    }
    if (!m.onEngine()) {
        for ([_]usize{ 1, 6 }) |w| try warmRun(try dsv41_model.extend(m, ids[0..w], .last));
        if (m.dspark != null) try warmRound(m, ids[0], m.cfg.dspark.block + 1);
    }
    // The engine's kernels have one signature each, so the widths it ran above are not other pipelines here.
    if (m.onEngine() and scope == .all) {
        try warmOwnFills(m, ids[0]);
        try warmOwnBlocks(m, ids[0]);
        try warmOwnLong(m, ids[0]);
        try warmOwnCapture(m);
        try warmOwnImages(m);
        try warmOwnStream(m);
        try warmOwnSpPicks(m);
        try warmOwnLoopWindow(m, ids[0]);
        try warmOwnRows(m, ids[0]);
    }
}

fn runDryStage(m: *Model, stage: *plan_api.DryStage, ctx: anytype, comptime body: anytype) !void {
    const Wrap = struct { m: *Model, inner: @TypeOf(ctx) };
    _ = try stage.run(Wrap{ .m = m, .inner = ctx }, struct {
        fn run(w: Wrap) !void {
            defer dsv41_model.resetState(w.m);
            const gemm = try exl3.linear.GemmScope.begin();
            defer gemm.end();
            try body(w.inner);
        }
    }.run);
}

/// Dry PSO discovery for D97 static-bill loads (`m.plans != null`, `!tp.on()`, `!core.sealed`):
/// runs each engine-side warm stage with its own `plan.Driver` under `core.dry_makes = true` so
/// unrelated stages never re-run across each other's `plan.choose` arms, leaving zero dry tensors on `m`.
fn warmEngineDry(m: *Model, t1: u32) !void {
    if (m.plans) |p| try p.releaseAliasLease();
    try dsv41_plan.ensureSpecFixed(m);
    if (m.cfg.layers > 0) {
        const was = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, was);
        try mla_joined.warmDedupPipelines(m.gpa, m.s, m.cfg.head_dim, m.act);
        if (m.serves_rows and m.fused) {
            try mla_joined.warmSpanPipelines(m.gpa, m.s, .{
                .heads = m.cfg.heads,
                .head_dim = m.cfg.head_dim,
                .rope_dim = m.cfg.rope_dim,
                .o_groups = m.cfg.o_groups,
                .act = m.act,
                .sink_dt = mlx.mlx_array_dtype(m.layers[0].sink),
                .qat_on = m.qat_on,
                .attn_nax = m.attn_nax,
            });
        }
    }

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
        dsv41_model.resetState(m);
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

    const dry = plan_api.DryMakesGuard.begin();
    defer dry.end();

    var stage = plan_api.DryStage.init(m.gpa);
    defer stage.deinit();

    var wide: [256]u32 = undefined;
    for (&wide, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % m.cfg.vocab);
    const n = @min(wide.len, m.cfg.max_pos / 4);
    if (m.cfg.non_bos_mask.has_any and n > 1) {
        const bos = m.cfg.bos_token_id.?;
        const non_bos: u32 = @intFromBool(bos == 0);
        wide[0] = bos;
        wide[1] = non_bos;
        if (n > 2) {
            wide[n - 2] = non_bos;
            wide[n - 1] = bos;
        }
    }
    const bm64: usize = if (m.cfg.trunk_dec == null and n >= 64) 64 else 0;
    const wide_ws = [_]usize{ n, bm64, n / 6, @import("../prefill_plan.zig").SSM_SNAPSHOT_BACKOFF + 1 };

    const T1Ctx = struct { m: *Model, t1: u32 };
    const WideCtx = struct { m: *Model, t1: u32, wide: []const u32, wide_ws: [4]usize };

    try runDryStage(m, &stage, T1Ctx{ .m = m, .t1 = t1 }, struct {
        fn run(c: T1Ctx) !void {
            try warmOwn(c.m, c.t1, .both);
        }
    }.run);

    try runDryStage(m, &stage, WideCtx{ .m = m, .t1 = t1, .wide = &wide, .wide_ws = wide_ws }, struct {
        fn run(c: WideCtx) !void {
            {
                const armed = c.m.arm(.prefill);
                defer armed.end();
                for (c.wide_ws, 0..) |w, wi| {
                    if (w == 0) continue;
                    var dup = false;
                    for (c.wide_ws[0..wi]) |prev| {
                        if (prev == w) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    const was = dsv41_model.ownBegin(c.m);
                    const chunk = blk: {
                        defer dsv41_model.ownEnd(c.m, was);
                        try warmBudget(c.m, w);
                        break :blk try dsv41_model.extend(c.m, c.wide[0..w], .last);
                    };
                    try warmRun(chunk);
                }
            }
            try warmOwnFills(c.m, c.t1);
            try warmOwnLong(c.m, c.t1);
            try warmOwnCapture(c.m);
        }
    }.run);

    try runDryStage(m, &stage, T1Ctx{ .m = m, .t1 = t1 }, struct {
        fn run(c: T1Ctx) !void {
            try warmOwnBlocks(c.m, c.t1);
        }
    }.run);

    try runDryStage(m, &stage, m, struct {
        fn run(mdl: *Model) !void {
            try warmOwnImages(mdl);
        }
    }.run);

    try runDryStage(m, &stage, m, struct {
        fn run(mdl: *Model) !void {
            try warmOwnStream(mdl);
        }
    }.run);

    try runDryStage(m, &stage, m, struct {
        fn run(mdl: *Model) !void {
            try warmOwnSpPicks(mdl);
        }
    }.run);

    try runDryStage(m, &stage, T1Ctx{ .m = m, .t1 = t1 }, struct {
        fn run(c: T1Ctx) !void {
            try warmOwnLoopWindow(c.m, c.t1);
        }
    }.run);

    if (m.serves_rows) {
        try runDryStage(m, &stage, T1Ctx{ .m = m, .t1 = t1 }, struct {
            fn run(c: T1Ctx) !void {
                try warmOwnRowsPlain(c.m, c.t1, true);
            }
        }.run);
        if (try dsv41_plan.makeGroupPipelines(m, m.gpa)) return;
        try runDryStage(m, &stage, T1Ctx{ .m = m, .t1 = t1 }, struct {
            fn run(c: T1Ctx) !void {
                try warmOwnRowsOffPlan(c.m, c.t1, true);
            }
        }.run);
    }
}

/// A load that joins rows (`serves_rows`): one `.rows` forward at every width it joins. Past the verify widths those
/// take pipelines of their own row count, which only a DSpark round's warm reaches otherwise.
fn warmOwnRows(m: *Model, t1: u32) !void {
    if (!m.serves_rows) return;
    try warmOwnRowsPlain(m, t1, false);
    if (m.fused and m.cfg.layers > 0) {
        const was = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, was);
        try mla_joined.warmSpanPipelines(m.gpa, m.s, .{
            .heads = m.cfg.heads,
            .head_dim = m.cfg.head_dim,
            .rope_dim = m.cfg.rope_dim,
            .o_groups = m.cfg.o_groups,
            .act = m.act,
            .sink_dt = mlx.mlx_array_dtype(m.layers[0].sink),
            .qat_on = m.qat_on,
            .attn_nax = m.attn_nax,
        });
    }
    // A load whose plans hold its grouped DSpark ticks makes their pipelines from the plans' own probes, with no
    // forward.
    if (try dsv41_plan.makeGroupPipelines(m, m.gpa)) return;
    try warmOwnRowsOffPlan(m, t1, false);
}

fn warmOwnRowsPlain(m: *Model, t1: u32, dry: bool) !void {
    const most = m.servedJoinedRows();
    if (most == 0 or most > m.maxJoinedRows()) return error.Dsv41RowsWidth;
    const req_cap = @min(most, store_mod.max_joined_slots);
    const reqs = try m.gpa.alloc(Request, req_cap);
    defer m.gpa.free(reqs);
    @memset(reqs, .{});
    defer for (reqs) |*r| {
        if (dry) r.model = null;
        r.deinit();
    };
    const was = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, was);
    const ids = [1]u32{t1};
    for (reqs[0..req_cap]) |*r| {
        const scope = try dsv41_model.enterForward(m, r);
        defer scope.endForward();
        try warmBudget(m, 1);
        try warmRun(try dsv41_model.extend(m, &ids, .last));
    }
    var segs: [store_mod.max_joined_slots]Seg = undefined;
    var seqs: [store_mod.max_joined_slots]u64 = undefined;
    const ones: [store_mod.max_joined_slots]u64 = @splat(1);
    for (2..req_cap + 1) |n| {
        for ([_]bool{ false, true }) |nax| {
            if (nax and (n <= @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) or !m.dspark_exact or !exl3.kernels.gemmNaxOn())) continue;
            for (segs[0..n], seqs[0..n], reqs[0..n]) |*sg, *seq, *r| {
                sg.* = .{ .request = r, .ids = &ids };
                seq.* = r.position() + 1;
            }
            const push = m.pushRowsLmHeadNax(if (nax) true else null);
            defer push.end();
            const armed = m.arm(.rows);
            defer armed.end();
            dsv41_borrow.enterWarmGroupRowsMlx(ones[0..n], seqs[0..n], &m.cfg);
            try warmRun(try dsv41_forward.extendRows(m, segs[0..n]));
        }
    }
}

fn warmOwnRowsOffPlan(m: *Model, t1: u32, dry: bool) !void {
    const most = m.servedJoinedRows();
    if (m.dspark == null or most < 2) return;
    const req_cap = @min(most, store_mod.max_joined_slots);
    const reqs = try m.gpa.alloc(Request, req_cap);
    defer m.gpa.free(reqs);
    @memset(reqs, .{});
    defer for (reqs) |*r| {
        if (dry) r.model = null;
        r.deinit();
    };
    const was = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, was);
    const ids = [1]u32{t1};
    var segs: [store_mod.max_joined_slots]Seg = undefined;
    var seqs: [store_mod.max_joined_slots]u64 = undefined;
    for (reqs[0..req_cap], 0..) |*r, ri| {
        const scope = try dsv41_model.enterForward(m, r);
        defer scope.endForward();
        try warmBudget(m, 1);
        try warmRun(try dsv41_model.extend(m, &ids, .last));
        seqs[ri] = r.position() + 1;
    }
    // Off the plans, in the wide region: grouped DSpark `draftBatch` for every total draft width `2..most`,
    // multi-row joined verify across `17..most` when `most > req_cap`, plus `finishVerifyJoined`.
    const block_max: usize = m.cfg.dspark.block;
    var rptrs_buf: [store_mod.max_joined_slots]*Request = undefined;
    var t1s_buf: [store_mod.max_joined_slots]u32 = undefined;
    var widths_buf: [store_mod.max_joined_slots]u32 = undefined;
    var row_counts: [store_mod.max_joined_slots]u64 = undefined;
    var drafts_buf: [store_mod.max_joined_slots]Draft = undefined;
    var warmed_k: [9]bool = @splat(false);
    var total_b: usize = 2;
    while (total_b <= most) : (total_b = dsv41_plan.GroupTicks.nextCoveringTotal(total_b, most)) {
        const k: usize = @max(2, (total_b + block_max - 1) / @max(block_max, 1));
        if (k > req_cap) continue;
        if (k < warmed_k.len) warmed_k[k] = true;
        var rem = total_b;
        for (0..k) |i| {
            const slots_left = k - i;
            const w = @min(block_max, (rem + slots_left - 1) / slots_left);
            rptrs_buf[i] = &reqs[i];
            t1s_buf[i] = t1;
            widths_buf[i] = @intCast(w);
            row_counts[i] = w;
            rem -= w;
        }
        const armed = m.arm(.rows);
        defer armed.end();
        dsv41_borrow.enterWarmGroupRowsMlx(row_counts[0..k], seqs[0..k], &m.cfg);
        try dsv41_forward.draftBatch(m, rptrs_buf[0..k], t1s_buf[0..k], widths_buf[0..k], .conf, drafts_buf[0..k]);
        for (drafts_buf[0..k]) |*d| d.deinit();
    }
    // Batched Markov compiles one pipeline per active count M in 2..8; cover any M not hit above.
    for (2..@min(@as(usize, 8), req_cap) + 1) |k| {
        if (warmed_k[k]) continue;
        for (0..k) |i| {
            rptrs_buf[i] = &reqs[i];
            t1s_buf[i] = t1;
            widths_buf[i] = 1;
        }
        const armed = m.arm(.rows);
        defer armed.end();
        dsv41_borrow.enterWarmRowsMlx(seqs[0..k], &m.cfg);
        try dsv41_forward.draftBatch(m, rptrs_buf[0..k], t1s_buf[0..k], widths_buf[0..k], .conf, drafts_buf[0..k]);
        for (drafts_buf[0..k]) |*d| d.deinit();
    }
    if (most >= 4 and cfg_mod.ring_slack >= 2) {
        var rptrs: [2]*Request = .{ &reqs[0], &reqs[1] };
        const v_ids = [2]u32{ t1, t1 };
        try dsv41_forward.beginVerifyReq(m, &reqs[0], 2);
        errdefer dsv41_forward.dropVerifyReq(&reqs[0]);
        try dsv41_forward.beginVerifyReq(m, &reqs[1], 2);
        errdefer dsv41_forward.dropVerifyReq(&reqs[1]);
        const v_segs = [2]Seg{ .{ .request = &reqs[0], .ids = &v_ids }, .{ .request = &reqs[1], .ids = &v_ids } };
        const v_rows = [2]u64{ 2, 2 };
        const v_seqs = [2]u64{ reqs[0].position() + 2, reqs[1].position() + 2 };
        const armed = m.arm(.rows);
        defer armed.end();
        dsv41_borrow.enterWarmGroupRowsMlx(&v_rows, &v_seqs, &m.cfg);
        try warmRun(try dsv41_forward.extendRows(m, &v_segs));
        try dsv41_forward.finishVerifyJoined(m, &rptrs, &.{ 0, 1 });
    }
    // Warm off-plan multi-row joined forwards above `req_cap` so wide row-32/GEMM/sorted-MoE
    // pipelines compile during warm even on loads without cached narrow plans.
    const v_max = @min(block_max + 1, cfg_mod.ring_slack);
    if (most > req_cap and v_max >= 2) {
        var v_ids_full: [cfg_mod.ring_slack]u32 = @splat(t1);
        var accepteds: [store_mod.max_joined_slots]usize = @splat(0);
        var total_rows: usize = req_cap + 1;
        while (total_rows <= most) : (total_rows = dsv41_plan.GroupTicks.nextCoveringTotal(total_rows, most)) {
            const k: usize = @max(2, (total_rows + v_max - 1) / v_max);
            if (k > req_cap) continue;
            for ([_]bool{ false, true }) |nax| {
                if (nax and (!m.dspark_exact or !exl3.kernels.gemmNaxOn())) continue;
                var rem = total_rows;
                var opened: usize = 0;
                errdefer for (0..opened) |oi| dsv41_forward.dropVerifyReq(&reqs[oi]);
                for (0..k) |i| {
                    const slots_left = k - i;
                    const w = @min(v_max, (rem + slots_left - 1) / slots_left);
                    if (w > 1) try dsv41_forward.beginVerifyReq(m, &reqs[i], w);
                    opened = i + 1;
                    rptrs_buf[i] = &reqs[i];
                    segs[i] = .{ .request = &reqs[i], .ids = v_ids_full[0..w] };
                    row_counts[i] = w;
                    seqs[i] = reqs[i].position() + w;
                    accepteds[i] = if (!nax and reqs[i].position() + w <= m.cfg.max_pos) w - 1 else 0;
                    rem -= w;
                }
                const push = m.pushRowsLmHeadNax(if (nax) true else null);
                defer push.end();
                const armed = m.arm(.rows);
                defer armed.end();
                dsv41_borrow.enterWarmGroupRowsMlx(row_counts[0..k], seqs[0..k], &m.cfg);
                try warmRun(try dsv41_forward.extendRows(m, segs[0..k]));
                try dsv41_forward.finishVerifyJoined(m, rptrs_buf[0..k], accepteds[0..k]);
                opened = 0;
            }
        }
    }
}

/// The engine's pipelines of a restore point's copies, one per dtype the state's rows have. A layer's open pooling
/// group holds the position's remainder by its ratio, so no row where the ratio divides it: the point is taken where
/// the warm forwards left the state and one row on, and each open group holds a row at one of the two.
pub fn warmOwnCapture(m: *Model) !void {
    const slots = try m.gpa.alloc(Slot, dsv41_snapshot.slotCount(m));
    defer m.gpa.free(slots);
    @memset(slots, nil_slot);
    defer for (slots) |*sl| dsv41_snapshot.freeSlot(sl);
    try dsv41_snapshot.captureState(m, slots);
    {
        const was = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, was);
        try warmBudget(m, 1);
        try warmRun(try dsv41_model.extend(m, &.{0}, .last));
    }
    for (slots) |*sl| dsv41_snapshot.freeSlot(sl);
    @memset(slots, nil_slot);
    try dsv41_snapshot.captureState(m, slots);
}

/// The engine's kernels of a step over 131072 keys or more, a context the load cannot build: the one- and two-row
/// index scans on the matrix units (`RB=1,SPR=6` and `RB=2,SPR=3`), by lowering the key count they start at, and the
/// split top-k, launched on scores of its own (its pipelines take no row or key count).
fn warmOwnLong(m: *Model, t1: u32) !void {
    const was = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, was);
    const keys = m.index_nax_keys;
    m.index_nax_keys = 0;
    defer m.index_nax_keys = keys;
    try warmBudget(m, 1);
    try warmRun(try dsv41_model.extend(m, &.{t1}, .last));
    try warmBudget(m, 2);
    try warmRun(try dsv41_model.extend(m, &.{ t1, t1 }, .last));
    var sc = m.scope();
    defer sc.deinit();
    const k: usize = m.cfg.index_topk;
    if (k == 0) return;
    const picks = try kernels.topkIndicesSplit(&sc, try sc.zeros(&.{ 1, ci(kernels.topk_splits * k) }, .float32), k, kernels.topk_splits);
    try evalAll(&.{picks});
}

fn warmOwnFillAt(m: *Model, st: *store_mod.State, t1: u32, fill: usize) !void {
    st.n = fill;
    try warmBudget(m, 1);
    var d = try dsv41_forward.draftHeads(m, t1, .conf);
    d.deinit();
    // Keep the `window`-loop warm to full `dspark.block` + `short_drafts` to avoid multiplying cold-warm cost across
    // every clamped width: on release NAX (`attnDsparkNax`), both `B` and `nw` are runtime `meta` args and `warmRound`
    // already warms every solo draft width `1..dspark.block`.
    if (m.cfg.dspark.block > @import("../drafter_rows.zig").Policy.short_drafts) {
        var short = try dsv41_forward.draftMeasured(m, t1, .conf, @import("../drafter_rows.zig").Policy.short_drafts, null);
        short.deinit();
    }
    if (m.cfg.dspark.block > @import("../drafter_rows.zig").default_block) {
        var base = try dsv41_forward.draftMeasured(m, t1, .conf, @import("../drafter_rows.zig").default_block, null);
        base.deinit();
    }
}

/// The engine's draft at every fill of the stages' windows under a full one, over the rows the state already holds.
/// When `attnDsparkNax` is active (`m.attn_nax`, `m.fused`, BF16), `B` and `nw` are runtime `meta` args so `{1, 8}`
/// covers every distinct PSO; non-NAX falls back to the full `1..window` sweep.
fn warmOwnFills(m: *Model, t1: u32) !void {
    if (m.dspark == null) return;
    const st = try dsv41_model.ensureState(m);
    const full = st.n;
    defer st.n = full;
    const limit = @min(full, m.cfg.window);
    if (limit <= 1) return;
    const was = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, was);
    if (mla.dsparkNaxFits(&m.cfg, m.act, m.attn_nax, m.fused)) {
        const fills = [_]usize{ 1, @min(@as(usize, 8), limit - 1) };
        for (fills, 0..) |fill, fi| {
            if (fi > 0 and fill == fills[0]) continue;
            try warmOwnFillAt(m, st, t1, fill);
        }
        return;
    }
    for (1..limit) |fill| try warmOwnFillAt(m, st, t1, fill);
}

/// The kernels a lent layer's wide route makes and a forward over resident pools does not: a prefill that does not fit
/// the free memory lends decoder pools, and a lent layer reads through the union workspace, so its router is the plain
/// split launch (a resident layer's maps slots in the launch) and its gate and up planes are combined at the expert
/// width. Each pipeline is keyed by template values and dtypes, never by rows, so one row of zeros makes the request's:
/// no forward runs, no pool is lent and nothing is read.
pub fn warmLentRoutes(m: *Model) !void {
    const c = &m.cfg;
    const was = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, was);
    var sc = m.scope();
    defer sc.deinit();
    if (m.fused and mlx.streamIsGpu(sc.s) and c.experts <= 1024) {
        // A router launch is keyed by its pick count; layers of one count share it.
        var seen: u64 = 0;
        for (m.layers[0..c.layers]) |*ly| {
            if (ly.top_k >= 64 or seen & (@as(u64, 1) << @intCast(ly.top_k)) != 0) continue;
            seen |= @as(u64, 1) << @intCast(ly.top_k);
            const hc: c_int = @intCast(c.hc_mult);
            const logits = try sc.zeros(&.{ 1, ci(c.experts) }, .float32);
            const bias = try sc.zeros(&.{ 1, ci(c.experts) }, .float32);
            const z = try sc.zeros(&.{ 1, (2 + hc) * hc }, .float32);
            const eps = try kernels.hcEps(&sc, c.eps, c.hc_eps);
            const rs = try kernels.routeSplit(&sc, logits, bias, ly.top_k, c.norm_topk and ly.top_k > 1, c.route_scale, z, c.hc_mult, c.hc_iters, eps);
            try mlx.check(mlx.mlx_array_eval(rs.routes.idx));
        }
    }
    try exl3.rate_groups.warmCombine(m.s, ci(c.moe_inter));
}

/// The engine's decode kernels of the block indexer, which a request reaches only where its context holds more
/// candidate blocks than a query keeps (past 16k tokens on the release pack). The load runs them at a context it can
/// afford by keeping fewer blocks: the count is no kernel's template value, so the pipelines are the request's.
fn warmOwnBlocks(m: *Model, t1: u32) !void {
    const c = &m.cfg;
    if (c.cand_source < 0 or c.cand_block_size == 0) return;
    const kept = c.cand_blocks;
    // The fewest blocks that leave `candidateBlockIds` its arm.
    const few = c.index_topk / c.cand_block_size + 1;
    const rows = (@as(usize, few) + 2) * c.cand_block_size * m.ratio(@intCast(c.cand_source));
    if (few >= kept or rows == 0 or rows + cfg_mod.ring_slack * 40 > c.max_pos) return;
    c.cand_blocks = few;
    defer c.cand_blocks = kept;
    dsv41_model.resetState(m);
    const ctx = try m.gpa.alloc(u32, rows);
    defer m.gpa.free(ctx);
    for (ctx, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % c.vocab);
    // The context is a prefill chunk: the engine's where prefill is, as in a request.
    const was = if (m.onEngine()) dsv41_model.ownBegin(m) else m.s;
    const chunk = blk: {
        defer if (m.onEngine()) dsv41_model.ownEnd(m, was);
        try warmBudget(m, rows);
        break :blk try dsv41_model.extend(m, ctx, .last);
    };
    try warmRun(chunk);
    // Warm matrix gather `RB=1/2` PSOs (`dsv41_index_scores_{nax,smat}_gather`) even when `few * cand_block_size < index_nax_keys`
    // or for non-default `cand_block_size` / `W=f32`.
    if (m.index_nax and m.index_nax_keys > 0) {
        const saved_keys = m.index_nax_keys;
        m.index_nax_keys = 0;
        defer m.index_nax_keys = saved_keys;
        const own_was = if (m.onEngine()) dsv41_model.ownBegin(m) else m.s;
        defer if (m.onEngine()) dsv41_model.ownEnd(m, own_was);
        try warmBudget(m, 1);
        try warmRun(try dsv41_model.extend(m, &.{t1}, .last));
        try warmBudget(m, 2);
        try warmRun(try dsv41_model.extend(m, &.{ t1, t1 }, .last));
    }
    // The indexer's kernels are the same under either schedule of the routed chains.
    try warmOwn(m, t1, .queued);
}

/// The engine's kernels of a chunk whose index top-k streams over key tiles (`indexStream`), which a prompt reaches
/// only past `index_stream_tile` keys. The load runs one such chunk at a context it can afford, with the smallest tile
/// and, as `warmOwnBlocks`, fewer blocks kept: neither count is a kernel's template value.
fn warmOwnStream(m: *Model) !void {
    const c = &m.cfg;
    if (!m.onEngine()) return;
    const tile = mla.indexStreamTileMin(c, m.act);
    var r_min: usize = std.math.maxInt(usize);
    var r_max: usize = 0;
    for (m.layers, 0..) |*l, li| if (l.idx != null) {
        r_min = @min(r_min, m.ratio(li));
        r_max = @max(r_max, m.ratio(li));
    };
    if (r_max == 0) return;
    const kept = c.cand_blocks;
    const bs: usize = if (c.cand_source >= 0) c.cand_block_size else 0;
    const few = if (bs > 0) @min(kept, c.index_topk / c.cand_block_size + 1) else kept;
    // The last span's source scan holds past `1.5 * few * bs` keys, where the wide scan hands later layers block ids
    // and their masked wide gather runs.
    const block_rows = if (bs > 0) ((3 * @as(usize, few) * bs) / 2 + bs) * m.ratio(@intCast(c.cand_source)) + SPAN else 0;
    const rows = @min(c.max_pos, @max((2 * tile + 1) * r_max, block_rows));
    // No layer of this context holds a second tile of keys: nor does a prompt's.
    if (rows / r_min <= tile) return;
    c.cand_blocks = few;
    defer c.cand_blocks = kept;
    const served = m.index_stream_tile;
    m.index_stream_tile = tile;
    defer m.index_stream_tile = served;
    dsv41_model.resetState(m);
    const ctx = try m.gpa.alloc(u32, rows);
    defer m.gpa.free(ctx);
    for (ctx, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % c.vocab);
    const was = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, was);
    try warmBudget(m, rows);
    try warmRun(try dsv41_model.extend(m, ctx, .last));
}

/// The engine's strided i32 copy of the row-sharded index picks' join (`mla.spIndexSpans` turns the gathered
/// `[shard, span, n, k]` picks into `[L, k]` rows): a prompt reaches it from `mla.sp_index_auto_p0` (past any
/// context the load can build), so the transpose-and-reshape runs here once on picks of its own.
fn warmOwnSpPicks(m: *Model) !void {
    const k: usize = m.cfg.index_topk;
    if (k == 0 or !m.onEngine()) return;
    const was = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, was);
    var sc = m.scope();
    defer sc.deinit();
    const data = try m.gpa.alloc(i32, 8 * k);
    defer m.gpa.free(data);
    for (data, 0..) |*v, i| v.* = @intCast(i % k);
    const gathered = try sc.ints(data, &.{ 2, 2, 2, ci(k) });
    const rows = try sc.reshape(try sc.transpose(gathered, &.{ 1, 0, 2, 3 }), &.{ 8, ci(k) });
    // A tiled scan can start before every query sees k keys. Later spans skip this
    // broadcast, and a single-tile top-k can fold it into the selection kernel.
    const ids = try sc.ints(&.{ 0, 1, 0, 1 }, &.{ 2, 2 });
    const lens = try sc.ints(&.{ 1, 2 }, &.{ 2, 1 });
    const masked = try sc.where(try sc.lt(ids, lens), ids, try sc.i(-1));
    try evalAll(&.{ rows, masked });
}

/// Warms the opt-in `SUSHI_LOOP_RING_WINDOW > cfg.window` windowed-indexer (`indexStreamWindowed`
/// + non-streamed) and inherited-`topk` filter Metal pipelines (2D broadcasted `ge (i32,i32->bool)`
/// and `where {.flat = 0b100}` / `0b111`) when the configured `ring_window` exceeds the warm
/// context (`4096`/`8192` vs ~2k warm context), preventing late pipeline compiles after pool seal.
fn warmOwnLoopWindow(m: *Model, t1: u32) !void {
    const lp = m.loop orelse return;
    if (!m.onEngine() or lp.depth < 2 or lp.ring_window <= m.cfg.window) return;
    const c = &m.cfg;
    const saved_rw = lp.ring_window;
    defer lp.ring_window = saved_rw;

    // Temporarily lower `ring_window` just above `c.window` so `compressedPicks` enters the
    // windowed-indexer & inherited-`topk` paths (rather than skipping comp) and the short warm
    // context triggers both `p0 + Ls > ring_window` and `key_lo > 0`.
    const temp_rw: u32 = @intCast(c.window + 1);
    const tile = mla.indexStreamTileMin(c, m.act);
    const prefill_rows = @min(c.max_pos -| 4, @max(@as(usize, temp_rw) + 2, 2 * tile + 2));
    if (prefill_rows <= temp_rw) return;

    lp.ring_window = temp_rw;
    const saved_tile = m.index_stream_tile;
    defer m.index_stream_tile = saved_tile;
    const saved_nax_keys = m.index_nax_keys;
    defer m.index_nax_keys = saved_nax_keys;

    dsv41_model.resetState(m);
    defer dsv41_model.resetState(m);

    const ctx = try m.gpa.alloc(u32, prefill_rows);
    defer m.gpa.free(ctx);
    for (ctx, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % c.vocab);

    const was = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, was);

    // 1. Wide prefill chunk with smallest tile warms `indexStreamWindowed` (`Ls > 1`, `tail_nb > tile`)
    //    and multi-row inherited-`topk` filtering.
    {
        m.index_stream_tile = tile;
        const armed = m.arm(.prefill);
        defer armed.end();
        try warmBudget(m, prefill_rows);
        try warmRun(try dsv41_model.extend(m, ctx, .last));
    }

    // 2. Restore `index_stream_tile` and run `Ls = 1` (both scalar & NAX) and `Ls = 2` at
    //    `p0 = prefill_rows > temp_rw` (`key_lo > 0`) to warm non-streamed windowed `indexer`
    //    (`key_lo > 0` shift + 2D `row_lo_local` masking) and narrow inherited-`topk` filtering.
    m.index_stream_tile = saved_tile;
    {
        const armed = m.arm(.step);
        defer armed.end();
        try warmBudget(m, 1);
        try warmRun(try dsv41_model.extend(m, &.{t1}, .last));
        if (prefill_rows + 2 <= c.max_pos) {
            m.index_nax_keys = 0;
            try warmBudget(m, 1);
            try warmRun(try dsv41_model.extend(m, &.{t1}, .last));
            m.index_nax_keys = saved_nax_keys;
        }
    }
    if (prefill_rows + 4 <= c.max_pos) {
        const two = [2]u32{ t1, t1 };
        const armed = m.arm(.verify);
        defer armed.end();
        try warmBudget(m, 2);
        try warmRun(try dsv41_model.extend(m, &two, .last));
    }
}

/// Warms the sharded greedy-head PSOs (`dsv41_local_argmax_fast`, `dsv41_local_argmax_masked`,
/// and `dsv41_global_pick_u32`) before `core.seal()`: Static TP4 skips the greedy head during `.dry`,
/// and Adaptive TP4 dry-probes with `use_suppress == false`.
pub fn warmOwnGreedyHead(m: *Model) !void {
    if (!(m.vocabSharded() or m.adaptive_tp)) return;
    const was = if (m.onEngine()) dsv41_model.ownBegin(m) else m.s;
    defer if (m.onEngine()) dsv41_model.ownEnd(m, was);
    if (!mlx.streamIsGpu(m.s)) return;
    var sc = m.scope();
    defer sc.deinit();
    const logits = try sc.zeros(&.{ 1, 128 }, .float32);
    const mask = try sc.zeros(&.{128}, .uint8);
    const fast = try kernels.localMaxIdxMasked(&sc, logits, 0, null);
    const masked = try kernels.localMaxIdxMasked(&sc, logits, 0, mask);
    const pick = try kernels.globalPickU32Rows(&sc, fast, 1);
    var pick_buf: ?A = null;
    defer if (pick_buf) |b| {
        _ = mlx.mlx_array_free(b);
    };
    try @import("dsv41_store.zig").writeFixed(&pick_buf, pick, &.{4}, sc.s);
    try evalAll(&.{ fast, masked, pick, pick_buf.? });
}

/// Warms the sampled-draft Markov row PSOs (`dsv41_markov_row_only` and `dsv41_markov_row_masked`)
/// before `core.seal()`: `warmRound` drafts greedily via `markovStepWith` and never launches either
/// row-only kernel, so without this the first sampled speculative round compiles them late.
pub fn warmOwnMarkovRow(m: *Model) !void {
    const ds = &(m.dspark orelse return);
    if (!m.fused or ds.markov_head.ctx == null) return;
    const rank = if (m.cfg.dspark.rank > 0)
        m.cfg.dspark.rank
    else if (mlx.mlx_array_ndim(ds.markov_head) >= 2)
        sc_mod.dim(ds.markov_head, 1)
    else
        0;
    if (rank == 0) return;
    const was = if (m.onEngine()) dsv41_model.ownBegin(m) else m.s;
    defer if (m.onEngine()) dsv41_model.ownEnd(m, was);
    if (!mlx.streamIsGpu(m.s)) return;
    const head_dt = mlx.mlx_array_dtype(ds.markov_head);
    const embed_dt = if (m.vocabSharded() and ds.markov_embed.ctx != null)
        mlx.mlx_array_dtype(ds.markov_embed)
    else
        head_dt;
    const dts = [_]mlx.mlx_dtype{ head_dt, embed_dt };
    const n_dts: usize = if (embed_dt != head_dt) 2 else 1;
    const v: c_int = 256;
    const d: c_int = 32;
    const r: c_int = ci(rank);
    for (dts[0..n_dts]) |dt| {
        var sc = m.scope();
        defer sc.deinit();
        const logits = try sc.zeros(&.{ 1, v }, .float32);
        const head = try sc.zeros(&.{ v, r }, dt);
        const embed = try sc.zeros(&.{ v, r }, dt);
        const hout = try sc.zeros(&.{ 1, d }, m.act);
        const cw = try sc.zeros(&.{ 1, d + r }, .float32);
        const prev = try sc.ints(&.{0}, &.{1});
        const mask = try sc.zeros(&.{v}, .bool_);
        const only = try kernels.markovRow(&sc, logits, head, embed, prev, hout, cw, 0);
        const masked = try kernels.markovRowMasked(&sc, logits, head, embed, prev, hout, cw, 0, mask);
        try evalAll(&.{ only.row, only.conf, masked.row, masked.conf });
    }
}

/// The forwards a request runs on the engine of our own, whose pipelines are its own to compile: a one-row step and,
/// with DSpark, a draft and a verify of every block width.
fn warmOwn(m: *Model, t1: u32, schedules: enum { both, queued }) !void {
    const was = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, was);
    if (m.cfg.layers > 0 and !core.dryOn()) {
        try mla_joined.warmDedupPipelines(m.gpa, m.s, m.cfg.head_dim, m.act);
    }
    const queued = m.route_spec;
    defer m.route_spec = queued;
    // A pass that rebuilt too many layers stops queueing its routed chains and takes the waiting schedule's kernels.
    const arms = [_]bool{ queued, false };
    for (arms[0..if (schedules == .both) 2 else 1]) |spec| {
        m.route_spec = spec;
        for (0..2) |_| {
            try warmBudget(m, 1);
            try warmRun(try dsv41_model.extend(m, &.{t1}, .last));
        }
        // Without a drafter no verify warms the narrow widths a prompt's tail or a cached turn's last forward takes;
        // a short prompt's first forward also meets a state of no compressed row or one, which takes other kernels.
        if (m.dspark == null) {
            const tail: [exl3.kernels.DECODE_ROWS_MAX]u32 = @splat(t1);
            for (2..tail.len + 1) |w| {
                try warmBudget(m, w);
                try warmRun(try dsv41_model.extend(m, tail[0..w], .last));
            }
            for (0..2) |lead| for (2..tail.len + 1) |w| {
                dsv41_model.resetState(m);
                if (lead > 0) {
                    try warmBudget(m, lead);
                    try warmRun(try dsv41_model.extend(m, tail[0..lead], .last));
                }
                try warmBudget(m, w);
                try warmRun(try dsv41_model.extend(m, tail[0..w], .last));
            };
            dsv41_model.resetState(m);
        }
        if (m.dspark != null) for (1..cfg_mod.ring_slack + 1) |w| try warmRound(m, t1, w);
        if (m.lookup_spec and m.dspark == null) for (1..dsv41_plan.verifyMax(m) + 1) |w| try warmVerifyRound(m, t1, w);
        // A round whose rows fall on two sides of an attention split step launches them apart, on pipelines that carry
        // its row count: no context of the warm reaches a step, so the rounds are told to.
        if (m.dspark != null) {
            m.attn_apart = true;
            defer m.attn_apart = false;
            for (2..cfg_mod.ring_slack + 1) |w| try warmRound(m, t1, w);
        }
        if (m.lookup_spec and m.dspark == null) {
            m.attn_apart = true;
            defer m.attn_apart = false;
            for (2..dsv41_plan.verifyMax(m) + 1) |w| try warmVerifyRound(m, t1, w);
        }
    }
}

/// A verify of `w` rows all kept, as a head-less lookup round makes it: `warmRound` without the stage draft.
fn warmVerifyRound(m: *Model, t1: u32, w: usize) !void {
    try warmBudget(m, w);
    var round: [cfg_mod.ring_slack]u32 = @splat(t1);
    try warmRun(try dsv41_forward.verify(m, round[0..w]));
    try dsv41_forward.finishVerify(m, w - 1);
}

/// A DSpark draft from `t1` and a verify of `w` rows, all kept: the draft's, and past the block its last one again,
/// as a copy round's rows are whatever the context held.
fn warmRound(m: *Model, t1: u32, w: usize) !void {
    try warmBudget(m, w);
    const limit: ?u32 = if (w >= 2 and w <= m.cfg.dspark.block) @intCast(w - 1) else null;
    var d = try dsv41_forward.draftMeasured(m, t1, .conf, limit, null);
    defer d.deinit();
    if (w == 2) {
        var full = try dsv41_forward.draftMeasured(m, t1, .full, @min(@as(u32, 2), m.cfg.dspark.block), null);
        full.deinit();
    }
    var round: [cfg_mod.ring_slack]u32 = undefined;
    round[0] = t1;
    for (round[1..w], 0..) |*id, i| id.* = d.ids[@min(i, d.ids.len - 1)];
    try warmRun(try dsv41_forward.verify(m, round[0..w]));
    try dsv41_forward.finishVerify(m, w - 1);
}

/// The engine's pipelines of a forward that splices image rows (the splice, a routing bias read row by row, the
/// Engram write's row mask): every decode width, where a row kernel carries its row count, and a prefill width. A
/// load without the image bias takes no image and warms nothing.
pub fn warmOwnImages(m: *Model) !void {
    const c = &m.cfg;
    if (!m.onEngine() or c.image_token_id == 0) return;
    for (m.layers[0..c.layers]) |*ly| if (ly.gate_bias_vl.ctx == null) return;
    dsv41_model.resetState(m);
    defer dsv41_model.resetState(m);
    const was = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, was);
    var ids: [64]u32 = @splat(c.image_token_id);
    const wide = @min(ids.len, c.max_pos / 4);
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_zeros(&rows, &[_]c_int{ ci(wide), ci(c.dim) }, 2, m.act, m.s));
    for (1..exl3.kernels.DECODE_ROWS_MAX + 1) |w| {
        try warmBudget(m, w);
        try warmRun(try dsv41_model.extendVision(m, ids[0..w], .last, SPAN, .{ .rows = rows, .offset = 0 }));
    }
    // A chunk whose first rows are text: the splice picks between the two.
    ids[0] = if (c.non_bos_mask.has_any) c.bos_token_id.? else 0;
    try warmBudget(m, wide);
    try warmRun(try dsv41_model.extendVision(m, ids[0..wide], .last, SPAN, .{ .rows = rows, .offset = 0 }));
}

/// While the load's warm runs, the engine budget a request's forward of `rows` at the state's position has.
pub fn warmBudget(m: *const Model, rows: usize) !void {
    if (!m.onEngine()) return;
    const at = if (try dsv41_model.currentState(m)) |st| st.n else 0;
    dsv41_borrow.enterWarmMlx(rows, at + rows, &m.cfg, m.onEngine());
}

fn warmRun(logits: A) !void {
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_array_eval(logits));
}
