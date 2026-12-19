//! The static bill's plan on Hy4-Flash's tiny fixtures (docs/bill_redesign.md, stage 1): a forward's trace as the
//! recorder sees it at the engine's choke points.
const std = @import("std");
const testing = std.testing;
const mlx = @import("../mlx.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const contract = @import("../cooler_contract_test.zig");
const arch_forward = @import("../arch/handle.zig");
const hy4_contract = @import("hy4_contract.zig");
const hy4_held = @import("hy4_held.zig");
const spec_dispatch = @import("../arch/spec_dispatch.zig");
const fwd = @import("hy4_forward.zig");
const expectError = @import("../test_expect.zig").expectError;

fn bothProfiles() [2]hy4_held.Profile {
    return if (hy4_held.currentProfile() == .stq_openLight) .{ .stq_openLight, .bf16_openLight } else .{ .bf16_openLight, .stq_openLight };
}

/// A Hy4 load with every expert resident: the decode names no expert stream.
const Resident = struct {
    pub fn prepare(a: std.mem.Allocator, config: *@import("../model.zig").ModelConfig, dir: []const u8) !void {
        config.expert_streaming = false;
        config.expert_source_dir = try a.dupe(u8, dir);
    }
};

/// `Resident` with its context pinned, as `--ctx-size` or `ctx_size` in model-settings.json pins it.
fn Pinned(comptime ctx: u32) type {
    return struct {
        pub fn prepare(a: std.mem.Allocator, config: *@import("../model.zig").ModelConfig, dir: []const u8) !void {
            try Resident.prepare(a, config, dir);
            config.overrides.ctx = ctx;
        }
    };
}

/// `Resident` with DFly2 loaded where the fixture ships it, as a drafting request runs.
const Drafting = struct {
    pub fn prepare(a: std.mem.Allocator, config: *@import("../model.zig").ModelConfig, dir: []const u8) !void {
        try Resident.prepare(a, config, dir);
        config.stream_mtp_head = true;
    }
};

const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");

/// What the engine did for the GPU while a recording ran.
const Work = struct { dispatches: u64, submits: u64, pool_bytes: u64, asks: u64, pipelines: u64 };

/// Position `p` of `ids` decoded after a real prefill of the ones before it, recorded `how` into `rec` when given.
fn decodeAt(m: anytype, ids: []const u32, p: usize, how: ?core.How, rec: ?*plan.Recorder) !Work {
    m.reset();
    const pre = try m.forwardReadout(ids[0..p], .none);
    _ = mlx.mlx_array_free(pre);
    mlx.engine.close();
    const before = core.stats();
    const compiled = core.pipelines;
    if (rec) |r| try core.beginRecording(how.?, r);
    {
        // A dry decode leaves the model's state over stores with no bytes.
        defer if (how != null and how.? == .dry) m.reset();
        defer if (rec != null) core.endRecording() catch {};
        const lg = try m.forwardReadout(ids[p .. p + 1], .last);
        try mlx.check(mlx.mlx_array_eval(lg));
        _ = mlx.mlx_array_free(lg);
    }
    const after = core.stats();
    return .{ .dispatches = after.dispatches - before.dispatches, .submits = after.submits - before.submits, .pool_bytes = after.pool_bytes -| before.pool_bytes, .asks = after.asks - before.asks, .pipelines = core.pipelines - compiled };
}

/// A forward of `ids` recorded dry into `rec`.
fn dryForward(m: anytype, ids: []const u32, rec: *plan.Recorder) !void {
    var driver: plan.Driver = .{ .gpa = testing.allocator };
    defer driver.deinit();
    try core.beginRecording(.{ .dry = .{ .driver = &driver } }, rec);
    defer core.endRecording() catch {};
    const lg = try m.forwardReadout(ids, if (ids.len == 1) .last else .all);
    _ = mlx.mlx_array_free(lg);
}

/// A request at `p` reserved for `reach`, whose verify block of four rows was rolled back to one kept row.
const RolledBack = struct {
    ids: []const u32,
    p: usize,
    reach: usize,
    fn go(self: @This(), m: anytype) !void {
        try (Prefill{ .ids = self.ids, .p = self.p, .reach = self.reach, .hidden = false }).go(m);
        var mark = try m.mark();
        defer m.dropMark(&mark);
        _ = mlx.mlx_array_free(try m.forwardReadout(self.ids[self.p .. self.p + 4], .all));
        try m.rollbackTo(&mark, self.ids[self.p .. self.p + 1]);
        mlx.engine.close();
    }
};

/// The probes of one phase, each recorded dry under zeros and under the ramp: the two must be one trace.
const Phase = struct {
    traces: std.ArrayList(plan_trace.Trace) = .empty,

    fn deinit(p: *Phase) void {
        for (p.traces.items) |*t| t.deinit();
        p.traces.deinit(testing.allocator);
    }

    /// `run` recorded dry after `setup` runs for real, once under each fill; the trace kept.
    fn probe(p: *Phase, m: anytype, _: anytype, setup: anytype, run: anytype) !void {
        const a = testing.allocator;
        var scratch = std.heap.ArenaAllocator.init(a);
        defer scratch.deinit();
        const sa = scratch.allocator();
        var recs: [2]plan.Recorder = undefined;
        var made: usize = 0;
        defer for (recs[0..made]) |*r| r.deinit();
        for ([_]core.Fill{ .zeros, .ramp }) |fill| {
            try setup.go(m);
            recs[made] = plan.Recorder.begin(if (made == 0) a else sa);
            made += 1;
            var driver: plan.Driver = .{ .gpa = sa };
            defer driver.deinit();
            try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = fill } }, &recs[made - 1]);
            defer m.reset();
            defer core.endRecording() catch {};
            try run.go(m);
        }
        try testing.expectEqual(@as(?plan_trace.Difference, null), plan_trace.firstDifference(recs[0].view(), recs[1].view()));
        // Every survivor went into its owner: nothing the forward asked for outlives it.
        const trace = recs[0].end() catch |e| {
            const at = recs[0].escape.?;
            std.log.err("hy4 plan: an ask of {d} B outlives the forward (ordinal {d})", .{ recs[0].asks.items[at].bytes, at });
            return e;
        };
        try p.traces.append(a, trace);
    }

    /// Each probe sizes cleanly via `plan.region.need`.
    fn quiet(p: *const Phase) !void {
        var scratch = std.heap.ArenaAllocator.init(testing.allocator);
        defer scratch.deinit();
        for (p.traces.items) |*t| {
            _ = scratch.reset(.retain_capacity);
            const n = try plan.region.need(scratch.allocator(), t, plan.region.default_alignment);
            try testing.expect(n.scratch > 0);
        }
    }
};

/// The state a probe starts from, as a served request leaves it: the prompt to `p` prefilled with the drafter's
/// handover kept, the state reserved for the request's `reach` and, before a verify block, the round's mark.
const Prefill = struct {
    ids: []const u32,
    p: usize,
    reach: usize,
    hidden: bool,
    mark: ?*?@import("hy4_kv.zig").Mark = null,
    fn go(self: @This(), m: anytype) !void {
        if (self.mark) |mk| if (mk.*) |*held| {
            m.dropMark(held);
            mk.* = null;
        };
        m.reset();
        m.keep_hidden = self.hidden;
        try m.reserveFor(self.reach);
        const pre = try m.forwardReadout(self.ids[0..self.p], .none);
        _ = mlx.mlx_array_free(pre);
        mlx.engine.close();
        if (self.mark) |mk| mk.* = try m.mark();
    }
};

const Rows = struct {
    ids: []const u32,
    p: usize,
    w: usize,
    fn go(self: @This(), m: anytype) !void {
        const lg = try m.forwardReadout(self.ids[self.p .. self.p + self.w], if (self.w == 1) .last else .all);
        try mlx.check(mlx.mlx_array_eval(lg));
        _ = mlx.mlx_array_free(lg);
    }
};

/// A prefill chunk of `w` rows at `p`, its last row read out.
const Chunk = struct {
    ids: []const u32,
    p: usize,
    w: usize,
    fn go(self: @This(), m: anytype) !void {
        const lg = try m.forwardReadout(self.ids[self.p .. self.p + self.w], .last);
        try mlx.check(mlx.mlx_array_eval(lg));
        _ = mlx.mlx_array_free(lg);
    }
};

const Draft = struct {
    drafter: *const @import("hy4_dfly.zig").Drafter,
    t1: u32,
    fn go(self: @This(), m: anytype) !void {
        var d = try self.drafter.draft(m, self.t1);
        d.deinit();
    }
};

/// The gate's probes on the fixture `env` names, its DFly2 loaded when `drafts`: null when it is absent, else whether the
/// load drafts (its draft phase ran).
fn quietOn(prof: hy4_held.Profile) !bool {
    const a = testing.allocator;
    const held = try hy4_held.acquire(prof);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const turn = hy4_contract.openTurn(held.ld.h, &held.ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&held.ld.config);
    const st = &held.ld.xfm.arch_state.hy4flash;
    const m = st.model.?;
    const keep_was = m.keep_hidden;
    defer {
        m.reset();
        m.keep_hidden = keep_was;
    }
    try m.probeWide();
    // About the tiny's group of 4 (a decode at 3, 15 closes one), its window of 8 and its selection threshold of 16,
    // and its prompt's end.
    const positions = [_]usize{ 1, 3, 4, 8, 15, 16, 20, 36 };
    const hidden = st.drafter != null;
    const reach = ids.len;
    var decode: Phase = .{};
    defer decode.deinit();
    for (positions) |p| try decode.probe(m, .{ .site = 1, .key = 1 }, Prefill{ .ids = ids, .p = p, .reach = reach, .hidden = hidden }, Rows{ .ids = ids, .p = p, .w = 1 });
    try decode.quiet();
    // Boundary block widths across starts before/across/past the window and threshold.
    for ([_]usize{ 2, 3, 4, 6, 8 }) |w| {
        var verify: Phase = .{};
        defer verify.deinit();
        var mark: ?@import("hy4_kv.zig").Mark = null;
        defer if (mark) |*mk| m.dropMark(mk);
        for ([_]usize{ 1, 7, 16, 21 }) |p| try verify.probe(m, .{ .site = 2, .key = w }, Prefill{ .ids = ids, .p = p, .reach = reach, .hidden = hidden, .mark = &mark }, Rows{ .ids = ids, .p = p, .w = w });
        try verify.quiet();
    }
    if (st.drafter) |*d| {
        var draft: Phase = .{};
        defer draft.deinit();
        for ([_]usize{ 4, 17 }) |p| try draft.probe(m, .{ .site = 3 }, Prefill{ .ids = ids, .p = p, .reach = reach, .hidden = true }, Draft{ .drafter = d, .t1 = ids[p] });
        try draft.quiet();
    }
    const width = 12;
    try (Prefill{ .ids = ids, .p = width, .reach = reach, .hidden = hidden }).go(m);
    var prefill: Phase = .{};
    defer prefill.deinit();
    for ([_]usize{ 1, 8, 20 }) |p| try prefill.probe(m, .{ .site = 4, .key = width }, Prefill{ .ids = ids, .p = p, .reach = reach, .hidden = hidden }, Chunk{ .ids = ids, .p = p, .w = width });
    return st.drafter != null;
}

const hy4_plan = @import("hy4_plan.zig");

fn resetGroupCache(c: *@import("../expert_stream/cache.zig").GroupCache) void {
    @memset(c.expert_to_slot, -1);
    @memset(c.slot_to_expert, std.math.maxInt(u16));
    @memset(c.ages, 0);
    @memset(c.ready, false);
    @memset(c.swap_starved, 0);
    c.tick = 0;
}

fn resetExpertCaches(engine: *@import("../expert_stream.zig").Engine) void {
    engine.drainPendingReaders();
    for (engine.layers) |*layer| {
        resetGroupCache(&layer.cache);
        if (layer.grouped) |gl| for (gl.caches[0..gl.caches_made]) |*c| resetGroupCache(c);
    }
}

/// The logits of a one-row forward at `p` after a real prefill of the rows before it, on the arena when `planned`, else
/// on the pool; the pool's asks and the executions it took.
fn oneRow(m: anytype, ids: []const u32, p: usize, planned: bool, out: []f32) !struct { asks: u64, executions: u64, barriers: u64 } {
    const saved = m.plans;
    if (!planned) m.plans = null;
    defer m.plans = saved;
    m.reset();
    if (m.experts) |e| if (e.cache_bias > 0) resetExpertCaches(e);
    try m.reserveFor(ids.len);
    if (p > 0) _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..p], .none));
    mlx.engine.close();
    const before = core.stats();
    const lg = try hy4_plan.run(m, ids[p .. p + 1], null, .last);
    defer _ = mlx.mlx_array_free(lg);
    try mlx.check(mlx.mlx_array_eval(lg));
    @memcpy(out, (mlx.mlx_array_data_float32(lg) orelse return error.TestNoLogits)[0..out.len]);
    const after = core.stats();
    return .{ .asks = after.asks - before.asks, .executions = after.executions - before.executions, .barriers = after.barriers - before.barriers };
}

/// At each of `positions` (strictly increasing), advancing incrementally from 0 on both pool and arena with the
/// exact same prefill chunks so KV/SSM and expert-cache states match bit-for-bit at every `p`: each one-row forward
/// on the arena gives the pool's bytes in one execution and asks the pool for nothing, poison and canaries on.
fn arenaMatchesPool(a: std.mem.Allocator, m: anytype, ids: []const u32, positions: []const usize) !void {
    try testing.expect(m.plans != null);
    const saved = m.plans;
    defer m.plans = saved;
    const vocab: usize = @intCast(m.config.vocab);
    const pool_all = try a.alloc(f32, positions.len * vocab);
    defer a.free(pool_all);
    const got = try a.alloc(f32, vocab);
    defer a.free(got);
    core.arena_check.byte = 0xFF;
    defer core.arena_check.byte = null;
    const hits = core.arena_check.hits;

    // Pass 1: pool reference at each position in `positions`.
    m.plans = null;
    m.reset();
    if (m.experts) |e| resetExpertCaches(e);
    try m.reserveFor(ids.len);
    var cur: usize = 0;
    for (positions, 0..) |p, i| {
        if (p > cur) _ = mlx.mlx_array_free(try m.forwardReadout(ids[cur..p], .none));
        mlx.engine.close();
        const before = core.stats();
        const lg = try hy4_plan.run(m, ids[p .. p + 1], null, .last);
        defer _ = mlx.mlx_array_free(lg);
        try mlx.check(mlx.mlx_array_eval(lg));
        @memcpy(pool_all[i * vocab ..][0..vocab], (mlx.mlx_array_data_float32(lg) orelse return error.TestNoLogits)[0..vocab]);
        try testing.expectEqual(@as(u64, 0), core.stats().executions - before.executions);
        cur = p + 1;
    }

    // Pass 2: planned narrow arena at each position in `positions`, bit-for-bit against Pass 1.
    m.plans = saved;
    m.reset();
    if (m.experts) |e| resetExpertCaches(e);
    try m.reserveFor(ids.len);
    cur = 0;
    for (positions, 0..) |p, i| {
        if (p > cur) {
            m.plans = null;
            _ = mlx.mlx_array_free(try m.forwardReadout(ids[cur..p], .none));
            m.plans = saved;
        }
        mlx.engine.close();
        const before = core.stats();
        const lg = try hy4_plan.run(m, ids[p .. p + 1], null, .last);
        defer _ = mlx.mlx_array_free(lg);
        try mlx.check(mlx.mlx_array_eval(lg));
        @memcpy(got, (mlx.mlx_array_data_float32(lg) orelse return error.TestNoLogits)[0..vocab]);
        const after = core.stats();
        try testing.expectEqual(@as(u64, 1), after.executions - before.executions);
        try testing.expectEqual(@as(u64, 0), after.asks - before.asks);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(pool_all[i * vocab ..][0..vocab]), std.mem.sliceAsBytes(got));
        cur = p + 1;
    }
    try testing.expectEqual(hits, core.arena_check.hits);
}

/// A forward of `t` rows of `ids` from position `p`, read out by its last row, after a real prefill of the rows before
/// it: in the region the load measured when `planned`, else on the pool.
fn wideRows(m: anytype, ids: []const u32, p: usize, t: usize, planned: bool, out: []f32) !struct { asks: u64, wide: u64, executions: u64 } {
    const saved = m.plans;
    if (!planned) m.plans = null;
    defer m.plans = saved;
    m.reset();
    try m.reserveFor(p + t);
    if (p > 0) _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..p], .none));
    mlx.engine.close();
    const before = core.stats();
    const lg = try hy4_plan.run(m, ids[p .. p + t], null, .last);
    defer _ = mlx.mlx_array_free(lg);
    try mlx.check(mlx.mlx_array_eval(lg));
    @memcpy(out, (mlx.mlx_array_data_float32(lg) orelse return error.TestNoLogits)[0..out.len]);
    const after = core.stats();
    return .{ .asks = after.asks - before.asks, .wide = after.wide_executions - before.wide_executions, .executions = after.executions - before.executions };
}

/// `n` token ids of the tiny's vocabulary, none of them its image id.
fn spreadIds(a: std.mem.Allocator, c: *const @import("hy4_config.zig").Config, n: usize) ![]u32 {
    const ids = try a.alloc(u32, n);
    for (ids, 0..) |*id, i| {
        id.* = @intCast((i * 7919 + 3) % c.vocab);
        if (c.image_id != 0 and id.* == c.image_id) id.* = (id.* + 1) % c.vocab;
    }
    return ids;
}

/// A verify block of `rows` rows at `p` after a real prefill of the rows before it, every row read out and the handover
/// kept for the drafter, on the arena when `planned`, else on the pool: its logits' and its handover's bytes appended to
/// `out`, the pool's asks and the executions it took.
fn oneBlock(a: std.mem.Allocator, m: anytype, ids: []const u32, p: usize, rows: usize, planned: bool, out: *std.ArrayList(u8)) !struct { asks: u64, executions: u64 } {
    const saved = m.plans;
    if (!planned) m.plans = null;
    defer m.plans = saved;
    const keep_was = m.keep_hidden;
    defer m.keep_hidden = keep_was;
    m.reset();
    try m.reserveFor(ids.len);
    m.keep_hidden = false;
    if (p > 0) _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..p], .none));
    m.keep_hidden = true;
    mlx.engine.close();
    const before = core.stats();
    const lg = try hy4_plan.run(m, ids[p .. p + rows], null, .all);
    defer _ = mlx.mlx_array_free(lg);
    try appendHost(a, lg, out);
    const h = m.req().last_hidden orelse return error.TestNoHandover;
    try appendHost(a, h, out);
    const after = core.stats();
    return .{ .asks = after.asks - before.asks, .executions = after.executions - before.executions };
}

/// A streamed load of the contract's whose cache holds `bytes` of experts.
fn StreamedCache(comptime bytes: u64) type {
    return struct {
        pub fn prepare(a: std.mem.Allocator, config: *@import("../model.zig").ModelConfig, dir: []const u8) !void {
            try hy4_contract.prepare(a, config, dir);
            config.expert_cache_bytes = bytes;
        }
    };
}

/// `StreamedCache` with `--expert-cache-bias` at its most: a decode-width route favours the experts the cache holds.
fn BiasedCache(comptime bytes: u64) type {
    return struct {
        pub fn prepare(a: std.mem.Allocator, config: *@import("../model.zig").ModelConfig, dir: []const u8) !void {
            try StreamedCache(bytes).prepare(a, config, dir);
            config.overrides.expert_cache_bias = .{ .preset = .max };
        }
    };
}

/// `arr`'s bytes appended to `out`.
fn appendHost(a: std.mem.Allocator, arr: mlx.mlx_array, out: *std.ArrayList(u8)) !void {
    try mlx.check(mlx.mlx_array_eval(arr));
    const n = mlx.mlx_array_size(arr);
    try out.appendSlice(a, switch (mlx.mlx_array_dtype(arr)) {
        .uint32 => std.mem.sliceAsBytes((mlx.mlx_array_data_uint32(arr) orelse return error.HostRead)[0..n]),
        .bfloat16 => std.mem.sliceAsBytes((mlx.mlx_array_data_bfloat16(arr) orelse return error.HostRead)[0..n]),
        .float32 => std.mem.sliceAsBytes((mlx.mlx_array_data_float32(arr) orelse return error.HostRead)[0..n]),
        else => return error.TestStateDtype,
    });
}

/// The request's state as its next forward reads it, appended to `out`: every layer's blocks whole, its stores' held
/// rows (`hy4_contract.stateRead`), and the drafter's handover.
fn appendState(a: std.mem.Allocator, m: anytype, out: *std.ArrayList(u8)) !void {
    var arrays = try @import("hy4_contract.zig").stateRead(a, m, m.req());
    defer {
        for (arrays.items) |x| _ = mlx.mlx_array_free(x);
        arrays.deinit(a);
    }
    for (arrays.items) |arr| try appendHost(a, arr, out);
    if (m.req().last_hidden) |h| try appendHost(a, h, out);
}

/// A DFly2 round at `p` as `hy4_drafter` runs it, after a real prefill of the rows before it: the mark, a verify block
/// of `rows` rows, the state rolled back to the mark and its first `keep` rows run again; on the arena when `planned`,
/// else on the pool. The verify's logits and the state the round leaves appended to `out`; the executions, and the asks
/// of a closed pool the mark and the rollback made.
fn oneRound(a: std.mem.Allocator, m: anytype, ids: []const u32, p: usize, rows: usize, keep: usize, planned: bool, out: *std.ArrayList(u8)) !struct { executions: u64, mark_asks: u64, back_asks: u64 } {
    const saved = m.plans;
    if (!planned) m.plans = null;
    defer m.plans = saved;
    m.reset();
    try m.reserveFor(ids.len);
    if (p > 0) _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..p], .none));
    mlx.engine.close();
    const s0 = core.stats();
    var mk = try m.mark();
    defer m.dropMark(&mk);
    const s1 = core.stats();
    const lg = try hy4_plan.run(m, ids[p .. p + rows], null, .all);
    defer _ = mlx.mlx_array_free(lg);
    const s2 = core.stats();
    try m.rollbackTo(&mk, ids[p .. p + keep]);
    mlx.engine.close();
    const s3 = core.stats();
    try appendHost(a, lg, out);
    try appendState(a, m, out);
    return .{ .executions = s3.executions - s0.executions, .mark_asks = s1.closed_asks - s0.closed_asks, .back_asks = s3.closed_asks - s2.closed_asks };
}

/// A served DFly2 request of `n` tokens after `prompt`, every round drafted and verifying `rows` rows, on the arena
/// when `planned`, else on the pool: its tokens and the state it leaves appended to `out`. Each round's executions are
/// checked against what it ran: its draft, its verify and its verdict's draw; a round that kept fewer rows than it
/// verified keeps them in place (`Model.keepRows`), running no replay.
fn servedRounds(a: std.mem.Allocator, ld: *contract.Load, prompt: []const u32, n: u32, rows: u8, planned: bool, out: *std.ArrayList(u8)) !void {
    const m = ld.xfm.arch_state.hy4flash.model.?;
    const saved = m.plans;
    if (!planned) m.plans = null;
    defer m.plans = saved;
    var tok = @import("../text/tokenizer.zig").Tokenizer.initEmpty(a);
    defer tok.deinit();
    try ld.xfm.resetCache();
    var gen = try @import("../prefill_job.zig").initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, ld.xfm, &tok, prompt, n, .{ .temperature = 0.0 }, &.{}, .{ .drafter_enabled = true });
    defer gen.deinit(a);
    gen.drafter_diag = .{ .rows = rows };
    var rounds: u64 = 0;
    while (true) {
        const hist = gen.drafter_stats.rows_hist;
        const plain = gen.drafter_stats.plain;
        const before = core.stats();
        const r = (try spec_dispatch.nextDrafterRound(&gen, a)) orelse break;
        defer a.free(r.tokens);
        const ran = core.stats().executions - before.executions;
        try out.appendSlice(a, std.mem.sliceAsBytes(r.tokens));
        // A plain step (the generator's pending token) is decode's, not a round's.
        if (gen.drafter_stats.plain != plain) continue;
        const verified = for (gen.drafter_stats.rows_hist, hist, 0..) |now, was, w| {
            if (now != was) break w;
        } else return error.TestNoRound;
        rounds += 1;
        // Rows forced past one draft every round, whatever the room left cuts the verify to: the draft, the verify and
        // its verdict's draw (D24).
        const want: u64 = 3;
        errdefer std.debug.print("[hy4-plan] a served round of {d} rows kept {d}: {d} executions\n", .{ verified, r.accepted_tokens + 1, ran });
        try testing.expectEqual(if (planned) want else 0, ran);
    }
    try testing.expect(rounds > 0);
    try appendState(a, m, out);
}

/// Every width a prefill takes at every distinct `wideClass` depth the layers turn at (deepest representative per class,
/// plus endpoints 0 and `reach - t`), none asking more than the region of `p`.
fn expectSweep(a: std.mem.Allocator, m: anytype, p: *hy4_plan.Plans) !void {
    const chunk = p.region_rows;
    const widths = [_]usize{ 2, 5, 9, 17, 31, 32, 33, 255, chunk - 1, chunk };
    for (widths) |t| {
        if (t > chunk) continue;
        const depths = [_]usize{ 0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 64, p.reach / 2, p.reach -| t };
        var seen: [depths.len]u64 = undefined;
        var n_seen: usize = 0;
        var i = depths.len;
        while (i > 0) {
            i -= 1;
            const n = depths[i];
            if (n + t > p.reach) continue;
            const cls = m.wideClass(@intCast(n), @intCast(t), @as(@TypeOf(m.*).Readout, .last));
            const is_end = n == 0 or n == p.reach -| t;
            const dup = for (seen[0..n_seen]) |s| {
                if (s == cls) break true;
            } else false;
            if (dup and !is_end) continue;
            if (!dup) {
                seen[n_seen] = cls;
                n_seen += 1;
            }
            try expectInRegion(a, m, p, t, n, is_end or n == 16);
        }
    }
}

/// A wide forward of `t` rows after `n`, read out by its last row (and by none at boundary depths), asks no more than
/// the region of `p`.
fn expectInRegion(a: std.mem.Allocator, m: anytype, p: *hy4_plan.Plans, t: usize, n: usize, check_none: bool) !void {
    if (n + t > p.reach) return;
    var scratch = std.heap.ArenaAllocator.init(a);
    defer scratch.deinit();
    const Readout = @TypeOf(m.*).Readout;
    const readouts: []const Readout = if (check_none) &.{ .none, .last } else &.{.last};
    for (readouts) |readout| {
        _ = scratch.reset(.retain_capacity);
        const sa = scratch.allocator();
        var passes = try hy4_plan.recordChecked(m, sa, .{ .rows = t, .readout = readout, .keep_hidden = m.keep_hidden, .kv = p.kv, .n = n, .phase = .wide }, p.reach);
        defer passes.deinit();
        for (passes.traces) |*tr| {
            const need = try plan.region.needWithGuard(sa, tr, p.alignment, p.guard);
            errdefer std.debug.print("a forward of {d} rows at {d} ({t}) asks scratch {d} B, host {d} B; the region of {d}-row chunks holds {d} B, host {d} B\n", .{ t, n, readout, need.scratch, need.host, p.region_rows, p.region.scratch, p.region.host });
            try testing.expect(need.scratch <= p.region.scratch and need.host <= p.region.host);
        }
    }
}

const hy4_sched_mod = @import("hy4_sched.zig");
const hy4_model_mod = @import("hy4_model.zig");
const kv_cache_mod = @import("../kv_cache.zig");
const handle_mod = @import("../model_handle.zig");

/// One request's logits at `pos` through the one-row root, from a state prefilled with `ids[0..pos]`.
fn soloLogits(m: *hy4_model_mod.Model, a: std.mem.Allocator, ids: []const u32, pos: usize) ![]u8 {
    var req = try hy4_model_mod.Request.init(a, 0);
    defer req.deinit();
    const lent = m.lend(&req);
    defer lent.end();
    try m.reserveFor(pos + 1);
    if (pos > 0) _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..pos], .none));
    const lg = try hy4_plan.run(m, ids[pos .. pos + 1], null, .last);
    defer _ = mlx.mlx_array_free(lg);
    const vocab: usize = @intCast(m.config.vocab);
    const out = try a.alloc(u8, vocab * 4);
    @memcpy(out, std.mem.sliceAsBytes((mlx.mlx_array_data_float32(lg) orelse return error.TestNoLogits)[0..vocab]));
    return out;
}

// ============================================================================
// Group 0: Dry test (no Cooler load)
// ============================================================================

test "hy4 plan: a process-wide cache that misses while a forward records dry refuses the fill by name and keeps nothing" {
    hy4_held.releaseHeld();
    try mlx.requireGpu();
    const exl3 = @import("sushi_exl3");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = mlx.engine.enter(mlx.engine.stream());
    defer scope.end();
    const v: c_int = 917_331;
    {
        var rec = plan.Recorder.begin(testing.allocator);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = testing.allocator };
        defer driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
        defer core.endRecording() catch {};
        try expectError(error.CacheFillDry, exl3.side_cache.int(1, v));
        try expectError(error.CacheFillDry, exl3.linear.gemmInputs(3, 917, 5));
    }
    // A real forward after it fills the cache for real: the dry miss left no entry behind.
    const got = try exl3.side_cache.int(1, v);
    var x: c_int = 0;
    try mlx.check(mlx.mlx_array_item_int32(&x, got));
    try testing.expectEqual(v, x);
    _ = try exl3.linear.gemmInputs(3, 917, 5);
}

// ============================================================================
// Group 1: bf16_openLight
// ============================================================================

test "hy4 plan: a served request on the pool yields each forward's real trace, every ask the pool counts with its bytes and its death (HY4_BF16_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.bf16_openLight);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    // The pool's traces: the load's one-row forwards off the arena for this request.
    const m = ld.xfm.arch_state.hy4flash.model.?;
    const plans = m.plans;
    m.plans = null;
    defer m.plans = plans;
    var recs: arch_forward.Recordings = .{ .gpa = a };
    defer recs.deinit();
    {
        arch_forward.recordings = &recs;
        defer arch_forward.recordings = null;
        // Off its plans past the seal, the load's request runs on the pool by design.
        const wide = core.widePhase();
        defer wide.end();
        var got = try contract.greedy(ld, ids[0..20], 4);
        got.deinit(a);
    }
    // The prefill and the decodes, each an execution of its own.
    try testing.expect(recs.list.items.len >= 3);
    for (recs.list.items) |one| {
        var n: u64 = 0;
        var bytes: u64 = 0;
        var died: u64 = 0;
        for (one.recorder.asks.items) |as| {
            n += 1;
            bytes += as.bytes;
            died += @intFromBool(as.death != plan_trace.none);
        }
        try testing.expect(one.pool_asks > 0);
        try testing.expectEqual(one.pool_asks, n);
        try testing.expectEqual(one.pool_ask_bytes, bytes);
        // Most of a forward's asks are its scratch, dead before it ends; the rest outlive it as state or logits.
        try testing.expect(died * 2 > n);
    }
}

test "hy4 rows: a load that joins rows records joined cap 2..8 even without a drafter (HY4_BF16_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.bf16_openLight);
    const m = held.ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const base = m.plans.?;
    const p = try hy4_plan.record(m, a, base.reach, null, base.kv, null, 8);
    defer p.deinit(a);
    try testing.expectEqual(@as(usize, 8), p.joined);
}

test "hy4 plan: a forward at another KV width than the load planned, or one that splices an image's rows, runs in wide region with no miss; an image request's decode past its image runs narrow (HY4_BF16_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.bf16_openLight);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const vocab: usize = m.config.vocab;
    const got = try a.alloc(f32, 2 * vocab);
    defer a.free(got);
    // A request that names BF16 KV.
    const kv_was = m.req().kv;
    m.req().kv = .{ .scheme = .off, .bits = 16, .group_size = 64 };
    defer m.req().kv = kv_was;
    const bf16 = try oneRow(m, ids, 9, true, got[0..vocab]);
    try testing.expectEqual(@as(u64, 0), bf16.executions);
    m.req().kv = kv_was;
    // An image of two rows, both spliced already: the decode after it is the text forward.
    const dim: usize = m.config.dim;
    const zeros = try a.alloc(f32, 2 * dim);
    defer a.free(zeros);
    @memset(zeros, 0);
    const rows = mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{ 2, @intCast(dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(rows);
    m.reset();
    try m.reserveFor(ids.len);
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..9], .none));
    const before = core.stats().executions;
    const past = try hy4_plan.run(m, ids[9..10], .{ .rows = rows, .offset = 2 }, .last);
    _ = mlx.mlx_array_free(past);
    try testing.expectEqual(before + 1, core.stats().executions);
    // An image id with rows still behind it splices them: in wide region.
    const image_id = [_]u32{m.config.image_id};
    const spliced = try hy4_plan.run(m, &image_id, .{ .rows = rows, .offset = 0 }, .last);
    _ = mlx.mlx_array_free(spliced);
    try testing.expectEqual(before + 1, core.stats().executions);
}

test "hy4 plan: a forward that splices an image's rows moves the request's splice offset past them, so a decode that samples the image token is the text forward and runs on the arena (HY4_BF16_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.bf16_openLight);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer {
        m.bound = null;
        m.own_lent = false;
        m.reset();
    }
    const dim: usize = m.config.dim;
    const zeros = try a.alloc(f32, 2 * dim);
    defer a.free(zeros);
    @memset(zeros, 0);
    const rows = mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{ 2, @intCast(dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(rows);
    var ctx = ld.xfm.defaultCtx();
    ctx.vision_embeddings = rows;
    ctx.vision_splice_offset = 0;
    ld.xfm.bindOwnRows(32);
    // The image ends in the prompt's last forward, as when it sits in the final span.
    var prompt: [10]i32 = undefined;
    for (&prompt, ids[0..10]) |*d, v| d.* = @intCast(v);
    prompt[7] = @intCast(m.config.image_id);
    prompt[8] = @intCast(m.config.image_id);
    const prompt_arr = mlx.mlx_array_new_data(&prompt, &[_]c_int{ 1, 10 }, 2, .int32);
    defer _ = mlx.mlx_array_free(prompt_arr);
    _ = mlx.mlx_array_free(try ld.xfm.forwardWith(&ctx, prompt_arr));
    try testing.expectEqual(@as(usize, 2), ctx.vision_splice_offset);
    // A sampled image token past the image's rows: no splice, the planned text forward.
    const before = core.stats().executions;
    const token = [_]i32{@intCast(m.config.image_id)};
    const token_arr = mlx.mlx_array_new_data(&token, &[_]c_int{ 1, 1 }, 2, .int32);
    defer _ = mlx.mlx_array_free(token_arr);
    _ = mlx.mlx_array_free(try ld.xfm.forwardWith(&ctx, token_arr));
    try testing.expectEqual(before + 1, core.stats().executions);
}

test "hy4 plan: prefill ubench honours kv context and rolls back between iterations (HY4_BF16_TINY)" {
    try mlx.requireGpu();
    const held = try hy4_held.acquire(.bf16_openLight);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const kv: usize = 24;
    const rows: usize = 8;
    const res = try @import("../model_load/warmup.zig").runPrefillUbench(testing.allocator, ld.xfm, null, .{
        .n = 2,
        .rows = rows,
        .kv = kv,
        .quiet = true,
    });
    try testing.expectEqual(@as(usize, 3), res.iterations);
    try testing.expectEqual(kv, res.last_start_pos);
    try testing.expectEqual(kv + rows, res.last_end_pos);
}

// ============================================================================
// Group 2: Dual bf16_openLight + stq_openLight (ordered to minimize switches)
// ============================================================================

test "hy4 plan: dry decode, verify at every block width, draft and a prefill chunk, from a served request's state, keep nothing past the forward, read back nothing unclassified, give one trace under both fills, and plan each narrow phase as one shape (HY4_BF16_TINY, HY4_STQ_TINY)" {
    try mlx.requireGpu();
    var ran = false;
    for (bothProfiles()) |prof| {
        const drafted = quietOn(prof) catch |e| switch (e) {
            error.SkipZigTest => continue,
            else => return e,
        };
        ran = true;
        if (prof == .stq_openLight) try testing.expectEqual(true, drafted);
    }
    if (!ran) return error.SkipZigTest;
}

test "hy4 plan: a resident load plans its one-row forwards, and each runs on the arena with the bytes of the pool and no ask of it, poison and canaries on (HY4_BF16_TINY, HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var ran = false;
    for (bothProfiles()) |prof| {
        const held = hy4_held.acquire(prof) catch |e| switch (e) {
            error.SkipZigTest => continue,
            else => return e,
        };
        ran = true;
        const ids = try hy4_contract.prompt(a, held.dir);
        defer a.free(ids);
        const ld = held.ld;
        const turn = hy4_contract.openTurn(ld.h, &ld.config);
        defer turn.end();
        defer @import("../arch/sched.zig").endRequest(&ld.config);
        const m = ld.xfm.arch_state.hy4flash.model.?;
        defer m.reset();
        // About the tiny's group of 4, window of 8 and threshold of 16, and its prompt's end.
        try arenaMatchesPool(a, m, ids, &.{ 0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 20, 23, 30, ids.len - 1 });
    }
    if (!ran) return error.SkipZigTest;
}

test "hy4 plan: a prefill chunk of every width from past a verify block to the load's chunk runs in the region its load measured, at the state's start and past the threshold, with the bytes of the pool and no ask of it; an ask past the region is refused by name (HY4_BF16_TINY, HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var ran = false;
    for (bothProfiles()) |prof| {
        const held = hy4_held.acquire(prof) catch |e| switch (e) {
            error.SkipZigTest => continue,
            else => return e,
        };
        ran = true;
        const ld = held.ld;
        const turn = hy4_contract.openTurn(ld.h, &ld.config);
        defer turn.end();
        defer @import("../arch/sched.zig").endRequest(&ld.config);
        const m = ld.xfm.arch_state.hy4flash.model.?;
        defer m.reset();
        const p = m.plans.?;
        const chunk = p.region_rows;
        try testing.expectEqual(@import("../prefill_plan.zig").widestPrefillWidth(&ld.xfm.config), chunk);
        try testing.expect(p.region.scratch > 0);
        const ids = try spreadIds(a, &m.config, chunk + 20);
        defer a.free(ids);
        const vocab: usize = m.config.vocab;
        const got = try a.alloc(f32, 2 * vocab);
        defer a.free(got);
        core.arena_check.byte = 0xFF;
        defer core.arena_check.byte = null;
        const verify_rows: usize = @intCast(@import("hy4_forward.zig").verify_rows_max);
        // Past the tiny's threshold of 16; the final span's width; a chunk of a few spans; the load's chunk.
        for ([_]usize{ 0, 20 }) |at| for ([_]usize{ verify_rows + 1, @import("../prefill_plan.zig").final_span_rows, 100, chunk }) |t| {
            if (t > chunk) continue;
            errdefer std.debug.print("{t}: a forward of {d} rows at {d}\n", .{ prof, t, at });
            const pool = try wideRows(m, ids, at, t, false, got[0..vocab]);
            const region = try wideRows(m, ids, at, t, true, got[vocab..]);
            try testing.expectEqual(@as(u64, 0), pool.wide);
            try testing.expectEqual(@as(u64, 1), region.wide);
            try testing.expectEqual(@as(u64, 0), region.executions);
            try testing.expectEqual(@as(u64, 0), region.asks);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got[0..vocab]), std.mem.sliceAsBytes(got[vocab..]));
        };
        core.arena_check.byte = null;
        // An arena whose scratch holds less than the region: the chunk's forward is refused by name, its state reset.
        const held_layout = core.arenaLayout().?;
        defer {
            core.arenaRelease() catch {};
            core.arenaFor(held_layout) catch {};
        }
        try core.arenaRelease();
        var small = held_layout;
        small.g = 1 << 20;
        try core.arenaFor(small);
        m.reset();
        try m.reserveFor(chunk);
        try expectError(error.WideFull, hy4_plan.run(m, ids[0..chunk], null, .last));
        var said: [512]u8 = undefined;
        try testing.expect(std.mem.indexOf(u8, mlx.takeError(&said) orelse "", "WideFull: a wide execution's scratch reached") != null);
        try testing.expectEqual(@as(usize, 0), m.req().pos);
        try testing.expectEqual(@as(u64, 1 << 20), core.refused_wide.?.room);
    }
    if (!ran) return error.SkipZigTest;
}

test "hy4 plan: a prefill forward a row short of the load's chunk, its last attention span short, asks no more than the region its load measured, at the state's start and at its deepest, and runs in it (HY4_BF16_TINY, HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var ran = false;
    for (bothProfiles()) |prof| {
        const held = hy4_held.acquire(prof) catch |e| switch (e) {
            error.SkipZigTest => continue,
            else => return e,
        };
        ran = true;
        const ld = held.ld;
        const turn = hy4_contract.openTurn(ld.h, &ld.config);
        defer turn.end();
        defer @import("../arch/sched.zig").endRequest(&ld.config);
        const m = ld.xfm.arch_state.hy4flash.model.?;
        defer m.reset();
        const p = m.plans.?;
        const rows = p.region_rows - 1;
        try testing.expect(rows % @as(usize, @intCast(@import("hy4_model.zig").gathered_span)) != 0);
        for ([_]usize{ 0, p.reach - rows }) |n| {
            errdefer std.debug.print("{t}: a forward of {d} rows at {d} against the region of {d}-row chunks ({d} B, host {d} B)\n", .{ prof, rows, n, p.region_rows, p.region.scratch, p.region.host });
            var passes = try hy4_plan.recordChecked(m, a, .{ .rows = rows, .readout = .last, .keep_hidden = m.keep_hidden, .kv = p.kv, .n = n, .phase = .wide }, p.reach);
            defer passes.deinit();
            for (passes.traces) |*t| {
                const need = try plan.region.needWithGuard(a, t, p.alignment, p.guard);
                errdefer std.debug.print("{t}: asks {d} B, host {d} B\n", .{ prof, need.scratch, need.host });
                try testing.expect(need.scratch <= p.region.scratch);
                try testing.expect(need.host <= p.region.host);
            }
        }
        const ids = try spreadIds(a, &m.config, rows);
        defer a.free(ids);
        m.reset();
        try m.reserveFor(rows);
        const lg = try hy4_plan.run(m, ids, null, .last);
        defer _ = mlx.mlx_array_free(lg);
        try mlx.check(mlx.mlx_array_eval(lg));
    }
    if (!ran) return error.SkipZigTest;
}

test "hy4 plan: a prefill forward of any width at any depth the layers turn at asks no more than the region its load measured (HY4_BF16_TINY, HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var ran = false;
    for (bothProfiles()) |prof| {
        const held = hy4_held.acquire(prof) catch |e| switch (e) {
            error.SkipZigTest => continue,
            else => return e,
        };
        ran = true;
        const ld = held.ld;
        const turn = hy4_contract.openTurn(ld.h, &ld.config);
        defer turn.end();
        defer @import("../arch/sched.zig").endRequest(&ld.config);
        const m = ld.xfm.arch_state.hy4flash.model.?;
        defer m.reset();
        const p = m.plans.?;
        try expectSweep(a, m, p);
    }
    if (!ran) return error.SkipZigTest;
}

// ============================================================================
// Group 3: stq_openLight
// ============================================================================

test "hy4 plan: a dry decode asks what the real decode asks, ask for ask, death for death and level for level, and runs no GPU work (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_openLight);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    try m.probeWide();
    // Position 20 opens a group: the decode makes state that outlives it.
    const p = 20;
    _ = try decodeAt(m, ids, p, null, null);
    var real = plan.Recorder.begin(a);
    defer real.deinit();
    const real_work = try decodeAt(m, ids, p, .real, &real);
    var dry = plan.Recorder.begin(a);
    defer dry.deinit();
    var driver: plan.Driver = .{ .gpa = a };
    defer driver.deinit();
    const dry_work = try decodeAt(m, ids, p, .{ .dry = .{ .driver = &driver } }, &dry);
    try testing.expect(real_work.dispatches > 0 and real_work.asks > 100);
    const asked: u64 = real.asks.items.len;
    try testing.expectEqual(real_work.asks, asked);
    try testing.expectEqual(@as(?plan_trace.Difference, null), plan_trace.firstDifference(real.view(), dry.view()));
    try testing.expectEqual(Work{ .dispatches = 0, .submits = 0, .pool_bytes = 0, .asks = 0, .pipelines = 0 }, dry_work);
}

test "hy4 plan: a dry state of n rows, made without the forwards that reach it, records the decode and the verify block a prefill to n leaves to record (HY4_BF16_TINY, HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_openLight);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer {
        m.reset();
        m.keep_hidden = held.keep_hidden;
    }
    try m.probeWide();
    // About the tiny's group of 4, window of 8 and threshold of 16; with a drafter's handover kept and without.
    for ([_]bool{ false, true }) |hidden| for ([_]usize{ 1, 3, 8, 9, 17, 20, 30 }) |n| for ([_]usize{ 1, 4 }) |w| {
        var walked = plan.Recorder.begin(a);
        defer walked.deinit();
        var made = plan.Recorder.begin(a);
        defer made.deinit();
        try (Prefill{ .ids = ids, .p = n, .reach = ids.len, .hidden = hidden }).go(m);
        try dryForward(m, ids[n .. n + w], &walked);
        m.reset();
        {
            var own = plan.Recorder.begin(a);
            defer own.deinit();
            var driver: plan.Driver = .{ .gpa = a };
            defer driver.deinit();
            try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &own);
            defer core.endRecording() catch {};
            try m.dryState(n, ids.len);
        }
        try dryForward(m, ids[n .. n + w], &made);
        m.reset();
        try testing.expectEqual(@as(?plan_trace.Difference, null), plan_trace.firstDifference(walked.view(), made.view()));
    };
}

test "hy4 plan: a request's state is reserved at its own reach: a smaller reach after a larger one sizes each store to its bill, and a rollback inside the request keeps the reservation, so the verify after it keeps nothing (HY4_BF16_TINY, HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const row_store = @import("../row_store.zig");
    const held = try hy4_held.acquire(.stq_openLight);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer {
        m.reset();
        m.keep_hidden = held.keep_hidden;
    }
    try m.probeWide();
    const g = m.config.indexer.group;
    const div = @import("hy4_kv.zig").rows_grow_div;
    // A request that reached 200 rows, then the next turn, in place, reaching 24: its stores are the bill's for 24.
    try (Prefill{ .ids = ids, .p = 10, .reach = 200, .hidden = false }).go(m);
    try m.reserveFor(24);
    for (m.req().state[0..m.config.layers], m.layers[0..m.config.layers]) |*st, l| if (l.indexer != null) {
        try testing.expectEqual(row_store.capBound(24, div), st.rows.?.cap);
        if (st.pooled) |*p| try testing.expectEqual(row_store.capBound(24 / g, div), p.cap);
    };
    // A verify block rolled back inside a request reserved past it keeps the reservation: the next grows nothing.
    try (Prefill{ .ids = ids, .p = 10, .reach = 200, .hidden = false }).go(m);
    var caps: [64]usize = @splat(0);
    for (m.req().state[0..m.config.layers], caps[0..m.config.layers]) |*st, *c| c.* = if (st.rows) |r| r.cap else 0;
    const back: RolledBack = .{ .ids = ids, .p = 10, .reach = 200 };
    try back.go(m);
    for (m.req().state[0..m.config.layers], caps[0..m.config.layers]) |*st, c| try testing.expectEqual(c, if (st.rows) |r| r.cap else 0);
    var verify: Phase = .{};
    defer verify.deinit();
    try verify.probe(m, .{ .site = 2, .key = 4 }, back, Rows{ .ids = ids, .p = 11, .w = 4 });
}

test "hy4 plan: a prefill chunk asks the same region whatever blocks of the vocabulary its ids fall in, a prompt of a few as one spread over all (HY4_STQ_TINY, HY4_BF16_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_openLight);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const p = m.plans.?;
    const chunk = p.region_rows;
    const spread = try spreadIds(a, &m.config, chunk);
    defer a.free(spread);
    // The warm's prompt: a few hundred distinct ids, all in the vocabulary's first blocks.
    const few = try a.alloc(u32, chunk);
    defer a.free(few);
    for (few, 0..) |*id, i| {
        id.* = @intCast(1 + i % 300);
        if (m.config.image_id != 0 and id.* == m.config.image_id) id.* += 1;
    }
    const got = try a.alloc(f32, m.config.vocab);
    defer a.free(got);
    _ = try wideRows(m, spread, 0, chunk, true, got);
    const spread_high = core.stats().wide_last_high;
    _ = try wideRows(m, few, 0, chunk, true, got);
    const few_high = core.stats().wide_last_high;
    errdefer std.debug.print("HY4_STQ_TINY: a {d}-row chunk tops its region at {d} B with ids spread over the vocabulary, {d} B with ids in its first blocks; the load measured {d} B\n", .{ chunk, spread_high, few_high, p.region.scratch });
    try testing.expectEqual(spread_high, few_high);
    try testing.expect(few_high <= p.region.scratch);
}

test "hy4 plan: a one-row forward on the arena orders its dispatches with the pool's barriers but a few, its bytes reused off work the GPU could run side by side (HY4_BF16_TINY, HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_openLight);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const vocab: usize = @intCast(m.config.vocab);
    const got = try a.alloc(f32, 2 * vocab);
    defer a.free(got);
    for ([_]usize{ 0, 1, 4, 8, 9, 16, 17, 30, ids.len - 1 }) |p| {
        const pool = try oneRow(m, ids, p, false, got[0..vocab]);
        const arena = try oneRow(m, ids, p, true, got[vocab..]);
        errdefer std.debug.print("[hy4-plan] HY4_STQ_TINY at {d}: {d} barriers on the arena, {d} on the pool\n", .{ p, arena.barriers, pool.barriers });
        try testing.expect(arena.barriers <= pool.barriers + 4);
    }
}

test "hy4 plan: a load that drafts plans its verify blocks of 2 to 8 rows, and each runs on the arena with the bytes of the pool, its logits and its handover, and no ask of it (HY4_BF16_TINY, HY4_STQ_TINY, where they ship DFly2)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_openLight);
    if (!@import("hy4_load.zig").shipsHead(std.Io.Threaded.global_single_threaded.io(), a, held.dir)) return error.SkipZigTest;
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    try testing.expect(ld.xfm.arch_state.hy4flash.drafter != null);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer {
        m.reset();
        m.keep_hidden = held.keep_hidden;
    }
    core.arena_check.byte = 0xFF;
    defer core.arena_check.byte = null;
    const hits = core.arena_check.hits;
    var pool: std.ArrayList(u8) = .empty;
    defer pool.deinit(a);
    var arena: std.ArrayList(u8) = .empty;
    defer arena.deinit(a);
    for ([_]usize{ 2, 3, 4, 6, 8 }) |rows| for ([_]usize{ 0, 4, 8, 15, 20, ids.len - rows }) |p| {
        pool.clearRetainingCapacity();
        arena.clearRetainingCapacity();
        const on_pool = try oneBlock(a, m, ids, p, rows, false, &pool);
        const on_arena = try oneBlock(a, m, ids, p, rows, true, &arena);
        errdefer std.debug.print("[hy4-plan] HY4_STQ_TINY: a block of {d} rows at {d}\n", .{ rows, p });
        try testing.expectEqual(@as(u64, 0), on_pool.executions);
        try testing.expectEqual(@as(u64, 1), on_arena.executions);
        try testing.expectEqual(@as(u64, 0), on_arena.asks);
        try testing.expectEqualSlices(u8, pool.items, arena.items);
    };
    try testing.expectEqual(hits, core.arena_check.hits);
}

test "hy4 plan: a load that drafts plans DFly2's draft, and at every depth the prompt holds it runs on the arena with the bytes of the pool, its drafts and their confidence, and no ask of it (HY4_BF16_TINY, HY4_STQ_TINY, where they ship DFly2)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_openLight);
    if (!@import("hy4_load.zig").shipsHead(std.Io.Threaded.global_single_threaded.io(), a, held.dir)) return error.SkipZigTest;
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const d = &ld.xfm.arch_state.hy4flash.drafter.?;
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer {
        m.reset();
        m.keep_hidden = held.keep_hidden;
    }
    const saved = m.plans;
    defer m.plans = saved;
    core.arena_check.byte = 0xFF;
    defer core.arena_check.byte = null;
    const hits = core.arena_check.hits;
    const t: usize = m.config.dfly.draft + 1;
    m.reset();
    try m.reserveFor(ids.len);
    m.keep_hidden = true;
    for (1..ids.len - t + 1) |n| {
        _ = mlx.mlx_array_free(try m.forwardReadout(ids[n - 1 .. n], .none));
        m.plans = null;
        var pool = try hy4_plan.runDraft(m, d, ids[n]);
        defer pool.deinit();
        m.plans = saved;
        mlx.engine.close();
        const before = core.stats();
        var arena = try hy4_plan.runDraft(m, d, ids[n]);
        defer arena.deinit();
        const after = core.stats();
        errdefer std.debug.print("[hy4-plan] HY4_STQ_TINY: a draft at {d}\n", .{n});
        try testing.expectEqual(@as(u64, 1), after.executions - before.executions);
        try testing.expectEqual(@as(u64, 0), after.asks - before.asks);
        try testing.expectEqualSlices(u32, pool.ids, arena.ids);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(pool.conf), std.mem.sliceAsBytes(arena.conf));
    }
    try testing.expectEqual(hits, core.arena_check.hits);
}

test "hy4 plan: a DFly2 round's mark and replay ask nothing of a closed pool: at depths across the window, the selection threshold and the latent width, every kept count leaves the pool's logits and state, its verify and replay one execution each (HY4_BF16_TINY, HY4_STQ_TINY, where they ship DFly2)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_openLight);
    if (!@import("hy4_load.zig").shipsHead(std.Io.Threaded.global_single_threaded.io(), a, held.dir)) return error.SkipZigTest;
    const ld = held.ld;
    const turn = @import("../arch/handle.zig").turnFor(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    try testing.expect(ld.xfm.arch_state.hy4flash.drafter != null);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer {
        m.reset();
        m.keep_hidden = held.keep_hidden;
    }
    const ids = try a.alloc(u32, 144);
    defer a.free(ids);
    for (ids, 0..) |*d, i| d.* = @intCast((i * 7919) % @as(usize, @intCast(m.config.vocab)));
    try core.closePool(.census);
    defer core.closePool(.open) catch {};
    core.arena_check.byte = 0xFF;
    defer core.arena_check.byte = null;
    const hits = core.arena_check.hits;
    var pool: std.ArrayList(u8) = .empty;
    defer pool.deinit(a);
    var arena: std.ArrayList(u8) = .empty;
    defer arena.deinit(a);
    const rows: usize = @intCast(@import("hy4_forward.zig").verify_rows_max);
    for ([_]usize{ 1, 4, 7, 15, 16, 127 }) |p| for ([_]usize{ 1, 4, rows - 1 }) |keep| {
        pool.clearRetainingCapacity();
        arena.clearRetainingCapacity();
        const on_pool = try oneRound(a, m, ids, p, rows, keep, false, &pool);
        const on_arena = try oneRound(a, m, ids, p, rows, keep, true, &arena);
        errdefer std.debug.print("[hy4-plan] HY4_STQ_TINY: a round at {d} keeping {d} of {d}: {d} executions, the mark asked {d}, the rollback {d}\n", .{ p, keep, rows, on_arena.executions, on_arena.mark_asks, on_arena.back_asks });
        try testing.expectEqual(@as(u64, 0), on_pool.executions);
        try testing.expectEqual(@as(u64, 2), on_arena.executions);
        try testing.expectEqual(@as(u64, 0), on_arena.mark_asks);
        try testing.expectEqual(@as(u64, 0), on_arena.back_asks);
        try testing.expectEqualSlices(u8, pool.items, arena.items);
    };
    try testing.expectEqual(hits, core.arena_check.hits);
}

test "hy4 plan: served DFly2 rounds give the pool's tokens and state, each round's draft and verify an execution on the arena and a rejected round's rows kept without a replay, from prompts before the window and the threshold and across the latent width (HY4_BF16_TINY, HY4_STQ_TINY, where they ship DFly2)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_openLight);
    if (!@import("hy4_load.zig").shipsHead(std.Io.Threaded.global_single_threaded.io(), a, held.dir)) return error.SkipZigTest;
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer {
        m.reset();
        m.keep_hidden = held.keep_hidden;
    }
    const ids = try a.alloc(u32, 112);
    defer a.free(ids);
    for (ids, 0..) |*d, i| d.* = @intCast((i * 7919) % @as(usize, @intCast(m.config.vocab)));
    core.arena_check.byte = 0xFF;
    defer core.arena_check.byte = null;
    const hits = core.arena_check.hits;
    var pool: std.ArrayList(u8) = .empty;
    defer pool.deinit(a);
    var arena: std.ArrayList(u8) = .empty;
    defer arena.deinit(a);
    for ([_]struct { prompt: usize, n: u32, rows: u8 }{ .{ .prompt = 5, .n = 16, .rows = 8 }, .{ .prompt = 112, .n = 16, .rows = 5 } }) |req| {
        pool.clearRetainingCapacity();
        arena.clearRetainingCapacity();
        try servedRounds(a, ld, ids[0..req.prompt], req.n, req.rows, false, &pool);
        try servedRounds(a, ld, ids[0..req.prompt], req.n, req.rows, true, &arena);
        errdefer std.debug.print("[hy4-plan] HY4_STQ_TINY: a request of {d} tokens after {d}, rounds of {d} rows, is not the pool's\n", .{ req.n, req.prompt, req.rows });
        try testing.expectEqualSlices(u8, pool.items, arena.items);
    }
    try testing.expectEqual(hits, core.arena_check.hits);
}

test "hy4 plan: a round that reads out more rows than the logits blocks hold is refused by name on a planned load, and a block of them is not (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_openLight);
    if (!@import("hy4_load.zig").shipsHead(std.Io.Threaded.global_single_threaded.io(), a, held.dir)) return error.SkipZigTest;
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer {
        m.reset();
        m.keep_hidden = held.keep_hidden;
    }
    const block: usize = @intCast(fwd.verify_rows_max);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    _ = try oneBlock(a, m, ids, 0, block, true, &out);
    out.clearRetainingCapacity();
    try expectError(error.Hy4ReadoutPastBlock, oneBlock(a, m, ids, 0, block + 1, true, &out));
    // Off its plans the pool serves the wider round.
    _ = try oneBlock(a, m, ids, 0, block + 1, false, &out);
}

test "hy4 plan: the wide region of a load's chosen chunk is cached and nonzero (HY4_BF16_TINY, HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const held = try hy4_held.acquire(.stq_openLight);
    const p = held.ld.xfm.arch_state.hy4flash.model.?.plans.?;
    try testing.expect(p.wide_cache.count() > 0);
    try testing.expect(p.region_rows > 0);
    try testing.expect(p.region.scratch > 0);
}

test "hy4 plan: a load-width prefill chunk in the deep zone read out by a readout its load recorded no class for, its hidden last row, runs in the region its load measured (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_openLight);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const p = m.plans.?;
    const chunk = p.region_rows;
    const ids = try spreadIds(a, &m.config, 2 * chunk);
    defer a.free(ids);
    m.reset();
    try m.reserveFor(2 * chunk);
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..chunk], .none));
    mlx.engine.close();
    const h = try hy4_plan.run(m, ids[chunk .. 2 * chunk], null, .hidden_last);
    defer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_array_eval(h));
    try testing.expect(core.stats().wide_last_high <= p.region.scratch);
}

test "hy4 plan: dry probes perform zero disk Engram shard reads and zero prefetches across forward, joined, and wide phases (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const engram = @import("../engram.zig");
    const h = try hy4_held.acquire(.stq_openLight);
    const ld = h.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);

    const m = ld.xfm.arch_state.hy4flash.model.?;
    var reads = std.atomic.Value(u64).init(0);
    var tables: usize = 0;
    for (m.engram_store) |*e| if (e.disk) |*d| {
        d.rows_read = &reads;
        tables += 1;
    };
    defer for (m.engram_store) |*e| if (e.disk) |*d| {
        d.rows_read = null;
    };
    try testing.expect(tables > 0);

    const starts0 = engram.Prefetch.starts_for_test.load(.monotonic);
    const kv = m.req().kv;
    const reach: usize = 64;

    var p_fwd = try hy4_plan.recordChecked(m, testing.allocator, .{ .rows = 1, .readout = .last, .keep_hidden = false, .kv = kv, .n = 4, .phase = .forward }, reach);
    defer p_fwd.deinit();
    var p_joined = try hy4_plan.recordChecked(m, testing.allocator, .{ .rows = 2, .readout = .last, .keep_hidden = false, .kv = kv, .n = 4, .phase = .joined }, reach);
    defer p_joined.deinit();
    var p_wide = try hy4_plan.recordChecked(m, testing.allocator, .{ .rows = 24, .readout = .last, .keep_hidden = false, .kv = kv, .n = 0, .phase = .wide }, reach);
    defer p_wide.deinit();

    try testing.expectEqual(@as(u64, 0), engram.Prefetch.starts_for_test.load(.monotonic) - starts0);
    try testing.expectEqual(@as(u64, 0), reads.load(.monotonic));
}

// ============================================================================
// Group 4: stq_resident
// ============================================================================

test "hy4 plan: a load whose STQ experts the stream holds resident plans its one-row forwards, and each runs on the arena with the bytes of the pool and no ask of it (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    // Every MoE layer's picks map to their slots on the GPU: a streamed route would read them back, refused dry.
    try testing.expect(m.experts != null and ld.config.expert_resident);
    try arenaMatchesPool(a, m, ids, &.{ 0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 20, 23, 30, ids.len - 1 });
}

test "hy4 plan: joined ticks of 2, 3 and 8 requests at different positions run as executions with no wide ask and each row its solo one-row bytes (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const widths = [_]usize{ 2, 3, 8 };
    const picks = [_][8]usize{
        .{ 3, 9, 0, 0, 0, 0, 0, 0 },
        .{ 4, 17, 13, 0, 0, 0, 0, 0 },
        .{ 3, 5, 7, 9, 13, 17, 20, 1 },
    };
    const solo = try a.create([3][8]hy4_model_mod.Request);
    defer a.destroy(solo);
    const joined = try a.create([3][8]hy4_model_mod.Request);
    defer a.destroy(joined);
    var made: [3]usize = @splat(0);
    defer for (0..3) |k| for (0..made[k]) |i| {
        solo[k][i].deinit();
        joined[k][i].deinit();
    };
    for (widths, 0..) |n, k| {
        for (0..n) |i| {
            solo[k][i] = try hy4_model_mod.Request.init(a, 0);
            joined[k][i] = try hy4_model_mod.Request.init(a, 0);
            made[k] = i + 1;
            const p = picks[k][i];
            {
                const lent = m.lend(&solo[k][i]);
                defer lent.end();
                try m.reserveFor(p + 1);
                _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..p], .none));
            }
            {
                const lent = m.lend(&joined[k][i]);
                defer lent.end();
                try m.reserveFor(p + 1);
                _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..p], .none));
            }
        }
    }
    mlx.engine.close();
    const vocab: usize = @intCast(m.config.vocab);
    const vb = vocab * 4;
    var want: [3][8][]u8 = undefined;
    var wc: [3]usize = @splat(0);
    defer for (0..3) |k| for (0..wc[k]) |i| a.free(want[k][i]);
    for (widths, 0..) |n, k| {
        for (0..n) |i| {
            const p = picks[k][i];
            const lent = m.lend(&solo[k][i]);
            defer lent.end();
            const lg = try hy4_plan.run(m, &.{ids[p]}, null, .last);
            defer _ = mlx.mlx_array_free(lg);
            want[k][i] = try a.alloc(u8, vb);
            wc[k] = i + 1;
            @memcpy(want[k][i], std.mem.sliceAsBytes((mlx.mlx_array_data_float32(lg) orelse return error.TestNoLogits)[0..vocab]));
        }
    }
    var xfm: @import("../trunk.zig").Trunk = undefined;
    xfm.arch_state = .{};
    xfm.arch_state.hy4flash.model = m;
    xfm.s = ld.xfm.s;
    xfm.expert_stream = ld.xfm.expert_stream;
    for (widths, 0..) |n, k| {
        var caches: [8]kv_cache_mod.KVCache = undefined;
        var cc: usize = 0;
        defer for (caches[0..cc]) |*c| a.free(c.entries);
        var ctxs: [8]handle_mod.ForwardCtx = undefined;
        var ptrs: [8]*handle_mod.ForwardCtx = undefined;
        var tokens: [8]u32 = undefined;
        var offsets: [8]usize = @splat(0);
        for (0..n) |i| {
            const p = picks[k][i];
            caches[i] = try kv_cache_mod.KVCache.init(a, @intCast(m.config.layers));
            cc = i + 1;
            caches[i].step = p;
            ctxs[i] = .{
                .cache = &caches[i],
                .moe_seq_offset = &offsets[i],
                .ssm_entries = null,
                .capture_hidden = null,
                .vision_embeddings = null,
                .arch_ctx = .{},
            };
            ctxs[i].arch_ctx.hy4flash.request = &joined[k][i];
            ptrs[i] = &ctxs[i];
            tokens[i] = ids[p];
        }
        const before = core.stats();
        var dummy: [8]@import("../scheduler.zig").Slot = undefined;
        @memset(std.mem.asBytes(&dummy), 0);
        var slot_ptrs: [8]*@import("../scheduler.zig").Slot = undefined;
        for (0..n) |i| {
            dummy[i].legacy_gen = null;
            slot_ptrs[i] = &dummy[i];
        }
        var batch: []*@import("../scheduler.zig").Slot = slot_ptrs[0..n];
        const out = try hy4_sched_mod.batchedForward(undefined, a, &xfm, &batch, tokens[0..n], ptrs[0..n], &.{}, .{}, null);
        const after = core.stats();
        var got: [8][]u8 = undefined;
        var gc: usize = 0;
        defer for (got[0..gc]) |g| a.free(g);
        defer {
            for (out[0..n]) |o| _ = mlx.mlx_array_free(o);
            a.free(out);
        }
        errdefer std.debug.print("width {d}: wide {d} exec {d}\n", .{ n, after.wide_executions - before.wide_executions, after.executions - before.executions });
        try testing.expectEqual(@as(u64, 0), after.wide_executions - before.wide_executions);
        try testing.expectEqual(@as(u64, 1), after.executions - before.executions);
        const exact_join = n <= @as(usize, @intCast(@import("sushi_exl3").project_rows.exactRowsMax()));
        for (0..n) |i| {
            got[i] = try a.alloc(u8, vb);
            gc = i + 1;
            const got_f = (mlx.mlx_array_data_float32(out[i]) orelse return error.TestNoLogits)[0..vocab];
            @memcpy(got[i], std.mem.sliceAsBytes(got_f));
            if (exact_join) {
                errdefer std.debug.print("width {d} row {d} at {d}: not its solo bytes\n", .{ n, i, picks[k][i] });
                try testing.expectEqualSlices(u8, want[k][i], got[i]);
            } else {
                const want_f = std.mem.bytesAsSlice(f32, want[k][i]);
                var dot: f64 = 0;
                var wn: f64 = 0;
                var gn: f64 = 0;
                var num: f64 = 0;
                for (want_f, got_f) |wv, gv| {
                    try testing.expect(std.math.isFinite(gv));
                    const d = @as(f64, gv) - wv;
                    num += d * d;
                    dot += @as(f64, gv) * wv;
                    wn += @as(f64, wv) * wv;
                    gn += @as(f64, gv) * gv;
                }
                const cos = dot / @sqrt(wn * gn);
                const rms = @sqrt(num / wn);
                errdefer std.debug.print("width {d} row {d} at {d}: cos={d:.5} rms={d:.5}\n", .{ n, i, picks[k][i], cos, rms });
                try testing.expect(std.math.isFinite(cos) and cos > 0.995 and rms < 0.1);
            }
            try testing.expectEqual(picks[k][i] + 1, caches[i].step);
        }
    }
}

test "hy4 plan: a joined tick of every width the load joins, its rows all at representative positions, runs as a narrow execution (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const reach = m.plans.?.reach;
    const positions = [_]usize{ 1, 4, 8, 9, 16, 17, @min(24, reach -| 2) };
    const widths = [_]usize{ 2, 3, 5, 8 };
    var xfm: @import("../trunk.zig").Trunk = undefined;
    xfm.arch_state = .{};
    xfm.arch_state.hy4flash.model = m;
    xfm.s = ld.xfm.s;
    xfm.expert_stream = ld.xfm.expert_stream;
    for (widths) |n| for (positions) |pos| {
        if (pos == 0 or pos + 1 >= ids.len) continue;
        var reqs: [8]hy4_model_mod.Request = undefined;
        var made: usize = 0;
        defer for (reqs[0..made]) |*r| r.deinit();
        var caches: [8]kv_cache_mod.KVCache = undefined;
        var cc: usize = 0;
        defer for (caches[0..cc]) |*c| a.free(c.entries);
        var ctxs: [8]handle_mod.ForwardCtx = undefined;
        var ptrs: [8]*handle_mod.ForwardCtx = undefined;
        var tokens: [8]u32 = undefined;
        var offsets: [8]usize = @splat(0);
        for (0..n) |i| {
            reqs[i] = try hy4_model_mod.Request.init(a, 0);
            made = i + 1;
            {
                const lent = m.lend(&reqs[i]);
                defer lent.end();
                try m.reserveFor(pos + 1);
                _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..pos], .none));
            }
            caches[i] = try kv_cache_mod.KVCache.init(a, @intCast(m.config.layers));
            cc = i + 1;
            caches[i].step = pos;
            ctxs[i] = .{ .cache = &caches[i], .moe_seq_offset = &offsets[i], .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .arch_ctx = .{} };
            ctxs[i].arch_ctx.hy4flash.request = &reqs[i];
            ptrs[i] = &ctxs[i];
            tokens[i] = ids[pos];
        }
        const before = core.stats();
        var dummy: [8]@import("../scheduler.zig").Slot = undefined;
        @memset(std.mem.asBytes(&dummy), 0);
        var slot_ptrs: [8]*@import("../scheduler.zig").Slot = undefined;
        for (0..n) |i| {
            dummy[i].legacy_gen = null;
            slot_ptrs[i] = &dummy[i];
        }
        var batch: []*@import("../scheduler.zig").Slot = slot_ptrs[0..n];
        const out = try hy4_sched_mod.batchedForward(undefined, a, &xfm, &batch, tokens[0..n], ptrs[0..n], &.{}, .{}, null);
        defer {
            for (out[0..n]) |o| _ = mlx.mlx_array_free(o);
            a.free(out);
        }
        const after = core.stats();
        errdefer std.debug.print("width {d}, all rows at {d}: wide {d} exec {d}\n", .{ n, pos, after.wide_executions - before.wide_executions, after.executions - before.executions });
        try testing.expectEqual(@as(u64, 0), after.wide_executions - before.wide_executions);
        try testing.expectEqual(@as(u64, 1), after.executions - before.executions);
    };
}

test "hy4 plan: joined ticks of 9, 12 and 16 requests run as executions of their root with no wide ask and each row its solo one-row bytes (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    if (fwd.joinedRowsMax() <= 8) return error.SkipZigTest;
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const p = m.plans.?;
    const widths = [_]usize{ 9, 12, 16 };
    var picks: [3][16]usize = undefined;
    for (widths, 0..) |n, k| {
        for (0..n) |i| picks[k][i] = (2 * i + k + 1) % 32;
    }
    try testing.expect(p.joined >= 16);
    const solo = try a.create([3][16]hy4_model_mod.Request);
    defer a.destroy(solo);
    const joined = try a.create([3][16]hy4_model_mod.Request);
    defer a.destroy(joined);
    var made: [3]usize = @splat(0);
    defer for (0..3) |k| for (0..made[k]) |i| {
        solo[k][i].deinit();
        joined[k][i].deinit();
    };
    for (widths, 0..) |n, k| {
        for (0..n) |i| {
            solo[k][i] = try hy4_model_mod.Request.init(a, 0);
            joined[k][i] = try hy4_model_mod.Request.init(a, 0);
            made[k] = i + 1;
            const pos = picks[k][i];
            {
                const lent = m.lend(&solo[k][i]);
                defer lent.end();
                try m.reserveFor(pos + 1);
                _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..pos], .none));
            }
            {
                const lent = m.lend(&joined[k][i]);
                defer lent.end();
                try m.reserveFor(pos + 1);
                _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..pos], .none));
            }
        }
    }
    mlx.engine.close();
    const vocab: usize = @intCast(m.config.vocab);
    const vb = vocab * 4;
    var want: [3][16][]u8 = undefined;
    var wc: [3]usize = @splat(0);
    defer for (0..3) |k| for (0..wc[k]) |i| a.free(want[k][i]);
    for (widths, 0..) |n, k| {
        for (0..n) |i| {
            const pos = picks[k][i];
            const lent = m.lend(&solo[k][i]);
            defer lent.end();
            const lg = try hy4_plan.run(m, &.{ids[pos]}, null, .last);
            defer _ = mlx.mlx_array_free(lg);
            want[k][i] = try a.alloc(u8, vb);
            wc[k] = i + 1;
            @memcpy(want[k][i], std.mem.sliceAsBytes((mlx.mlx_array_data_float32(lg) orelse return error.TestNoLogits)[0..vocab]));
        }
    }
    var xfm: @import("../trunk.zig").Trunk = undefined;
    xfm.arch_state = .{};
    xfm.arch_state.hy4flash.model = m;
    xfm.s = ld.xfm.s;
    xfm.expert_stream = ld.xfm.expert_stream;
    for (widths, 0..) |n, k| {
        var caches: [16]kv_cache_mod.KVCache = undefined;
        var cc: usize = 0;
        defer for (caches[0..cc]) |*c| a.free(c.entries);
        var ctxs: [16]handle_mod.ForwardCtx = undefined;
        var ptrs: [16]*handle_mod.ForwardCtx = undefined;
        var tokens: [16]u32 = undefined;
        var offsets: [16]usize = @splat(0);
        for (0..n) |i| {
            caches[i] = try kv_cache_mod.KVCache.init(a, @intCast(m.config.layers));
            cc = i + 1;
            caches[i].step = picks[k][i];
            ctxs[i] = .{
                .cache = &caches[i],
                .moe_seq_offset = &offsets[i],
                .ssm_entries = null,
                .capture_hidden = null,
                .vision_embeddings = null,
                .arch_ctx = .{},
            };
            ctxs[i].arch_ctx.hy4flash.request = &joined[k][i];
            ptrs[i] = &ctxs[i];
            tokens[i] = ids[picks[k][i]];
        }
        var dummy: [16]@import("../scheduler.zig").Slot = undefined;
        @memset(std.mem.asBytes(&dummy), 0);
        var slot_ptrs: [16]*@import("../scheduler.zig").Slot = undefined;
        for (0..n) |i| {
            dummy[i].legacy_gen = null;
            slot_ptrs[i] = &dummy[i];
        }
        var batch: []*@import("../scheduler.zig").Slot = slot_ptrs[0..n];
        const before = core.stats();
        const out = try hy4_sched_mod.batchedForward(undefined, a, &xfm, &batch, tokens[0..n], ptrs[0..n], &.{}, .{}, null);
        const after = core.stats();
        var got: [16][]u8 = undefined;
        var gc: usize = 0;
        defer for (got[0..gc]) |g| a.free(g);
        defer {
            for (out[0..n]) |o| _ = mlx.mlx_array_free(o);
            a.free(out);
        }
        errdefer std.debug.print("width {d}: wide {d} exec {d}\n", .{ n, after.wide_executions - before.wide_executions, after.executions - before.executions });
        try testing.expectEqual(@as(u64, 0), after.wide_executions - before.wide_executions);
        try testing.expectEqual(@as(u64, 1), after.executions - before.executions);
        const exact_join = n <= @as(usize, @intCast(@import("sushi_exl3").project_rows.exactRowsMax()));
        for (0..n) |i| {
            got[i] = try a.alloc(u8, vb);
            gc = i + 1;
            const got_f = (mlx.mlx_array_data_float32(out[i]) orelse return error.TestNoLogits)[0..vocab];
            @memcpy(got[i], std.mem.sliceAsBytes(got_f));
            if (exact_join) {
                errdefer std.debug.print("width {d} row {d} at {d}: not its solo bytes\n", .{ n, i, picks[k][i] });
                try testing.expectEqualSlices(u8, want[k][i], got[i]);
            } else {
                const want_f = std.mem.bytesAsSlice(f32, want[k][i]);
                var dot: f64 = 0;
                var wn: f64 = 0;
                var gn: f64 = 0;
                var num: f64 = 0;
                for (want_f, got_f) |wv, gv| {
                    try testing.expect(std.math.isFinite(gv));
                    const d = @as(f64, gv) - wv;
                    num += d * d;
                    dot += @as(f64, gv) * wv;
                    wn += @as(f64, wv) * wv;
                    gn += @as(f64, gv) * gv;
                }
                const cos = dot / @sqrt(wn * gn);
                const rms = @sqrt(num / wn);
                errdefer std.debug.print("width {d} row {d} at {d}: cos={d:.5} rms={d:.5}\n", .{ n, i, picks[k][i], cos, rms });
                try testing.expect(std.math.isFinite(cos) and cos > 0.995 and rms < 0.1);
            }
            try testing.expectEqual(picks[k][i] + 1, caches[i].step);
        }
    }
}

test "hy4 plan: a joining load's logits pair holds a joined tick's rows (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const held = try hy4_held.acquire(.stq_resident);
    const m = held.ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const joined: usize = @intCast(@import("hy4_forward.zig").joinedRowsMax());
    try testing.expectEqual(joined, m.plans.?.joined);
    // Per-request logits blocks stay decoupled at max_concurrent_slots (16) even when joined reaches 32.
    const cap: usize = @min(joined, hy4_sched_mod.max_concurrent_slots);
    const block = m.logits_fixed[0] orelse return error.TestNoLogitsBlock;
    try testing.expectEqual(cap, @as(usize, @intCast(mlx.getShape(block)[0])));
    try testing.expectEqual(@as(usize, @intCast(m.config.vocab)), @as(usize, @intCast(mlx.getShape(block)[1])));
}

test "hy4 plan: a joined tick whose request's kv is not the plans' is refused by name, never served in the wide region (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_resident);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const p = m.plans.?;
    var r0 = try hy4_model_mod.Request.init(a, 0);
    defer r0.deinit();
    var r1 = try hy4_model_mod.Request.init(a, 0);
    defer r1.deinit();
    r0.kv = p.kv;
    r1.kv = p.kv;
    r1.kv.scheme = if (p.kv.scheme == .off) .affine else .off;
    const segs = [_]@import("hy4_joined.zig").Seg{ .{ .request = &r0, .id = 0 }, .{ .request = &r1, .id = 0 } };
    try expectError(error.Hy4JoinedKvUnplanned, hy4_plan.beginJoined(m, &segs));
}

test "hy4 plan: a joined tick of 16 requests runs on a book recorded to a reach of 10, one execution of its root and each row its solo bytes (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const load_plans = m.plans.?;
    defer m.plans = load_plans;
    const cap: usize = @min(@as(usize, @intCast(fwd.joinedRowsMax())), hy4_sched_mod.max_concurrent_slots);
    const reach: usize = 10;
    // Rows are separate requests, so a tick may be wider than the positions the book reaches.
    try testing.expect(cap > reach);
    var short = try hy4_plan.record(m, a, reach, null, load_plans.kv, null, cap);
    defer {
        m.plans = load_plans;
        short.deinit(a);
    }
    m.plans = short;
    var picks: [16]usize = undefined;
    for (&picks, 0..) |*d, i| d.* = (3 * i) % reach;
    var want: [reach][]u8 = undefined;
    var made: usize = 0;
    defer for (want[0..made]) |w| a.free(w);
    for (0..reach) |pos| {
        want[pos] = try soloLogits(m, a, ids, pos);
        made = pos + 1;
    }
    const reqs = try a.alloc(hy4_model_mod.Request, cap);
    defer a.free(reqs);
    var nreq: usize = 0;
    defer for (reqs[0..nreq]) |*r| r.deinit();
    var caches: [16]kv_cache_mod.KVCache = undefined;
    var ncache: usize = 0;
    defer for (caches[0..ncache]) |*c| a.free(c.entries);
    var ctxs: [16]handle_mod.ForwardCtx = undefined;
    var ptrs: [16]*handle_mod.ForwardCtx = undefined;
    var tokens: [16]u32 = undefined;
    var offsets: [16]usize = @splat(0);
    for (0..cap) |i| {
        reqs[i] = try hy4_model_mod.Request.init(a, 0);
        nreq = i + 1;
        {
            const lent = m.lend(&reqs[i]);
            defer lent.end();
            try m.reserveFor(picks[i] + 1);
            if (picks[i] > 0) _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..picks[i]], .none));
        }
        caches[i] = try kv_cache_mod.KVCache.init(a, @intCast(m.config.layers));
        ncache = i + 1;
        caches[i].step = picks[i];
        ctxs[i] = .{ .cache = &caches[i], .moe_seq_offset = &offsets[i], .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .arch_ctx = .{} };
        ctxs[i].arch_ctx.hy4flash.request = &reqs[i];
        ptrs[i] = &ctxs[i];
        tokens[i] = ids[picks[i]];
    }
    var dummy: [16]@import("../scheduler.zig").Slot = undefined;
    @memset(std.mem.asBytes(&dummy), 0);
    var slot_ptrs: [16]*@import("../scheduler.zig").Slot = undefined;
    for (0..cap) |i| {
        dummy[i].legacy_gen = null;
        slot_ptrs[i] = &dummy[i];
    }
    var batch: []*@import("../scheduler.zig").Slot = slot_ptrs[0..cap];
    var xfm: @import("../trunk.zig").Trunk = undefined;
    xfm.arch_state = .{};
    xfm.arch_state.hy4flash.model = m;
    xfm.s = ld.xfm.s;
    xfm.expert_stream = ld.xfm.expert_stream;
    const before = core.stats();
    const out = hy4_sched_mod.batchedForward(undefined, a, &xfm, &batch, tokens[0..cap], ptrs[0..cap], &.{}, .{}, null) catch |e| {
        std.debug.print("a joined tick of {d} on a reach of {d}: {t}\n", .{ cap, reach, e });
        return e;
    };
    defer {
        for (out[0..cap]) |o| _ = mlx.mlx_array_free(o);
        a.free(out);
    }
    const after = core.stats();
    try testing.expectEqual(@as(u64, 1), after.executions - before.executions);
    try testing.expectEqual(@as(u64, 0), after.wide_executions - before.wide_executions);
    const vocab: usize = @intCast(m.config.vocab);
    const exact_join = cap <= @as(usize, @intCast(@import("sushi_exl3").project_rows.exactRowsMax()));
    for (0..cap) |i| {
        const got = (mlx.mlx_array_data_float32(out[i]) orelse return error.TestNoLogits)[0..vocab];
        if (exact_join) {
            errdefer std.debug.print("row {d} at {d}: not its solo bytes\n", .{ i, picks[i] });
            try testing.expectEqualSlices(u8, want[picks[i]], std.mem.sliceAsBytes(got));
        } else {
            const want_f = std.mem.bytesAsSlice(f32, want[picks[i]]);
            var dot: f64 = 0;
            var wn: f64 = 0;
            var gn: f64 = 0;
            var num: f64 = 0;
            for (want_f, got) |wv, gv| {
                try testing.expect(std.math.isFinite(gv));
                const d = @as(f64, gv) - wv;
                num += d * d;
                dot += @as(f64, gv) * wv;
                wn += @as(f64, wv) * wv;
                gn += @as(f64, gv) * gv;
            }
            const cos = dot / @sqrt(wn * gn);
            const rms = @sqrt(num / wn);
            errdefer std.debug.print("row {d} at {d}: cos={d:.5} rms={d:.5}\n", .{ i, picks[i], cos, rms });
            try testing.expect(std.math.isFinite(cos) and cos > 0.995 and rms < 0.1);
        }
    }
}

test "hy4 plan: a joined tick wider than the book's joined width is refused by name, never missed (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try hy4_held.acquire(.stq_resident);
    const ld = held.ld;
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const load_plans = m.plans.?;
    const prev_logits_rows = m.logits_rows;
    defer {
        m.plans = load_plans;
        m.logits_rows = prev_logits_rows;
    }
    var short = try hy4_plan.record(m, a, 10, null, load_plans.kv, null, 4);
    defer {
        m.plans = load_plans;
        m.logits_rows = prev_logits_rows;
        short.deinit(a);
    }
    m.plans = short;
    var reqs: [5]hy4_model_mod.Request = undefined;
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    var segs: [5]@import("hy4_joined.zig").Seg = undefined;
    for (&reqs, &segs, 0..) |*r, *sg, i| {
        r.* = try hy4_model_mod.Request.init(a, 0);
        made = i + 1;
        r.kv = short.kv;
        sg.* = .{ .request = r, .id = 0 };
    }
    try expectError(error.Hy4RowsWidth, hy4_plan.beginJoined(m, &segs));
}

test "hy4 plan: grouped DFly2 verify schedules 24 and 32 joined rows (8x3, 8x4, 16x2, asymmetric 27) on the closed narrow arena with zero escapes, zero wide asks, and zero late pipelines (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const max_joined: usize = @intCast(fwd.joinedRowsMax());
    if (max_joined <= hy4_sched_mod.max_concurrent_slots) return error.SkipZigTest;

    const held = try hy4_held.acquire(.stq_resident);
    const ids = try hy4_contract.prompt(a, held.dir);
    defer a.free(ids);
    const ld = held.ld;
    const m = ld.xfm.arch_state.hy4flash.model.?;
    const drafter = if (ld.xfm.arch_state.hy4flash.drafter) |*d| d else return error.SkipZigTest;
    const p = m.plans orelse return error.Hy4ModelMissing;
    try testing.expectEqual(max_joined, p.joined);
    try testing.expectEqual(@as(c_int, @intCast(hy4_sched_mod.max_concurrent_slots)), m.logits_rows);

    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    defer m.reset();

    const max_slots = hy4_sched_mod.max_concurrent_slots;
    const vocab: usize = @intCast(m.config.vocab);
    const GemmScope = @import("sushi_exl3").linear.GemmScope;
    const hy4_joined = @import("hy4_joined.zig");

    // Precompute solo verify reference logits for each (depth, width) pair using the planned narrow arena.
    const Case = struct { name: []const u8, widths: []const usize };
    const cases = [_]Case{
        .{ .name = "8x3=24", .widths = &.{ 3, 3, 3, 3, 3, 3, 3, 3 } },
        .{ .name = "8x4=32", .widths = &.{ 4, 4, 4, 4, 4, 4, 4, 4 } },
        .{ .name = "16x2=32", .widths = &.{ 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 } },
        .{ .name = "asym27", .widths = &.{ 4, 4, 4, 3, 3, 3, 3, 3 } },
    };

    const reqs = try a.alloc(hy4_model_mod.Request, max_slots);
    defer a.free(reqs);
    var made_reqs: usize = 0;
    defer for (reqs[0..made_reqs]) |*r| r.deinit();
    for (0..max_slots) |i| {
        reqs[i] = try hy4_model_mod.Request.init(a, 0);
        reqs[i].kv = p.kv;
        made_reqs = i + 1;
    }

    const solo_req = try a.create(hy4_model_mod.Request);
    defer a.destroy(solo_req);
    solo_req.* = try hy4_model_mod.Request.init(a, 0);
    solo_req.kv = p.kv;
    defer solo_req.deinit();

    const prev_keep = m.keep_hidden;
    m.keep_hidden = true;
    defer m.keep_hidden = prev_keep;

    // 1. Batched DFly2 draftBatch at k=8 (n_use=3 -> 32 rows) and k=16 (n_use=1 -> 32 rows) on the sealed closed arena.
    {
        for (0..max_slots) |i| {
            const depth: usize = 4 + (i * 3) % 24;
            reqs[i].reset();
            const lent = m.lend(&reqs[i]);
            defer lent.end();
            try m.reserveFor(depth + 8);
            const pre = try hy4_plan.run(m, ids[0..depth], null, .last);
            _ = mlx.mlx_array_free(pre);
        }
        const pool_was = core.poolGate();
        try core.closePool(.refuse);
        defer core.closePool(pool_was) catch {};
        const late0 = mlx.engine.latePipelines();
        const st0 = core.stats();
        for ([_]struct { k: usize, n_use: usize }{ .{ .k = 8, .n_use = 3 }, .{ .k = max_slots, .n_use = 1 } }) |dc| {
            var ptrs: [max_slots]*hy4_model_mod.Request = undefined;
            var t1s: [max_slots]u32 = undefined;
            var out: [max_slots]@import("hy4_dfly.zig").Drafter.Draft = undefined;
            for (0..dc.k) |i| {
                ptrs[i] = &reqs[i];
                t1s[i] = ids[(4 + i) % ids.len];
            }
            try hy4_plan.runDraftBatch(m, drafter, ptrs[0..dc.k], t1s[0..dc.k], dc.n_use, out[0..dc.k]);
            defer for (out[0..dc.k]) |*dr| dr.deinit();
            for (0..dc.k) |i| {
                try testing.expectEqual(dc.n_use + 1, out[i].ids.len);
                try testing.expectEqual(t1s[i], out[i].ids[0]);
                for (out[i].ids[1..]) |id| try testing.expect(id < m.config.vocab);
            }
        }
        const st1 = core.stats();
        try testing.expectEqual(st0.closed_asks, st1.closed_asks);
        try testing.expectEqual(st0.wide_asks, st1.wide_asks);
        try testing.expectEqual(st0.wide_executions, st1.wide_executions);
        try testing.expectEqual(late0, mlx.engine.latePipelines());
    }

    // 2. Grouped DFly2 verify ticks across 24, 27, and 32 joined rows on the sealed closed narrow arena.
    for (cases) |tc| {
        const k = tc.widths.len;
        var total_rows: usize = 0;
        for (tc.widths) |w| total_rows += w;
        try testing.expect(total_rows > max_slots and total_rows <= max_joined);

        const solo_logits = try a.alloc(f32, total_rows * vocab);
        defer a.free(solo_logits);
        var tok_buf: [max_slots][8]u32 = undefined;
        var row_off: usize = 0;

        for (0..k) |i| {
            const depth: usize = 4 + (i * 5) % 24;
            const w = tc.widths[i];
            for (0..w) |j| tok_buf[i][j] = ids[(depth + j) % ids.len];
            // Solo reference logits for slot i.
            {
                solo_req.reset();
                const lent = m.lend(solo_req);
                defer lent.end();
                try m.reserveFor(depth + w + 2);
                _ = mlx.mlx_array_free(try hy4_plan.run(m, ids[0..depth], null, .last));
                const lg = try hy4_plan.run(m, tok_buf[i][0..w], null, .all);
                defer _ = mlx.mlx_array_free(lg);
                try mlx.check(mlx.mlx_array_eval(lg));
                const raw = (mlx.mlx_array_data_float32(lg) orelse return error.TestNoLogits)[0 .. w * vocab];
                @memcpy(solo_logits[row_off * vocab ..][0 .. w * vocab], raw);
            }
            // Prefill slot i for the grouped tick.
            {
                reqs[i].reset();
                const lent = m.lend(&reqs[i]);
                defer lent.end();
                try m.reserveFor(depth + w + 2);
                _ = mlx.mlx_array_free(try hy4_plan.run(m, ids[0..depth], null, .last));
            }
            row_off += w;
        }

        var groups: [max_slots]hy4_joined.Group = undefined;
        for (0..k) |i| groups[i] = .{ .request = &reqs[i], .ids = tok_buf[i][0..tc.widths[i]] };

        const pool_was = core.poolGate();
        try core.closePool(.refuse);
        defer core.closePool(pool_was) catch {};
        const late0 = mlx.engine.latePipelines();
        const st0 = core.stats();
        var views: [max_slots]mlx.mlx_array = @splat(mlx.mlx_array_new());
        var made_views: usize = 0;
        defer for (views[0..made_views]) |v| {
            _ = mlx.mlx_array_free(v);
        };
        {
            var guard = try hy4_plan.beginJoinedGroups(m, groups[0..k]);
            defer guard.deinit();
            {
                const gs = try GemmScope.begin();
                defer gs.end();
                const all = try hy4_joined.extendGroups(m, groups[0..k]);
                defer _ = mlx.mlx_array_free(all);
                var start: usize = 0;
                for (groups[0..k], 0..) |g, gi| {
                    const w_i = g.ids.len;
                    views[gi] = try hy4_joined.writeGroupBlock(g.request, all, @intCast(start), @intCast(start + w_i), m.logits_rows, ld.xfm.s);
                    made_views = gi + 1;
                    start += w_i;
                }
            }
            try hy4_plan.endJoinedGroups(&guard, groups[0..k]);
        }

        const st1 = core.stats();
        errdefer std.debug.print("hy4 plan row32 {s}: closed_asks={d} wide_asks={d} wide_exec={d} late={d}\n", .{
            tc.name,
            st1.closed_asks - st0.closed_asks,
            st1.wide_asks - st0.wide_asks,
            st1.wide_executions - st0.wide_executions,
            mlx.engine.latePipelines() - late0,
        });
        try testing.expectEqual(st0.closed_asks, st1.closed_asks);
        try testing.expectEqual(st0.wide_asks, st1.wide_asks);
        try testing.expectEqual(st0.wide_executions, st1.wide_executions);
        try testing.expectEqual(late0, mlx.engine.latePipelines());

        var num: f64 = 0;
        var den: f64 = 0;
        var dot: f64 = 0;
        var g_norm: f64 = 0;
        var check_off: usize = 0;
        for (0..k) |gi| {
            const w_i = tc.widths[gi];
            try mlx.check(mlx.mlx_array_eval(views[gi]));
            const got = (mlx.mlx_array_data_float32(views[gi]) orelse return error.TestNoLogits)[0 .. w_i * vocab];
            const want = solo_logits[check_off * vocab ..][0 .. w_i * vocab];
            for (got, want) |g, s_val| {
                try testing.expect(std.math.isFinite(g));
                const gf: f64 = g;
                const sf: f64 = s_val;
                const diff = gf - sf;
                num += diff * diff;
                den += sf * sf;
                g_norm += gf * gf;
                dot += gf * sf;
            }
            check_off += w_i;
        }
        const rms = @sqrt(num / den);
        const cos = dot / @sqrt(g_norm * den);
        errdefer std.debug.print("hy4 plan row32 {s}: logit relRms={d:.5} cos={d:.5}\n", .{ tc.name, rms, cos });
        // Full 6-layer synthetic-code STQ forward (`projectRowsI8` + `moePrefillEarlyTo`): bounded RMS and high cosine similarity.
        try testing.expect(std.math.isFinite(rms) and std.math.isFinite(cos) and cos > 0.85);
    }
}

// ============================================================================
// Group 5: Own-load / Mutating tests (releaseHeld first)
// ============================================================================

test "hy4 plan: a load whose context is pinned plans its forwards to that context, its last position planned; a load on auto context plans to the model's cap (HY4_BF16_TINY)" {
    hy4_held.releaseHeld();
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("HY4_BF16_TINY") orelse return error.SkipZigTest);
    const pinned: u32 = 65536;
    inline for (.{ true, false }) |pin| {
        var ld: contract.Load = undefined;
        try ld.openLight(if (pin) Pinned(pinned) else Resident, dir, true);
        defer _ = ld.close();
        const m = ld.xfm.arch_state.hy4flash.model.?;
        const p = m.plans.?;
        const cap: usize = ld.config.contextCap();
        try testing.expect(cap > pinned);
        try testing.expectEqual(if (pin) @as(usize, pinned) else cap, p.reach);
    }
}

test "hy4 plan: a load pinned to a context narrower than its own served warm plans to the warm's reach, and warms (HY4_BF16_TINY)" {
    hy4_held.releaseHeld();
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("HY4_BF16_TINY") orelse return error.SkipZigTest);
    const narrow: u32 = 600;
    var ld: contract.Load = undefined;
    try ld.open(Pinned(narrow), dir, true);
    defer _ = ld.close();
    try testing.expect(ld.xfm.arch_state.hy4flash.model.?.plans.?.reach > narrow);
}

test "hy4 plan: a GPU that refuses one form's wide mix and grants the rest: the probe before a recording latches each pipeline's own grant, the granted forms launch wide and a dry decode plans what the real one runs (HY4_STQ_TINY)" {
    hy4_held.releaseHeld();
    try mlx.requireGpu();
    const a = testing.allocator;
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    const ids = try hy4_contract.prompt(a, dir);
    defer a.free(ids);
    const hy4_hc = @import("hy4_hc.zig");
    const kn = mlx.engine.kernel;
    hy4_hc.forgetGrants();
    kn.grant_cap = @import("../hc_kernels.zig").hc_tg / 2;
    kn.grant_cap_name = "sushi_hy4_hc_mix_expand_norm_wide";
    defer {
        kn.grant_cap = std.math.maxInt(usize);
        kn.grant_cap_name = "";
        hy4_hc.forgetGrants();
    }
    var ld: contract.Load = undefined;
    try ld.openLight(Resident, dir, true);
    defer _ = ld.close();
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    try m.probeWide();
    const p = 20;
    var dry = plan.Recorder.begin(a);
    defer dry.deinit();
    var driver: plan.Driver = .{ .gpa = a };
    defer driver.deinit();
    _ = try decodeAt(m, ids, p, .{ .dry = .{ .driver = &driver } }, &dry);
    var real = plan.Recorder.begin(a);
    defer real.deinit();
    const wide_before = hy4_hc.wide_launches;
    _ = try decodeAt(m, ids, p, .real, &real);
    try testing.expectEqual(true, hy4_hc.wide_launches > wide_before);
    try testing.expectEqual(@as(?plan_trace.Difference, null), plan_trace.firstDifference(real.view(), dry.view()));
}

test "hy4 plan: a streamed load plans its one-row forwards, and each runs on the arena with the bytes of the pool and no ask of it, its experts filled as the pool's are, at a cache of one group a route and of more (HY4_BF16_TINY, HY4_STQ_TINY)" {
    hy4_held.releaseHeld();
    try mlx.requireGpu();
    const a = testing.allocator;
    var ran = false;
    inline for (.{
        .{ "HY4_BF16_TINY", 40_000, 1 },
        .{ "HY4_STQ_TINY", 200_000, 1 },
        .{ "HY4_STQ_TINY", 400_000, 3 },
    }) |case| {
        if (std.c.getenv(case[0])) |env_dir| {
            const dir = std.mem.span(env_dir);
            ran = true;
            const ids = try hy4_contract.prompt(a, dir);
            defer a.free(ids);
            var ld: contract.Load = undefined;
            try ld.openLight(StreamedCache(case[1]), dir, true);
            defer _ = ld.close();
            const turn = hy4_contract.openTurn(ld.h, &ld.config);
            defer turn.end();
            defer @import("../arch/sched.zig").endRequest(&ld.config);
            const m = ld.xfm.arch_state.hy4flash.model.?;
            defer m.reset();
            const engine = m.experts.?;
            errdefer std.debug.print("[hy4-plan] {s} at a cache of {d} B: {d} slots a layer\n", .{ case[0], case[1], engine.slotsPerLayer() });
            try testing.expectEqual(@as(u16, case[2]), engine.slotsPerLayer());
            for (m.config.dense_layers..m.config.layers) |l| try testing.expect(engine.residentRoute(@intCast(l)) == null);
            try arenaMatchesPool(a, m, ids, &.{ 0, 4, 8, 16, ids.len - 1 });
        }
    }
    if (!ran) return error.SkipZigTest;
}

test "hy4 plan: a streamed load with --expert-cache-bias plans its one-row forwards, and each runs on the arena with the bytes of the pool and no ask of it, its route reading the cache's penalty (HY4_STQ_TINY)" {
    hy4_held.releaseHeld();
    try mlx.requireGpu();
    const a = testing.allocator;
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    const ids = try hy4_contract.prompt(a, dir);
    defer a.free(ids);
    var ld: contract.Load = undefined;
    try ld.openLight(BiasedCache(200_000), dir, true);
    defer _ = ld.close();
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    try testing.expect(m.experts.?.cache_bias > 0);
    try arenaMatchesPool(a, m, ids, &.{ 17, 30, ids.len - 1 });
}

test "hy4 plan: a drafting load whose context is narrower than a verify block or a draft plans the widths it can run and serves its decode (HY4_STQ_TINY)" {
    hy4_held.releaseHeld();
    try mlx.requireGpu();
    const a = testing.allocator;
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    if (!@import("hy4_load.zig").shipsHead(std.Io.Threaded.global_single_threaded.io(), a, dir)) return error.SkipZigTest;
    const ids = try hy4_contract.prompt(a, dir);
    defer a.free(ids);
    var ld: contract.Load = undefined;
    try ld.openLight(Drafting, dir, true);
    defer _ = ld.close();
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    const d = &ld.xfm.arch_state.hy4flash.drafter.?;
    const m = ld.xfm.arch_state.hy4flash.model.?;
    defer m.reset();
    const saved = m.plans;
    defer m.plans = saved;
    const reach: usize = 5;
    const narrow = try hy4_plan.build(m, a, reach, d, m.req().kv, 0);
    defer narrow.deinit(a);
    m.plans = narrow;
    m.reset();
    try m.reserveFor(reach);
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..2], .none));
    const before = core.stats();
    const logits = try hy4_plan.run(m, ids[2..3], null, .last);
    _ = mlx.mlx_array_free(logits);
    try testing.expectEqual(@as(u64, 1), core.stats().executions - before.executions);
}

test "hy4 plan: a Cooler load of an STQ pack proves its experts' and its trunk's NAX GEMMs before any forward, and a dry recording that reaches one no load proved is refused by name (HY4_STQ_TINY)" {
    hy4_held.releaseHeld();
    try mlx.requireGpu();
    const kernels = @import("sushi_exl3").kernels;
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const q = try @import("hy4_stq.zig").readQuant(testing.io, testing.allocator, dir);
    var expert = kernels.takeGemmNaxForTest(q.expert.?, .tile_major);
    defer expert.putBack();
    var trunk = kernels.takeGemmNaxForTest(q.trunk.?, .pack);
    defer trunk.putBack();
    var ld: contract.Load = undefined;
    try ld.prepare(hy4_contract, dir, true);
    try ld.load(dir);
    defer ld.discard();
    try testing.expect(kernels.gemmNaxProven(q.expert.?, .tile_major));
    try testing.expect(kernels.gemmNaxProven(q.trunk.?, .pack));
    var again = kernels.takeGemmNaxForTest(q.expert.?, .tile_major);
    defer again.putBack();
    var rec = plan.Recorder.begin(testing.allocator);
    defer rec.deinit();
    var driver: plan.Driver = .{ .gpa = testing.allocator };
    defer driver.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
        defer core.endRecording() catch {};
        try expectError(error.Exl3KernelProofDry, kernels.prepareGemmNax(q.expert.?, .tile_major, mlx.engine.stream()));
    }
    try testing.expect(!kernels.gemmNaxProven(q.expert.?, .tile_major));
}

test "hy4 plan: Plans.deinit standalone releases its mounted arena without Model.deinit" {
    hy4_held.releaseHeld();
    try mlx.requireGpu();
    const a = testing.allocator;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    try testing.expect(core.arenaLayout() == null);
    try testing.expectEqual(@as(u64, 0), core.arenaTotal());

    const p = try a.create(hy4_plan.Plans);
    p.* = .{
        .gpa = a,
        .reach = 16,
        .kv = .engine_default,
        .narrow = .{ .scratch = 64 << 10, .host = 16 << 10 },
    };
    try p.host.mount(p.narrow, .{}, p.alignment, p.guard, null, .within_wide);
    try testing.expect(p.host.has_arena);
    try testing.expect(core.arenaLayout() != null);
    try testing.expect(core.arenaTotal() > 0);

    // Standalone Plans.deinit (without Model.deinit) MUST release the arena refcount.
    p.deinit(a);
    try testing.expect(core.arenaLayout() == null);
    try testing.expectEqual(@as(u64, 0), core.arenaTotal());
}

test "hy4 plan: cached plan envelope matches cold probe bit-for-bit and runs forwards with zero PlanMiss (HY4_BF16_TINY)" {
    hy4_held.releaseHeld();
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = testing.io;
    const dir = std.mem.span(std.c.getenv("HY4_BF16_TINY") orelse return error.SkipZigTest);
    const ids = try hy4_contract.prompt(a, dir);
    defer a.free(ids);

    const hy4_arch = @import("arch.zig");
    const hy4_hc = @import("hy4_hc.zig");
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const reg = mlx.engine.pipeline_registry;
    const stock = mlx.engine.stock_kernels;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    cooler_pipelines.root_hook = tmp.dir;
    defer cooler_pipelines.root_hook = null;
    defer cooler_pipelines.forget();
    defer reg.resetForTest();
    cooler_pipelines.plan_envelope_for_test = true;
    defer cooler_pipelines.plan_envelope_for_test = false;

    var ld: contract.Load = undefined;
    try ld.prepare(Resident, dir, true);
    ld.config.test_skip_warm = true;
    try ld.load(dir);
    defer _ = ld.close();
    const turn = hy4_contract.openTurn(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);

    const m = ld.xfm.arch_state.hy4flash.model.?;
    const scope = hy4_arch.coolerPipelineScope(&ld.config);
    const seed_recipe: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedbfloat16", .key = "rms_loopedbfloat16" };
    const chunk: u32 = @min(64, @as(u32, @intCast(m.config.max_pos)));

    // 1. Cold load: manifest does not exist -> full probeWide() + dry probes -> writes .plan.bin + manifest.bin.
    reg.resetForTest();
    hy4_hc.forgetGrants();
    var cold_narrow: plan.region.Need = undefined;
    var cold_encode: plan.region.Need = undefined;
    var cold_region: plan.region.Need = undefined;
    var cold_region_rows: usize = 0;
    var cold_layout: plan.region.Layout = undefined;
    var cold_grants: []u8 = &.{};
    defer a.free(cold_grants);
    var cold_logits: []f32 = &.{};
    defer a.free(cold_logits);
    {
        var pp = cooler_pipelines.beginScope(a, io, scope);
        defer pp.deinit();
        try testing.expect(!pp.settle());
        try testing.expect(!cooler_pipelines.planEnvelopeReadAllowed());

        try hy4_arch.planRecord(ld.xfm, null);
        _ = try hy4_arch.planArena(ld.xfm, chunk);
        try hy4_arch.planBuild(ld.xfm);

        const p = m.plans orelse return error.MissingPlans;
        cold_narrow = p.narrow;
        cold_encode = p.encode;
        cold_region = p.region;
        cold_region_rows = p.region_rows;
        cold_layout = p.layoutWith(p.region);
        cold_grants = try hy4_hc.encodeGrants(a, @intCast(m.config.hc_mult), @intCast(m.config.dim));

        const pre_n = @min(ids.len, 12);
        const own = m.lendOwn();
        defer own.end();
        m.reset();
        defer m.reset();
        m.own.kv = p.kv;
        try m.reserveFor(pre_n + 1);
        mlx.engine.close();
        const pre = try hy4_plan.run(m, ids[0..pre_n], null, .last);
        _ = mlx.mlx_array_free(pre);
        const lg = try hy4_plan.run(m, &.{ids[0]}, null, .last);
        defer _ = mlx.mlx_array_free(lg);
        try mlx.check(mlx.mlx_array_eval(lg));
        const raw = (mlx.mlx_array_data_float32(lg) orelse return error.InvalidTestOutput)[0..mlx.mlx_array_size(lg)];
        cold_logits = try a.dupe(f32, raw);

        reg.record(seed_recipe);
        pp.store();
    }

    // Tear down plans and forget HC grants to simulate a fresh process.
    if (m.plans) |p| {
        p.deinit(m.gpa);
        m.plans = null;
    }
    hy4_hc.forgetGrants();
    reg.resetForTest();
    stock.forget(seed_recipe.key);

    // 2. Warm load: trusted .same manifest hit -> restores from cached envelope (skipping probeWide & dry probes).
    {
        var pp = cooler_pipelines.beginScope(a, io, scope);
        defer pp.deinit();
        try testing.expect(pp.settle());
        try testing.expect(cooler_pipelines.planEnvelopeReadAllowed());

        try hy4_arch.planRecord(ld.xfm, null);
        const rec_p = m.recorded orelse return error.MissingPlans;
        try testing.expect(!rec_p.envelope_dirty);
        _ = try hy4_arch.planArena(ld.xfm, chunk);
        try testing.expect(!rec_p.envelope_dirty);
        try hy4_arch.planBuild(ld.xfm);

        const p = m.plans orelse return error.MissingPlans;
        try testing.expectEqual(cold_narrow, p.narrow);
        try testing.expectEqual(cold_encode, p.encode);
        try testing.expectEqual(cold_region, p.region);
        try testing.expectEqual(cold_region_rows, p.region_rows);
        try testing.expectEqual(cold_layout, p.layoutWith(p.region));

        const warm_grants = try hy4_hc.encodeGrants(a, @intCast(m.config.hc_mult), @intCast(m.config.dim));
        defer a.free(warm_grants);
        try testing.expectEqualSlices(u8, cold_grants, warm_grants);

        // Execute prefill + decode under the closed pool with zero PlanMiss / WideFull and bit-identical logits.
        const pre_n = @min(ids.len, 12);
        const own = m.lendOwn();
        defer own.end();
        m.reset();
        defer m.reset();
        m.own.kv = p.kv;
        try m.reserveFor(pre_n + 1);
        mlx.engine.close();
        mlx.engine.trim();

        const prev_gate = core.poolGate();
        try core.closePool(.refuse);
        defer core.closePool(prev_gate) catch {};

        const before = core.stats();
        const pre = try hy4_plan.run(m, ids[0..pre_n], null, .last);
        _ = mlx.mlx_array_free(pre);
        const lg = try hy4_plan.run(m, &.{ids[0]}, null, .last);
        defer _ = mlx.mlx_array_free(lg);
        try mlx.check(mlx.mlx_array_eval(lg));
        try testing.expectEqual(@as(u64, 1), core.stats().executions - before.executions);
        const raw = (mlx.mlx_array_data_float32(lg) orelse return error.InvalidTestOutput)[0..mlx.mlx_array_size(lg)];
        try testing.expectEqualSlices(f32, cold_logits, raw);
    }
}

test "hy4 plan: streamed STQ wide and narrow forwards reclaim host ring per layer/batch and survive live groupCount == 1 without WideFull (HY4_STQ_TINY)" {
    hy4_held.releaseHeld();
    try mlx.requireGpu();
    const a = testing.allocator;
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);

    var wide_need_3: u64 = 0;
    var wide_need_4: u64 = 0;

    const wide_rows = @import("sushi_exl3").project_rows.NAX_ROWS_MAX + 16;
    // 1. Wide prefill (past the joined limit) with 3 slots (max_groups=3) vs 4 slots (max_groups=2):
    // hostPicks and per-batch eval must reclaim host-ring bytes across layers and batches, keeping peak host
    // ring strictly below the unreclaimed sum and independent of max_groups.
    inline for (.{ .{ 400_000, 3 }, .{ 600_000, 4 } }) |cfg| {
        var ld: contract.Load = undefined;
        try ld.openLight(StreamedCache(cfg[0]), dir, true);
        defer _ = ld.close();
        const turn = hy4_contract.openTurn(ld.h, &ld.config);
        defer turn.end();
        defer @import("../arch/sched.zig").endRequest(&ld.config);

        const m = ld.xfm.arch_state.hy4flash.model.?;
        const engine = m.experts.?;
        try testing.expectEqual(@as(u16, cfg[1]), engine.slotsPerLayer());
        try testing.expectEqual(@as(usize, 0), engine.grouped_union.len);

        var passes = try hy4_plan.recordChecked(m, a, .{ .rows = wide_rows, .readout = .last, .keep_hidden = false, .kv = m.req().kv, .n = 0, .phase = .wide }, 96);
        defer passes.deinit();
        var host_sum: u64 = 0;
        for (passes.traces[0].asks) |ak| if (ak.host and !ak.external) {
            host_sum += std.mem.alignForward(u64, @max(ak.bytes, 1), 256);
        };
        const nd = try plan.region.needWithGuard(a, &passes.traces[0], 256, 256);
        try testing.expect(nd.host < host_sum);
        if (cfg[1] == 3) wide_need_3 = nd.host else wide_need_4 = nd.host;
    }
    try testing.expectEqual(wide_need_4, wide_need_3);

    // 2. Live execution on streamed STQ (`slots = 5 < 8` kept, `max_groups = 2`, `union_within_cache = true`):
    // both (a) wide identical tokens and (b) narrow 8 identical tokens (`wide_rows = 0`, `groupCount == 1`)
    // must record both narrow group arms (`passes >= 2`), avoid `error.WideFull`, and match pool logits.
    {
        var ld: contract.Load = undefined;
        try ld.openLight(BiasedCache(750_000), dir, true);
        defer _ = ld.close();
        const turn = hy4_contract.openTurn(ld.h, &ld.config);
        defer turn.end();
        defer @import("../arch/sched.zig").endRequest(&ld.config);

        const m = ld.xfm.arch_state.hy4flash.model.?;
        const drafter = if (ld.xfm.arch_state.hy4flash.drafter) |*d| d else null;
        const engine = m.experts.?;
        try testing.expectEqual(@as(u16, 5), engine.slotsPerLayer());
        try testing.expectEqual(@as(usize, 0), engine.grouped_union.len);
        const saved = m.plans;
        defer m.plans = saved;
        defer m.reset();

        // Narrow dry recording must explore both `n_groups == 1` (zero wait) and `n_groups > 1` arms.
        {
            var narrow_passes = try hy4_plan.recordChecked(m, a, .{ .rows = 8, .readout = .all, .keep_hidden = drafter != null, .kv = m.req().kv, .n = 0, .phase = .forward }, 64);
            defer narrow_passes.deinit();
            try testing.expect(narrow_passes.traces.len >= 2);
        }

        // (a) Wide identical tokens on planned arena vs pool.
        {
            const reach: usize = 96;
            const p = try hy4_plan.build(m, a, reach, drafter, m.req().kv, wide_rows);
            defer p.deinit(a);
            const same_wide: [wide_rows]u32 = @splat(0);
            const vocab: usize = @intCast(m.config.vocab);

            m.plans = null;
            m.reset();
            resetExpertCaches(engine);
            try m.reserveFor(reach);
            const pool_lg = try hy4_plan.run(m, &same_wide, null, .last);
            defer _ = mlx.mlx_array_free(pool_lg);
            try mlx.check(mlx.mlx_array_eval(pool_lg));
            const want = try a.dupe(f32, (mlx.mlx_array_data_float32(pool_lg) orelse return error.TestNoLogits)[0..vocab]);
            defer a.free(want);

            m.plans = p;
            m.reset();
            resetExpertCaches(engine);
            try m.reserveFor(reach);
            const arena_lg = try hy4_plan.run(m, &same_wide, null, .last);
            defer _ = mlx.mlx_array_free(arena_lg);
            try mlx.check(mlx.mlx_array_eval(arena_lg));
            const got = (mlx.mlx_array_data_float32(arena_lg) orelse return error.TestNoLogits)[0..vocab];
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
        }

        // (b) Narrow `wide_rows = 0` verify forward (8 identical tokens, `max_groups = 2`, live `groupCount == 1`).
        if (drafter != null) {
            const reach: usize = 64;
            const p = try hy4_plan.build(m, a, reach, drafter, m.req().kv, 0);
            defer p.deinit(a);
            const same_narrow: [8]u32 = @splat(0);
            const vocab: usize = @intCast(m.config.vocab);

            m.plans = null;
            m.reset();
            resetExpertCaches(engine);
            try m.reserveFor(reach);
            const pool_lg = try hy4_plan.run(m, &same_narrow, null, .all);
            defer _ = mlx.mlx_array_free(pool_lg);
            try mlx.check(mlx.mlx_array_eval(pool_lg));
            const want = try a.dupe(f32, (mlx.mlx_array_data_float32(pool_lg) orelse return error.TestNoLogits)[0 .. 8 * vocab]);
            defer a.free(want);

            m.plans = p;
            m.reset();
            resetExpertCaches(engine);
            try m.reserveFor(reach);
            const arena_lg = try hy4_plan.run(m, &same_narrow, null, .all);
            defer _ = mlx.mlx_array_free(arena_lg);
            try mlx.check(mlx.mlx_array_eval(arena_lg));
            const got = (mlx.mlx_array_data_float32(arena_lg) orelse return error.TestNoLogits)[0 .. 8 * vocab];
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
        }
    }
}
