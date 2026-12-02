//! Hy4-Flash on the static bill (D97 Everywhere): at load time, worst-case narrow envelopes (decode, verify, replay,
//! draft, joined, samples) and worst-case wide envelopes (prefill chunk + image encode) are dry-probed via
//! `plan_region.needWithGuard` to size one shared Metal arena `[host ring x 2 | scratch]` with explicit fragmentation
//! headroom. Both narrow and wide phases execute through the same D97 first-fit region allocator (`core.beginNarrow` /
//! `core.beginWide`).
const std = @import("std");
const mlx = @import("../mlx.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const log = @import("../log.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_joined = @import("hy4_joined.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_hc = @import("hy4_hc.zig");
const fwd = @import("hy4_forward.zig");
const manifest = @import("../pipeline_manifest.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
const Model = hy4_model.Model;
const Readout = Model.Readout;
const KVQuantConfig = @import("../kv_quant.zig").KVQuantConfig;
const Drafter = @import("hy4_dfly.zig").Drafter;
const exl3 = @import("sushi_exl3");
const GemmScope = exl3.linear.GemmScope;

const joined_rows_max: usize = @intCast(@import("sushi_exl3").project_rows.NAX_ROWS_MAX);
pub const max_group_templates: usize = 64;

pub fn joinedRows(config: *const @import("../model.zig").ModelConfig) usize {
    return @import("hy4_sched.zig").coolerRows(config).rows;
}

/// One shape a dry probe executes: `rows` rows after a state `n` rows deep.
pub const Probe = struct {
    rows: usize,
    readout: Readout,
    keep_hidden: bool,
    kv: KVQuantConfig,
    n: usize = 0,
    phase: Phase = .forward,
    drafter: ?*const Drafter = null,
    groups: []const u16 = &.{},
    ns: []const usize = &.{},
    lm_head_nax: bool = false,
};

pub const Phase = enum {
    forward,
    draft,
    wide,
    joined,
};

pub const Encode = struct { tower: *const @import("hy4_vision.zig").Tower, max_patches: u64 };
pub const ArenaHost = plan.arena_host.ArenaHost;

pub const Plans = struct {
    gpa: std.mem.Allocator,
    alignment: u64 = plan.region.default_alignment,
    guard: u64 = plan.region.test_guard,
    reach: usize,
    joined: usize = 0,
    kv: KVQuantConfig,
    drafter: ?*const Drafter = null,
    sample: @import("hy4_sample_plan.zig").State = .{},
    narrow: plan.region.Need = .{},
    encode: plan.region.Need = .{},
    region: plan.region.Need = .{},
    region_rows: usize = 0,
    wide_cache: plan.probe.WideCache = .empty,
    host: ArenaHost = .{},
    envelope_key: ?[32]u8 = null,
    envelope_dirty: bool = false,

    /// Combined shared wide arena layout across narrow and wide prefill/encode envelopes.
    pub fn layoutWith(p: *const Plans, wide_need: plan.region.Need) plan.region.Layout {
        return p.host.layoutFor(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    /// Exact Metal bytes this load bills on the ledger's `arena` line (own narrow arena + shared wide delta).
    pub fn billedArenaBytesWith(p: *const Plans, wide_need: plan.region.Need) u64 {
        return p.host.billedArenaBytes(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    pub fn deinit(p: *Plans, gpa: std.mem.Allocator) void {
        p.host.deinit();
        p.sample.deinit();
        p.wide_cache.deinit(gpa);
        gpa.destroy(p);
    }
};

pub const Passes = plan.probe.Passes;

pub const Ids = enum { zeros, spread };

pub fn draftProbe(d: *const Drafter, c: *const hy4_config.Config, kv: KVQuantConfig, n: usize) Probe {
    return .{ .rows = c.dfly.draft + 1, .readout = .all, .keep_hidden = true, .kv = kv, .n = n, .phase = .draft, .drafter = d };
}

fn recordPasses(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids: Ids) !Passes {
    const Ctx = struct { m: *Model, probe: Probe, reach: usize, fill: core.Fill, ids: Ids };
    const runOne = struct {
        fn f(c: Ctx, alloc: std.mem.Allocator, driver: *plan.Driver) !plan_trace.Trace {
            return recordPass(c.m, alloc, c.probe, c.reach, c.fill, c.ids, driver);
        }
    }.f;
    return plan.probe.recordPasses(gpa, Ctx{ .m = m, .probe = probe, .reach = reach, .fill = fill, .ids = ids }, runOne);
}

fn recordPass(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver) !plan_trace.Trace {
    if (probe.phase == .draft) return if (probe.groups.len > 0) recordDraftBatch(m, gpa, probe, reach, fill, ids_kind, driver) else recordDraft(m, gpa, probe, reach, fill, driver);
    if (probe.phase == .joined) return if (probe.groups.len > 0) recordJoinedGroups(m, gpa, probe, reach, fill, ids_kind, driver) else recordJoined(m, gpa, probe, reach, fill, ids_kind, driver);
    const own = m.lendOwn();
    defer own.end();
    const keep_was = m.keep_hidden;
    defer m.keep_hidden = keep_was;
    m.keep_hidden = probe.keep_hidden;
    const kv_was = m.own.kv;
    defer m.own.kv = kv_was;
    m.own.kv = probe.kv;
    const held = m.logits_fixed;
    const turn = m.logits_turn;
    m.logits_fixed = .{ null, null };
    defer {
        m.freeLogitsBlocks();
        m.logits_fixed = held;
        m.logits_turn = turn;
    }
    m.reset();
    defer m.reset();
    {
        var rec = plan.Recorder.begin(gpa);
        defer rec.deinit();
        var state_driver: plan.Driver = .{ .gpa = gpa };
        defer state_driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
        defer core.endRecording() catch {};
        try m.dryState(probe.n, reach);
        if (held[0] != null) try m.makeLogitsBlocks();
    }
    const ids = try gpa.alloc(u32, probe.rows);
    defer gpa.free(ids);
    spreadIds(&m.config, ids, ids_kind);
    const wide_ok = probe.phase == .wide or probe.rows > @as(usize, @intCast(fwd.verify_rows_max));
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        const scope = if (wide_ok) try GemmScope.begin() else null;
        defer if (scope) |sc| sc.end();
        const lg = try m.forwardServed(ids, null, probe.readout);
        if (probe.readout != .none) _ = mlx.mlx_array_free(lg);
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[plan] an ask of {d} B outlives a forward of {d} rows at {d} (ordinal {d})\n", .{ rec.asks.items[at].bytes, probe.rows, probe.n, at });
        }
        return e;
    };
}

fn recordJoined(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver) !plan_trace.Trace {
    const max_rows = joined_rows_max;
    const n = probe.rows;
    if (n == 0 or n > max_rows) return error.Hy4RowsWidth;
    const own = m.lendOwn();
    defer own.end();
    const keep_was = m.keep_hidden;
    defer m.keep_hidden = keep_was;
    m.keep_hidden = probe.keep_hidden;
    const reqs = try gpa.alloc(hy4_model.Request, n);
    defer gpa.free(reqs);
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    var segs: [max_rows]hy4_joined.Seg = undefined;
    var ids: [max_rows]u32 = undefined;
    m.reset();
    defer m.reset();
    {
        var rec = plan.Recorder.begin(gpa);
        defer rec.deinit();
        var state_driver: plan.Driver = .{ .gpa = gpa };
        defer state_driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
        defer core.endRecording() catch {};
        for (0..n) |i| {
            reqs[i] = try hy4_model.Request.init(gpa, 0);
            made = i + 1;
            reqs[i].kv = probe.kv;
            const lent = m.lend(&reqs[i]);
            defer lent.end();
            const ni = if (probe.ns.len > 0) probe.ns[i] else probe.n;
            try m.dryState(ni, reach);
        }
    }
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        const push = m.pushRowsLmHeadNax(if (probe.lm_head_nax) true else null);
        defer push.end();
        const scope = try GemmScope.begin();
        defer scope.end();
        spreadIds(&m.config, ids[0..n], ids_kind);
        for (0..n) |i| segs[i] = .{ .request = &reqs[i], .id = ids[i] };
        const joined = try hy4_joined.extendRows(m, segs[0..n]);
        _ = mlx.mlx_array_free(joined);
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[plan] an ask of {d} B outlives a joined tick of {d} rows at {d} (ordinal {d})\n", .{ rec.asks.items[at].bytes, probe.rows, probe.n, at });
        }
        return e;
    };
}

fn recordJoinedGroups(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver) !plan_trace.Trace {
    const max_slots = hy4_config.max_concurrent_slots;
    const n = probe.groups.len;
    if (n == 0 or n > max_slots) return error.Hy4RowsWidth;
    const own = m.lendOwn();
    defer own.end();
    const keep_was = m.keep_hidden;
    defer m.keep_hidden = keep_was;
    m.keep_hidden = probe.keep_hidden;
    const held = m.logits_fixed;
    const turn = m.logits_turn;
    m.logits_fixed = .{ null, null };
    defer {
        m.freeLogitsBlocks();
        m.logits_fixed = held;
        m.logits_turn = turn;
    }
    const reqs = try gpa.alloc(hy4_model.Request, n);
    defer gpa.free(reqs);
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    var ids: [max_slots][fwd.verify_rows_max]u32 = undefined;
    var groups: [max_slots]hy4_joined.Group = undefined;
    m.reset();
    defer m.reset();
    {
        var rec = plan.Recorder.begin(gpa);
        defer rec.deinit();
        var state_driver: plan.Driver = .{ .gpa = gpa };
        defer state_driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
        defer core.endRecording() catch {};
        for (0..n) |i| {
            reqs[i] = try hy4_model.Request.init(gpa, 0);
            made = i + 1;
            reqs[i].kv = probe.kv;
            const lent = m.lend(&reqs[i]);
            defer lent.end();
            const ni = if (probe.ns.len > 0) probe.ns[i] else probe.n;
            try m.dryState(ni, reach);
            try m.makeRequestLogits(&reqs[i]);
        }
        if (held[0] != null) try m.makeLogitsBlocks();
    }
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        const push = m.pushRowsLmHeadNax(if (probe.lm_head_nax) true else null);
        defer push.end();
        const scope = try GemmScope.begin();
        defer scope.end();
        for (0..n) |i| {
            const w: usize = probe.groups[i];
            spreadIds(&m.config, ids[i][0..w], ids_kind);
            groups[i] = .{ .request = &reqs[i], .ids = ids[i][0..w] };
        }
        const joined = try hy4_joined.extendGroups(m, groups[0..n]);
        var start: usize = 0;
        for (groups[0..n], 0..) |g, i| {
            const v = try hy4_joined.writeGroupBlock(g.request, joined, @intCast(start), @intCast(start + probe.groups[i]), m.logits_rows, m.s);
            _ = mlx.mlx_array_free(v);
            start += probe.groups[i];
        }
        _ = mlx.mlx_array_free(joined);
    }
    return rec.end();
}

fn recordDraft(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, driver: *plan.Driver) !plan_trace.Trace {
    const d = probe.drafter orelse return error.Hy4DflyMissing;
    if (probe.n == 0) return error.Hy4DflyNoContext;
    const own = m.lendOwn();
    defer own.end();
    const keep_was = m.keep_hidden;
    defer m.keep_hidden = keep_was;
    m.keep_hidden = true;
    const kv_was = m.own.kv;
    defer m.own.kv = kv_was;
    m.own.kv = probe.kv;
    m.reset();
    defer m.reset();
    {
        var rec = plan.Recorder.begin(gpa);
        defer rec.deinit();
        var state_driver: plan.Driver = .{ .gpa = gpa };
        defer state_driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
        defer core.endRecording() catch {};
        try m.dryState(probe.n - 1, reach);
        _ = mlx.mlx_array_free(try m.forwardReadout(&.{0}, .none));
    }
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        var drafted = try d.draftLimit(m, 0, probe.rows - 1);
        drafted.deinit();
    }
    return rec.end();
}

fn recordDraftBatch(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver) !plan_trace.Trace {
    const d = probe.drafter orelse return error.Hy4DflyMissing;
    const n = probe.groups.len;
    if (n < 2 or n > Drafter.max_batch_slots) return error.Hy4RowsWidth;
    const own = m.lendOwn();
    defer own.end();
    const keep_was = m.keep_hidden;
    defer m.keep_hidden = keep_was;
    m.keep_hidden = true;
    const reqs = try gpa.alloc(hy4_model.Request, n);
    defer gpa.free(reqs);
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    m.reset();
    defer m.reset();
    {
        var rec = plan.Recorder.begin(gpa);
        defer rec.deinit();
        var state_driver: plan.Driver = .{ .gpa = gpa };
        defer state_driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
        defer core.endRecording() catch {};
        for (0..n) |i| {
            const ni = if (probe.ns.len > 0) probe.ns[i] else probe.n;
            if (ni == 0) return error.Hy4DflyNoContext;
            reqs[i] = try hy4_model.Request.init(gpa, 0);
            made = i + 1;
            reqs[i].kv = probe.kv;
            const lent = m.lend(&reqs[i]);
            defer lent.end();
            try m.dryState(ni, reach);
            try m.dryHandover();
        }
    }
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        const scope = try GemmScope.begin();
        defer scope.end();
        var req_ptrs: [Drafter.max_batch_slots]*hy4_model.Request = undefined;
        for (0..n) |i| req_ptrs[i] = &reqs[i];
        var t1s: [Drafter.max_batch_slots]u32 = undefined;
        spreadIds(&m.config, t1s[0..n], ids_kind);
        var out: [Drafter.max_batch_slots]Drafter.Draft = undefined;
        try d.draftBatch(m, req_ptrs[0..n], t1s[0..n], probe.rows, out[0..n]);
        for (out[0..n]) |*dr| dr.deinit();
    }
    return rec.end();
}

/// Records `probe` under both fills and zero vs spread ids to prove data never steers unannotated allocations.
pub fn recordChecked(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize) !Passes {
    const Seed = struct { fill: core.Fill, ids: Ids };
    const Ctx = struct { m: *Model, probe: Probe, reach: usize };
    const runOne = struct {
        fn f(c: Ctx, alloc: std.mem.Allocator, seed: Seed, driver: *plan.Driver) !plan_trace.Trace {
            return recordPass(c.m, alloc, c.probe, c.reach, seed.fill, seed.ids, driver);
        }
    }.f;
    var mm: plan.probe.Mismatch = undefined;
    return plan.probe.recordChecked(
        gpa,
        Seed{ .fill = .zeros, .ids = .zeros },
        Seed{ .fill = .ramp, .ids = .spread },
        &mm,
        Ctx{ .m = m, .probe = probe, .reach = reach },
        runOne,
    ) catch |e| switch (e) {
        error.ProbeDataSteers => {
            switch (mm) {
                .pass_count => |pc| log.err("[plan] a forward of {d} rows at {d} records {d} passes over one input and {d} over another: its data steers a choice no `plan.choose` declares\n", .{ probe.rows, probe.n, pc.first, pc.second }),
                .trace => |tr| log.err("[plan] a forward of {d} rows at {d} records two shapes over two inputs (pass {d}, {t} at {d}: {d} B against {d} B): its data steers a size no `plan.bound` declares\n", .{ probe.rows, probe.n, tr.pass, tr.diff.what, tr.diff.at, tr.first_bytes, tr.second_bytes }),
            }
            return error.Hy4PlanDataSteers;
        },
        else => return e,
    };
}

fn spreadIds(c: *const hy4_config.Config, ids: []u32, kind: Ids) void {
    switch (kind) {
        .zeros => @memset(ids, 0),
        .spread => for (ids, 0..) |*id, i| {
            var v: u32 = @intCast((i * 7919 + 3) % c.vocab);
            if (c.image_id != 0 and v == c.image_id) v = (v + 1) % c.vocab;
            id.* = v;
        },
    }
}

fn measureProbe(m: *Model, p: *Plans, probe: Probe) !void {
    var passes = try recordChecked(m, p.gpa, probe, p.reach);
    defer passes.deinit();
    try plan.probe.foldNeed(p.gpa, &p.narrow, &passes, p.alignment, p.guard);
}

/// Measures a joined-groups probe at `depth` for both default SIMD `lmHead` and (past `PROJECT_ROWS_MAX`) `lm_head_nax`.
fn measureJoinedGroupProbe(
    m: *Model,
    p: *Plans,
    kv: KVQuantConfig,
    groups: []const u16,
    sum_ti: usize,
    depth: usize,
    probes: *usize,
) !void {
    try measureProbe(m, p, .{ .rows = sum_ti, .readout = .all, .keep_hidden = m.keep_hidden, .kv = kv, .n = depth, .phase = .joined, .groups = groups });
    probes.* += 1;
    if (sum_ti > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) and exl3.kernels.gemmNaxOn()) {
        try measureProbe(m, p, .{ .rows = sum_ti, .readout = .all, .keep_hidden = m.keep_hidden, .kv = kv, .n = depth, .phase = .joined, .groups = groups, .lm_head_nax = true });
        probes.* += 1;
    }
}

/// Sizes Hy4-Flash's D97 narrow arena envelopes from worst-case dry probes (no exact-trace book or cartesian sweeps).
pub fn record(m: *Model, gpa: std.mem.Allocator, reach: usize, drafter: ?*const Drafter, kv: KVQuantConfig, encode: ?Encode, joined: usize) !*Plans {
    const drafts = drafter != null;
    const t0 = @import("../load_clock.zig").now();
    try m.probeWide();
    const p = try gpa.create(Plans);
    p.* = .{
        .gpa = gpa,
        .reach = reach,
        .joined = if (joined > 1) @min(joined, joined_rows_max) else 0,
        .kv = kv,
        .drafter = drafter,
    };
    errdefer p.deinit(gpa);

    m.logits_rows = @intCast(@max(@as(usize, @intCast(fwd.verify_rows_max)), @min(p.joined, hy4_config.max_concurrent_slots)));
    try m.makeLogitsBlocks();
    try m.makeIdsBlock();

    const c = &m.config;
    var probes: usize = 0;

    // 1. Serial 1-row decode at shallow (past group=1) and deepest context (past window/threshold/split).
    const serial_pos = [_]usize{ 0, @min(1, reach -| 1), @min(c.window + 1, reach -| 1), reach -| 1 };
    for (serial_pos, 0..) |n, idx| {
        if (idx > 0 and n == serial_pos[idx - 1]) continue;
        try measureProbe(m, p, .{ .rows = 1, .readout = .last, .keep_hidden = drafts or m.keep_hidden, .kv = kv, .n = n });
        probes += 1;
        if (drafts) {
            try measureProbe(m, p, .{ .rows = 1, .readout = .all, .keep_hidden = true, .kv = kv, .n = n });
            probes += 1;
        }
    }

    // 2. Drafter verify blocks, rollback replay, single draft, and batched draft.
    const verify_max: usize = @min(@as(usize, @intCast(fwd.verify_rows_max)), reach);
    if (drafts) {
        if (verify_max >= 2) {
            for ([_]usize{ 2, verify_max }) |vr| {
                const n_deep = reach -| vr;
                try measureProbe(m, p, .{ .rows = vr, .readout = .all, .keep_hidden = true, .kv = kv, .n = n_deep });
                probes += 1;
                if (straddleDepth(c, reach, vr)) |n_straddle| if (n_straddle != n_deep) {
                    try measureProbe(m, p, .{ .rows = vr, .readout = .all, .keep_hidden = true, .kv = kv, .n = n_straddle });
                    probes += 1;
                };
                if (vr == verify_max) break;
            }
        }
        const replay_max = @min(verify_max -| 1, reach -| 1);
        if (replay_max >= 1) {
            try measureProbe(m, p, .{ .rows = replay_max, .readout = .none, .keep_hidden = true, .kv = kv, .n = reach -| replay_max });
            probes += 1;
        }
        if (drafter) |d| if (reach > c.dfly.draft + 1) {
            const draft_deep = reach -| (c.dfly.draft + 1);
            try measureProbe(m, p, draftProbe(d, c, kv, draft_deep));
            probes += 1;
            if (reach > 2) {
                try measureProbe(m, p, draftProbe(d, c, kv, 1));
                probes += 1;
            }
            if (p.joined > 2) {
                var probe_slots: [joined_rows_max]usize = undefined;
                const valid_slots = joinedGroupProbeSlots(p.joined, &probe_slots);
                for (valid_slots, 0..) |slots, si| {
                    const n_use = groupDraftWidth(@as(usize, c.dfly.draft), p.joined, slots);
                    if (n_use == 0 or slots * (n_use + 1) > 64) continue;
                    var widths: [Drafter.max_batch_slots]u16 = @splat(@intCast(n_use));
                    try measureProbe(m, p, .{ .rows = n_use, .readout = .all, .keep_hidden = true, .kv = kv, .n = draft_deep, .phase = .draft, .drafter = d, .groups = widths[0..slots] });
                    probes += 1;
                    if (si + 1 == valid_slots.len and draft_deep != 1 and reach > n_use + 1) {
                        try measureProbe(m, p, .{ .rows = n_use, .readout = .all, .keep_hidden = true, .kv = kv, .n = 1, .phase = .draft, .drafter = d, .groups = widths[0..slots] });
                        probes += 1;
                    }
                    // Also measure the 9..16-row BF16 NAX arm when `n_use` runs 17..32-row INT8, and the SIMD arm
                    // (`total <= PROJECT_ROWS_MAX`) when `n_use` runs NAX, so pre-draft clamping stays within `p.narrow`.
                    const bf16_cap: usize = @intCast(exl3.project_rows.ROWS_NAX_BF16_MAX);
                    if (slots * (n_use + 1) > bf16_cap) {
                        const bf16_w = @min(n_use, bf16_cap / slots -| 1);
                        if (bf16_w >= 1 and bf16_w < n_use) {
                            var bf16_widths: [Drafter.max_batch_slots]u16 = @splat(@intCast(bf16_w));
                            try measureProbe(m, p, .{ .rows = bf16_w, .readout = .all, .keep_hidden = true, .kv = kv, .n = draft_deep, .phase = .draft, .drafter = d, .groups = bf16_widths[0..slots] });
                            probes += 1;
                        }
                    }
                    if (slots * (n_use + 1) > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX))) {
                        const simd_w = @min(n_use, @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) / slots -| 1);
                        if (simd_w >= 1 and simd_w < n_use) {
                            var simd_widths: [Drafter.max_batch_slots]u16 = @splat(@intCast(simd_w));
                            try measureProbe(m, p, .{ .rows = simd_w, .readout = .all, .keep_hidden = true, .kv = kv, .n = draft_deep, .phase = .draft, .drafter = d, .groups = simd_widths[0..slots] });
                            probes += 1;
                        }
                    }
                }
            }
        };
    }

    // 3. Joined decode and joined-groups verify envelopes.
    if (p.joined > 1) {
        const deep = reach -| 1;
        const max_plain = @min(p.joined, hy4_config.max_concurrent_slots);
        try measureProbe(m, p, .{ .rows = max_plain, .readout = .all, .keep_hidden = m.keep_hidden, .kv = kv, .n = deep, .phase = .joined });
        probes += 1;
        if (max_plain > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) and exl3.kernels.gemmNaxOn()) {
            try measureProbe(m, p, .{ .rows = max_plain, .readout = .all, .keep_hidden = m.keep_hidden, .kv = kv, .n = deep, .phase = .joined, .lm_head_nax = true });
            probes += 1;
        }
        if (drafter != null and p.joined > 2) {
            const bf16_cap: usize = @intCast(exl3.project_rows.ROWS_NAX_BF16_MAX);
            var probe_slots: [joined_rows_max]usize = undefined;
            const valid_slots = joinedGroupProbeSlots(p.joined, &probe_slots);
            for (valid_slots, 0..) |slots, si| {
                var templates: [max_group_templates][joined_rows_max]u16 = undefined;
                const n_tpl = groupWidthTemplates(@as(usize, c.dfly.draft), p.joined, slots, &templates);
                if (n_tpl > 0) {
                    var best_sum: usize = 0;
                    var best_ti: usize = 0;
                    var widest_w: u16 = 0;
                    var widest_sum: usize = 0;
                    var widest_ti: usize = 0;
                    var bf16_sum: usize = 0;
                    var bf16_ti: usize = 0;
                    for (0..n_tpl) |ti| {
                        var sum: usize = 0;
                        for (templates[ti][0..slots]) |w| sum += w;
                        if (sum > best_sum or (sum == best_sum and templates[ti][0] > templates[best_ti][0])) {
                            best_sum = sum;
                            best_ti = ti;
                        }
                        if (templates[ti][0] > widest_w or (templates[ti][0] == widest_w and sum > widest_sum)) {
                            widest_w = templates[ti][0];
                            widest_sum = sum;
                            widest_ti = ti;
                        }
                        if (sum <= bf16_cap and (sum > bf16_sum or (sum == bf16_sum and templates[ti][0] > templates[bf16_ti][0]))) {
                            bf16_sum = sum;
                            bf16_ti = ti;
                        }
                    }
                    var probe_tis: [3]usize = .{ best_ti, widest_ti, bf16_ti };
                    var probe_sums: [3]usize = .{ best_sum, widest_sum, bf16_sum };
                    var n_probes: usize = 1;
                    if (templates[widest_ti][0] > templates[best_ti][0]) {
                        probe_tis[n_probes] = widest_ti;
                        probe_sums[n_probes] = widest_sum;
                        n_probes += 1;
                    }
                    if (best_sum > bf16_cap and bf16_sum > 0 and bf16_ti != best_ti and (n_probes < 2 or bf16_ti != probe_tis[1])) {
                        probe_tis[n_probes] = bf16_ti;
                        probe_sums[n_probes] = bf16_sum;
                        n_probes += 1;
                    }
                    for (probe_tis[0..n_probes], probe_sums[0..n_probes]) |ti, sum_ti| {
                        const max_w = templates[ti][0];
                        const n_deep = reach -| max_w;
                        try measureJoinedGroupProbe(m, p, kv, templates[ti][0..slots], sum_ti, n_deep, &probes);
                        const n_straddle = straddleDepth(c, reach, max_w);
                        if (n_straddle) |ns| if (ns != n_deep) {
                            try measureJoinedGroupProbe(m, p, kv, templates[ti][0..slots], sum_ti, ns, &probes);
                        };
                        if (si + 1 == valid_slots.len and reach > max_w and 1 != n_deep and 1 != (n_straddle orelse 0)) {
                            try measureJoinedGroupProbe(m, p, kv, templates[ti][0..slots], sum_ti, 1, &probes);
                        }
                    }
                }
            }
        }
    }
    // 4. Image encode envelope.
    if (encode) |e| {
        p.encode = try @import("hy4_encode_plan.zig").need(e.tower, gpa, e.max_patches, p.alignment, p.guard);
    }

    const narrow_layout = plan.region.withNarrowHeadroom(p.narrow, p.alignment);
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[plan] {d} worst-case probes to {d}: raw narrow scratch {d} KB (with headroom {d} KB), host ring {d} KB x 2; recorded in {d} ms\n", .{ probes, reach, p.narrow.scratch >> 10, narrow_layout.scratch >> 10, narrow_layout.host >> 10, ms });
    return p;
}

pub fn build(m: *Model, gpa: std.mem.Allocator, reach: usize, drafter: ?*const Drafter, kv: KVQuantConfig, wide_rows: usize) !*Plans {
    const p = try record(m, gpa, reach, drafter, kv, null, 0);
    errdefer p.deinit(gpa);
    try makeArena(m, p, wide_rows);
    return p;
}

fn measureWide(m: *Model, p: *const Plans, most: *plan.region.Need, rows: usize, n: usize, readout: Readout) !void {
    if (rows == 0) return;
    var passes = try recordChecked(m, p.gpa, .{ .rows = rows, .readout = readout, .keep_hidden = m.keep_hidden, .kv = p.kv, .n = n, .phase = .wide }, p.reach);
    defer passes.deinit();
    try plan.probe.foldNeed(p.gpa, most, &passes, p.alignment, p.guard);
}

fn straddleDepth(c: *const hy4_config.Config, reach: usize, rows: usize) ?usize {
    const thr: usize = @as(usize, c.indexer.group_topk) * c.indexer.group;
    const dense = @min(@as(usize, @intCast(fwd.verify_rows_max)), thr, rows -| 1);
    return if (thr - dense + rows > reach) null else thr - dense;
}

/// Measures worst-case wide chunk region demand at `rows` width (cached by `rows` on `p.wide_cache`).
pub fn regionAt(m: *Model, p: *Plans, rows: usize) !plan.region.Need {
    if (p.wide_cache.get(rows)) |cached| return cached;
    const t0 = @import("../load_clock.zig").now();
    const span = @min(@as(usize, @import("../prefill_plan.zig").final_span_rows), rows);
    const widths = [_]usize{ rows, span, rows -| 1 };
    const n_widths: usize = if (rows > 1 and rows - 1 > span) 3 else if (span != rows and span > 0) 2 else 1;
    var most: plan.region.Need = .{};
    for (widths[0..n_widths]) |r| {
        try measureWide(m, p, &most, r, p.reach -| r, .last);
        try measureWide(m, p, &most, r, 0, .none);
        if (straddleDepth(&m.config, p.reach, r)) |n| {
            try measureWide(m, p, &most, r, n, .last);
        }
    }
    try p.wide_cache.put(p.gpa, rows, most);
    p.envelope_dirty = true;
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[plan] {d}-row prefill region: raw scratch {d} KB, host {d} KB; measured in {d} ms\n", .{ rows, most.scratch >> 10, most.host >> 10, ms });
    return most;
}

pub fn makeArena(m: *Model, p: *Plans, wide_rows: usize) !void {
    const wide_need: plan.region.Need = if (wide_rows > 0) try regionAt(m, p, wide_rows) else .{};
    p.region = wide_need;
    p.region_rows = wide_rows;
    try p.host.mount(p.narrow, wide_need.max(p.encode), p.alignment, p.guard, null, .within_wide);
    const layout = p.layoutWith(wide_need);
    log.info("[plan] arena ready: wide scratch {d} KB, host ring {d} KB x {d}; own narrow {d} KB (wide chunk {d})\n", .{ layout.g >> 10, layout.h >> 10, layout.replicas, p.host.narrowBytes() >> 10, wide_rows });
}

/// Deterministic shape specification for dry pipeline discovery across all served boundaries.
pub const WarmSpec = struct {
    rows: usize,
    n: usize,
    readout: Readout,
    phase: Phase = .forward,
    keep_hidden: bool = false,
};

fn appendUniqueWarmSpec(list: *std.ArrayList(WarmSpec), gpa: std.mem.Allocator, reach: usize, spec: WarmSpec) !void {
    if (spec.rows == 0 or spec.rows > reach or spec.n + spec.rows > reach) return;
    if (spec.readout == .all and spec.rows > @as(usize, @intCast(fwd.verify_rows_max))) return;
    for (list.items) |existing| if (std.meta.eql(existing, spec)) return;
    try list.append(gpa, spec);
}

/// Builds the minimal deduplicated set of dry probes covering every narrow template width (`1..narrow_cap`),
/// verifier/replay depth, group/window/sparse-threshold/straddle boundary, and wide prefill/DECODED boundary.
pub fn coveringProbes(
    gpa: std.mem.Allocator,
    c: *const hy4_config.Config,
    reach: usize,
    chunk: usize,
    beside: usize,
    keep_hidden: bool,
    drafts: bool,
) ![]WarmSpec {
    if (reach == 0) return gpa.alloc(WarmSpec, 0);
    var list: std.ArrayList(WarmSpec) = .empty;
    errdefer list.deinit(gpa);

    const narrow_cap: usize = @min(@import("../sampler_draw.zig").max_rows * 2 + 1, reach);
    const verify_max: usize = @min(@as(usize, @intCast(fwd.verify_rows_max)), reach);
    const decode_max: usize = @min(@as(usize, @import("sushi_exl3").kernels.DECODE_ROWS_MAX), reach);
    const g: usize = c.indexer.group;
    const thr: usize = @as(usize, c.indexer.group_topk) * g;
    const w: usize = c.window;
    const full_span: usize = @min(@as(usize, @intCast(hy4_model.attn_span)), reach);
    const g_span: usize = @min(full_span, @as(usize, @intCast(hy4_model.gathered_span)));
    const wide_chunk: usize = @min(@max(chunk, 1), reach);

    // 1. Shallow depths (n = 0 and n = 1) before sliding window and sparse indexer thresholds engage.
    try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = 0, .readout = .last, .keep_hidden = keep_hidden });
    if (drafts) try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = 0, .readout = .all, .keep_hidden = keep_hidden });
    if (keep_hidden) try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = 0, .readout = .last, .keep_hidden = false });
    if (verify_max >= 2) {
        for (2..verify_max + 1) |vr| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = 0, .readout = .all, .keep_hidden = keep_hidden });
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = 0, .readout = .last, .keep_hidden = keep_hidden });
        }
    }
    if (g > 1) {
        for ([_]usize{ g - 1, g, g + 1 }) |gw| {
            const ph: Phase = if (gw <= verify_max) .forward else .wide;
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = gw, .n = 0, .readout = .last, .phase = ph, .keep_hidden = keep_hidden });
        }
    }
    if (decode_max > verify_max) {
        for (verify_max + 1..decode_max + 1) |dr| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = dr, .n = 0, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
        }
    }
    if (decode_max + 1 <= narrow_cap) {
        const ph: Phase = if (decode_max + 1 <= verify_max) .forward else .wide;
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = decode_max + 1, .n = 0, .readout = .last, .phase = ph, .keep_hidden = keep_hidden });
    }
    if (narrow_cap > verify_max) {
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = narrow_cap, .n = 0, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
    }

    try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = 1, .readout = .last, .keep_hidden = keep_hidden });
    if (verify_max >= 2) {
        for (2..verify_max + 1) |vr| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = 1, .readout = .all, .keep_hidden = keep_hidden });
        }
    }
    if (drafts and verify_max >= 2) {
        for (1..verify_max) |rr| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rr, .n = 1, .readout = .none, .keep_hidden = true });
        }
    }

    // 2. Group close, sliding window, and sparse threshold / straddle boundaries.
    if (g > 2) {
        for ([_]usize{ g - 1, g, g + 1 }) |d| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = d, .readout = .last, .keep_hidden = keep_hidden });
        }
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 2, .n = g - 1, .readout = .all, .keep_hidden = keep_hidden });
    }
    if (w > 0) {
        for ([_]usize{ w -| 1, w, w + 1 }) |d| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = d, .readout = .last, .keep_hidden = keep_hidden });
        }
        if (verify_max >= 2) {
            for (2..verify_max + 1) |vr| {
                try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = w -| 1, .readout = .all, .keep_hidden = keep_hidden });
                if (w < thr or thr == 0) {
                    try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = w, .readout = .all, .keep_hidden = keep_hidden });
                }
            }
        }
        if (decode_max > verify_max and (w < thr or thr == 0)) {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = decode_max, .n = w, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
        }
    }
    if (thr > 1) {
        for ([_]usize{ thr - 1, thr, thr + 1 }) |d| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = d, .readout = .last, .keep_hidden = keep_hidden });
        }
        if (verify_max >= 2) {
            for (2..verify_max + 1) |vr| {
                try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = thr - 1, .readout = .all, .keep_hidden = keep_hidden });
                try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = thr, .readout = .all, .keep_hidden = keep_hidden });
            }
        }
        if (decode_max > verify_max) {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = decode_max, .n = thr - 1, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = decode_max, .n = thr, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
        }
    }

    // 3. Every narrow chunk width 1..narrow_cap at deep context past sliding window and sparse threshold.
    for (1..narrow_cap + 1) |r| {
        const n_deep = reach - r;
        const ph: Phase = if (r <= verify_max) .forward else .wide;
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = r, .n = n_deep, .readout = .last, .phase = ph, .keep_hidden = keep_hidden });
        if (r <= verify_max) {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = r, .n = n_deep, .readout = .all, .phase = .forward, .keep_hidden = keep_hidden });
        }
        if (drafts and r < verify_max) {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = r, .n = n_deep, .readout = .none, .phase = .forward, .keep_hidden = true });
        }
    }
    if (keep_hidden) {
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = reach - 1, .readout = .last, .keep_hidden = false });
        if (reach >= 2) try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 2, .n = reach - 2, .readout = .last, .keep_hidden = false });
    }

    // 4. Wide prefill widths covering unaligned tails, pooled/dense span switches, DECODED_MIN_ROWS, beside, and chunk.
    const decoded_min: usize = @intCast(@import("sushi_exl3").trunk_gemm.DECODED_MIN_ROWS);
    const wide_cands = [_]usize{
        narrow_cap + 1,
        64,
        100,
        128,
        full_span -| 1,
        full_span,
        full_span + 1,
        full_span + g_span,
        512,
        decoded_min,
        decoded_min + 1,
        beside,
        wide_chunk -| 1,
        wide_chunk,
    };
    for (wide_cands) |rw| {
        if (rw <= narrow_cap or rw > wide_chunk) continue;
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rw, .n = 0, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
        if (rw == wide_chunk) {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rw, .n = 0, .readout = .none, .phase = .wide, .keep_hidden = keep_hidden });
        }
        if (straddleDepth(c, reach, rw)) |ns| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rw, .n = ns, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
        }
        if (w > 1 and (thr == 0 or w < thr) and wide_chunk <= w) {
            const half_straddle = @max(@as(usize, 1), w -| (rw / 2));
            const win_straddle = if (half_straddle + rw <= reach) half_straddle else @max(@as(usize, 1), (w + 1) -| rw);
            if (win_straddle < w and win_straddle + rw > w) {
                try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rw, .n = win_straddle, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
            }
        }
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rw, .n = reach - rw, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
    }

    return list.toOwnedSlice(gpa);
}

/// Discovers and compiles all served Metal pipelines across `coveringProbes` with `core.dry_makes = true`
/// without executing GPU forwards or reading streamed SSD experts. Returns false when no plans exist or sealed.
pub fn makeWarmPipelines(m: *Model, gpa: std.mem.Allocator, chunk: usize, beside: usize) !bool {
    const p = m.plans orelse m.recorded orelse return false;
    if (core.sealed) return false;
    const drafts = p.drafter != null;
    const keep_h = drafts or m.keep_hidden;
    const specs = try coveringProbes(gpa, &m.config, p.reach, chunk, beside, keep_h, drafts);
    defer gpa.free(specs);

    const was_dry = core.dry_makes;
    core.dry_makes = true;
    defer core.dry_makes = was_dry;

    const made0 = core.pipelines;
    const t0 = @import("../load_clock.zig").now();
    var passes_ran: usize = 0;
    for (specs) |sp| {
        var passes = try recordPasses(m, gpa, .{
            .rows = sp.rows,
            .readout = sp.readout,
            .keep_hidden = sp.keep_hidden,
            .kv = p.kv,
            .n = sp.n,
            .phase = sp.phase,
        }, p.reach, .zeros, .spread);
        passes_ran += passes.traces.len;
        passes.deinit();
    }
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[hy4-plan] dry warm: {d} pipelines from {d} probes ({d} passes) in {d} ms\n", .{ core.pipelines - made0, specs.len, passes_ran, ms });
    return true;
}

fn isNarrowForward(m: *const Model, p: *const Plans, ids: []const u32, vision: ?Model.VisionRows, req_: *const hy4_model.Request) bool {
    if (m.splicesImage(ids, vision) or !std.meta.eql(req_.kv, p.kv)) return false;
    const verify_max: usize = if (p.drafter != null) @intCast(fwd.verify_rows_max) else 1;
    return ids.len >= 1 and ids.len <= verify_max;
}

/// Runs a forward on the shared arena: narrow decode/verify/replay uses `.narrow`; wider prefill chunks, image
/// splices, or alternate KV widths use `.wide`.
pub fn run(m: *Model, ids: []const u32, vision: ?Model.VisionRows, readout: Readout) !mlx.mlx_array {
    const p = m.plans orelse return m.forwardServed(ids, vision, readout);
    const req_ = m.reqConst();
    if (m.bound) |r| if (!m.isParkedSeat(r) and m.logits_fixed[0] != null) try m.makeRequestLogits(r);
    if (!isNarrowForward(m, p, ids, vision, req_)) return wide(m, p, ids, vision, readout);
    var narrow = try p.host.beginNarrow();
    defer narrow.deinit();
    const logits = try m.forwardServed(ids, vision, readout);
    errdefer _ = mlx.mlx_array_free(logits);
    try narrow.finish();
    return logits;
}

fn wide(m: *Model, p: *const Plans, ids: []const u32, vision: ?Model.VisionRows, readout: Readout) !mlx.mlx_array {
    const at = m.reqConst().pos;
    var wide_guard = try p.host.beginWide();
    defer wide_guard.deinit();
    const logits = blk: {
        const scope = try GemmScope.begin();
        defer scope.end();
        break :blk m.forwardServed(ids, vision, readout);
    } catch |e| {
        wide_guard.deinit();
        if (core.refused_wide) |r| {
            log.err("[plan] a forward of {d} rows at {d} asked {d} KB of the region's {s}, past the {d} KB the load holds (measured at {d}-row chunks)\n", .{ ids.len, at, r.asked >> 10, if (r.host) "host ring" else "scratch", r.room >> 10, p.region_rows });
            return error.WideFull;
        }
        return e;
    };
    errdefer _ = mlx.mlx_array_free(logits);
    try wide_guard.finish();
    return logits;
}

pub fn runDraft(m: *Model, d: *const Drafter, t1: u32) !Drafter.Draft {
    return runDraftLimit(m, d, t1, null);
}

/// `runDraft` capped to `max_drafts` slots (clamped to `m.config.dfly.draft`).
pub fn runDraftLimit(m: *Model, d: *const Drafter, t1: u32, max_drafts: ?usize) !Drafter.Draft {
    const cap: usize = m.config.dfly.draft;
    const n_draft: usize = @min(max_drafts orelse cap, cap);
    const p = m.plans orelse return d.draftLimit(m, t1, n_draft);
    if (!std.meta.eql(m.reqConst().kv, p.kv)) return d.draftLimit(m, t1, n_draft);
    var narrow = try p.host.beginNarrow();
    defer narrow.deinit();
    var drafted = try d.draftLimit(m, t1, n_draft);
    errdefer drafted.deinit();
    try narrow.finish();
    return drafted;
}

pub fn runDraftBatch(
    m: *Model,
    d: *const Drafter,
    reqs: []const *hy4_model.Request,
    t1s: []const u32,
    max_drafts: usize,
    out_drafts: []Drafter.Draft,
) !void {
    const n = reqs.len;
    if (n == 0 or t1s.len != n or out_drafts.len != n) return error.Hy4RowsWidth;
    const n_use = @min(max_drafts, @as(usize, m.config.dfly.draft));
    if (n_use == 0) return error.Hy4RowsWidth;
    if (n == 1 or n * (n_use + 1) > 64) {
        var made: usize = 0;
        errdefer for (out_drafts[0..made]) |*b| b.deinit();
        for (reqs, t1s, out_drafts) |r, t1, *dst| {
            const lent = m.lend(r);
            defer lent.end();
            dst.* = try runDraftLimit(m, d, t1, n_use);
            made += 1;
        }
        return;
    }
    const p = m.plans orelse {
        const scope = try GemmScope.begin();
        defer scope.end();
        return d.draftBatch(m, reqs, t1s, n_use, out_drafts);
    };
    for (reqs) |r| if (!std.meta.eql(r.kv, p.kv)) {
        var made: usize = 0;
        errdefer for (out_drafts[0..made]) |*b| b.deinit();
        for (reqs, t1s, out_drafts) |rq, t1, *dst| {
            const lent = m.lend(rq);
            defer lent.end();
            dst.* = try runDraftLimit(m, d, t1, n_use);
            made += 1;
        }
        return;
    };
    var narrow = try p.host.beginNarrow();
    defer narrow.deinit();
    {
        const scope = try GemmScope.begin();
        defer scope.end();
        try d.draftBatch(m, reqs, t1s, n_use, out_drafts);
    }
    errdefer for (out_drafts) |*b| b.deinit();
    try narrow.finish();
}

pub fn beginJoined(m: *Model, segs: []const hy4_joined.Seg) !ArenaHost.NarrowGuard {
    const p = m.plans orelse return error.Hy4ModelMissing;
    for (segs) |sg| if (!std.meta.eql(sg.request.kv, p.kv)) {
        log.err("[plan] a joined tick's request holds a kv the load's plans do not: refused, never served in the wide region\n", .{});
        return error.Hy4JoinedKvUnplanned;
    };
    const max_plain = @min(p.joined, hy4_config.max_concurrent_slots);
    if (segs.len > max_plain) {
        log.err("[plan] a joined tick of {d} rows: the load plans plain joined ticks up to {d}\n", .{ segs.len, max_plain });
        return error.Hy4RowsWidth;
    }
    if (m.logits_fixed[0] != null) for (segs) |sg| try m.makeRequestLogits(sg.request);
    return p.host.beginNarrow();
}

pub fn endJoined(guard: *ArenaHost.NarrowGuard, segs: []const hy4_joined.Seg) !void {
    guard.finish() catch |e| {
        for (segs) |sg| sg.request.reset();
        return e;
    };
}

pub fn groupWidthTemplates(drafts: usize, joined: usize, slots: usize, out: *[max_group_templates][joined_rows_max]u16) usize {
    const max_g = joined_rows_max;
    if (drafts == 0 or slots < 2 or slots > max_g or slots >= joined) return 0;
    const uniform_max = fwd.groupRows(drafts, joined, slots);
    if (uniform_max < 2) return 0;
    const block_max = @min(drafts + 1, @as(usize, @intCast(fwd.verify_rows_max)));
    const max_w = @min(block_max, (joined - slots) + 1);
    if (max_w < 2) return 0;
    var count: usize = 0;
    const Helper = struct {
        fn add(dst: *[max_group_templates][max_g]u16, cnt: *usize, sl: usize, lim: usize, cap_w: usize, vals: []const u16) void {
            if (cnt.* >= dst.len or vals.len != sl) return;
            var sum: usize = 0;
            var any_multi = false;
            for (vals, 0..) |v, i| {
                if (v == 0 or v > cap_w) return;
                if (i > 0 and v > vals[i - 1]) return;
                if (v >= 2) any_multi = true;
                sum += v;
            }
            if (!any_multi or sum > lim) return;
            for (0..cnt.*) |j| if (std.mem.eql(u16, dst[j][0..sl], vals)) return;
            @memcpy(dst[cnt.*][0..sl], vals);
            cnt.* += 1;
        }
        fn addFill(dst: *[max_group_templates][max_g]u16, cnt: *usize, sl: usize, lim: usize, cap_w: usize, k: usize, hi: u16) void {
            if (k == 0 or k > sl) return;
            var row: [max_g]u16 = @splat(1);
            @memset(row[0..k], hi);
            add(dst, cnt, sl, lim, cap_w, row[0..sl]);
        }
    };
    for (2..uniform_max + 1) |w| {
        var row: [max_g]u16 = @splat(@intCast(w));
        Helper.add(out, &count, slots, joined, max_w, row[0..slots]);
    }
    switch (slots) {
        2 => {
            for ([_]u16{ 2, 3, 4, 5, 6 }) |w0| Helper.add(out, &count, 2, joined, max_w, &.{ w0, 1 });
            Helper.add(out, &count, 2, joined, max_w, &.{ 6, 2 });
            Helper.add(out, &count, 2, joined, max_w, &.{ 6, 4 });
            Helper.add(out, &count, 2, joined, max_w, &.{ 5, 2 });
            Helper.add(out, &count, 2, joined, max_w, &.{ 4, 2 });
        },
        3 => {
            for ([_]u16{ 2, 3, 4, 5, 6 }) |w| Helper.add(out, &count, 3, joined, max_w, &.{ w, w, 1 });
            for ([_]u16{ 2, 3, 4, 5, 6 }) |w| Helper.add(out, &count, 3, joined, max_w, &.{ w, 1, 1 });
            Helper.add(out, &count, 3, joined, max_w, &.{ 6, 4, 1 });
            Helper.add(out, &count, 3, joined, max_w, &.{ 5, 4, 1 });
        },
        4 => {
            for ([_]u16{ 2, 3, 4, 5, 6 }) |w| Helper.add(out, &count, 4, joined, max_w, &.{ w, w, 1, 1 });
            for ([_]u16{ 5, 4, 3, 2 }) |w| Helper.add(out, &count, 4, joined, max_w, &.{ w, w, w, 1 });
            for ([_]u16{ 2, 3, 4, 5, 6 }) |w| Helper.add(out, &count, 4, joined, max_w, &.{ w, 1, 1, 1 });
            Helper.add(out, &count, 4, joined, max_w, &.{ 6, 4, 4, 1 });
            Helper.add(out, &count, 4, joined, max_w, &.{ 5, 4, 4, 1 });
            Helper.add(out, &count, 4, joined, max_w, &.{ 4, 4, 2, 2 });
        },
        else => {
            for ([_]struct { hi: u16, max_k: usize }{
                .{ .hi = 6, .max_k = 4 },
                .{ .hi = 5, .max_k = 5 },
                .{ .hi = 4, .max_k = 7 },
                .{ .hi = 3, .max_k = 8 },
            }) |spec| {
                const lim_k = @min(spec.max_k, slots - 1);
                for (1..lim_k + 1) |k| Helper.addFill(out, &count, slots, joined, max_w, k, spec.hi);
            }
            for (1..slots) |k| Helper.addFill(out, &count, slots, joined, max_w, k, 2);
            const two_tier = [_][4]u16{
                .{ 5, 3, 3, 1 },
                .{ 4, 4, 3, 1 },
                .{ 4, 3, 3, 2 },
                .{ 4, 4, 2, 2 },
                .{ 4, 3, 1, 1 },
            };
            for (two_tier) |prefix| {
                var row: [max_g]u16 = @splat(1);
                @memcpy(row[0..4], &prefix);
                Helper.add(out, &count, slots, joined, max_w, row[0..slots]);
            }
        },
    }
    return count;
}

pub fn groupDraftWidth(drafts: usize, joined: usize, slots: usize) usize {
    if (drafts == 0 or slots < 2 or slots > Drafter.max_batch_slots or slots >= joined) return 0;
    var templates: [max_group_templates][joined_rows_max]u16 = undefined;
    const n_tpl = groupWidthTemplates(drafts, joined, slots, &templates);
    var max_w: usize = 0;
    for (templates[0..n_tpl]) |tpl| {
        if (tpl[0] > max_w) max_w = tpl[0];
    }
    if (n_tpl == 0 or max_w < 2) return 0;
    // Cap batched draft depth to the per-slot uniform share so high concurrency
    // (e.g. N=8 at cap=16) drafts 1 token in one lmHead pass rather than 5 sequential
    // passes that get clipped by the verify row budget.
    const share = fwd.groupRows(drafts, joined, slots) -| 1;
    const by_batch = (64 / slots) -| 1;
    return @min(share, @min(max_w -| 1, by_batch));
}

pub fn beginJoinedGroups(m: *Model, groups: []const hy4_joined.Group) !ArenaHost.NarrowGuard {
    const p = m.plans orelse return error.Hy4ModelMissing;
    var total_rows: usize = 0;
    for (groups) |g| {
        if (!std.meta.eql(g.request.kv, p.kv)) {
            log.err("[plan] a joined group tick's request holds a kv the load's plans do not: refused, never served in the wide region\n", .{});
            return error.Hy4JoinedKvUnplanned;
        }
        total_rows += g.ids.len;
    }
    if (groups.len > hy4_config.max_concurrent_slots or total_rows > p.joined) {
        log.err("[plan] a joined group tick of {d} slots / {d} rows: the load plans up to {d} slots / {d} rows\n", .{ groups.len, total_rows, hy4_config.max_concurrent_slots, p.joined });
        return error.Hy4RowsWidth;
    }
    if (m.logits_fixed[0] != null) for (groups) |g| try m.makeRequestLogits(g.request);
    return p.host.beginNarrow();
}

/// All valid slot counts (`2 <= slots <= joined / 2` and `slots <= Drafter.max_batch_slots`, where
/// `groupRows >= 2`) so every legal multi-slot concurrency width is covered by dry probes.
pub fn joinedGroupProbeSlots(joined: usize, out: *[joined_rows_max]usize) []usize {
    if (joined < 4) return out[0..0];
    const max_sl = @min(joined / 2, Drafter.max_batch_slots);
    var n: usize = 0;
    for (2..max_sl + 1) |sl| {
        out[n] = sl;
        n += 1;
    }
    return out[0..n];
}

pub fn endJoinedGroups(guard: *ArenaHost.NarrowGuard, groups: []const hy4_joined.Group) !void {
    guard.finish() catch |e| {
        for (groups) |g| g.request.reset();
        return e;
    };
}

pub const envelope_arch = "hy4flash";

/// Exact inputs steering Hy4-Flash's static-bill plan envelopes and latched HC grants.
pub const EnvelopeKeyInput = struct {
    manifest_key: manifest.Key,
    reach: usize,
    joined: usize,
    kv: KVQuantConfig,
    drafts: bool,
    dfly_draft: u32 = 0,
    dfly_layers: u32 = 0,
    dfly_targets_hash: [16]u8 = @splat('0'),
    keep_hidden: bool = false,
    serves_requests: bool = true,
    has_encode: bool = false,
    max_patches: u64 = 0,
    vision_attn_rows: u64 = 0,
    vision: hy4_config.Vision = .{},
    has_suppress: bool = false,
    alignment: u64 = plan.region.default_alignment,
    guard: u64 = plan.region.test_guard,
    streamed: bool = false,
    resident: bool = true,
    slots_per_layer: u16 = 0,
    drop_n: u16 = 0,
    has_engram: bool = false,
    engram_hash: [16]u8 = @splat('0'),
    embed_gpu: bool = false,
    embed_gather: bool = false,
    lm_head_stq: bool = false,
    trunk_stq: bool = false,
    trunk_dec_code: u32 = 0,
    expert_stq: bool = false,
    expert_dec_code: u32 = 0,
    dense_layers: u32 = 0,
    dense_inter: u32 = 0,
    nope_dim: u32 = 0,
    v_dim: u32 = 0,
    indexer_head_dim: u32 = 0,
    kinds_hash: [16]u8 = @splat('0'),
    image_id: u32 = 0,
    hc_tg: usize = 0,
    wide_on: bool = true,
    pick_tg: usize = 0,
    fwd_flags: u32 = 0,
    widen_block_bytes: u64 = 0,
    products: u8 = 0,
    prefetch_lead_rows: u8 = 0,
    trunk_rates_hash: [16]u8 = @splat('0'),
};

fn fwdFlagsMask() u32 {
    var mask: u32 = 0;
    const flags = [_]bool{
        fwd.hc_kernels_on,
        fwd.select_kernels_on,
        fwd.mix_norm_on,
        fwd.o_parts_on,
        fwd.o_rows_on,
        fwd.norm_kernel_on,
        fwd.chain_kernels_on,
        fwd.back_mix_on,
        fwd.rope_kernel_on,
        fwd.joined_attention_on,
        fwd.core_kernel_on,
        fwd.front_kernel_on,
        fwd.index_kernel_on,
    };
    for (flags, 0..) |f, i| {
        if (f) mask |= (@as(u32, 1) << @intCast(i));
    }
    return mask;
}

fn trunkRatesHash(m: *const Model) [16]u8 {
    var d: manifest.Digest = .{};
    for (m.layers[0..m.config.layers]) |*layer| {
        for ([_]@import("hy4_stq.zig").Lin{ layer.attn.gate, layer.attn.o }) |lin| {
            const sh: []const c_int = if (lin.stq) |bank| mlx.getShape(bank.w) else &.{};
            d.addInt("bank", if (sh.len > 0) @intCast(sh[sh.len - 1]) else 0);
        }
    }
    return d.hex();
}

fn kindsHash(c: *const hy4_config.Config) [16]u8 {
    var d: manifest.Digest = .{};
    const n = @min(c.layers, c.kinds.len);
    for (c.kinds[0..n]) |k| d.addInt("kind", @intFromEnum(k));
    return d.hex();
}

fn engramHash(e: *const hy4_config.Engram) [16]u8 {
    var d: manifest.Digest = .{};
    const n = @min(e.n, e.layers.len);
    d.addInt("n", n);
    d.addInt("heads", e.heads);
    d.addInt("hd", e.head_dim);
    d.addInt("max_ngram", e.max_ngram);
    for (e.layers[0..n], e.rows[0..n]) |l, r| {
        d.addInt("layer", l);
        d.addInt("rows", r);
    }
    return d.hex();
}

fn dflyTargetsHash(df: *const hy4_config.Dfly) [16]u8 {
    var d: manifest.Digest = .{};
    const n = @min(df.n_targets, df.targets.len);
    d.addInt("n", n);
    for (df.targets[0..n]) |t| d.addInt("target", t);
    return d.hex();
}

fn stqDecodeCode(dec: ?@import("sushi_exl3").format.Decode) u32 {
    const v = dec orelse return 0;
    const cb: u32 = @intFromEnum(v.codebook);
    const win: u32 = @intFromEnum(v.window);
    const tbl: u32 = if (v.table) |t| @as(u32, t) + 1 else 0;
    return 1 | (cb << 1) | (win << 9) | (tbl << 17);
}

pub fn envelopeKey(in: EnvelopeKeyInput) [32]u8 {
    var d: manifest.Digest = .{};
    d.add("plan envelope arch", envelope_arch);
    d.addInt("plan envelope version", manifest.envelope_version);
    d.add("manifest scope", &in.manifest_key.scope);
    d.add("manifest build", &in.manifest_key.build);
    d.addInt("reach", in.reach);
    d.addInt("joined", if (in.joined > 1) @min(in.joined, joined_rows_max) else 0);
    d.addInt("kv scheme", @intFromEnum(in.kv.scheme));
    d.addInt("kv bits", in.kv.bits);
    d.addInt("kv group", in.kv.group_size);
    d.addInt("drafts", @intFromBool(in.drafts));
    d.addInt("dfly draft", in.dfly_draft);
    d.addInt("dfly layers", in.dfly_layers);
    d.add("dfly targets", &in.dfly_targets_hash);
    d.addInt("keep hidden", @intFromBool(in.keep_hidden));
    d.addInt("serves requests", @intFromBool(in.serves_requests));
    d.addInt("has encode", @intFromBool(in.has_encode));
    d.addInt("max patches", in.max_patches);
    d.addInt("vision attn rows", in.vision_attn_rows);
    d.addInt("vision layers", in.vision.layers);
    d.addInt("vision hidden", in.vision.hidden);
    d.addInt("vision heads", in.vision.heads);
    d.addInt("vision inter", in.vision.inter);
    d.addInt("vision patch", in.vision.patch);
    d.addInt("vision merge", in.vision.merge);
    d.addInt("vision out", in.vision.out_hidden);
    d.addInt("vision qbits", if (in.vision.quant) |q| q.bits else 0);
    d.addInt("vision qgroup", if (in.vision.quant) |q| q.group else 0);
    d.addInt("has suppress", @intFromBool(in.has_suppress));
    d.addInt("alignment", in.alignment);
    d.addInt("guard", in.guard);
    d.addInt("streamed", @intFromBool(in.streamed));
    d.addInt("resident", @intFromBool(in.resident));
    d.addInt("slots per layer", in.slots_per_layer);
    d.addInt("drop n", in.drop_n);
    d.addInt("has engram", @intFromBool(in.has_engram));
    d.add("engram geom", &in.engram_hash);
    d.addInt("embed gpu", @intFromBool(in.embed_gpu));
    d.addInt("embed gather", @intFromBool(in.embed_gather));
    d.addInt("lm head stq", @intFromBool(in.lm_head_stq));
    d.addInt("trunk stq", @intFromBool(in.trunk_stq));
    d.addInt("trunk dec", in.trunk_dec_code);
    d.addInt("expert stq", @intFromBool(in.expert_stq));
    d.addInt("expert dec", in.expert_dec_code);
    d.addInt("dense layers", in.dense_layers);
    d.addInt("dense inter", in.dense_inter);
    d.addInt("nope dim", in.nope_dim);
    d.addInt("v dim", in.v_dim);
    d.addInt("indexer hd", in.indexer_head_dim);
    d.add("layer kinds", &in.kinds_hash);
    d.addInt("image id", in.image_id);
    d.addInt("hc tg", in.hc_tg);
    d.addInt("wide on", @intFromBool(in.wide_on));
    d.addInt("pick tg", in.pick_tg);
    d.addInt("fwd flags", in.fwd_flags);
    d.addInt("widen block bytes", in.widen_block_bytes);
    d.addInt("products", in.products);
    d.addInt("prefetch lead", in.prefetch_lead_rows);
    d.add("trunk rates", &in.trunk_rates_hash);
    return d.final();
}

pub fn envelopeKeyFor(
    manifest_key: manifest.Key,
    m: *const Model,
    reach: usize,
    drafter: ?*const Drafter,
    kv: KVQuantConfig,
    has_encode: bool,
    max_patches: u64,
    vision_attn_rows: u64,
    joined: usize,
    has_suppress: bool,
) [32]u8 {
    return envelopeKey(.{
        .manifest_key = manifest_key,
        .reach = reach,
        .joined = joined,
        .kv = kv,
        .drafts = drafter != null,
        .dfly_draft = m.config.dfly.draft,
        .dfly_layers = m.config.dfly.layers,
        .dfly_targets_hash = dflyTargetsHash(&m.config.dfly),
        .keep_hidden = m.keep_hidden,
        .serves_requests = m.serves_requests,
        .has_encode = has_encode,
        .max_patches = max_patches,
        .vision_attn_rows = vision_attn_rows,
        .vision = if (has_encode) (m.config.vision orelse .{}) else .{},
        .has_suppress = has_suppress,
        .streamed = m.streamed,
        .resident = if (m.experts) |e| e.plan.resident else true,
        .slots_per_layer = if (m.experts) |e| e.plan.slots_per_layer else 0,
        .drop_n = if (m.experts) |e| e.geometry.drop_n else 0,
        .has_engram = m.hash != null,
        .engram_hash = engramHash(&m.config.engram),
        .embed_gpu = m.embed_gpu != null,
        .embed_gather = m.embed_gather != null,
        .lm_head_stq = m.lm_head_stq != null,
        .trunk_stq = m.quant.trunk != null,
        .trunk_dec_code = stqDecodeCode(m.quant.trunk),
        .expert_stq = m.quant.expert != null,
        .expert_dec_code = stqDecodeCode(m.quant.expert),
        .dense_layers = m.config.dense_layers,
        .dense_inter = m.config.dense_inter,
        .nope_dim = m.config.nope_dim,
        .v_dim = m.config.v_dim,
        .indexer_head_dim = m.config.indexer.head_dim,
        .kinds_hash = kindsHash(&m.config),
        .image_id = m.config.image_id,
        .hc_tg = @import("../hc_kernels.zig").hc_tg,
        .wide_on = hy4_hc.wide_on,
        .pick_tg = @import("hy4_index.zig").pick_tg orelse 0,
        .fwd_flags = fwdFlagsMask(),
        .widen_block_bytes = fwd.widen_block_bytes,
        .products = @intFromEnum(fwd.products),
        .prefetch_lead_rows = m.prefetch_lead_rows,
        .trunk_rates_hash = trunkRatesHash(m),
    });
}

/// Restores `Plans` and `hy4_hc` grants from a verified cached envelope while running all mandatory fixed Metal
/// allocations and sampler setup. Returns null if the arch-private grants payload is malformed (caller falls back to
/// full `probeWide()` and dry probes).
pub fn restoreFromEnvelope(
    m: *Model,
    gpa: std.mem.Allocator,
    reach: usize,
    drafter: ?*const Drafter,
    kv: KVQuantConfig,
    joined: usize,
    masks: @import("hy4_sample_plan.zig").Masks,
    env: *const manifest.LoadedPlanEnvelope,
) !?*Plans {
    const t0 = @import("../load_clock.zig").now();
    if (!(try hy4_hc.decodeGrantsFor(env.extra, @intCast(m.config.hc_mult), @intCast(m.config.dim)))) return null;
    const p = try gpa.create(Plans);
    p.* = .{
        .gpa = gpa,
        .reach = reach,
        .joined = if (joined > 1) @min(joined, joined_rows_max) else 0,
        .kv = kv,
        .drafter = drafter,
        .narrow = .{ .scratch = env.narrow.scratch, .host = env.narrow.host },
        .encode = .{ .scratch = env.encode.scratch, .host = env.encode.host },
        .envelope_key = env.key,
        .envelope_dirty = false,
    };
    errdefer p.deinit(gpa);
    try cooler_pipelines.restoreWideEntries(gpa, &p.wide_cache, env.wide);

    m.logits_rows = @intCast(@max(@as(usize, @intCast(fwd.verify_rows_max)), @min(p.joined, hy4_config.max_concurrent_slots)));
    try m.makeLogitsBlocks();
    try m.makeIdsBlock();
    try @import("hy4_sample_plan.zig").initCached(m, p, masks);

    const narrow_layout = plan.region.withNarrowHeadroom(p.narrow, p.alignment);
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[hy4-plan] loaded cached envelope ({d} KB scratch, {d} KB host ring, {d} wide widths) in {d} ms; skipped probeWide and dry probes\n", .{
        narrow_layout.scratch >> 10,
        narrow_layout.host >> 10,
        env.wide.len,
        ms,
    });
    return p;
}

/// Persists `p`'s narrow, encode, wide_cache envelopes and latched `hy4_hc` grants beside the active manifest.
pub fn saveEnvelope(m: *const Model, p: *Plans) void {
    if (p.envelope_key == null) return;
    const grants_bytes = hy4_hc.encodeGrants(p.gpa, @intCast(m.config.hc_mult), @intCast(m.config.dim)) catch return;
    defer p.gpa.free(grants_bytes);
    cooler_pipelines.saveCachedEnvelope(p.gpa, envelope_arch, p.envelope_key, p.narrow, p.encode, &p.wide_cache, grants_bytes, &p.envelope_dirty);
}

test "hy4 plan: envelopeKey invalidates on every key input mutation" {
    const t = std.testing;
    const base: EnvelopeKeyInput = .{
        .manifest_key = .{ .scope = @splat('a'), .build = @splat('1') },
        .reach = 32768,
        .joined = 4,
        .kv = KVQuantConfig.engine_default,
        .drafts = true,
        .dfly_draft = 5,
        .dfly_layers = 1,
        .keep_hidden = true,
        .has_encode = true,
        .max_patches = 4096,
        .vision_attn_rows = 2048,
        .vision = .{ .layers = 24, .hidden = 1152, .heads = 16, .inter = 4304, .patch = 14, .merge = 2, .out_hidden = 2048 },
        .has_suppress = true,
        .streamed = true,
        .resident = false,
        .slots_per_layer = 32,
        .hc_tg = 512,
        .wide_on = true,
    };
    const k0 = envelopeKey(base);
    try t.expectEqualSlices(u8, &k0, &envelopeKey(base));

    var m_reach = base;
    m_reach.reach = 65536;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_reach)));

    var m_joined = base;
    m_joined.joined = 8;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_joined)));

    var m_kv = base;
    m_kv.kv = KVQuantConfig.dense;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_kv)));

    var m_drafts = base;
    m_drafts.drafts = false;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_drafts)));

    var m_enc = base;
    m_enc.has_encode = false;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_enc)));

    var m_patches = base;
    m_patches.max_patches = 9216;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_patches)));

    var m_slots = base;
    m_slots.slots_per_layer = 64;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_slots)));

    var m_sup = base;
    m_sup.has_suppress = false;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_sup)));

    var m_manifest = base;
    m_manifest.manifest_key.build = @splat('2');
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_manifest)));

    var m_tg = base;
    m_tg.hc_tg = 256;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_tg)));

    var m_wide = base;
    m_wide.wide_on = false;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_wide)));

    var m_serves = base;
    m_serves.serves_requests = false;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_serves)));

    var m_dense = base;
    m_dense.dense_inter = 8192;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_dense)));

    var m_dec = base;
    m_dec.trunk_dec_code = 7;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(m_dec)));
}

test "hy4 plan: joined-groups verify and batched draft probe slots are non-empty for every joined >= 4" {
    const t = std.testing;
    const drafts: usize = 5;
    // Document the invariant: slots == joined always returns 0 from groupWidthTemplates and groupDraftWidth.
    for (4..joined_rows_max + 1) |joined| {
        var templates: [max_group_templates][joined_rows_max]u16 = undefined;
        try t.expectEqual(@as(usize, 0), groupWidthTemplates(drafts, joined, joined, &templates));
        try t.expectEqual(@as(usize, 0), groupDraftWidth(drafts, joined, joined));
    }
    // Verify joinedGroupProbeSlots covers every valid slot count 2..min(joined/2, max_batch_slots) (including odd widths)
    // and valid templates + batched draft widths for every joined in 4..32 without silent truncation.
    var probe_slots_buf: [joined_rows_max]usize = undefined;
    for (4..joined_rows_max + 1) |joined| {
        const valid = joinedGroupProbeSlots(joined, &probe_slots_buf);
        const max_sl = @min(joined / 2, Drafter.max_batch_slots);
        try t.expectEqual(max_sl - 1, valid.len);
        for (valid, 2..) |sl, want_sl| {
            try t.expectEqual(want_sl, sl);
            var templates: [max_group_templates][joined_rows_max]u16 = undefined;
            const cnt = groupWidthTemplates(drafts, joined, sl, &templates);
            try t.expect(cnt > 0 and cnt < max_group_templates);
            try t.expect(groupDraftWidth(drafts, joined, sl) > 0);
        }
    }
    // Verify 16-row and 32-row mixed/uniform shapes stay strictly below max_group_templates and include 8x4=32 & 16x2=32.
    var tpl_buf: [max_group_templates][joined_rows_max]u16 = undefined;
    for (2..9) |slots| {
        const cnt = groupWidthTemplates(drafts, 16, slots, &tpl_buf);
        try t.expect(cnt > 0 and cnt < max_group_templates);
    }
    const cnt5 = groupWidthTemplates(drafts, 16, 5, &tpl_buf);
    for ([_][5]u16{ .{ 4, 4, 2, 2, 1 }, .{ 4, 3, 1, 1, 1 } }) |w| {
        var found = false;
        for (tpl_buf[0..cnt5]) |row| if (std.mem.eql(u16, row[0..5], &w)) {
            found = true;
            break;
        };
        try t.expect(found);
    }
    const cnt8 = groupWidthTemplates(drafts, 16, 8, &tpl_buf);
    const wants = [_][8]u16{
        .{ 6, 1, 1, 1, 1, 1, 1, 1 },
        .{ 5, 5, 1, 1, 1, 1, 1, 1 },
        .{ 4, 4, 3, 1, 1, 1, 1, 1 },
        .{ 3, 3, 3, 3, 1, 1, 1, 1 },
        .{ 2, 2, 2, 2, 2, 1, 1, 1 },
    };
    for (wants) |w| {
        var found = false;
        for (tpl_buf[0..cnt8]) |row| if (std.mem.eql(u16, row[0..8], &w)) {
            found = true;
            break;
        };
        try t.expect(found);
    }
    const cnt8_32 = groupWidthTemplates(drafts, 32, 8, &tpl_buf);
    try t.expect(cnt8_32 > 0 and cnt8_32 < max_group_templates);
    for ([_][8]u16{
        .{ 4, 4, 4, 4, 4, 4, 4, 4 },
        .{ 6, 6, 6, 6, 1, 1, 1, 1 },
        .{ 5, 5, 5, 5, 5, 1, 1, 1 },
    }) |w| {
        var found = false;
        for (tpl_buf[0..cnt8_32]) |row| if (std.mem.eql(u16, row[0..8], &w)) {
            found = true;
            break;
        };
        try t.expect(found);
    }
    const cnt16_32 = groupWidthTemplates(drafts, 32, 16, &tpl_buf);
    try t.expect(cnt16_32 > 0 and cnt16_32 < max_group_templates);
    const all2: [16]u16 = @splat(2);
    var found16 = false;
    for (tpl_buf[0..cnt16_32]) |row| if (std.mem.eql(u16, row[0..16], &all2)) {
        found16 = true;
        break;
    };
    try t.expect(found16);
}

test "hy4 plan: coveringProbes covers shallow boundaries, narrow 1..narrow_cap depths, straddles, decoded wide edges, and deduplicates" {
    const t = std.testing;
    const a = t.allocator;
    const rel_cfg = try hy4_config.parseText(hy4_config.release_file);

    const hasProbe = struct {
        fn find(list: []const WarmSpec, rows: usize, n: usize, readout: Readout, phase: Phase) bool {
            for (list) |p| if (p.rows == rows and p.n == n and p.readout == readout and p.phase == phase) return true;
            return false;
        }
        fn findAnyDepth(list: []const WarmSpec, rows: usize, readout: Readout, phase: Phase) bool {
            for (list) |p| if (p.rows == rows and p.readout == readout and p.phase == phase) return true;
            return false;
        }
    };

    // 1. Release geometry: reach=100000, chunk=4096, beside=2048, drafts=true.
    const reach: usize = 100_000;
    const rel = try coveringProbes(a, &rel_cfg, reach, 4096, 2048, true, true);
    defer a.free(rel);
    try t.expect(rel.len > 0);

    // Every entry must be unique (deduplicated).
    for (rel, 0..) |p0, i| {
        for (rel[i + 1 ..]) |p1| try t.expect(!std.meta.eql(p0, p1));
    }

    // Every narrow width 1..narrow_cap at deep past-threshold context, plus .all/.none on verify widths.
    const narrow_cap: usize = @import("../sampler_draw.zig").max_rows * 2 + 1;
    const verify_max: usize = @intCast(fwd.verify_rows_max);
    for (1..narrow_cap + 1) |r| {
        const ph: Phase = if (r <= verify_max) .forward else .wide;
        try t.expect(hasProbe.find(rel, r, reach - r, .last, ph));
        if (r <= verify_max) try t.expect(hasProbe.find(rel, r, reach - r, .all, .forward));
        if (r >= 1 and r < verify_max) try t.expect(hasProbe.find(rel, r, reach - r, .none, .forward));
    }

    // Shallow/boundary checks: n = 0, n = 1, indexer group edge, sliding window, sparse threshold.
    try t.expect(hasProbe.find(rel, 1, 0, .last, .forward));
    try t.expect(hasProbe.find(rel, 1, 1, .last, .forward));
    const rel_g: usize = rel_cfg.indexer.group;
    const rel_w: usize = rel_cfg.window;
    const rel_thr: usize = @as(usize, rel_cfg.indexer.group_topk) * rel_g;
    for ([_]usize{ rel_g - 1, rel_g, rel_g + 1, rel_w - 1, rel_w, rel_w + 1, rel_thr - 1, rel_thr, rel_thr + 1 }) |boundary| {
        try t.expect(hasProbe.find(rel, 1, boundary, .last, .forward));
    }
    var wide_group_cfg = rel_cfg;
    wide_group_cfg.indexer.group = 32;
    wide_group_cfg.indexer.group_topk = 64;
    const wg = try coveringProbes(a, &wide_group_cfg, reach, 4096, 2048, true, true);
    defer a.free(wg);
    for ([_]usize{ 31, 32, 33, 511, 512, 513, 2047, 2048, 2049 }) |boundary| {
        try t.expect(hasProbe.find(wg, 1, boundary, .last, .forward));
    }
    // Pre-threshold and straddle verify widths (window < thr, straddle thr - 1, direct_sparse at thr).
    for (2..verify_max + 1) |vr| {
        try t.expect(hasProbe.find(rel, vr, 0, .all, .forward));
        try t.expect(hasProbe.find(rel, vr, 1, .all, .forward));
        try t.expect(hasProbe.find(rel, vr, 512, .all, .forward));
        try t.expect(hasProbe.find(rel, vr, 2047, .all, .forward));
        try t.expect(hasProbe.find(rel, vr, 2048, .all, .forward));
    }

    // Wide edges: unaligned tail, full_span + 1, DECODED_MIN_ROWS, beside, chunk - 1, chunk.
    for ([_]usize{ narrow_cap + 1, 64, 100, 128, 255, 256, 257, 288, 512, 1024, 1025, 2048, 4095, 4096 }) |w_width| {
        try t.expect(hasProbe.find(rel, w_width, reach - w_width, .last, .wide));
        try t.expect(hasProbe.findAnyDepth(rel, w_width, .last, .wide));
    }

    // 2. Non-drafter tiny geometry: replays (.none) must not be emitted; degenerate reach == 0 empty.
    var tiny_cfg = rel_cfg;
    tiny_cfg.window = 8;
    tiny_cfg.indexer.group = 4;
    tiny_cfg.indexer.group_topk = 4;
    const tiny = try coveringProbes(a, &tiny_cfg, 128, 64, 32, false, false);
    defer a.free(tiny);
    for (tiny) |p| if (p.phase == .forward) try t.expect(p.readout != .none);

    // 3. Boundary nuances: synthetic w == 1 keeps decode_max at n = 1, and w < thr with wide_chunk <= w straddles w.
    var w1_cfg = rel_cfg;
    w1_cfg.window = 1;
    const w1 = try coveringProbes(a, &w1_cfg, reach, 4096, 2048, true, true);
    defer a.free(w1);
    const decode_max: usize = @intCast(@import("sushi_exl3").kernels.DECODE_ROWS_MAX);
    try t.expect(hasProbe.find(w1, 1, 2, .last, .forward));
    if (decode_max > verify_max) {
        try t.expect(hasProbe.find(w1, decode_max, 1, .last, .wide));
    }

    const w512 = try coveringProbes(a, &rel_cfg, reach, 512, 256, true, true);
    defer a.free(w512);
    for ([_]usize{ 64, 512 }) |rw| {
        var straddles_w = false;
        for (w512) |p| {
            if (p.rows == rw and p.phase == .wide and p.readout == .last and p.n > 0 and p.n < rel_w and p.n + p.rows > rel_w) {
                straddles_w = true;
                break;
            }
        }
        try t.expect(straddles_w);
    }

    const empty = try coveringProbes(a, &rel_cfg, 0, 4096, 2048, false, false);
    defer a.free(empty);
    try t.expectEqual(@as(usize, 0), empty.len);
}

test "hy4 plan: makeWarmPipelines declines sealed engine and model without plans cleanly" {
    const t = std.testing;
    var m: Model = undefined;
    m.plans = null;
    m.recorded = null;
    try t.expectEqual(false, try makeWarmPipelines(&m, t.allocator, 512, 0));

    var p: Plans = .{ .gpa = t.allocator, .reach = 32, .kv = KVQuantConfig.engine_default };
    m.plans = &p;
    const was_sealed = core.sealed;
    core.sealed = true;
    defer core.sealed = was_sealed;
    const dry_before = core.dry_makes;
    try t.expectEqual(false, try makeWarmPipelines(&m, t.allocator, 512, 0));
    try t.expectEqual(dry_before, core.dry_makes);
}
