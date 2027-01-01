//! Hy4-Flash on the static bill (D97 Everywhere): at load time, worst-case narrow envelopes (decode, verify, replay,
//! draft, joined, samples) and worst-case wide envelopes (prefill chunk + image encode) are dry-probed via
//! `plan_region.needWithGuard` to size one shared Metal arena `[host ring x 2 | scratch]` with explicit fragmentation
//! headroom. Both narrow and wide phases execute through the same D97 first-fit region allocator (`core.beginNarrow` /
//! `core.beginWide`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const log = @import("../log.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_joined = @import("hy4_joined.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_hc = @import("hy4_forward_call.zig").hc;
const fwd = @import("hy4_forward_call.zig").fwd;
const manifest = @import("../pipeline_manifest.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
const cooler_kit = @import("../arch/cooler_kit.zig");
const group_policy = @import("../group_spec_policy.zig");
const Model = hy4_model.Model;
const Readout = Model.Readout;
const KVQuantConfig = @import("../kv_quant.zig").KVQuantConfig;
const Drafter = @import("hy4_dfly.zig").Drafter;
const trellis = @import("sushi_trellis");
const GemmScope = trellis.linear.GemmScope;

const joined_rows_max: usize = @intCast(@import("sushi_trellis").project_rows.NAX_ROWS_MAX);
pub const max_group_templates: usize = 96;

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
    image_rows: u32 = 0,
};

pub const Phase = enum {
    forward,
    draft,
    wide,
    joined,
};

pub const Encode = struct { tower: *const @import("hy4_forward_call.zig").vision.Tower, max_patches: u64 };
pub const ArenaHost = plan_host.arena_host.ArenaHost;

pub const Plans = struct {
    gpa: std.mem.Allocator,
    alignment: u64 = plan.region.default_alignment,
    guard: u64 = plan.region.test_guard,
    reach: usize,
    joined: usize = 0,
    kv: KVQuantConfig,
    drafter: ?*const Drafter = null,
    verify_on: bool = false,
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

pub const Ids = plan.probe.Ids;

pub fn draftProbe(d: *const Drafter, c: *const hy4_config.Config, kv: KVQuantConfig, n: usize) Probe {
    return .{ .rows = c.dfly.draft + 1, .readout = .all, .keep_hidden = true, .kv = kv, .n = n, .phase = .draft, .drafter = d };
}

fn recordPasses(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids: Ids) !Passes {
    return Exec.recordPasses(Probe, m, gpa, probe, reach, fill, ids, recordPass);
}

fn recordPass(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver) !plan_trace.Trace {
    if (probe.phase == .draft) return if (probe.groups.len > 0) recordDraftBatch(m, gpa, probe, reach, fill, ids_kind, driver) else recordDraft(m, gpa, probe, reach, fill, driver);
    if (probe.phase == .joined) {
        return if (probe.groups.len > 0)
            Exec.recordJoinedGroupsPass(Probe, m, gpa, probe, reach, fill, ids_kind, driver)
        else
            Exec.recordJoinedPass(Probe, m, gpa, probe, probe.rows, reach, fill, ids_kind, driver);
    }
    return Exec.recordForwardPass(Probe, m, gpa, probe, reach, fill, ids_kind, driver);
}

noinline fn recordDraft(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, driver: *plan.Driver) !plan_trace.Trace {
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
        api.free(try m.forwardReadout(&.{0}, .none));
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

noinline fn recordDraftBatch(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver) !plan_trace.Trace {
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
    return Exec.recordChecked(Probe, m, gpa, probe, reach, recordPass);
}

fn spreadIds(c: *const hy4_config.Config, ids: []u32, kind: Ids) void {
    plan.probe.fillSpreadIds(ids, kind, c.vocab, c.image_id, 7919);
}

noinline fn measureProbe(m: *Model, p: *Plans, probe: Probe) !void {
    var passes = try recordChecked(m, p.gpa, probe, p.reach);
    defer passes.deinit();
    try plan.probe.foldNeed(p.gpa, &p.narrow, &passes, p.alignment, p.guard);
}

const VerifyProbes = struct {
    const Shape = struct { widths: [joined_rows_max]u16, total: usize };
    items: [10]Shape = undefined,
    len: usize = 0,

    fn add(self: *VerifyProbes, slots: usize, total: usize, limit: usize, balanced: bool) void {
        if (total <= slots) return;
        var shape = Shape{ .widths = @splat(1), .total = total };
        var extra = total - slots;
        for (shape.widths[0..slots], 0..) |*w, i| {
            const left = slots - i;
            const take = if (balanced) (extra + left - 1) / left else @min(extra, limit - 1);
            w.* += @intCast(take);
            extra -= take;
        }
        for (self.items[0..self.len]) |prev| {
            if (std.mem.eql(u16, &prev.widths, &shape.widths)) return;
        }
        self.items[self.len] = shape;
        self.len += 1;
    }
};

// Balanced groups maximize multi-row slots. Packing the same total into the first
// slots also exercises the widest per-request attention and KV append shapes.
pub fn verifyProbes(slots: usize, cap: usize, limit: usize) VerifyProbes {
    var out: VerifyProbes = .{};
    if (limit < 2) return out;
    const top = @min(cap, slots * limit);
    const simd: usize = @intCast(trellis.project_rows.PROJECT_ROWS_MAX);
    const bf16: usize = @intCast(trellis.project_rows.ROWS_NAX_BF16_MAX);
    out.add(slots, @min(top, slots - 1 + limit), limit, false);
    out.add(slots, top / slots * slots, limit, true);
    for ([_]usize{ simd, bf16, bf16 + 1, top }) |total| {
        if (total > top) continue;
        out.add(slots, total, limit, true);
        out.add(slots, total, limit, false);
    }
    return out;
}

/// Measures a joined-groups probe at `depth` (null places each request at its own deepest legal start)
/// for both default SIMD `lmHead` and (past `PROJECT_ROWS_MAX`) `lm_head_nax`.
noinline fn measureJoinedGroupProbe(
    m: *Model,
    p: *Plans,
    kv: KVQuantConfig,
    groups: []const u16,
    total: usize,
    depth: ?usize,
    probes: *usize,
) !void {
    var depths: [joined_rows_max]usize = undefined;
    for (groups, 0..) |w, i| depths[i] = depth orelse p.reach - w;
    const ro_all: Readout = if (m.hasLmHead()) .all else .none;
    var probe = Probe{ .rows = total, .readout = ro_all, .keep_hidden = m.keep_hidden, .kv = kv, .n = depths[0], .ns = depths[0..groups.len], .phase = .joined, .groups = groups };
    try measureProbe(m, p, probe);
    probes.* += 1;
    if (m.hasLmHead() and total > @as(usize, @intCast(trellis.project_rows.PROJECT_ROWS_MAX)) and trellis.kernels.gemmNaxOn()) {
        probe.lm_head_nax = true;
        try measureProbe(m, p, probe);
        probes.* += 1;
    }
}

/// Sizes Hy4-Flash's D97 narrow arena envelopes from worst-case dry probes (no exact-trace book or cartesian sweeps).
pub noinline fn record(m: *Model, gpa: std.mem.Allocator, reach: usize, drafter: ?*const Drafter, kv: KVQuantConfig, encode: ?Encode, joined: usize) !*Plans {
    const drafts = drafter != null;
    const verify_on = drafts or (m.isFollower() and m.keep_hidden and m.config.dfly.layers > 0);
    const t0 = @import("../load_clock.zig").now();
    try m.probeWide();
    const p = try gpa.create(Plans);
    p.* = .{
        .gpa = gpa,
        .reach = reach,
        .joined = if (joined > 1) @min(joined, joined_rows_max) else 0,
        .kv = kv,
        .drafter = drafter,
        .verify_on = verify_on,
    };
    errdefer p.deinit(gpa);

    const solo_verify_max: usize = @min(@max(@as(usize, @intCast(fwd.verify_rows_max)), @as(usize, m.verify_rows_cap)), reach);
    m.logits_rows = @intCast(@max(solo_verify_max, @min(p.joined, hy4_config.max_concurrent_slots)));
    try m.makeLogitsBlocks();
    try m.makeIdsBlock();

    const c = &m.config;
    const ro_last: Readout = if (m.hasLmHead()) .last else .none;
    const ro_all: Readout = if (m.hasLmHead()) .all else .none;
    var probes: usize = 0;

    // 1. Serial 1-row decode at shallow (past group=1) and deepest context (past window/threshold/split).
    const serial_pos = [_]usize{ 0, @min(1, reach -| 1), @min(c.window + 1, reach -| 1), reach -| 1 };
    for (serial_pos, 0..) |n, idx| {
        if (idx > 0 and n == serial_pos[idx - 1]) continue;
        try measureProbe(m, p, .{ .rows = 1, .readout = ro_last, .keep_hidden = verify_on or m.keep_hidden, .kv = kv, .n = n });
        probes += 1;
        if (drafts) {
            try measureProbe(m, p, .{ .rows = 1, .readout = ro_all, .keep_hidden = true, .kv = kv, .n = n });
            probes += 1;
        }
    }

    // 2. Drafter verify blocks, rollback replay, single draft, and batched draft.
    const verify_max: usize = @min(@as(usize, @intCast(fwd.verify_rows_max)), reach);
    if (verify_on) {
        if (verify_max >= 2) {
            var vrows_buf: [plan_host.cliffs.verify_buf_len]usize = undefined;
            for (plan_host.cliffs.verifyCliffWidths(verify_max, &vrows_buf)) |vr| {
                const n_deep = reach -| vr;
                try measureProbe(m, p, .{ .rows = vr, .readout = ro_all, .keep_hidden = true, .kv = kv, .n = n_deep });
                probes += 1;
                if (straddleDepth(c, reach, vr)) |n_straddle| if (n_straddle != n_deep) {
                    try measureProbe(m, p, .{ .rows = vr, .readout = ro_all, .keep_hidden = true, .kv = kv, .n = n_straddle });
                    probes += 1;
                };
            }
        }
        const replay_max = @min(verify_max -| 1, reach -| 1);
        if (replay_max >= 1) {
            try measureProbe(m, p, .{ .rows = replay_max, .readout = .none, .keep_hidden = true, .kv = kv, .n = reach -| replay_max });
            probes += 1;
        }
        if (drafter) |d| if (reach > d.queryWidth(c.dfly.draft)) {
            const draft_deep = reach -| d.queryWidth(c.dfly.draft);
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
                    const q_len = d.queryWidth(n_use);
                    if (n_use == 0 or slots * q_len > 64) continue;
                    var widths: [Drafter.max_batch_slots]u16 = @splat(@intCast(n_use));
                    try measureProbe(m, p, .{ .rows = n_use, .readout = .all, .keep_hidden = true, .kv = kv, .n = draft_deep, .phase = .draft, .drafter = d, .groups = widths[0..slots] });
                    probes += 1;
                    if (si + 1 == valid_slots.len and draft_deep != 1 and reach > q_len) {
                        try measureProbe(m, p, .{ .rows = n_use, .readout = .all, .keep_hidden = true, .kv = kv, .n = 1, .phase = .draft, .drafter = d, .groups = widths[0..slots] });
                        probes += 1;
                    }
                    // Also measure the 9..16-row BF16 NAX arm when `n_use` runs 17..32-row INT8, and the SIMD arm
                    // (`total <= PROJECT_ROWS_MAX`) when `n_use` runs NAX, so pre-draft clamping stays within `p.narrow`.
                    var clamped_buf: [2]usize = undefined;
                    for (plan_host.cliffs.draftBatchClampedWidthsFor(slots, n_use, d.slotOffset(), &clamped_buf)) |cw| {
                        var cw_widths: [Drafter.max_batch_slots]u16 = @splat(@intCast(cw));
                        try measureProbe(m, p, .{ .rows = cw, .readout = .all, .keep_hidden = true, .kv = kv, .n = draft_deep, .phase = .draft, .drafter = d, .groups = cw_widths[0..slots] });
                        probes += 1;
                    }
                }
            }
        };
    }

    // 3. Joined decode and joined-groups verify envelopes.
    if (p.joined > 1) {
        const deep = reach -| 1;
        var plain_buf: [plan_host.cliffs.plain_joined_buf_len]usize = undefined;
        for (plan_host.cliffs.plainJoinedWidths(p.joined, hy4_config.max_concurrent_slots, &plain_buf)) |jw| {
            try measureProbe(m, p, .{ .rows = jw, .readout = ro_all, .keep_hidden = m.keep_hidden, .kv = kv, .n = deep, .phase = .joined });
            probes += 1;
            if (deep > 1) {
                // Also cover shallow `p0 < window` / `p0 < thr` (e.g. packed `joinedTail` on short prompts,
                // where `all_past_pos == false` and `WaveBindings.empty` allocates host buffers).
                try measureProbe(m, p, .{ .rows = jw, .readout = ro_all, .keep_hidden = m.keep_hidden, .kv = kv, .n = 1, .phase = .joined });
                probes += 1;
            }
            if (m.hasLmHead() and jw > @as(usize, @intCast(trellis.project_rows.PROJECT_ROWS_MAX)) and trellis.kernels.gemmNaxOn()) {
                try measureProbe(m, p, .{ .rows = jw, .readout = ro_all, .keep_hidden = m.keep_hidden, .kv = kv, .n = deep, .phase = .joined, .lm_head_nax = true });
                probes += 1;
            }
        }
        if (deep > 0) {
            const cold_jw = @min(p.joined, hy4_config.max_concurrent_slots);
            try measureProbe(m, p, .{ .rows = cold_jw, .readout = ro_all, .keep_hidden = m.keep_hidden, .kv = kv, .n = 0, .phase = .joined });
            probes += 1;
            if (cold_jw > 2) {
                try measureProbe(m, p, .{ .rows = 2, .readout = ro_all, .keep_hidden = m.keep_hidden, .kv = kv, .n = 0, .phase = .joined });
                probes += 1;
            }
        }
        if (verify_on and p.joined > 2) {
            var probe_slots: [joined_rows_max]usize = undefined;
            const valid_slots = joinedGroupProbeSlots(p.joined, &probe_slots);
            for (valid_slots, 0..) |slots, si| {
                const shapes = verifyProbes(slots, p.joined, verify_max);
                for (shapes.items[0..shapes.len]) |shape| {
                    const groups = shape.widths[0..slots];
                    const max_w = groups[0];
                    const n_deep = reach - max_w;
                    const mixed = groups[slots - 1] != max_w;
                    try measureJoinedGroupProbe(m, p, kv, groups, shape.total, null, &probes);
                    const n_straddle = straddleDepth(c, reach, max_w);
                    if (n_straddle) |ns| if (mixed or ns != n_deep) {
                        try measureJoinedGroupProbe(m, p, kv, groups, shape.total, ns, &probes);
                    };
                    if (si + 1 == valid_slots.len and reach > max_w and (mixed or 1 != n_deep) and 1 != (n_straddle orelse 0)) {
                        try measureJoinedGroupProbe(m, p, kv, groups, shape.total, 1, &probes);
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

noinline fn measureWide(m: *Model, p: *const Plans, most: *plan.region.Need, rows: usize, n: usize, readout: Readout, image_rows: u32) !void {
    return measureWideKeep(m, p, most, rows, n, readout, m.keep_hidden, image_rows);
}

noinline fn measureWideKeep(m: *Model, p: *const Plans, most: *plan.region.Need, rows: usize, n: usize, readout: Readout, keep_hidden: bool, image_rows: u32) !void {
    if (rows == 0) return;
    var passes = try recordChecked(m, p.gpa, .{ .rows = rows, .readout = readout, .keep_hidden = keep_hidden, .kv = p.kv, .n = n, .phase = .wide, .image_rows = image_rows }, p.reach);
    defer passes.deinit();
    try plan.probe.foldNeed(p.gpa, most, &passes, p.alignment, p.guard);
}

fn straddleDepth(c: *const hy4_config.Config, reach: usize, rows: usize) ?usize {
    const thr: usize = @as(usize, c.indexer.group_topk) * c.indexer.group;
    const dense = @min(@as(usize, @intCast(fwd.verify_rows_max)), thr, rows -| 1);
    return if (thr - dense + rows > reach) null else thr - dense;
}

/// Interior KV depths strictly below `reach - rows` where Hy4.1's wide sparse-indexer scratch can peak
/// (mirroring `qwen4_plan.wideInteriorProbeDepths`):
/// 1. `recalledPrepared` score-sheet tiling sawtooth peaks (`hy4_config.indexScorePeakGroups`), and
/// 2. `hy4_model.spanWidth` halving ceilings (`ws = attn_span, attn_span/2, ... > gathered_span`, 32 MiB sheet)
///    where wider `loop_span` runs `attendSpanCore` over 256/128/64 rows instead of 32.
pub fn wideInteriorProbeDepths(
    c: *const hy4_config.Config,
    reach: usize,
    rows: usize,
    buf: *[8]usize,
) []const usize {
    if (reach <= rows or rows == 0 or c.indexer.group == 0 or c.sparseCount() == 0) return buf[0..0];
    const n_deep = reach - rows;
    const ratio: usize = c.indexer.group;
    const sparse_floor: usize = @as(usize, c.indexer.group_topk) * ratio;
    const max_groups: u64 = @intCast(reach / ratio);
    if (max_groups <= 1) return buf[0..0];

    var len: usize = 0;
    const pushKv = struct {
        fn add(out: *[8]usize, count: *usize, kv: usize, r: usize, max_reach: usize, deep_n: usize, floor_kv: usize) void {
            const eff = @min(max_reach, kv);
            if (eff <= r or eff <= floor_kv) return;
            const n = eff - r;
            if (n == 0 or n == deep_n) return;
            for (out[0..count.*]) |prev| if (prev == n) return;
            if (count.* < out.len) {
                out[count.*] = n;
                count.* += 1;
            }
        }
    }.add;

    var peak_buf: [5]u64 = undefined;
    for (hy4_config.indexScorePeakGroups(rows, max_groups, &peak_buf)) |pg| {
        const kv = std.math.mul(usize, @intCast(pg), ratio) catch continue;
        pushKv(buf, &len, kv, rows, reach, n_deep, sparse_floor);
    }

    var ws: u64 = @intCast(hy4_model.attn_span);
    const g_span: u64 = @intCast(hy4_model.gathered_span);
    while (ws > g_span) : (ws /= 2) {
        const g_cap: u64 = (32 << 20) / (ws * 4);
        if (g_cap > 0 and g_cap < max_groups) {
            const kv = std.math.mul(usize, @intCast(g_cap), ratio) catch continue;
            pushKv(buf, &len, kv, rows, reach, n_deep, sparse_floor);
        }
    }

    return buf[0..len];
}

/// Measures worst-case wide chunk region demand at `rows` width (cached by `rows` on `p.wide_cache`).
pub fn regionAt(m: *Model, p: *Plans, rows: usize) !plan.region.Need {
    if (p.wide_cache.get(rows)) |cached| return cached;
    const t0 = @import("../load_clock.zig").now();
    const span = @min(@as(usize, @import("../prefill_plan.zig").final_span_rows), rows);
    var widths_buf: [plan_host.cliffs.wide_buf_len]usize = undefined;
    const widths = plan_host.cliffs.wideCliffWidths(.{
        .rows = rows,
        .span_lm = span,
        .nax_avail = trellis.kernels.gemmNaxOn(),
        .moe_bm32_tail = trellis.policy.moeI8Bm32WarmRowsFor(rows, m.config.experts, @intCast(m.config.top_k), trellis.device.current().class),
    }, &widths_buf);
    var most: plan.region.Need = .{};
    const ro_last: Readout = if (m.hasLmHead()) .last else .none;
    const with_vision = m.config.vision != null and !m.isFollower();
    for (widths) |r| {
        try measureWide(m, p, &most, r, p.reach -| r, ro_last, 0);
        try measureWide(m, p, &most, r, 0, .none, 0);
        if (straddleDepth(&m.config, p.reach, r)) |n| {
            try measureWide(m, p, &most, r, n, ro_last, 0);
        }
        if (with_vision and r > 0) {
            try measureWide(m, p, &most, r, p.reach -| r, ro_last, @intCast(r));
            try measureWide(m, p, &most, r, 0, ro_last, @intCast(r));
            if (straddleDepth(&m.config, p.reach, r)) |n| {
                try measureWide(m, p, &most, r, n, ro_last, @intCast(r));
            }
        }
    }
    {
        var interior_buf: [8]usize = undefined;
        for (wideInteriorProbeDepths(&m.config, p.reach, rows, &interior_buf)) |n_mid| {
            try measureWide(m, p, &most, rows, n_mid, ro_last, 0);
            if (with_vision and rows > 0) {
                try measureWide(m, p, &most, rows, n_mid, ro_last, @intCast(rows));
            }
        }
    }
    // Wide BurstEdit verify & rollback replay (`m.verify_rows_cap > fwd.verify_rows_max`):
    // 9..64-row solo verify rounds run on `.wide` with `GemmScope` (matching DSv4.1 `wideNeed` and
    // keeping `p.narrow` / hosted narrow ticks strictly <= 8 rows). Fold full-vocab `.all` verify
    // cliffs (including `33`/`40` unaligned multi-span `prep_o == false` tails and interior depths)
    // and `.none` rollback replays into `most` so wide solo verify never overflows the wide arena.
    const verify_max: usize = @min(@as(usize, @intCast(fwd.verify_rows_max)), p.reach);
    const solo_verify_max: usize = @min(@max(verify_max, @as(usize, m.verify_rows_cap)), p.reach);
    if (p.verify_on and solo_verify_max > verify_max) {
        const ro_all: Readout = if (m.hasLmHead()) .all else .none;
        const burst_cliffs = [_]usize{ 16, 32, 33, 40, 64, solo_verify_max };
        for (burst_cliffs, 0..) |vr, bi| {
            if (vr <= verify_max or vr > solo_verify_max) continue;
            var dup = false;
            for (burst_cliffs[0..bi]) |prev| if (prev == vr) {
                dup = true;
                break;
            };
            if (dup) continue;
            const n_deep = p.reach -| vr;
            try measureWideKeep(m, p, &most, vr, n_deep, ro_all, true, 0);
            if (straddleDepth(&m.config, p.reach, vr)) |n_straddle| if (n_straddle != n_deep) {
                try measureWideKeep(m, p, &most, vr, n_straddle, ro_all, true, 0);
            };
            var interior_buf: [8]usize = undefined;
            for (wideInteriorProbeDepths(&m.config, p.reach, vr, &interior_buf)) |n_mid| {
                try measureWideKeep(m, p, &most, vr, n_mid, ro_all, true, 0);
            }
            const rep = vr - 1;
            if (rep > verify_max and rep < p.reach) {
                try measureWideKeep(m, p, &most, rep, p.reach -| rep, .none, true, 0);
            }
        }
    }
    if (@import("hy4_flags.zig").packedPrefillEnvOn()) {
        try measurePackedWide(m, p, &most, rows);
    }
    try p.wide_cache.put(p.gpa, rows, most);
    p.envelope_dirty = true;
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[plan] {d}-row prefill region: raw scratch {d} KB, host {d} KB; measured in {d} ms\n", .{ rows, most.scratch >> 10, most.host >> 10, ms });
    return most;
}

const PackedProbe = struct {
    widths: []const usize,
    ns: []const usize,
    kv: KVQuantConfig,
    keep_hidden: bool,
    skip_lm_head: bool,
};

noinline fn recordPackedPass(
    m: *Model,
    gpa: std.mem.Allocator,
    probe: PackedProbe,
    reach: usize,
    fill: core.Fill,
    ids_kind: Ids,
    driver: *plan.Driver,
) !plan_trace.Trace {
    const max_packed = @import("../prefill_job.zig").PACKED_GROUP_MAX_ROWS;
    const n = probe.widths.len;
    if (n < 2 or n > max_packed or probe.ns.len != n) return error.Hy4RowsWidth;
    var total: usize = 0;
    for (probe.widths) |w| total += w;
    if (total == 0) return error.Hy4RowsWidth;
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
            try m.dryState(probe.ns[i], reach);
            if (m.hasLmHead()) try m.makeRequestLogits(&reqs[i]);
        }
        if (held[0] != null) try m.makeLogitsBlocks();
    }
    const ids = try gpa.alloc(u32, total);
    defer gpa.free(ids);
    spreadIds(&m.config, ids, ids_kind);
    var groups: [max_packed]hy4_joined.Group = undefined;
    var at: usize = 0;
    for (0..n) |i| {
        const w = probe.widths[i];
        groups[i] = .{ .request = &reqs[i], .ids = ids[at..][0..w] };
        at += w;
    }
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        const scope = try GemmScope.begin();
        defer scope.end();
        try @import("hy4_packed_prefill.zig").runDryProbe(m, groups[0..n], ids, probe.skip_lm_head);
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const ord = rec.escape.?;
            log.err("[plan] an ask of {d} B outlives a packed prefill of {d} rows ({d} reqs, ordinal {d})\n", .{ rec.asks.items[ord].bytes, total, n, ord });
        }
        return e;
    };
}

noinline fn measurePackedProbe(m: *Model, p: *const Plans, most: *plan.region.Need, probe: PackedProbe) !void {
    const Seed = struct { fill: core.Fill, ids: Ids };
    const Ctx = struct { m: *Model, probe: PackedProbe, reach: usize };
    const runOne = struct {
        fn f(c: Ctx, alloc: std.mem.Allocator, seed: Seed, driver: *plan.Driver) !plan_trace.Trace {
            return recordPackedPass(c.m, alloc, c.probe, c.reach, seed.fill, seed.ids, driver);
        }
    }.f;
    var mm: plan.probe.Mismatch = undefined;
    var passes = plan.probe.recordChecked(
        p.gpa,
        Seed{ .fill = .zeros, .ids = .zeros },
        Seed{ .fill = .ramp, .ids = .spread },
        &mm,
        Ctx{ .m = m, .probe = probe, .reach = p.reach },
        runOne,
    ) catch |e| switch (e) {
        error.ProbeDataSteers => {
            var total: usize = 0;
            for (probe.widths) |w| total += w;
            plan.probe.logDataSteers("[plan]", total, probe.ns[0], mm);
            return error.Hy4PlanDataSteers;
        },
        else => return e,
    };
    defer passes.deinit();
    try plan.probe.foldNeed(p.gpa, most, &passes, p.alignment, p.guard);
}

fn measurePackedWide(m: *Model, p: *const Plans, most: *plan.region.Need, rows: usize) !void {
    const min_seg: usize = @as(usize, @intCast(fwd.verify_rows_max)) + 1;
    if (rows < 2 * min_seg) return;
    if (m.tp_shard != null or @import("../tp_types.zig").on() or m.tap != null or !m.hasLmHead()) return;
    if (m.experts) |eng| if (!eng.allResident()) return;
    const max_packed = @import("../prefill_job.zig").PACKED_GROUP_MAX_ROWS;
    // 1. Asymmetric mixed-span probe: wide unnormed head (`> span`) + deep sparse tail (`<= gathered_span`),
    //    exercising mixed `expandMixNorm` + `fwd.norm`, deep score sheets, and both readout/skip paths.
    const tail_w = @max(min_seg, @min(@as(usize, @intCast(hy4_model.gathered_span)), rows / 2));
    const head_w = rows - tail_w;
    if (head_w >= min_seg and tail_w <= p.reach) {
        const widths = [_]usize{ head_w, tail_w };
        const ns = [_]usize{ 0, p.reach -| tail_w };
        try measurePackedProbe(m, p, most, .{ .widths = &widths, .ns = &ns, .kv = p.kv, .keep_hidden = m.keep_hidden, .skip_lm_head = false });
        try measurePackedProbe(m, p, most, .{ .widths = &widths, .ns = &ns, .kv = p.kv, .keep_hidden = m.keep_hidden, .skip_lm_head = true });
    }
    // 2. Max-fanout equal-segment probe: covers 8-way concat, per-request host-ring asks, and uniform `expandNormMixNorm`.
    const k = @min(max_packed, rows / min_seg);
    if (k >= 2) {
        var widths: [max_packed]usize = undefined;
        var ns: [max_packed]usize = undefined;
        const base = rows / k;
        const rem = rows % k;
        for (0..k) |i| {
            widths[i] = base + @intFromBool(i < rem);
            ns[i] = p.reach -| widths[i];
        }
        try measurePackedProbe(m, p, most, .{ .widths = widths[0..k], .ns = ns[0..k], .kv = p.kv, .keep_hidden = m.keep_hidden, .skip_lm_head = false });
    }
}

const ExecSpec = struct {
    pub const reserve_joined_requests = true;

    pub fn reserveJoinedGoal(m: *hy4_model.Model, req: *hy4_model.Request, add_rows: usize) usize {
        return req.reserveGoal(m, add_rows, req.end_bound);
    }

    pub const Model = hy4_model.Model;
    pub const Request = hy4_model.Request;
    pub const Plans = @import("hy4_plan.zig").Plans;
    pub const Readout = hy4_model.Model.Readout;
    pub const Seg = hy4_joined.Seg;
    pub const Group = hy4_joined.Group;
    pub const Drafter = @import("hy4_dfly.zig").Drafter;
    pub const Draft = @import("hy4_dfly.zig").Drafter.Draft;
    pub const log_tag = "[plan]";
    pub const verify_rows_max = fwd.verify_rows_max;
    pub const burst_verify_rows_max = hy4_config.burst_verify_rows_max;
    pub const max_joined_slots: usize = hy4_config.max_concurrent_slots;
    pub const ModelMissingErr = error.Hy4ModelMissing;
    pub const JoinedKvUnplannedErr = error.Hy4JoinedKvUnplanned;
    pub const RowsWidthErr = error.Hy4RowsWidth;
    pub const PlanDataSteersErr = error.Hy4PlanDataSteers;
    pub const vision_image_dtype: api.Dtype = .float32;
    pub const spreadIds = @import("hy4_plan.zig").spreadIds;
    pub const extendRows = hy4_joined.extendRows;
    pub const extendGroups = hy4_joined.extendGroups;

    pub fn canSpliceVision(m: *const hy4_model.Model) bool {
        return m.config.vision != null and m.config.image_id < m.config.vocab;
    }

    pub fn hiddenDim(m: *const hy4_model.Model) u32 {
        return m.config.dim;
    }

    pub fn imageTokenId(m: *const hy4_model.Model) u32 {
        return m.config.image_id;
    }

    pub fn initDryRequest(gpa: std.mem.Allocator, _: *const hy4_model.Model, kv: KVQuantConfig) !hy4_model.Request {
        var r = try hy4_model.Request.init(gpa, 0);
        r.kv = kv;
        return r;
    }

    pub fn writeGroupBlock(m: *hy4_model.Model, req: *hy4_model.Request, joined: api.Arr, start: c_int, end: c_int, _: usize, s: api.Stream) !api.Arr {
        return hy4_joined.writeGroupBlock(req, joined, start, end, m.logits_rows, s);
    }

    pub fn layerCount(m: *const hy4_model.Model) usize {
        return m.config.layers;
    }

    pub fn isMoeLayer(m: *const hy4_model.Model, l: usize) bool {
        return l >= m.config.dense_layers;
    }

    pub fn residentRateBank(m: *const hy4_model.Model, l: usize) @TypeOf(m.stq_experts[l]) {
        return m.stq_experts[l];
    }
};

const Exec = cooler_kit.PlanExec(ExecSpec);

pub fn makeArena(m: *Model, p: *Plans, wide_rows: usize) !void {
    return Exec.makeArena(m, p, wide_rows, regionAt);
}

/// Deterministic shape specification for dry pipeline discovery across all served boundaries.
pub const WarmSpec = struct {
    rows: usize,
    n: usize,
    readout: Readout,
    phase: Phase = .forward,
    keep_hidden: bool = false,
    image_rows: u32 = 0,
};

noinline fn appendUniqueWarmSpec(list: *std.ArrayList(WarmSpec), gpa: std.mem.Allocator, reach: usize, spec: WarmSpec) !void {
    return Exec.appendUniqueWarmSpec(WarmSpec, list, gpa, reach, spec);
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
    return coveringProbesWithBurst(gpa, c, reach, chunk, beside, keep_hidden, drafts, hy4_config.verify_rows_max);
}

pub fn coveringProbesWithBurst(
    gpa: std.mem.Allocator,
    c: *const hy4_config.Config,
    reach: usize,
    chunk: usize,
    beside: usize,
    keep_hidden: bool,
    drafts: bool,
    burst_verify_cap: usize,
) ![]WarmSpec {
    if (reach == 0) return gpa.alloc(WarmSpec, 0);
    var list: std.ArrayList(WarmSpec) = .empty;
    errdefer list.deinit(gpa);

    const narrow_cap: usize = @min(@import("../sampler_draw.zig").max_rows * 2 + 1, reach);
    const verify_max: usize = @min(@as(usize, @intCast(fwd.verify_rows_max)), reach);
    const decode_max: usize = @min(@as(usize, @import("sushi_trellis").kernels.DECODE_ROWS_MAX), reach);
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

    // 3b. Wide BurstEdit verify & rollback replay widths (16, 32, 33, 40, 64 up to burst_verify_cap) when active.
    if (drafts) {
        const solo_v_max: usize = @min(@max(verify_max, burst_verify_cap), reach);
        if (solo_v_max > verify_max) {
            const burst_cliffs = [_]usize{ 16, 32, 33, 40, 64, solo_v_max };
            for (burst_cliffs, 0..) |vr, bi| {
                if (vr <= verify_max or vr > solo_v_max) continue;
                var dup = false;
                for (burst_cliffs[0..bi]) |prev| if (prev == vr) {
                    dup = true;
                    break;
                };
                if (dup) continue;
                const n_deep = reach -| vr;
                try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = @min(@as(usize, 1), n_deep), .readout = .all, .phase = .wide, .keep_hidden = true });
                try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = n_deep, .readout = .all, .phase = .wide, .keep_hidden = true });
                if (straddleDepth(c, reach, vr)) |ns| {
                    try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = ns, .readout = .all, .phase = .wide, .keep_hidden = true });
                }
                const rep = vr - 1;
                if (rep > verify_max -| 1 and rep < reach) {
                    const rep_ph: Phase = if (rep <= verify_max) .forward else .wide;
                    try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rep, .n = reach -| rep, .readout = .none, .phase = rep_ph, .keep_hidden = true });
                }
            }
        }
    }

    // 4. Wide prefill widths covering unaligned tails, pooled/dense span switches, DECODED_MIN_ROWS, Class.d MoE INT8 cutover, beside, and chunk.
    const decoded_min: usize = @intCast(@import("sushi_trellis").trunk_gemm.DECODED_MIN_ROWS);
    const moe_cut = trellis.policy.moeI8CutoverWarmRowsFor(wide_chunk, c.experts, @intCast(c.top_k), trellis.device.current().class);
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
        moe_cut[0],
        moe_cut[1],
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
    // 5. Image splice gather pipelines (non-zero offset slice + concat + take).
    if (c.vision != null) {
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = @min(@as(usize, 2), reach), .n = 0, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden, .image_rows = 1 });
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = wide_chunk, .n = 0, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden, .image_rows = @intCast(@min(wide_chunk, 4)) });
    }

    return list.toOwnedSlice(gpa);
}

/// Discovers and compiles all served Metal pipelines across `coveringProbes` with `core.dry_makes = true`
/// without executing GPU forwards or reading streamed SSD experts. Returns false when no plans exist or sealed.
pub fn makeWarmPipelines(m: *Model, gpa: std.mem.Allocator, chunk: usize, beside: usize) !bool {
    const p = m.plans orelse m.recorded orelse return false;
    if (!plan.dryWarmEligibleNow(true, true, m.tp_shard != null or @import("../tp_types.zig").on())) return false;
    if (m.plans) |pl| try pl.host.releaseAliasLease();
    const drafts = p.drafter != null;
    const keep_h = drafts or m.keep_hidden;
    const specs = try coveringProbesWithBurst(gpa, &m.config, p.reach, chunk, beside, keep_h, drafts, m.verify_rows_cap);
    defer gpa.free(specs);

    const dry = plan.DryMakesGuard.begin();
    defer dry.end();

    const made0 = api.engine.pipelinesMade().count;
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
            .image_rows = sp.image_rows,
        }, p.reach, .zeros, .spread);
        passes_ran += passes.traces.len;
        passes.deinit();
    }
    if (m.experts) |eng| if (!eng.plan.resident and m.quant.expert != null and
        (eng.geometry.union_within_cache or eng.grouped_union.len == @import("../expert_stream_types.zig").quant.component_count))
    {
        try warmMacroOps(m, gpa, eng, @min(@max(chunk, 1), p.reach), keep_h);
    };
    if (@import("hy4_flags.zig").packedPrefillEnvOn()) {
        const wide_chunk: usize = @min(@max(chunk, 1), p.reach);
        const min_seg: usize = @as(usize, @intCast(fwd.verify_rows_max)) + 1;
        const res_ok = if (m.experts) |eng| eng.allResident() else true;
        if (wide_chunk >= 2 * min_seg and res_ok and m.hasLmHead() and m.tap == null) {
            const max_packed = @import("../prefill_job.zig").PACKED_GROUP_MAX_ROWS;
            const Ctx = struct { m: *Model, probe: PackedProbe, reach: usize };
            const runWarm = struct {
                fn f(c: Ctx, alloc: std.mem.Allocator, driver: *plan.Driver) !plan_trace.Trace {
                    return recordPackedPass(c.m, alloc, c.probe, c.reach, .zeros, .spread, driver);
                }
            }.f;
            const tail_w = @max(min_seg, @min(@as(usize, @intCast(hy4_model.gathered_span)), wide_chunk / 2));
            const head_w = wide_chunk - tail_w;
            if (head_w >= min_seg and tail_w <= p.reach) {
                const widths = [_]usize{ head_w, tail_w };
                const ns = [_]usize{ 0, p.reach -| tail_w };
                var p1 = try plan.probe.recordPasses(gpa, Ctx{ .m = m, .probe = .{ .widths = &widths, .ns = &ns, .kv = p.kv, .keep_hidden = keep_h, .skip_lm_head = false }, .reach = p.reach }, runWarm);
                passes_ran += p1.traces.len;
                p1.deinit();
            }
            const k = @min(max_packed, wide_chunk / min_seg);
            if (k >= 2) {
                var widths: [max_packed]usize = undefined;
                var ns: [max_packed]usize = undefined;
                const base = wide_chunk / k;
                const rem = wide_chunk % k;
                for (0..k) |i| {
                    widths[i] = base + @intFromBool(i < rem);
                    ns[i] = p.reach -| widths[i];
                }
                var p2 = try plan.probe.recordPasses(gpa, Ctx{ .m = m, .probe = .{ .widths = widths[0..k], .ns = ns[0..k], .kv = p.kv, .keep_hidden = keep_h, .skip_lm_head = false }, .reach = p.reach }, runWarm);
                passes_ran += p2.traces.len;
                p2.deinit();
            }
        }
    }
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[hy4-plan] dry warm: {d} pipelines from {d} probes ({d} passes) in {d} ms\n", .{ api.engine.pipelinesMade().count - made0, specs.len, passes_ran, ms });
    return true;
}

/// Dry-warms the Metal pipelines specific to Hy4.1-Flash wave/layer-major grouped prefill (`hy4_macro.zig`):
/// `fixed_ring.storeFixed` / 2D `fixed_ring.writeFixed` / 2D `api.copyOwned` (`.uint8`, `.float16`,
/// `.bfloat16`, `.float32`, `.uint32`, `.int32`), standalone `layerBack` (`fwd.expand`), streamed STQ MoE
/// (`moeFrontSplit` + wave-major `moeWavePart`/`moeWaveFinish` or split-union `moeBackSplit`), and 1-row
/// `fwd.head` for interior `point_hidden`. Invoked inside `plan.DryMakesGuard` BEFORE Cooler seals.
fn warmMacroOps(
    m: *Model,
    gpa: std.mem.Allocator,
    eng: *@import("../expert_stream_types.zig").Engine,
    wide_chunk: usize,
    _: bool,
) !void {
    const macro_prefill = @import("../macro_prefill.zig");
    const fixed_ring = plan_host.fixed_ring;
    const tensor_pages = @import("../tensor_pages.zig");
    const hy4_moe = @import("hy4_forward_call.zig").moe;
    const Ops = @import("../tensor_ops.zig").Ops;
    const c = &m.config;
    if (wide_chunk == 0 or c.layers <= c.dense_layers or c.dim == 0 or c.hc_mult == 0 or c.top_k == 0) return;

    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    var driver: plan.Driver = .{ .gpa = gpa };
    defer driver.deinit();
    try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
    var rec_open = true;
    errdefer if (rec_open) core.endRecording() catch {};

    const scope = try GemmScope.begin();
    defer scope.end();

    // 1. Fixed ring copy_into + 2D interior checkpoint copy/writeFixed pipelines across all ring/KV dtypes.
    try macro_prefill.warmStoreFixedOps(m.s, &.{ .float32, .bfloat16, .uint32, .int32, .uint8, .float16 });
    for ([_]api.Dtype{ .uint8, .float16, .bfloat16, .float32 }) |dt| {
        var o: Ops = .{ .s = m.s };
        defer o.deinit();
        const z2 = try o.zeros(&.{ 2, 4 }, dt);
        const cp = try api.copyOwned(z2);
        defer api.free(cp);
        var rb: ?api.Arr = (try tensor_pages.ringBuffer(&.{ 2, 4 }, dt, m.s)).array;
        defer fixed_ring.freeOne(&rb);
        try fixed_ring.writeFixed(&rb, z2, &.{ 2, 4 }, m.s);
    }

    const hc: c_int = @intCast(c.hc_mult);
    const dim: c_int = @intCast(c.dim);
    const top_k: c_int = @intCast(c.top_k);
    const class = trellis.device.current().class;
    const min_tail: usize = @max(@as(usize, @intCast(fwd.joinedRowsMax())), trellis.kernels.DECODE_ROWS_MAX);
    const moe_cut = trellis.policy.moeI8CutoverWarmRowsFor(wide_chunk, c.experts, @intCast(c.top_k), class);
    const i8_gate = trellis.policy.routedInt8GateWarmRowsFor(wide_chunk, c.experts, @intCast(c.top_k), class, eng.geometry.tile_order == .pair_major, trellis.kernels.int8MoeOverride());
    const bm32_cut = trellis.policy.moeI8Bm32WarmRowsFor(wide_chunk, c.experts, @intCast(c.top_k), class);
    const warm_widths = [_]usize{ wide_chunk, min_tail + 1, moe_cut[0], moe_cut[1], i8_gate[0], i8_gate[1], bm32_cut };

    // 2. Standalone `layerBack` (`fwd.expand`) and 1-row `fwd.head` (interior `point_hidden`).
    {
        var o: Ops = .{ .s = m.s };
        defer o.deinit();
        const r_w: c_int = @intCast(wide_chunk);
        const h = try o.zeros(&.{ r_w, hc, dim }, .float32);
        const post = try o.zeros(&.{ r_w, hc }, .float32);
        const y = try o.zeros(&.{ r_w, dim }, .float32);
        _ = try fwd.expand(&o, h, post, y);
        const h1 = try o.slice(h, 0, r_w - 1, r_w);
        _ = try o.contiguous(try fwd.head(&o, h1, m.head_mix, hc, c.hc_eps, c.eps));
    }

    // 3. Streamed STQ MoE (`moeFrontSplit` + wave-major `moeWavePart`/`moeWaveFinish` or split-union `moeBackSplit`).
    const use_wave = eng.geometry.union_within_cache;
    const max_occ = wide_chunk * @as(usize, c.top_k);
    const occ = try gpa.alloc(u16, max_occ);
    defer gpa.free(occ);

    const mctx = m.moeCtx();
    for (c.dense_layers..c.layers) |li| {
        if (m.layers[li].ffn != .moe or m.stq_experts[li] != null or eng.residentRoute(@intCast(li)) != null) continue;
        if (li >= eng.layers.len or !eng.layers[li].active or eng.layers[li].grouped == null) continue;
        const pools = eng.layerPools(@intCast(li));
        var wave_occ_buf: [1024]u16 = undefined;
        var wave_occ_len: usize = 0;
        if (use_wave) {
            for (0..pools.groupCount()) |g| {
                const cap = @min(@as(usize, pools.slotsOf(g)), @as(usize, pools.groups.keptOf(g)));
                const base: usize = pools.groups.base[g];
                for (0..cap) |off| {
                    if (wave_occ_len < wave_occ_buf.len) {
                        wave_occ_buf[wave_occ_len] = @intCast(base + off);
                        wave_occ_len += 1;
                    }
                }
            }
            if (wave_occ_len == 0) continue;
        }
        for (warm_widths, 0..) |rw, wi| {
            if (rw <= min_tail or rw > wide_chunk) continue;
            var dup = false;
            for (warm_widths[0..wi]) |prev| if (prev == rw) {
                dup = true;
                break;
            };
            if (dup) continue;
            const r_i: c_int = @intCast(rw);
            const n_occ = rw * @as(usize, c.top_k);
            var prepared = if (use_wave)
                try eng.prepareDry(@intCast(li), wave_occ_buf[0..wave_occ_len], false)
            else blk: {
                for (occ[0..n_occ], 0..) |*d, i| d.* = @intCast(i % c.experts);
                break :blk try eng.prepareDrySplit(@intCast(li), occ[0..n_occ]);
            };
            defer prepared.deinit();
            const rb = prepared.ragged orelse continue;

            var x_arr = api.none;
            defer if (x_arr.ctx != null) api.free(x_arr);
            var slots_arr = api.none;
            defer if (slots_arr.ctx != null) api.free(slots_arr);
            var mask_arr = api.none;
            defer if (mask_arr.ctx != null) api.free(mask_arr);
            {
                var o: Ops = .{ .s = m.s };
                defer o.deinit();
                x_arr = try o.result(try o.zeros(&.{ r_i, dim }, .float32));
                slots_arr = try o.result(try o.zeros(&.{ r_i, top_k }, .uint32));
                if (use_wave) mask_arr = try o.result(try o.zeros(&.{ r_i, top_k }, .float32));
            }
            var front = try hy4_moe.moeFrontSplit(mctx, li, x_arr, use_wave);
            defer front.deinit();
            if (use_wave) {
                const part_single = try hy4_moe.moeWavePart(mctx, li, front.lat, slots_arr, front.weights, api.none, rb);
                defer api.free(part_single);
                const part_masked = try hy4_moe.moeWavePart(mctx, li, front.lat, slots_arr, front.weights, mask_arr, rb);
                defer api.free(part_masked);
                var sum_acc = api.none;
                defer if (sum_acc.ctx != null) api.free(sum_acc);
                {
                    var o: Ops = .{ .s = m.s };
                    defer o.deinit();
                    sum_acc = try o.result(try o.binary(.add, part_single, part_masked));
                }
                const y_moe = try hy4_moe.moeWaveFinish(mctx, li, x_arr, sum_acc);
                api.free(y_moe);
            } else {
                const y_moe = try hy4_moe.moeBackSplit(mctx, li, x_arr, slots_arr, front.weights, rb);
                api.free(y_moe);
            }
        }
    }

    rec_open = false;
    try core.endRecording();
}

/// Runs a forward on the shared arena: narrow decode/verify/replay uses `.narrow`; wider prefill chunks, image
/// splices, or alternate KV widths use `.wide`.
pub const run = Exec.run;

/// Runs DFly2.1 capped to `max_drafts` slots (clamped to `m.config.dfly.draft`).
pub fn runDraftLimit(m: *Model, d: *const Drafter, t1: u32, max_drafts: ?usize) !Drafter.Draft {
    const cap: usize = m.config.dfly.draft;
    const n_draft: usize = @min(max_drafts orelse cap, cap);
    const p = m.plans orelse return d.draftLimit(m, t1, n_draft);
    const req_ = m.reqConst();
    const kind = plan_host.dispatch.execKindFor(.{
        .rows = 1,
        .max_narrow = 1,
        .kv_matches = std.meta.eql(req_.kv, p.kv),
    });
    const at = req_.pos;
    var guard = try plan_host.dispatch.enterArena(&p.host, kind, 0);
    defer guard.deinit();
    var drafted = blk: {
        const scope: ?GemmScope = if (kind == .wide) try GemmScope.begin() else null;
        defer if (scope) |sc| sc.end();
        break :blk d.draftLimit(m, t1, n_draft);
    } catch |e| {
        guard.deinit();
        if (plan_host.dispatch.logArenaRefusal("[plan]", n_draft, at, p.region_rows)) return error.WideFull;
        return e;
    };
    errdefer drafted.deinit();
    try guard.finish();
    return drafted;
}

fn runDraftBatchSerial(
    m: *Model,
    d: *const Drafter,
    reqs: []const *hy4_model.Request,
    t1s: []const u32,
    n_use: usize,
    out_drafts: []Drafter.Draft,
) !void {
    return Exec.runDraftBatchSerial(m, d, reqs, t1s, n_use, runDraftLimit, out_drafts);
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
    const batch_rows = n * d.queryWidth(n_use);
    if (n == 1 or batch_rows > 64) {
        return runDraftBatchSerial(m, d, reqs, t1s, n_use, out_drafts);
    }
    const p = m.plans orelse {
        const scope = try GemmScope.begin();
        defer scope.end();
        return d.draftBatch(m, reqs, t1s, n_use, out_drafts);
    };
    const kv_ok = blk: {
        for (reqs) |r| if (!std.meta.eql(r.kv, p.kv)) break :blk false;
        break :blk true;
    };
    const max_planned_draft = groupDraftWidth(@as(usize, m.config.dfly.draft), p.joined, n);
    if (!kv_ok or p.joined <= 2 or n > Drafter.max_batch_slots or batch_rows > p.joined or n_use > max_planned_draft) {
        return runDraftBatchSerial(m, d, reqs, t1s, n_use, out_drafts);
    }
    var narrow = try p.host.beginNarrow();
    defer narrow.deinit();
    {
        const scope = try GemmScope.begin();
        defer scope.end();
        d.draftBatch(m, reqs, t1s, n_use, out_drafts) catch |e| {
            narrow.deinit();
            if (plan_host.dispatch.logArenaRefusal("[plan]", batch_rows, reqs[0].pos, p.region_rows)) return error.WideFull;
            return e;
        };
    }
    errdefer for (out_drafts) |*b| b.deinit();
    narrow.finish() catch |e| {
        if (plan_host.dispatch.logArenaRefusal("[plan]", batch_rows, reqs[0].pos, p.region_rows)) return error.WideFull;
        return e;
    };
}

pub const beginJoined = Exec.beginJoined;
pub const endJoined = Exec.endJoined;

noinline fn addTemplate(list: *group_policy.TemplateList, vals: []const u16) void {
    list.add(vals);
}

noinline fn addFillTemplate(list: *group_policy.TemplateList, k: usize, hi: u16) void {
    list.addFill(k, hi);
}

noinline fn addUniformTemplate(list: *group_policy.TemplateList, uniform_max: usize) void {
    list.addUniform(uniform_max);
}

noinline fn addTwoTierTemplate(list: *group_policy.TemplateList, prefixes: []const [4]u16) void {
    list.addTwoTier(prefixes);
}

pub noinline fn groupWidthTemplates(drafts: usize, joined: usize, slots: usize, out: *[max_group_templates][joined_rows_max]u16) usize {
    if (drafts == 0 or slots < 2 or slots > joined_rows_max or slots >= joined) return 0;
    const uniform_max = fwd.groupRows(drafts, joined, slots);
    if (uniform_max < 2) return 0;
    const block_max = @min(drafts + 1, @as(usize, @intCast(fwd.verify_rows_max)));
    const max_w = @min(block_max, (joined - slots) + 1);
    if (max_w < 2) return 0;
    var list: group_policy.TemplateList = .{ .dst = out, .slots = slots, .lim = joined, .cap_w = max_w };
    addUniformTemplate(&list, uniform_max);
    switch (slots) {
        2 => {
            for (2..9) |w0| addTemplate(&list, &.{ @intCast(w0), 1 });
            const pairs = [_][2]u16{
                .{ 8, 2 }, .{ 8, 4 }, .{ 8, 6 },
                .{ 7, 2 }, .{ 7, 4 }, .{ 7, 5 },
                .{ 6, 2 }, .{ 6, 4 }, .{ 5, 2 },
                .{ 4, 2 },
            };
            for (pairs) |pair| addTemplate(&list, &pair);
        },
        3 => {
            for (2..9) |w| addTemplate(&list, &.{ @intCast(w), @intCast(w), 1 });
            for (2..9) |w| addTemplate(&list, &.{ @intCast(w), 1, 1 });
            const triples = [_][3]u16{
                .{ 8, 4, 1 }, .{ 8, 6, 1 }, .{ 7, 5, 1 }, .{ 7, 4, 1 },
                .{ 8, 4, 4 }, .{ 6, 4, 1 }, .{ 5, 4, 1 },
            };
            for (triples) |tri| addTemplate(&list, &tri);
        },
        4 => {
            for (2..9) |w| addTemplate(&list, &.{ @intCast(w), @intCast(w), 1, 1 });
            var w_rev: u16 = 8;
            while (w_rev >= 2) : (w_rev -= 1) addTemplate(&list, &.{ w_rev, w_rev, w_rev, 1 });
            for (2..9) |w| addTemplate(&list, &.{ @intCast(w), 1, 1, 1 });
            const quads = [_][4]u16{
                .{ 8, 4, 4, 1 }, .{ 8, 6, 1, 1 }, .{ 8, 4, 2, 2 },
                .{ 7, 4, 4, 1 }, .{ 6, 4, 4, 1 }, .{ 5, 4, 4, 1 },
                .{ 4, 4, 2, 2 }, .{ 4, 3, 2, 1 }, .{ 5, 4, 3, 2 },
                .{ 6, 5, 3, 2 }, .{ 6, 4, 3, 1 },
            };
            for (quads) |quad| addTemplate(&list, &quad);
        },
        else => {
            for ([_]struct { hi: u16, max_k: usize }{
                .{ .hi = 8, .max_k = 3 },
                .{ .hi = 7, .max_k = 4 },
                .{ .hi = 6, .max_k = 4 },
                .{ .hi = 5, .max_k = 5 },
                .{ .hi = 4, .max_k = 7 },
                .{ .hi = 3, .max_k = 8 },
            }) |spec| {
                const lim_k = @min(spec.max_k, slots - 1);
                for (1..lim_k + 1) |k| addFillTemplate(&list, k, spec.hi);
            }
            for (1..slots) |k| addFillTemplate(&list, k, 2);
            // Cover mixed confidence within a full batch and with plain siblings.
            // Probe selection still samples only the largest, widest and BF16 boundary shapes.
            if (slots <= 8) {
                for ([_][8]u16{
                    .{ 4, 4, 3, 3, 2, 2, 1, 1 },
                    .{ 5, 4, 3, 3, 2, 2, 1, 1 },
                    .{ 6, 4, 3, 2, 2, 2, 1, 1 },
                    .{ 4, 3, 3, 2, 2, 2, 2, 1 },
                    .{ 4, 3, 2, 2, 2, 1, 1, 1 },
                    .{ 3, 3, 2, 2, 2, 2, 1, 1 },
                    .{ 3, 2, 2, 2, 2, 2, 2, 1 },
                }) |row| addTemplate(&list, row[0..slots]);
                for (1..slots) |k| {
                    var row: [8]u16 = @splat(2);
                    @memset(row[0..k], 3);
                    addTemplate(&list, row[0..slots]);
                    @memset(row[0..k], 4);
                    addTemplate(&list, row[0..slots]);
                    @memset(row[k..slots], 3);
                    addTemplate(&list, row[0..slots]);
                }
            }
            addTwoTierTemplate(&list, &.{
                .{ 5, 3, 3, 1 },
                .{ 4, 4, 3, 1 },
                .{ 4, 3, 3, 2 },
                .{ 4, 4, 2, 2 },
                .{ 4, 3, 1, 1 },
            });
        },
    }
    return list.count;
}

/// Soft target for resident drafts. Keep the full physical width available
/// to warm-up, arena sizing and batches with long surviving prefixes.
pub const group_draft_target_rows: usize = 32;

pub fn groupDraftWidth(drafts: usize, joined: usize, slots: usize) usize {
    if (drafts == 0 or slots < 2 or slots > Drafter.max_batch_slots or slots >= joined) return 0;
    // The uniform template always fits. Avoid enumerating mixed verify shapes
    // on both sides of every batch draft just to recover its uniform share.
    return @min(fwd.groupRows(drafts, joined, slots), 64 / slots) -| 1;
}

pub const beginJoinedGroups = Exec.beginJoinedGroups;

/// All valid slot counts (`2 <= slots <= joined / 2` and `slots <= Drafter.max_batch_slots`, where
/// `groupRows >= 2`) so every legal multi-slot concurrency width is covered by dry probes.
pub fn joinedGroupProbeSlots(joined: usize, out: *[joined_rows_max]usize) []usize {
    return group_policy.joinedGroupProbeSlots(joined, Drafter.max_batch_slots, out);
}

pub const endJoinedGroups = Exec.endJoinedGroups;

pub const envelope_arch = "hy4flash-v6";

pub const DrafterKey = struct {
    draft: u32 = 0,
    layers: u32 = 0,
    targets_hash: [16]u8 = @splat('0'),
    lc_out_stq: bool = false,
    lc_rank: u32 = 0,
    lc_inter: u32 = 0,
    sample_from_anchor: bool = true,
    mtp_fusion: u8 = 0,
    enable_confidence_head: bool = false,
    banks_hash: [16]u8 = @splat('0'),
};

pub const VisionEncodeKey = struct {
    max_patches: u64 = 0,
    attn_rows: u64 = 0,
    mlp_rows: u64 = hy4_config.vision_mlp_rows,
    /// `0 = bf16`, `1 = fast8`, `2 = mixed`.
    codec: u8 = 0,
    vision: hy4_config.Vision = .{},
};

/// Exact inputs steering Hy4-Flash's static-bill plan envelopes and latched HC grants.
pub const EnvelopeKeyInput = struct {
    manifest_key: manifest.Key,
    reach: usize,
    joined: usize,
    kv: KVQuantConfig,
    drafter: ?DrafterKey = null,
    verify_rows_cap: u32 = hy4_config.verify_rows_max,
    keep_hidden: bool = false,
    serves_requests: bool = true,
    encode: ?VisionEncodeKey = null,
    has_suppress: bool = false,
    alignment: u64 = plan.region.default_alignment,
    guard: u64 = plan.region.test_guard,
    streaming: cooler_pipelines.EnvelopeStreaming = .{},
    engram_hash: ?[16]u8 = null,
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
    index_score_sheet_bytes: u64 = hy4_config.index_score_sheet_bytes,
    prefetch_lead_rows: u8 = 0,
    tp_size: u32 = 1,
    has_lm_head: bool = true,
    packed_prefill: bool = false,
    trunk_rates_hash: [16]u8 = @splat('0'),
    expert_rates_hash: [16]u8 = @splat('0'),
};

fn fwdFlagsMask() u32 {
    var mask: u32 = 0;
    const flags = [_]bool{
        fwd.backMixOn(),
        fwd.coreKernelOn(),
        fwd.horizFrontOn(),
    };
    for (flags, 0..) |f, i| {
        if (f) mask |= (@as(u32, 1) << @intCast(i));
    }
    return mask;
}

pub noinline fn trunkRatesHash(m: *const Model) [16]u8 {
    const Lin = @import("hy4_forward_call.zig").stq.Lin;
    var d: manifest.Digest = .{};
    if (m.lm_head_stq) |bank| {
        hashBankRate(&d, bank);
    } else {
        hashLinRate(&d, .{ .w = m.lm_head, .stq = null });
    }
    if (m.embed_gpu) |g| {
        d.addInt("embed_kind", 1);
        hashBankRate(&d, g.bank);
    } else if (m.embed_gather) |g| {
        d.addInt("embed_kind", 2);
        d.addInt("rate", g.n);
    } else {
        d.addInt("embed_kind", 0);
        hashLinRate(&d, .{ .w = m.embed, .stq = null });
    }
    d.addInt("layers", m.config.layers);
    for (m.layers[0..m.config.layers]) |*layer| {
        for ([_]Lin{
            layer.attn.q_a,
            layer.attn.q_b,
            layer.attn.kv_a,
            layer.attn.gate,
            layer.attn.o,
        }) |lin| {
            hashLinRate(&d, lin);
        }
        switch (layer.ffn) {
            .dense => |dense| {
                d.addInt("ffn", 0);
                for ([_]Lin{ dense.sw.gate, dense.sw.up, dense.sw.down }) |lin| {
                    hashLinRate(&d, lin);
                }
            },
            .moe => |moe| {
                d.addInt("ffn", 1);
                for ([_]Lin{
                    moe.lat_down,
                    moe.lat_up,
                    moe.shared.gate,
                    moe.shared.up,
                    moe.shared.down,
                }) |lin| {
                    hashLinRate(&d, lin);
                }
            },
        }
    }
    return d.hex();
}

pub const expertRatesHash = Exec.expertRatesHash;

fn kindsHash(c: *const hy4_config.Config) [16]u8 {
    var d: manifest.Digest = .{};
    const n = @min(c.layers, c.kinds.len);
    for (c.kinds[0..n]) |k| d.addInt("kind", @backingInt(k));
    return d.hex();
}

noinline fn engramHash(m: *const Model) [16]u8 {
    const e = &m.config.engram;
    var d: manifest.Digest = .{};
    const n = @min(e.n, e.layers.len);
    d.addInt("n", n);
    d.addInt("heads", e.heads);
    d.addInt("hd", e.head_dim);
    d.addInt("max_ngram", e.max_ngram);
    d.addInt("sym_i8_row", @intFromBool(e.sym_i8_row));
    for (e.layers[0..n], e.rows[0..n]) |l, r| {
        d.addInt("layer", l);
        d.addInt("rows", r);
    }
    d.addInt("stores", m.engram_store.len);
    for (m.engram_store) |*store| {
        d.addInt("disk", @intFromBool(store.disk != null));
        d.addInt("disk_enc", if (store.disk) |*tbl| @backingInt(tbl.encoding()) else 0);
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

noinline fn hashBankRate(d: *manifest.Digest, bank: @import("hy4_forward_call.zig").stq.Bank) void {
    const sh: []const c_int = if (bank.w.ctx != null) api.getShape(bank.w) else &.{};
    d.addInt("stq", 1);
    d.addInt("rate", if (sh.len > 0) @intCast(sh[sh.len - 1]) else 0);
}

noinline fn hashLinRate(d: *manifest.Digest, lin: @import("hy4_forward_call.zig").stq.Lin) void {
    if (lin.stq) |bank| {
        hashBankRate(d, bank);
    } else {
        d.addInt("stq", 0);
        d.addInt("rate", if (lin.w.ctx != null) @as(u32, @bitCast(@backingInt(api.dtype(lin.w)))) else 0);
    }
}

pub noinline fn drafterBanksHash(dr: *const Drafter) [16]u8 {
    var d: manifest.Digest = .{};
    for ([_]@import("hy4_forward_call.zig").stq.Lin{ dr.eh_proj, dr.lc_gate, dr.lc_up, dr.lc_down, dr.lc_out }) |lin| {
        hashLinRate(&d, lin);
    }
    d.addInt("layers", dr.layers.len);
    for (dr.layers) |*ly| {
        for ([_]@import("hy4_forward_call.zig").stq.Lin{
            ly.attn.q_a,
            ly.attn.q_b,
            ly.attn.kv_a,
            ly.attn.gate,
            ly.attn.o,
            ly.mlp.gate,
            ly.mlp.up,
            ly.mlp.down,
        }) |lin| {
            hashLinRate(&d, lin);
        }
    }
    return d.hex();
}

pub noinline fn envelopeKey(in: EnvelopeKeyInput) [32]u8 {
    var norm = in;
    norm.joined = if (in.joined > 1) @min(in.joined, joined_rows_max) else 0;
    var d = cooler_pipelines.beginEnvelopeDigest(envelope_arch, norm.manifest_key, norm.reach, norm.joined, joined_rows_max);
    cooler_pipelines.hashStruct(&d, norm);
    return d.final();
}

pub noinline fn envelopeKeyFor(
    manifest_key: manifest.Key,
    m: *const Model,
    reach: usize,
    drafter: ?*const Drafter,
    kv: KVQuantConfig,
    has_encode: bool,
    max_patches: u64,
    vision_attn_rows: u64,
    vision_codec: u8,
    joined: usize,
    has_suppress: bool,
) [32]u8 {
    return envelopeKey(.{
        .manifest_key = manifest_key,
        .reach = reach,
        .joined = joined,
        .kv = kv,
        .drafter = if (drafter) |dr| .{
            .draft = m.config.dfly.draft,
            .layers = m.config.dfly.layers,
            .targets_hash = dflyTargetsHash(&m.config.dfly),
            .lc_out_stq = dr.lc_out.stq != null,
            .lc_rank = @intCast(dr.lc_rank),
            .lc_inter = m.config.dfly.logit_correction_intermediate_size,
            .sample_from_anchor = dr.sample_from_anchor,
            .mtp_fusion = @backingInt(m.config.dfly.mtp_fusion),
            .enable_confidence_head = m.config.dfly.enable_confidence_head,
            .banks_hash = drafterBanksHash(dr),
        } else null,
        .verify_rows_cap = m.verify_rows_cap,
        .keep_hidden = m.keep_hidden,
        .serves_requests = m.serves_requests,
        .encode = if (has_encode) .{
            .max_patches = max_patches,
            .attn_rows = vision_attn_rows,
            .mlp_rows = hy4_config.vision_mlp_rows,
            .codec = vision_codec,
            .vision = m.config.vision orelse .{},
        } else null,
        .has_suppress = has_suppress,
        .streaming = cooler_pipelines.EnvelopeStreaming.fromEngine(m.streamed, m.experts),
        .engram_hash = if (m.hash != null) engramHash(m) else null,
        .embed_gpu = m.embed_gpu != null,
        .embed_gather = m.embed_gather != null,
        .lm_head_stq = m.lm_head_stq != null,
        .trunk_stq = m.quant.trunk != null,
        .trunk_dec_code = cooler_pipelines.stqDecodeCode(m.quant.trunk),
        .expert_stq = m.quant.expert != null,
        .expert_dec_code = cooler_pipelines.stqDecodeCode(m.quant.expert),
        .dense_layers = m.config.dense_layers,
        .dense_inter = m.config.dense_inter,
        .nope_dim = m.config.nope_dim,
        .v_dim = m.config.v_dim,
        .indexer_head_dim = m.config.indexer.head_dim,
        .kinds_hash = kindsHash(&m.config),
        .image_id = m.config.image_id,
        .hc_tg = @import("../hc_kernels.zig").shared().hc_tg,
        .wide_on = hy4_hc.wideOn(),
        .pick_tg = @import("hy4_forward_call.zig").index.pickTg() orelse 0,
        .fwd_flags = fwdFlagsMask(),
        .widen_block_bytes = fwd.widenBlockBytes(),
        .index_score_sheet_bytes = hy4_config.index_score_sheet_bytes,
        .prefetch_lead_rows = m.prefetch_lead_rows,
        .tp_size = if (m.tp_shard) |sh| sh.size else 1,
        .has_lm_head = m.hasLmHead(),
        .packed_prefill = @import("hy4_flags.zig").packedPrefillEnvOn(),
        .trunk_rates_hash = trunkRatesHash(m),
        .expert_rates_hash = expertRatesHash(m),
    });
}

/// Restores `Plans` and `hy4_hc` grants from a verified cached envelope while running all mandatory fixed Metal
/// allocations and sampler setup. Returns null if the arch-private grants payload is malformed (caller falls back to
/// full `probeWide()` and dry probes).
pub noinline fn restoreFromEnvelope(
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
        .verify_on = drafter != null or (m.isFollower() and m.keep_hidden and m.config.dfly.layers > 0),
        .narrow = .{ .scratch = env.narrow.scratch, .host = env.narrow.host },
        .encode = .{ .scratch = env.encode.scratch, .host = env.encode.host },
        .envelope_key = env.key,
        .envelope_dirty = false,
    };
    errdefer p.deinit(gpa);
    try cooler_pipelines.restoreWideEntries(gpa, &p.wide_cache, env.wide);

    const solo_verify_max: usize = @min(@max(@as(usize, @intCast(fwd.verify_rows_max)), @as(usize, m.verify_rows_cap)), reach);
    m.logits_rows = @intCast(@max(solo_verify_max, @min(p.joined, hy4_config.max_concurrent_slots)));
    try m.makeLogitsBlocks();
    try m.makeIdsBlock();
    if (m.hasLmHead()) try @import("hy4_sample_plan.zig").initCached(m, p, masks);

    cooler_pipelines.logEnvelopeRestored("[hy4-plan]", p.narrow, p.alignment, env.wide.len, t0, "; skipped probeWide and dry probes");
    return p;
}

/// Persists `p`'s narrow, encode, wide_cache envelopes and latched `hy4_hc` grants beside the active manifest.
pub fn saveEnvelope(m: *const Model, p: *Plans) void {
    if (p.envelope_key == null) return;
    const grants_bytes = hy4_hc.encodeGrants(p.gpa, @intCast(m.config.hc_mult), @intCast(m.config.dim)) catch return;
    defer p.gpa.free(grants_bytes);
    cooler_pipelines.saveCachedEnvelope(p.gpa, envelope_arch, p.envelope_key, p.narrow, p.encode, &p.wide_cache, grants_bytes, &p.envelope_dirty);
}
