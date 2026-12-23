//! Step-5 on the static bill (D97 Everywhere): dry-probes worst-case narrow (decode, verify, replay,
//! MTP-3 draft/sync, joined, grouped verify, samples) and wide (prefill chunk + image encode) envelopes
//! via `plan.region.needWithGuard` to size one shared Metal arena `[host ring x 2 | scratch]`, supports
//! envelope caching (`loadPlanEnvelope` / `saveEnvelope`), and discovers all served Metal pipelines dry
//! (`makeWarmPipelines`) before seal.
const std = @import("std");
const api = @import("../tensor/api.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const log = @import("../log.zig");
const manifest = @import("../pipeline_manifest.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
const cooler_kit = @import("../arch/cooler_kit.zig");
const group_policy = @import("../group_spec_policy.zig");
const KVQuantConfig = @import("../kv_quant.zig").KVQuantConfig;
const exl3 = @import("sushi_trellis");
const GemmScope = exl3.linear.GemmScope;
const step5_config = @import("step5_config.zig");
const step5_model = @import("step5_model.zig");
const step5_mtp = @import("step5_mtp.zig");
const step5_vision = @import("step5_vision.zig");
const fwd = @import("step5_forward.zig");
const Model = step5_model.Model;
const Readout = Model.Readout;
const Drafter = step5_mtp.Drafter;

const joined_rows_max: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
// At 64 rows, 16 slots admit 3 uniform, 3 × 15 mixed and 4 two-tier templates.
pub const max_group_templates: usize = 64;

// Compile-time single-source pins: `step5_bill.zig` stays strictly MLX-free (host tier), so every shared
// bill/storage constant is locked to its storage/prefix/sched definition here.
comptime {
    const step5_bill = @import("step5_bill.zig");
    const step5_store = @import("step5_store.zig");
    const step5_kv = @import("step5_kv.zig");
    const step5_prefix = @import("step5_prefix.zig");
    std.debug.assert(step5_bill.rows_grow_div == step5_store.rows_grow_div);
    std.debug.assert(step5_bill.max_verify_rows == @as(u64, @intCast(fwd.verify_rows_max)));
    std.debug.assert(step5_bill.max_mtp_layers == step5_mtp.max_layers);
    std.debug.assert(step5_bill.kv_group_size == step5_kv.group_size);
    std.debug.assert(step5_bill.live_point_cap == step5_model.live_point_cap);
    std.debug.assert(step5_bill.point_slots == step5_model.live_point_cap + step5_prefix.record_point_cap);
}

/// Maximum joined rows for a streamed Cooler load whose expert cache holds `slots` experts per layer:
/// delegates to shared `arch/sched_types.streamedRowsCap`.
pub fn streamedRowsCap(experts: usize, top_k: usize, slots: usize, hw_max: usize) usize {
    return @import("../arch/sched_types.zig").streamedRowsCap(experts, top_k, slots, hw_max);
}

pub fn joinedRows(config: *const @import("../model.zig").ModelConfig) usize {
    return @import("step5_sched.zig").coolerRows(config).rows;
}

pub const Phase = enum {
    forward,
    draft,
    sync_mtp,
    wide,
    joined,
};

/// One shape a dry probe executes: `rows` rows after a state `n` rows deep.
pub const Probe = struct {
    rows: usize,
    readout: Readout,
    kv: KVQuantConfig,
    n: usize = 0,
    phase: Phase = .forward,
    keep_hidden: bool = false,
    image_rows: u32 = 0,
    joined: u8 = 0,
    drafter: ?*const Drafter = null,
    groups: []const u16 = &.{},
    ns: []const usize = &.{},
    lm_head_nax: bool = false,
    mtp_pos: usize = 0,
    mtp_pos_mixed: bool = false,
    mtp_cold_slots: u8 = 0,
    mtp_half_slots: u8 = 0,
};

pub const Key = Probe;
pub const Encode = struct { tower: *const step5_vision.Tower, max_patches: u64 };
pub const ArenaHost = plan_host.arena_host.ArenaHost;

pub const Plans = struct {
    gpa: std.mem.Allocator,
    alignment: u64 = plan.region.default_alignment,
    guard: u64 = plan.region.test_guard,
    reach: usize,
    joined: usize = 0,
    kv: KVQuantConfig,
    drafter: ?*const Drafter = null,
    sample: @import("step5_sample_plan.zig").State = .{},
    narrow: plan.region.Need = .{},
    encode: plan.region.Need = .{},
    region: plan.region.Need = .{},
    region_rows: usize = 0,
    wide_cache: plan.probe.WideCache = .empty,
    host: ArenaHost = .{},
    envelope_key: ?[32]u8 = null,
    envelope_dirty: bool = false,

    pub fn layoutWith(p: *const Plans, wide_need: plan.region.Need) plan.region.Layout {
        return p.host.layoutFor(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    pub fn billedArenaBytesWith(p: *const Plans, wide_need: plan.region.Need) u64 {
        return p.host.billedArenaBytes(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    pub fn deinit(p: *Plans) void {
        p.host.deinit();
        p.sample.deinit();
        p.wide_cache.deinit(p.gpa);
    }

    pub fn destroy(p: *Plans, gpa: std.mem.Allocator) void {
        p.deinit();
        gpa.destroy(p);
    }
};

pub const Set = Plans;
pub const Passes = plan.probe.Passes;
pub const Ids = plan.probe.Ids;

fn recordPasses(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids: Ids) !Passes {
    return Exec.recordPasses(Probe, m, gpa, probe, reach, fill, ids, recordPass);
}

fn recordPass(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver) !plan_trace.Trace {
    if (probe.phase == .draft) {
        return if (probe.groups.len > 0)
            recordDraftBatch(m, gpa, probe, reach, fill, ids_kind, driver)
        else
            recordDraft(m, gpa, probe, reach, fill, ids_kind, driver);
    }
    if (probe.phase == .sync_mtp) return recordSyncMtp(m, gpa, probe, reach, fill, ids_kind, driver);
    if (probe.phase == .joined) {
        return if (probe.groups.len > 0)
            Exec.recordJoinedGroupsPass(Probe, m, gpa, probe, reach, fill, ids_kind, driver)
        else
            Exec.recordJoinedPass(Probe, m, gpa, probe, if (probe.joined > 0) @as(usize, probe.joined) else probe.rows, reach, fill, ids_kind, driver);
    }
    return Exec.recordForwardPass(Probe, m, gpa, probe, reach, fill, ids_kind, driver);
}

fn recordDraft(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver) !plan_trace.Trace {
    const d = probe.drafter orelse return error.Step5MtpMissing;
    const own = m.lendOwn();
    defer own.end();
    const keep_was = m.keep_hidden;
    const mtp_was = m.mtp_layers;
    const kv_was = m.own.kv;
    defer {
        m.keep_hidden = keep_was;
        m.mtp_layers = mtp_was;
        m.own.kv = kv_was;
    }
    m.keep_hidden = true;
    m.mtp_layers = d.num_layers;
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
        try m.dryState(probe.n, reach);
        try m.dryHandover();
        const mtp_st = try m.ensureMtpState(&m.own, d.num_layers);
        try mtp_st.dryState(probe.mtp_pos, m.s);
    }
    var id_buf: [1]u32 = undefined;
    spreadIds(&m.config, &id_buf, ids_kind);
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        var drafted = try d.draftBlock(m, &m.own.mtp_state, id_buf[0], m.own.last_hidden, probe.rows);
        drafted.deinit();
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[step5-plan] an ask of {d} B outlives a draft of {d} steps at mtp_pos={d} (ordinal {d})\n", .{ rec.asks.items[at].bytes, probe.rows, probe.mtp_pos, at });
        }
        return e;
    };
}

fn recordSyncMtp(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver) !plan_trace.Trace {
    const d = probe.drafter orelse return error.Step5MtpMissing;
    if (probe.rows == 0 or probe.rows > @as(usize, @intCast(fwd.verify_rows_max))) return error.Step5RowsWidth;
    const own = m.lendOwn();
    defer own.end();
    const keep_was = m.keep_hidden;
    const mtp_was = m.mtp_layers;
    const kv_was = m.own.kv;
    defer {
        m.keep_hidden = keep_was;
        m.mtp_layers = mtp_was;
        m.own.kv = kv_was;
    }
    m.keep_hidden = true;
    m.mtp_layers = d.num_layers;
    m.own.kv = probe.kv;
    m.reset();
    defer m.reset();
    var h_target = api.empty();
    defer api.free(h_target);
    {
        var rec = plan.Recorder.begin(gpa);
        defer rec.deinit();
        var state_driver: plan.Driver = .{ .gpa = gpa };
        defer state_driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
        defer core.endRecording() catch {};
        try m.dryState(probe.n, reach);
        const mtp_st = try m.ensureMtpState(&m.own, d.num_layers);
        try mtp_st.dryState(probe.mtp_pos, m.s);
        h_target = try api.zeros(&.{ @intCast(probe.rows), @intCast(m.config.hidden_size) }, .float32);
    }
    var ids_buf: [4]u32 = undefined;
    spreadIds(&m.config, ids_buf[0..probe.rows], ids_kind);
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        try m.own.mtp_state.syncCommitted(d, m, ids_buf[0..probe.rows], h_target);
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[step5-plan] an ask of {d} B outlives syncCommitted of {d} rows at mtp_pos={d} (ordinal {d})\n", .{ rec.asks.items[at].bytes, probe.rows, probe.mtp_pos, at });
        }
        return e;
    };
}

fn recordDraftBatch(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver) !plan_trace.Trace {
    const d = probe.drafter orelse return error.Step5MtpMissing;
    const n = probe.groups.len;
    if (n < 2 or n > step5_mtp.max_batch_slots) return error.Step5RowsWidth;
    const own = m.lendOwn();
    defer own.end();
    const keep_was = m.keep_hidden;
    const mtp_was = m.mtp_layers;
    defer {
        m.keep_hidden = keep_was;
        m.mtp_layers = mtp_was;
    }
    m.keep_hidden = true;
    m.mtp_layers = d.num_layers;
    const reqs = try gpa.alloc(step5_model.Request, n);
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
        const cold: usize = if (probe.mtp_cold_slots > 0) probe.mtp_cold_slots else if (probe.mtp_pos_mixed) 1 else 0;
        const half: usize = probe.mtp_half_slots;
        for (0..n) |i| {
            const ni = if (probe.ns.len > 0) probe.ns[i] else probe.n;
            reqs[i] = step5_model.Request.initServed(gpa, m.config, probe.kv);
            made = i + 1;
            const lent = m.lend(&reqs[i]);
            defer lent.end();
            try m.dryState(ni, reach);
            try m.dryHandover();
            const mtp_st = try m.ensureMtpState(&reqs[i], d.num_layers);
            const pos_i: usize = if (i < cold) 0 else if (i < cold + half) 2 else probe.mtp_pos;
            try mtp_st.dryState(pos_i, m.s);
        }
    }
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        const scope = try GemmScope.begin();
        defer scope.end();
        var mtp_ptrs: [step5_mtp.max_batch_slots]*step5_mtp.MtpRequestState = undefined;
        var h_targets: [step5_mtp.max_batch_slots]api.Arr = undefined;
        for (0..n) |i| {
            mtp_ptrs[i] = &reqs[i].mtp_state;
            h_targets[i] = reqs[i].last_hidden.?;
        }
        var t1s: [step5_mtp.max_batch_slots]u32 = undefined;
        spreadIds(&m.config, t1s[0..n], ids_kind);
        var out: [step5_mtp.max_batch_slots]step5_mtp.Draft = undefined;
        try d.draftBatch(m, mtp_ptrs[0..n], t1s[0..n], h_targets[0..n], probe.rows, out[0..n]);
        for (out[0..n]) |*dr| dr.deinit();
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[step5-plan] an ask of {d} B outlives draftBatch ({d} slots x {d} steps) (ordinal {d})\n", .{ rec.asks.items[at].bytes, n, probe.rows, at });
        }
        return e;
    };
}

/// Records `probe` under both fills and zero vs spread ids to prove data never steers unannotated allocations.
pub fn recordChecked(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize) !Passes {
    return Exec.recordChecked(Probe, m, gpa, probe, reach, recordPass);
}

fn spreadIds(c: *const step5_config.Config, ids: []u32, kind: Ids) void {
    plan.probe.fillSpreadIds(ids, kind, c.vocab_size, c.image_token_id, 7919);
}

fn measureProbe(m: *Model, p: *Plans, probe: Probe) !void {
    var passes = try recordChecked(m, p.gpa, probe, p.reach);
    defer passes.deinit();
    try plan.probe.foldNeed(p.gpa, &p.narrow, &passes, p.alignment, p.guard);
}

fn measureJoinedGroupProbe(
    m: *Model,
    p: *Plans,
    kv: KVQuantConfig,
    groups: []const u16,
    sum_ti: usize,
    depth: usize,
    probes: *usize,
) !void {
    try measureProbe(m, p, .{ .rows = sum_ti, .readout = .all, .keep_hidden = true, .kv = kv, .n = depth, .phase = .joined, .groups = groups });
    probes.* += 1;
    if (sum_ti > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) and exl3.kernels.gemmNaxOn()) {
        try measureProbe(m, p, .{ .rows = sum_ti, .readout = .all, .keep_hidden = true, .kv = kv, .n = depth, .phase = .joined, .groups = groups, .lm_head_nax = true });
        probes.* += 1;
    }
}

/// Sizes Step-5's D97 narrow arena envelopes from worst-case dry probes.
pub fn record(
    m: *Model,
    gpa: std.mem.Allocator,
    reach: usize,
    drafter: ?*const Drafter,
    kv: KVQuantConfig,
    encode: ?Encode,
    joined: usize,
) !*Plans {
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
    errdefer p.destroy(gpa);

    const min_logits: usize = if (drafts) @intCast(fwd.verify_rows_max) else 1;
    m.logits_rows = @intCast(@max(min_logits, @min(p.joined, fwd.max_joined_slots)));
    try m.makeLogitsBlocks();
    try m.makeIdsBlock();

    const c = &m.config;
    const rsize: usize = if (c.sparse_config.enabled) c.sparse_config.region_block_size else 8;
    const w: usize = c.sliding_window;
    var probes: usize = 0;

    // 1. Serial 1-row decode at key region/window/deep boundaries.
    const deep = reach -| 1;
    const deep_close = if (rsize > 1 and deep >= rsize - 1) (deep / rsize) * rsize + (rsize - 1) else deep;
    const deep_close_clamped = if (deep_close < reach) deep_close else deep_close -| rsize;
    const serial_pos = [_]usize{
        0,
        @min(rsize -| 1, deep),
        @min(rsize + 1, deep),
        @min(w + 1, deep),
        deep_close_clamped,
        deep,
    };
    for (serial_pos, 0..) |n, idx| {
        var dup = false;
        for (serial_pos[0..idx]) |prev| if (prev == n) {
            dup = true;
            break;
        };
        if (dup) continue;
        try measureProbe(m, p, .{ .rows = 1, .readout = .last, .keep_hidden = drafts or m.keep_hidden, .kv = kv, .n = n });
        probes += 1;
        if (drafts) {
            try measureProbe(m, p, .{ .rows = 1, .readout = .all, .keep_hidden = true, .kv = kv, .n = n });
            probes += 1;
        }
    }

    // 2. MTP-3 verify blocks, rollback replay, solo draft, committed sync, and batched draft.
    const verify_max: usize = @min(@as(usize, @intCast(fwd.verify_rows_max)), reach);
    if (drafter) |d| {
        const mtp_d = d.num_layers;
        if (verify_max >= 2) {
            var vrows_buf: [plan_host.cliffs.verify_buf_len]usize = undefined;
            for (plan_host.cliffs.verifyCliffWidths(verify_max, &vrows_buf)) |vr| {
                const n_deep = reach -| vr;
                try measureProbe(m, p, .{ .rows = vr, .readout = .all, .keep_hidden = true, .kv = kv, .n = n_deep });
                probes += 1;
                if (rsize > 1 and n_deep > 0) {
                    const n_close = (n_deep / rsize) * rsize + (rsize - 1);
                    const nc = if (n_close + vr <= reach) n_close else n_close -| rsize;
                    if (nc != n_deep and nc + vr <= reach) {
                        try measureProbe(m, p, .{ .rows = vr, .readout = .all, .keep_hidden = true, .kv = kv, .n = nc });
                        probes += 1;
                    }
                }
            }
        }
        const replay_max = @min(verify_max -| 1, reach -| 1);
        if (replay_max >= 1) {
            try measureProbe(m, p, .{ .rows = replay_max, .readout = .none, .keep_hidden = true, .kv = kv, .n = reach -| replay_max });
            probes += 1;
        }

        // Wrapped straddle depth for MTP sliding rings: `layers[2].pos = 2*w - 1` triggers both `part1` and `part2` in `RingTailSave`.
        const mtp_wrap_pos: usize = 2 * w + 2;
        try measureProbe(m, p, .{ .rows = mtp_d, .readout = .all, .keep_hidden = true, .kv = kv, .n = @min(1, deep), .phase = .draft, .drafter = d, .mtp_pos = 0 });
        probes += 1;
        try measureProbe(m, p, .{ .rows = mtp_d, .readout = .all, .keep_hidden = true, .kv = kv, .n = @min(1, deep), .phase = .draft, .drafter = d, .mtp_pos = mtp_wrap_pos });
        probes += 1;

        try measureProbe(m, p, .{ .rows = verify_max, .readout = .none, .keep_hidden = true, .kv = kv, .n = @min(1, deep), .phase = .sync_mtp, .drafter = d, .mtp_pos = 0 });
        probes += 1;
        try measureProbe(m, p, .{ .rows = verify_max, .readout = .none, .keep_hidden = true, .kv = kv, .n = @min(1, deep), .phase = .sync_mtp, .drafter = d, .mtp_pos = mtp_wrap_pos });
        probes += 1;

        if (p.joined >= 4) {
            var probe_slots: [joined_rows_max]usize = undefined;
            const valid_slots = joinedGroupProbeSlots(p.joined, &probe_slots);
            for (valid_slots, 0..) |slots, si| {
                const n_use = groupDraftWidth(mtp_d, p.joined, slots);
                if (n_use == 0 or slots * (n_use + 1) > 64) continue;
                var widths: [step5_mtp.max_batch_slots]u16 = @splat(@intCast(n_use));
                try measureProbe(m, p, .{ .rows = n_use, .readout = .all, .keep_hidden = true, .kv = kv, .n = @min(1, deep), .phase = .draft, .drafter = d, .groups = widths[0..slots], .mtp_pos = mtp_wrap_pos });
                probes += 1;
                try measureProbe(m, p, .{ .rows = n_use, .readout = .all, .keep_hidden = true, .kv = kv, .n = @min(1, deep), .phase = .draft, .drafter = d, .groups = widths[0..slots], .mtp_pos = mtp_wrap_pos, .mtp_pos_mixed = true });
                probes += 1;
                if (si + 1 == valid_slots.len) {
                    try measureProbe(m, p, .{ .rows = n_use, .readout = .all, .keep_hidden = true, .kv = kv, .n = @min(1, deep), .phase = .draft, .drafter = d, .groups = widths[0..slots], .mtp_pos = 0 });
                    probes += 1;
                }
                // Also measure the 9..16-row BF16 NAX arm when `n_use` runs 17..32-row INT8, and the SIMD arm
                // (`total <= PROJECT_ROWS_MAX`) when `n_use` runs NAX, so pre-draft clamping stays within `p.narrow`.
                var clamped_buf: [2]usize = undefined;
                for (draftBatchClampedWidths(slots, n_use, &clamped_buf)) |cw| {
                    var cw_widths: [step5_mtp.max_batch_slots]u16 = @splat(@intCast(cw));
                    try measureProbe(m, p, .{ .rows = cw, .readout = .all, .keep_hidden = true, .kv = kv, .n = @min(1, deep), .phase = .draft, .drafter = d, .groups = cw_widths[0..slots], .mtp_pos = mtp_wrap_pos });
                    probes += 1;
                }
            }
        }
    }

    // 3. Joined decode and joined-groups verify envelopes.
    if (p.joined > 1) {
        const j_depths = [_]usize{ deep_close_clamped, deep };
        var plain_buf: [plan_host.cliffs.plain_joined_buf_len]usize = undefined;
        for (plainJoinedProbeWidths(p.joined, fwd.max_joined_slots, &plain_buf)) |jw| {
            for (j_depths, 0..) |jd, ji| {
                if (ji > 0 and jd == j_depths[0]) continue;
                try measureProbe(m, p, .{ .rows = jw, .readout = .all, .keep_hidden = drafts or m.keep_hidden, .kv = kv, .n = jd, .phase = .joined, .joined = @intCast(jw) });
                probes += 1;
                if (jw > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) and exl3.kernels.gemmNaxOn()) {
                    try measureProbe(m, p, .{ .rows = jw, .readout = .all, .keep_hidden = drafts or m.keep_hidden, .kv = kv, .n = jd, .phase = .joined, .joined = @intCast(jw), .lm_head_nax = true });
                    probes += 1;
                }
            }
        }
        if (drafter) |d| if (p.joined >= 4) {
            var probe_slots: [joined_rows_max]usize = undefined;
            const valid_slots = joinedGroupProbeSlots(p.joined, &probe_slots);
            for (valid_slots, 0..) |slots, si| {
                var templates: [max_group_templates][joined_rows_max]u16 = undefined;
                const n_tpl = groupWidthTemplates(d.num_layers, p.joined, slots, &templates);
                if (n_tpl > 0) {
                    const picks = group_policy.selectGroupProbeTemplates(templates[0..n_tpl], slots, group_probe_bf16_cap);
                    for (picks.tis[0..picks.len], picks.sums[0..picks.len]) |ti, sum_ti| {
                        const max_w = templates[ti][0];
                        const n_deep = reach -| max_w;
                        try measureJoinedGroupProbe(m, p, kv, templates[ti][0..slots], sum_ti, n_deep, &probes);
                        if (rsize > 1 and n_deep > 0) {
                            const n_close = (n_deep / rsize) * rsize + (rsize - 1);
                            const nc = if (n_close + max_w <= reach) n_close else n_close -| rsize;
                            if (nc != n_deep and nc + max_w <= reach) {
                                try measureJoinedGroupProbe(m, p, kv, templates[ti][0..slots], sum_ti, nc, &probes);
                            }
                        }
                        if (si + 1 == valid_slots.len and reach > max_w and 1 != n_deep) {
                            try measureJoinedGroupProbe(m, p, kv, templates[ti][0..slots], sum_ti, 1, &probes);
                        }
                    }
                }
            }
        };
    }

    // 4. Image encode envelope.
    if (encode) |e| {
        p.encode = try @import("step5_encode_plan.zig").need(e.tower, gpa, e.max_patches, p.alignment, p.guard);
    }

    const narrow_layout = plan.region.withNarrowHeadroom(p.narrow, p.alignment);
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[step5-plan] {d} worst-case probes to {d}: raw narrow scratch {d} KB (with headroom {d} KB), host ring {d} KB x 2; recorded in {d} ms\n", .{
        probes, reach, p.narrow.scratch >> 10, narrow_layout.scratch >> 10, narrow_layout.host >> 10, ms,
    });
    return p;
}

pub const group_probe_bf16_cap: usize = plan_host.cliffs.bf16_nax_max;

/// Plain joined decode probe widths covering `max_joined_slots`, full `joined`,
/// the `9..16`-row BF16 NAX arm (`ROWS_NAX_BF16_MAX`), and the `<= 8`-row SIMD arm (`PROJECT_ROWS_MAX`).
pub fn plainJoinedProbeWidths(joined: usize, max_joined_slots: usize, out: []usize) []usize {
    return plan_host.cliffs.plainJoinedArmWidths(joined, max_joined_slots, out);
}

/// Extra `draftBatch` step widths below `n_use` covering the `9..16`-row BF16 NAX arm (`ROWS_NAX_BF16_MAX`)
/// and `<= 8`-row SIMD arm (`PROJECT_ROWS_MAX`) when `slots * (n_use + 1)` crosses either cliff.
pub fn draftBatchClampedWidths(slots: usize, n_use: usize, out: *[2]usize) []usize {
    return plan_host.cliffs.draftBatchClampedWidths(slots, n_use, out);
}

pub fn build(m: *Model, gpa: std.mem.Allocator, reach: usize, kv: KVQuantConfig, wide_rows: usize) !*Plans {
    return buildWith(m, gpa, reach, null, kv, wide_rows);
}

pub fn buildWith(m: *Model, gpa: std.mem.Allocator, reach: usize, drafter: ?*const Drafter, kv: KVQuantConfig, wide_rows: usize) !*Plans {
    const p = try record(m, gpa, reach, drafter, kv, null, 0);
    errdefer p.destroy(gpa);
    try makeArena(m, p, wide_rows);
    return p;
}

fn measureWide(m: *Model, p: *const Plans, most: *plan.region.Need, rows: usize, n: usize, readout: Readout, image_rows: u32) !void {
    if (rows == 0) return;
    var passes = try recordChecked(m, p.gpa, .{
        .rows = rows,
        .readout = readout,
        .keep_hidden = p.drafter != null or m.keep_hidden,
        .kv = p.kv,
        .n = n,
        .phase = .wide,
        .image_rows = image_rows,
    }, p.reach);
    defer passes.deinit();
    try plan.probe.foldNeed(p.gpa, most, &passes, p.alignment, p.guard);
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
        .nax_avail = exl3.kernels.gemmNaxOn(),
        .moe_bm32_tail = exl3.policy.moeI8Bm32WarmRowsFor(rows, m.config.moe_num_experts, @intCast(m.config.moe_top_k), exl3.device.current().class),
    }, &widths_buf);
    var most: plan.region.Need = .{};
    const rsize: usize = if (m.config.sparse_config.enabled) m.config.sparse_config.region_block_size else 8;
    for (widths) |r| {
        const deep_raw = p.reach -| r;
        const deep_unaligned = if (deep_raw > 0 and rsize > 1 and (deep_raw % rsize) == 0) deep_raw - 1 else deep_raw;
        try measureWide(m, p, &most, r, deep_unaligned, .last, 0);
        if (deep_unaligned != deep_raw) try measureWide(m, p, &most, r, deep_raw, .last, 0);
        try measureWide(m, p, &most, r, 0, .none, 0);
        if (m.config.vision_config != null and r > 0) {
            try measureWide(m, p, &most, r, deep_unaligned, .last, @intCast(r));
        }
    }
    try p.wide_cache.put(p.gpa, rows, most);
    p.envelope_dirty = true;
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[step5-plan] {d}-row prefill region: raw scratch {d} KB, host {d} KB; measured in {d} ms\n", .{ rows, most.scratch >> 10, most.host >> 10, ms });
    return most;
}

const ExecSpec = struct {
    pub const Model = step5_model.Model;
    pub const Request = step5_model.Request;
    pub const Plans = @import("step5_plan.zig").Plans;
    pub const Readout = step5_model.Model.Readout;
    pub const Seg = step5_model.Model.Seg;
    pub const Group = step5_model.Model.Group;
    pub const Drafter = step5_mtp.Drafter;
    pub const Draft = step5_mtp.Draft;
    pub const log_tag = "[step5-plan]";
    pub const verify_rows_max = fwd.verify_rows_max;
    pub const max_joined_slots: usize = fwd.max_joined_slots;
    pub const cap_joined_by_slots: bool = false;
    pub const reserve_joined_requests: bool = true;
    pub const ModelMissingErr = error.Step5ModelMissing;
    pub const JoinedKvUnplannedErr = error.Step5JoinedKvUnplanned;
    pub const RowsWidthErr = error.Step5RowsWidth;
    pub const PlanDataSteersErr = error.Step5PlanDataSteers;
    pub const force_keep_hidden_on_multi_group: bool = true;
    pub const vision_image_dtype: api.Dtype = .bfloat16;
    pub const spreadIds = @import("step5_plan.zig").spreadIds;

    pub fn canSpliceVision(m: *const step5_model.Model) bool {
        return m.config.vision_config != null;
    }

    pub fn hiddenDim(m: *const step5_model.Model) u32 {
        return m.config.hidden_size;
    }

    pub fn imageTokenId(m: *const step5_model.Model) u32 {
        return m.config.image_token_id;
    }

    pub fn initDryRequest(gpa: std.mem.Allocator, m: *const step5_model.Model, kv: KVQuantConfig) !step5_model.Request {
        return step5_model.Request.initServed(gpa, m.config, kv);
    }

    pub fn extendRows(m: *step5_model.Model, segs: []const step5_model.Model.Seg) !api.Arr {
        return m.extendRows(segs);
    }

    pub fn extendGroups(m: *step5_model.Model, groups: []const step5_model.Model.Group) !api.Arr {
        return m.extendGroups(groups);
    }

    pub fn writeGroupBlock(m: *step5_model.Model, req: *step5_model.Request, joined: api.Arr, start: c_int, end: c_int, w_i: usize, s: api.Stream) !api.Arr {
        const cap_rows = @max(m.requestLogitsRows(), @as(c_int, @intCast(w_i)));
        return step5_model.writeGroupBlock(req, joined, start, end, cap_rows, s);
    }

    pub fn layerCount(m: *const step5_model.Model) usize {
        return m.config.num_hidden_layers;
    }

    pub fn isMoeLayer(m: *const step5_model.Model, l: usize) bool {
        return m.config.isMoeLayer(l);
    }

    pub fn residentRateBank(m: *const step5_model.Model, l: usize) @TypeOf(m.stq_experts[l]) {
        return m.stq_experts[l];
    }
};

const Exec = cooler_kit.PlanExec(ExecSpec);

pub fn makeArena(m: *Model, p: *Plans, wide_rows: usize) !void {
    return Exec.makeArena(m, p, wide_rows, regionAt);
}

// ── Dry Pipeline Discovery (Zero Late Pipelines) ─────────────────────────────────────────────────

pub const WarmSpec = struct {
    rows: usize,
    n: usize,
    readout: Readout,
    phase: Phase = .forward,
    keep_hidden: bool = false,
    image_rows: u32 = 0,
};

fn appendUniqueWarmSpec(list: *std.ArrayList(WarmSpec), gpa: std.mem.Allocator, reach: usize, spec: WarmSpec) !void {
    return Exec.appendUniqueWarmSpec(WarmSpec, list, gpa, reach, spec);
}

pub fn coveringProbes(
    gpa: std.mem.Allocator,
    c: *const step5_config.Config,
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
    const decode_max: usize = @min(@as(usize, exl3.kernels.DECODE_ROWS_MAX), reach);
    const rsize: usize = if (c.sparse_config.enabled) c.sparse_config.region_block_size else 8;
    const thr: usize = if (c.sparse_config.enabled) @as(usize, c.sparse_config.topk) * rsize else 0;
    const w: usize = c.sliding_window;
    const wide_chunk: usize = @min(@max(chunk, 1), reach);

    // 1. Shallow depths (n = 0, 1) and narrow widths 1..narrow_cap.
    try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = 0, .readout = .last, .keep_hidden = keep_hidden });
    if (drafts) try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = 0, .readout = .all, .keep_hidden = true });
    if (keep_hidden) try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = 0, .readout = .last, .keep_hidden = false });
    try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = 1, .readout = .last, .keep_hidden = keep_hidden });
    for (2..narrow_cap + 1) |r| {
        const ph: Phase = if (drafts and r <= verify_max) .forward else .wide;
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = r, .n = 0, .readout = .last, .phase = ph, .keep_hidden = keep_hidden });
        if (drafts and r <= verify_max) {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = r, .n = 0, .readout = .all, .phase = .forward, .keep_hidden = true });
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = r, .n = 1, .readout = .all, .phase = .forward, .keep_hidden = true });
        }
    }
    if (drafts and verify_max >= 2) {
        for (1..verify_max) |rr| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rr, .n = 1, .readout = .none, .phase = .forward, .keep_hidden = true });
        }
    }
    if (decode_max + 1 <= reach) {
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = decode_max + 1, .n = 0, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
    }

    // 2. Region-close, sliding window, and DSA sparse threshold boundaries.
    if (rsize > 1) {
        for ([_]usize{ rsize - 1, rsize, rsize + 1 }) |d| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = d, .readout = .last, .keep_hidden = keep_hidden });
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 2, .n = d, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
            if (drafts) for (2..verify_max + 1) |vr| {
                try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = d, .readout = .all, .phase = .forward, .keep_hidden = true });
            };
        }
    }
    if (w > 1) {
        for ([_]usize{ w - 1, w, w + 1 }) |d| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = d, .readout = .last, .keep_hidden = keep_hidden });
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 2, .n = d, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
            if (drafts) for (2..verify_max + 1) |vr| {
                try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = d, .readout = .all, .phase = .forward, .keep_hidden = true });
            };
        }
    }
    if (thr > 1) {
        for ([_]usize{ thr - 1, thr, thr + 1 }) |d| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = d, .readout = .last, .keep_hidden = keep_hidden });
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 2, .n = d, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
            if (drafts) for (2..verify_max + 1) |vr| {
                try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = vr, .n = d, .readout = .all, .phase = .forward, .keep_hidden = true });
            };
        }
    }

    // 3. Narrow widths at deep context past sliding window and DSA budget.
    for (1..narrow_cap + 1) |r| {
        const n_deep = reach - r;
        const ph: Phase = if (r == 1 or (drafts and r <= verify_max)) .forward else .wide;
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = r, .n = n_deep, .readout = .last, .phase = ph, .keep_hidden = keep_hidden });
        if (drafts and r <= verify_max) {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = r, .n = n_deep, .readout = .all, .phase = .forward, .keep_hidden = true });
        }
        if (drafts and r < verify_max) {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = r, .n = n_deep, .readout = .none, .phase = .forward, .keep_hidden = true });
        }
        if (r == 1 and n_deep > 0) {
            const alt = if (rsize > 1) (n_deep / rsize) * rsize + (rsize - 1) else n_deep;
            if (alt < reach and alt != n_deep) try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = alt, .readout = .last, .keep_hidden = keep_hidden });
        }
    }
    if (keep_hidden) {
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = reach - 1, .readout = .last, .keep_hidden = false });
    }

    // 4. Wide prefill widths (unaligned tails, DECODED_MIN_ROWS, Class.d MoE INT8 cutover, beside, chunk).
    const decoded_min: usize = @intCast(exl3.trunk_gemm.DECODED_MIN_ROWS);
    const moe_cut = exl3.policy.moeI8CutoverWarmRowsFor(wide_chunk, c.moe_num_experts, @intCast(c.moe_top_k), exl3.device.current().class);
    const wide_cands = [_]usize{
        narrow_cap + 1,
        64,
        69,
        100,
        128,
        256,
        257,
        512,
        805,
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
        const deep_n = reach - rw;
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rw, .n = deep_n, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
        if (deep_n > 0 and rsize > 1 and (deep_n % rsize) == 0) {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rw, .n = deep_n - 1, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden });
        }
    }
    // 5. Image splice gather pipelines (BF16 non-zero offset slice + concat + take).
    if (c.vision_config != null) {
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = @min(@as(usize, 2), reach), .n = 0, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden, .image_rows = 1 });
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = wide_chunk, .n = 0, .readout = .last, .phase = .wide, .keep_hidden = keep_hidden, .image_rows = @intCast(@min(wide_chunk, 4)) });
    }
    return list.toOwnedSlice(gpa);
}

/// Discovers and compiles all served Metal pipelines across `coveringProbes` dry without GPU execution or SSD reads.
pub fn makeWarmPipelines(m: *Model, gpa: std.mem.Allocator, chunk: usize, beside: usize) !bool {
    const p = m.plans orelse m.recorded orelse return false;
    if (!plan.dryWarmEligibleNow(true, true, false)) return false;
    if (m.plans) |pl| try pl.host.releaseAliasLease();
    const drafts = p.drafter != null;
    const keep_h = drafts or m.keep_hidden;
    const specs = try coveringProbes(gpa, &m.config, p.reach, chunk, beside, keep_h, drafts);
    defer gpa.free(specs);

    const dry = plan.DryMakesGuard.begin();
    defer dry.end();

    const made0 = core.pipelineCount();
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
    if (p.drafter) |d| {
        const w = m.config.sliding_window;
        const mtp_positions = [_]usize{ 0, 1, 2 * w + 2 };
        for (mtp_positions) |mp| {
            var dp = try recordPasses(m, gpa, .{
                .rows = d.num_layers,
                .readout = .all,
                .keep_hidden = true,
                .kv = p.kv,
                .n = @min(1, p.reach -| 1),
                .phase = .draft,
                .drafter = d,
                .mtp_pos = mp,
            }, p.reach, .zeros, .spread);
            passes_ran += dp.traces.len;
            dp.deinit();
            for (1..@as(usize, @intCast(fwd.verify_rows_max)) + 1) |sr| {
                var sp = try recordPasses(m, gpa, .{
                    .rows = sr,
                    .readout = .none,
                    .keep_hidden = true,
                    .kv = p.kv,
                    .n = @min(1, p.reach -| 1),
                    .phase = .sync_mtp,
                    .drafter = d,
                    .mtp_pos = mp,
                }, p.reach, .zeros, .spread);
                passes_ran += sp.traces.len;
                sp.deinit();
            }
        }
        if (p.joined >= 4) {
            const mtp_wrap_pos: usize = 2 * w + 2;
            var probe_slots: [joined_rows_max]usize = undefined;
            const valid_slots = joinedGroupProbeSlots(p.joined, &probe_slots);
            for (valid_slots) |slots| {
                const n_use = groupDraftWidth(d.num_layers, p.joined, slots);
                if (n_use == 0 or slots * (n_use + 1) > 64) continue;
                var widths: [step5_mtp.max_batch_slots]u16 = @splat(@intCast(n_use));
                const batch_variants = [_]struct { pos: usize, mixed: bool }{
                    .{ .pos = mtp_wrap_pos, .mixed = false },
                    .{ .pos = mtp_wrap_pos, .mixed = true },
                    .{ .pos = 0, .mixed = false },
                };
                for (batch_variants) |bv| {
                    var bp = try recordPasses(m, gpa, .{
                        .rows = n_use,
                        .readout = .all,
                        .keep_hidden = true,
                        .kv = p.kv,
                        .n = @min(1, p.reach -| 1),
                        .phase = .draft,
                        .drafter = d,
                        .groups = widths[0..slots],
                        .mtp_pos = bv.pos,
                        .mtp_pos_mixed = bv.mixed,
                    }, p.reach, .zeros, .spread);
                    passes_ran += bp.traces.len;
                    bp.deinit();
                }
            }
            // Dry-warm every `17..=24` (`k=2`, `ns=8`) and `17..=20` (`k=1`, `ns=10`) row total in `draftBatch`
            // so `eh_proj` / `shared_head` row-32 INT8 PSOs compile dry before seal.
            if (p.joined > fwd.max_joined_slots and d.num_layers >= 2) {
                const max_sl: usize = @min(p.joined / 2, step5_mtp.max_batch_slots);
                const ns3: usize = @min(max_sl, p.joined / @as(usize, @intCast(fwd.verify_rows_max)));
                const n_use3 = if (ns3 >= 2) groupDraftWidth(d.num_layers, p.joined, ns3) else 0;
                if (n_use3 >= 3 and ns3 * 3 > fwd.max_joined_slots) {
                    var widths3: [step5_mtp.max_batch_slots]u16 = @splat(@intCast(n_use3));
                    for (fwd.max_joined_slots + 1..ns3 * 3 + 1) |total_rows| {
                        const deficit = ns3 * 3 - total_rows;
                        var bp = try recordPasses(m, gpa, .{
                            .rows = n_use3,
                            .readout = .all,
                            .keep_hidden = true,
                            .kv = p.kv,
                            .n = @min(1, p.reach -| 1),
                            .phase = .draft,
                            .drafter = d,
                            .groups = widths3[0..ns3],
                            .mtp_pos = mtp_wrap_pos,
                            .mtp_cold_slots = @intCast(deficit / 2),
                            .mtp_half_slots = @intCast(deficit % 2),
                        }, p.reach, .zeros, .spread);
                        passes_ran += bp.traces.len;
                        bp.deinit();
                    }
                }
                const ns2: usize = @min(max_sl, p.joined / 3);
                const n_use2 = if (ns2 >= 2) groupDraftWidth(d.num_layers, p.joined, ns2) else 0;
                if (n_use2 >= 2 and ns2 * 2 > fwd.max_joined_slots) {
                    var widths2: [step5_mtp.max_batch_slots]u16 = @splat(@intCast(n_use2));
                    for (fwd.max_joined_slots + 1..ns2 * 2 + 1) |total_rows| {
                        var bp = try recordPasses(m, gpa, .{
                            .rows = n_use2,
                            .readout = .all,
                            .keep_hidden = true,
                            .kv = p.kv,
                            .n = @min(1, p.reach -| 1),
                            .phase = .draft,
                            .drafter = d,
                            .groups = widths2[0..ns2],
                            .mtp_pos = mtp_wrap_pos,
                            .mtp_cold_slots = @intCast(ns2 * 2 - total_rows),
                        }, p.reach, .zeros, .spread);
                        passes_ran += bp.traces.len;
                        bp.deinit();
                    }
                }
            }
        }
    }
    if (p.joined > 1) {
        const j_depth = @min(1, p.reach -| 1);
        const max_plain: usize = @min(p.joined, fwd.max_joined_slots);
        for (2..max_plain + 1) |jw| {
            for ([_]bool{ false, true }) |nax| {
                if (nax and (jw <= @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) or !exl3.kernels.gemmNaxOn())) continue;
                var jp = try recordPasses(m, gpa, .{
                    .rows = jw,
                    .readout = .all,
                    .keep_hidden = keep_h,
                    .kv = p.kv,
                    .n = j_depth,
                    .phase = .joined,
                    .joined = @intCast(jw),
                    .lm_head_nax = nax,
                }, p.reach, .zeros, .spread);
                passes_ran += jp.traces.len;
                jp.deinit();
            }
        }
        if (p.joined > max_plain) {
            for ([_]bool{ false, true }) |nax| {
                if (nax and !exl3.kernels.gemmNaxOn()) continue;
                var jp = try recordPasses(m, gpa, .{
                    .rows = p.joined,
                    .readout = .all,
                    .keep_hidden = keep_h,
                    .kv = p.kv,
                    .n = j_depth,
                    .phase = .joined,
                    .joined = @intCast(p.joined),
                    .lm_head_nax = nax,
                }, p.reach, .zeros, .spread);
                passes_ran += jp.traces.len;
                jp.deinit();
            }
        }
        if (p.drafter != null and p.joined >= 4) {
            const v_max: usize = @intCast(fwd.verify_rows_max);
            const max_sl: usize = @min(p.joined / 2, step5_mtp.max_batch_slots);
            var g_buf: [fwd.max_joined_slots]u16 = undefined;
            // Cover exact-NAX `4x4=16` boundary plus every `17..=p.joined` grouped verify width (`8x4=32`, `16x2=32`, etc.).
            if (p.joined >= fwd.max_joined_slots) {
                const ns4: usize = @min(max_sl, fwd.max_joined_slots / v_max);
                if (ns4 >= 2) {
                    @memset(g_buf[0..ns4], @intCast(v_max));
                    for ([_]bool{ false, true }) |nax| {
                        if (nax and !exl3.kernels.gemmNaxOn()) continue;
                        var gp = try recordPasses(m, gpa, .{
                            .rows = ns4 * v_max,
                            .readout = .all,
                            .keep_hidden = true,
                            .kv = p.kv,
                            .n = j_depth,
                            .phase = .joined,
                            .groups = g_buf[0..ns4],
                            .lm_head_nax = nax,
                        }, p.reach, .zeros, .spread);
                        passes_ran += gp.traces.len;
                        gp.deinit();
                    }
                }
            }
            if (p.joined > fwd.max_joined_slots) {
                for (fwd.max_joined_slots + 1..p.joined + 1) |total_rows| {
                    const k: usize = @max(2, (total_rows + v_max - 1) / v_max);
                    if (k > max_sl) continue;
                    var rem = total_rows;
                    for (0..k) |i| {
                        const slots_left = k - i;
                        const w_i = @min(v_max, (rem + slots_left - 1) / slots_left);
                        g_buf[i] = @intCast(w_i);
                        rem -= w_i;
                    }
                    for ([_]bool{ false, true }) |nax| {
                        if (nax and !exl3.kernels.gemmNaxOn()) continue;
                        var gp = try recordPasses(m, gpa, .{
                            .rows = total_rows,
                            .readout = .all,
                            .keep_hidden = true,
                            .kv = p.kv,
                            .n = j_depth,
                            .phase = .joined,
                            .groups = g_buf[0..k],
                            .lm_head_nax = nax,
                        }, p.reach, .zeros, .spread);
                        passes_ran += gp.traces.len;
                        gp.deinit();
                    }
                }
                // Also cover `16x2 = 32` grouped verify explicitly (different slot count & per-slot attention width from `8x4`).
                if (max_sl >= 2 and max_sl * 2 == p.joined) {
                    @memset(g_buf[0..max_sl], 2);
                    for ([_]bool{ false, true }) |nax| {
                        if (nax and !exl3.kernels.gemmNaxOn()) continue;
                        var gp = try recordPasses(m, gpa, .{
                            .rows = p.joined,
                            .readout = .all,
                            .keep_hidden = true,
                            .kv = p.kv,
                            .n = j_depth,
                            .phase = .joined,
                            .groups = g_buf[0..max_sl],
                            .lm_head_nax = nax,
                        }, p.reach, .zeros, .spread);
                        passes_ran += gp.traces.len;
                        gp.deinit();
                    }
                }
            }
        }
    }
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[step5-plan] dry warm: {d} pipelines from {d} probes ({d} passes) in {d} ms\n", .{ core.pipelineCount() - made0, specs.len, passes_ran, ms });
    return true;
}

// ── Execution on the Arena ───────────────────────────────────────────────────────────────────────

pub const run = Exec.run;

pub fn runDraftLimit(m: *Model, d: *const Drafter, t1: u32, max_drafts: ?usize) !step5_mtp.Draft {
    const n_draft: usize = @min(max_drafts orelse d.num_layers, d.num_layers);
    if (n_draft == 0) return error.Step5MtpNoLayers;
    const r = m.req();
    const mtp_st = try m.ensureMtpState(r, d.num_layers);
    const p = m.plans orelse return d.draftBlock(m, mtp_st, t1, r.last_hidden, n_draft);
    const kind = plan_host.dispatch.execKindFor(.{
        .rows = 1,
        .max_narrow = 1,
        .kv_matches = std.meta.eql(r.kv, p.kv),
    });
    const at = r.pos;
    var guard = try plan_host.dispatch.enterArena(&p.host, kind, 0);
    defer guard.deinit();
    var drafted = blk: {
        const scope: ?GemmScope = if (kind == .wide) try GemmScope.begin() else null;
        defer if (scope) |sc| sc.end();
        break :blk d.draftBlock(m, mtp_st, t1, r.last_hidden, n_draft);
    } catch |e| {
        guard.deinit();
        if (plan_host.dispatch.logArenaRefusal("[step5-plan]", n_draft, at, p.region_rows)) return error.WideFull;
        return e;
    };
    errdefer drafted.deinit();
    try guard.finish();
    return drafted;
}

fn runDraftBatchSerial(
    m: *Model,
    d: *const Drafter,
    reqs: []const *step5_model.Request,
    t1s: []const u32,
    n_use: usize,
    out_drafts: []step5_mtp.Draft,
) !void {
    return Exec.runDraftBatchSerial(m, d, reqs, t1s, n_use, runDraftLimit, out_drafts);
}

pub fn runDraftBatch(
    m: *Model,
    d: *const Drafter,
    reqs: []const *step5_model.Request,
    t1s: []const u32,
    max_drafts: usize,
    out_drafts: []step5_mtp.Draft,
) !void {
    const n = reqs.len;
    if (n == 0 or n > step5_mtp.max_batch_slots or t1s.len != n or out_drafts.len != n) return error.Step5RowsWidth;
    const n_use = @min(max_drafts, d.num_layers);
    if (n_use == 0) return error.Step5MtpNoLayers;
    if (n == 1 or n * (n_use + 1) > 64) {
        return runDraftBatchSerial(m, d, reqs, t1s, n_use, out_drafts);
    }
    if (m.plans) |p| {
        const kv_ok = blk: {
            for (reqs) |r| if (!std.meta.eql(r.kv, p.kv)) break :blk false;
            break :blk true;
        };
        const max_planned_draft = groupDraftWidth(d.num_layers, p.joined, n);
        if (!kv_ok or p.joined < 4 or n * (n_use + 1) > p.joined or n_use > max_planned_draft) {
            return runDraftBatchSerial(m, d, reqs, t1s, n_use, out_drafts);
        }
    }
    var mtp_states: [step5_mtp.max_batch_slots]*step5_mtp.MtpRequestState = undefined;
    var h_targets: [step5_mtp.max_batch_slots]api.Arr = undefined;
    for (reqs, 0..) |r, i| {
        mtp_states[i] = try m.ensureMtpState(r, d.num_layers);
        h_targets[i] = r.last_hidden orelse (if (mtp_states[i].has_tail[0]) mtp_states[i].tail_h[0] else null) orelse return error.Step5MtpNoHandover;
    }
    const p = m.plans orelse {
        const scope = try GemmScope.begin();
        defer scope.end();
        return d.draftBatch(m, mtp_states[0..n], t1s, h_targets[0..n], n_use, out_drafts);
    };
    const batch_rows = n * (n_use + 1);
    var narrow = try p.host.beginNarrow();
    defer narrow.deinit();
    {
        const scope = try GemmScope.begin();
        defer scope.end();
        d.draftBatch(m, mtp_states[0..n], t1s, h_targets[0..n], n_use, out_drafts) catch |e| {
            narrow.deinit();
            if (plan_host.dispatch.logArenaRefusal("[step5-plan]", batch_rows, reqs[0].pos, p.region_rows)) return error.WideFull;
            return e;
        };
    }
    errdefer for (out_drafts) |*b| b.deinit();
    narrow.finish() catch |e| {
        if (plan_host.dispatch.logArenaRefusal("[step5-plan]", batch_rows, reqs[0].pos, p.region_rows)) return error.WideFull;
        return e;
    };
}

pub fn runSyncCommitted(
    m: *Model,
    d: *const Drafter,
    mtp_st: *step5_mtp.MtpRequestState,
    ids: []const u32,
    h_target: api.Arr,
) !void {
    if (ids.len == 0 or mtp_st.num_layers == 0) return;
    const p = m.plans orelse return mtp_st.syncCommitted(d, m, ids, h_target);
    const kind = plan_host.dispatch.execKindFor(.{
        .rows = ids.len,
        .max_narrow = @intCast(fwd.verify_rows_max),
        .kv_matches = std.meta.eql(mtp_st.kv_cfg, p.kv),
    });
    const at = mtp_st.committed_pos;
    var guard = try plan_host.dispatch.enterArena(&p.host, kind, 0);
    defer guard.deinit();
    {
        const scope: ?GemmScope = if (kind == .wide) try GemmScope.begin() else null;
        defer if (scope) |sc| sc.end();
        mtp_st.syncCommitted(d, m, ids, h_target) catch |e| {
            guard.deinit();
            if (plan_host.dispatch.logArenaRefusal("[step5-plan]", ids.len, at, p.region_rows)) return error.WideFull;
            return e;
        };
    }
    try guard.finish();
}

pub const beginJoined = Exec.beginJoined;
pub const endJoined = Exec.endJoined;

pub fn groupWidthTemplates(drafts: usize, joined: usize, slots: usize, out: *[max_group_templates][joined_rows_max]u16) usize {
    if (drafts == 0 or slots < 2 or slots > joined_rows_max or slots >= joined) return 0;
    const uniform_max = fwd.groupRows(drafts, joined, slots);
    if (uniform_max < 2) return 0;
    const block_max = @min(drafts + 1, @as(usize, @intCast(fwd.verify_rows_max)));
    const max_w = @min(block_max, (joined - slots) + 1);
    if (max_w < 2) return 0;
    var list: group_policy.TemplateList = .{ .dst = out, .slots = slots, .lim = joined, .cap_w = max_w };
    list.addUniform(uniform_max);
    switch (slots) {
        2 => {
            for ([_]u16{ 2, 3, 4 }) |w0| list.add(&.{ w0, 1 });
            list.add(&.{ 4, 2 });
            list.add(&.{ 4, 3 });
            list.add(&.{ 3, 2 });
        },
        3 => {
            for ([_]u16{ 2, 3, 4 }) |w| list.add(&.{ w, w, 1 });
            for ([_]u16{ 2, 3, 4 }) |w| list.add(&.{ w, 1, 1 });
            list.add(&.{ 4, 3, 1 });
            list.add(&.{ 4, 2, 2 });
        },
        4 => {
            for ([_]u16{ 2, 3, 4 }) |w| list.add(&.{ w, w, 1, 1 });
            for ([_]u16{ 4, 3, 2 }) |w| list.add(&.{ w, w, w, 1 });
            for ([_]u16{ 2, 3, 4 }) |w| list.add(&.{ w, 1, 1, 1 });
            list.add(&.{ 4, 4, 2, 2 });
            list.add(&.{ 4, 3, 3, 2 });
        },
        else => {
            for (1..slots) |k| list.addFill(k, 4);
            for (1..slots) |k| list.addFill(k, 3);
            for (1..slots) |k| list.addFill(k, 2);
            list.addTwoTier(&.{
                .{ 4, 4, 3, 1 },
                .{ 4, 3, 3, 2 },
                .{ 4, 4, 2, 2 },
                .{ 4, 3, 1, 1 },
            });
        },
    }
    return list.count;
}

pub fn groupDraftWidth(drafts: usize, joined: usize, slots: usize) usize {
    if (drafts == 0 or slots < 2 or slots > step5_mtp.max_batch_slots or slots >= joined) return 0;
    var templates: [max_group_templates][joined_rows_max]u16 = undefined;
    const n_tpl = groupWidthTemplates(drafts, joined, slots, &templates);
    return group_policy.groupDraftWidthFrom(templates[0..n_tpl], fwd.groupRows(drafts, joined, slots), slots);
}

pub fn joinedGroupProbeSlots(joined: usize, out: *[joined_rows_max]usize) []usize {
    return group_policy.joinedGroupProbeSlots(joined, step5_mtp.max_batch_slots, out);
}

pub const beginJoinedGroups = Exec.beginJoinedGroups;
pub const endJoinedGroups = Exec.endJoinedGroups;

// ── Plan Envelope Caching ────────────────────────────────────────────────────────────────────────

pub const envelope_arch = "step5-v2";

pub const VisionEncodeKey = struct {
    max_patches: u64 = 0,
    vision: step5_config.VisionConfig = .{},
};

pub const EnvelopeKeyInput = struct {
    manifest_key: manifest.Key,
    reach: usize,
    joined: usize,
    kv: KVQuantConfig,
    mtp_layers: ?u8 = null,
    keep_hidden: bool = false,
    serves_requests: bool = true,
    encode: ?VisionEncodeKey = null,
    has_suppress: bool = false,
    alignment: u64 = plan.region.default_alignment,
    guard: u64 = plan.region.test_guard,
    streaming: cooler_pipelines.EnvelopeStreaming = .{},
    /// SSD KV-offload state: an offloaded load plans slab-indirect sparse attention and tail packing kernels, so its
    /// `.plan.bin` / `MTLBinaryArchive` key never collides with an all-RAM run (`EnvelopeKvOffload.off` hashes as before).
    kv_offload: cooler_pipelines.EnvelopeKvOffload = .{},
    embed_gpu: bool = false,
    lm_head_stq: bool = false,
    trunk_stq: bool = false,
    trunk_dec_code: u32 = 0,
    expert_stq: bool = false,
    expert_dec_code: u32 = 0,
    kernels_on: bool = true,
    attn_force_nax: ?bool = null,
    image_id: u32 = 0,
    prefetch_lead_rows: u8 = 0,
    trunk_rates_hash: [16]u8 = @splat('0'),
    expert_rates_hash: [16]u8 = @splat('0'),
};

fn linStqWidth(lin: fwd.Lin) u64 {
    const b = lin.stq orelse return 0;
    const sh = api.getShape(b.w);
    return if (sh.len > 0) @intCast(sh[sh.len - 1]) else 0;
}

pub fn trunkRatesHash(m: *const Model) [16]u8 {
    var d: manifest.Digest = .{};
    d.addInt("embed gpu", if (m.embed_gpu) |g| @as(u64, @intCast(api.getShape(g.bank.w)[3])) else 0);
    d.addInt("embed gather", if (m.embed_gather) |g| g.n else 0);
    d.addInt("lm head", linStqWidth(m.lm_head));
    for (m.layers[0..m.config.num_hidden_layers]) |*l| {
        d.addInt("q", linStqWidth(l.attn.q));
        d.addInt("k", linStqWidth(l.attn.k));
        d.addInt("v", linStqWidth(l.attn.v));
        d.addInt("o", linStqWidth(l.attn.o));
        switch (l.ffn) {
            .dense => |mlp| {
                d.addInt("dg", linStqWidth(mlp.gate));
                d.addInt("du", linStqWidth(mlp.up));
                d.addInt("dd", linStqWidth(mlp.down));
            },
            .moe => |moe| {
                d.addInt("sg", linStqWidth(moe.share.gate));
                d.addInt("su", linStqWidth(moe.share.up));
                d.addInt("sd", linStqWidth(moe.share.down));
            },
        }
    }
    return d.hex();
}

pub const expertRatesHash = Exec.expertRatesHash;

pub fn envelopeKey(in: EnvelopeKeyInput) [32]u8 {
    var norm = in;
    norm.joined = if (in.joined > 1) @min(in.joined, joined_rows_max) else 0;
    var d = cooler_pipelines.beginEnvelopeDigest(envelope_arch, norm.manifest_key, norm.reach, norm.joined, joined_rows_max);
    cooler_pipelines.hashStruct(&d, norm);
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
    joined: usize,
    has_suppress: bool,
) [32]u8 {
    return envelopeKeyForOffload(manifest_key, m, reach, drafter, kv, has_encode, max_patches, joined, has_suppress, .off);
}

/// `envelopeKeyFor` for a load that may offload KV to the SSD: `offload` is `.off` for an all-RAM run (keys unchanged)
/// and `EnvelopeKvOffload.on(page_bytes, policy, slab_count)` for an offloaded one.
pub fn envelopeKeyForOffload(
    manifest_key: manifest.Key,
    m: *const Model,
    reach: usize,
    drafter: ?*const Drafter,
    kv: KVQuantConfig,
    has_encode: bool,
    max_patches: u64,
    joined: usize,
    has_suppress: bool,
    offload: cooler_pipelines.EnvelopeKvOffload,
) [32]u8 {
    return envelopeKey(.{
        .kv_offload = offload,
        .manifest_key = manifest_key,
        .reach = reach,
        .joined = joined,
        .kv = kv,
        .mtp_layers = if (drafter) |d| @intCast(d.num_layers) else null,
        .keep_hidden = m.keep_hidden,
        .serves_requests = m.serves_requests,
        .encode = if (has_encode) .{
            .max_patches = max_patches,
            .vision = m.config.vision_config orelse .{},
        } else null,
        .has_suppress = has_suppress,
        .streaming = cooler_pipelines.EnvelopeStreaming.fromEngine(m.streamed, m.experts),
        .embed_gpu = m.embed_gpu != null,
        .lm_head_stq = m.lm_head.stq != null,
        .trunk_stq = m.quant.trunk != null,
        .trunk_dec_code = cooler_pipelines.stqDecodeCode(m.quant.trunk),
        .expert_stq = m.quant.expert != null,
        .expert_dec_code = cooler_pipelines.stqDecodeCode(m.quant.expert),
        .kernels_on = fwd.kernels_on,
        .attn_force_nax = @import("step5_attn.zig").force_nax,
        .image_id = m.config.image_token_id,
        .prefetch_lead_rows = m.prefetch_lead_rows,
        .trunk_rates_hash = trunkRatesHash(m),
        .expert_rates_hash = expertRatesHash(m),
    });
}

pub fn restoreFromEnvelope(
    m: *Model,
    gpa: std.mem.Allocator,
    reach: usize,
    drafter: ?*const Drafter,
    kv: KVQuantConfig,
    joined: usize,
    masks: @import("step5_sample_plan.zig").Masks,
    env: *const manifest.LoadedPlanEnvelope,
) !?*Plans {
    const t0 = @import("../load_clock.zig").now();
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
    errdefer p.destroy(gpa);
    try cooler_pipelines.restoreWideEntries(gpa, &p.wide_cache, env.wide);

    const min_logits: usize = if (drafter != null) @intCast(fwd.verify_rows_max) else 1;
    m.logits_rows = @intCast(@max(min_logits, @min(p.joined, fwd.max_joined_slots)));
    try m.makeLogitsBlocks();
    try m.makeIdsBlock();
    try @import("step5_sample_plan.zig").initCached(m, p, masks);

    cooler_pipelines.logEnvelopeRestored("[step5-plan]", p.narrow, p.alignment, env.wide.len, t0, "");
    return p;
}

pub fn saveEnvelope(p: *Plans) void {
    cooler_pipelines.saveCachedEnvelope(p.gpa, envelope_arch, p.envelope_key, p.narrow, p.encode, &p.wide_cache, &.{}, &p.envelope_dirty);
}

test "step5 plan: streamedRowsCap requires working-set headroom per row" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1), streamedRowsCap(352, 8, 0, 32));
    try t.expectEqual(@as(usize, 1), streamedRowsCap(352, 8, 53, 32));
    try t.expectEqual(@as(usize, 2), streamedRowsCap(352, 8, 54, 32));
    try t.expectEqual(@as(usize, 2), streamedRowsCap(352, 8, 64, 32));
    try t.expectEqual(@as(usize, 5), streamedRowsCap(352, 8, 128, 32));
    try t.expectEqual(@as(usize, 18), streamedRowsCap(352, 8, 256, 32));
    try t.expectEqual(@as(usize, 32), streamedRowsCap(352, 8, 320, 32));
    try t.expectEqual(@as(usize, 32), streamedRowsCap(352, 8, 512, 32));
    try t.expectEqual(@as(usize, 16), streamedRowsCap(352, 8, 256, 16));
    try t.expectEqual(@as(usize, 8), streamedRowsCap(352, 8, 256, 8));
}

test "step5 plan: joined-groups verify templates and batched draft widths stay bounded for MTP-3" {
    const t = std.testing;
    const drafts: usize = 3;
    var probe_slots_buf: [joined_rows_max]usize = undefined;
    for (4..joined_rows_max + 1) |joined| {
        const valid = joinedGroupProbeSlots(joined, &probe_slots_buf);
        const max_sl: usize = @min(joined / 2, step5_mtp.max_batch_slots);
        try t.expectEqual(max_sl - 1, valid.len);
        for (valid) |sl| {
            var templates: [max_group_templates][joined_rows_max]u16 = undefined;
            const cnt = groupWidthTemplates(drafts, joined, sl, &templates);
            try t.expect(cnt > 0 and cnt < max_group_templates);
            if (joined == 64 and sl == 16) try t.expectEqual(52, cnt);
            const width = groupDraftWidth(drafts, joined, sl);
            try t.expect(width > 0 and width <= drafts);
            for (templates[0..cnt]) |row| {
                var sum: usize = 0;
                for (row[0..sl]) |w| {
                    try t.expect(w >= 1 and w <= 4);
                    sum += w;
                }
                try t.expect(sum <= joined);
            }
        }
    }

    // Explicit 32-row NAX coverage: 4x4=16, 8x4=32 (draft_w=3), 10x3=30 (draft_w=2), 16x2=32 (draft_w=1).
    try t.expectEqual(@as(usize, 3), groupDraftWidth(drafts, 32, 8));
    try t.expectEqual(@as(usize, 2), groupDraftWidth(drafts, 32, 10));
    try t.expectEqual(@as(usize, 1), groupDraftWidth(drafts, 32, 16));
    try t.expectEqual(@as(usize, 0), groupDraftWidth(drafts, 32, 17));
    var tpls: [max_group_templates][joined_rows_max]u16 = undefined;
    const c8 = groupWidthTemplates(drafts, 32, 8, &tpls);
    var has_8x4 = false;
    var has_8_mixed_4 = false;
    for (tpls[0..c8]) |row| {
        if (std.mem.eql(u16, row[0..8], &.{ 4, 4, 4, 4, 4, 4, 4, 4 })) has_8x4 = true;
        if (std.mem.eql(u16, row[0..8], &.{ 4, 4, 4, 4, 4, 4, 1, 1 })) has_8_mixed_4 = true;
    }
    try t.expect(has_8x4);
    try t.expect(has_8_mixed_4);

    const c16 = groupWidthTemplates(drafts, 32, 16, &tpls);
    var has_16x2 = false;
    for (tpls[0..c16]) |row| {
        if (std.mem.eql(u16, row[0..16], &.{ 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 })) has_16x2 = true;
    }
    try t.expect(has_16x2);
}

test "step5 plan: envelopeKey normalizes joined and float zeros and separates optional sub-modes" {
    const t = std.testing;
    const base: EnvelopeKeyInput = .{
        .manifest_key = .{ .scope = @splat('s'), .build = @splat('5') },
        .reach = 4096,
        .joined = 4,
        .kv = KVQuantConfig.engine_default,
        .encode = .{},
    };
    const k0 = envelopeKey(base);
    try t.expectEqualSlices(u8, &k0, &envelopeKey(base));

    // joined <= 1 collapses to 0; joined > joined_rows_max clamps to joined_rows_max.
    var j0 = base;
    j0.joined = 0;
    var j1 = base;
    j1.joined = 1;
    try t.expectEqualSlices(u8, &envelopeKey(j0), &envelopeKey(j1));
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(j0)));

    var jmax = base;
    jmax.joined = joined_rows_max;
    var jover = base;
    jover.joined = joined_rows_max + 9;
    try t.expectEqualSlices(u8, &envelopeKey(jmax), &envelopeKey(jover));

    // Vision float canonicalization (-0.0 == +0.0) and optional quant / encode domain separation.
    var vpos = base;
    vpos.encode.?.vision.layer_norm_eps = 0.0;
    vpos.encode.?.vision.rope_theta = 0.0;
    var vneg = base;
    vneg.encode.?.vision.layer_norm_eps = -0.0;
    vneg.encode.?.vision.rope_theta = -0.0;
    try t.expectEqualSlices(u8, &envelopeKey(vpos), &envelopeKey(vneg));

    var vq_zero = base;
    vq_zero.encode.?.vision.quant = .{ .bits = 0, .group = 0 };
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(vq_zero)));

    var no_enc = base;
    no_enc.encode = null;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(no_enc)));

    // SSD KV-offload: an offloaded plan never restores an all-RAM `.plan.bin` (and vice versa), and its page size,
    // policy and slab count each separate keys; the explicit `off` value keeps every pre-offload key unchanged.
    var off = base;
    off.kv_offload = .off;
    try t.expectEqualSlices(u8, &k0, &envelopeKey(off));
    var on = base;
    on.kv_offload = cooler_pipelines.EnvelopeKvOffload.on(16384, 1, 4096);
    const k_on = envelopeKey(on);
    try t.expect(!std.mem.eql(u8, &k0, &k_on));
    var on_page = on;
    on_page.kv_offload.page_bytes = 32768;
    try t.expect(!std.mem.eql(u8, &k_on, &envelopeKey(on_page)));
    var on_slabs = on;
    on_slabs.kv_offload.slab_count = 8192;
    try t.expect(!std.mem.eql(u8, &k_on, &envelopeKey(on_slabs)));
    var on_policy = on;
    on_policy.kv_offload.policy = 2;
    try t.expect(!std.mem.eql(u8, &k_on, &envelopeKey(on_policy)));
}

test "step5 plan: dry arch warm discovers kernels and joined/grouped pipelines with zero late PSOs under seal" {
    const t = std.testing;
    const Ops = @import("../tensor_ops.zig").Ops;
    const a = t.allocator;
    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const es = api.engine.stream();
    const scope = api.engine.enter(es);
    defer scope.end();

    const H: c_int = 128;
    const I: c_int = 256;
    const V: c_int = 64;
    const HQ: c_int = 4;
    const G: c_int = 2;
    const D: c_int = 192;
    const cfg: step5_config.Config = .{
        .vocab_size = V,
        .hidden_size = H,
        .intermediate_size = I,
        .num_hidden_layers = 1,
        .num_attention_heads = HQ,
        .num_attention_groups = G,
        .head_dim = D,
        .sliding_window = 8,
        .max_position_embeddings = 64,
        .use_head_wise_attn_gate = true,
        .use_moe = false,
    };

    var wops: Ops = .{ .s = es };
    defer wops.deinit();
    const embed_w = try wops.zeros(&.{ V, H }, .bfloat16);
    const norm_w = try wops.zeros(&.{H}, .bfloat16);
    const head_w = try wops.zeros(&.{ V, H }, .bfloat16);
    const q_w = try wops.zeros(&.{ HQ * D, H }, .bfloat16);
    const k_w = try wops.zeros(&.{ G * D, H }, .bfloat16);
    const v_w = try wops.zeros(&.{ G * D, H }, .bfloat16);
    const o_w = try wops.zeros(&.{ H, HQ * D }, .bfloat16);
    const g_w = try wops.zeros(&.{ HQ, H }, .bfloat16);
    const qk_norm = try wops.zeros(&.{D}, .float32);
    const inv_freq = try wops.zeros(&.{D / 2}, .float32);
    const mlp_g = try wops.zeros(&.{ I, H }, .bfloat16);
    const mlp_u = try wops.zeros(&.{ I, H }, .bfloat16);
    const mlp_d = try wops.zeros(&.{ H, I }, .bfloat16);
    try api.evalAll(&.{ embed_w, norm_w, head_w, q_w, k_w, v_w, o_w, g_w, qk_norm, inv_freq, mlp_g, mlp_u, mlp_d });

    var m: Model = .{
        .gpa = a,
        .config = cfg,
        .s = es,
        .embed = embed_w,
        .final_norm = norm_w,
        .lm_head = fwd.Lin.dense(head_w),
    };
    m.own.initServedInPlace(a, cfg, .dense);
    defer m.own.deinit();
    defer m.freeLogitsBlocks();
    defer if (m.ids_fixed) |idb| {
        api.free(idb);
        m.ids_fixed = null;
    };
    m.layers[0] = .{
        .idx = 0,
        .input_norm = norm_w,
        .post_norm = norm_w,
        .attn = .{
            .q = fwd.Lin.dense(q_w),
            .k = fwd.Lin.dense(k_w),
            .v = fwd.Lin.dense(v_w),
            .o = fwd.Lin.dense(o_w),
            .g = fwd.Lin.dense(g_w),
            .q_norm = qk_norm,
            .k_norm = qk_norm,
        },
        .attn_inv_freq = inv_freq,
        .ffn = .{ .dense = .{
            .gate = fwd.Lin.dense(mlp_g),
            .up = fwd.Lin.dense(mlp_u),
            .down = fwd.Lin.dense(mlp_d),
        } },
    };

    try t.expect(!m.canDryWarm());
    const p = try record(&m, a, 32, null, .dense, null, 4);
    defer {
        m.plans = null;
        m.recorded = null;
        p.destroy(a);
    }
    m.recorded = p;

    const was_sealed = core.testPtrs().sealed.*;
    core.testPtrs().sealed.* = false;
    defer core.testPtrs().sealed.* = was_sealed;
    try t.expect(m.canDryWarm());

    const dry_before = core.testPtrs().dry_makes.*;
    try m.warmAll(4, .dense, null);
    try m.warmJoinedGroups(4, .dense, null);
    try t.expectEqual(dry_before, core.testPtrs().dry_makes.*);
    try t.expectEqual(plan.Mode.off, plan.current().mode);
    try t.expect(m.last_moe_acc == null);
    try t.expect(try makeWarmPipelines(&m, a, 16, 8));
    try t.expectEqual(dry_before, core.testPtrs().dry_makes.*);

    // Seal engine and verify real GPU arch-warm/joined/grouped ticks compile zero late Metal PSOs.
    core.testPtrs().sealed.* = true;
    try t.expect(!m.canDryWarm());
    const late0 = core.testPtrs().pipelines_late.*;
    try m.warmKernels();
    try m.warmJoined(4, .dense);
    try m.warmJoinedGroups(4, .dense, null);
    try t.expectEqual(late0, core.testPtrs().pipelines_late.*);
}
