//! Step-5 on the static bill (D97 Everywhere): dry-probes worst-case narrow (decode, verify, replay,
//! MTP-3 draft/sync, joined, grouped verify, samples) and wide (prefill chunk + image encode) envelopes
//! via `plan.region.needWithGuard` to size one shared Metal arena `[host ring x 2 | scratch]`, supports
//! envelope caching (`loadPlanEnvelope` / `saveEnvelope`), and discovers all served Metal pipelines dry
//! (`makeWarmPipelines`) before seal.
const std = @import("std");
const mlx = @import("../mlx.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const log = @import("../log.zig");
const manifest = @import("../pipeline_manifest.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
const KVQuantConfig = @import("../kv_quant.zig").KVQuantConfig;
const exl3 = @import("sushi_exl3");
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
pub const max_group_templates: usize = 48;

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
/// delegates to shared `arch/sched.streamedRowsCap`.
pub fn streamedRowsCap(experts: usize, top_k: usize, slots: usize, hw_max: usize) usize {
    return @import("../arch/sched.zig").streamedRowsCap(experts, top_k, slots, hw_max);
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
pub const ArenaHost = plan.arena_host.ArenaHost;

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
pub const Ids = enum { zeros, spread };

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
    if (probe.phase == .draft) {
        return if (probe.groups.len > 0)
            recordDraftBatch(m, gpa, probe, reach, fill, ids_kind, driver)
        else
            recordDraft(m, gpa, probe, reach, fill, ids_kind, driver);
    }
    if (probe.phase == .sync_mtp) return recordSyncMtp(m, gpa, probe, reach, fill, ids_kind, driver);
    if (probe.phase == .joined) {
        return if (probe.groups.len > 0)
            recordJoinedGroups(m, gpa, probe, reach, fill, ids_kind, driver)
        else
            recordJoined(m, gpa, probe, reach, fill, ids_kind, driver);
    }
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
    var img_rows_arr: ?mlx.mlx_array = null;
    defer if (img_rows_arr) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const splice_count: usize = if (m.config.vision_config != null and probe.image_rows > 0) @min(@as(usize, probe.image_rows), probe.rows) else 0;
    {
        var rec = plan.Recorder.begin(gpa);
        defer rec.deinit();
        var state_driver: plan.Driver = .{ .gpa = gpa };
        defer state_driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
        defer core.endRecording() catch {};
        try m.dryState(probe.n, reach);
        if (held[0] != null) try m.makeLogitsBlocks();
        if (splice_count > 0) {
            var z = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(z);
            const sh = [_]c_int{ 1, @intCast(splice_count + 1), @intCast(m.config.hidden_size) };
            try mlx.check(mlx.mlx_zeros(&z, &sh, 3, .bfloat16, m.s));
            img_rows_arr = z;
        }
    }
    const ids = try gpa.alloc(u32, probe.rows);
    defer gpa.free(ids);
    spreadIds(&m.config, ids, ids_kind);
    if (splice_count > 0) {
        @memset(ids[0..splice_count], m.config.image_token_id);
    }
    const vision: ?Model.VisionRows = if (img_rows_arr) |a| .{ .rows = a, .offset = 1 } else null;
    const wide_ok = probe.phase == .wide or probe.rows > @as(usize, @intCast(fwd.verify_rows_max)) or splice_count > 0;
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        const scope = if (wide_ok) try GemmScope.begin() else null;
        defer if (scope) |sc| sc.end();
        const lg = try m.forwardServed(ids, vision, probe.readout);
        if (probe.readout != .none) _ = mlx.mlx_array_free(lg);
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[step5-plan] an ask of {d} B outlives a forward of {d} rows at {d} (ordinal {d})\n", .{ rec.asks.items[at].bytes, probe.rows, probe.n, at });
        }
        return e;
    };
}

fn recordJoined(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver) !plan_trace.Trace {
    const max_rows = joined_rows_max;
    const n = if (probe.joined > 0) @as(usize, probe.joined) else probe.rows;
    if (n == 0 or n > max_rows) return error.Step5RowsWidth;
    const own = m.lendOwn();
    defer own.end();
    const keep_was = m.keep_hidden;
    defer m.keep_hidden = keep_was;
    m.keep_hidden = probe.keep_hidden;
    const reqs = try gpa.alloc(step5_model.Request, n);
    defer gpa.free(reqs);
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    var segs: [max_rows]Model.Seg = undefined;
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
            reqs[i] = step5_model.Request.initServed(gpa, m.config, probe.kv);
            made = i + 1;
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
        const joined = try m.extendRows(segs[0..n]);
        _ = mlx.mlx_array_free(joined);
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[step5-plan] an ask of {d} B outlives a joined tick of {d} rows at {d} (ordinal {d})\n", .{ rec.asks.items[at].bytes, n, probe.n, at });
        }
        return e;
    };
}

fn recordJoinedGroups(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver) !plan_trace.Trace {
    const max_slots = fwd.max_joined_slots;
    const max_w_slot: usize = @intCast(fwd.verify_rows_max);
    const n = probe.groups.len;
    if (n == 0 or n > max_slots) return error.Step5RowsWidth;
    var total_w: usize = 0;
    var any_multi = false;
    for (probe.groups) |w| {
        if (w == 0 or w > max_w_slot) return error.Step5RowsWidth;
        if (w > 1) any_multi = true;
        total_w += w;
    }
    if (total_w > joined_rows_max) return error.Step5RowsWidth;
    const own = m.lendOwn();
    defer own.end();
    const keep_was = m.keep_hidden;
    defer m.keep_hidden = keep_was;
    m.keep_hidden = probe.keep_hidden or any_multi;
    const held = m.logits_fixed;
    const turn = m.logits_turn;
    m.logits_fixed = .{ null, null };
    defer {
        m.freeLogitsBlocks();
        m.logits_fixed = held;
        m.logits_turn = turn;
    }
    const reqs = try gpa.alloc(step5_model.Request, n);
    defer gpa.free(reqs);
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    var ids: [max_slots][max_w_slot]u32 = undefined;
    var groups: [max_slots]Model.Group = undefined;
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
            reqs[i] = step5_model.Request.initServed(gpa, m.config, probe.kv);
            made = i + 1;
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
        const joined = try m.extendGroups(groups[0..n]);
        var start: usize = 0;
        for (groups[0..n], 0..) |g, i| {
            const w_i: usize = probe.groups[i];
            const cap_rows = @max(m.requestLogitsRows(), @as(c_int, @intCast(w_i)));
            const v = try step5_model.writeGroupBlock(g.request, joined, @intCast(start), @intCast(start + w_i), cap_rows, m.s);
            _ = mlx.mlx_array_free(v);
            start += w_i;
        }
        _ = mlx.mlx_array_free(joined);
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[step5-plan] an ask of {d} B outlives a joined groups tick of {d} rows at {d} (ordinal {d})\n", .{ rec.asks.items[at].bytes, probe.rows, probe.n, at });
        }
        return e;
    };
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
    var h_target = mlx.mlx_array_new();
    defer if (h_target.ctx != null) {
        _ = mlx.mlx_array_free(h_target);
    };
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
        const hsh = [_]c_int{ @intCast(probe.rows), @intCast(m.config.hidden_size) };
        try mlx.check(mlx.mlx_zeros(&h_target, &hsh, 2, .float32, m.s));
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
        var h_targets: [step5_mtp.max_batch_slots]mlx.mlx_array = undefined;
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
    ) catch |e| {
        if (e == error.ProbeDataSteers) {
            switch (mm) {
                .pass_count => |pc| log.err("[step5-plan] a forward of {d} rows at {d} records {d} passes over one input and {d} over another\n", .{ probe.rows, probe.n, pc.first, pc.second }),
                .trace => |tr| log.err("[step5-plan] a forward of {d} rows at {d} records two shapes over two inputs (pass {d}, {t} at {d}: {d} B against {d} B)\n", .{ probe.rows, probe.n, tr.pass, tr.diff.what, tr.diff.at, tr.first_bytes, tr.second_bytes }),
            }
            return error.Step5PlanDataSteers;
        }
        return e;
    };
}

fn spreadIds(c: *const step5_config.Config, ids: []u32, kind: Ids) void {
    switch (kind) {
        .zeros => @memset(ids, 0),
        .spread => for (ids, 0..) |*id, i| {
            var v: u32 = @intCast((i * 7919 + 3) % c.vocab_size);
            if (c.image_token_id != 0 and v == c.image_token_id) v = (v + 1) % c.vocab_size;
            id.* = v;
        },
    }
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
            for ([_]usize{ 2, verify_max }) |vr| {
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
                if (vr == verify_max) break;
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
            }
        }
    }

    // 3. Joined decode and joined-groups verify envelopes.
    if (p.joined > 1) {
        const j_depths = [_]usize{ deep_close_clamped, deep };
        const max_plain: usize = @min(p.joined, fwd.max_joined_slots);
        const plain_widths = [_]usize{ max_plain, p.joined };
        const n_plain: usize = if (p.joined > max_plain) 2 else 1;
        for (plain_widths[0..n_plain]) |jw| {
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
                    var best_sum: usize = 0;
                    var best_ti: usize = 0;
                    var widest_w: u16 = 0;
                    var widest_sum: usize = 0;
                    var widest_ti: usize = 0;
                    for (0..n_tpl) |ti| {
                        var sum: usize = 0;
                        for (templates[ti][0..slots]) |tw| sum += tw;
                        if (sum > best_sum or (sum == best_sum and templates[ti][0] > templates[best_ti][0])) {
                            best_sum = sum;
                            best_ti = ti;
                        }
                        if (templates[ti][0] > widest_w or (templates[ti][0] == widest_w and sum > widest_sum)) {
                            widest_w = templates[ti][0];
                            widest_sum = sum;
                            widest_ti = ti;
                        }
                    }
                    const probe_tis = [_]usize{ best_ti, widest_ti };
                    const probe_sums = [_]usize{ best_sum, widest_sum };
                    const n_probes: usize = if (templates[widest_ti][0] > templates[best_ti][0]) 2 else 1;
                    for (probe_tis[0..n_probes], probe_sums[0..n_probes]) |ti, sum_ti| {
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
    const widths = [_]usize{ rows, span, rows -| 1 };
    const n_widths: usize = if (rows > 1 and rows - 1 > span) 3 else if (span != rows and span > 0) 2 else 1;
    var most: plan.region.Need = .{};
    const rsize: usize = if (m.config.sparse_config.enabled) m.config.sparse_config.region_block_size else 8;
    for (widths[0..n_widths]) |r| {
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

pub fn makeArena(m: *Model, p: *Plans, wide_rows: usize) !void {
    const wide_need: plan.region.Need = if (wide_rows > 0) try regionAt(m, p, wide_rows) else .{};
    p.region = wide_need;
    p.region_rows = wide_rows;
    try p.host.mount(p.narrow, wide_need.max(p.encode), p.alignment, p.guard, null, .within_wide);
    const layout = p.layoutWith(wide_need);
    log.info("[step5-plan] arena ready: wide scratch {d} KB, host ring {d} KB x {d}; own narrow {d} KB (wide chunk {d})\n", .{
        layout.g >> 10, layout.h >> 10, layout.replicas, p.host.narrowBytes() >> 10, wide_rows,
    });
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
    if (spec.rows == 0 or spec.rows > reach or spec.n + spec.rows > reach) return;
    if (spec.readout == .all and spec.rows > @as(usize, @intCast(fwd.verify_rows_max))) return;
    for (list.items) |existing| if (std.meta.eql(existing, spec)) return;
    try list.append(gpa, spec);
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

    // 4. Wide prefill widths (unaligned tails, DECODED_MIN_ROWS, beside, chunk).
    const decoded_min: usize = @intCast(exl3.trunk_gemm.DECODED_MIN_ROWS);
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
    log.info("[step5-plan] dry warm: {d} pipelines from {d} probes ({d} passes) in {d} ms\n", .{ core.pipelines - made0, specs.len, passes_ran, ms });
    return true;
}

// ── Execution on the Arena ───────────────────────────────────────────────────────────────────────

fn isNarrowForward(m: *const Model, p: *const Plans, ids: []const u32, vision: ?Model.VisionRows, req_: *const step5_model.Request) bool {
    if (m.splicesImage(ids, vision) or !std.meta.eql(req_.kv, p.kv)) return false;
    const verify_max: usize = if (p.drafter != null) @intCast(fwd.verify_rows_max) else 1;
    return ids.len >= 1 and ids.len <= verify_max;
}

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
            log.err("[step5-plan] a forward of {d} rows at {d} asked {d} KB of the region's {s}, past the {d} KB the load holds (measured at {d}-row chunks)\n", .{
                ids.len, at, r.asked >> 10, if (r.host) "host ring" else "scratch", r.room >> 10, p.region_rows,
            });
            return error.WideFull;
        }
        return e;
    };
    errdefer _ = mlx.mlx_array_free(logits);
    try wide_guard.finish();
    return logits;
}

pub fn runDraftLimit(m: *Model, d: *const Drafter, t1: u32, max_drafts: ?usize) !step5_mtp.Draft {
    const n_draft: usize = @min(max_drafts orelse d.num_layers, d.num_layers);
    if (n_draft == 0) return error.Step5MtpNoLayers;
    const r = m.req();
    const mtp_st = try m.ensureMtpState(r, d.num_layers);
    const p = m.plans orelse return d.draftBlock(m, mtp_st, t1, r.last_hidden, n_draft);
    if (!std.meta.eql(r.kv, p.kv)) return d.draftBlock(m, mtp_st, t1, r.last_hidden, n_draft);
    var narrow = try p.host.beginNarrow();
    defer narrow.deinit();
    var drafted = try d.draftBlock(m, mtp_st, t1, r.last_hidden, n_draft);
    errdefer drafted.deinit();
    try narrow.finish();
    return drafted;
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
    var mtp_states: [step5_mtp.max_batch_slots]*step5_mtp.MtpRequestState = undefined;
    var h_targets: [step5_mtp.max_batch_slots]mlx.mlx_array = undefined;
    for (reqs, 0..) |r, i| {
        mtp_states[i] = try m.ensureMtpState(r, d.num_layers);
        h_targets[i] = r.last_hidden orelse (if (mtp_states[i].has_tail[0]) mtp_states[i].tail_h[0] else null) orelse return error.Step5MtpNoHandover;
    }
    const p = m.plans orelse {
        const scope = try GemmScope.begin();
        defer scope.end();
        return d.draftBatch(m, mtp_states[0..n], t1s, h_targets[0..n], n_use, out_drafts);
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
        try d.draftBatch(m, mtp_states[0..n], t1s, h_targets[0..n], n_use, out_drafts);
    }
    errdefer for (out_drafts) |*b| b.deinit();
    try narrow.finish();
}

pub fn runSyncCommitted(
    m: *Model,
    d: *const Drafter,
    mtp_st: *step5_mtp.MtpRequestState,
    ids: []const u32,
    h_target: mlx.mlx_array,
) !void {
    if (ids.len == 0 or mtp_st.num_layers == 0) return;
    const p = m.plans orelse return mtp_st.syncCommitted(d, m, ids, h_target);
    if (!std.meta.eql(mtp_st.kv_cfg, p.kv) or ids.len > @as(usize, @intCast(fwd.verify_rows_max))) {
        return mtp_st.syncCommitted(d, m, ids, h_target);
    }
    var narrow = try p.host.beginNarrow();
    defer narrow.deinit();
    try mtp_st.syncCommitted(d, m, ids, h_target);
    try narrow.finish();
}

pub fn beginJoined(m: *Model, segs: []const Model.Seg) !ArenaHost.NarrowGuard {
    const p = m.plans orelse return error.Step5ModelMissing;
    for (segs) |sg| if (!std.meta.eql(sg.request.kv, p.kv)) {
        log.err("[step5-plan] a joined tick's request holds a kv the load's plans do not\n", .{});
        return error.Step5JoinedKvUnplanned;
    };
    if (segs.len > p.joined) {
        log.err("[step5-plan] a joined tick of {d} rows: the load plans joined ticks up to {d}\n", .{ segs.len, p.joined });
        return error.Step5RowsWidth;
    }
    for (segs) |sg| if (sg.request.needsReserve(sg.request.pos + 1)) {
        const lent = m.lend(sg.request);
        defer lent.end();
        try m.reserveFor(@max(sg.request.reach, sg.request.pos + 1));
    };
    if (m.logits_fixed[0] != null) for (segs) |sg| try m.makeRequestLogits(sg.request);
    return p.host.beginNarrow();
}

pub fn endJoined(guard: *ArenaHost.NarrowGuard, segs: []const Model.Seg) !void {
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
            for ([_]u16{ 2, 3, 4 }) |w0| Helper.add(out, &count, 2, joined, max_w, &.{ w0, 1 });
            Helper.add(out, &count, 2, joined, max_w, &.{ 4, 2 });
            Helper.add(out, &count, 2, joined, max_w, &.{ 4, 3 });
            Helper.add(out, &count, 2, joined, max_w, &.{ 3, 2 });
        },
        3 => {
            for ([_]u16{ 2, 3, 4 }) |w| Helper.add(out, &count, 3, joined, max_w, &.{ w, w, 1 });
            for ([_]u16{ 2, 3, 4 }) |w| Helper.add(out, &count, 3, joined, max_w, &.{ w, 1, 1 });
            Helper.add(out, &count, 3, joined, max_w, &.{ 4, 3, 1 });
            Helper.add(out, &count, 3, joined, max_w, &.{ 4, 2, 2 });
        },
        4 => {
            for ([_]u16{ 2, 3, 4 }) |w| Helper.add(out, &count, 4, joined, max_w, &.{ w, w, 1, 1 });
            for ([_]u16{ 4, 3, 2 }) |w| Helper.add(out, &count, 4, joined, max_w, &.{ w, w, w, 1 });
            for ([_]u16{ 2, 3, 4 }) |w| Helper.add(out, &count, 4, joined, max_w, &.{ w, 1, 1, 1 });
            Helper.add(out, &count, 4, joined, max_w, &.{ 4, 4, 2, 2 });
            Helper.add(out, &count, 4, joined, max_w, &.{ 4, 3, 3, 2 });
        },
        else => {
            for (1..slots) |k| Helper.addFill(out, &count, slots, joined, max_w, k, 4);
            for (1..slots) |k| Helper.addFill(out, &count, slots, joined, max_w, k, 3);
            for (1..slots) |k| Helper.addFill(out, &count, slots, joined, max_w, k, 2);
            const two_tier = [_][4]u16{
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
    if (drafts == 0 or slots < 2 or slots > step5_mtp.max_batch_slots or slots >= joined) return 0;
    var templates: [max_group_templates][joined_rows_max]u16 = undefined;
    const n_tpl = groupWidthTemplates(drafts, joined, slots, &templates);
    var max_w: usize = 0;
    for (templates[0..n_tpl]) |tpl| {
        if (tpl[0] > max_w) max_w = tpl[0];
    }
    if (n_tpl == 0 or max_w < 2) return 0;
    const share = fwd.groupRows(drafts, joined, slots) -| 1;
    const by_batch = (64 / slots) -| 1;
    return @min(share, @min(max_w -| 1, by_batch));
}

pub fn joinedGroupProbeSlots(joined: usize, out: *[joined_rows_max]usize) []usize {
    if (joined < 4) return out[0..0];
    const max_sl: usize = @min(joined / 2, step5_mtp.max_batch_slots);
    var n: usize = 0;
    for (2..max_sl + 1) |sl| {
        out[n] = sl;
        n += 1;
    }
    return out[0..n];
}

pub fn beginJoinedGroups(m: *Model, groups: []const Model.Group) !ArenaHost.NarrowGuard {
    const p = m.plans orelse return error.Step5ModelMissing;
    var total_rows: usize = 0;
    for (groups) |g| {
        if (!std.meta.eql(g.request.kv, p.kv)) {
            log.err("[step5-plan] a joined group tick's request holds a kv the load's plans do not\n", .{});
            return error.Step5JoinedKvUnplanned;
        }
        total_rows += g.ids.len;
    }
    if (total_rows > p.joined) {
        log.err("[step5-plan] a joined group tick of {d} rows: the load plans joined ticks up to {d}\n", .{ total_rows, p.joined });
        return error.Step5RowsWidth;
    }
    for (groups) |g| if (g.request.needsReserve(g.request.pos + g.ids.len)) {
        const lent = m.lend(g.request);
        defer lent.end();
        try m.reserveFor(@max(g.request.reach, g.request.pos + g.ids.len));
    };
    if (m.logits_fixed[0] != null) for (groups) |g| try m.makeRequestLogits(g.request);
    return p.host.beginNarrow();
}

pub fn endJoinedGroups(guard: *ArenaHost.NarrowGuard, groups: []const Model.Group) !void {
    guard.finish() catch |e| {
        for (groups) |g| g.request.reset();
        return e;
    };
}

// ── Plan Envelope Caching ────────────────────────────────────────────────────────────────────────

pub const envelope_arch = "step5";

pub const EnvelopeKeyInput = struct {
    manifest_key: manifest.Key,
    reach: usize,
    joined: usize,
    kv: KVQuantConfig,
    has_drafter: bool = false,
    mtp_layers: u8 = 0,
    keep_hidden: bool = false,
    serves_requests: bool = true,
    has_encode: bool = false,
    max_patches: u64 = 0,
    vision: step5_config.VisionConfig = .{},
    has_suppress: bool = false,
    alignment: u64 = plan.region.default_alignment,
    guard: u64 = plan.region.test_guard,
    streamed: bool = false,
    resident: bool = true,
    slots_per_layer: u16 = 0,
    drop_n: u16 = 0,
    embed_gpu: bool = false,
    lm_head_stq: bool = false,
    trunk_stq: bool = false,
    trunk_dec_code: u32 = 0,
    expert_stq: bool = false,
    expert_dec_code: u32 = 0,
    kernels_on: bool = true,
    attn_force_nax: u8 = 0,
    image_id: u32 = 0,
    prefetch_lead_rows: u8 = 0,
    trunk_rates_hash: [16]u8 = @splat('0'),
    expert_rates_hash: [16]u8 = @splat('0'),
};

fn stqDecodeCode(dec: ?exl3.format.Decode) u32 {
    const v = dec orelse return 0;
    const cb: u32 = @intFromEnum(v.codebook);
    const win: u32 = @intFromEnum(v.window);
    const tbl: u32 = if (v.table) |t| @as(u32, t) + 1 else 0;
    return 1 | (cb << 1) | (win << 9) | (tbl << 17);
}

fn linStqWidth(lin: fwd.Lin) u64 {
    const b = lin.stq orelse return 0;
    const sh = mlx.getShape(b.w);
    return if (sh.len > 0) @intCast(sh[sh.len - 1]) else 0;
}

pub fn trunkRatesHash(m: *const Model) [16]u8 {
    var d: manifest.Digest = .{};
    d.addInt("embed gpu", if (m.embed_gpu) |g| @as(u64, @intCast(mlx.getShape(g.bank.w)[3])) else 0);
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

pub fn expertRatesHash(m: *const Model) [16]u8 {
    var d: manifest.Digest = .{};
    if (m.experts) |eng| {
        d.addInt("exl3 n", eng.geometry.exl3_n);
        const mask = eng.geometry.exl3_rates orelse 0;
        d.addInt("exl3 rates lo", @truncate(mask));
        d.addInt("exl3 rates hi", @truncate(mask >> 64));
        for (0..m.config.num_hidden_layers) |l| {
            if (!m.config.isMoeLayer(l)) continue;
            const pools = eng.layerPools(@intCast(l));
            d.addInt("groups", pools.groupCount());
            for (0..pools.groupCount()) |g| {
                d.addInt("slots", pools.slotsOf(g));
                d.addInt("kept", pools.keptOf(g));
            }
        }
    } else {
        for (0..m.config.num_hidden_layers) |l| {
            if (m.stq_experts[l]) |rb| {
                d.addInt("rb groups", rb.count);
                for (0..rb.count) |g| {
                    d.addInt("rg0", rb.rates[g][0]);
                    d.addInt("rg1", rb.rates[g][1]);
                    d.addInt("rg2", rb.rates[g][2]);
                }
            }
        }
    }
    return d.hex();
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
    d.addInt("has drafter", @intFromBool(in.has_drafter));
    d.addInt("mtp layers", in.mtp_layers);
    d.addInt("keep hidden", @intFromBool(in.keep_hidden));
    d.addInt("serves requests", @intFromBool(in.serves_requests));
    d.addInt("has encode", @intFromBool(in.has_encode));
    d.addInt("max patches", in.max_patches);
    d.addInt("vision layers", in.vision.layers);
    d.addInt("vision width", in.vision.width);
    d.addInt("vision heads", in.vision.heads);
    d.addInt("vision patch", in.vision.patch_size);
    d.addInt("vision image_size", in.vision.image_size);
    d.addInt("vision out", in.vision.out_hidden);
    d.addInt("vision mlp_inter", in.vision.mlp_inter);
    d.addInt("vision quant bits", if (in.vision.quant) |q| q.bits else 0);
    d.addInt("vision quant group", if (in.vision.quant) |q| q.group else 0);
    d.addInt("has suppress", @intFromBool(in.has_suppress));
    d.addInt("alignment", in.alignment);
    d.addInt("guard", in.guard);
    d.addInt("streamed", @intFromBool(in.streamed));
    d.addInt("resident", @intFromBool(in.resident));
    d.addInt("slots per layer", in.slots_per_layer);
    d.addInt("drop n", in.drop_n);
    d.addInt("embed gpu", @intFromBool(in.embed_gpu));
    d.addInt("lm head stq", @intFromBool(in.lm_head_stq));
    d.addInt("trunk stq", @intFromBool(in.trunk_stq));
    d.addInt("trunk dec", in.trunk_dec_code);
    d.addInt("expert stq", @intFromBool(in.expert_stq));
    d.addInt("expert dec", in.expert_dec_code);
    d.addInt("kernels on", @intFromBool(in.kernels_on));
    d.addInt("attn force nax", in.attn_force_nax);
    d.addInt("image id", in.image_id);
    d.addInt("prefetch lead", in.prefetch_lead_rows);
    d.add("trunk rates", &in.trunk_rates_hash);
    d.add("expert rates", &in.expert_rates_hash);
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
    const fnax: u8 = if (@import("step5_attn.zig").force_nax) |b| (if (b) 2 else 1) else 0;
    return envelopeKey(.{
        .manifest_key = manifest_key,
        .reach = reach,
        .joined = joined,
        .kv = kv,
        .has_drafter = drafter != null,
        .mtp_layers = if (drafter) |d| @intCast(d.num_layers) else 0,
        .keep_hidden = m.keep_hidden,
        .serves_requests = m.serves_requests,
        .has_encode = has_encode,
        .max_patches = max_patches,
        .vision = if (has_encode) (m.config.vision_config orelse .{}) else .{},
        .has_suppress = has_suppress,
        .streamed = m.streamed,
        .resident = if (m.experts) |e| e.plan.resident else true,
        .slots_per_layer = if (m.experts) |e| e.plan.slots_per_layer else 0,
        .drop_n = if (m.experts) |e| e.geometry.drop_n else 0,
        .embed_gpu = m.embed_gpu != null,
        .lm_head_stq = m.lm_head.stq != null,
        .trunk_stq = m.quant.trunk != null,
        .trunk_dec_code = stqDecodeCode(m.quant.trunk),
        .expert_stq = m.quant.expert != null,
        .expert_dec_code = stqDecodeCode(m.quant.expert),
        .kernels_on = fwd.kernels_on,
        .attn_force_nax = fnax,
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

    const narrow_layout = plan.region.withNarrowHeadroom(p.narrow, p.alignment);
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[step5-plan] loaded cached envelope ({d} KB scratch, {d} KB host ring, {d} wide widths) in {d} ms\n", .{
        narrow_layout.scratch >> 10, narrow_layout.host >> 10, env.wide.len, ms,
    });
    return p;
}

pub fn saveEnvelope(p: *Plans) void {
    const key = p.envelope_key orelse return;
    const wide_entries = cooler_pipelines.collectWideEntries(p.gpa, &p.wide_cache) catch return;
    defer p.gpa.free(wide_entries);
    cooler_pipelines.savePlanEnvelope(p.gpa, .{
        .arch = envelope_arch,
        .key = key,
        .narrow = .{ .scratch = p.narrow.scratch, .host = p.narrow.host },
        .encode = .{ .scratch = p.encode.scratch, .host = p.encode.host },
        .wide = wide_entries,
        .extra = &.{},
    });
    p.envelope_dirty = false;
}

test "step5 plan: streamedRowsCap requires at least 2 * top_k slots per layer" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1), streamedRowsCap(352, 8, 0, 32));
    try t.expectEqual(@as(usize, 1), streamedRowsCap(352, 8, 15, 32));
    try t.expectEqual(@as(usize, 2), streamedRowsCap(352, 8, 16, 32));
    try t.expectEqual(@as(usize, 8), streamedRowsCap(352, 8, 64, 32));
    try t.expectEqual(@as(usize, 16), streamedRowsCap(352, 8, 128, 32));
    try t.expectEqual(@as(usize, 32), streamedRowsCap(352, 8, 256, 32));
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
            try t.expect(groupDraftWidth(drafts, joined, sl) > 0);
            try t.expect(groupDraftWidth(drafts, joined, sl) <= drafts);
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
