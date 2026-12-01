//! Step-5-Preview on the static bill (D97 Everywhere): dry-probes worst-case narrow (decode + joined + sample)
//! and wide (prefill chunk + image encode) envelopes via `plan.region.needWithGuard` to size one shared Metal
//! arena `[host ring x 2 | scratch]`, supports envelope caching (`loadPlanEnvelope` / `saveEnvelope`), and
//! discovers all served Metal pipelines dry (`makeWarmPipelines`) before seal.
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
const step5_vision = @import("step5_vision.zig");
const fwd = @import("step5_forward.zig");
const Model = step5_model.Model;
const Readout = Model.Readout;

const joined_rows_max: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);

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
    image_rows: u32 = 0,
    joined: u8 = 0,
    lm_head_nax: bool = false,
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
    if (probe.phase == .joined) return recordJoined(m, gpa, probe, reach, fill, ids_kind, driver);
    const own = m.lendOwn();
    defer own.end();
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
    const wide_ok = probe.phase == .wide or probe.rows > 1 or splice_count > 0;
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
    var reqs: [max_rows]step5_model.Request = undefined;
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
            try m.dryState(probe.n, reach);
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

/// Sizes Step-5's D97 narrow arena envelopes from worst-case dry probes.
pub fn record(m: *Model, gpa: std.mem.Allocator, reach: usize, kv: KVQuantConfig, encode: ?Encode, joined: usize) !*Plans {
    const t0 = @import("../load_clock.zig").now();
    try m.probeWide();
    const p = try gpa.create(Plans);
    p.* = .{
        .gpa = gpa,
        .reach = reach,
        .joined = if (joined > 1) @min(joined, joined_rows_max) else 0,
        .kv = kv,
    };
    errdefer p.destroy(gpa);

    m.logits_rows = @intCast(@max(@as(usize, 1), p.joined));
    try m.makeLogitsBlocks();
    try m.makeIdsBlock();

    const c = &m.config;
    const rsize: usize = if (c.sparse_config.enabled) c.sparse_config.region_block_size else 8;
    const w: usize = c.sliding_window;
    var probes: usize = 0;

    // 1. Serial 1-row decode at key region/window/deep boundaries:
    //    - 0 (empty)
    //    - rsize - 1 (closes first region -> triggers compressRegions + summary append!)
    //    - rsize + 1 (non-zero complete regions + non-zero pending tail)
    //    - deep region-closing position near `reach - 1` (past window + past DSA topk + closes a region)
    //    - deep non-closing position near `reach - 1` (past window + past DSA topk + writes pending tail)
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
        try measureProbe(m, p, .{ .rows = 1, .readout = .last, .kv = kv, .n = n });
        probes += 1;
    }

    // 2. Joined decode envelopes at `p.joined` rows (both region-closing and mid-region deep positions).
    if (p.joined > 1) {
        const j_depths = [_]usize{ deep_close_clamped, deep };
        for (j_depths, 0..) |jd, ji| {
            if (ji > 0 and jd == j_depths[0]) continue;
            try measureProbe(m, p, .{ .rows = p.joined, .readout = .all, .kv = kv, .n = jd, .phase = .joined, .joined = @intCast(p.joined) });
            probes += 1;
            if (p.joined > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) and exl3.kernels.gemmNaxOn()) {
                try measureProbe(m, p, .{ .rows = p.joined, .readout = .all, .kv = kv, .n = jd, .phase = .joined, .joined = @intCast(p.joined), .lm_head_nax = true });
                probes += 1;
            }
        }
    }

    // 3. Image encode envelope.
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
    const p = try record(m, gpa, reach, kv, null, 0);
    errdefer p.destroy(gpa);
    try makeArena(m, p, wide_rows);
    return p;
}

fn measureWide(m: *Model, p: *const Plans, most: *plan.region.Need, rows: usize, n: usize, readout: Readout, image_rows: u32) !void {
    if (rows == 0) return;
    var passes = try recordChecked(m, p.gpa, .{
        .rows = rows,
        .readout = readout,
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
        // Deep position with non-zero pending tail + wrapped sliding window (worst-case concat + DSA + compression).
        const deep_raw = p.reach -| r;
        const deep_unaligned = if (deep_raw > 0 and rsize > 1 and (deep_raw % rsize) == 0) deep_raw - 1 else deep_raw;
        try measureWide(m, p, &most, r, deep_unaligned, .last, 0);
        if (deep_unaligned != deep_raw) try measureWide(m, p, &most, r, deep_raw, .last, 0);
        try measureWide(m, p, &most, r, 0, .none, 0);
        if (m.config.vision_config != null and r > 0) {
            // Probe spliced image rows at worst-case wide width so the wide arena covers the BF16 slice+concat+take gather.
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
    image_rows: u32 = 0,
};

fn appendUniqueWarmSpec(list: *std.ArrayList(WarmSpec), gpa: std.mem.Allocator, reach: usize, spec: WarmSpec) !void {
    if (spec.rows == 0 or spec.rows > reach or spec.n + spec.rows > reach) return;
    for (list.items) |existing| if (std.meta.eql(existing, spec)) return;
    try list.append(gpa, spec);
}

pub fn coveringProbes(gpa: std.mem.Allocator, c: *const step5_config.Config, reach: usize, chunk: usize, beside: usize) ![]WarmSpec {
    if (reach == 0) return gpa.alloc(WarmSpec, 0);
    var list: std.ArrayList(WarmSpec) = .empty;
    errdefer list.deinit(gpa);

    const narrow_cap: usize = @min(@import("../sampler_draw.zig").max_rows * 2 + 1, reach);
    const decode_max: usize = @min(@as(usize, exl3.kernels.DECODE_ROWS_MAX), reach);
    const rsize: usize = if (c.sparse_config.enabled) c.sparse_config.region_block_size else 8;
    const thr: usize = if (c.sparse_config.enabled) @as(usize, c.sparse_config.topk) * rsize else 0;
    const w: usize = c.sliding_window;
    const wide_chunk: usize = @min(@max(chunk, 1), reach);

    // 1. Shallow depths (n = 0, 1) and narrow widths 1..narrow_cap.
    try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = 0, .readout = .last });
    try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = 1, .readout = .last });
    for (2..narrow_cap + 1) |r| {
        const ph: Phase = if (r <= 1) .forward else .wide;
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = r, .n = 0, .readout = .last, .phase = ph });
    }
    if (decode_max + 1 <= reach) {
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = decode_max + 1, .n = 0, .readout = .last, .phase = .wide });
    }

    // 2. Region-close, sliding window, and DSA sparse threshold boundaries.
    if (rsize > 1) {
        for ([_]usize{ rsize - 1, rsize, rsize + 1 }) |d| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = d, .readout = .last });
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 2, .n = d, .readout = .last, .phase = .wide });
        }
    }
    if (w > 1) {
        for ([_]usize{ w - 1, w, w + 1 }) |d| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = d, .readout = .last });
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 2, .n = d, .readout = .last, .phase = .wide });
        }
    }
    if (thr > 1) {
        for ([_]usize{ thr - 1, thr, thr + 1 }) |d| {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = d, .readout = .last });
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 2, .n = d, .readout = .last, .phase = .wide });
        }
    }

    // 3. Narrow widths at deep context past sliding window and DSA budget.
    for (1..narrow_cap + 1) |r| {
        const n_deep = reach - r;
        const ph: Phase = if (r == 1) .forward else .wide;
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = r, .n = n_deep, .readout = .last, .phase = ph });
        if (r == 1 and n_deep > 0) {
            // Ensure both region-closing and non-closing deep decode paths are warmed.
            const alt = if (rsize > 1) (n_deep / rsize) * rsize + (rsize - 1) else n_deep;
            if (alt < reach and alt != n_deep) try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = 1, .n = alt, .readout = .last });
        }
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
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rw, .n = 0, .readout = .last, .phase = .wide });
        if (rw == wide_chunk) {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rw, .n = 0, .readout = .none, .phase = .wide });
        }
        const deep_n = reach - rw;
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rw, .n = deep_n, .readout = .last, .phase = .wide });
        if (deep_n > 0 and rsize > 1 and (deep_n % rsize) == 0) {
            try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = rw, .n = deep_n - 1, .readout = .last, .phase = .wide });
        }
    }
    // 5. Image splice gather pipelines (BF16 non-zero offset slice + concat + take).
    if (c.vision_config != null) {
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = @min(@as(usize, 2), reach), .n = 0, .readout = .last, .phase = .wide, .image_rows = 1 });
        try appendUniqueWarmSpec(&list, gpa, reach, .{ .rows = wide_chunk, .n = 0, .readout = .last, .phase = .wide, .image_rows = @intCast(@min(wide_chunk, 4)) });
    }
    return list.toOwnedSlice(gpa);
}

/// Discovers and compiles all served Metal pipelines across `coveringProbes` dry without GPU execution or SSD reads.
pub fn makeWarmPipelines(m: *Model, gpa: std.mem.Allocator, chunk: usize, beside: usize) !bool {
    const p = m.plans orelse m.recorded orelse return false;
    if (core.sealed) return false;
    const specs = try coveringProbes(gpa, &m.config, p.reach, chunk, beside);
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
            .kv = p.kv,
            .n = sp.n,
            .phase = sp.phase,
            .image_rows = sp.image_rows,
        }, p.reach, .zeros, .spread);
        passes_ran += passes.traces.len;
        passes.deinit();
    }
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[step5-plan] dry warm: {d} pipelines from {d} probes ({d} passes) in {d} ms\n", .{ core.pipelines - made0, specs.len, passes_ran, ms });
    return true;
}

// ── Execution on the Arena ───────────────────────────────────────────────────────────────────────

fn isNarrowForward(m: *const Model, p: *const Plans, ids: []const u32, vision: ?Model.VisionRows, req_: *const step5_model.Request) bool {
    if (m.splicesImage(ids, vision) or !std.meta.eql(req_.kv, p.kv)) return false;
    return ids.len == 1;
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

// ── Plan Envelope Caching ────────────────────────────────────────────────────────────────────────

pub const envelope_arch = "step5";

pub const EnvelopeKeyInput = struct {
    manifest_key: manifest.Key,
    reach: usize,
    joined: usize,
    kv: KVQuantConfig,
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
        .narrow = .{ .scratch = env.narrow.scratch, .host = env.narrow.host },
        .encode = .{ .scratch = env.encode.scratch, .host = env.encode.host },
        .envelope_key = env.key,
        .envelope_dirty = false,
    };
    errdefer p.destroy(gpa);
    try cooler_pipelines.restoreWideEntries(gpa, &p.wide_cache, env.wide);

    m.logits_rows = @intCast(@max(@as(usize, 1), p.joined));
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
    try t.expectEqual(@as(usize, 1), streamedRowsCap(352, 8, 0, 16));
    try t.expectEqual(@as(usize, 1), streamedRowsCap(352, 8, 15, 16));
    try t.expectEqual(@as(usize, 2), streamedRowsCap(352, 8, 16, 16));
    try t.expectEqual(@as(usize, 8), streamedRowsCap(352, 8, 64, 16));
    try t.expectEqual(@as(usize, 16), streamedRowsCap(352, 8, 128, 16));
    try t.expectEqual(@as(usize, 16), streamedRowsCap(352, 8, 256, 16));
    try t.expectEqual(@as(usize, 8), streamedRowsCap(352, 8, 256, 8));
}
