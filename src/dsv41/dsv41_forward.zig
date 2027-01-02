//! DeepSeek-V4.1-Flash multi-request joined forwards (`extendRows`),
//! and DSpark speculative drafting and verification (`draft`, `draftBatch`, `verify`, `finishVerify`,
//! `finishVerifyJoined`).
//!
//! Tier-3 orchestrator of the `src/dsv41/` model split: imports `dsv41_model.zig` and lower leaves;
//! never imported by `dsv41_weights`, `dsv41_mla`, `dsv41_moe`, `dsv41_model`, or `dsv41_snapshot`,
//! and never imports `dsv41_warm`, `dsv41_borrow`, or `dsv41_plan`.
const std = @import("std");
const mlx = @import("../tensor.zig");
const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const kernels = @import("dsv41_kernels.zig");
const engram = @import("dsv41_engram.zig");
const exl3 = @import("sushi_trellis");
const transient_peak = @import("../transient_peak.zig");
const timeline = @import("../timeline_trace.zig");
const store_mod = @import("dsv41_store.zig");
const loop_mod = @import("dsv41_loop.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const tp = @import("../tp_types.zig");
const sampler_draw = @import("../sampler_draw.zig");
const spec_commit = @import("../spec_commit.zig");
const random = @import("../tensor/random.zig");
const w_mod = @import("dsv41_weights.zig");
const mla = @import("dsv41_mla.zig");
const moe_mod = @import("dsv41_moe.zig");
const dsv41_model = @import("dsv41_model.zig");

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;
const evalAll = sc_mod.evalAll;

const State = store_mod.State;
const Verify = store_mod.Verify;
const SPAN = w_mod.SPAN;
const JOINED_NARROW_ROWS = w_mod.JOINED_NARROW_ROWS;
const Shared = w_mod.Shared;
const Unresolved = w_mod.Unresolved;
const Undo = w_mod.Undo;
const Want = w_mod.Want;
const AttnSeg = mla.AttnSeg;
const Model = dsv41_model.Model;
const Request = dsv41_model.Request;
const Pass = dsv41_model.Pass;
const VisionRows = dsv41_model.VisionRows;

/// One request in a joined forward: its own state, the ids it steps by, and whether LoopCD-Hidden applies to its rows.
const projection = @import("dsv41_projection.zig");

const types = @import("dsv41_types.zig");
pub const Seg = types.Seg;

/// Advances each request of `segs` by its `ids` (1 row for plain decode, or `1..ring_slack` rows for grouped DSpark
/// verify) in one forward, and returns the logits of every row (f32 `[sum(sg.ids.len), vocab]` in `segs` order; the
/// caller frees). Each request keeps its own pass and attention state; a layer joins all rows for every projection and
/// routed MoE. A row is its request's solo step/verify bit for bit (`serves_rows`).
pub fn extendRows(m: *Model, segs: []const Seg) !A {
    const exact_f32 = if (w_mod.shared().exact_matmul) mlx.engine.exactF32() else null;
    defer if (exact_f32) |ex| ex.end();
    const n = segs.len;
    const cap = m.servedJoinedRows();
    if (n == 0 or n > store_mod.max_joined_slots or n > store_mod.joinedSlotsCap() or n > cap) return error.Dsv41RowsWidth;
    var variants: [store_mod.max_joined_slots]projection.Span = undefined;
    const previous = projection.shared().spans;
    defer projection.shared().spans = previous;
    var total_rows: usize = 0;
    for (segs, 0..) |sg, i| {
        if (sg.ids.len == 0 or sg.ids.len > m.verifySlack()) return error.Dsv41RowsWidth;
        try types.validateTokenIds(sg.ids, m.cfg.vocab);
        total_rows += sg.ids.len;
        if (sg.request.state == null) return error.Dsv41NoLiveState;
        variants[i] = .{ .active = sg.request.ablation, .rows = sg.ids.len };
        sg.request.state.?.ablation = sg.request.ablation;
        for (segs[0..i]) |other| if (other.request == sg.request) return error.Dsv41RowsSameRequest;
    }
    projection.shared().spans = variants[0..n];
    if (total_rows == 0 or total_rows > cap) return error.Dsv41RowsWidth;
    const gpa = m.gpa;
    errdefer m.dropAhead();
    defer m.dropDraftEngramWarm();
    transient_peak.begin();
    defer transient_peak.end(.decode, total_rows, null);
    const passes = try gpa.alloc(Pass, n);
    defer gpa.free(passes);
    var begun: usize = 0;
    defer for (passes[0..begun]) |*p| p.deinit(gpa);
    var rows: JoinedRows = .{
        .spec_gate = if (moe_mod.streamsExperts(&m.experts)) m.spec_history.seed() else .{},
    };
    defer rows.deinit();
    // Start the joined Engram reads before any `beginPassWith` embedding work: token ids are
    // known now, histories are still committed (no pass has appended yet), so the hash below
    // is exactly the one `beginPassWith` recomputes per pass. The later `prefetchJoinedEngram`
    // becomes a no-op while this job is in flight/adopted.
    prefetchJoinedEngramEarly(m, segs, &rows, total_rows);
    for (segs, passes, 0..) |sg, *p, i| {
        const st = &sg.request.state.?;
        p.* = try dsv41_model.beginSegment(m, st, sg.ids, st.n, SPAN, null, true);
        p.sh.slot = @intCast(i);
        p.targets_fixed = false;
        begun += 1;
    }
    var joined = try Shared.init(gpa, 1);
    defer joined.deinit(gpa);
    prefetchJoinedEngram(m, passes, &rows, total_rows);
    try runLayersRows(m, passes, segs, &joined, &rows, total_rows, 0);
    // One vocabulary projection and one wait for every joined row; a tap, trace or profile keeps each pass's own head.
    if (m.head.stq != null and m.tap == null and m.trace == null and m.profile == null and w_mod.shared().width_probe == null) {
        if (rows.spec_ring.len > 1) try drainSpecRingRowsTo(m, passes, &joined, &rows, total_rows, 1);
        // Mirror solo `preparePassHead`: queue `projectHead` (+ `allGatherVocab`) and submit BEFORE settling the
        // last speculative layer so the GPU never drains before the LM head; discard and re-project on miss.
        const queued = !rows.spec_ring.isEmpty();
        var spec_out = none;
        errdefer w_mod.freeHandle(&spec_out);
        if (queued) {
            try dsv41_model.ensureFrontSubmitted(m, &rows.spec_ring);
            var qsc = m.scope();
            defer qsc.deinit();
            const local = try dsv41_model.projectHead(&qsc, m, rows.x, rows.pre);
            const qout = if (m.vocabSharded()) try mla.allGatherVocab(&qsc, local, m.head_plan.?) else local;
            spec_out = qsc.out(qout);
            try w_mod.submit(spec_out);
        }
        const missed = try settleLastRows(m, passes, &joined, &rows, total_rows);
        if (plan_api.current().mode != .dry and moe_mod.streamsExperts(&m.experts)) {
            m.spec_history.record(&rows.spec_gate);
        }
        if (missed and queued) w_mod.freeHandle(&spec_out);
        var sc = m.scope();
        defer sc.deinit();
        if (!try commitMainJoined(&sc, m, passes)) {
            for (passes) |*p| try dsv41_model.advancePass(m, p);
        }
        const out = if (spec_out.ctx != null) blk: {
            const h = spec_out;
            spec_out = none;
            break :blk try sc.keep(h);
        } else blk: {
            const local = try dsv41_model.projectHead(&sc, m, rows.x, rows.pre);
            break :blk if (m.vocabSharded()) try mla.allGatherVocab(&sc, local, m.head_plan.?) else local;
        };
        if (m.defer_head) {
            try w_mod.submit(out);
            m.heads_deferred += 1;
            w_mod.reportReads(total_rows);
        } else {
            try dsv41_model.waitHead(m, out, total_rows);
        }
        return sc.out(out);
    }
    _ = try settleLastRows(m, passes, &joined, &rows, total_rows);
    if (plan_api.current().mode != .dry and moe_mod.streamsExperts(&m.experts)) {
        m.spec_history.record(&rows.spec_gate);
    }
    try rows.split(m, passes);
    const heads = try gpa.alloc(A, n);
    defer gpa.free(heads);
    var made: usize = 0;
    defer for (heads[0..made]) |h| {
        _ = mlx.mlx_array_free(h);
    };
    for (passes, segs, heads) |*p, sg, *h| {
        const gl = dsv41_model.lend(m, sg.request);
        defer gl.end();
        if (m.logits_fixed[0] != null and sg.request.logits_fixed[0] == null) try m.makeRequestLogits(sg.request);
        h.* = try dsv41_model.finishPass(m, p, if (p.ids.len > 1) .all else .last);
        made += 1;
    }
    var sc = m.scope();
    defer sc.deinit();
    const out = sc.out(try sc.concat(heads, 0));
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// Test seam: true splits a joined forward's rows at every layer, as it did before `layerTakesOwnInput`.
pub inline fn splitEveryLayerPtr() *bool {
    comptime std.debug.assert(@import("build_options").test_seams);
    return &w_mod.shared().split_every_layer;
}

inline fn splitEveryLayer() bool {
    return if (comptime @import("build_options").test_seams) w_mod.shared().split_every_layer else false;
}

/// Whether layer `li` reads or writes a request's own rows before its block: its Engram rows or the tap.
/// DSpark targets are captured directly from joined `x` without splitting/concatting rows.
pub fn layerTakesOwnInput(m: *const Model, li: usize) bool {
    return splitEveryLayer() or m.tap != null or m.cfg.engram.layerAt(li) != null;
}

/// Captures DSpark target `mean(x, axis=1)` directly from joined `x` `[L, hc, dim]` into each pass's `p.targets[t]`,
/// avoiding per-layer `rows.split` + `concat` on target layers.
fn captureJoinedTargets(sc: *Scope, m: *const Model, ps: []Pass, segs: []const AttnSeg, li: usize, x: A) !void {
    const c = &m.cfg;
    if (!c.isDsparkTarget(li)) return;
    var any = false;
    for (ps) |*p| if (m.drafting(p.st)) {
        any = true;
        break;
    };
    if (!any) return;
    const mean_all = try sc.astype(try sc.mean(try sc.astype(x, .float32), 1, false), m.act);
    for (c.dspark.targets[0..c.dspark.n_targets], 0..) |tl, ti| {
        if (tl != li) continue;
        if (m.activePassFixed()) |pf| if (dim(mean_all, 0) <= JOINED_NARROW_ROWS and pf.targets[ti] != null) {
            // Free prior per-pass views first so `pf.targets[ti]` keeps refcount 1 during `storeFixed` (including arm1 rollback),
            // keeping all returned slices external instead of exporting `mean_all` out of `arm0`/`retry_f`.
            for (ps) |*p| if (p.targets[ti].ctx != null) {
                _ = mlx.mlx_array_free(p.targets[ti]);
                p.targets[ti] = none;
            };
            const fixed_all = try store_mod.storeFixed(&pf.targets[ti], mean_all, pf.target_cap, sc.s);
            defer _ = mlx.mlx_array_free(fixed_all);
            for (ps, segs) |*p, sg| if (m.drafting(p.st)) {
                p.targets[ti] = sc.out(try sc.slice(fixed_all, 0, sg.row, sg.row + sg.rows));
            };
            continue;
        };
        for (ps, segs) |*p, sg| if (m.drafting(p.st)) {
            if (p.targets[ti].ctx != null) _ = mlx.mlx_array_free(p.targets[ti]);
            p.targets[ti] = sc.out(try sc.slice(mean_all, 0, sg.row, sg.row + sg.rows));
        };
    }
}

/// Maximum segments eligible for speculative joined routing (`specEligibleRows` disables past `DECODE_ROWS_MAX`
/// total rows, and each segment has >= 1 row, so `ps.len <= DECODE_ROWS_MAX`). Keeping undo arrays sized here
/// avoids 4x stack-frame bloat on `JoinedRows` at 64-slot joined decode.
const spec_undo_cap: usize = exl3.kernels.DECODE_ROWS_MAX;

const JoinedSpecEntry = struct {
    u: Unresolved,
    undos: [spec_undo_cap]Undo = undefined,
    n_undo: usize = 0,
    uses_fixed_undo: bool = false,
    visit: usize = 0,
    idx_submitted: bool = true,

    pub fn dropUndo(self: *JoinedSpecEntry) void {
        for (self.undos[0..self.n_undo]) |*un| un.deinit();
        self.n_undo = 0;
    }

    pub fn deinit(self: *JoinedSpecEntry) void {
        self.u.deinit();
        self.dropUndo();
    }
};

const JoinedSpecRing = moe_mod.SpecRing(JoinedSpecEntry);

/// A joined forward's rows between layers: every request's rows in one array, split per request (`Pass.x`, `Pass.cpre`)
/// only before a layer that takes a request's own input and after the last.
pub const JoinedRows = struct {
    /// Optional wide block over the same per-request attention segments and loop visits.
    wide_block: ?*const fn (*Scope, *const Model, usize, A, A, *Shared, []const AttnSeg) anyerror!dsv41_model.Pair = null,
    x: A = none,
    pre: A = none,
    spec_ring: JoinedSpecRing = .{},
    spec_gate: moe_mod.SpecGate = .{},
    x_turn: u1 = 0,
    cpre_turn: u1 = 0,
    unres_turn: u1 = 0,
    engram_pf: ?*engram.Prefetch = null,
    engram_rows: [cfg_mod.max_engram]A = @splat(none),
    loop_q: usize = 0,

    fn deinitArrays(self: *JoinedRows) void {
        if (self.x.ctx != null) _ = mlx.mlx_array_free(self.x);
        if (self.pre.ctx != null) _ = mlx.mlx_array_free(self.pre);
        self.x = none;
        self.pre = none;
    }

    pub fn deinit(self: *JoinedRows) void {
        self.deinitArrays();
        self.spec_ring.deinit();
        if (self.engram_pf) |pf| pf.finish();
        self.engram_pf = null;
        for (&self.engram_rows) |*r| if (r.ctx != null) {
            _ = mlx.mlx_array_free(r.*);
            r.* = none;
        };
    }

    /// Each request's rows back into its pass, owned there.
    pub fn split(self: *JoinedRows, m: *Model, ps: []Pass) !void {
        var sc = m.scope();
        defer sc.deinit();
        var row: usize = 0;
        for (ps) |*p| {
            const r1 = row + p.ids.len;
            p.x = sc.out(try sc.contiguous(try sc.slice(self.x, 0, row, r1)));
            p.cpre = sc.out(try sc.contiguous(try sc.slice(self.pre, 0, row, r1)));
            row = r1;
        }
        self.deinitArrays();
    }
};

/// Starts a background `engram.Prefetch` on `m.engram_pool` for all joined rows before layer 0 whenever any joined
/// Engram row misses `RowCache`, hiding SSD reads behind layer 0 (for layer 1) and layers 0..13 (for layer 14).
fn prefetchJoinedEngram(m: *Model, ps: []const Pass, rows: *JoinedRows, total_rows: usize) void {
    if (rows.engram_pf != null) return; // `prefetchJoinedEngramEarly` already started it.
    if (plan_api.current().mode == .dry) return;
    const hs = &(m.hash orelse return);
    if (m.engrams.len == 0 or !m.decode_engram_ahead or ps.len <= 1 or splitEveryLayer() or
        m.tap != null or m.profile != null or total_rows == 0 or total_rows > JOINED_NARROW_ROWS) return;
    // No `wkv.stq` gate: the gather (`Table.readWithCtx`) is byte-identical for resident and
    // STQ loads; only the projection differs, and `joinedEngram`'s own-input fallback still
    // covers a non-STQ projection. Gating here left resident-link loads doing the L1 SSD read
    // synchronously inside layer 1 (the c=4 p95 tail).
    const cols = hs.cols();
    const n_layers = hs.n_layers;
    if (n_layers != m.engrams.len or cols > engram.MAX_COLS) return;
    const all_ids = m.ensureEngramPrefetchIds(total_rows * n_layers * cols) orelse return;
    var off: usize = 0;
    for (ps) |p| {
        @memcpy(all_ids[off..][0..p.rows.len], p.rows);
        off += p.rows.len;
    }
    // No `hasAll` pre-scan here: it re-probes every row id synchronously before
    // `startPriority`, delaying the SSD reads it exists to overlap (only layer 0
    // hides them). `readWithCtx` already serves cache hits; starting the job
    // unconditionally overlaps cache-hit probes too. Ready prefetches never
    // split the GPU CB (`pf.isReady` gate in `joinedEngram`).
    var tables: [cfg_mod.max_engram]*const engram.Table = undefined;
    for (m.engrams, 0..) |*e, i| tables[i] = &e.table;
    // Priority: this job's first span is needed after layer 0 alone, ahead of any queued
    // warm/ahead job on the shared pool (see `PrefetchNode.priority`).
    rows.engram_pf = engram.Prefetch.startPriority(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = 0, .len = total_rows, .ids = all_ids }}, cols, total_rows) catch null;
}

/// Hashes every joined request's ids against its own committed history (no GPU, no state
/// mutation) and starts the priority prefetch; `beginPassWith` then re-hashes identically
/// into each `Pass.rows`. Starting here puts the SSD reads behind the embedding/start-stream
/// host work of every pass instead of only behind layer 0. Null-gated like
/// `prefetchJoinedEngram`; `expect_rows` must match what `beginPassWith` will store.
fn prefetchJoinedEngramEarly(m: *Model, segs: []const Seg, rows: *JoinedRows, total_rows: usize) void {
    if (plan_api.current().mode == .dry) return;
    const hs = &(m.hash orelse return);
    if (m.engrams.len == 0 or !m.decode_engram_ahead or segs.len <= 1 or splitEveryLayer() or
        m.tap != null or m.profile != null or total_rows == 0 or total_rows > JOINED_NARROW_ROWS) return;
    const cols = hs.cols();
    const n_layers = hs.n_layers;
    if (n_layers != m.engrams.len or cols == 0 or cols > engram.MAX_COLS) return;
    if (m.engram_pool == null) {
        // No shared pool: a standalone-thread prefetch still overlaps the embedding work.
    }
    const all_ids = m.ensureEngramPrefetchIds(total_rows * n_layers * cols) orelse return;
    var off: usize = 0;
    for (segs) |sg| {
        const st = sg.request.state orelse return;
        // Same call `beginPassWith` makes (committed hist + this chunk), per request.
        var comp_buf: [cfg_mod.max_verify_slack]u32 = undefined;
        if (sg.ids.len > comp_buf.len) return;
        for (sg.ids, comp_buf[0..sg.ids.len]) |t, *o| o.* = m.compressedId(t);
        hs.rows(st.hist.items, comp_buf[0..sg.ids.len], all_ids[off..][0 .. sg.ids.len * n_layers * cols]);
        off += sg.ids.len * n_layers * cols;
    }
    // No `hasAll` pre-scan here: it re-probes every row id synchronously before
    // `startPriority`, delaying the SSD reads it exists to overlap (only layer 0
    // hides them). `readWithCtx` already serves cache hits; starting the job
    // unconditionally overlaps cache-hit probes too. Ready prefetches never
    // split the GPU CB (`pf.isReady` gate in `joinedEngram`).
    var tables: [cfg_mod.max_engram]*const engram.Table = undefined;
    for (m.engrams, 0..) |*e, i| tables[i] = &e.table;
    rows.engram_pf = engram.Prefetch.startPriority(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = 0, .len = total_rows, .ids = all_ids }}, cols, total_rows) catch null;
}

/// An Engram layer of a joined forward with an STQ table: every request's ids in one gather and one projection, in
/// request order, the bytes each request's own lookup gives. Null where a request must take its own input.
fn joinedEngram(sc: *Scope, m: *Model, ps: []const Pass, rows: *JoinedRows, li: usize, x: A) !?A {
    const ei = m.cfg.engram.layerAt(li) orelse return null;
    const e = &m.engrams[ei];
    if (projection.any() or x.ctx == null or ps.len == 1 or e.wkv.stq == null or splitEveryLayer() or
        m.tap != null or m.profile != null) return null;

    const cols = m.hash.?.cols();
    var total_tokens: usize = 0;
    for (ps) |p| total_tokens += p.ids.len;

    if (rows.engram_rows[ei].ctx == null) {
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(io, .boot);
        defer {
            const dt: u64 = @intCast(@max(@as(i96, 0), t0.untilNow(io, .boot).nanoseconds));
            m.engram_wait_ns += dt;
            timeline.recordCpuSpan("cpu.engram_wait", dt, @intCast(li));
        }
        const rt = w_mod.readStart();
        defer w_mod.readDone(.engram, rt);
        const raw_eng = if (plan_api.current().mode == .dry)
            try e.table.dequantDryAs(sc.a, total_tokens * cols, m.act, m.s)
        else if (rows.engram_pf) |pf| blk: {
            // Hand off the open GPU pass only when `pf.take` would actually block on Engram SSD reads, so already-ready
            // prefetches (including full-resident models with warm/finished Engram prefetches) never split a GPU CB.
            if (!pf.isReady(0, ei, 0)) try mlx.engine.submit();
            const raw = try pf.take(0, ei, 0);
            defer raw.deinit(m.gpa);
            break :blk try e.table.dequantAs(raw, total_tokens * cols, m.act, m.s);
        } else blk: {
            const ids = try sc.a.alloc(u32, total_tokens * cols);
            defer sc.a.free(ids);
            const n_layers = m.hash.?.n_layers;
            var dst: usize = 0;
            for (ps) |p| {
                for (0..p.ids.len) |t| {
                    @memcpy(ids[dst * cols ..][0..cols], p.rows[(t * n_layers + ei) * cols ..][0..cols]);
                    dst += 1;
                }
            }
            if (try e.table.tryReadCached(sc.a, ids)) |raw| {
                defer raw.deinit(sc.a);
                break :blk try e.table.dequantAs(raw, ids.len, m.act, m.s);
            }
            // Hand off the open GPU pass before reading Engram table rows from SSD so GPU work overlaps disk I/O.
            try mlx.engine.submit();
            break :blk try e.table.gatherAs(sc.a, ids, m.act, m.s);
        };
        if (m.activePassFixed()) |pf| if (total_tokens <= JOINED_NARROW_ROWS and pf.engram_rows[ei] != null) {
            defer _ = mlx.mlx_array_free(raw_eng);
            rows.engram_rows[ei] = try store_mod.storeFixed(&pf.engram_rows[ei], raw_eng, pf.engram_cap, m.s);
        } else {
            rows.engram_rows[ei] = sc.out(try sc.keep(raw_eng));
        } else {
            rows.engram_rows[ei] = sc.out(try sc.keep(raw_eng));
        }
    }
    return try moe_mod.engramApply(sc, m.moeCtx(), e, x, rows.engram_rows[ei]);
}

/// Whether layer `li` of a joined forward is statically eligible to queue its routed chain speculatively.
fn specEligibleRows(m: *const Model, total_rows: usize, li: usize) bool {
    if (projection.any() or !m.route_spec or m.sync_layers or total_rows > exl3.kernels.DECODE_ROWS_MAX) return false;
    if (m.trace != null or m.profile != null or m.tap != null) return false;
    const hk = switch (m.experts) {
        .resident => return false,
        .hook => |hk| hk,
    };
    const sp = hk.spec orelse return false;
    return sp.can(hk.ctx, li);
}

/// Settles all remaining unresolved speculative routed layers of a joined forward until `rows.spec_ring` is empty.
fn settleLastRows(m: *Model, ps: []Pass, joined: *Shared, rows: *JoinedRows, total_rows: usize) !bool {
    if (rows.spec_ring.isEmpty()) return false;
    w_mod.shared().settle_site = .settle_last;
    defer w_mod.shared().settle_site = .settle;
    var any_missed = false;
    while (!rows.spec_ring.isEmpty()) {
        if (try settleOldestRows(m, ps, joined, rows, total_rows, false)) any_missed = true;
    }
    return any_missed;
}

/// Drains `rows.spec_ring` down to at most `keep` entries (preserving overlap when `keep == 1`).
fn drainSpecRingRowsTo(m: *Model, ps: []Pass, joined: *Shared, rows: *JoinedRows, total_rows: usize, keep: usize) !void {
    while (rows.spec_ring.len > keep) {
        _ = try settleOldestRows(m, ps, joined, rows, total_rows, keep > 0);
    }
}

/// Settles the oldest entry in `rows.spec_ring` (FIFO). On miss, restores every newer entry's per-pass `Undo`s
/// in strict reverse LIFO order, adopts exact output, and replays those layers cleanly.
fn settleOldestRows(m: *Model, ps: []Pass, joined: *Shared, rows: *JoinedRows, total_rows: usize, spec_last_replay: bool) !bool {
    if (rows.spec_ring.isEmpty()) return false;
    try dsv41_model.ensureFrontSubmitted(m, &rows.spec_ring);
    var oldest = rows.spec_ring.popFront().?;
    var oldest_alive = true;
    defer if (oldest_alive) oldest.deinit();
    const trailing = dsv41_model.bindTrailingCoda(m, oldest.u.li);
    defer trailing.end();
    const latest_visit: usize = if (rows.spec_ring.backConst()) |b| b.visit else oldest.visit;
    var exact = try moe_mod.settleRecordAt(m.moeCtx(), &oldest.u, latest_visit) orelse {
        rows.spec_gate.noteHit();
        rows.spec_ring.dropFrontUndo();
        return false;
    };
    errdefer if (exact.ctx != null) {
        _ = mlx.mlx_array_free(exact);
    };

    var replay_lis: [JoinedSpecRing.cap]usize = undefined;
    var replay_visits: [JoinedSpecRing.cap]usize = undefined;
    var n_replay: usize = 0;
    for (0..rows.spec_ring.len) |i| {
        const e = rows.spec_ring.atConst(i);
        replay_lis[n_replay] = e.u.li;
        replay_visits[n_replay] = e.visit;
        n_replay += 1;
    }
    while (rows.spec_ring.popBack()) |entry| {
        var e = entry;
        defer e.deinit();
        for (e.undos[0..e.n_undo]) |*un| try un.restore();
    }
    if (n_replay > 0) for (ps) |*p| p.sh.clearUnpackedAll();

    if (n_replay == 0) {
        if (if (total_rows <= JOINED_NARROW_ROWS) m.activePassFixed() else null) |pf| {
            const ex_take = exact;
            exact = none;
            defer _ = mlx.mlx_array_free(ex_take);
            const nxt = rows.x_turn ^ 1;
            const fx = try store_mod.storeFixed(&pf.x[nxt], ex_take, pf.x_cap, dsv41_model.stateStream(m));
            w_mod.freeHandle(&rows.x);
            rows.x = fx;
            rows.x_turn = nxt;
            oldest.deinit();
            oldest_alive = false;
            rows.spec_gate.noteMiss(m.route_spec_rebuilds);
            return true;
        }
        if (rows.x.ctx != null) _ = mlx.mlx_array_free(rows.x);
        rows.x = exact;
        exact = none;
        oldest.deinit();
        oldest_alive = false;
        rows.spec_gate.noteMiss(m.route_spec_rebuilds);
        return true;
    }

    rows.deinitArrays();
    if (if (total_rows <= JOINED_NARROW_ROWS) m.activePassFixed() else null) |pf| {
        const ex_take = exact;
        exact = none;
        try w_mod.adoptFixedStream(pf, &rows.x_turn, &rows.cpre_turn, &rows.x, &rows.pre, ex_take, w_mod.handle(oldest.u.pre), dsv41_model.stateStream(m));
    } else {
        rows.x = exact;
        exact = none;
        rows.pre = w_mod.handle(oldest.u.pre);
    }
    oldest.deinit();
    oldest_alive = false;
    rows.spec_gate.noteMiss(m.route_spec_rebuilds);
    try w_mod.submit(rows.x);

    for (0..n_replay) |j| {
        const rli = replay_lis[j];
        const is_last = (j + 1 == n_replay);
        const on = is_last and spec_last_replay and specEligibleRows(m, total_rows, rli) and rows.spec_gate.canSpec(m.route_spec_rebuilds);
        joined.spec_on = on;
        joined.spec_ride_cb = false;
        joined.visit = replay_visits[j];
        for (ps) |*p| p.sh.visit = joined.visit;
        const built = try buildLayerRows(m, ps, joined, rli, rows);
        if (built.unres) |u| {
            rows.spec_ring.push(.{
                .u = u,
                .n_undo = 0,
                .uses_fixed_undo = false,
                .visit = joined.visit,
                .idx_submitted = built.committed,
            });
            if (built.committed) rows.spec_ring.markAllSubmitted();
        }
    }
    return true;
}

/// Classification of `loop_cd` flags across all rows of a joined batch (`segs`).
pub const CdBatchMask = struct {
    any: bool = false,
    all: bool = true,
    /// Exact `u32` bitmask when `any and !all and total_rows <= 32` (guaranteed `!= 0xFFFF_FFFF`).
    mask32: u32 = 0,
};

/// Summarizes which rows in `segs` receive LoopCD-Hidden so wide joined batches (`total_rows > 32`)
/// neither silently drop rows `>= 32` nor alias a 32-row prefix into `0xFFFF_FFFF` ("all rows").
pub fn classifyLoopCd(segs: []const Seg, omega: f32) CdBatchMask {
    if (omega == 0) return .{ .any = false, .all = false, .mask32 = 0 };
    var any = false;
    var all = true;
    var mask32: u32 = 0;
    var row_idx: usize = 0;
    for (segs) |sg| {
        if (sg.ids.len == 0) continue;
        if (sg.loop_cd) {
            any = true;
            for (0..sg.ids.len) |_| {
                if (row_idx < 32) mask32 |= @as(u32, 1) << @intCast(row_idx);
                row_idx += 1;
            }
        } else {
            all = false;
            row_idx += sg.ids.len;
        }
    }
    if (!any) all = false;
    return .{ .any = any, .all = all, .mask32 = mask32 };
}

/// Applies `loop_ops.loopCdHidden` to `x` `[total_rows, hc, D]` using `cd_ref` for exactly the rows
/// whose segment has `loop_cd == true`. Uses 1 dispatch for `all` or `total_rows <= 32`, and 32-row
/// chunked dispatches when a mixed batch exceeds 32 rows (zero metallib changes, exact per-row mask).
pub fn applyLoopCdRows(
    gpa: std.mem.Allocator,
    s: mlx.mlx_stream,
    x: A,
    cd_ref: A,
    omega: f32,
    segs: []const Seg,
    total_rows: usize,
    cd_mask: CdBatchMask,
) !A {
    if (cd_mask.all) return loop_ops.loopCdHidden(s, x, cd_ref, omega, 0xFFFF_FFFF);
    if (total_rows <= 32) return loop_ops.loopCdHidden(s, x, cd_ref, omega, cd_mask.mask32);
    var sc = Scope.plain(gpa, s);
    defer sc.deinit();
    const n_chunks = (total_rows + 31) / 32;
    const chunks = try gpa.alloc(A, n_chunks);
    defer gpa.free(chunks);
    var ci_idx: usize = 0;
    var c0: usize = 0;
    while (c0 < total_rows) : (c0 += 32) {
        const c1 = @min(total_rows, c0 + 32);
        var chunk_any = false;
        var chunk_all = true;
        var chunk_mask: u32 = 0;
        var r_cur: usize = 0;
        for (segs) |sg| {
            if (sg.ids.len == 0) continue;
            const s_lo = r_cur;
            const s_hi = r_cur + sg.ids.len;
            r_cur = s_hi;
            if (s_hi <= c0 or s_lo >= c1) continue;
            const o_lo = @max(s_lo, c0);
            const o_hi = @min(s_hi, c1);
            if (sg.loop_cd) {
                chunk_any = true;
                for (o_lo..o_hi) |r| chunk_mask |= @as(u32, 1) << @intCast(r - c0);
            } else {
                chunk_all = false;
            }
        }
        const x_chunk = try sc.slice(x, 0, c0, c1);
        if (!chunk_any) {
            chunks[ci_idx] = x_chunk;
        } else {
            const ref_chunk = try sc.slice(cd_ref, 0, c0, c1);
            const mask_arg: u32 = if (chunk_all) 0xFFFF_FFFF else chunk_mask;
            chunks[ci_idx] = try sc.keep(try loop_ops.loopCdHidden(s, x_chunk, ref_chunk, omega, mask_arg));
        }
        ci_idx += 1;
    }
    return sc.out(try sc.concat(chunks[0..ci_idx], 0));
}

/// Runs all backbone layers for a joined multi-request pass, executing the Cooler-native loop core
/// (`entryApply`, per-pass `swapPassRings`, core/coda LoRAs, and per-row masked `loopCdHidden`) when `m.loop != null`.
pub fn runLayersRows(m: *Model, ps: []Pass, segs: []const Seg, joined: *Shared, rows: *JoinedRows, total_rows: usize, first_layer: usize) !void {
    try joined.setBosSegments(m.gpa, m.s, &m.cfg, segs);
    const lp_active = if (m.loop) |lp| (if (lp.depth > 1 or lp.meta.control) lp else null) else null;
    const lp = lp_active orelse {
        for (first_layer..m.cfg.layers) |li| try passLayerRows(m, ps, joined, li, rows, total_rows);
        try drainSpecRingRowsTo(m, ps, joined, rows, total_rows, 1);
        return;
    };
    const cs: usize = lp.meta.core_start;
    const ce: usize = lp.meta.core_end;
    defer {
        dsv41_model.restoreLoopStock(m, lp);
        rows.loop_q = 0;
        m.loop_pass = 0;
    }

    dsv41_model.restoreLoopStock(m, lp);
    rows.loop_q = 0;
    m.loop_pass = 0;
    for (first_layer..cs) |li| try passLayerRows(m, ps, joined, li, rows, total_rows);

    const cd_mask = classifyLoopCd(segs, lp.cd_omega);
    const cd_at: ?usize = if (cd_mask.any) loop_mod.cdRefPass(lp.cd_omega, lp.cd_ref, lp.depth) else null;

    var anchor_x = none;
    var anchor_pre = none;
    var cd_ref = none;
    var prev_pass_x = none;
    defer {
        w_mod.freeHandle(&anchor_x);
        w_mod.freeHandle(&anchor_pre);
        w_mod.freeHandle(&cd_ref);
        w_mod.freeHandle(&prev_pass_x);
    }
    var sels: [store_mod.max_joined_slots]dsv41_model.Selection = undefined;
    var sels_n: usize = 0;
    defer for (sels[0..sels_n]) |*sl| sl.deinit(m.gpa);
    const skip_pass_sel = lp.ring_window > 0 and lp.ring_window <= m.cfg.window;
    const save_coda_sel = lp.needsCodaSelection(&m.cfg);
    var coda_sels: [store_mod.max_joined_slots]dsv41_model.Selection = undefined;
    var coda_sels_n: usize = 0;
    defer for (coda_sels[0..coda_sels_n]) |*sl| sl.deinit(m.gpa);

    const use_fixed = total_rows <= JOINED_NARROW_ROWS and m.activePassFixed() != null;
    const pf_opt: ?*store_mod.PassFixed = if (use_fixed) m.pass_fixed else null;
    const s_state = dsv41_model.stateStream(m);
    const early_exit_eligible = lp.earlyExitActive() and !tp.on() and total_rows >= 1 and total_rows <= loop_mod.early_exit_max_rows;
    var early_exited = false;

    for (0..lp.depth) |q| {
        var pin_anchor: ?JoinedAnchorPin = null;
        if (q == 0 and lp.depth > 1) {
            // Drain older prelude entries down to at most 1 (layer `cs - 1`), leaving `sh.topk`/`sh.cand` exact
            // without a hard queue-empty drain before resident core layer `cs`.
            try drainSpecRingRowsTo(m, ps, joined, rows, total_rows, 1);
            if (!rows.spec_ring.isEmpty() and !moe_mod.residentLayer(m.moeCtx(), cs)) {
                _ = try settleLastRows(m, ps, joined, rows, total_rows);
            }
            if (pf_opt) |pf| {
                anchor_x = try store_mod.pinFixedSlot(&pf.x[rows.x_turn], &pf.anchor_x, rows.x, pf.x_cap, s_state);
                anchor_pre = try store_mod.pinFixedSlot(&pf.cpre[rows.cpre_turn], &pf.anchor_pre, rows.pre, pf.cpre_cap, s_state);
            } else {
                anchor_x = w_mod.handle(rows.x);
                anchor_pre = w_mod.handle(rows.pre);
            }
            if (!skip_pass_sel) {
                for (ps) |*p| {
                    sels[sels_n] = try dsv41_model.Selection.takeFor(m, &p.sh, .anchor);
                    sels_n += 1;
                }
            }
            if (!rows.spec_ring.isEmpty()) pin_anchor = .{ .x = &anchor_x, .pf = pf_opt, .s_state = s_state };
        } else if (q > 0) {
            const e = lp.entries[lp.meta.entryOf(q) - 1];
            try w_mod.applyEntryStream(pf_opt, &rows.x_turn, &rows.x, anchor_x, e, m.s, s_state);
            // `anchor_pre` is immutable across core passes (`pf.anchor_pre` on `use_fixed`); re-aliasing avoids
            // copying `cpre` on every pass while leaving both `pf.cpre[0..1]` sole for layer `cs`.
            w_mod.freeHandle(&rows.pre);
            rows.pre = w_mod.handle(anchor_pre);
            if (sels_n > 0) {
                for (ps, sels[0..sels_n]) |*p, *sl| try sl.put(m, &p.sh);
            }
        }
        rows.loop_q = q;
        m.loop_pass = q;
        dsv41_model.bindCorePass(m, lp, q);
        if (q > 0) {
            for (ps) |*p| {
                dsv41_model.swapPassRings(p.st, lp, q);
                p.sh.loop_window = lp.ring_window;
                p.sh.clearTopkWindowed();
            }
            joined.loop_window = lp.ring_window;
            joined.clearTopkWindowed();
        }
        defer if (q > 0) {
            for (ps) |*p| {
                dsv41_model.swapPassRings(p.st, lp, q);
                p.sh.loop_window = 0;
                p.sh.clearTopkWindowed();
            }
            joined.loop_window = 0;
            joined.clearTopkWindowed();
        };
        for (cs..ce) |li| try passLayerRowsWithAnchor(m, ps, joined, li, rows, total_rows, if (li == cs) pin_anchor else null);
        // Settle core's last layer before `entryApply` / `cd_ref` capture / `loopCdHidden`; skip on the final pass
        // transitioning directly into coda with no LoopCD so coda layer `ce` overlaps route speculation cleanly.
        if (q + 1 < lp.depth or cd_at != null or cd_ref.ctx != null or ce >= m.cfg.layers) {
            _ = try settleLastRows(m, ps, joined, rows, total_rows);
        } else {
            try drainSpecRingRowsTo(m, ps, joined, rows, total_rows, 1);
        }
        if (q == 0 and save_coda_sel) {
            for (ps) |*p| {
                coda_sels[coda_sels_n] = try dsv41_model.Selection.takeFor(m, &p.sh, .coda);
                coda_sels_n += 1;
            }
        }
        if (early_exit_eligible and q >= 1 and q + 1 < lp.depth and prev_pass_x.ctx != null) {
            if (try dsv41_model.convergedRows(rows.x, prev_pass_x, lp.early_exit_cos, m.s)) {
                for (ps) |*p| try dsv41_model.syncSkippedPassRings(p.st, lp, q, p.p0, p.ids.len, s_state);
                if (cd_at != null and lp.cd_ref == .prev) {
                    w_mod.freeHandle(&cd_ref);
                    if (use_fixed) {
                        cd_ref = try store_mod.storeFixed(&m.pass_fixed.?.cd_ref, prev_pass_x, m.pass_fixed.?.x_cap, s_state);
                        w_mod.freeHandle(&prev_pass_x);
                    } else {
                        cd_ref = prev_pass_x;
                        prev_pass_x = none;
                    }
                }
                early_exited = true;
                break;
            }
        }
        if (cd_at) |at| if (at == q) {
            w_mod.freeHandle(&cd_ref);
            cd_ref = if (pf_opt) |pf|
                try store_mod.pinFixedSlot(&pf.x[rows.x_turn], &pf.cd_ref, rows.x, pf.x_cap, s_state)
            else
                w_mod.handle(rows.x);
        };
        if (early_exit_eligible) {
            w_mod.freeHandle(&prev_pass_x);
            if (q + 2 < lp.depth) {
                prev_pass_x = if (use_fixed)
                    try dsv41_model.storeEarlyExitPrev(lp, rows.x, m.pass_fixed.?.x_cap, s_state)
                else
                    w_mod.handle(rows.x);
            }
        }
    }
    if (early_exit_eligible) dsv41_model.recordEarlyExitStep(lp, early_exited);

    if (coda_sels_n > 0) {
        for (ps, coda_sels[0..coda_sels_n]) |*p, *sl| {
            try sl.put(m, &p.sh);
            sl.deinit(m.gpa);
        }
        coda_sels_n = 0;
    }

    if (cd_ref.ctx != null) {
        if (cd_mask.all or total_rows <= 32) {
            const mask_arg: u32 = if (cd_mask.all) 0xFFFF_FFFF else cd_mask.mask32;
            try w_mod.applyLoopCdStream(pf_opt, &rows.x_turn, &rows.x, cd_ref, lp.cd_omega, mask_arg, m.s, s_state);
        } else {
            const next_x = try applyLoopCdRows(m.gpa, m.s, rows.x, cd_ref, lp.cd_omega, segs, total_rows, cd_mask);
            w_mod.freeHandle(&rows.x);
            rows.x = next_x;
        }
    }

    // Release loop anchor/CD/selection/early-exit pins before coda so all fixed loop slots return to sole immediately.
    w_mod.freeHandle(&anchor_x);
    w_mod.freeHandle(&anchor_pre);
    w_mod.freeHandle(&cd_ref);
    w_mod.freeHandle(&prev_pass_x);
    for (sels[0..sels_n]) |*sl| sl.deinit(m.gpa);
    sels_n = 0;

    rows.loop_q = 0;
    m.loop_pass = 0;
    dsv41_model.bindCodaPass(m, lp);
    for (ce..m.cfg.layers) |li| try passLayerRows(m, ps, joined, li, rows, total_rows);
    // Drain older coda entries while coda weights remain bound, leaving at most the final layer for head overlap.
    try drainSpecRingRowsTo(m, ps, joined, rows, total_rows, 1);
}

const JoinedAnchorPin = struct {
    x: *A,
    pf: ?*store_mod.PassFixed,
    s_state: mlx.mlx_stream,

    fn release(self: JoinedAnchorPin) void {
        w_mod.freeHandle(self.x);
    }

    fn repin(self: JoinedAnchorPin, live_x: A, x_turn: u1) !void {
        if (self.pf) |pf| {
            self.x.* = try store_mod.pinFixedSlot(&pf.x[x_turn], &pf.anchor_x, live_x, pf.x_cap, self.s_state);
        } else {
            self.x.* = w_mod.handle(live_x);
        }
    }
};

pub fn canNextSpecRows(m: *const Model, total_rows: usize, li: usize) bool {
    const nxt = li + 1;
    if (nxt >= m.cfg.layers) return false;
    if (m.loop) |lp| {
        if (lp.depth > 1 or lp.meta.control) {
            if (nxt == lp.meta.core_start or nxt == lp.meta.core_end) return false;
        }
    }
    if (dsv41_model.writesSelection(m, nxt)) return false;
    if (moe_mod.residentLayer(m.moeCtx(), nxt)) return false;
    return specEligibleRows(m, total_rows, nxt);
}

/// Layer `li` of a joined forward with overlapped route speculation (`passLayer` over all joined requests): queues
/// layer `li` into `rows.spec_ring` up to `SpecGate.targetDepth()` layers deep, rolling back all newer layers in
/// reverse LIFO order on miss.
pub fn passLayerRows(m: *Model, ps: []Pass, joined: *Shared, li: usize, rows: *JoinedRows, total_rows: usize) !void {
    return passLayerRowsWithAnchor(m, ps, joined, li, rows, total_rows, null);
}

/// Replay rewrites the same rows. The earliest query needs at most window - 1
/// prior rows, so a whole chunk that fits beside them has single-row undo
/// semantics. Undo.takeAt uses its width only to decide whether to save the
/// window. Pending groups, verify buffers and append cursors still need undo.
pub fn joinedUndoWidth(cap: usize, window: usize, rows: usize) usize {
    return if (cap >= window and cap - window >= rows - 1) 1 else rows;
}

fn takeJoinedUndo(m: *Model, p: *Pass, li: usize, fixed: bool) !Undo {
    const window = loop_mod.extraRingWindow(m.cfg.window, p.sh.loop_window);
    const width = joinedUndoWidth(p.st.layers[li].win.cap, window, p.ids.len);
    return Undo.takeAt(&m.cfg, p.st, li, width, m.s, fixed);
}

fn passLayerRowsWithAnchor(m: *Model, ps: []Pass, joined: *Shared, li: usize, rows: *JoinedRows, total_rows: usize, anchor_pin: ?JoinedAnchorPin) !void {
    const mctx = m.moeCtx();
    const eligible = specEligibleRows(m, total_rows, li);
    const is_resident = moe_mod.residentLayer(mctx, li);
    var on = eligible and rows.spec_gate.canSpec(m.route_spec_rebuilds);

    if (dsv41_model.writesSelection(m, li) and rows.spec_ring.len > 1) {
        try drainSpecRingRowsTo(m, ps, joined, rows, total_rows, 1);
        on = eligible and rows.spec_gate.canSpec(m.route_spec_rebuilds);
    }

    // Resident layer following unresolved streamed layer(s): queue resident `li` speculatively behind `li - 1`
    // without draining the GPU queue, then settle `li - 1` (rebuilding `li` and re-pinning `anchor_x` on miss).
    if (!on and is_resident and !rows.spec_ring.isEmpty()) {
        if (rows.spec_ring.len > 1) try drainSpecRingRowsTo(m, ps, joined, rows, total_rows, 1);
        rows.spec_gate.noteResident();
        if (rows.spec_ring.isEmpty()) {
            joined.spec_on = false;
            joined.spec_ride_cb = false;
            joined.visit = dsv41_model.visitOf(m, rows.loop_q, li);
            for (ps) |*p| p.sh.visit = joined.visit;
            _ = try buildLayerRows(m, ps, joined, li, rows);
            return;
        }
        try dsv41_model.ensureFrontSubmitted(m, &rows.spec_ring);
        const use_fixed_undo = rows.spec_ring.acquireFixedUndo();
        var undo_slot_held = use_fixed_undo;
        defer if (undo_slot_held) rows.spec_ring.releaseFixedUndo(true);
        var undos: [spec_undo_cap]Undo = undefined;
        var n_undo: usize = 0;
        defer for (undos[0..n_undo]) |*u| u.deinit();
        std.debug.assert(ps.len <= undos.len);
        for (ps) |*p| {
            undos[n_undo] = try takeJoinedUndo(m, p, li, use_fixed_undo);
            n_undo += 1;
        }
        joined.spec_on = false;
        joined.spec_ride_cb = false;
        joined.visit = dsv41_model.visitOf(m, rows.loop_q, li);
        for (ps) |*p| p.sh.visit = joined.visit;
        _ = try buildLayerRows(m, ps, joined, li, rows);

        var prior = rows.spec_ring.popFront().?;
        var prior_alive = true;
        defer if (prior_alive) prior.deinit();
        const trailing = dsv41_model.bindTrailingCoda(m, prior.u.li);
        defer trailing.end();
        var exact = try moe_mod.settleRecordAt(m.moeCtx(), &prior.u, joined.visit) orelse {
            rows.spec_gate.noteHit();
            return;
        };
        errdefer if (exact.ctx != null) {
            _ = mlx.mlx_array_free(exact);
        };
        for (undos[0..n_undo]) |*un| {
            try un.restore();
            un.deinit();
        }
        n_undo = 0;
        if (undo_slot_held) {
            rows.spec_ring.releaseFixedUndo(true);
            undo_slot_held = false;
        }
        for (ps) |*p| p.sh.clearUnpackedAll();
        if (anchor_pin) |ap| ap.release();
        rows.deinitArrays();
        if (if (total_rows <= JOINED_NARROW_ROWS) m.activePassFixed() else null) |pf| {
            const ex_take = exact;
            exact = none;
            try w_mod.adoptFixedStream(pf, &rows.x_turn, &rows.cpre_turn, &rows.x, &rows.pre, ex_take, w_mod.handle(prior.u.pre), dsv41_model.stateStream(m));
        } else {
            rows.x = exact;
            exact = none;
            rows.pre = w_mod.handle(prior.u.pre);
        }
        if (anchor_pin) |ap| try ap.repin(rows.x, rows.x_turn);
        prior.deinit();
        prior_alive = false;
        rows.spec_gate.noteMiss(m.route_spec_rebuilds);
        try w_mod.submit(rows.x);
        joined.spec_on = false;
        joined.spec_ride_cb = false;
        _ = try buildLayerRows(m, ps, joined, li, rows);
        return;
    }

    if (!on) {
        if (!rows.spec_ring.isEmpty()) _ = try settleLastRows(m, ps, joined, rows, total_rows);
        if (eligible) {
            rows.spec_gate.noteSkipped();
        } else if (is_resident) {
            rows.spec_gate.noteResident();
        }
        joined.spec_on = false;
        joined.spec_ride_cb = false;
        joined.visit = dsv41_model.visitOf(m, rows.loop_q, li);
        for (ps) |*p| p.sh.visit = joined.visit;
        _ = try buildLayerRows(m, ps, joined, li, rows);
        return;
    }

    const max_depth = dsv41_model.maxSpecDepth(m);
    var depth = @min(rows.spec_gate.targetDepth(), max_depth);
    while (rows.spec_ring.len >= JoinedSpecRing.cap or (depth > 1 and rows.spec_ring.len >= depth)) {
        _ = try settleOldestRows(m, ps, joined, rows, total_rows, true);
        on = eligible and rows.spec_gate.canSpec(m.route_spec_rebuilds);
        if (!on) {
            if (!rows.spec_ring.isEmpty()) _ = try settleLastRows(m, ps, joined, rows, total_rows);
            rows.spec_gate.noteSkipped();
            joined.spec_on = false;
            joined.spec_ride_cb = false;
            joined.visit = dsv41_model.visitOf(m, rows.loop_q, li);
            for (ps) |*p| p.sh.visit = joined.visit;
            _ = try buildLayerRows(m, ps, joined, li, rows);
            return;
        }
        depth = @min(rows.spec_gate.targetDepth(), max_depth);
    }

    const cb_stride = rows.spec_gate.cbStride(max_depth);
    const ride_cb = moe_mod.shouldRideSpecCB(cb_stride, rows.spec_ring.cb_batch_pos, canNextSpecRows(m, total_rows, li));

    var undos: [spec_undo_cap]Undo = undefined;
    var n_undo: usize = 0;
    var use_fixed_undo = false;
    var undo_slot_held = false;
    defer for (undos[0..n_undo]) |*u| u.deinit();
    defer if (undo_slot_held) rows.spec_ring.releaseFixedUndo(true);
    if (!rows.spec_ring.isEmpty()) {
        std.debug.assert(ps.len <= undos.len);
        use_fixed_undo = rows.spec_ring.acquireFixedUndo();
        undo_slot_held = use_fixed_undo;
        for (ps) |*p| {
            undos[n_undo] = try takeJoinedUndo(m, p, li, use_fixed_undo);
            n_undo += 1;
        }
    }

    joined.spec_on = true;
    joined.spec_ride_cb = ride_cb;
    joined.visit = dsv41_model.visitOf(m, rows.loop_q, li);
    for (ps) |*p| p.sh.visit = joined.visit;
    const built = try buildLayerRows(m, ps, joined, li, rows);
    joined.spec_ride_cb = false;

    if (built.unres) |u| {
        var entry: JoinedSpecEntry = .{
            .u = u,
            .n_undo = n_undo,
            .uses_fixed_undo = use_fixed_undo,
            .visit = joined.visit,
            .idx_submitted = built.committed,
        };
        @memcpy(entry.undos[0..n_undo], undos[0..n_undo]);
        n_undo = 0;
        undo_slot_held = false;
        rows.spec_ring.push(entry);
        if (built.committed) {
            rows.spec_ring.markAllSubmitted();
        } else {
            rows.spec_ring.cb_batch_pos += 1;
        }
    }

    while (rows.spec_ring.len > depth) {
        _ = try settleOldestRows(m, ps, joined, rows, total_rows, true);
    }
}

const JoinedBuildOut = struct {
    unres: ?Unresolved = null,
    committed: bool = true,
};

/// Layer `li` of a joined forward: each request's own input, then one block over all rows.
fn buildLayerRows(m: *Model, ps: []Pass, joined: *Shared, li: usize, rows: *JoinedRows) !JoinedBuildOut {
    const gpa = m.gpa;
    var sc = m.scope();
    defer sc.deinit();
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    const segs = try gpa.alloc(AttnSeg, ps.len);
    defer gpa.free(segs);
    var row: usize = 0;
    for (ps, segs) |*p, *sg| {
        sg.* = .{ .st = p.st, .p0 = p.p0, .sh = &p.sh, .span = p.span, .row = row, .rows = p.ids.len };
        row += p.ids.len;
    }
    var x = rows.x;
    var pre = rows.pre;
    if (try joinedEngram(&sc, m, ps, rows, li, x)) |written| {
        x = written;
        try captureJoinedTargets(&sc, m, ps, segs, li, x);
    } else if (x.ctx == null or layerTakesOwnInput(m, li)) {
        // layerInput changes x only. Keep the original joined pre across
        // the split, including when fixed storage cannot coalesce slices.
        if (x.ctx != null) {
            pre = try sc.share(pre);
            try rows.split(m, ps);
        }
        const xs = try gpa.alloc(A, ps.len);
        defer gpa.free(xs);
        for (ps, xs) |*p, *xx| {
            try dsv41_model.layerInput(m, p, li, &sc, &ev, false);
            xx.* = p.x;
        }
        x = try sc.concat(xs, 0);
        if (pre.ctx == null) {
            if (li == 0) {
                // startStreams seeds every row with the same stride-zero one-hot vector.
                const seed = try sc.slice(ps[0].cpre, 0, 0, 1);
                pre = try sc.contiguous(try sc.broadcast(seed, &.{ ci(row), ci(m.cfg.hc_mult) }));
            } else {
                // After a CED split each retained token has its own learned HC weights.
                const pres = try gpa.alloc(A, ps.len);
                defer gpa.free(pres);
                for (ps, pres) |p, *pr| pr.* = p.cpre;
                pre = try sc.concat(pres, 0);
            }
        }
        for (ps) |*p| {
            _ = mlx.mlx_array_free(p.x);
            _ = mlx.mlx_array_free(p.cpre);
            p.x = none;
            p.cpre = none;
        }
    } else {
        try captureJoinedTargets(&sc, m, ps, segs, li, x);
    }
    const dst_x: ?A = if (dim(x, 0) <= JOINED_NARROW_ROWS) if (m.activePassFixed()) |pf| pf.x[rows.x_turn ^ 1] else null else null;
    const out = if (rows.wide_block) |block|
        try block(&sc, m, li, x, pre, joined, segs)
    else
        try dsv41_model.blockInto(&sc, m, ps[0].st, li, x, pre, 0, joined, SPAN, null, segs, dst_x);
    var new_unres = joined.spec;
    joined.spec = null;
    errdefer if (new_unres) |*u| u.deinit();
    const joined_width = dim(out.x, 0);
    if (if (joined_width <= JOINED_NARROW_ROWS) m.activePassFixed() else null) |pf| {
        try w_mod.adoptFixedStream(pf, &rows.x_turn, &rows.cpre_turn, &rows.x, &rows.pre, out.x, out.pre, sc.s);
        if (new_unres) |*u| try w_mod.adoptFixedUnresolved(pf, &rows.unres_turn, u, sc.s);
    } else {
        rows.deinitArrays();
        rows.x = out.x;
        rows.pre = out.pre;
    }
    if (new_unres) |u| try ev.append(gpa, u.idx);
    // Match single-pass scheduling using the combined width of the joined requests.
    const streamed = moe_mod.streamsExperts(&m.experts) and !tp.on();
    const core_end = dsv41_model.activeLoopCoreEnd(m);
    if (li > 0 and (tp.on() or if (streamed) moe_mod.residentRidesCB(m.cfg.layers, core_end, li) else dsv41_model.residentRidesCB(m.cfg.layers, li, joined_width)) and moe_mod.residentLayer(m.moeCtx(), li) and new_unres == null) {
        return .{ .unres = null, .committed = false };
    }
    try ev.append(gpa, rows.x);
    try ev.append(gpa, rows.pre);
    for (ps) |*p| {
        try w_mod.appendStateArrays(gpa, &ev, &p.st.layers[li]);
        try w_mod.appendVerifyArrays(gpa, &ev, p.st, li);
    }
    // On Cooler, skip the redundant trailing `asyncEval` when `queueOpaque` already submitted `idx + pred`
    // (`early_submitted`) so MoE(li) coalesces directly into Undo(li+1) + Attn(li+1) + Router(li+1), or when
    // this speculative layer rides an open multi-layer CB (`spec_ride_cb`).
    if (new_unres) |u| {
        if (u.early_submitted or joined.spec_ride_cb) {
            try w_mod.settleEngineArrays(ev.items);
            return .{ .unres = new_unres, .committed = u.early_submitted };
        }
    }
    const vec = mlx.mlx_vector_array_new_data(ev.items.ptr, ev.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try w_mod.asyncEval(vec);
    return .{ .unres = new_unres, .committed = true };
}

/// Joins `advancePass` + `commitMain` across all non-verify passes of `extendRows` so the ~40 MB `ds.main_proj` and
/// every stage `wkv` are read once instead of N times. Returns false to fall back to per-pass `advancePass`.
pub fn commitMainJoined(sc: *Scope, m: *Model, passes: []Pass) !bool {
    const ds = &(m.dspark orelse return false);
    if (passes.len <= 1 or m.trace != null or ds.main_proj.stq == null) return false;
    const c = &m.cfg;
    const n_stages = c.n_mtp;
    for (0..n_stages) |si| if (m.layers[c.layers + si].wkv.stq == null) return false;

    var commit_rows: usize = 0;
    var commit_passes: usize = 0;
    for (passes) |*p| {
        if (p.st.ds.len > 0 and p.st.verify == null) {
            commit_rows += p.ids.len;
            commit_passes += 1;
        }
    }
    if (commit_passes <= 1 or commit_rows > m.maxJoinedRows()) return false;

    // captureJoinedTargets gives consecutive views of each target. Rejoin
    // those views first (Cooler coalesces them without a dispatch), then
    // concatenate features once. Mixed verify batches have gaps in the rows.
    const all_commit = commit_passes == passes.len and m.activePassFixed() == null;
    const parts = try sc.a.alloc(A, commit_passes);
    defer sc.a.free(parts);
    var pi: usize = 0;
    for (passes) |*p| {
        dsv41_model.reportChunk(m, p.ids.len);
        p.st.n = p.p0 + p.ids.len;
        if (all_commit or p.st.ds.len == 0) continue;
        const main_rows = try sc.concat(p.targets[0..c.dspark.n_targets], -1);
        if (p.st.verify) |*v| {
            if (v.mh.ctx != null) _ = mlx.mlx_array_free(v.mh);
            v.mh = none;
            try store_mod.writeFixed(&p.st.verify_mh, main_rows, &.{ ci(p.st.verifySlackRows()), ci(c.dspark.n_targets * c.dim) }, sc.s);
            v.mh = try store_mod.headRows(p.st.verify_mh.?, p.ids.len, sc.s);
        } else {
            parts[pi] = main_rows;
            pi += 1;
        }
    }
    const all_rows = if (all_commit) blk: {
        var targets: [cfg_mod.max_targets]A = undefined;
        for (targets[0..c.dspark.n_targets], 0..) |*target, ti| {
            for (passes, parts) |*p, *part| part.* = p.targets[ti];
            target.* = try sc.concat(parts, 0);
        }
        break :blk try sc.concat(targets[0..c.dspark.n_targets], -1);
    } else try sc.concat(parts, 0);
    const main_x = try sc.rms(try ds.main_proj.apply(sc, all_rows), ds.main_norm, c.eps);
    const fus = dsv41_model.fusedOn(sc, m) and kernels.kvRowFits(c.head_dim);
    const actx = m.attnCtx();
    for (0..n_stages) |si| {
        const ly = &m.layers[c.layers + si];
        const kv_all = try ly.wkv.apply(sc, main_x);
        var r0: usize = 0;
        for (passes) |*p| {
            if (p.st.ds.len == 0 or p.st.verify != null) continue;
            const r1 = r0 + p.ids.len;
            const ring = &p.st.ds[si];
            const kv_mine = try sc.slice(kv_all, 0, r0, r1);
            const pos = try w_mod.posArray(sc, p.p0, p.ids.len, 1);
            if (!(fus and ring.dt == mlx.mlx_array_dtype(kv_mine) and ring.width == c.head_dim and
                try kernels.kvRowRingInPlace(sc, kv_mine, ly.kv_norm, m.rope_plain.freqs, pos, c.rope_dim, c.eps, m.qat_on, ring.buf.array, ring.cap)))
            {
                try ring.write(try mla.windowRow(sc, actx, ly, kv_mine, m.rope_plain.freqs, pos), p.p0, sc.s);
            }
            r0 = r1;
        }
    }
    return true;
}

/// A drafted block: `ids[0]` the token the draft started from and `ids[1..]` its `block` picks; with the heads' rows
/// on the host when asked for (`logits` `[block, vocab]`, the Markov-biased scores each pick came from; `logits_gpu`
/// `[block, vocab]` f32 on GPU for zero-copy stochastic verification; `conf` `[block]`, the confidence head's logit of each).
pub const Draft = types.Draft;

/// What `draft` hands back besides the picks: the confidence logits only (serving), or also the biased scores (tests).
pub const Heads = types.Heads;

pub fn draft(m: *Model, t1: u32, with_heads: bool) !Draft {
    return draftHeads(m, t1, if (with_heads) .full else .none);
}

/// One draft pass for the block `[t1, noise...]` at the positions the request is about to fill: the stages over
/// the windows of committed main rows, the trunk head over the last stage's norm, then the Markov bigram bias chained
/// token to token.
pub fn draftHeads(m: *Model, t1: u32, heads_wanted: Heads) !Draft {
    return draftMeasured(m, t1, heads_wanted, null, null);
}

/// Stochastic drafting parameters for `draftMeasuredSampled`: samples each Markov token `d_k ~ Q_k`
/// using the request's sampling filters and feeds the sampled token into Markov step `k + 1`.
pub const DraftSample = types.DraftSample;

pub fn draftMeasured(m: *Model, t1: u32, heads_wanted: Heads, limit: ?u32, meter: ?*@import("../round_meter.zig").RoundMeter) !Draft {
    return draftMeasuredWith(m, t1, heads_wanted, limit, meter, true);
}

pub fn draftMeasuredSampled(
    m: *Model,
    t1: u32,
    limit: ?u32,
    draft_sample: DraftSample,
    meter: ?*@import("../round_meter.zig").RoundMeter,
) !Draft {
    const exact_f32 = if (w_mod.shared().exact_matmul) mlx.engine.exactF32() else null;
    defer if (exact_f32) |ex| ex.end();
    const width = @min(m.cfg.dspark.block, limit orelse m.cfg.dspark.block);
    transient_peak.begin();
    defer transient_peak.end(.draft, width, null);
    return draftPass(m, t1, .full, width, draft_sample, meter, true);
}

fn draftMeasuredWith(m: *Model, t1: u32, heads_wanted: Heads, limit: ?u32, meter: ?*@import("../round_meter.zig").RoundMeter, warm_engram: bool) !Draft {
    const exact_f32 = if (w_mod.shared().exact_matmul) mlx.engine.exactF32() else null;
    defer if (exact_f32) |ex| ex.end();
    const width = @min(m.cfg.dspark.block, limit orelse m.cfg.dspark.block);
    transient_peak.begin();
    defer transient_peak.end(.draft, width, null);
    return draftPass(m, t1, heads_wanted, width, null, meter, warm_engram);
}

/// Broadcast the projected embedding into every hyper-connection copy before the first draft stage.
pub fn draftStart(sc: *Scope, m: *const Model, emb: A, rows: usize, active: ?@import("../ablation.zig").Active) !A {
    var start = sc.child();
    defer start.deinit();
    const tokens = try projection.write(&start, emb, active);
    const x = try start.contiguous(try start.broadcast(try start.expand(tokens, 1), &.{ ci(rows), ci(m.cfg.hc_mult), ci(m.cfg.dim) }));
    return sc.keep(start.out(x));
}

/// Zero-copy slice read of `ring` for `[lo, hi)` when contiguous (all unwrapped prefixes `n <= cap` and
/// wrap-aligned windows), falling back to `ring.read` (`take`) when wrapped; 100% bit-exact.
fn readStageWindow(ring: *const store_mod.Ring, sc: *Scope, lo: usize, hi: usize) !A {
    if (try mla.stageWindowSliceBounds(ring.cap, lo, hi)) |bounds| {
        return sc.slice(ring.buf.array, 0, bounds.start, bounds.end);
    }
    return ring.read(sc, lo, hi);
}

/// Builds `[rows, hc]` f32 `pre` (`col 0 = 1.0`, others `0.0`) directly from host constants (0 GPU dispatches),
/// falling back to the op chain only for oversized synthetic `rows * hc`.
fn draftPreMatrix(sc: *Scope, rows: usize, hc: usize) !A {
    var host_buf: [JOINED_NARROW_ROWS * 8]f32 = undefined;
    const total = rows * hc;
    if (total <= host_buf.len) {
        mla.fillDraftPreHost(host_buf[0..total], rows, hc);
        return sc.floats(host_buf[0..total], &.{ ci(rows), ci(hc) });
    }
    return sc.broadcast(try sc.astype(try sc.op2(mlx.mlx_equal, try sc.arange(0, hc), try sc.i(0)), .float32), &.{ ci(rows), ci(hc) });
}

pub const markovHeadGathersForTestPtr = types.markovHeadGathersForTestPtr;

/// Whether a DSpark draft with `with_heads` needs the full `[vocab, rank]` `markov_head` on static TP
/// (vocab-sharded, sharded `markov_head`, no `adaptive_modes.full_markov_head`, and `!use_packed`).
pub fn needsFullMarkovHead(m: *const Model, with_heads: bool) bool {
    if (m.adaptive_modes) |am| if (am.full_markov_head.ctx != null) return false;
    if (!m.vocabSharded()) return false;
    const ds = m.dspark orelse return false;
    if (ds.markov_head.ctx == null) return false;
    if (dim(ds.markov_head, 0) != m.localVocab()) return false;
    const fused = m.fused and mlx.streamIsGpu(m.s);
    const use_packed = !with_heads and fused;
    return !use_packed;
}

/// Materializes and caches the full `[vocab, rank]` Markov head once on static TP (`adaptive_modes == null`),
/// preserving `ds.markov_embed`'s dtype (BF16) via `mla.allGatherVocabNative`. Safe only outside Cooler
/// planned/arena execution (`!plan_api.planned()`); subsequent calls return immediately with zero collectives.
pub fn ensureFullMarkovHead(m: *Model) !void {
    if (m.adaptive_modes) |am| if (am.full_markov_head.ctx != null) return;
    if (!m.vocabSharded()) return;
    const ds = &(m.dspark orelse return);
    if (ds.markov_head.ctx == null or dim(ds.markov_head, 0) != m.localVocab()) return;
    const follower = tp.isFollower();
    if (m.full_markov_head_cached and m.full_markov_head_src == ds.markov_head.ctx and (follower or m.full_markov_head != null)) return;
    if (plan_api.planned()) return;

    const wide = mlx.engine.widePhase();
    defer wide.end();
    const cap = mlx.engine.uncapped();
    defer mlx.engine.capped(cap);

    var sc = m.scope();
    defer sc.deinit();
    if (comptime @import("build_options").test_seams) types.markovHeadGathersForTestPtr().* += 1;
    const mh_t = try sc.transpose(ds.markov_head, &.{ 1, 0 });
    const mh_all = try mla.allGatherVocabNative(&sc, mh_t, m.head_plan.?);
    var full = try sc.transpose(mh_all, &.{ 1, 0 });
    if (ds.markov_embed.ctx != null) {
        const target_dt = mlx.mlx_array_dtype(ds.markov_embed);
        if (mlx.mlx_array_dtype(full) != target_dt) full = try sc.astype(full, target_dt);
    }
    full = try sc.contiguous(full);
    try mlx.check(mlx.mlx_array_eval(full));

    m.freeFullMarkovHead();
    m.full_markov_head_src = ds.markov_head.ctx;
    m.full_markov_head_cached = true;
    if (!follower) m.full_markov_head = sc.out(full);
}

fn gatherMarkovHead(sc: *Scope, m: *Model, ds: *const w_mod.DsparkW) !A {
    if (m.adaptive_modes) |am| if (am.full_markov_head.ctx != null) return am.full_markov_head;
    if (!plan_api.planned()) try ensureFullMarkovHead(m);
    if (m.full_markov_head_cached and m.full_markov_head_src == ds.markov_head.ctx) {
        if (tp.isFollower()) return m.full_markov_head orelse ds.markov_head;
        if (m.full_markov_head) |cached| return cached;
    }
    if (comptime @import("build_options").test_seams) types.markovHeadGathersForTestPtr().* += 1;
    const mh_t = try sc.transpose(ds.markov_head, &.{ 1, 0 });
    const mh_all = try mla.allGatherVocabNative(sc, mh_t, m.head_plan.?);
    const full = try sc.transpose(mh_all, &.{ 1, 0 });
    if (ds.markov_embed.ctx != null) {
        const target_dt = mlx.mlx_array_dtype(ds.markov_embed);
        if (mlx.mlx_array_dtype(full) != target_dt) return sc.astype(full, target_dt);
    }
    return full;
}

fn draftPass(
    m: *Model,
    t1: u32,
    heads_wanted: Heads,
    B: u32,
    draft_sample: ?DraftSample,
    meter: ?*@import("../round_meter.zig").RoundMeter,
    warm_engram: bool,
) !Draft {
    const gpa = m.gpa;
    const saved_profile = m.profile;
    m.profile = null;
    defer m.profile = saved_profile;
    const wide_draft = B > @as(u32, @intCast(exl3.project_rows.PROJECT_ROWS_MAX));
    const armed = if (wide_draft) m.arm(.rows) else null;
    defer if (armed) |a| a.end();
    // Solo draft logits only feed argmax + confidences (verified by the target pass):
    // keep B <= 8 (including Stock B=5 and ladder rungs 2/5/8) on folded-NAX lm_head +
    // shared_nax + linearGeo, and arm `.rows` + `lm_head_nax` only past `PROJECT_ROWS_MAX = 8`
    // so B = 9..15 stay on 1x NAX instead of falling into `Arm.gemm` (matching `draftBatch`).
    if (wide_draft) m.rows.lm_head_nax = true;
    const with_conf = heads_wanted != .none;
    const with_heads = heads_wanted == .full or draft_sample != null;
    const c = &m.cfg;
    const st = try dsv41_model.ensureState(m);
    const n = st.n;
    const ds = &(m.dspark orelse return error.Dsv41NoDspark);
    const t1_i32 = try types.validateTokenId(t1, c.vocab);
    var in: [cfg_mod.max_block]i32 = undefined;
    for (in[0..B], 0..) |*v, k| v.* = if (k == 0) t1_i32 else try types.validateTokenId(c.dspark.noise_id, c.vocab);
    if (warm_engram and saved_profile == null) {
        dsv41_model.warmDraftEngram(m, st, t1);
    } else {
        m.dropDraftEngramWarm();
    }
    errdefer m.dropDraftEngramWarm();
    var sc = m.scope();
    defer sc.deinit();
    const hc = c.hc_mult;
    const emb = try m.embed.rows(&sc, try sc.ints(in[0..B], &.{ci(B)}), m.act);
    var x = try draftStart(&sc, m, emb, B, st.ablation);
    var pre = try draftPreMatrix(&sc, B, hc);
    var dummy = try Shared.init(gpa, 1);
    defer dummy.deinit(gpa);
    const window = @min(c.window, n);
    for (0..c.n_mtp) |si| {
        const keys = try readStageWindow(&st.ds[si], &sc, n - window, n);
        const out = try dsv41_model.block(&sc, m, st, c.layers + si, x, pre, n, &dummy, SPAN, .{ .keys = keys }, &.{});
        x = try sc.keep(out.x);
        pre = try sc.keep(out.pre);
        if (meter) |timing| {
            if (timing.fence_draft) try evalAll(&.{ x, pre });
            timing.mark(.stage);
        }
    }
    if (m.skip_head and !m.vocabSharded()) {
        try evalAll(&.{ x, pre });
        return .{ .gpa = gpa, .ids = &.{}, .logits = &.{}, .conf = &.{} };
    }
    const hout = try w_mod.hcCollapse(&sc, x, pre); // [B, dim]
    const local_logits = try m.head.apply(&sc, try sc.astype(try sc.rms(hout, ds.norm, c.eps), .float32)); // [B, local_vocab] f32
    const sharded = m.vocabSharded();
    const markov_sharded = sharded and dim(ds.markov_head, 0) == m.localVocab();
    const fused = dsv41_model.fusedOn(&sc, m);
    const use_packed = sharded and markov_sharded and !with_heads and fused;
    const mhead = if (markov_sharded and !use_packed) try gatherMarkovHead(&sc, m, ds) else ds.markov_head;
    const logits = if (sharded and !use_packed) try mla.allGatherVocab(&sc, local_logits, m.head_plan.?) else local_logits;
    if (sharded and !use_packed and (m.skip_head or tp.isFollower())) {
        try evalAll(&.{ logits, mhead });
        return .{ .gpa = gpa, .ids = &.{}, .logits = &.{}, .conf = &.{} };
    }
    if (meter) |timing| {
        if (timing.fence_draft) try evalAll(&.{logits});
        timing.mark(.head);
    }
    var cur = try sc.reshape(try sc.i(t1_i32), &.{1});
    var picks: [cfg_mod.max_block]A = undefined;
    var rows: [cfg_mod.max_block]A = undefined;
    var confs: [cfg_mod.max_block]A = undefined;
    const gpu_sample = mlx.streamIsGpu(sc.s) and sampler_draw.fits(1, .float32);
    const fixed_blocks: *[2]?A = if (m.bound) |r| &r.logits_fixed else &m.logits_fixed;
    const can_use_fixed = fixed_blocks[0] != null and m.logits_rows > 0 and B <= @as(usize, @intCast(m.logits_rows));
    const keep_gpu_heads = draft_sample != null and gpu_sample and (!plan_api.planned() or can_use_fixed);
    const fused_mask: ?A = if (draft_sample) |dsamp|
        if (fused and gpu_sample and keep_gpu_heads)
            if (dsamp.sampling.suppress_mask) |mask|
                if (mask.ctx != null and mlx.mlx_array_dtype(mask) == .bool_ and mlx.mlx_array_size(mask) == c.vocab) mask else null
            else
                null
        else
            null
    else
        null;
    const neg_inf = if (draft_sample) |dsamp|
        (if (dsamp.sampling.suppress_mask != null and fused_mask == null) try sc.f(-std.math.inf(f32)) else none)
    else
        none;
    const want_host_heads = (heads_wanted == .full and draft_sample == null) or (draft_sample != null and !keep_gpu_heads);
    for (0..B) |k| {
        if (draft_sample) |dsamp| {
            const row = if (fused) blk: {
                const step = if (fused_mask) |mask|
                    try kernels.markovRowMasked(&sc, logits, mhead, ds.markov_embed, cur, hout, ds.conf, k, mask)
                else
                    try kernels.markovRow(&sc, logits, mhead, ds.markov_embed, cur, hout, ds.conf, k);
                if (with_conf) confs[k] = step.conf;
                break :blk step.row;
            } else blk: {
                const me = try sc.astype(try sc.take(ds.markov_embed, cur, 0), .float32);
                const r = try sc.add(try sc.slice(logits, 0, k, k + 1), try sc.matmul(me, try sc.t2(try sc.astype(mhead, .float32))));
                if (with_conf) confs[k] = try sc.matmul(try sc.concat(&.{ try sc.slice(try sc.astype(hout, .float32), 0, k, k + 1), me }, -1), try sc.t2(ds.conf));
                break :blk r;
            };
            if (gpu_sample) {
                const row_for_draw = if (fused_mask != null) row else if (dsamp.sampling.suppress_mask) |mask| blk: {
                    const row3d = try sc.reshape(row, &.{ 1, 1, ci(c.vocab) });
                    const masked3d = try sc.where(mask, neg_inf, row3d);
                    break :blk try sc.reshape(masked3d, &.{ 1, ci(c.vocab) });
                } else row;
                // Keep suppress-masked rows on GPU so `sampler_draw.rejectionVerdict` reads pre-masked `d_logits` directly.
                rows[k] = if (keep_gpu_heads) row_for_draw else row;
                const key_k = random.drawKey(dsamp.draw_root ^ spec_commit.DRAFT_DRAW_SALT, dsamp.draw_base +% k);
                const drawn = try sc.keep(try sampler_draw.rows(
                    row_for_draw,
                    dsamp.sampling.temperature,
                    dsamp.sampling.top_p,
                    dsamp.sampling.top_k,
                    dsamp.sampling.min_p,
                    &.{key_k},
                    sc.s,
                ));
                cur = try sc.astype(drawn, .int32);
            } else {
                rows[k] = row;
                const row_host = try sc_mod.hostResultF32(row);
                const mask_host: ?[]const bool = if (dsamp.sampling.suppress_mask) |mask| blk: {
                    const p = mlx.mlx_array_data_bool(mask) orelse blk2: {
                        try mlx.check(mlx.mlx_array_eval(mask));
                        break :blk2 mlx.mlx_array_data_bool(mask);
                    };
                    break :blk if (p) |ptr| ptr[0..@min(mlx.mlx_array_size(mask), c.vocab)] else null;
                } else null;
                const tok = try spec_commit.sampleFromLogits(gpa, row_host[0..c.vocab], mask_host, dsamp.sampling, dsamp.draw_root, dsamp.draw_base +% k);
                cur = try sc.ints(&.{@intCast(tok)}, &.{1});
            }
            picks[k] = cur;
            continue;
        }
        if (use_packed) {
            const step = try kernels.markovStepPack(&sc, logits, ds.markov_head, ds.markov_embed, cur, hout, ds.conf, k, m.vocab_lo);
            const gathered = try tp.allGather(&sc, step.packed_pair);
            cur = try kernels.markovPickGlobal(&sc, gathered);
            if (with_conf) confs[k] = step.conf;
            picks[k] = cur;
            continue;
        }
        if (fused) {
            const step = try kernels.markovStepWith(&sc, logits, mhead, ds.markov_embed, cur, hout, ds.conf, k, with_heads);
            rows[k] = step.row;
            if (with_conf) confs[k] = step.conf;
            cur = step.pick;
            picks[k] = cur;
            continue;
        }
        const me = try sc.astype(try sc.take(ds.markov_embed, cur, 0), .float32); // [1, rank]
        const row = try sc.add(try sc.slice(logits, 0, k, k + 1), try sc.matmul(me, try sc.t2(try sc.astype(mhead, .float32))));
        rows[k] = row;
        if (with_conf) confs[k] = try sc.matmul(try sc.concat(&.{ try sc.slice(try sc.astype(hout, .float32), 0, k, k + 1), me }, -1), try sc.t2(ds.conf));
        var am = mlx.mlx_array_new();
        cur = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_argmax_axis(&am, row, -1, false, sc.s), &am), &.{1}), .int32);
        picks[k] = cur;
    }
    // Evaluate per-step pick/conf/row outputs directly without concatenating tiny scalars on GPU;
    // keep a single `[B, vocab]` GPU concat only when `keep_gpu_heads` exports `out.logits_gpu`.
    const heads = if (keep_gpu_heads) try sc.concat(rows[0..B], 0) else none;
    var eval_buf: [cfg_mod.max_block * 3 + 1]A = undefined;
    var n_eval: usize = 0;
    for (picks[0..B]) |p| {
        eval_buf[n_eval] = p;
        n_eval += 1;
    }
    if (with_conf) {
        for (confs[0..B]) |cf| {
            eval_buf[n_eval] = cf;
            n_eval += 1;
        }
    }
    if (want_host_heads) {
        for (rows[0..B]) |rw| {
            eval_buf[n_eval] = rw;
            n_eval += 1;
        }
    }
    const timed_pick = if (meter) |timing| timing.fence_draft else false;
    if (meter) |timing| if (!timed_pick) timing.mark(.markov);
    var out: Draft = .{ .gpa = gpa, .ids = &.{}, .logits = &.{}, .logits_gpu = none, .conf = &.{} };
    errdefer out.deinit();
    if (keep_gpu_heads and can_use_fixed) {
        const turn_ptr: *u1 = if (m.bound) |r| &r.logits_turn else &m.logits_turn;
        const turn = try store_mod.pickSolePair(fixed_blocks, turn_ptr, sc.s);
        const out_blk = &fixed_blocks[turn];
        try store_mod.writeFixed(out_blk, heads, &.{ m.logits_rows, @intCast(c.vocab) }, sc.s);
        var view = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, out_blk.*.?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(B), @intCast(c.vocab) }, 2, &[_]c_int{ 1, 1 }, 2, sc.s));
        // Settle picks, `view`, and confidences in one call after queuing `writeFixed` (on Cooler `landed` settles `heads` eagerly).
        eval_buf[n_eval] = view;
        n_eval += 1;
        try evalAll(eval_buf[0..n_eval]);
        out.logits_gpu = view;
    } else {
        if (keep_gpu_heads) {
            eval_buf[n_eval] = heads;
            n_eval += 1;
        }
        try evalAll(eval_buf[0..n_eval]);
        if (keep_gpu_heads) out.logits_gpu = sc.out(heads);
    }
    if (meter) |timing| if (timed_pick) timing.mark(.markov);
    out.ids = try gpa.alloc(u32, B + 1);
    out.ids[0] = t1;
    for (picks[0..B], out.ids[1..]) |p, *o| {
        const ph = try mlx.hostResult(i32, p, @intCast(c.vocab));
        o.* = @intCast(ph[0]);
    }
    out.logits = try gpa.alloc(f32, if (want_host_heads) B * c.vocab else 0);
    out.conf = try gpa.alloc(f32, if (with_conf) B else 0);
    if (want_host_heads) {
        for (rows[0..B], 0..) |rw, k| {
            const rh = try mlx.hostResult(f32, rw, null);
            @memcpy(out.logits[k * c.vocab .. (k + 1) * c.vocab], rh[0..c.vocab]);
        }
    }
    if (with_conf) {
        for (confs[0..B], out.conf) |cf, *dst_c| {
            const ch = try mlx.hostResult(f32, cf, null);
            dst_c.* = ch[0];
        }
    }
    return out;
}

/// Active requests stay in slot order. Each surviving lane advances one
/// row in its original request-major logit span at each Markov depth.
pub const MarkovBatch = struct {
    slots: [store_mod.max_joined_slots]usize = undefined,
    indices: [store_mod.max_joined_slots]i32 = undefined,
    len: usize,
    depth: usize = 0,

    pub fn init(widths: []const u32) MarkovBatch {
        var batch = MarkovBatch{ .len = widths.len };
        var offset: i32 = 0;
        for (widths, 0..) |width, i| {
            batch.slots[i] = i;
            batch.indices[i] = offset;
            offset += @intCast(width);
        }
        return batch;
    }

    pub fn rows(self: *const MarkovBatch) []const i32 {
        return self.indices[0..self.len];
    }

    pub fn advance(self: *MarkovBatch, widths: []const u32) void {
        self.depth += 1;
        var next: usize = 0;
        for (0..self.len) |a| {
            const i = self.slots[a];
            if (widths[i] <= self.depth) continue;
            self.slots[next] = i;
            self.indices[next] = self.indices[a] + 1;
            next += 1;
        }
        self.len = next;
    }
};

/// Batched DSpark draft across `reqs.len` concurrent requests in ONE joined pass through the DSpark stages and ONE
/// shared `m.head.apply` (reading the ~1.2 GB LM head once instead of N times), with ONE GPU wait for all drafts.
/// Each request `i` drafts `widths[i]` tokens starting from `t1s[i]` (`sum(widths) <= maxJoinedRows()`).
pub fn draftBatch(
    m: *Model,
    reqs: []const *Request,
    t1s: []const u32,
    widths: []const u32,
    heads_wanted: Heads,
    out_drafts: []Draft,
) !void {
    const n_reqs = reqs.len;
    if (n_reqs == 0 or t1s.len != n_reqs or widths.len != n_reqs or out_drafts.len != n_reqs) return error.Dsv41RowsWidth;
    if (n_reqs == 1) {
        const scope = try dsv41_model.enterForward(m, reqs[0]);
        defer scope.endForward();
        out_drafts[0] = try draftMeasuredWith(m, t1s[0], heads_wanted, widths[0], null, false);
        return;
    }
    const exact_f32 = if (w_mod.shared().exact_matmul) mlx.engine.exactF32() else null;
    defer if (exact_f32) |ex| ex.end();
    m.dropDraftEngramWarm();
    const c = &m.cfg;
    const ds = &(m.dspark orelse return error.Dsv41NoDspark);
    const cap = m.servedJoinedRows();
    var total_b: usize = 0;
    var rows_usize: [store_mod.max_joined_slots]usize = undefined;
    if (n_reqs > rows_usize.len or n_reqs > store_mod.joinedSlotsCap()) return error.Dsv41RowsWidth;
    for (reqs, widths, 0..) |req, b, i| {
        if (b == 0 or b > c.dspark.block) return error.Dsv41RowsWidth;
        if (req.state == null) return error.Dsv41NoLiveState;
        rows_usize[i] = b;
        total_b += b;
    }
    var variants: [store_mod.max_joined_slots]projection.Span = undefined;
    for (reqs, widths, 0..) |r, width, i| variants[i] = .{ .active = r.ablation, .rows = width };
    const previous = projection.shared().spans;
    projection.shared().spans = variants[0..reqs.len];
    defer projection.shared().spans = previous;
    if (total_b == 0 or total_b > cap or total_b > JOINED_NARROW_ROWS) return error.Dsv41RowsWidth;

    const gpa = m.gpa;
    const saved_profile = m.profile;
    m.profile = null;
    defer m.profile = saved_profile;
    const armed = m.arm(.rows);
    defer armed.end();
    // Draft batch logits only feed argmax + confidences (verified by the target pass);
    // at > 8 rows use 1x NAX on lm_head instead of 2x SIMD split + concat.
    m.rows.lm_head_nax = true;
    transient_peak.begin();
    defer transient_peak.end(.draft, total_b, null);

    const with_conf = heads_wanted != .none;
    const with_heads = heads_wanted == .full;
    const hc = c.hc_mult;
    var sc = m.scope();
    defer sc.deinit();

    var in_ids: [JOINED_NARROW_ROWS]i32 = undefined;
    var pos_host: [JOINED_NARROW_ROWS]i32 = undefined;
    var off: usize = 0;
    for (reqs, t1s, widths) |req, t1, b| {
        const p0 = req.state.?.n;
        for (0..b) |k| {
            in_ids[off] = try types.validateTokenId(if (k == 0) t1 else c.dspark.noise_id, c.vocab);
            pos_host[off] = @intCast(p0 + k);
            off += 1;
        }
    }
    const pos_all = try sc.ints(pos_host[0..total_b], &.{ci(total_b)});
    const emb = try m.embed.rows(&sc, try sc.ints(in_ids[0..total_b], &.{ci(total_b)}), m.act);
    var x = try draftStart(&sc, m, emb, total_b, null);
    var pre = try draftPreMatrix(&sc, total_b, hc);
    var dummy = try Shared.init(gpa, 1);
    defer dummy.deinit(gpa);

    var stage_keys: [store_mod.max_joined_slots]A = undefined;
    var stage_p0s: [store_mod.max_joined_slots]usize = undefined;
    for (reqs, 0..) |req, i| stage_p0s[i] = req.state.?.n;
    for (0..c.n_mtp) |si| {
        for (reqs, 0..) |req, i| {
            const st_i = &req.state.?;
            const win = @min(c.window, st_i.n);
            stage_keys[i] = try readStageWindow(&st_i.ds[si], &sc, st_i.n - win, st_i.n);
        }
        const out = try dsv41_model.block(&sc, m, &reqs[0].state.?, c.layers + si, x, pre, 0, &dummy, SPAN, .{
            .batch = .{ .keys = stage_keys[0..n_reqs], .rows = rows_usize[0..n_reqs], .p0s = stage_p0s[0..n_reqs], .pos = pos_all },
        }, &.{});
        x = try sc.keep(out.x);
        pre = try sc.keep(out.pre);
    }

    if (m.skip_head and !m.vocabSharded()) {
        try evalAll(&.{ x, pre });
        for (out_drafts[0..n_reqs]) |*d| d.* = .{ .gpa = gpa, .ids = &.{}, .logits = &.{}, .conf = &.{} };
        return;
    }
    const hout = try w_mod.hcCollapse(&sc, x, pre); // [total_b, dim]
    const local_logits = try m.head.apply(&sc, try sc.astype(try sc.rms(hout, ds.norm, c.eps), .float32)); // [total_b, local_vocab] f32
    const sharded = m.vocabSharded();
    const markov_sharded = sharded and dim(ds.markov_head, 0) == m.localVocab();
    const fused = dsv41_model.fusedOn(&sc, m);
    const use_packed = sharded and markov_sharded and !with_heads and fused;
    const mhead = if (markov_sharded and !use_packed) try gatherMarkovHead(&sc, m, ds) else ds.markov_head;
    const logits = if (sharded and !use_packed) try mla.allGatherVocab(&sc, local_logits, m.head_plan.?) else local_logits;
    if (sharded and !use_packed and (m.skip_head or tp.isFollower())) {
        try evalAll(&.{ logits, mhead });
        for (out_drafts[0..n_reqs]) |*d| d.* = .{ .gpa = gpa, .ids = &.{}, .logits = &.{}, .conf = &.{} };
        return;
    }

    // Collect chunked pick / conf / head outputs directly (0 per-element slices or `copy_into` GPU concats)
    // and scatter into `out_drafts` on host after ONE shared `evalAll`.
    const DraftChunk = struct {
        arr: A,
        depth: u16,
        off: u16,
        len: u16,
    };
    const DraftChunkList = struct {
        chunks: [JOINED_NARROW_ROWS]DraftChunk = undefined,
        slots: [JOINED_NARROW_ROWS]u16 = undefined,
        n_chunks: usize = 0,
        n_slots: usize = 0,

        fn pushMany(self: *@This(), arr: A, depth: u16, slot_slice: []const usize) void {
            self.chunks[self.n_chunks] = .{ .arr = arr, .depth = depth, .off = @intCast(self.n_slots), .len = @intCast(slot_slice.len) };
            self.n_chunks += 1;
            for (slot_slice) |slot| {
                self.slots[self.n_slots] = @intCast(slot);
                self.n_slots += 1;
            }
        }

        fn pushOne(self: *@This(), arr: A, depth: u16, slot: u16) void {
            self.chunks[self.n_chunks] = .{ .arr = arr, .depth = depth, .off = @intCast(self.n_slots), .len = 1 };
            self.n_chunks += 1;
            self.slots[self.n_slots] = slot;
            self.n_slots += 1;
        }
    };
    var picks: DraftChunkList = .{};
    var confs: DraftChunkList = .{};
    var heads: DraftChunkList = .{};

    const can_batch_markov = fused and n_reqs >= 2 and n_reqs <= store_mod.max_joined_slots and dim(mhead, 1) >= 1 and dim(mhead, 1) <= 256;
    if (can_batch_markov) {
        var batch = MarkovBatch.init(widths);
        var first: [store_mod.max_joined_slots]i32 = undefined;
        for (t1s, 0..) |t1, i| first[i] = @intCast(t1);
        var prevs = try sc.ints(first[0..n_reqs], &.{ci(n_reqs)});
        const max_markov_chunks = (store_mod.max_joined_slots + 7) / 8;
        while (batch.len > 0) {
            const count = batch.len;
            const depth_u16: u16 = @intCast(batch.depth);
            var prev_slots_buf: [store_mod.max_joined_slots]usize = undefined;
            @memcpy(prev_slots_buf[0..count], batch.slots[0..count]);
            const active_rows = batch.rows();
            var single_pick: A = none;
            var depth_pick_chunks: [max_markov_chunks]A = undefined;
            var n_depth_pick_chunks: usize = 0;
            var chunk_off: usize = 0;
            if (use_packed) {
                var packed_chunks: [max_markov_chunks]A = undefined;
                var n_chunks: usize = 0;
                while (chunk_off < count) {
                    const chunk = @min(@as(usize, 8), count - chunk_off);
                    const chunk_rows = active_rows[chunk_off .. chunk_off + chunk];
                    const chunk_prevs = if (chunk_off == 0 and chunk == count) prevs else try sc.slice(prevs, 0, chunk_off, chunk_off + chunk);
                    const step = if (chunk == 1)
                        try kernels.markovStepPack(&sc, logits, ds.markov_head, ds.markov_embed, chunk_prevs, hout, ds.conf, @intCast(chunk_rows[0]), m.vocab_lo)
                    else
                        try kernels.markovStepPackBatch(&sc, logits, ds.markov_head, ds.markov_embed, chunk_prevs, hout, ds.conf, chunk_rows, m.vocab_lo);
                    packed_chunks[n_chunks] = step.packed_pair;
                    n_chunks += 1;
                    if (with_conf) confs.pushMany(step.conf, depth_u16, prev_slots_buf[chunk_off .. chunk_off + chunk]);
                    chunk_off += chunk;
                }
                const packed_all = if (n_chunks == 1) packed_chunks[0] else try sc.concat(packed_chunks[0..n_chunks], 0);
                const gathered = try tp.allGather(&sc, packed_all);
                const step_pick = if (count == 1)
                    try kernels.markovPickGlobal(&sc, gathered)
                else
                    try kernels.markovPickGlobalBatch(&sc, gathered, count);
                single_pick = step_pick;
                picks.pushMany(step_pick, depth_u16, prev_slots_buf[0..count]);
            } else {
                while (chunk_off < count) {
                    const chunk = @min(@as(usize, 8), count - chunk_off);
                    const chunk_rows = active_rows[chunk_off .. chunk_off + chunk];
                    const chunk_prevs = if (chunk_off == 0 and chunk == count) prevs else try sc.slice(prevs, 0, chunk_off, chunk_off + chunk);
                    const step = if (chunk == 1)
                        try kernels.markovStepWith(&sc, logits, mhead, ds.markov_embed, chunk_prevs, hout, ds.conf, @intCast(chunk_rows[0]), with_heads)
                    else
                        try kernels.markovStepBatch(&sc, logits, mhead, ds.markov_embed, chunk_prevs, hout, ds.conf, chunk_rows, with_heads);
                    if (chunk_off == 0 and chunk == count) single_pick = step.pick;
                    depth_pick_chunks[n_depth_pick_chunks] = step.pick;
                    n_depth_pick_chunks += 1;
                    const c_slots = prev_slots_buf[chunk_off .. chunk_off + chunk];
                    picks.pushMany(step.pick, depth_u16, c_slots);
                    if (with_heads) heads.pushMany(step.row, depth_u16, c_slots);
                    if (with_conf) confs.pushMany(step.conf, depth_u16, c_slots);
                    chunk_off += chunk;
                }
            }
            batch.advance(widths);
            if (batch.len != 0) {
                const depth_picks = if (single_pick.ctx != null)
                    single_pick
                else if (n_depth_pick_chunks == 1)
                    depth_pick_chunks[0]
                else
                    try sc.concat(depth_pick_chunks[0..n_depth_pick_chunks], 0);
                if (batch.len == count) {
                    prevs = depth_picks;
                } else {
                    var keep_lanes: [store_mod.max_joined_slots]i32 = undefined;
                    switch (mla.planSurvivingLanes(prev_slots_buf[0..count], batch.slots[0..batch.len], keep_lanes[0..batch.len])) {
                        .slice => |sp| prevs = try sc.slice(depth_picks, 0, sp.lo, sp.hi),
                        .take => |len| prevs = try sc.take(depth_picks, try sc.ints(keep_lanes[0..len], &.{ci(len)}), 0),
                    }
                }
            }
        }
    } else {
        var r0: usize = 0;
        for (t1s, widths, 0..) |t1, b, slot_i| {
            const r1 = r0 + b;
            const lg_i = try sc.slice(logits, 0, r0, r1);
            const h_i = try sc.slice(hout, 0, r0, r1);
            var cur = try sc.reshape(try sc.i(@intCast(t1)), &.{1});
            for (0..b) |k| {
                const depth_u16: u16 = @intCast(k);
                const slot_u16: u16 = @intCast(slot_i);
                if (use_packed) {
                    const step = try kernels.markovStepPack(&sc, lg_i, ds.markov_head, ds.markov_embed, cur, h_i, ds.conf, k, m.vocab_lo);
                    const gathered = try tp.allGather(&sc, step.packed_pair);
                    cur = try kernels.markovPickGlobal(&sc, gathered);
                    if (with_conf) confs.pushOne(step.conf, depth_u16, slot_u16);
                    picks.pushOne(cur, depth_u16, slot_u16);
                    continue;
                }
                if (fused) {
                    const step = try kernels.markovStepWith(&sc, lg_i, mhead, ds.markov_embed, cur, h_i, ds.conf, k, with_heads);
                    if (with_heads) heads.pushOne(step.row, depth_u16, slot_u16);
                    if (with_conf) confs.pushOne(step.conf, depth_u16, slot_u16);
                    cur = step.pick;
                    picks.pushOne(cur, depth_u16, slot_u16);
                } else {
                    const me = try sc.astype(try sc.take(ds.markov_embed, cur, 0), .float32);
                    const row = try sc.add(try sc.slice(lg_i, 0, k, k + 1), try sc.matmul(me, try sc.t2(try sc.astype(mhead, .float32))));
                    if (with_heads) heads.pushOne(row, depth_u16, slot_u16);
                    if (with_conf) {
                        const cf = try sc.matmul(try sc.concat(&.{ try sc.slice(try sc.astype(h_i, .float32), 0, k, k + 1), me }, -1), try sc.t2(ds.conf));
                        confs.pushOne(cf, depth_u16, slot_u16);
                    }
                    var am = mlx.mlx_array_new();
                    cur = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_argmax_axis(&am, row, -1, false, sc.s), &am), &.{1}), .int32);
                    picks.pushOne(cur, depth_u16, slot_u16);
                }
            }
            r0 = r1;
        }
    }

    // Evaluate once for the entire group with zero GPU `copy_into` scalar concats.
    // `hostResult` preserves dry-plan readbacks without another `array_eval` / `evalPoint` per output.
    var eval_buf: [JOINED_NARROW_ROWS * 3]A = undefined;
    var n_eval: usize = 0;
    for (picks.chunks[0..picks.n_chunks]) |ch| {
        eval_buf[n_eval] = ch.arr;
        n_eval += 1;
    }
    if (with_heads) {
        for (heads.chunks[0..heads.n_chunks]) |ch| {
            eval_buf[n_eval] = ch.arr;
            n_eval += 1;
        }
    }
    if (with_conf) {
        for (confs.chunks[0..confs.n_chunks]) |ch| {
            eval_buf[n_eval] = ch.arr;
            n_eval += 1;
        }
    }
    try evalAll(eval_buf[0..n_eval]);

    var filled: usize = 0;
    errdefer for (out_drafts[0..filled]) |*d| d.deinit();
    for (t1s, widths, out_drafts) |t1, b, *dst| {
        var d: Draft = .{ .gpa = gpa, .ids = &.{}, .logits = &.{}, .conf = &.{} };
        errdefer d.deinit();
        d.ids = try gpa.alloc(u32, b + 1);
        d.ids[0] = t1;
        d.logits = try gpa.alloc(f32, if (with_heads) b * c.vocab else 0);
        d.conf = try gpa.alloc(f32, if (with_conf) b else 0);
        dst.* = d;
        filled += 1;
    }

    for (picks.chunks[0..picks.n_chunks]) |ch| {
        const vals = try mlx.hostResult(i32, ch.arr, @intCast(c.vocab));
        const depth: usize = ch.depth;
        for (picks.slots[ch.off .. ch.off + ch.len], 0..) |slot, a| {
            out_drafts[slot].ids[1 + depth] = @intCast(vals[a]);
        }
    }
    if (with_heads) {
        for (heads.chunks[0..heads.n_chunks]) |ch| {
            const vals = try mlx.hostResult(f32, ch.arr, null);
            const depth: usize = ch.depth;
            for (heads.slots[ch.off .. ch.off + ch.len], 0..) |slot, a| {
                @memcpy(
                    out_drafts[slot].logits[depth * c.vocab .. (depth + 1) * c.vocab],
                    vals[a * c.vocab .. (a + 1) * c.vocab],
                );
            }
        }
    }
    if (with_conf) {
        for (confs.chunks[0..confs.n_chunks]) |ch| {
            const vals = try mlx.hostResult(f32, ch.arr, null);
            const depth: usize = ch.depth;
            for (confs.slots[ch.off .. ch.off + ch.len], 0..) |slot, a| {
                out_drafts[slot].conf[depth] = vals[a];
            }
        }
    }
}

fn initVerify(gpa: std.mem.Allocator, st: *const State, nl: usize, rows: usize) !Verify {
    const comp_used = try gpa.alloc(usize, nl);
    errdefer gpa.free(comp_used);
    const idx_used = try gpa.alloc(usize, nl);
    errdefer gpa.free(idx_used);
    const pend_kv = try gpa.alloc(A, nl);
    errdefer gpa.free(pend_kv);
    const pend_gate = try gpa.alloc(A, nl);
    errdefer gpa.free(pend_gate);
    for (st.layers, 0..) |*ls, li| {
        comp_used[li] = if (ls.comp) |r| r.used else 0;
        idx_used[li] = if (ls.idx_k) |r| r.used else 0;
        pend_kv[li] = none;
        pend_gate[li] = none;
    }
    return .{
        .n0 = st.n,
        .rows = rows,
        .comp_used = comp_used,
        .idx_used = idx_used,
        .pend_kv = pend_kv,
        .pend_gate = pend_gate,
    };
}

/// Opens a verify snapshot on `st` before a multi-row verify forward (no-op when `rows <= 1`).
pub fn beginVerifyState(m: *Model, st: *State, rows: usize) !void {
    if (st.verify != null) return error.Dsv41VerifyOpen;
    if (rows <= 1) return;
    if (rows > m.verifySlack() or (st.layers.len > 0 and st.layers[0].win.cap < m.cfg.window + rows - 1) or
        (st.extra_rings.len > 0 and st.extra_rings[0].win.cap < m.extraRingWindow() + rows - 1)) return error.Dsv41VerifyTooWide;
    st.verify = try initVerify(m.gpa, st, m.cfg.layers, rows);
    errdefer st.dropVerify();
    try st.initVerifyExtra(dsv41_model.stateStream(m));
}

/// Opens a verify snapshot on `req`'s state before a grouped multi-row `extendRows` (no-op when `rows == 1`).
pub fn beginVerifyReq(m: *Model, req: *Request, rows: usize) !void {
    const st = &(req.state orelse return error.Dsv41NoLiveState);
    return beginVerifyState(m, st, rows);
}

/// Aborts an open verify snapshot on `req` (on error before `finishVerifyJoined`).
pub fn dropVerifyReq(req: *Request) void {
    if (req.state) |*st| st.dropVerify();
}

/// Rolls back any state mutations written by a failed grouped verify pass back to `v.n0`, then drops the verify
/// snapshot. Falls back to resetting the request's state if pending-group restoration fails.
pub fn abortVerifyReq(m: *Model, req: *Request) void {
    const st = &(req.state orelse return);
    defer if (req.state) |*cur| cur.dropVerify();
    const v = &(st.verify orelse return);
    const restorePending = struct {
        fn run(mdl: *Model, state: *State, ver: *const Verify) !void {
            try moe_mod.pipeDrain(mdl.pipeCtx());
            const c = &mdl.cfg;
            if (ver.ds_dirty) return error.Dsv41VerifyTooWide;
            if (state.layers.len > 0 and state.layers[0].win.cap < c.window + ver.rows and ver.n0 >= c.window) {
                return error.Dsv41VerifyTooWide;
            }
            var sc = mdl.scope();
            defer sc.deinit();
            const end = ver.n0;
            // Pre-pass: rewind SSD-offloaded layers before any `rows.used` moves, so a truncate
            // failure aborts the restore cleanly into `resetState` (which resets the slot).
            for (state.layers, 0..) |*ls, li| {
                const r = mdl.ratio(li);
                if (r == 0) continue;
                if (ls.comp) |rows| try state.rollbackOffloadComp(&mdl.cfg, li, rows.used, ver.comp_used[li]);
            }
            for (state.layers, 0..) |*ls, li| {
                const r = mdl.ratio(li);
                if (r == 0) continue;
                if (ls.comp) |*rows| rows.used = ver.comp_used[li];
                if (ls.idx_k) |*rows| rows.used = ver.idx_used[li];
                if (r > 1 and ver.pend_kv[li].ctx != null) {
                    const hi = end % r;
                    const tail: [2]mlx.mlx_array = if (hi > 0) .{ try sc.slice(ver.pend_kv[li], 0, 0, hi), try sc.slice(ver.pend_gate[li], 0, 0, hi) } else .{ none, none };
                    if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
                    if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
                    ls.pend_kv = none;
                    ls.pend_gate = none;
                    if (hi > 0) {
                        try store_mod.writeFixed(&ls.pend_kv_buf, tail[0], &.{ ci(r - 1), ci(c.head_dim) }, sc.s);
                        try store_mod.writeFixed(&ls.pend_gate_buf, tail[1], &.{ ci(r - 1), ci(c.head_dim) }, sc.s);
                        ls.pend_kv = try store_mod.headRows(ls.pend_kv_buf.?, hi, sc.s);
                        ls.pend_gate = store_mod.headRows(ls.pend_gate_buf.?, hi, sc.s) catch |e| {
                            _ = mlx.mlx_array_free(ls.pend_kv);
                            ls.pend_kv = none;
                            return e;
                        };
                    }
                } else if (r > 1) {
                    const hi = end % r;
                    if (store_mod.rowsOf(ls.pend_kv) != hi or store_mod.rowsOf(ls.pend_gate) != hi) {
                        return error.Dsv41VerifyTooWide;
                    }
                }
            }
            try state.rollbackVerifyExtra(dsv41_model.stateStream(mdl));
            state.n = end;
            if (state.hist.items.len > end) state.hist.shrinkRetainingCapacity(end);
        }
    }.run;
    restorePending(m, st, v) catch {
        const lent = dsv41_model.lend(m, req);
        defer lent.end();
        dsv41_model.resetState(m);
    };
}

/// Cuts back every request's open verify snapshot to `accepteds[i] + 1` rows in O(1), and joins all kept main-row
/// commits into ONE `ds.main_proj` + stage `wkv` pass (reading the ~40 MB `ds.main_proj` once instead of N times).
pub fn finishVerifyJoined(m: *Model, reqs: []const *Request, accepteds: []const usize) !void {
    if (reqs.len != accepteds.len or reqs.len > store_mod.max_joined_slots or reqs.len > store_mod.joinedSlotsCap()) return error.Dsv41RowsWidth;
    for (reqs, accepteds) |req, accepted| {
        const st = &(req.state orelse return error.Dsv41NoLiveState);
        if (st.verify) |v| {
            if (accepted + 1 > v.rows) return error.Dsv41VerifyTooWide;
        } else if (accepted != 0) return error.Dsv41NoVerify;
    }
    var finished = false;
    defer if (finished) for (reqs) |req| if (req.state) |*st| st.dropVerify();
    const armed = m.arm(.rows);
    defer armed.end();
    var sc = m.scope();
    defer sc.deinit();
    const c = &m.cfg;

    var kept_mh: [store_mod.max_joined_slots]A = undefined;
    var kept_st: [store_mod.max_joined_slots]*State = undefined;
    var kept_n0: [store_mod.max_joined_slots]usize = undefined;
    var kept_len: [store_mod.max_joined_slots]usize = undefined;
    var n_commit: usize = 0;
    var total_kept: usize = 0;

    for (reqs, accepteds) |req, accepted| {
        const st = &req.state.?;
        const v = &(st.verify orelse continue);
        const keep = accepted + 1;
        const end = v.n0 + keep;
        if (keep < v.rows) {
            // Pre-pass: rewind SSD-offloaded layers before any `rows.used` moves, so a truncate
            // failure leaves this request's verify snapshot intact for `abortVerifyReq` (which
            // re-runs this same rewind and falls back to `resetState` on repeated failure).
            for (st.layers, 0..) |*ls, li| {
                const r = m.ratio(li);
                if (r == 0) continue;
                if (ls.comp) |rows| try st.rollbackOffloadComp(c, li, rows.used, v.comp_used[li] + (end / r - v.n0 / r));
            }
            for (st.layers, 0..) |*ls, li| {
                const r = m.ratio(li);
                if (r == 0) continue;
                if (ls.comp) |*rows| rows.used = v.comp_used[li] + (end / r - v.n0 / r);
                if (ls.idx_k) |*rows| rows.used = v.idx_used[li] + (end / r - v.n0 / r);
                if (r > 1 and v.pend_kv[li].ctx != null) {
                    const first = v.n0 - v.n0 % r;
                    const lo = end - end % r - first;
                    const hi = end - first;
                    const tail: [2]mlx.mlx_array = if (hi > lo) .{ try sc.slice(v.pend_kv[li], 0, lo, hi), try sc.slice(v.pend_gate[li], 0, lo, hi) } else .{ none, none };
                    if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
                    if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
                    ls.pend_kv = none;
                    ls.pend_gate = none;
                    if (hi > lo) {
                        try store_mod.writeFixed(&ls.pend_kv_buf, tail[0], &.{ ci(r - 1), ci(c.head_dim) }, sc.s);
                        try store_mod.writeFixed(&ls.pend_gate_buf, tail[1], &.{ ci(r - 1), ci(c.head_dim) }, sc.s);
                        ls.pend_kv = try store_mod.headRows(ls.pend_kv_buf.?, hi - lo, sc.s);
                        ls.pend_gate = store_mod.headRows(ls.pend_gate_buf.?, hi - lo, sc.s) catch |e| {
                            _ = mlx.mlx_array_free(ls.pend_kv);
                            ls.pend_kv = none;
                            return e;
                        };
                    }
                }
            }
            st.n = end;
            if (st.hist.items.len > end) st.hist.shrinkRetainingCapacity(end);
        }
        if (v.mh.ctx != null) {
            kept_mh[n_commit] = try sc.slice(v.mh, 0, 0, keep);
            kept_st[n_commit] = st;
            kept_n0[n_commit] = v.n0;
            kept_len[n_commit] = keep;
            n_commit += 1;
            total_kept += keep;
        }
    }

    if (n_commit == 0) {
        finished = true;
        return;
    }
    const ds = &(m.dspark orelse {
        finished = true;
        return;
    });
    var stage_stq = ds.main_proj.stq != null and n_commit > 1 and total_kept <= m.maxJoinedRows() and m.trace == null;
    if (stage_stq) for (0..c.n_mtp) |si| {
        if (m.layers[c.layers + si].wkv.stq == null) stage_stq = false;
    };
    if (stage_stq) {
        const all_rows = try sc.concat(kept_mh[0..n_commit], 0);
        const main_x = try sc.rms(try ds.main_proj.apply(&sc, all_rows), ds.main_norm, c.eps);
        const fus = dsv41_model.fusedOn(&sc, m) and kernels.kvRowFits(c.head_dim);
        const actx = m.attnCtx();
        // Hoist a single joined position vector across all DSpark stages for batched in-place ring writes.
        var pos_host_buf: [JOINED_NARROW_ROWS]i32 = undefined;
        const pos_all: A = if (fus and total_kept <= pos_host_buf.len) blk_pos: {
            var p_off: usize = 0;
            for (0..n_commit) |i| {
                for (0..kept_len[i]) |k| {
                    pos_host_buf[p_off] = @intCast(kept_n0[i] + k);
                    p_off += 1;
                }
            }
            break :blk_pos try sc.ints(pos_host_buf[0..total_kept], &.{ci(total_kept)});
        } else none;
        for (0..c.n_mtp) |si| {
            const ly = &m.layers[c.layers + si];
            const kv_all = try ly.wkv.apply(&sc, main_x);
            const kv_dt = mlx.mlx_array_dtype(kv_all);
            var targets: [store_mod.max_joined_slots]mla.RingTarget = undefined;
            var batch_ok = pos_all.ctx != null;
            var r0: usize = 0;
            for (0..n_commit) |i| {
                const ring = &kept_st[i].ds[si];
                if (kept_st[i].verify) |*v| if (kept_n0[i] + kept_len[i] > ring.cap) {
                    v.ds_dirty = true;
                };
                if (ring.dt != kv_dt or ring.width != c.head_dim or kept_len[i] > ring.cap) {
                    batch_ok = false;
                }
                targets[i] = .{ .ring = ring.buf.array, .cap = ring.cap, .row = r0, .rows = kept_len[i] };
                r0 += kept_len[i];
            }
            if (batch_ok and try mla.kvRowRingBatchInPlace(&sc, kv_all, ly.kv_norm, m.rope_plain.freqs, pos_all, c.rope_dim, c.eps, m.qat_on, targets[0..n_commit])) {
                continue;
            }
            r0 = 0;
            for (0..n_commit) |i| {
                const r1 = r0 + kept_len[i];
                const ring = &kept_st[i].ds[si];
                const kv_mine = try sc.slice(kv_all, 0, r0, r1);
                const pos = try w_mod.posArray(&sc, kept_n0[i], kept_len[i], 1);
                if (!(fus and ring.dt == kv_dt and ring.width == c.head_dim and
                    try kernels.kvRowRingInPlace(&sc, kv_mine, ly.kv_norm, m.rope_plain.freqs, pos, c.rope_dim, c.eps, m.qat_on, ring.buf.array, ring.cap)))
                {
                    try ring.write(try mla.windowRow(&sc, actx, ly, kv_mine, m.rope_plain.freqs, pos), kept_n0[i], sc.s);
                }
                r0 = r1;
            }
        }
        finished = true;
        return;
    }
    for (0..n_commit) |i| try dsv41_model.commitMain(&sc, m, kept_st[i], kept_mh[i], kept_n0[i], .lazy);
    finished = true;
}

/// Advances the request by `ids` (`[t1, drafts...]`) as a chunk it can give back: the logits of every row (f32
/// `[L, vocab]`; the caller frees). `finishVerify` keeps a prefix.
pub fn verify(m: *Model, ids: []const u32) !A {
    const st = try dsv41_model.ensureState(m);
    if (st.verify != null) return error.Dsv41VerifyOpen;
    const armed = m.arm(.verify);
    defer armed.end();
    // Wide verify (`ids.len > DECODE_ROWS_MAX`) pipelines layers (`pipeOn`): drain `m.pipe` via `waitHead`.
    armed.lazyHead(ids.len <= exl3.kernels.DECODE_ROWS_MAX);
    if (ids.len == 1) return dsv41_model.extend(m, ids, .all);
    try beginVerifyState(m, st, ids.len);
    errdefer st.dropVerify();
    return dsv41_model.extend(m, ids, .all);
}

/// Keeps `accepted + 1` of the verify chunk's rows: the positions, the compressed rows and index keys past them, and each
/// pooling compressor's open group are cut back to the kept rows, and their main rows join the stages' windows.
pub fn finishVerify(m: *Model, accepted: usize) !void {
    const st = try dsv41_model.ensureState(m);
    defer st.dropVerify();
    // A one-row chunk opens no verify: it keeps its row and had nothing to give back.
    const v = &(st.verify orelse return if (accepted == 0) {} else error.Dsv41NoVerify);
    const keep = accepted + 1;
    if (keep > v.rows) return error.Dsv41VerifyTooWide;
    const armed = m.arm(.verify);
    defer armed.end();
    var sc = m.scope();
    defer sc.deinit();
    const end = v.n0 + keep;
    if (keep < v.rows) {
        // Pre-pass: rewind SSD-offloaded layers before any `rows.used` moves, so a truncate
        // failure propagates with every layer's `rows.used` untouched (caller drops/resets).
        for (st.layers, 0..) |*ls, li| {
            const r = m.ratio(li);
            if (r == 0) continue;
            if (ls.comp) |rows| try st.rollbackOffloadComp(&m.cfg, li, rows.used, v.comp_used[li] + (end / r - v.n0 / r));
        }
        for (st.layers, 0..) |*ls, li| {
            const r = m.ratio(li);
            if (r == 0) continue;
            if (ls.comp) |*rows| rows.used = v.comp_used[li] + (end / r - v.n0 / r);
            if (ls.idx_k) |*rows| rows.used = v.idx_used[li] + (end / r - v.n0 / r);
            if (r > 1 and v.pend_kv[li].ctx != null) {
                const first = v.n0 - v.n0 % r; // the position of row 0 of the saved open group
                const lo = end - end % r - first;
                const hi = end - first;
                // Slices of the round's evaluated rows, left lazy on MLX or landed into fixed blocks on Cooler.
                const tail: [2]mlx.mlx_array = if (hi > lo) .{ try sc.slice(v.pend_kv[li], 0, lo, hi), try sc.slice(v.pend_gate[li], 0, lo, hi) } else .{ none, none };
                if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
                if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
                ls.pend_kv = none;
                ls.pend_gate = none;
                if (hi > lo) {
                    try store_mod.writeFixed(&ls.pend_kv_buf, tail[0], &.{ ci(r - 1), ci(m.cfg.head_dim) }, sc.s);
                    try store_mod.writeFixed(&ls.pend_gate_buf, tail[1], &.{ ci(r - 1), ci(m.cfg.head_dim) }, sc.s);
                    ls.pend_kv = try store_mod.headRows(ls.pend_kv_buf.?, hi - lo, sc.s);
                    ls.pend_gate = store_mod.headRows(ls.pend_gate_buf.?, hi - lo, sc.s) catch |e| {
                        _ = mlx.mlx_array_free(ls.pend_kv);
                        ls.pend_kv = none;
                        return e;
                    };
                }
            }
        }
        st.n = end;
        if (st.hist.items.len > end) st.hist.shrinkRetainingCapacity(end);
    }
    if (v.mh.ctx != null) try dsv41_model.commitMain(&sc, m, st, try sc.slice(v.mh, 0, 0, keep), v.n0, .lazy);
}

/// CED beside a pass that runs every layer over every row (a calibration capture): before the decoder's first layer,
/// the pass's last `window` rows as a pass of their own, which the decoder layers then run after `p` (the compressor
/// skipped, `p` ran it) and whose `finishPass` gives the CED prefill's last-row logits. Null where `p` does not replay.
pub fn cedFork(m: *const Model, p: *const Pass, want: Want) !?Pass {
    const L = p.ids.len;
    const t = dsv41_model.cedRows(m, p.st, L, want) orelse return null;
    const gpa = m.gpa;
    var sc = m.scope();
    defer sc.deinit();
    const x = sc.out(try sc.slice(p.x, 0, L - t, L));
    errdefer _ = mlx.mlx_array_free(x);
    const pre = sc.out(try sc.slice(p.cpre, 0, L - t, L));
    errdefer _ = mlx.mlx_array_free(pre);
    const img = if (p.img.ctx != null) sc.out(try sc.slice(p.img, 0, L - t, L)) else none;
    errdefer if (img.ctx != null) {
        _ = mlx.mlx_array_free(img);
    };
    try evalAll(if (img.ctx != null) &.{ x, pre, img } else &.{ x, pre });
    var sh = try Shared.init(gpa, (t + p.span - 1) / p.span);
    errdefer sh.deinit(gpa);
    try sh.setBos(gpa, m.s, &m.cfg, p.ids[L - t ..]);
    sh.floor = p.p0 + L - t;
    return .{ .st = p.st, .ids = p.ids[L - t ..], .p0 = p.p0 + L - t, .span = p.span, .rows = try gpa.alloc(u32, 0), .x = x, .cpre = pre, .sh = sh, .img = img };
}

/// Start one whole-chunk job in table order (L1, then L14) before embedding. Leave
/// carried jobs and TP's microbatch-dependent row selection to prefetchEngram.
fn prefetchStateEngram(m: *Model, st: *const State, ids: []const u32) !?*engram.Prefetch {
    if (ids.len <= w_mod.NARROW_ROWS or plan_api.current().mode == .dry or
        m.engram_ahead != null or m.engrams.len == 0 or tp.on()) return null;
    const hs = &(m.hash orelse return null);
    const rows = try m.gpa.alloc(u32, ids.len * hs.n_layers * hs.cols());
    defer m.gpa.free(rows);
    {
        const comp = try m.gpa.alloc(u32, ids.len);
        defer m.gpa.free(comp);
        for (ids, comp) |id, *dst| dst.* = m.compressedId(id);
        hs.rows(st.hist.items, comp, rows);
    }
    var tables: [cfg_mod.max_engram]*const engram.Table = undefined;
    for (m.engrams, 0..) |*e, i| tables[i] = &e.table;
    return try engram.Prefetch.startPriority(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = st.n, .len = ids.len, .ids = rows }}, hs.cols(), ids.len);
}

/// A prompt chunk whose CED decoder tail nothing reads: another chunk wider than the window follows it in the same
/// prefill. The tail would only fill the decoder's and the DSpark stages' window rings (`window` rows), and the next
/// chunk's tail overwrites those rows before any query reads one: its band starts at its own first row (`cedReplay`).
/// So the chunk runs the encoder layers and the split layer's compressor over every row, then stops: no decoder, no
/// DSpark rows, no head. A caller that takes a restore point at this boundary, or whose next chunk is no wider than the
/// window, must not use it: the rings it leaves are not the ones the window reads.
pub fn extendState(m: *Model, ids: []const u32, span: usize, vision: ?VisionRows, ahead: []const u32) !void {
    const exact_f32 = if (w_mod.shared().exact_matmul) mlx.engine.exactF32() else null;
    defer if (exact_f32) |ex| ex.end();
    const split = m.ced_split orelse return error.Dsv41NoCedSplit;
    errdefer m.dropAhead();
    defer m.dropDraftEngramWarm();
    const st = try dsv41_model.ensureState(m);
    if (st.verify != null or ids.len <= m.cfg.window) return error.Dsv41NoCedSplit;
    try types.validateTokenIds(ids, m.cfg.vocab);
    transient_peak.begin();
    defer transient_peak.end(.prefill_chunk, ids.len, null);
    const early = prefetchStateEngram(m, st, ids) catch null;
    var pass = dsv41_model.beginPassWith(m, st, ids, st.n, span, vision) catch |err| {
        if (early) |pf| pf.finish();
        return err;
    };
    // beginPassWith hashes the same committed history. Pass.deinit now owns
    // cancellation, and prefetchEngram can still schedule the successor.
    pass.engram_pf = early;
    defer pass.deinit(m.gpa);
    try dsv41_model.adoptInitialPassFixed(m, &pass);
    pass.ahead = ahead;
    try dsv41_model.prefetchEngram(m, &pass);
    if (dsv41_model.canRunEncoderMicrobatch(m, &pass, split)) |half| {
        try dsv41_model.runEncoderMicrobatch(m, &pass, split, half);
    } else {
        for (0..split) |li| try dsv41_model.passLayer(m, &pass, li);
    }
    _ = try dsv41_model.settleLast(m, &pass);
    {
        var sc = m.scope();
        defer sc.deinit();
        try dsv41_model.cedCompress(&sc, m, &pass, split);
    }
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(m.gpa);
    try w_mod.appendStateArrays(m.gpa, &ev, &st.layers[split]);
    // With resident experts the next chunk keeps the GPU busy behind this one's last layers; its caller drains
    // (`pipeDrain`) before it reads the state. A streamed expert's next refill must not race a queued reader.
    if (moe_mod.pipeOn(m.moeCtx(), ids.len) and !moe_mod.streamsExperts(&m.experts)) {
        try w_mod.submitAll(ev.items);
    } else {
        try evalAll(ev.items);
        try moe_mod.pipeDrain(m.pipeCtx());
    }
    dsv41_model.reportChunk(m, ids.len);
    st.n = pass.p0 + ids.len;
    m.state_only_used += 1;
    if (w_mod.profFor(m.profile, ids.len)) |pf| {
        pf.restart();
        pf.report(ids.len, pass.p0);
    }
}

fn testJoinedModel() Model {
    return .{
        .gpa = std.testing.allocator,
        .s = mlx.engine.stream(),
        .cfg = .{ .layers = 2, .dim = 8, .hc_mult = 4, .window = 2 },
        .ced_split = 1,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
}

pub fn testJoinedTargets(targets: []const u32) !void {
    var m = testJoinedModel();
    m.dspark = @as(w_mod.DsparkW, undefined);
    m.cfg.dspark.n_targets = @intCast(targets.len);
    @memcpy(m.cfg.dspark.targets[0..targets.len], targets);
    const host = mlx.engine.enter(m.s);
    defer host.end();
    var sc = m.scope();
    defer sc.deinit();
    var rings: [1]store_mod.Ring = undefined;
    var st: State = .{ .gpa = m.gpa, .layers = &.{}, .ds = &rings };
    var p: Pass = .{ .st = &st, .ids = &.{1}, .p0 = 0, .span = SPAN, .rows = &.{}, .x = none, .cpre = none, .sh = try Shared.init(m.gpa, 1) };
    defer p.deinit(m.gpa);
    const seg: AttnSeg = .{ .st = &st, .p0 = 0, .sh = &p.sh, .span = SPAN, .row = 0, .rows = 1 };
    const x = try sc.zeros(&.{ 1, 4, 8 }, .float32);
    try captureJoinedTargets(&sc, &m, (&p)[0..1], &.{seg}, 1, x);
    for (p.targets[0..targets.len]) |target| {
        try std.testing.expect(target.ctx != null);
        try std.testing.expectEqualSlices(c_int, &.{ 1, 8 }, mlx.getShape(target));
    }
}

/// Exercise the packed split without loading weights. Stop at the first block
/// so the capture sees the inputs after the per-pass handles have been freed.
pub fn testPackedInputs(comptime Capture: type, ids1: []const u32, first: usize) !void {
    const gpa = std.testing.allocator;
    const ids0 = [_]u32{ 1, 2, 3, 4 };
    var m = testJoinedModel();
    const host = mlx.engine.enter(m.s);
    defer host.end();
    var sc = m.scope();
    defer sc.deinit();
    var requests: [2]Request = @splat(.{ .state = .{ .gpa = gpa, .layers = &.{} } });
    var segs = [_]Seg{ .{ .request = &requests[0], .ids = &ids0 }, .{ .request = &requests[1], .ids = ids1 } };
    var ps: [2]Pass = undefined;
    var made: usize = 0;
    defer for (ps[0..made]) |*p| p.deinit(gpa);
    for (&ps, segs) |*p, sg| {
        p.* = .{ .st = &sg.request.state.?, .ids = sg.ids, .p0 = 0, .span = SPAN, .rows = &.{}, .x = none, .cpre = none, .sh = try Shared.init(gpa, 1) };
        made += 1;
        if (first == 0) {
            const emb = try sc.zeros(&.{ ci(p.ids.len), 8 }, .float32);
            p.x, p.cpre = try dsv41_model.startStreams(&sc, &m, emb, p.ids.len, null);
            try std.testing.expectEqual(0, @import("../tensor/core.zig").of(p.cpre).strides[0]);
        }
    }
    var joined = try Shared.init(gpa, 1);
    defer joined.deinit(gpa);
    const Probe = struct {
        fn block(_: *Scope, _: *const Model, li: usize, _: A, pre: A, _: *Shared, _: []const AttnSeg) !dsv41_model.Pair {
            try Capture.check(li, pre);
            return error.Captured;
        }
    };
    var stream: JoinedRows = .{ .wide_block = Probe.block };
    defer stream.deinit();
    const total = ids0.len + ids1.len;
    if (first != 0) {
        stream.x = sc.out(try sc.zeros(&.{ ci(total), 4, 8 }, .float32));
        stream.pre = sc.out(try Capture.input(&sc, total));
        try stream.split(&m, &ps);
        for (&ps, &segs) |*p, *sg| {
            const tail = (try cedFork(&m, p, .last)) orelse continue;
            p.deinit(gpa);
            p.* = tail;
            sg.ids = p.ids;
        }
    }
    const kept = ps[0].ids.len + ps[1].ids.len;
    try @import("../test_expect.zig").expectError(error.Captured, runLayersRows(&m, &ps, &segs, &joined, &stream, kept, first));
}
