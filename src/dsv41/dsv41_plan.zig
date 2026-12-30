//! DeepSeek-V4.1 on the static bill (D97 Everywhere): measures worst-case narrow envelopes (decode, verify,
//! finish_verify, DSpark draft, joined rows, samples) and worst-case wide chunks + image encode to size one
//! shared Metal arena `[host ring x 2 | scratch | optional tail alias]`, running both narrow and wide forwards
//! through `core.beginNarrow` / `core.beginWide`.
const std = @import("std");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const core = @import("../tensor/core.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const log = @import("../log.zig");
const model = @import("../model.zig");
const tp = @import("../tp_types.zig");
const cfg_mod = @import("dsv41_config.zig");
const dsv41_model = @import("dsv41_forward_call.zig");
const dsv41_weights = @import("dsv41_types.zig");
const dsv41_moe = @import("dsv41_forward_call.zig");
const dsv41_forward = @import("dsv41_forward_call.zig");
const dsv41_kernels = @import("dsv41_forward_call.zig");
const dsv41_projection = @import("dsv41_forward_call.zig");
const ablation = @import("../ablation.zig");
const mla = @import("dsv41_forward_call.zig");
const store_mod = @import("dsv41_store.zig");
const expert_stream = @import("../expert_stream_types.zig");
const manifest = @import("../pipeline_manifest.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
const sampler_draw = @import("../sampler_draw.zig");
const exl3 = @import("sushi_trellis");
const GemmScope = exl3.linear.GemmScope;

const Model = dsv41_model.Model;
const Want = dsv41_weights.Want;
const Heads = dsv41_forward.Heads;

pub const Phase = @import("dsv41_types.zig").PlanPhase;

pub const Probe = struct {
    phase: Phase = .forward,
    rows: usize = 1,
    n: usize = 0,
    want: Want = .last,
    verify: bool = false,
    has_img: bool = false,
    uniform_bos: bool = false,
    ced_skip: bool = false,
    route_spec: bool = true,
    lazy_head: bool = false,
    lm_head_nax: bool = false,
    draft_heads: Heads = .conf,
    draft_sampled: bool = false,
    draft_short: bool = false,
    keep: usize = 0,
    groups: []const u32 = &.{},
    ns: []const usize = &.{},
    accepteds: []const usize = &.{},
    ablated: bool = false,
    verify_mask_exact_rows: usize = 0,
};

/// Both edges `{ lo, hi }` of the non-Ultra `.bm32_bn64` routed MoE INT8 schedule
/// (`16 * experts < rows * topk <= 24 * experts`) strictly below `max_rows`:
/// - `lo`: narrowest `.bm32_bn64` width (exercises `grid_yx = true` / `WIN = 65600`).
/// - `hi`: widest `.bm32_bn64` width `< max_rows` (exercises `grid_yx = false` / `WIN = 64` whenever
///   `ceil(hi * topk / 64) + experts >= 512`, e.g. DSv4.1-Flash 384 experts / topk=6 at `rows = 1536`,
///   where `lo = 1025` and `widePlans` `1088`/`1100` stay below the 32,768 padded-row cutoff; #1104).
/// Returns `{ 0, 0 }` on `Class.d` (skips `.bm32_bn64`) or when `max_rows` never enters `.bm32_bn64`.
pub fn moeI8Bm32WarmEdges(max_rows: usize, experts: u32, topk: c_int, class: exl3.device.Class) [2]usize {
    if (class == .d or max_rows <= exl3.policy.DECODE_ROWS_MAX + 1 or experts == 0 or topk <= 0) return .{ 0, 0 };
    const k: u64 = @intCast(topk);
    const e: u64 = experts;
    const lo_u64: u64 = @max(@as(u64, exl3.policy.DECODE_ROWS_MAX + 1), (16 * e) / k + 1);
    const hi_u64: u64 = (24 * e) / k;
    if (lo_u64 > hi_u64 or lo_u64 >= max_rows) return .{ 0, 0 };
    const lo: usize = @intCast(lo_u64);
    const hi: usize = if (hi_u64 > lo_u64 and hi_u64 < max_rows) @intCast(hi_u64) else 0;
    return .{ lo, hi };
}

pub fn joinedRows(config: *const model.ModelConfig) usize {
    return dsv41_weights.upper.coolerRows(config);
}

pub const SampleState = store_mod.SampleState;
const arena_host = plan_host.arena_host;
pub const ArenaHost = store_mod.ArenaHost;

const max_unaliased_cache_entries: usize = 128;

const UnaliasedKey = store_mod.UnaliasedKey;

pub const Plans = store_mod.Plans;

pub const Ids = plan.probe.Ids;

pub const Passes = plan.probe.Passes;

fn spreadIds(c: *const cfg_mod.Config, ids: []u32, kind: Ids, has_img: bool) void {
    if (has_img and c.image_token_id != 0 and ids.len > 1) {
        const bos = if (c.non_bos_mask.has_any) c.bos_token_id.? else 0;
        ids[0] = bos;
        for (ids[1..]) |*t| t.* = c.image_token_id;
        if (c.non_bos_mask.has_any and ids.len > 2) ids[ids.len - 1] = bos;
        return;
    }
    plan.probe.fillSpreadIds(ids, kind, c.vocab, c.image_token_id, 7);
    // Both dry fills must exercise the same mixed-row scratch across both TP microbatch halves and the CED tail.
    if (c.non_bos_mask.has_any and ids.len > 1) {
        const bos = c.bos_token_id.?;
        const non_bos: u32 = @intFromBool(bos == 0);
        ids[0] = bos;
        ids[1] = non_bos;
        ids[ids.len - 2] = non_bos;
        ids[ids.len - 1] = bos;
    }
}

fn joinedIds(c: *const cfg_mod.Config, ids: []u32, kind: Ids, slot: usize) void {
    spreadIds(c, ids, kind, false);
    if (c.non_bos_mask.has_any and ids.len == 1) {
        const bos = c.bos_token_id.?;
        ids[0] = if (slot == 0) bos else @intFromBool(bos == 0);
    }
}

fn dryPend(m: *const Model, st: *store_mod.State, n: usize) !void {
    const s = dsv41_model.stateStream(m);
    for (st.layers, 0..) |*ls, li| {
        const r = m.layers[li].ratio;
        if (ls.comp) |*rows| rows.used = if (m.kv_offload != null) (if (r > 0) n / r else 0) else if (r > 0) @min(rows.cap, n / r) else 0;
        if (ls.idx_k) |*rows| rows.used = if (r > 0) @min(rows.cap, n / r) else 0;
        if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
        if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
        ls.pend_kv = .{ .ctx = null };
        ls.pend_gate = .{ .ctx = null };
        if (ls.comp != null and r > 1 and (n % r) > 0) {
            const rem = n % r;
            if (ls.pend_kv_buf) |b| ls.pend_kv = try store_mod.headRows(b, rem, s);
            if (ls.pend_gate_buf) |b| ls.pend_gate = try store_mod.headRows(b, rem, s);
        }
    }
}

/// Reseeds an already-reserved dry `State` to token position `n` without reallocating its fixed buffers.
fn reseedDryState(m: *const Model, st: *store_mod.State, n: usize) !void {
    st.dropVerify();
    st.n = n;
    try dryPend(m, st, n);
    if (m.hash) |hs| {
        const keep = @min(n, @as(usize, hs.max_ngram));
        try st.hist.resize(m.gpa, keep);
        @memset(st.hist.items, 0);
    }
}

/// Seeds `m`'s live state at token position `n` reserved to `reach` tokens without executing prior forwards.
/// Must be called inside a `.dry` recorder scope so fixed Cooler owners live on the dry recorder, never the pool.
pub fn dryState(m: *Model, n: usize, reach: usize) !void {
    const st = try dsv41_model.ensureState(m);
    try store_mod.reserveStateWith(st, &m.cfg, m.act, m.dspark != null, m.hasVerifySlack(), reach, dsv41_model.stateStream(m));
    try reseedDryState(m, st, n);
}

/// Seeds `st` and its open `st.verify` snapshot directly from dry fixed owners after `rows` verify tokens starting
/// at `st.n`, avoiding a full 40-layer forward inside `recordOnePass`'s setup pass.
fn seedDryVerify(m: *const Model, st: *store_mod.State, rows: usize) !void {
    const s = dsv41_model.stateStream(m);
    const c = &m.cfg;
    const n0 = st.n;
    const end = n0 + rows;
    if (st.verify) |*v| {
        const owned = mlx.engine.widePhase();
        defer owned.end();
        for (st.layers, 0..) |_, li| {
            const ly = &m.layers[li];
            const r = ly.ratio;
            if (ly.comp == null or r <= 1) continue;
            const total = (n0 % r) + rows;
            if (v.pend_kv[li].ctx != null) _ = mlx.mlx_array_free(v.pend_kv[li]);
            if (v.pend_gate[li].ctx != null) _ = mlx.mlx_array_free(v.pend_gate[li]);
            v.pend_kv[li] = .{ .ctx = null };
            v.pend_gate[li] = .{ .ctx = null };
            const vslack = m.verifySlack();
            if (st.verify_pend_kv[li] == null) {
                st.verify_pend_kv[li] = (try mlx_pages.ringBuffer(&.{ @intCast(r - 1 + vslack), @intCast(c.head_dim) }, .float32, s)).array;
            }
            if (st.verify_pend_gate[li] == null) {
                st.verify_pend_gate[li] = (try mlx_pages.ringBuffer(&.{ @intCast(r - 1 + vslack), @intCast(c.head_dim) }, .float32, s)).array;
            }
            v.pend_kv[li] = try store_mod.headRows(st.verify_pend_kv[li].?, total, s);
            v.pend_gate[li] = try store_mod.headRows(st.verify_pend_gate[li].?, total, s);
        }
        if (m.drafting(st)) {
            const vslack = m.verifySlack();
            if (v.mh.ctx != null) _ = mlx.mlx_array_free(v.mh);
            v.mh = .{ .ctx = null };
            if (st.verify_mh == null) {
                st.verify_mh = (try mlx_pages.ringBuffer(&.{ @intCast(vslack), @intCast(c.dspark.n_targets * c.dim) }, m.act, s)).array;
            }
            v.mh = try store_mod.headRows(st.verify_mh.?, rows, s);
        }
    }
    st.n = end;
    try dryPend(m, st, end);
}

pub fn ensureSpecFixed(m: *Model) !void {
    const s = dsv41_model.stateStream(m);
    if (m.cfg.trunk_dec) |dec| {
        try exl3.kernels.prepareGemmNax(dec, .pack, s);
        try exl3.kernels.prepareGemmNax(dec, .tile_major, s);
    }
    if (m.cfg.expert_dec) |dec| {
        try exl3.kernels.prepareGemmNax(dec, .pack, s);
        try exl3.kernels.prepareGemmNax(dec, .tile_major, s);
        try exl3.rate_groups.prepareSharedCaches(s);
    }
    try dsv41_model.fixSpec(m);
}

fn freeJoinedViewsAndFree(joined: mlx.mlx_array, reqs: []dsv41_model.Request, segs: []const dsv41_forward.Seg, m: *Model) !void {
    defer _ = mlx.mlx_array_free(joined);
    const s = dsv41_model.stateStream(m);
    var start: usize = 0;
    for (segs, 0..) |sg, i| {
        const v = try store_mod.writeGroupBlock(&reqs[i].logits_fixed, &reqs[i].logits_turn, joined, @intCast(start), @intCast(start + sg.ids.len), m.logits_rows, s);
        _ = mlx.mlx_array_free(v);
        start += sg.ids.len;
    }
}

/// Tests: transient tensor frees (`prep_rec.deaths`) recorded during `recordOnePass`'s setup pass.
pub inline fn lastPrepDeathsForTestPtr() *u32 {
    comptime std.debug.assert(@import("build_options").test_seams);
    return &shared().last_prep_deaths_for_test;
}

pub fn recordPasses(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids) !Passes {
    return recordPassesCached(m, gpa, probe, reach, fill, ids_kind, null);
}

pub fn recordPassesCached(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, cache: ?*DryStateCache) !Passes {
    const Ctx = struct { m: *Model, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, cache: ?*DryStateCache };
    const runOne = struct {
        fn f(c: Ctx, alloc: std.mem.Allocator, driver: *plan.Driver) !plan_trace.Trace {
            return recordOnePassWith(c.m, alloc, c.probe, c.reach, c.fill, c.ids_kind, driver, .{ .cache = c.cache });
        }
    }.f;
    return plan.probe.recordPasses(gpa, Ctx{ .m = m, .probe = probe, .reach = reach, .fill = fill, .ids_kind = ids_kind, .cache = cache }, runOne);
}

const RecordOpts = struct {
    prepare_spec: bool = true,
    bos_override: ?dsv41_weights.BosKind = null,
    cache: ?*DryStateCache = null,
};

/// Reusable dry state holder for one TP mode inside `narrowNeed` / `wideNeed`:
/// allocates `logits_fixed`, `ids_fixed`, `own` dry state (all 40 layers + `Points` + `spec_undo`),
/// `reqs[0..max_joined_slots]`, `ids_buf`, and `probe_suppress` ONCE, reseeding via `reseedDryState`
/// between passes while preserving exact `plan.Recorder` + `PlanEscape` trace recording.
pub const DryStateCache = struct {
    m: *Model,
    gpa: std.mem.Allocator,
    reach: usize,
    own: mlx.mlx_stream,
    lent: dsv41_model.Lent,
    spec_was: bool,
    serves_was: bool,
    held_logits: [2]?mlx.mlx_array,
    held_turn: u1,
    held_pick: [2]?mlx.mlx_array,
    held_pick_turn: u1,
    held_ids: ?mlx.mlx_array,
    held_pf: ?*store_mod.PassFixed,
    reqs: []dsv41_model.Request = &.{},
    req_made: usize = 0,
    own_seeded: bool = false,
    ids_buf: []u32 = &.{},
    probe_suppress: ?mlx.mlx_array = null,
    settled_sampled: bool = false,
    prep_stage: plan.DryStage,

    pub fn init(m: *Model, gpa: std.mem.Allocator, reach: usize) !DryStateCache {
        try ensureSpecFixed(m);
        const own = dsv41_model.ownBegin(m);
        const lent = dsv41_model.lendOwn(m);
        var self: DryStateCache = .{
            .m = m,
            .gpa = gpa,
            .reach = reach,
            .own = own,
            .lent = lent,
            .spec_was = m.route_spec,
            .serves_was = m.serves_rows,
            .held_logits = m.logits_fixed,
            .held_turn = m.logits_turn,
            .held_pick = m.pick_fixed,
            .held_pick_turn = m.pick_turn,
            .held_ids = m.ids_fixed,
            .held_pf = m.pass_fixed,
            .prep_stage = plan.DryStage.init(gpa),
        };
        m.logits_fixed = .{ null, null };
        m.pick_fixed = .{ null, null };
        m.ids_fixed = null;
        m.pass_fixed = null;
        dsv41_model.resetState(m);
        core.holdDryStorePool();
        errdefer self.deinit();
        self.reqs = try gpa.alloc(dsv41_model.Request, store_mod.max_joined_slots);
        var prep_driver: plan.Driver = .{ .gpa = gpa };
        defer prep_driver.deinit();
        try self.prep_stage.recordOne(&prep_driver, .zeros, m, struct {
            fn f(mdl: *Model) !void {
                try mdl.makeLogitsBlocks();
                try mdl.makeIdsBlock();
            }
        }.f);
        return self;
    }

    pub fn deinit(self: *DryStateCache) void {
        const m = self.m;
        for (self.reqs[0..self.req_made]) |*r| {
            r.model = null;
            r.deinit();
        }
        self.req_made = 0;
        if (self.reqs.len > 0) {
            self.gpa.free(self.reqs);
            self.reqs = &.{};
        }
        dsv41_model.resetState(m);
        if (self.probe_suppress) |a| {
            _ = mlx.mlx_array_free(a);
            self.probe_suppress = null;
        }
        if (self.ids_buf.len > 0) {
            self.gpa.free(self.ids_buf);
            self.ids_buf = &.{};
        }
        m.freeLogitsBlocks();
        if (m.ids_fixed) |a| _ = mlx.mlx_array_free(a);
        m.freePassFixed();
        m.logits_fixed = self.held_logits;
        m.logits_turn = self.held_turn;
        m.pick_fixed = self.held_pick;
        m.pick_turn = self.held_pick_turn;
        m.ids_fixed = self.held_ids;
        m.pass_fixed = self.held_pf;
        m.serves_rows = self.serves_was;
        m.route_spec = self.spec_was;
        self.lent.end();
        dsv41_model.ownEnd(m, self.own);
        self.prep_stage.deinit();
        core.releaseDryStorePool();
    }
};

const UncachedGuard = struct {
    m: *Model,
    own: mlx.mlx_stream,
    lent: dsv41_model.Lent,
    held_logits: [2]?mlx.mlx_array,
    held_turn: u1,
    held_pick: [2]?mlx.mlx_array,
    held_pick_turn: u1,
    held_ids: ?mlx.mlx_array,
    held_pf: ?*store_mod.PassFixed,

    fn begin(m: *Model) UncachedGuard {
        const own = dsv41_model.ownBegin(m);
        const lent = dsv41_model.lendOwn(m);
        const g: UncachedGuard = .{
            .m = m,
            .own = own,
            .lent = lent,
            .held_logits = m.logits_fixed,
            .held_turn = m.logits_turn,
            .held_pick = m.pick_fixed,
            .held_pick_turn = m.pick_turn,
            .held_ids = m.ids_fixed,
            .held_pf = m.pass_fixed,
        };
        m.logits_fixed = .{ null, null };
        m.pick_fixed = .{ null, null };
        m.ids_fixed = null;
        m.pass_fixed = null;
        dsv41_model.resetState(m);
        return g;
    }

    fn end(self: *UncachedGuard) void {
        const m = self.m;
        dsv41_model.resetState(m);
        m.freeLogitsBlocks();
        if (m.ids_fixed) |a| _ = mlx.mlx_array_free(a);
        m.freePassFixed();
        m.logits_fixed = self.held_logits;
        m.logits_turn = self.held_turn;
        m.pick_fixed = self.held_pick;
        m.pick_turn = self.held_pick_turn;
        m.ids_fixed = self.held_ids;
        m.pass_fixed = self.held_pf;
        self.lent.end();
        dsv41_model.ownEnd(m, self.own);
    }
};

const PrepState = struct {
    m: *Model,
    req_gpa: std.mem.Allocator,
    reach: usize,
    probe: Probe,
    ids_kind: Ids,
    reqs: []dsv41_model.Request,
    req_made: *usize,
    own_seeded: *bool,
    probe_suppress: *?mlx.mlx_array,
    make_fixed_blocks: bool,
    seg_ids: *[store_mod.max_joined_slots][cfg_mod.max_verify_slack]u32,
    segs: *[store_mod.max_joined_slots]dsv41_forward.Seg,
    rptrs: *[store_mod.max_joined_slots]*dsv41_model.Request,
    t1s: *[store_mod.max_joined_slots]u32,
    accepteds_buf: *[store_mod.max_joined_slots]usize,
};

fn prepProbePass(ps: *PrepState) !void {
    const mdl = ps.m;
    const pr = ps.probe;
    if (ps.make_fixed_blocks) {
        try mdl.makeLogitsBlocks();
        try mdl.makeIdsBlock();
        // Under the unified D97 arena (`beginNarrow .. endNarrow`), every per-pass scratch buffer is freed before
        // `endNarrow()`, so `PassFixed` copies (~111 `sushi_ops_copy_into` dispatches/forward) are redundant.
    }
    switch (pr.phase) {
        .forward, .wide => {
            if (!ps.own_seeded.*) {
                try dryState(mdl, pr.n, ps.reach);
                ps.own_seeded.* = true;
            } else {
                try reseedDryState(mdl, try dsv41_model.ensureState(mdl), pr.n);
            }
        },
        .draft => {
            if (!ps.own_seeded.*) {
                try dryState(mdl, pr.n, ps.reach);
                ps.own_seeded.* = true;
            } else {
                try reseedDryState(mdl, try dsv41_model.ensureState(mdl), pr.n);
            }
            if (pr.draft_sampled and ps.probe_suppress.* == null) {
                const owned_mask = mlx.engine.widePhase();
                defer owned_mask.end();
                ps.probe_suppress.* = (try mlx_pages.ringBuffer(&.{@intCast(mdl.cfg.vocab)}, .bool_, dsv41_model.stateStream(mdl))).array;
            }
        },
        .finish_verify => {
            if (!ps.own_seeded.*) {
                try dryState(mdl, pr.n, ps.reach);
                ps.own_seeded.* = true;
            } else {
                try reseedDryState(mdl, try dsv41_model.ensureState(mdl), pr.n);
            }
            const st = try dsv41_model.ensureState(mdl);
            if (pr.rows > 1) try dsv41_forward.beginVerifyState(mdl, st, pr.rows);
            try seedDryVerify(mdl, st, pr.rows);
        },
        .joined, .draft_batch, .finish_verify_joined => {
            for (0..pr.groups.len) |i| {
                const ni = if (i < pr.ns.len) pr.ns[i] else pr.n;
                if (i >= ps.req_made.*) {
                    var req = try dsv41_model.Request.init(ps.req_gpa, 0);
                    errdefer {
                        req.model = null;
                        req.deinit();
                    }
                    {
                        const gl = dsv41_model.lend(mdl, &req);
                        defer gl.end();
                        try dryState(mdl, ni, ps.reach);
                        try mdl.makeRequestLogits(&req);
                    }
                    ps.reqs[i] = req;
                    ps.req_made.* = i + 1;
                } else if (ps.reqs[i].state) |*st| {
                    try reseedDryState(mdl, st, ni);
                } else {
                    const gl = dsv41_model.lend(mdl, &ps.reqs[i]);
                    defer gl.end();
                    try dryState(mdl, ni, ps.reach);
                    try mdl.makeRequestLogits(&ps.reqs[i]);
                }
                ps.rptrs[i] = &ps.reqs[i];
                const w: usize = pr.groups[i];
                joinedIds(&mdl.cfg, ps.seg_ids[i][0..w], ps.ids_kind, i);
                ps.segs[i] = .{ .request = &ps.reqs[i], .ids = ps.seg_ids[i][0..w] };
                ps.t1s[i] = ps.seg_ids[i][0];
                if ((pr.phase == .joined and w > 1) or pr.phase == .finish_verify_joined) {
                    if (w > 1) try dsv41_forward.beginVerifyReq(mdl, &ps.reqs[i], w);
                    ps.accepteds_buf[i] = if (i < pr.accepteds.len) pr.accepteds[i] else 0;
                }
                if (pr.phase == .finish_verify_joined) {
                    try seedDryVerify(mdl, &ps.reqs[i].state.?, w);
                }
            }
        },
    }
}

/// Manages temporary `hash=0` ablation direction buffers and request/state bindings during dry probes,
/// clearing `st.ablation` and `reqs[i].ablation` BEFORE freeing the direction slices so `DryStateCache`
/// and `DrySession` never retain dangling pointers across reused states.
const DryProbeAblation = struct {
    gpa: std.mem.Allocator,
    dir_a: ?[]f32 = null,
    dir_b: ?[]f32 = null,
    single_st: ?*store_mod.State = null,
    reqs: []dsv41_model.Request = &.{},

    fn begin(m: *Model, gpa: std.mem.Allocator, probe: Probe, reqs: []dsv41_model.Request) !DryProbeAblation {
        var self: DryProbeAblation = .{ .gpa = gpa };
        if (!probe.ablated or m.cfg.dim == 0) return self;
        errdefer self.end();

        const da = try gpa.alloc(f32, m.cfg.dim);
        @memset(da, 0);
        da[0] = 1.0;
        self.dir_a = da;
        const db = try gpa.alloc(f32, m.cfg.dim);
        @memset(db, 0);
        db[0] = -1.0;
        self.dir_b = db;

        const abl_a: ablation.Active = .{ .direction = da, .strength = 0.75, .profile_idx = 0, .hash = 0 };
        const abl_b: ablation.Active = .{ .direction = db, .strength = 0.5, .profile_idx = 1, .hash = 0 };
        const has_single_st = probe.phase == .forward or probe.phase == .wide or probe.phase == .draft or probe.phase == .finish_verify;
        if (has_single_st) {
            const st = try dsv41_model.ensureState(m);
            st.ablation = abl_a;
            self.single_st = st;
        } else {
            self.reqs = reqs[0..probe.groups.len];
            for (self.reqs, 0..) |*r, i| {
                const ai = if (i % 2 == 0) abl_a else abl_b;
                r.ablation = ai;
                if (r.state) |*st| st.ablation = ai;
            }
        }
        return self;
    }

    fn end(self: *DryProbeAblation) void {
        if (self.single_st) |st| {
            st.ablation = null;
            self.single_st = null;
        }
        for (self.reqs) |*r| {
            r.ablation = null;
            if (r.state) |*st| st.ablation = null;
        }
        self.reqs = &.{};
        if (self.dir_a) |d| {
            self.gpa.free(d);
            self.dir_a = null;
        }
        if (self.dir_b) |d| {
            self.gpa.free(d);
            self.dir_b = null;
        }
    }
};

fn recordOnePassWith(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, fill: core.Fill, ids_kind: Ids, driver: *plan.Driver, opts: RecordOpts) !plan_trace.Trace {
    if (opts.cache) |cache| {
        std.debug.assert(cache.m == m and cache.reach == reach);
    } else if (opts.prepare_spec) {
        try ensureSpecFixed(m);
    }

    if (probe.phase == .draft and probe.draft_sampled and (if (opts.cache) |c| !c.settled_sampled else true)) {
        try sampler_draw.settle(m.cfg.vocab, .float32, dsv41_model.stateStream(m));
        if (opts.cache) |c| c.settled_sampled = true;
    }

    var uncached: ?UncachedGuard = if (opts.cache == null) UncachedGuard.begin(m) else null;
    defer if (uncached) |*u| u.end();

    const spec_was = m.route_spec;
    defer m.route_spec = spec_was;
    m.route_spec = probe.route_spec;

    const serves_was = m.serves_rows;
    defer m.serves_rows = serves_was;
    if (probe.phase == .joined or probe.phase == .draft_batch or probe.phase == .finish_verify_joined) {
        m.serves_rows = true;
    }

    const need_ids = @max(probe.rows, 1);
    var local_ids: []u32 = &.{};
    defer if (local_ids.len > 0) gpa.free(local_ids);
    const ids_buf: []u32 = if (opts.cache) |cache| blk: {
        if (cache.ids_buf.len < need_ids) {
            const next_buf = try cache.gpa.alloc(u32, need_ids);
            if (cache.ids_buf.len > 0) cache.gpa.free(cache.ids_buf);
            cache.ids_buf = next_buf;
        }
        break :blk cache.ids_buf;
    } else blk: {
        local_ids = try gpa.alloc(u32, need_ids);
        break :blk local_ids;
    };
    spreadIds(&m.cfg, ids_buf[0..probe.rows], ids_kind, probe.has_img);
    if (opts.bos_override) |bk| {
        if (m.cfg.non_bos_mask.has_any) {
            const bos = m.cfg.bos_token_id.?;
            const non_bos: u32 = @intFromBool(bos == 0);
            switch (bk) {
                .all => @memset(ids_buf[0..probe.rows], bos),
                .none => @memset(ids_buf[0..probe.rows], non_bos),
                .mixed => {},
            }
        }
    } else if (probe.uniform_bos) {
        @memset(ids_buf[0..probe.rows], m.cfg.bos_token_id.?);
    }

    var local_reqs: []dsv41_model.Request = &.{};
    var local_req_made: usize = 0;
    defer {
        for (local_reqs[0..local_req_made]) |*r| {
            r.model = null;
            r.deinit();
        }
        if (local_reqs.len > 0) gpa.free(local_reqs);
    }
    if (opts.cache == null and probe.groups.len > 0) {
        local_reqs = try gpa.alloc(dsv41_model.Request, probe.groups.len);
    }
    var local_own_seeded: bool = false;
    var local_probe_suppress: ?mlx.mlx_array = null;
    defer if (local_probe_suppress) |a| {
        _ = mlx.mlx_array_free(a);
    };

    const reqs: []dsv41_model.Request = if (opts.cache) |c| c.reqs else local_reqs;
    const req_made: *usize = if (opts.cache) |c| &c.req_made else &local_req_made;
    const own_seeded: *bool = if (opts.cache) |c| &c.own_seeded else &local_own_seeded;
    const probe_suppress: *?mlx.mlx_array = if (opts.cache) |c| &c.probe_suppress else &local_probe_suppress;

    var seg_ids: [store_mod.max_joined_slots][cfg_mod.max_verify_slack]u32 = undefined;
    var segs: [store_mod.max_joined_slots]dsv41_forward.Seg = undefined;
    var rptrs: [store_mod.max_joined_slots]*dsv41_model.Request = undefined;
    var t1s: [store_mod.max_joined_slots]u32 = undefined;
    var accepteds_buf: [store_mod.max_joined_slots]usize = undefined;

    {
        var prep_driver: plan.Driver = .{ .gpa = gpa };
        defer prep_driver.deinit();
        var ps: PrepState = .{
            .m = m,
            .req_gpa = if (opts.cache) |c| c.gpa else gpa,
            .reach = reach,
            .probe = probe,
            .ids_kind = ids_kind,
            .reqs = reqs,
            .req_made = req_made,
            .own_seeded = own_seeded,
            .probe_suppress = probe_suppress,
            .make_fixed_blocks = opts.cache == null,
            .seg_ids = &seg_ids,
            .segs = &segs,
            .rptrs = &rptrs,
            .t1s = &t1s,
            .accepteds_buf = &accepteds_buf,
        };
        if (opts.cache) |cache| {
            try cache.prep_stage.recordOne(&prep_driver, .zeros, &ps, prepProbePass);
            if (comptime @import("build_options").test_seams) shared().last_prep_deaths_for_test = cache.prep_stage.rec.deaths;
        } else {
            var prep_rec = plan.Recorder.begin(gpa);
            defer prep_rec.deinit();
            try core.beginRecording(.{ .dry = .{ .driver = &prep_driver } }, &prep_rec);
            defer core.endRecording() catch {};
            try prepProbePass(&ps);
            if (comptime @import("build_options").test_seams) shared().last_prep_deaths_for_test = prep_rec.deaths;
        }
    }

    defer if (opts.cache != null) switch (probe.phase) {
        .forward, .wide, .draft, .finish_verify => if (own_seeded.*) {
            if (dsv41_model.ensureState(m) catch null) |st| st.dropVerify();
        },
        .joined, .draft_batch, .finish_verify_joined => for (0..probe.groups.len) |i| dsv41_forward.dropVerifyReq(&reqs[i]),
    };

    var dry_abl = try DryProbeAblation.begin(m, gpa, probe, reqs);
    defer dry_abl.end();

    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        const scope: ?GemmScope = if (probe.phase == .wide or probe.phase == .joined or probe.phase == .draft or probe.phase == .draft_batch or probe.phase == .finish_verify_joined or (probe.phase == .forward and probe.rows > 1)) try GemmScope.begin() else null;
        defer if (scope) |sc| sc.end();

        switch (probe.phase) {
            .forward, .wide => {
                var vis_arr = mlx.mlx_array_new();
                defer if (vis_arr.ctx != null) {
                    _ = mlx.mlx_array_free(vis_arr);
                };
                const vr: ?dsv41_model.VisionRows = if (probe.has_img) blk: {
                    try mlx.check(mlx.mlx_zeros(&vis_arr, &[_]c_int{ @intCast(probe.rows), @intCast(m.cfg.dim) }, 2, m.act, dsv41_model.stateStream(m)));
                    break :blk .{ .rows = vis_arr, .offset = 0 };
                } else null;

                const fwd_kind: Model.Forward = if (probe.phase == .wide or probe.rows > exl3.kernels.DECODE_ROWS_MAX) .prefill else .step;
                if (probe.ced_skip) {
                    const armed = m.arm(fwd_kind);
                    defer armed.end();
                    errdefer dsv41_moe.pipeDrain(m.pipeCtx()) catch {};
                    try dsv41_forward.extendState(m, ids_buf[0..probe.rows], dsv41_weights.SPAN, vr, &.{});
                    try dsv41_moe.pipeDrain(m.pipeCtx());
                } else if (probe.verify) {
                    const prev_mask = m.verify_mask_exact_rows;
                    defer m.verify_mask_exact_rows = prev_mask;
                    m.verify_mask_exact_rows = probe.verify_mask_exact_rows;
                    const lg = try dsv41_forward.verify(m, ids_buf[0..probe.rows]);
                    _ = mlx.mlx_array_free(lg);
                } else {
                    const armed = m.arm(fwd_kind);
                    defer armed.end();
                    armed.lazyHead(probe.lazy_head);
                    const lg = try dsv41_model.extendVision(m, ids_buf[0..probe.rows], probe.want, dsv41_weights.SPAN, vr);
                    _ = mlx.mlx_array_free(lg);
                }
            },
            .draft => {
                var d = if (probe.draft_sampled)
                    try dsv41_forward.draftMeasuredSampled(m, ids_buf[0], @intCast(probe.rows), .{
                        .sampling = .{
                            .temperature = 0.8,
                            .top_p = 0.95,
                            .top_k = 40,
                            .min_p = 0.05,
                            .suppress_mask = probe_suppress.*,
                        },
                        .draw_root = 1,
                        .draw_base = 0,
                    }, null)
                else
                    try dsv41_forward.draftMeasured(m, ids_buf[0], probe.draft_heads, @intCast(probe.rows), null);
                d.deinit();
            },
            .finish_verify => {
                try dsv41_forward.finishVerify(m, probe.keep - 1);
            },
            .joined => {
                const n = probe.groups.len;
                const push = m.pushRowsLmHeadNax(if (probe.lm_head_nax) true else null);
                defer push.end();
                const armed = m.arm(.rows);
                defer armed.end();
                armed.lazyHead(probe.lazy_head);
                const joined = try dsv41_forward.extendRows(m, segs[0..n]);
                try freeJoinedViewsAndFree(joined, reqs[0..n], segs[0..n], m);
            },
            .draft_batch => {
                const n = probe.groups.len;
                var drafts: [store_mod.max_joined_slots]dsv41_forward.Draft = undefined;
                try dsv41_forward.draftBatch(m, rptrs[0..n], t1s[0..n], probe.groups[0..n], probe.draft_heads, drafts[0..n]);
                for (drafts[0..n]) |*d| d.deinit();
            },
            .finish_verify_joined => {
                const n = probe.groups.len;
                try dsv41_forward.finishVerifyJoined(m, rptrs[0..n], accepteds_buf[0..n]);
            },
        }
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[dsv41-plan] PlanEscape: {s} rows={d} n={d} ord={d} bytes={d}\n", .{
                @tagName(probe.phase),
                probe.rows,
                probe.n,
                at,
                rec.asks.items[at].bytes,
            });
        }
        return e;
    };
}

/// Records `probe` under `.zeros` and `.ramp` fills and verifies identical trace shape, ask sizes, dispatch levels,
/// and wait points across both fills (`D2`).
pub fn recordChecked(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize) !Passes {
    return recordCheckedCached(m, gpa, probe, reach, null);
}

fn recordCheckedCached(m: *Model, gpa: std.mem.Allocator, probe: Probe, reach: usize, cache: ?*DryStateCache) !Passes {
    const Seed = struct { fill: core.Fill, ids: Ids };
    const Ctx = struct { m: *Model, probe: Probe, reach: usize, cache: ?*DryStateCache };
    const runOne = struct {
        fn f(c: Ctx, alloc: std.mem.Allocator, seed: Seed, driver: *plan.Driver) !plan_trace.Trace {
            return recordOnePassWith(c.m, alloc, c.probe, c.reach, seed.fill, seed.ids, driver, .{ .cache = c.cache });
        }
    }.f;
    var mm: plan.probe.Mismatch = undefined;
    return plan.probe.recordChecked(
        gpa,
        Seed{ .fill = .zeros, .ids = .zeros },
        Seed{ .fill = .ramp, .ids = .spread },
        &mm,
        Ctx{ .m = m, .probe = probe, .reach = reach, .cache = cache },
        runOne,
    ) catch |e| switch (e) {
        error.ProbeDataSteers => {
            if (mm == .trace) {
                log.err("[dsv41-plan] two-fill mismatch at {s} rows={d} n={d}: pass {d} {t} at {d}\n", .{
                    @tagName(probe.phase),
                    probe.rows,
                    probe.n,
                    mm.trace.pass,
                    mm.trace.diff.what,
                    mm.trace.diff.at,
                });
            }
            return error.Dsv41PlanFillMismatch;
        },
        else => return e,
    };
}

fn maxRatio(c: *const cfg_mod.Config) usize {
    var mr: usize = 1;
    for (c.ratios[0..c.layers]) |r| mr = @max(mr, r);
    return mr;
}

fn pendPos(max_p0: usize, max_ratio: usize) usize {
    if (max_ratio <= 1 or max_p0 < max_ratio - 1) return max_p0;
    const rem = max_p0 % max_ratio;
    if (rem == max_ratio - 1) return max_p0;
    return max_p0 - (rem + 1);
}

pub inline fn shardedProbesForTestPtr() *[std.enums.values(Phase).len]usize {
    comptime std.debug.assert(@import("build_options").test_seams);
    return &shared().sharded_probes_for_test;
}

threadlocal var narrow_cache_tls: ?*DryStateCache = null;

fn measureProbe(m: *Model, p: *Plans, probe: Probe) !void {
    try measureCached(m, p, probe, narrow_cache_tls);
}

fn measureCached(m: *Model, p: *Plans, probe: Probe, cache: ?*DryStateCache) !void {
    // Unsharded adaptive drafts execute locally at full width; sharded STQ drafts probe across TP modes too.
    if (m.adaptive_tp and tp.shared().planned_size > 1 and !@import("dsv41_forward_call.zig").dsparkSharded(m) and (probe.phase == .draft or probe.phase == .draft_batch)) return;
    if (comptime @import("build_options").test_seams) if (m.adaptive_tp and tp.shared().planned_size > 1) {
        shared().sharded_probes_for_test[@backingInt(probe.phase)] += 1;
    };
    var passes = try recordCheckedCached(m, p.gpa, probe, p.reach, cache);
    defer passes.deinit();
    try plan.probe.foldNeed(p.gpa, &p.narrow, &passes, p.alignment, p.guard);
}

/// Sizes DeepSeek-V4.1's D97 narrow arena envelopes from worst-case dry probes (no exact-trace book or cartesian sweeps).
pub fn record(m: *Model, gpa: std.mem.Allocator, reach: usize, chunk_max: usize, joined: usize) !*Plans {
    core.holdDryStorePool();
    defer core.releaseDryStorePool();
    try ensureSpecFixed(m);
    const p = try gpa.create(Plans);
    errdefer gpa.destroy(p);
    p.* = .{
        .gpa = gpa,
        .reach = reach,
        .joined = if (joined > 1) @min(joined, store_mod.narrowCap()) else 0,
    };
    errdefer p.deinit();

    p.narrow = try measureModes(m, .{p}, narrowNeed);
    if (chunk_max > 0) _ = try regionAt(m, p, @min(chunk_max, reach));
    return p;
}

/// The shared arena must fit each live geometry. Change the planned size outside the recorders:
/// TP uses it only while a dry recorder is active, so these probes perform no transport I/O.
pub fn measureModes(m: *Model, args: anytype, comptime measure: anytype) !plan.region.Need {
    if (!m.adaptive_tp) return @call(.auto, measure, .{m} ++ args);
    if (tp.configured()) return error.Dsv41AdaptiveBusy;
    const mode = @import("dsv41_forward_call.zig");
    const saved = tp.shared().planned_size;
    defer tp.setPlannedSize(saved);
    try mode.rebindTpMode(m, 0, 1);
    const head_grains = if (m.cfg.vocab % 128 == 0) m.cfg.vocab / 128 else 0;
    const inter_grains = m.cfg.moe_inter / 128;
    const groups = m.cfg.o_groups;
    var most: plan.region.Need = .{};
    for ([_]u32{ 1, 2, 4 }) |size| {
        tp.setPlannedSize(size);
        for (0..size) |i| {
            const rank: u32 = @intCast(i);
            // Rank zero covers equal shards. On uneven splits the first shorter shard can also add padding.
            if (!tp.slice_plan.probeRank(rank, size, groups, inter_grains, head_grains)) continue;
            try mode.rebindTpMode(m, rank, size);
            defer mode.rebindTpMode(m, 0, 1) catch @panic("could not restore full width after arena probe");
            most = most.max(try @call(.auto, measure, .{m} ++ args));
        }
    }
    return most;
}

pub fn verifyMaskProbeWidths(v_max: usize, spec_v_max: usize, nax_avail: bool, out: *[plan_host.cliffs.verify_buf_len + 2]usize) []const usize {
    if (v_max < 2) return out[0..0];
    var len: usize = 0;
    const add = struct {
        fn push(dst: []usize, n: *usize, w: usize) void {
            if (w < 2) return;
            for (dst[0..n.*]) |prev| if (prev == w) return;
            dst[n.*] = w;
            n.* += 1;
        }
    }.push;
    add(out, &len, spec_v_max);
    add(out, &len, v_max);
    if (!nax_avail) {
        var cliff_buf: [plan_host.cliffs.verify_buf_len]usize = undefined;
        for (plan_host.cliffs.verifyCliffWidths(v_max, &cliff_buf)) |vrows| {
            add(out, &len, vrows);
        }
    }
    return out[0..len];
}

fn dsv41SharedSmatMinRows(m: *const Model) c_int {
    if (m.cfg.dim == 0 or m.cfg.moe_inter == 0) return exl3.policy.PROJECT_ROWS_MAX + 1;
    return exl3.policy.sharedSmatMinRowsFor(.{
        .hidden = @intCast(m.cfg.dim),
        .inter = @intCast(m.cfg.moe_inter),
        .tile_major = true,
    }, exl3.device.current(), m.dspark_exact);
}

fn appendDsv41SmatCliff(buf: []usize, cur: []const usize, max_rows: usize, min_val: usize, min_r: c_int) []const usize {
    var len = cur.len;
    plan_host.cliffs.appendSmatThreshold(buf, &len, max_rows, min_val, min_r);
    return buf[0..len];
}

fn narrowNeed(m: *Model, p: *Plans) !plan.region.Need {
    const t0 = @import("../load_clock.zig").now();
    const gpa = p.gpa;
    const reach = p.reach;
    var cache = try DryStateCache.init(m, gpa, reach);
    defer cache.deinit();
    const prev_cache = narrow_cache_tls;
    narrow_cache_tls = &cache;
    defer narrow_cache_tls = prev_cache;
    p.narrow = .{};
    const max_r = maxRatio(&m.cfg);
    const has_vision = hasVisionRows(m);
    const spec_off_differs = m.route_spec;
    const smat_min_r = dsv41SharedSmatMinRows(m);
    var probes: usize = 0;

    // 1. Decode step (L = 1) and narrow forwards (2, route_spec_rows, DECODE_ROWS_MAX).
    const max_narrow = @min(@as(usize, exl3.kernels.DECODE_ROWS_MAX), reach);
    if (max_narrow > 0) {
        var narrow_buf: [plan_host.cliffs.narrow_buf_len]usize = undefined;
        for (appendDsv41SmatCliff(&narrow_buf, plan_host.cliffs.narrowCliffWidths(max_narrow, &narrow_buf), max_narrow, 1, smat_min_r)) |rows| {
            const max_p0 = reach -| rows;
            const pend_p0 = pendPos(max_p0, max_r);
            if (rows == 1) {
                const pos = [_]usize{ 0, @min(m.cfg.window + 1, max_p0), pend_p0, max_p0 };
                for (pos, 0..) |p0, pi| {
                    var seen_p = false;
                    for (pos[0..pi]) |prev_p| if (prev_p == p0) {
                        seen_p = true;
                        break;
                    };
                    if (seen_p) continue;
                    try measureProbe(m, p, .{ .phase = .forward, .rows = rows, .n = p0, .want = .last, .lazy_head = m.lazy_head, .route_spec = m.route_spec });
                    probes += 1;
                }
                if (m.lazy_head) {
                    try measureProbe(m, p, .{ .phase = .forward, .rows = 1, .n = max_p0, .want = .last, .lazy_head = false, .route_spec = m.route_spec });
                    probes += 1;
                }
                if (spec_off_differs) {
                    try measureProbe(m, p, .{ .phase = .forward, .rows = 1, .n = max_p0, .want = .last, .lazy_head = m.lazy_head, .route_spec = false });
                    probes += 1;
                }
            } else {
                const pos = [_]usize{ 0, pend_p0, max_p0 };
                for (pos, 0..) |p0, pi| {
                    var seen_p = false;
                    for (pos[0..pi]) |prev_p| if (prev_p == p0) {
                        seen_p = true;
                        break;
                    };
                    if (seen_p) continue;
                    try measureProbe(m, p, .{ .phase = .forward, .rows = rows, .n = p0, .want = .last, .lazy_head = false, .route_spec = m.route_spec });
                    probes += 1;
                }
                if (rows == max_narrow and spec_off_differs) {
                    try measureProbe(m, p, .{ .phase = .forward, .rows = rows, .n = max_p0, .want = .last, .lazy_head = false, .route_spec = false });
                    probes += 1;
                }
            }
        }
        if (has_vision) {
            try measureProbe(m, p, .{ .phase = .forward, .rows = 1, .n = reach -| 1, .want = .last, .has_img = true, .route_spec = false });
            probes += 1;
            if (max_narrow > 1) {
                try measureProbe(m, p, .{ .phase = .forward, .rows = max_narrow, .n = reach -| max_narrow, .want = .last, .has_img = true, .route_spec = false });
                probes += 1;
            }
        }
    }

    // 2. DSpark verify, finish_verify, and draft. A head-less lookup load (`m.lookup_spec`) measures the verify and
    // finish_verify shapes only: its rounds verify up to `verifyMax` rows and cut back, with no stage draft.
    if (m.hasVerifySlack()) {
        const block_max: usize = if (m.dspark != null) @min(@as(usize, m.cfg.dspark.block), cfg_mod.ring_slack) else 0;
        const v_max = @min(verifyMax(m), reach);
        const spec_v_max = @min(@as(usize, cfg_mod.route_spec_rows), v_max);
        if (v_max >= 2) {
            var vrows_buf: [plan_host.cliffs.verify_buf_len]usize = undefined;
            for (appendDsv41SmatCliff(&vrows_buf, plan_host.cliffs.verifyCliffWidths(v_max, &vrows_buf), v_max, 2, smat_min_r)) |vrows| {
                const max_v = reach -| vrows;
                const pend_v = pendPos(max_v, max_r);
                try measureProbe(m, p, .{ .phase = .forward, .rows = vrows, .n = pend_v, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = m.route_spec });
                probes += 1;
                if (max_v != pend_v) {
                    try measureProbe(m, p, .{ .phase = .forward, .rows = vrows, .n = max_v, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = m.route_spec });
                    probes += 1;
                }
                if ((vrows == v_max or vrows == spec_v_max) and spec_off_differs) {
                    try measureProbe(m, p, .{ .phase = .forward, .rows = vrows, .n = max_v, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = false });
                    probes += 1;
                }
            }
            if (cfg_mod.verifyMaskTau() > 0.0) {
                var mask_rows_buf: [plan_host.cliffs.verify_buf_len + 2]usize = undefined;
                const mask_base = verifyMaskProbeWidths(v_max, spec_v_max, exl3.kernels.gemmNaxOn(), &mask_rows_buf);
                const mask_rows = if (exl3.kernels.gemmNaxOn()) mask_base else appendDsv41SmatCliff(&mask_rows_buf, mask_base, v_max, 2, smat_min_r);
                for (mask_rows) |vrows| {
                    const max_v = reach -| vrows;
                    const pend_v = pendPos(max_v, max_r);
                    try measureProbe(m, p, .{ .phase = .forward, .rows = vrows, .n = pend_v, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = m.route_spec, .verify_mask_exact_rows = 1 });
                    probes += 1;
                    if (max_v != pend_v) {
                        try measureProbe(m, p, .{ .phase = .forward, .rows = vrows, .n = max_v, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = m.route_spec, .verify_mask_exact_rows = 1 });
                        probes += 1;
                    }
                    if (spec_off_differs) {
                        try measureProbe(m, p, .{ .phase = .forward, .rows = vrows, .n = pend_v, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = false, .verify_mask_exact_rows = 1 });
                        probes += 1;
                        if (max_v != pend_v) {
                            try measureProbe(m, p, .{ .phase = .forward, .rows = vrows, .n = max_v, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = false, .verify_mask_exact_rows = 1 });
                            probes += 1;
                        }
                    }
                }
            }
            const max_v = reach -| v_max;
            const pend_v = pendPos(max_v, max_r);
            const fv_pos = [_]usize{ pend_v, max_v };
            for (fv_pos, 0..) |p0, pi| {
                if (pi > 0 and p0 == fv_pos[0]) continue;
                for ([_]usize{ 1, v_max }) |keep| {
                    try measureProbe(m, p, .{ .phase = .finish_verify, .rows = v_max, .n = p0, .keep = keep, .verify = true });
                    probes += 1;
                }
            }
        }
        if (block_max >= 1 and reach >= block_max) {
            const w_candidates = [_]usize{
                1,
                @min(plan_host.cliffs.project_rows_max, block_max),
                @min(plan_host.cliffs.project_rows_max + 1, block_max),
                block_max,
            };
            for (w_candidates, 0..) |width, wi| {
                var dup = false;
                for (w_candidates[0..wi]) |prev| {
                    if (prev == width) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                const n_deep = reach -| width;
                const n_short = @min(1, reach -| 1);
                try measureProbe(m, p, .{ .phase = .draft, .rows = width, .n = n_short, .draft_heads = .conf, .draft_short = true });
                probes += 1;
                if (n_deep != n_short or !(n_deep < m.cfg.window)) {
                    try measureProbe(m, p, .{ .phase = .draft, .rows = width, .n = n_deep, .draft_heads = .conf, .draft_short = n_deep < m.cfg.window });
                    probes += 1;
                }
                if (width == block_max) {
                    try measureProbe(m, p, .{ .phase = .draft, .rows = width, .n = n_deep, .draft_heads = .full, .draft_short = n_deep < m.cfg.window });
                    probes += 1;
                    if (cfg_mod.stochasticDraftEnabled()) {
                        try measureProbe(m, p, .{ .phase = .draft, .rows = width, .n = n_deep, .draft_heads = .full, .draft_sampled = true, .draft_short = n_deep < m.cfg.window });
                        probes += 1;
                    }
                }
            }
        }
    }

    // 3. Joined forward envelopes.
    if (p.joined > 1) {
        const was_serves = m.serves_rows;
        defer m.serves_rows = was_serves;
        m.serves_rows = true;

        const max_p0 = reach -| 1;
        const pend_p0 = pendPos(max_p0, max_r);
        const max_plain = @min(p.joined, store_mod.max_joined_slots);
        var joined_buf: [plan_host.cliffs.plain_joined_buf_len]usize = undefined;
        for (appendDsv41SmatCliff(&joined_buf, plan_host.cliffs.plainJoinedWidths(p.joined, store_mod.max_joined_slots, &joined_buf), max_plain, 2, smat_min_r)) |nrows| {
            var groups: [store_mod.max_joined_slots]u32 = @splat(1);
            var ns: [store_mod.max_joined_slots]usize = @splat(max_p0);
            try measureProbe(m, p, .{
                .phase = .joined,
                .rows = nrows,
                .groups = groups[0..nrows],
                .ns = ns[0..nrows],
                .lazy_head = m.lazy_head,
                .route_spec = m.route_spec,
            });
            probes += 1;
            if (nrows == max_plain) {
                if (m.lazy_head) {
                    try measureProbe(m, p, .{
                        .phase = .joined,
                        .rows = nrows,
                        .groups = groups[0..nrows],
                        .ns = ns[0..nrows],
                        .lazy_head = false,
                        .route_spec = m.route_spec,
                    });
                    probes += 1;
                }
                for (0..nrows) |k| {
                    ns[k] = switch (k % 3) {
                        0 => 0,
                        1 => pend_p0,
                        else => max_p0,
                    };
                }
                try measureProbe(m, p, .{
                    .phase = .joined,
                    .rows = nrows,
                    .groups = groups[0..nrows],
                    .ns = ns[0..nrows],
                    .lazy_head = m.lazy_head,
                    .route_spec = m.route_spec,
                });
                probes += 1;
                if (nrows > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) and m.dspark_exact and exl3.kernels.gemmNaxOn()) {
                    try measureProbe(m, p, .{
                        .phase = .joined,
                        .rows = nrows,
                        .groups = groups[0..nrows],
                        .ns = ns[0..nrows],
                        .lazy_head = m.lazy_head,
                        .route_spec = m.route_spec,
                        .lm_head_nax = true,
                    });
                    probes += 1;
                }
                if (m.dspark != null and nrows >= 3) {
                    const v_w = probeVerifyRows(m, nrows);
                    if (v_w >= 2) {
                        var vgroups: [store_mod.max_joined_slots]u32 = @splat(1);
                        vgroups[0] = v_w;
                        const slots = nrows - v_w + 1;
                        var vns: [store_mod.max_joined_slots]usize = @splat(reach -| v_w);
                        try measureProbe(m, p, .{
                            .phase = .joined,
                            .rows = nrows,
                            .groups = vgroups[0..slots],
                            .ns = vns[0..slots],
                            .lazy_head = false,
                            .route_spec = m.route_spec,
                        });
                        probes += 1;
                        if (nrows > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) and m.dspark_exact and exl3.kernels.gemmNaxOn()) {
                            try measureProbe(m, p, .{
                                .phase = .joined,
                                .rows = nrows,
                                .groups = vgroups[0..slots],
                                .ns = vns[0..slots],
                                .lazy_head = false,
                                .route_spec = m.route_spec,
                                .lm_head_nax = true,
                            });
                            probes += 1;
                        }
                    }
                }
            }
        }
    }

    // 4. Grouped DSpark ticks (`dsv41_sched.groupForward`): batch draft, verify rows and joined finish.
    if (p.joined > 1 and m.dspark != null) {
        const was_serves = m.serves_rows;
        defer m.serves_rows = was_serves;
        m.serves_rows = true;
        var ticks: GroupTicks = .{ .m = m, .gpa = gpa, .reach = reach, .joined = p.joined };
        try ticks.widest(Measure{ .p = p });
        probes += ticks.ran;
    }

    // 5. Ablated narrow worst-case probes so ablated decode/draft/verify/joined stay on the D97 arena.
    if (m.loop == null) {
        if (max_narrow > 0) {
            var abl_narrow_buf: [plan_host.cliffs.narrow_buf_len]usize = undefined;
            for (appendDsv41SmatCliff(&abl_narrow_buf, plan_host.cliffs.narrowCliffWidths(max_narrow, &abl_narrow_buf), max_narrow, 1, smat_min_r)) |rows| {
                const max_p0 = reach -| rows;
                const pend_p0 = pendPos(max_p0, max_r);
                const lazy = rows == 1 and m.lazy_head;
                try measureProbe(m, p, .{ .phase = .forward, .rows = rows, .n = max_p0, .want = .last, .lazy_head = lazy, .route_spec = false, .ablated = true });
                probes += 1;
                if (pend_p0 != max_p0) {
                    try measureProbe(m, p, .{ .phase = .forward, .rows = rows, .n = pend_p0, .want = .last, .lazy_head = lazy, .route_spec = false, .ablated = true });
                    probes += 1;
                }
                if (lazy) {
                    try measureProbe(m, p, .{ .phase = .forward, .rows = 1, .n = max_p0, .want = .last, .lazy_head = false, .route_spec = false, .ablated = true });
                    probes += 1;
                }
            }
            if (has_vision) {
                try measureProbe(m, p, .{ .phase = .forward, .rows = 1, .n = reach -| 1, .want = .last, .has_img = true, .route_spec = false, .ablated = true });
                probes += 1;
                if (max_narrow > 1) {
                    try measureProbe(m, p, .{ .phase = .forward, .rows = max_narrow, .n = reach -| max_narrow, .want = .last, .has_img = true, .route_spec = false, .ablated = true });
                    probes += 1;
                }
            }
        }
        if (m.hasVerifySlack()) {
            const block_max: usize = if (m.dspark != null) @min(@as(usize, m.cfg.dspark.block), cfg_mod.ring_slack) else 0;
            const v_max = @min(verifyMax(m), reach);
            if (v_max >= 2) {
                const max_v = reach -| v_max;
                const pend_v = pendPos(max_v, max_r);
                try measureProbe(m, p, .{ .phase = .forward, .rows = v_max, .n = max_v, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = false, .ablated = true });
                probes += 1;
                if (pend_v != max_v) {
                    try measureProbe(m, p, .{ .phase = .forward, .rows = v_max, .n = pend_v, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = false, .ablated = true });
                    probes += 1;
                }
                if (v_max > plan_host.cliffs.project_rows_max) {
                    const seg_v = plan_host.cliffs.project_rows_max;
                    try measureProbe(m, p, .{ .phase = .forward, .rows = seg_v, .n = reach -| seg_v, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = false, .ablated = true });
                    probes += 1;
                }
            }
            if (block_max >= 1 and reach >= block_max) {
                const n_deep = reach -| block_max;
                const n_short = @min(@as(usize, 1), reach -| 1);
                const short_deep = n_deep < m.cfg.window;
                try measureProbe(m, p, .{ .phase = .draft, .rows = block_max, .n = n_short, .draft_heads = .full, .draft_short = true, .route_spec = false, .ablated = true });
                probes += 1;
                if (n_deep != n_short or !short_deep) {
                    try measureProbe(m, p, .{ .phase = .draft, .rows = block_max, .n = n_deep, .draft_heads = .full, .draft_short = short_deep, .route_spec = false, .ablated = true });
                    probes += 1;
                }
                if (cfg_mod.stochasticDraftEnabled()) {
                    try measureProbe(m, p, .{ .phase = .draft, .rows = block_max, .n = n_deep, .draft_heads = .full, .draft_sampled = true, .draft_short = short_deep, .route_spec = false, .ablated = true });
                    probes += 1;
                }
            }
        }
        if (p.joined > 1) {
            const was_serves = m.serves_rows;
            defer m.serves_rows = was_serves;
            m.serves_rows = true;
            const slot_cap = @min(store_mod.max_joined_slots, store_mod.joinedSlotsCap());
            const slots = @min(p.joined, slot_cap);
            const nax_eligible = m.dspark_exact and exl3.kernels.gemmNaxOn();
            if (slots >= 2) {
                var agroups: [store_mod.max_joined_slots]u32 = @splat(1);
                var ans: [store_mod.max_joined_slots]usize = @splat(reach -| 1);
                try measureProbe(m, p, .{
                    .phase = .joined,
                    .rows = slots,
                    .groups = agroups[0..slots],
                    .ns = ans[0..slots],
                    .lazy_head = false,
                    .route_spec = false,
                    .ablated = true,
                });
                probes += 1;
                if (slots > plan_host.cliffs.project_rows_max) {
                    const seg_slots = plan_host.cliffs.project_rows_max;
                    try measureProbe(m, p, .{
                        .phase = .joined,
                        .rows = seg_slots,
                        .groups = agroups[0..seg_slots],
                        .ns = ans[0..seg_slots],
                        .lazy_head = false,
                        .route_spec = false,
                        .ablated = true,
                    });
                    probes += 1;
                }
                if (nax_eligible and slots > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX))) {
                    try measureProbe(m, p, .{
                        .phase = .joined,
                        .rows = slots,
                        .groups = agroups[0..slots],
                        .ns = ans[0..slots],
                        .lazy_head = false,
                        .route_spec = false,
                        .lm_head_nax = true,
                        .ablated = true,
                    });
                    probes += 1;
                }
            }
            if (m.dspark != null and slot_cap >= 2) {
                const v_w: usize = @min(@as(usize, probeVerifyRows(m, p.joined)), p.joined - 1);
                if (v_w >= 2 and p.joined >= 3) {
                    const target_slots = @min(slot_cap, p.joined - v_w + 1);
                    var vgroups: [store_mod.max_joined_slots]u32 = undefined;
                    var rem = p.joined;
                    var vslots: usize = 0;
                    while (rem > 0 and vslots < target_slots) : (vslots += 1) {
                        const left_slots = target_slots - vslots;
                        const w = @min(rem -| (left_slots - 1), v_w);
                        const cw = @max(@as(usize, 1), w);
                        vgroups[vslots] = @intCast(cw);
                        rem -|= cw;
                    }
                    const vrows = p.joined - rem;
                    var vns: [store_mod.max_joined_slots]usize = @splat(reach -| v_w);
                    try measureProbe(m, p, .{
                        .phase = .joined,
                        .rows = vrows,
                        .groups = vgroups[0..vslots],
                        .ns = vns[0..vslots],
                        .lazy_head = false,
                        .route_spec = false,
                        .ablated = true,
                    });
                    probes += 1;
                    if (nax_eligible and vrows > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX))) {
                        try measureProbe(m, p, .{
                            .phase = .joined,
                            .rows = vrows,
                            .groups = vgroups[0..vslots],
                            .ns = vns[0..vslots],
                            .lazy_head = false,
                            .route_spec = false,
                            .lm_head_nax = true,
                            .ablated = true,
                        });
                        probes += 1;
                    }
                }
                const block_max: usize = @min(@as(usize, m.cfg.dspark.block), cfg_mod.ring_slack);
                if (block_max >= 1) {
                    var dgroups: [store_mod.max_joined_slots]u32 = undefined;
                    var dns: [store_mod.max_joined_slots]usize = @splat(reach -| block_max);
                    const dk_max = @min(p.joined, slot_cap);
                    const dk_wide: usize = if (block_max >= 2 and p.joined >= 3)
                        @max(@as(usize, 2), @min(slot_cap, (p.joined + block_max - 1) / block_max))
                    else
                        0;
                    for ([_]usize{ dk_wide, dk_max }, 0..) |dk, di| {
                        if (dk < 2) continue;
                        if (di == 1 and dk == dk_wide) continue;
                        GroupTicks.frontDraftSplit(block_max, p.joined, dgroups[0..dk]);
                        var dsum: usize = 0;
                        for (dgroups[0..dk]) |w| dsum += w;
                        try measureProbe(m, p, .{
                            .phase = .draft_batch,
                            .rows = dsum,
                            .groups = dgroups[0..dk],
                            .ns = dns[0..dk],
                            .draft_heads = .conf,
                            .route_spec = false,
                            .ablated = true,
                        });
                        probes += 1;
                    }
                }
            }
        }
    }

    const narrow_layout = plan.region.withNarrowHeadroom(p.narrow, p.alignment);
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[dsv41-plan] TP{d} ({d} local heads): {d} worst-case probes to {d}: raw narrow scratch {d} KB (with headroom {d} KB), host ring {d} KB x 2; recorded in {d} ms\n", .{
        tp.effSize(),             m.cfg.heads,            probes,
        reach,                    p.narrow.scratch >> 10, narrow_layout.scratch >> 10,
        narrow_layout.host >> 10, ms,
    });
    return p.narrow;
}

/// Folds `passes` into `most` as a wide chunk places them (`wideAhead` / `wideState` begin with the same band).
fn foldWide(p: *const Plans, most: *plan.region.Need, passes: *const plan.probe.Passes) !void {
    try plan.probe.foldNeedSplit(p.gpa, most, passes, p.alignment, p.guard, plan.region.wide_band_limit);
}

/// Per index ratio below `below`, the last chunk start whose every span still scans its keys densely (at most
/// `index_stream_tile` of them); `0` is left out, being recorded anyway.
fn lastDenseStarts(m: *const Model, rows: usize, below: usize, out: *[8]usize) []const usize {
    var n: usize = 0;
    for (0..m.cfg.layers) |li| {
        const r: usize = m.cfg.ratios[li];
        if (r == 0 or !m.cfg.isIndexSource(li) or n == out.len) continue;
        const p0 = (m.index_stream_tile * r + r - 1) -| rows;
        if (p0 == 0 or p0 >= below or std.mem.indexOfScalar(usize, out[0..n], p0) != null) continue;
        out[n] = p0;
        n += 1;
    }
    return out[0..n];
}

/// Measures the wide scratch and host-ring bytes needed by `rows`-row prefill chunks (normal + vision + CED split).
pub fn regionAt(m: *Model, p: *Plans, rows: usize) !plan.region.Need {
    if (p.wide_cache.get(rows)) |cached| {
        p.region = cached;
        p.region_rows = rows;
        return cached;
    }
    if (rows == 0 or p.reach == 0) {
        p.region = .{};
        p.region_rows = 0;
        return .{};
    }

    core.holdDryStorePool();
    defer core.releaseDryStorePool();
    const most = try measureModes(m, .{ p, rows }, wideNeed);
    try p.wide_cache.put(p.gpa, rows, most);
    p.envelope_dirty = true;
    p.region = most;
    p.region_rows = rows;
    return most;
}

fn wideNeed(m: *Model, p: *Plans, rows: usize) !plan.region.Need {
    const gpa = p.gpa;
    var cache = try DryStateCache.init(m, gpa, p.reach);
    defer cache.deinit();
    const prev_cache = narrow_cache_tls;
    narrow_cache_tls = &cache;
    defer narrow_cache_tls = prev_cache;
    var most: plan.region.Need = .{};
    const max_r = maxRatio(&m.cfg);
    const p0_hi = p.reach -| rows;
    const p0_pend = pendPos(p0_hi, max_r);

    // Deepest chunk under both fills & token seeds.
    inline for (.{ .{ .zeros, .zeros }, .{ .ramp, .spread } }) |seed| {
        var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = rows, .n = p0_hi, .want = .last, .route_spec = false }, p.reach, seed[0], seed[1], &cache);
        defer passes.deinit();
        try foldWide(p, &most, &passes);
    }
    // Shallow & pending-KV-boundary wide chunks.
    const extra_pos = [_]usize{ 0, p0_pend };
    for (extra_pos, 0..) |p0, pi| {
        if (p0 == p0_hi) continue;
        if (pi > 0 and p0 == extra_pos[0]) continue;
        var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = rows, .n = p0, .want = .last, .route_spec = false }, p.reach, .zeros, .zeros, &cache);
        defer passes.deinit();
        try foldWide(p, &most, &passes);
    }
    // The band's span temporaries grow with the start until the indexer streams, so the last dense start bounds them.
    // Probe both zero and spread token seeds so routed-MoE window padding across all rate groups is covered at each
    // dense-to-streaming boundary, not only at `p0_hi`.
    var dense_buf: [8]usize = undefined;
    for (lastDenseStarts(m, rows, p0_hi, &dense_buf)) |p0| {
        inline for (.{ .{ .zeros, .zeros }, .{ .ramp, .spread } }) |seed| {
            var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = rows, .n = p0, .want = .last, .route_spec = false }, p.reach, seed[0], seed[1], &cache);
            defer passes.deinit();
            try foldWide(p, &most, &passes);
        }
    }
    // Near-chunk tails (final span, chunk - 1, rows = 64 for BM=64 MXFP8 INT8 & Class.d Split-K NAX partials,
    // and both edges of mid-tier BM=32 BN=64 MoE INT8 NAX width whenever `rows` enters `.bm32_bn64`).
    const span = @min(@as(usize, @import("../prefill_plan.zig").final_span_rows), rows);
    const bm64_tail: usize = if (rows > 64) 64 else 0;
    const bm32_edges: [2]usize = if (exl3.kernels.gemmNaxOn())
        moeI8Bm32WarmEdges(rows, m.cfg.experts, @intCast(m.cfg.top_k), exl3.device.current().class)
    else
        .{ 0, 0 };
    const gate_cut: [2]usize = if (m.cfg.expert_dec != null and exl3.kernels.gemmNaxOn())
        exl3.policy.routedInt8GateWarmRowsFor(rows, m.cfg.experts, @intCast(m.cfg.top_k), exl3.device.current().class, m.cfg.expert_tile_order == .pair_major, exl3.kernels.int8MoeOverride())
    else
        .{ 0, 0 };
    const tails = [_]usize{ rows -| 1, span, bm64_tail, bm32_edges[0], bm32_edges[1], gate_cut[0] };
    for (tails, 0..) |extra_rows, ti| {
        if (extra_rows <= 16 or extra_rows >= rows) continue;
        var dup = false;
        for (tails[0..ti]) |prev| {
            if (prev == extra_rows) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        const p0 = p.reach -| extra_rows;
        if (extra_rows == rows -| 1 or extra_rows == gate_cut[0]) {
            inline for (.{ .{ .zeros, .zeros }, .{ .ramp, .spread } }) |seed| {
                var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = extra_rows, .n = p0, .want = .last, .route_spec = false }, p.reach, seed[0], seed[1], &cache);
                defer passes.deinit();
                try foldWide(p, &most, &passes);
            }
        } else {
            var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = extra_rows, .n = p0, .want = .last, .route_spec = false }, p.reach, .zeros, .zeros, &cache);
            defer passes.deinit();
            try foldWide(p, &most, &passes);
        }
    }
    const has_vision = hasVisionRows(m) and p.reach >= rows;
    const ced_active = m.ced_split != null and rows > m.cfg.window and p.reach >= rows;

    // Vision-spliced wide chunk (deepest start + dense-to-streaming boundaries + near-chunk tail; vision disables
    // 2-microbatch TP overlap via `microEligible`, so dense starts run the full unsplit `rows`-row encoder plus
    // per-row `gate_bias_vl`, and odd non-SPAN-aligned tails also fall off `engramShardFits`/`spIndexFits`).
    if (has_vision) {
        inline for (.{ .{ .zeros, .zeros }, .{ .ramp, .spread } }) |seed| {
            var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = rows, .n = p0_hi, .want = .last, .has_img = true, .route_spec = false }, p.reach, seed[0], seed[1], &cache);
            defer passes.deinit();
            try foldWide(p, &most, &passes);
        }
        if (ced_active) {
            const vis_ced_p0s = [_]usize{ 0, p0_hi };
            for (vis_ced_p0s, 0..) |p0, pi| {
                if (pi > 0 and p0 == 0) continue;
                inline for (.{ .{ .zeros, .zeros }, .{ .ramp, .spread } }) |seed| {
                    var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = rows, .n = p0, .want = .last, .has_img = true, .ced_skip = true, .route_spec = false }, p.reach, seed[0], seed[1], &cache);
                    defer passes.deinit();
                    try foldWide(p, &most, &passes);
                }
            }
        }
        for (lastDenseStarts(m, rows, p0_hi, &dense_buf)) |p0| {
            inline for (.{ .{ .zeros, .zeros }, .{ .ramp, .spread } }) |seed| {
                var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = rows, .n = p0, .want = .last, .has_img = true, .route_spec = false }, p.reach, seed[0], seed[1], &cache);
                defer passes.deinit();
                try foldWide(p, &most, &passes);
            }
            if (ced_active) {
                var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = rows, .n = p0, .want = .last, .has_img = true, .ced_skip = true, .route_spec = false }, p.reach, .ramp, .spread, &cache);
                defer passes.deinit();
                try foldWide(p, &most, &passes);
            }
        }
        const vis_tail = rows -| 1;
        if (vis_tail > 16 and vis_tail < rows) {
            const tail_p0 = p.reach -| vis_tail;
            inline for (.{ .{ .zeros, .zeros }, .{ .ramp, .spread } }) |seed| {
                var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = vis_tail, .n = tail_p0, .want = .last, .has_img = true, .route_spec = false }, p.reach, seed[0], seed[1], &cache);
                defer passes.deinit();
                try foldWide(p, &most, &passes);
            }
        }
    }
    // CED split wide chunk.
    if (ced_active) {
        const p0s = [_]usize{ 0, p0_hi };
        for (p0s, 0..) |p0, pi| {
            if (pi > 0 and p0 == 0) continue;
            inline for (.{ .{ .zeros, .zeros }, .{ .ramp, .spread } }) |seed| {
                var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = rows, .n = p0, .want = .last, .ced_skip = true, .route_spec = false }, p.reach, seed[0], seed[1], &cache);
                defer passes.deinit();
                try foldWide(p, &most, &passes);
            }
        }
    }

    // Wide BurstEdit verify + finish_verify (`m.verifySlack() > ring_slack`):
    // fold full-vocab wide verify (`want = .all, verify = true`) and rollback/commit `finish_verify` into
    // `wideNeed` so wide solo verify rounds never overflow the wide arena.
    if (m.hasVerifySlack() and m.verifySlack() > cfg_mod.ring_slack) {
        const burst_v: usize = @min(@as(usize, m.verifySlack()), p.reach);
        if (burst_v > cfg_mod.ring_slack) {
            const bv_hi = p.reach -| burst_v;
            const bv_pend = pendPos(bv_hi, max_r);
            inline for (.{ .{ .zeros, .zeros }, .{ .ramp, .spread } }) |seed| {
                var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = burst_v, .n = bv_hi, .want = .all, .verify = true, .route_spec = false }, p.reach, seed[0], seed[1], &cache);
                defer passes.deinit();
                try foldWide(p, &most, &passes);
            }
            if (bv_pend != bv_hi) {
                var passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = burst_v, .n = bv_pend, .want = .all, .verify = true, .route_spec = false }, p.reach, .zeros, .zeros, &cache);
                defer passes.deinit();
                try foldWide(p, &most, &passes);
            }
            const fv_pos = [_]usize{ bv_pend, bv_hi };
            for (fv_pos, 0..) |p0, pi| {
                if (pi > 0 and p0 == fv_pos[0]) continue;
                for ([_]usize{ 1, burst_v }) |keep| {
                    var passes = try recordPassesCached(m, gpa, .{ .phase = .finish_verify, .rows = burst_v, .n = p0, .keep = keep, .verify = true }, p.reach, .zeros, .zeros, &cache);
                    defer passes.deinit();
                    try foldWide(p, &most, &passes);
                }
            }
        }
    }

    // The band's own first fit still moves its peak with the start, so the region holds every aligned start.
    const sweep = try sweepRegion(m, p, rows, most);
    most = most.max(sweep.need);
    var moving_ask = sweep.moving_ask;
    // `sweepRegion` runs `.zeros/.zeros` probes across starts; also probe each mode's worst start with
    // `.ramp/.spread` so multi-expert / multi-rate-group routing scratch at that start is folded into `most`.
    if (sweep.plain_worst_at != p0_hi and sweep.plain_worst_at + rows <= p.reach) {
        var spread_passes = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = rows, .n = sweep.plain_worst_at, .want = .last, .route_spec = false }, p.reach, .ramp, .spread, &cache);
        defer spread_passes.deinit();
        try foldWide(p, &most, &spread_passes);
    }
    if (ced_active) if (sweep.ced_worst_at) |ced_at| {
        if (ced_at != 0 and ced_at != p0_hi and ced_at + rows <= p.reach) {
            var ced_spread = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = rows, .n = ced_at, .want = .last, .ced_skip = true, .route_spec = false }, p.reach, .ramp, .spread, &cache);
            defer ced_spread.deinit();
            try foldWide(p, &most, &ced_spread);
        }
    };
    // Vision-spliced chunks disable 2-microbatch encoder overlap (`microEligible` requires `p.img.ctx == null`),
    // keep `img` live across all layers, and allocate `[rows, E]` FP32 `gate_bias_vl` in every layer's router.
    // Sweep aligned starts with `has_img = true` (plain + CED split) so dense-indexer starts like `pos = 65536`
    // are covered under the unsplit encoder path rather than only at `p0_hi`.
    if (has_vision) {
        const vis_sweep = try sweepVisionRegion(m, p, rows, most);
        most = most.max(vis_sweep.need);
        moving_ask = @max(moving_ask, vis_sweep.moving_ask);
        if (vis_sweep.plain_worst_at != p0_hi and vis_sweep.plain_worst_at + rows <= p.reach) {
            var vis_spread = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = rows, .n = vis_sweep.plain_worst_at, .want = .last, .has_img = true, .route_spec = false }, p.reach, .ramp, .spread, &cache);
            defer vis_spread.deinit();
            try foldWide(p, &most, &vis_spread);
        }
        if (ced_active) if (vis_sweep.ced_worst_at) |ced_at| {
            if (ced_at != 0 and ced_at != p0_hi and ced_at + rows <= p.reach) {
                var vis_ced_spread = try recordPassesCached(m, gpa, .{ .phase = .wide, .rows = rows, .n = ced_at, .want = .last, .has_img = true, .ced_skip = true, .route_spec = false }, p.reach, .ramp, .spread, &cache);
                defer vis_ced_spread.deinit();
                try foldWide(p, &most, &vis_ced_spread);
            }
        };
    }
    // A live wide chunk keeps one Split.low.high and one Split.band.high across all layers, while each dry
    // probe pins every layer to one `plan.choose` branch (e.g. all `.cache` vs all `.split`). Mixing branches
    // across layers inside one chunk reaches `max(low) + max(band)`.
    // When a start-dependent ask outgrows `wide_band_limit` (e.g. 64K `index_stream_tile` dense score tiles),
    // `Split` places it in `low` and large blocks can shift again across starts; add explicit displacement slack.
    return applyMovingAskSlack(most.withBranchHalves(), moving_ask, plan.region.wide_band_limit, p.alignment);
}

fn alignedMovingAskSlack(moving_ask: u64, alignment: u64) u64 {
    const align_unit: u64 = if (alignment > 0 and std.math.isPowerOfTwo(alignment)) alignment else 1;
    if (moving_ask > std.math.maxInt(u64) - (align_unit - 1)) return std.math.maxInt(u64);
    return std.mem.alignForward(u64, moving_ask, align_unit);
}

/// Adds explicit wide-scratch displacement slack when a start-dependent ask exceeds `band_limit`
/// (breaking `Split`'s fixed-offset guarantee in `low`). Exact no-op whenever `moving_ask <= band_limit`.
pub fn applyMovingAskSlack(need: plan.region.Need, moving_ask: u64, band_limit: u64, alignment: u64) plan.region.Need {
    if (moving_ask <= band_limit or need.scratch == 0) return need;
    const slack = alignedMovingAskSlack(moving_ask, alignment);
    var out = need;
    out.scratch = out.scratch +| slack;
    return out;
}

pub const SweepStats = struct {
    need: plan.region.Need = .{},
    worst_at: usize = 0,
    plain_worst_at: usize = 0,
    ced_worst_at: ?usize = null,
    moving_ask: u64 = 0,
    starts: usize = 0,
    dry_probes: usize = 0,
};

fn lcmUsize(a: usize, b: usize) usize {
    if (a == 0 or b == 0) return @max(a, b);
    return (a / std.math.gcd(a, b)) *| b;
}

const IndexSpec = struct {
    r: usize,
    shift: usize,
    L_eff: usize,
    cand: bool,
};

const AffineAsk = struct {
    idx: usize,
    base: i128,
    slope: i128,
};

fn recordSweepAt(m: *Model, p: *const Plans, rows: usize, start: usize, ced_skip: bool, has_img: bool, stats: *SweepStats) !Passes {
    stats.dry_probes += 1;
    const prev_skip = dsv41_model.dry_skip_greedy_choose_tls.get().*;
    if (m.cfg.vocab > 1024) dsv41_model.dry_skip_greedy_choose_tls.get().* = true;
    defer dsv41_model.dry_skip_greedy_choose_tls.get().* = prev_skip;
    return recordPassesCached(m, p.gpa, .{ .phase = .wide, .rows = rows, .n = start, .want = .last, .has_img = has_img, .ced_skip = ced_skip, .route_spec = false }, p.reach, .zeros, .zeros, narrow_cache_tls);
}

fn foldSweepTrace(
    p: *const Plans,
    tr: *const plan_trace.Trace,
    start: usize,
    fixed_sizes: *const std.AutoHashMapUnmanaged(u64, void),
    stats: *SweepStats,
) !plan.region.Need {
    const one = try plan.region.needSplit(p.gpa, tr, p.alignment, p.guard, plan.region.wide_band_limit);
    if (one.scratch > stats.need.scratch) stats.worst_at = start;
    stats.need = stats.need.max(one);
    for (tr.asks) |a| {
        if (!a.host and !a.external and !fixed_sizes.contains(a.bytes)) {
            stats.moving_ask = @max(stats.moving_ask, a.bytes);
        }
    }
    return one;
}

fn foldSweepPasses(
    p: *const Plans,
    passes: *const Passes,
    start: usize,
    fixed_sizes: *const std.AutoHashMapUnmanaged(u64, void),
    stats: *SweepStats,
) !plan.region.Need {
    var one: plan.region.Need = .{};
    for (passes.traces) |*tr| {
        one = one.max(try foldSweepTrace(p, tr, start, fixed_sizes, stats));
    }
    stats.starts += 1;
    return one;
}

fn sameScratchAskSizes(gpa: std.mem.Allocator, a: *const Passes, b: *const Passes) !bool {
    if (a.traces.len != b.traces.len) return false;
    var sizes_a: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer sizes_a.deinit(gpa);
    var sizes_b: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer sizes_b.deinit(gpa);
    for (a.traces, b.traces) |ta, tb| {
        sizes_a.clearRetainingCapacity();
        sizes_b.clearRetainingCapacity();
        for (tb.asks) |ask| {
            if (!ask.host and !ask.external) try sizes_b.put(gpa, ask.bytes, {});
        }
        for (ta.asks) |ask| {
            if (!ask.host and !ask.external) {
                if (!sizes_b.contains(ask.bytes)) return false;
                try sizes_a.put(gpa, ask.bytes, {});
            }
        }
        if (sizes_a.count() != sizes_b.count()) return false;
    }
    return true;
}

/// Verifies that every pass in `lo_passes`, `mid_passes`, `hi_passes` has identical trace structure and exact integer
/// affine ask sizes along the arithmetic progression `k_lo, k_lo + step_k, ..., k_hi`. When verified, evaluates all
/// remaining interior points directly in `plan.region.needSplit` without further dry recordings and returns `true`.
fn tryEvalAffineInterval(
    p: *const Plans,
    rows: usize,
    k_lo: usize,
    lo_passes: *const Passes,
    k_mid: usize,
    mid_passes: *const Passes,
    k_hi: usize,
    hi_passes: *const Passes,
    step_k: usize,
    fixed_sizes: *const std.AutoHashMapUnmanaged(u64, void),
    stats: *SweepStats,
) !bool {
    if (lo_passes.traces.len != mid_passes.traces.len or lo_passes.traces.len != hi_passes.traces.len) return false;
    const d_k: i128 = @intCast((k_hi - k_lo) / step_k);
    const d_m: i128 = @intCast((k_mid - k_lo) / step_k);
    if (d_k <= 2) return true;

    for (lo_passes.traces, mid_passes.traces, hi_passes.traces) |a, mid, b| {
        if (a.asks.len != mid.asks.len or a.asks.len != b.asks.len) return false;
        if (a.events.len != mid.events.len or a.events.len != b.events.len) return false;
        for (a.events, mid.events, b.events) |ea, em, eb| {
            if (!std.meta.eql(ea, em) or !std.meta.eql(ea, eb)) return false;
        }
        for (a.asks, mid.asks, b.asks) |aa, am, ab| {
            if (aa.host != am.host or aa.host != ab.host) return false;
            if (aa.external != am.external or aa.external != ab.external) return false;
            if (aa.death != am.death or aa.death != ab.death) return false;
            const delta: i128 = @as(i128, ab.bytes) - @as(i128, aa.bytes);
            if (@rem(delta, d_k) != 0) return false;
            const slope = @divExact(delta, d_k);
            if (@as(i128, aa.bytes) + slope * d_m != @as(i128, am.bytes)) return false;
        }
    }

    const gpa = p.gpa;
    const total_steps: usize = @intCast(d_k);
    const mid_step: usize = @intCast(d_m);
    for (lo_passes.traces, hi_passes.traces) |a, b| {
        var changing: std.ArrayList(AffineAsk) = .empty;
        defer changing.deinit(gpa);
        for (a.asks, b.asks, 0..) |aa, ab, idx| {
            if (aa.bytes != ab.bytes) {
                const delta: i128 = @as(i128, ab.bytes) - @as(i128, aa.bytes);
                try changing.append(gpa, .{
                    .idx = idx,
                    .base = @intCast(aa.bytes),
                    .slope = @divExact(delta, d_k),
                });
                if (!aa.host and !aa.external) {
                    stats.moving_ask = @max(stats.moving_ask, @max(aa.bytes, ab.bytes));
                }
            }
        }
        if (changing.items.len == 0) continue;

        const asks_buf = try gpa.dupe(plan_trace.Ask, a.asks);
        defer gpa.free(asks_buf);
        const synth: plan_trace.Trace = .{ .gpa = gpa, .asks = asks_buf, .events = a.events };
        var j: usize = 1;
        while (j < total_steps) : (j += 1) {
            if (j == mid_step) continue;
            const j_i: i128 = @intCast(j);
            for (changing.items) |ch| {
                asks_buf[ch.idx].bytes = @intCast(ch.base + ch.slope * j_i);
            }
            const start = (k_lo + j * step_k) * rows;
            const one = try plan.region.needSplit(gpa, &synth, p.alignment, p.guard, plan.region.wide_band_limit);
            if (one.scratch > stats.need.scratch) stats.worst_at = start;
            stats.need = stats.need.max(one);
            for (changing.items) |ch| {
                const ask = asks_buf[ch.idx];
                if (!ask.host and !ask.external and !fixed_sizes.contains(ask.bytes)) {
                    stats.moving_ask = @max(stats.moving_ask, ask.bytes);
                }
            }
        }
    }
    stats.starts += total_steps - 2;
    return true;
}

fn sweepProg(
    m: *Model,
    p: *const Plans,
    rows: usize,
    ced_skip: bool,
    has_img: bool,
    k_lo: usize,
    lo_passes: *const Passes,
    k_hi: usize,
    hi_passes: *const Passes,
    step_k: usize,
    fixed_sizes: *const std.AutoHashMapUnmanaged(u64, void),
    stats: *SweepStats,
) !void {
    const d_k = (k_hi - k_lo) / step_k;
    if (d_k <= 1) return;
    const d_m = d_k / 2;
    const k_mid = k_lo + d_m * step_k;
    var mid_passes = try recordSweepAt(m, p, rows, k_mid * rows, ced_skip, has_img, stats);
    defer mid_passes.deinit();
    _ = try foldSweepPasses(p, &mid_passes, k_mid * rows, fixed_sizes, stats);
    if (d_k == 2) return;
    if (try tryEvalAffineInterval(p, rows, k_lo, lo_passes, k_mid, &mid_passes, k_hi, hi_passes, step_k, fixed_sizes, stats)) {
        return;
    }
    try sweepProg(m, p, rows, ced_skip, has_img, k_lo, lo_passes, k_mid, &mid_passes, step_k, fixed_sizes, stats);
    try sweepProg(m, p, rows, ced_skip, has_img, k_mid, &mid_passes, k_hi, hi_passes, step_k, fixed_sizes, stats);
}

fn addCutPoint(gpa: std.mem.Allocator, cuts: *std.ArrayList(usize), k: usize, lo_k: usize, hi_k: usize) !void {
    if (k < lo_k or k > hi_k) return;
    try cuts.append(gpa, k);
}

fn addThresholdCuts(
    gpa: std.mem.Allocator,
    cuts: *std.ArrayList(usize),
    rows: usize,
    lo_k: usize,
    hi_k: usize,
    sp: IndexSpec,
    boundary_keys: usize,
) !void {
    const b0 = @min(sp.L_eff, dsv41_weights.SPAN);
    const b_last = sp.L_eff;
    const tok_lo = boundary_keys *| sp.r;
    const tok_hi = (boundary_keys +| 1) *| sp.r;
    const k_start = (tok_lo -| (sp.shift + b_last)) / rows;
    const k_end = ((tok_hi -| (sp.shift + b0)) +| (rows - 1)) / rows;
    var k = k_start;
    while (k <= k_end and k <= hi_k) : (k += 1) {
        try addCutPoint(gpa, cuts, k, lo_k, hi_k);
    }
}

/// Largest compressed-KV row count `nc` at which `tryHoistFp4Comp` / `attnFusedPacked` still hoist FP4 dequant
/// for a `query_rows`-row wide attention pass; `0` when hoisting is ineligible on `m`.
pub fn effectiveHoistMaxNc(m: *const Model, query_rows: usize) usize {
    const cap = dsv41_kernels.hoistFp4MaxNc();
    const c = &m.cfg;
    if (cap == 0 or query_rows <= dsv41_weights.NARROW_ROWS) return 0;
    if (m.kv_offload != null or !m.qat_on or !m.pack_kv or !m.fused or m.act != .bfloat16) return 0;
    if (c.index_topk == 0 or !dsv41_kernels.dequantCompFp4GroupFits(c.head_dim, 16)) return 0;
    const nax = m.attn_nax and dsv41_kernels.attnNaxFits(c.heads, c.head_dim);
    // On NAX GPUs, `fp4_e4m3` NVFP4 uses the zero-hoist inline `unpack_f16` kernel; keep BF16 hoist eligibility for non-NAX M1-M4 Macs.
    const hoist_ok = if (nax)
        false
    else
        dsv41_kernels.attnFusedFits(c.heads, c.head_dim) and (c.head_dim == 256 or c.head_dim == 512);
    if (!hoist_ok) return 0;
    return @min(cap, (query_rows *| @as(usize, c.index_topk)) / 4);
}

/// The chunk start auto row-sharded index picks begin at, when a TP plan within `reach` reaches it.
fn spIndexAutoStart(m: *const Model, reach: usize) ?usize {
    if (!(tp.effSize() > 1 or m.adaptive_tp) or !mla.spIndexAutoMode()) return null;
    return if (mla.sp_index_auto_p0 > reach) null else mla.sp_index_auto_p0;
}

fn sweepRange(
    m: *Model,
    p: *const Plans,
    rows: usize,
    ced_skip: bool,
    has_img: bool,
    lo_k: usize,
    hi_k: usize,
    step_k: usize,
    specs: []const IndexSpec,
    fixed_sizes: *const std.AutoHashMapUnmanaged(u64, void),
    stats: *SweepStats,
) !void {
    if (lo_k > hi_k) return;
    const gpa = p.gpa;
    const T = @max(m.index_stream_tile, 1);
    const cs = m.cfg.cand_source;
    const bs: usize = if (cs >= 0) m.cfg.cand_block_size else 0;
    const kb: usize = if (cs >= 0) m.cfg.cand_blocks else 0;

    var cuts: std.ArrayList(usize) = .empty;
    defer cuts.deinit(gpa);
    try addCutPoint(gpa, &cuts, lo_k, lo_k, hi_k);
    try addCutPoint(gpa, &cuts, lo_k +| 1, lo_k, hi_k);
    try addCutPoint(gpa, &cuts, hi_k, lo_k, hi_k);

    // Window-read saturation (`p0 < window - 1` -> `p0 >= window - 1`).
    if (m.cfg.window > 1) {
        const wk = (m.cfg.window - 1) / rows;
        try addCutPoint(gpa, &cuts, wk, lo_k, hi_k);
        try addCutPoint(gpa, &cuts, wk +| 1, lo_k, hi_k);
    }

    // Auto row-sharded index picks switch on at a chunk start (either microbatch's), so every start around it is a cut.
    if (spIndexAutoStart(m, p.reach)) |thr| {
        var k = (thr -| rows) / rows;
        while (k <= (thr + rows - 1) / rows) : (k += 1) try addCutPoint(gpa, &cuts, k, lo_k, hi_k);
    }

    const lo_tok = lo_k *| rows;
    const hi_tok = hi_k *| rows +| rows;
    for (specs) |sp| {
        const hoist_nc = effectiveHoistMaxNc(m, sp.L_eff);
        if (hoist_nc > 0) try addThresholdCuts(gpa, &cuts, rows, lo_k, hi_k, sp, hoist_nc);
        if (sp.L_eff > dsv41_weights.SPAN) {
            const span_hoist_nc = effectiveHoistMaxNc(m, dsv41_weights.SPAN);
            if (span_hoist_nc > 0 and span_hoist_nc != hoist_nc) {
                try addThresholdCuts(gpa, &cuts, rows, lo_k, hi_k, sp, span_hoist_nc);
            }
        }
        try addThresholdCuts(gpa, &cuts, rows, lo_k, hi_k, sp, 1);
        if (m.cfg.index_topk > 0) try addThresholdCuts(gpa, &cuts, rows, lo_k, hi_k, sp, m.cfg.index_topk);
        if (sp.cand and bs > 0 and kb > 0) {
            try addThresholdCuts(gpa, &cuts, rows, lo_k, hi_k, sp, kb * bs);
            try addThresholdCuts(gpa, &cuts, rows, lo_k, hi_k, sp, 2 * kb * bs);
        }
        const last_span = ((sp.L_eff - 1) % dsv41_weights.SPAN) + 1;
        if (last_span <= 4 and m.index_nax_keys > 0) {
            try addThresholdCuts(gpa, &cuts, rows, lo_k, hi_k, sp, m.index_nax_keys);
        }
        if (last_span <= dsv41_weights.NARROW_ROWS) {
            for ([_]usize{ 16384, 32768, 131072, 262144 }) |split_b| {
                try addThresholdCuts(gpa, &cuts, rows, lo_k, hi_k, sp, split_b);
            }
        }
        // Streaming tile boundaries `m * T` falling inside `[lo_tok, hi_tok]` (only when a span exceeds `NARROW_ROWS`).
        if (sp.L_eff > dsv41_weights.NARROW_ROWS) {
            const tile_tok = T *| sp.r;
            const m_first = @max(@as(usize, 1), lo_tok / tile_tok);
            const m_last = (hi_tok / tile_tok) + 1;
            var tile_m = m_first;
            while (tile_m <= m_last) : (tile_m += 1) {
                try addThresholdCuts(gpa, &cuts, rows, lo_k, hi_k, sp, tile_m *| T);
            }
        }
    }

    std.mem.sortUnstable(usize, cuts.items, {}, std.sort.asc(usize));
    var unique_n: usize = 0;
    for (cuts.items) |k| {
        if (unique_n == 0 or cuts.items[unique_n - 1] != k) {
            cuts.items[unique_n] = k;
            unique_n += 1;
        }
    }
    const uniq = cuts.items[0..unique_n];

    for (uniq, 0..) |c, ci| {
        var cut_passes = try recordSweepAt(m, p, rows, c * rows, ced_skip, has_img, stats);
        defer cut_passes.deinit();
        _ = try foldSweepPasses(p, &cut_passes, c * rows, fixed_sizes, stats);
        if (ci + 1 >= uniq.len) break;
        const gap_lo = c + 1;
        const gap_hi = uniq[ci + 1] - 1;
        if (gap_lo > gap_hi) continue;
        for (0..step_k) |cls| {
            const rem_lo = gap_lo % step_k;
            const delta_lo = if (cls >= rem_lo) cls - rem_lo else step_k - (rem_lo - cls);
            const k_lo = gap_lo + delta_lo;
            if (k_lo > gap_hi) continue;
            const k_hi = k_lo + ((gap_hi - k_lo) / step_k) * step_k;
            var lo_passes = try recordSweepAt(m, p, rows, k_lo * rows, ced_skip, has_img, stats);
            defer lo_passes.deinit();
            _ = try foldSweepPasses(p, &lo_passes, k_lo * rows, fixed_sizes, stats);
            if (k_hi == k_lo) continue;
            var hi_passes = try recordSweepAt(m, p, rows, k_hi * rows, ced_skip, has_img, stats);
            defer hi_passes.deinit();
            _ = try foldSweepPasses(p, &hi_passes, k_hi * rows, fixed_sizes, stats);
            try sweepProg(m, p, rows, ced_skip, has_img, k_lo, &lo_passes, k_hi, &hi_passes, step_k, fixed_sizes, stats);
        }
    }
}

fn sweepMode(m: *Model, p: *const Plans, rows: usize, ced_skip: bool, has_img: bool, stats: *SweepStats) !void {
    const gpa = p.gpa;
    const p0_hi = p.reach -| rows;
    const k_max = p0_hi / rows;

    // Build `fixed_sizes` from this mode's own deepest aligned start so CED-only asks never false-warn.
    var ref_passes = try recordSweepAt(m, p, rows, k_max * rows, ced_skip, has_img, stats);
    defer ref_passes.deinit();
    var fixed_sizes: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer fixed_sizes.deinit(gpa);
    for (ref_passes.traces) |*tr| for (tr.asks) |a| {
        if (!a.host and !a.external) try fixed_sizes.put(gpa, a.bytes, {});
    };
    const ref_need = try foldSweepPasses(p, &ref_passes, k_max * rows, &fixed_sizes, stats);
    if (k_max == 0) return;

    if (k_max <= 8) {
        var k: usize = 0;
        while (k < k_max) : (k += 1) {
            var passes = try recordSweepAt(m, p, rows, k * rows, ced_skip, has_img, stats);
            defer passes.deinit();
            _ = try foldSweepPasses(p, &passes, k * rows, &fixed_sizes, stats);
        }
        return;
    }

    const ced_active = m.ced_split != null and rows > m.cfg.window;
    const end_layer = if (ced_skip) m.ced_split.? else m.cfg.layers;
    // `microEligible` disables 2-microbatch encoder overlap whenever `p.img.ctx != null`.
    const mb_half = if (!has_img)
        if (m.ced_split) |sp| dsv41_model.microbatchSplit(m, rows, dsv41_weights.SPAN, sp) else null
    else
        null;
    const T = @max(m.index_stream_tile, 1);
    const cs = m.cfg.cand_source;
    const bs: usize = if (cs >= 0) m.cfg.cand_block_size else 0;
    const kb: usize = if (cs >= 0) m.cfg.cand_blocks else 0;

    var specs_buf: [16]IndexSpec = undefined;
    var n_specs: usize = 0;
    var kv_r_lcm: usize = 1;
    var idx_r_lcm: usize = 1;
    var idx_r_max: usize = 1;
    var r_cs: usize = 0;

    for (0..end_layer) |li| {
        const r: usize = m.cfg.ratios[li];
        if (r == 0) continue;
        if (m.cfg.isKvSource(li) and r > 1) kv_r_lcm = lcmUsize(kv_r_lcm, r);
        if (!m.cfg.isIndexSource(li)) continue;
        idx_r_lcm = lcmUsize(idx_r_lcm, r);
        idx_r_max = @max(idx_r_max, r);
        const is_cand = cs >= 0 and li >= @as(usize, @intCast(cs));
        if (cs >= 0 and li == @as(usize, @intCast(cs))) r_cs = r;
        const in_dec = ced_active and li >= m.ced_split.?;
        const spec_count: usize = if (!in_dec and mb_half != null) 2 else 1;
        const pair = [2]IndexSpec{
            .{
                .r = r,
                .shift = if (in_dec) rows - m.cfg.window else 0,
                .L_eff = if (in_dec) m.cfg.window else if (mb_half) |h| h else rows,
                .cand = is_cand,
            },
            .{
                .r = r,
                .shift = mb_half orelse 0,
                .L_eff = rows - (mb_half orelse 0),
                .cand = is_cand,
            },
        };
        for (pair[0..spec_count]) |spec| {
            var seen = false;
            for (specs_buf[0..n_specs]) |prev| {
                if (std.meta.eql(prev, spec)) {
                    seen = true;
                    break;
                }
            }
            if (!seen and n_specs < specs_buf.len) {
                specs_buf[n_specs] = spec;
                n_specs += 1;
            }
        }
    }
    const specs = specs_buf[0..n_specs];
    const all_r_lcm = lcmUsize(kv_r_lcm, idx_r_lcm);

    const with_bs = if (r_cs > 0 and bs > 1) lcmUsize(all_r_lcm, r_cs * bs) else all_r_lcm;
    const mod_with_bs = with_bs / std.math.gcd(rows, with_bs);
    const mod_base = all_r_lcm / std.math.gcd(rows, all_r_lcm);
    const step_k: usize = if (mod_with_bs <= 8) mod_with_bs else @min(mod_base, 8);

    // Steady-state streaming threshold and 2-tile periodic window (`2 * T * all_r_lcm` advances every ratio's full
    // tile count by an even integer while preserving `nb % T` and `p0 % r`).
    var steady_floor: usize = m.cfg.window;
    const eff_hoist = effectiveHoistMaxNc(m, rows);
    if (eff_hoist > 0) {
        for (0..end_layer) |li| {
            const r: usize = m.cfg.ratios[li];
            if (r > 0 and m.cfg.isKvSource(li)) {
                steady_floor = @max(steady_floor, eff_hoist *| r +| @max(rows, r));
            }
        }
    }
    if (n_specs > 0) {
        steady_floor = @max(steady_floor, @as(usize, m.cfg.index_topk) *| idx_r_max);
        if (r_cs > 0 and bs > 0 and kb > 0) steady_floor = @max(steady_floor, 2 *| kb *| bs *| r_cs);
        steady_floor = @max(steady_floor, 2 *| T *| idx_r_max);
        for (specs) |sp| {
            const last_span = ((sp.L_eff - 1) % dsv41_weights.SPAN) + 1;
            if (last_span <= 4 and m.index_nax_keys > 0) {
                const thr = m.index_nax_keys *| sp.r;
                if (thr <= p.reach) steady_floor = @max(steady_floor, thr);
            }
            if (last_span <= dsv41_weights.NARROW_ROWS) {
                for ([_]usize{ 16384, 32768, 131072, 262144 }) |split_b| {
                    const thr = split_b *| sp.r;
                    if (thr <= p.reach) steady_floor = @max(steady_floor, thr);
                }
            }
        }
    }
    if (spIndexAutoStart(m, p.reach)) |thr| steady_floor = @max(steady_floor, thr +| rows);
    const period_tokens: usize = if (n_specs > 0) 2 *| T *| all_r_lcm else all_r_lcm;
    const aligned_period_tokens = lcmUsize(period_tokens, rows);
    const period_k = aligned_period_tokens / rows;
    const steady_floor_k = (steady_floor + rows - 1) / rows;
    const steady_end_k = steady_floor_k +| period_k;

    const use_period = period_k > 0 and aligned_period_tokens <= 4 *| period_tokens and k_max > steady_end_k + 2;
    if (!use_period) {
        try sweepRange(m, p, rows, ced_skip, has_img, 0, k_max - 1, step_k, specs, &fixed_sizes, stats);
        return;
    }

    try sweepRange(m, p, rows, ced_skip, has_img, 0, steady_end_k, step_k, specs, &fixed_sizes, stats);

    // Verify periodic invariance live against `[steady_floor_k, steady_end_k)` at both `k_max` and `k_max - 1`.
    // Scratch is 2-tile periodic because `submitAll` recycles tile buffers; host ring asks grow monotonically with
    // tile count so `k_max` (already folded above) bounds every earlier aligned start.
    const twin_k = steady_floor_k + ((k_max - steady_floor_k) % period_k);
    var twin_passes = try recordSweepAt(m, p, rows, twin_k * rows, ced_skip, has_img, stats);
    defer twin_passes.deinit();
    var twin_need: plan.region.Need = .{};
    try foldWide(p, &twin_need, &twin_passes);
    var periodic_ok = try sameScratchAskSizes(gpa, &ref_passes, &twin_passes) and
        ref_need.scratch == twin_need.scratch and
        ref_need.low == twin_need.low and
        ref_need.band == twin_need.band and
        ref_need.host >= twin_need.host;

    var prev_passes = try recordSweepAt(m, p, rows, (k_max - 1) * rows, ced_skip, has_img, stats);
    defer prev_passes.deinit();
    const prev_need = try foldSweepPasses(p, &prev_passes, (k_max - 1) * rows, &fixed_sizes, stats);
    if (periodic_ok) {
        const twin_prev_k = steady_floor_k + (((k_max - 1) - steady_floor_k) % period_k);
        var twin_prev = try recordSweepAt(m, p, rows, twin_prev_k * rows, ced_skip, has_img, stats);
        defer twin_prev.deinit();
        var twin_prev_need: plan.region.Need = .{};
        try foldWide(p, &twin_prev_need, &twin_prev);
        periodic_ok = try sameScratchAskSizes(gpa, &prev_passes, &twin_prev) and
            prev_need.scratch == twin_prev_need.scratch and
            prev_need.low == twin_prev_need.low and
            prev_need.band == twin_prev_need.band and
            prev_need.host >= twin_prev_need.host;
    }

    if (periodic_ok) {
        stats.starts += (k_max - 2) - steady_end_k;
        return;
    }

    // Non-periodic growth past `steady_end_k` (e.g. non-NAX growing bool candidate mask): sweep every remaining aligned
    // start via affine interval verification (`O(reach / T)` dry probes instead of `O(reach / rows)`).
    if (steady_end_k + 1 <= k_max - 2) {
        try sweepRange(m, p, rows, ced_skip, has_img, steady_end_k + 1, k_max - 2, step_k, specs, &fixed_sizes, stats);
    }
}

fn sweepModePairWithStats(m: *Model, p: *const Plans, rows: usize, has_img: bool) !SweepStats {
    core.holdDryStorePool();
    defer core.releaseDryStorePool();
    var total: SweepStats = .{};
    const ced = m.ced_split != null and rows > m.cfg.window;
    try sweepMode(m, p, rows, false, has_img, &total);
    total.plain_worst_at = total.worst_at;
    const plain_starts = total.starts;
    if (ced) {
        var ced_stats: SweepStats = .{};
        try sweepMode(m, p, rows, true, has_img, &ced_stats);
        total.ced_worst_at = ced_stats.worst_at;
        if (ced_stats.need.scratch > total.need.scratch) total.worst_at = ced_stats.worst_at;
        total.need = total.need.max(ced_stats.need);
        total.moving_ask = @max(total.moving_ask, ced_stats.moving_ask);
        total.dry_probes += ced_stats.dry_probes;
    }
    total.starts = plain_starts;
    return total;
}

/// Sweeps every aligned multiple of `rows` below reach (plain and CED split) using exact structural boundaries,
/// verified affine trace interpolation, and live-verified steady-state periodicity so cold-load stays O(1) in reach.
pub fn sweepRegionWithStats(m: *Model, p: *const Plans, rows: usize) !SweepStats {
    return sweepModePairWithStats(m, p, rows, false);
}

/// Vision-spliced counterpart to `sweepRegionWithStats`: sweeps every aligned multiple of `rows` below reach with
/// `has_img = true` (unsplit encoder path, live `img` mask, and per-row `gate_bias_vl`).
pub fn sweepVisionRegionWithStats(m: *Model, p: *const Plans, rows: usize) !SweepStats {
    return sweepModePairWithStats(m, p, rows, true);
}

fn logSweepResult(label: []const u8, rows: usize, res: SweepStats, sampled: plan.region.Need, alignment: u64) void {
    if (res.moving_ask > plan.region.wide_band_limit) {
        const slack = alignedMovingAskSlack(res.moving_ask, alignment);
        log.warn("[dsv41-plan] {s} rows={d}: an ask of {d} B changes with the chunk start past the {d} B band limit, so large blocks can move again (up to +{d} B slack)\n", .{ label, rows, res.moving_ask, plan.region.wide_band_limit, slack });
    }
    if (@import("../io_util.zig").diagEnvOn("SUSHI_DSV41_REGION_SWEEP")) {
        const sampled_ok = if (res.need.scratch <= sampled.scratch) "ok" else "OVER";
        log.info("[dsv41-plan] {s} rows={d}: {d} starts ({d} dry probes), worst at {d}: scratch {d} B against the sampled starts' {d} ({s}); largest start-dependent ask {d} B\n", .{
            label, rows, res.starts, res.dry_probes, res.worst_at, res.need.scratch, sampled.scratch, sampled_ok, res.moving_ask,
        });
    }
}

/// The most a chunk at any multiple of `rows` below reach needs (plain and CED split). Warns when an ask whose size
/// changes with the start outgrows the band; `SUSHI_DSV41_REGION_SWEEP` logs the sweep against the `sampled` region.
fn sweepRegion(m: *Model, p: *Plans, rows: usize, sampled: plan.region.Need) !SweepStats {
    const res = try sweepRegionWithStats(m, p, rows);
    logSweepResult("region sweep", rows, res, sampled, p.alignment);
    return res;
}

fn sweepVisionRegion(m: *Model, p: *Plans, rows: usize, sampled: plan.region.Need) !SweepStats {
    const res = try sweepVisionRegionWithStats(m, p, rows);
    logSweepResult("vision region sweep", rows, res, sampled, p.alignment);
    return res;
}

pub const Encode = struct {
    tower: *@import("dsv41_vision.zig").Dsv41Vision,
    max_patches: u64,
};

pub fn recordEncode(p: *Plans, encode: Encode) !void {
    p.encode = try @import("dsv41_encode_plan.zig").need(encode.tower, p.gpa, encode.max_patches, p.alignment, p.guard);
}

/// Allocates the shared static Metal arena covering all planned narrow envelopes and wide regions, plus fixed
/// Cooler logit/id blocks on `m`.
pub fn makeArena(m: *Model, p: *Plans) !void {
    return makeArenaWithBorrow(m, p, null);
}

pub const BorrowMode = arena_host.BorrowMode;

/// Test hook: allow `planBuild` to alias decoder slabs even on a resident load so tiny-fixture tests can
/// exercise lent-route late-compile contracts without artificially forcing SSD streaming.
/// Stored in `state_cell` (`SharedOwned(.dsv41_kld_aux, ...)`) so cross-domain tests (`test-cooler`) share it with `dsv41_kld_aux_test.o`.
pub inline fn forceAliasForTestPtr() *bool {
    return &shared().force_alias_for_test;
}
/// Returns `engine` for tail-aliasing only when experts stream from SSD (`!resident`), or under a test hook.
pub fn aliasEngineForServing(engine: ?*expert_stream.Engine) ?*expert_stream.Engine {
    return arena_host.aliasEngineForServingWith(expert_stream.Engine, engine, shared().force_alias_for_test);
}

pub fn makeArenaWithBorrow(m: *Model, p: *Plans, engine: ?*expert_stream.Engine) !void {
    return makeArenaWithBorrowBudget(m, p, engine, .all_from_borrow);
}

/// Allocates fixed model/sample blocks and creates the shared static arena, optionally aliasing eligible expert
/// stream layers (`borrow_from..`) into a page-aligned tail past narrow scratch (`Layout.keep`). `.within_wide` only
/// aliases layers that fit inside `wide_g - keep` without growing the arena.
pub fn makeArenaWithBorrowBudget(m: *Model, p: *Plans, engine: ?*expert_stream.Engine, mode: BorrowMode) !void {
    try ensureSpecFixed(m);
    if (m.logits_fixed[0] == null or m.pick_fixed[0] == null) try m.makeLogitsBlocks();
    if (m.ids_fixed == null) try m.makeIdsBlock();
    if (p.sample.planned) try plan_host.sample_arena.makeTokens(&p.sample, dsv41_model.stateStream(m));
    const media_bytes = followerMediaCapacity(m, p, p.region_rows);
    if (media_bytes != 0 and p.follower_media == null) {
        const phase = mlx.engine.widePhase();
        defer phase.end();
        p.follower_media = (try mlx_pages.ringBuffer(&.{@intCast(media_bytes)}, .uint8, dsv41_model.stateStream(m))).array;
    }
    try p.host.mount(p.narrow, p.region.max(p.encode), p.alignment, p.guard, engine, mode);
}

fn hasVisionRows(m: *const Model) bool {
    return m.cfg.image_token_id != 0 and m.layers.len != 0 and m.layers[0].gate_bias_vl.ctx != null;
}

/// The follower copies at most one chunk of soft-token rows into this fixed block. The TP wire accepts up to f64.
pub fn followerMediaCapacity(m: *const Model, p: *const Plans, chunk: usize) usize {
    if ((!m.adaptive_tp and tp.effSize() <= 1) or !hasVisionRows(m)) return 0;
    const rows = @min(p.reach, @max(chunk, exl3.kernels.DECODE_ROWS_MAX));
    return @min(tp.rpc.max_body_words * @sizeOf(u32), rows *| m.cfg.dim *| @sizeOf(f64));
}

fn requestAblated(req: *const dsv41_model.Request) bool {
    return if (req.ablation) |a| a.strength != 0 else false;
}

fn activeSingleAblation(m: *const Model) ?ablation.Active {
    if (m.bound) |req| {
        if (req.ablation) |a| return a;
        if (req.state) |st| return st.ablation;
        return null;
    }
    if (m.dec_state) |*st| return st.ablation;
    return null;
}

fn warmSingleAblation(m: *const Model) !void {
    if (mlx.engine.planActive()) return;
    const a = activeSingleAblation(m) orelse return;
    if (a.strength == 0) return;
    try dsv41_projection.warmDirection(dsv41_model.stateStream(m), a);
}

fn warmRequestsAblation(m: *const Model, reqs: []const *dsv41_model.Request) !void {
    if (mlx.engine.planActive()) return;
    const s = dsv41_model.stateStream(m);
    for (reqs) |req| {
        const a = req.ablation orelse (if (req.state) |st| st.ablation else null) orelse continue;
        if (a.strength == 0) continue;
        try dsv41_projection.warmDirection(s, a);
    }
}

fn warmSegsAblation(m: *const Model, segs: []const dsv41_forward.Seg) !void {
    if (mlx.engine.planActive()) return;
    const s = dsv41_model.stateStream(m);
    for (segs) |sg| {
        const a = sg.request.ablation orelse (if (sg.request.state) |st| st.ablation else null) orelse continue;
        if (a.strength == 0) continue;
        try dsv41_projection.warmDirection(s, a);
    }
}

/// The wide arena envelopes and macro prefill are probed with plain forwards.
pub fn forwardPlans(m: *const Model) ?*Plans {
    const p = m.plans orelse return null;
    if (m.bound) |req| return if (requestAblated(req)) null else p;
    if (m.dec_state) |*st| if (st.ablation) |a| if (a.strength != 0) return null;
    return p;
}

const ForwardRegion = struct {
    plans: ?*Plans,
    pool: ?core.Wide = null,

    fn begin(m: *const Model, selected: ?*Plans) !ForwardRegion {
        if (selected != null or m.plans == null) return .{ .plans = selected };
        // A planned load seals pool asks outside widePhase. Its last wide chunk may also hold the expert tail.
        const pool = core.widePhase();
        errdefer pool.end();
        try m.plans.?.releaseAliasLease();
        return .{ .plans = null, .pool = pool };
    }

    fn end(self: ForwardRegion) void {
        if (self.pool) |pool| pool.end();
    }
};

/// Executes a narrow `extendVision` (1..DECODE_ROWS_MAX rows) on the static arena (or delegates to `wide`).
pub fn run(m: *Model, ids: []const u32, want: Want, vision: ?dsv41_model.VisionRows) !mlx.mlx_array {
    const eff_want: Want = if (ids.len == 1) .last else want;
    const p = m.plans orelse {
        return dsv41_model.extendVision(m, ids, eff_want, dsv41_weights.SPAN, vision);
    };
    if (!plan_host.dispatch.narrowForwardFits(.{ .rows = ids.len, .max_narrow = exl3.kernels.DECODE_ROWS_MAX })) return wide(m, ids, eff_want, vision);
    const dh = m.defer_head;
    const armed = m.arm(.step);
    defer armed.end();
    m.defer_head = dh;
    const region = try ForwardRegion.begin(m, m.plans);
    defer region.end();
    if (region.plans != null) try warmSingleAblation(m);
    var narrow: ArenaHost.NarrowGuard = if (region.plans) |plain| try plain.host.beginNarrow() else .{};
    defer narrow.deinit();
    const logits = blk: {
        const scope: ?GemmScope = if (ids.len > 1) try GemmScope.begin() else null;
        defer if (scope) |sc| sc.end();
        break :blk dsv41_model.extendVision(m, ids, eff_want, dsv41_weights.SPAN, vision) catch |e| {
            noteWideRefusal(m, p, ids.len);
            return e;
        };
    };
    errdefer _ = mlx.mlx_array_free(logits);
    try narrow.finish();
    return logits;
}

/// Executes a wide prefill chunk inside the measured wide region on the shared arena.
pub fn wide(m: *Model, ids: []const u32, want: Want, vision: ?dsv41_model.VisionRows) !mlx.mlx_array {
    return wideAhead(m, ids, want, vision, &.{});
}

/// Dry-measures the exact `Split` scratch high-water mark (`low + band`, folded across all `plan.choose` branches)
/// for one `(rows, p0, ced_skip, bos_kind)` execution without mutating live request state, compiling pipelines,
/// or touching the pool/tail alias.
fn probeWideNeedAt(m: *Model, p: *const Plans, key: UnaliasedKey, alignment: u64, guard: u64) !plan.region.Need {
    core.holdDryStorePool();
    defer core.releaseDryStorePool();
    const saved_dry_makes = core.setDryMakes(false);
    defer _ = core.setDryMakes(saved_dry_makes);

    const held_dec = m.dec_state;
    const held_ahead = m.engram_ahead;
    const held_draft_warm = m.draft_engram_warm;
    const held_spec_hist = m.spec_history;
    const held_rows = m.rows;
    const held_state_only = m.state_only_used;
    const held_heads_deferred = m.heads_deferred;
    const held_defer_head = m.defer_head;
    const held_engram_wait = m.engram_wait_ns;
    const held_engram_fwds = m.engram_forwards;
    m.dec_state = null;
    m.engram_ahead = null;
    m.draft_engram_warm = null;
    defer {
        m.dec_state = held_dec;
        m.engram_ahead = held_ahead;
        m.draft_engram_warm = held_draft_warm;
        m.spec_history = held_spec_hist;
        m.rows = held_rows;
        m.state_only_used = held_state_only;
        m.heads_deferred = held_heads_deferred;
        m.defer_head = held_defer_head;
        m.engram_wait_ns = held_engram_wait;
        m.engram_forwards = held_engram_fwds;
    }

    const Ctx = struct { m: *Model, probe: Probe, reach: usize, bos: dsv41_weights.BosKind };
    const runOne = struct {
        fn f(c: Ctx, alloc: std.mem.Allocator, driver: *plan.Driver) !plan_trace.Trace {
            return recordOnePassWith(c.m, alloc, c.probe, c.reach, .ramp, .spread, driver, .{
                .prepare_spec = false,
                .bos_override = c.bos,
            });
        }
    }.f;
    var passes = try plan.probe.recordPasses(p.gpa, Ctx{
        .m = m,
        .probe = .{
            .phase = .wide,
            .rows = key.rows,
            .n = key.p0,
            .want = .last,
            .ced_skip = key.ced_skip,
            .route_spec = false,
        },
        .reach = p.reach,
        .bos = key.bos_kind,
    }, runOne);
    defer passes.deinit();

    var most: plan.region.Need = .{};
    try plan.probe.foldNeedSplit(p.gpa, &most, &passes, alignment, guard, plan.region.wide_band_limit);
    return most.withBranchHalves();
}

/// Selects `.unaliased` only when all non-standard modes are gated off and an exact dry-measured `Split`
/// scratch bound (plus `withWideHeadroom`) fits inside the aligned `Layout.keep` prefix.
pub fn wideLeaseFor(m: *Model, p: *Plans, ids: []const u32, want: ?Want, has_vision: bool) arena_host.WideLease {
    const l = core.arenaLayout() orelse return .lease;
    const raw_keep = l.keep orelse return .lease;
    const keep = std.mem.alignBackward(u64, raw_keep, l.alignment);
    if (keep == 0 or !p.host.aliased() or p.host.leaseHeld()) return .lease;
    if (ids.len == 0) return .lease;
    if (p.region_rows > 0 and ids.len > p.region_rows) return .lease;
    if (p.region_rows == 0 and ids.len > exl3.kernels.DECODE_ROWS_MAX) return .lease;
    if (want == .all or has_vision) return .lease;
    if (m.tap != null or m.trace != null or m.profile != null or m.loop != null or m.kv_offload != null) return .lease;
    if (m.pass_fixed != null or m.vocabSharded() or tp.effSize() != 1) return .lease;
    if (plan.current().mode != .off or core.isSuspended() or m.pipe.n != 0) return .lease;
    const ced_skip = want == null;
    if (ced_skip and (m.ced_split == null or ids.len <= m.cfg.window)) return .lease;
    const st_opt = dsv41_model.currentState(m) catch return .lease;
    const p0: usize = if (st_opt) |st| st.n else 0;
    if (p0 +| ids.len > p.reach) return .lease;
    const has_verify = if (st_opt) |st| st.verify != null else false;
    const has_ablation = m.lookup_ablation != null or
        (if (m.bound) |req| requestAblated(req) else false) or
        (if (st_opt) |st| (if (st.ablation) |a| a.strength != 0 else false) else false);
    if (has_verify or has_ablation) return .lease;

    const layout_matches = l.alignment == p.alignment and l.guard == p.guard;
    const need: plan.region.Need = blk: {
        if (layout_matches) {
            if (p.wide_cache.get(ids.len)) |cached| {
                if (cached.scratch > 0) break :blk cached;
            }
        }
        if (ids.len > dsv41_weights.SPAN) return .lease;
        const key: UnaliasedKey = .{
            .rows = ids.len,
            .p0 = p0,
            .ced_skip = ced_skip,
            .bos_kind = if (m.cfg.non_bos_mask.has_any)
                dsv41_weights.BosKind.classify(ids, m.cfg.bos_token_id.?)
            else
                .none,
        };
        if (layout_matches) {
            if (p.unaliased_cache.get(key)) |cached| break :blk cached;
        }
        const measured = probeWideNeedAt(m, p, key, l.alignment, l.guard) catch return .lease;
        if (layout_matches) {
            if (p.unaliased_cache.count() >= max_unaliased_cache_entries) {
                p.unaliased_cache.clearRetainingCapacity();
            }
            p.unaliased_cache.put(p.gpa, key, measured) catch {};
        }
        break :blk measured;
    };
    const req = plan.region.withWideHeadroom(need, l.alignment);
    if (req.scratch <= keep and req.host <= l.h) {
        if (!p.unaliased_logged) {
            p.unaliased_logged = true;
            log.info("[dsv41] unaliased wide forward engaged (rows={d}, pos={d}, need={d} KB <= keep={d} KB)\n", .{
                ids.len,
                p0,
                req.scratch >> 10,
                keep >> 10,
            });
        }
        return .unaliased;
    }
    return .lease;
}

/// Executes a wide prefill chunk inside the measured wide region on the shared arena, chaining `ahead` rows.
pub fn wideAhead(m: *Model, ids: []const u32, want: Want, vision: ?dsv41_model.VisionRows, ahead: []const u32) !mlx.mlx_array {
    const armed = m.arm(.prefill);
    defer armed.end();
    const spec_was = m.route_spec;
    defer m.route_spec = spec_was;
    m.route_spec = false;
    const region = try ForwardRegion.begin(m, forwardPlans(m));
    defer region.end();
    const p = region.plans orelse return dsv41_model.extendAhead(m, ids, want, dsv41_weights.SPAN, vision, ahead);
    const lease = wideLeaseFor(m, p, ids, want, vision != null);
    var wide_guard = try p.host.beginWideBandWith(plan.region.wide_band_limit, lease);
    defer wide_guard.deinit();
    const logits = blk: {
        const scope = try GemmScope.begin();
        defer scope.end();
        break :blk dsv41_model.extendAhead(m, ids, want, dsv41_weights.SPAN, vision, ahead) catch |e| {
            noteWideRefusal(m, p, ids.len);
            return e;
        };
    };
    errdefer _ = mlx.mlx_array_free(logits);
    try wide_guard.finish();
    return logits;
}

pub const WideRefusalInfo = struct {
    start: usize,
    recorded: u64,
};

/// Reads the active request's position without allocating or mutating state, and picks the matching recorded bound.
pub fn wideRefusalInfo(m: *const Model, p: *const Plans, refused: core.WideRefusal) WideRefusalInfo {
    const start: usize = if (dsv41_model.currentState(m) catch null) |st| st.n else 0;
    return .{
        .start = start,
        .recorded = if (refused.host) p.region.host else p.region.scratch,
    };
}

/// Names a refused narrow or wide execution's start so overflow diagnostics stay uniform across arches.
fn noteWideRefusal(m: *const Model, p: *const Plans, rows: usize) void {
    const refused = core.refusedWide() orelse return;
    const info = wideRefusalInfo(m, p, refused);
    _ = plan_host.dispatch.logArenaRefusal("[dsv41-plan]", rows, info.start, p.region_rows);
}

pub fn wideState(m: *Model, ids: []const u32, vision: ?dsv41_model.VisionRows, ahead: []const u32) !void {
    const armed = m.arm(.prefill);
    defer armed.end();
    const spec_was = m.route_spec;
    defer m.route_spec = spec_was;
    m.route_spec = false;
    const region = try ForwardRegion.begin(m, forwardPlans(m));
    defer region.end();
    const p = region.plans orelse return dsv41_forward.extendState(m, ids, dsv41_weights.SPAN, vision, ahead);
    const lease = wideLeaseFor(m, p, ids, null, vision != null);
    var wide_guard = try p.host.beginWideBandWith(plan.region.wide_band_limit, lease);
    defer wide_guard.deinit();
    {
        const scope = try GemmScope.begin();
        defer scope.end();
        dsv41_forward.extendState(m, ids, dsv41_weights.SPAN, vision, ahead) catch |e| {
            noteWideRefusal(m, p, ids.len);
            dsv41_moe.pipeDrain(m.pipeCtx()) catch {};
            return e;
        };
        try dsv41_moe.pipeDrain(m.pipeCtx());
    }
    try wide_guard.finish();
}

pub fn runVerify(m: *Model, ids: []const u32) !mlx.mlx_array {
    if (ids.len == 1) return run(m, ids, .last, null);
    const v_max = verifyMax(m);
    const kind = plan_host.dispatch.execKindFor(.{ .rows = ids.len, .max_narrow = v_max });
    const region = try ForwardRegion.begin(m, if (kind == .narrow) m.plans else forwardPlans(m));
    defer region.end();
    const p = region.plans orelse return dsv41_forward.verify(m, ids);
    if (kind == .narrow) try warmSingleAblation(m);
    var guard = try plan_host.dispatch.enterArena(&p.host, kind, plan.region.wide_band_limit);
    defer guard.deinit();
    const logits = blk: {
        const scope = try GemmScope.begin();
        defer scope.end();
        break :blk dsv41_forward.verify(m, ids) catch |e| {
            noteWideRefusal(m, p, ids.len);
            return e;
        };
    };
    errdefer _ = mlx.mlx_array_free(logits);
    try guard.finish();
    return logits;
}

pub fn runFinishVerify(m: *Model, accepted: usize) !void {
    const st = (try dsv41_model.currentState(m)) orelse return dsv41_forward.finishVerify(m, accepted);
    const v = st.verify orelse return dsv41_forward.finishVerify(m, accepted);
    const v_max = verifyMax(m);
    const kind = plan_host.dispatch.execKindFor(.{ .rows = v.rows, .max_narrow = v_max });
    const region = try ForwardRegion.begin(m, if (kind == .narrow) m.plans else forwardPlans(m));
    defer region.end();
    const p = region.plans orelse return dsv41_forward.finishVerify(m, accepted);
    if (kind == .narrow) try warmSingleAblation(m);
    var guard = try plan_host.dispatch.enterArena(&p.host, kind, plan.region.wide_band_limit);
    defer guard.deinit();
    dsv41_forward.finishVerify(m, accepted) catch |e| {
        noteWideRefusal(m, p, v.rows);
        return e;
    };
    try guard.finish();
}

pub fn runDraft(m: *Model, t1: u32, heads_wanted: Heads, limit: ?u32, meter: ?*@import("../round_meter.zig").RoundMeter) !dsv41_forward.Draft {
    const region = try ForwardRegion.begin(m, m.plans);
    defer region.end();
    const p = region.plans orelse return dsv41_forward.draftMeasured(m, t1, heads_wanted, limit, meter);
    try warmSingleAblation(m);
    var narrow = try p.host.beginNarrow();
    defer narrow.deinit();
    var drafted = blk: {
        const scope = try GemmScope.begin();
        defer scope.end();
        break :blk try dsv41_forward.draftMeasured(m, t1, heads_wanted, limit, meter);
    };
    errdefer drafted.deinit();
    try narrow.finish();
    return drafted;
}

pub fn runDraftSampled(
    m: *Model,
    t1: u32,
    limit: ?u32,
    draft_sample: dsv41_forward.DraftSample,
    meter: ?*@import("../round_meter.zig").RoundMeter,
) !dsv41_forward.Draft {
    const region = try ForwardRegion.begin(m, m.plans);
    defer region.end();
    const p = region.plans orelse return dsv41_forward.draftMeasuredSampled(m, t1, limit, draft_sample, meter);
    try warmSingleAblation(m);
    var narrow = try p.host.beginNarrow();
    defer narrow.deinit();
    var drafted = blk: {
        const scope = try GemmScope.begin();
        defer scope.end();
        break :blk try dsv41_forward.draftMeasuredSampled(m, t1, limit, draft_sample, meter);
    };
    errdefer drafted.deinit();
    try narrow.finish();
    return drafted;
}

/// Tests: grouped DSpark ticks a planned load ran in the wide region, off its narrow plans, and the ticks whose
/// verify blocks it finished on them (`dsv41_sched.groupForward`).
pub const SharedState = dsv41_weights.PlanSharedState;
pub const state_cell = dsv41_weights.plan_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

/// The verify rows one solo DSpark round may take on the narrow plans: covers both stage blocks (`block + 1`)
/// and serial-exact copy rounds (`exactVerifyRows`, capped at `ring_slack`) so copy rounds never enter the wide
/// arena and thrash tail-aliased streamed expert layers.
pub const verifyMax = dsv41_model.verifyMax;

/// The verify rows one request of a grouped tick may take on the plans: a DSpark block behind its first token.
pub fn groupVerifyMax(m: *const Model) usize {
    return @min(@as(usize, m.cfg.dspark.block) + 1, cfg_mod.ring_slack);
}

pub fn probeVerifyRows(m: *const Model, rows: usize) u32 {
    return @intCast(@min(groupVerifyMax(m), rows));
}

pub fn dryWarmWidePlans(m: *Model, p: *Plans, plans: []const [2]usize, eff_width: usize) !void {
    const verify_rows = cfg_mod.verify_rows;
    try p.releaseAliasLease();
    const dry = plan.DryMakesGuard.begin();
    defer dry.end();
    var session = try DrySession.init(m, m.gpa, p.reach);
    defer session.deinit();
    const WideKey = struct { rows: usize, n: usize, ced_skip: bool };
    var seen: std.AutoHashMapUnmanaged(WideKey, void) = .empty;
    defer seen.deinit(m.gpa);
    for (plans) |plan_pair| {
        const chunks = if (plan_pair[1] == 0) plan_pair[0..1] else plan_pair[0..2];
        var fits = true;
        for (chunks) |w| if (w > eff_width or w <= verify_rows) {
            fits = false;
            break;
        };
        if (!fits) continue;
        var pos: usize = 0;
        for (chunks, 0..) |w, i| {
            const ahead_min = if (i + 1 < chunks.len) chunks[i + 1] else 0;
            const ced_skip = m.ced_split != null and m.cfg.window > 0 and w > m.cfg.window and ahead_min > m.cfg.window;
            const n_at = @min(pos, p.reach -| w);
            const key: WideKey = .{ .rows = w, .n = n_at, .ced_skip = ced_skip };
            const gop = try seen.getOrPut(m.gpa, key);
            if (!gop.found_existing) {
                try session.runProbe(.{
                    .phase = .wide,
                    .rows = w,
                    .n = n_at,
                    .want = .last,
                    .ced_skip = ced_skip,
                    .route_spec = m.route_spec,
                }, .spread);
            }
            pos += w;
        }
    }
}

/// Whether the load's grouped DSpark ticks run on its narrow plans: it joins rows inside what the plans measured,
/// and a whole block's verify rows fit a request's logits blocks and its rollback slack. A tick of any other load
/// runs in the wide region.
pub fn groupPlanned(m: *const Model) bool {
    return groupHeld(m, m.plans orelse return false);
}

fn groupHeld(m: *const Model, p: *const Plans) bool {
    const block_rows = @as(usize, m.cfg.dspark.block) + 1;
    return m.dspark != null and p.sample.planned and p.joined >= m.servedJoinedRows() and block_rows <= cfg_mod.ring_slack and block_rows <= @as(usize, @intCast(m.logits_rows));
}

/// A grouped tick's batch draft (`dsv41_forward.draftBatch`) as one narrow execution.
pub fn runDraftBatch(m: *Model, reqs: []const *dsv41_model.Request, t1s: []const u32, widths: []const u32, out: []dsv41_forward.Draft) !void {
    const region = try ForwardRegion.begin(m, m.plans);
    defer region.end();
    const p = region.plans orelse return dsv41_forward.draftBatch(m, reqs, t1s, widths, .conf, out);
    var total_b: usize = 0;
    for (widths) |w| total_b += w;
    if (p.joined <= 1 or widths.len == 0 or widths.len > store_mod.max_joined_slots or widths.len > store_mod.joinedSlotsCap() or total_b == 0 or total_b > p.joined) return error.Dsv41RowsWidth;
    try warmRequestsAblation(m, reqs);
    var narrow = try p.host.beginNarrow();
    defer narrow.deinit();
    {
        const scope = try GemmScope.begin();
        defer scope.end();
        try dsv41_forward.draftBatch(m, reqs, t1s, widths, .conf, out);
    }
    errdefer for (out) |*d| d.deinit();
    try narrow.finish();
}

/// A grouped tick's joined finish (`dsv41_forward.finishVerifyJoined`) as one narrow execution.
pub fn runFinishVerifyJoined(m: *Model, reqs: []const *dsv41_model.Request, accepteds: []const usize) !void {
    const region = try ForwardRegion.begin(m, m.plans);
    defer region.end();
    const p = region.plans orelse return dsv41_forward.finishVerifyJoined(m, reqs, accepteds);
    if (p.joined <= 1 or reqs.len == 0 or reqs.len > store_mod.max_joined_slots or reqs.len > store_mod.joinedSlotsCap() or reqs.len > p.joined) return error.Dsv41RowsWidth;
    var narrow = try p.host.beginNarrow();
    defer narrow.deinit();
    {
        const scope = try GemmScope.begin();
        defer scope.end();
        try dsv41_forward.finishVerifyJoined(m, reqs, accepteds);
    }
    try narrow.finish();
}

/// Sizes the narrow region by a probe (`record`).
const Measure = struct {
    p: *Plans,

    fn run(self: Measure, m: *Model, _: std.mem.Allocator, _: usize, probe: Probe) !void {
        try measureProbe(m, self.p, probe);
    }
};

/// Reusable dry-mode PSO-discovery session: allocates dry state, fixed logit/id blocks, and up to 16 dry
/// `Request` states ONCE across an entire sweep (`makeGroupPipelines`, `makeWarmPipelines`, dry `warmWide`),
/// drives every `plan.choose` branch via `plan.DryStage`, and skips `rec.end()` trace validation/copies.
pub const DrySession = struct {
    m: *Model,
    gpa: std.mem.Allocator,
    reach: usize,
    own: mlx.mlx_stream,
    lent: dsv41_model.Lent,
    spec_was: bool,
    serves_was: bool,
    held_logits: [2]?mlx.mlx_array,
    held_turn: u1,
    held_pick: [2]?mlx.mlx_array,
    held_pick_turn: u1,
    held_ids: ?mlx.mlx_array,
    held_pf: ?*store_mod.PassFixed,
    reqs: []dsv41_model.Request = &.{},
    req_made: usize = 0,
    own_seeded: bool = false,
    ids_buf: []u32 = &.{},
    probe_suppress: ?mlx.mlx_array = null,
    settled_sampled: bool = false,
    prep_stage: plan.DryStage,
    run_stage: plan.DryStage,

    pub fn init(m: *Model, gpa: std.mem.Allocator, reach: usize) !DrySession {
        try ensureSpecFixed(m);
        const own = dsv41_model.ownBegin(m);
        const lent = dsv41_model.lendOwn(m);

        var self: DrySession = .{
            .m = m,
            .gpa = gpa,
            .reach = reach,
            .own = own,
            .lent = lent,
            .spec_was = m.route_spec,
            .serves_was = m.serves_rows,
            .held_logits = m.logits_fixed,
            .held_turn = m.logits_turn,
            .held_pick = m.pick_fixed,
            .held_pick_turn = m.pick_turn,
            .held_ids = m.ids_fixed,
            .held_pf = m.pass_fixed,
            .prep_stage = plan.DryStage.init(gpa),
            .run_stage = plan.DryStage.init(gpa),
        };
        m.logits_fixed = .{ null, null };
        m.pick_fixed = .{ null, null };
        m.ids_fixed = null;
        m.pass_fixed = null;
        dsv41_model.resetState(m);
        core.holdDryStorePool();
        errdefer self.deinit();
        self.reqs = try gpa.alloc(dsv41_model.Request, store_mod.max_joined_slots);

        var prep_driver: plan.Driver = .{ .gpa = gpa };
        defer prep_driver.deinit();
        try self.prep_stage.recordOne(&prep_driver, .zeros, m, struct {
            fn f(mdl: *Model) !void {
                try mdl.makeLogitsBlocks();
                try mdl.makeIdsBlock();
            }
        }.f);
        return self;
    }

    pub fn deinit(self: *DrySession) void {
        const m = self.m;
        for (self.reqs[0..self.req_made]) |*r| {
            r.model = null;
            r.deinit();
        }
        self.req_made = 0;
        if (self.reqs.len > 0) {
            self.gpa.free(self.reqs);
            self.reqs = &.{};
        }
        dsv41_model.resetState(m);
        if (self.probe_suppress) |a| {
            _ = mlx.mlx_array_free(a);
            self.probe_suppress = null;
        }
        if (self.ids_buf.len > 0) {
            self.gpa.free(self.ids_buf);
            self.ids_buf = &.{};
        }
        m.freeLogitsBlocks();
        if (m.ids_fixed) |a| _ = mlx.mlx_array_free(a);
        m.freePassFixed();
        m.logits_fixed = self.held_logits;
        m.logits_turn = self.held_turn;
        m.pick_fixed = self.held_pick;
        m.pick_turn = self.held_pick_turn;
        m.ids_fixed = self.held_ids;
        m.pass_fixed = self.held_pf;
        m.serves_rows = self.serves_was;
        m.route_spec = self.spec_was;
        self.lent.end();
        dsv41_model.ownEnd(m, self.own);
        self.run_stage.deinit();
        self.prep_stage.deinit();
        core.releaseDryStorePool();
    }

    pub fn run(self: *DrySession, _: *Model, _: std.mem.Allocator, _: usize, probe: Probe) !void {
        try self.runProbe(probe, .zeros);
    }

    pub fn runProbe(self: *DrySession, probe: Probe, ids_kind: Ids) !void {
        const m = self.m;
        if (probe.phase == .draft and probe.draft_sampled and !self.settled_sampled) {
            try sampler_draw.settle(m.cfg.vocab, .float32, dsv41_model.stateStream(m));
            self.settled_sampled = true;
        }
        const need_ids = @max(probe.rows, 1);
        if (self.ids_buf.len < need_ids) {
            const next_buf = try self.gpa.alloc(u32, need_ids);
            if (self.ids_buf.len > 0) self.gpa.free(self.ids_buf);
            self.ids_buf = next_buf;
        }
        spreadIds(&m.cfg, self.ids_buf[0..probe.rows], ids_kind, probe.has_img);
        if (probe.uniform_bos) @memset(self.ids_buf[0..probe.rows], m.cfg.bos_token_id.?);

        m.route_spec = probe.route_spec;
        m.serves_rows = self.serves_was or (probe.phase == .joined or probe.phase == .draft_batch or probe.phase == .finish_verify_joined);

        const PassCtx = struct { s: *DrySession, probe: Probe, ids_kind: Ids };
        _ = try self.run_stage.runDriven(PassCtx{ .s = self, .probe = probe, .ids_kind = ids_kind }, struct {
            fn f(c: PassCtx, stage: *plan.DryStage, driver: *plan.Driver) !void {
                try c.s.runPass(c.probe, c.ids_kind, stage, driver);
            }
        }.f);
    }

    fn runPass(self: *DrySession, probe: Probe, ids_kind: Ids, stage: *plan.DryStage, driver: *plan.Driver) !void {
        const m = self.m;
        const gpa = self.gpa;
        const PassState = struct {
            s: *DrySession,
            probe: Probe,
            ids_kind: Ids,
            seg_ids: [store_mod.max_joined_slots][cfg_mod.max_verify_slack]u32 = undefined,
            segs: [store_mod.max_joined_slots]dsv41_forward.Seg = undefined,
            rptrs: [store_mod.max_joined_slots]*dsv41_model.Request = undefined,
            t1s: [store_mod.max_joined_slots]u32 = undefined,
            accepteds_buf: [store_mod.max_joined_slots]usize = undefined,
        };
        var ps: PassState = .{ .s = self, .probe = probe, .ids_kind = ids_kind };

        {
            var prep_driver: plan.Driver = .{ .gpa = gpa };
            defer prep_driver.deinit();
            try self.prep_stage.recordOne(&prep_driver, .zeros, &ps, struct {
                fn prep(st_in: *PassState) !void {
                    const sess = st_in.s;
                    const mdl = sess.m;
                    const pr = st_in.probe;
                    switch (pr.phase) {
                        .forward, .wide => {
                            if (!sess.own_seeded) {
                                try dryState(mdl, pr.n, sess.reach);
                                sess.own_seeded = true;
                            } else {
                                try reseedDryState(mdl, try dsv41_model.ensureState(mdl), pr.n);
                            }
                        },
                        .draft => {
                            if (!sess.own_seeded) {
                                try dryState(mdl, pr.n, sess.reach);
                                sess.own_seeded = true;
                            } else {
                                try reseedDryState(mdl, try dsv41_model.ensureState(mdl), pr.n);
                            }
                            if (pr.draft_sampled and sess.probe_suppress == null) {
                                const owned_mask = mlx.engine.widePhase();
                                defer owned_mask.end();
                                sess.probe_suppress = (try mlx_pages.ringBuffer(&.{@intCast(mdl.cfg.vocab)}, .bool_, dsv41_model.stateStream(mdl))).array;
                            }
                        },
                        .finish_verify => {
                            if (!sess.own_seeded) {
                                try dryState(mdl, pr.n, sess.reach);
                                sess.own_seeded = true;
                            } else {
                                try reseedDryState(mdl, try dsv41_model.ensureState(mdl), pr.n);
                            }
                            const st = try dsv41_model.ensureState(mdl);
                            if (pr.rows > 1) try dsv41_forward.beginVerifyState(mdl, st, pr.rows);
                            try seedDryVerify(mdl, st, pr.rows);
                        },
                        .joined, .draft_batch, .finish_verify_joined => {
                            for (0..pr.groups.len) |i| {
                                const ni = if (i < pr.ns.len) pr.ns[i] else pr.n;
                                if (i >= sess.req_made) {
                                    var req = try dsv41_model.Request.init(sess.gpa, 0);
                                    errdefer {
                                        req.model = null;
                                        req.deinit();
                                    }
                                    {
                                        const gl = dsv41_model.lend(mdl, &req);
                                        defer gl.end();
                                        try dryState(mdl, ni, sess.reach);
                                        try mdl.makeRequestLogits(&req);
                                    }
                                    sess.reqs[i] = req;
                                    sess.req_made = i + 1;
                                } else if (sess.reqs[i].state) |*st| {
                                    try reseedDryState(mdl, st, ni);
                                } else {
                                    const gl = dsv41_model.lend(mdl, &sess.reqs[i]);
                                    defer gl.end();
                                    try dryState(mdl, ni, sess.reach);
                                    try mdl.makeRequestLogits(&sess.reqs[i]);
                                }
                                st_in.rptrs[i] = &sess.reqs[i];
                                const w: usize = pr.groups[i];
                                joinedIds(&mdl.cfg, st_in.seg_ids[i][0..w], st_in.ids_kind, i);
                                st_in.segs[i] = .{ .request = &sess.reqs[i], .ids = st_in.seg_ids[i][0..w] };
                                st_in.t1s[i] = st_in.seg_ids[i][0];
                                if ((pr.phase == .joined and w > 1) or pr.phase == .finish_verify_joined) {
                                    if (w > 1) try dsv41_forward.beginVerifyReq(mdl, &sess.reqs[i], w);
                                    st_in.accepteds_buf[i] = if (i < pr.accepteds.len) pr.accepteds[i] else 0;
                                }
                                if (pr.phase == .finish_verify_joined) {
                                    try seedDryVerify(mdl, &sess.reqs[i].state.?, w);
                                }
                            }
                        },
                    }
                }
            }.prep);
        }

        defer switch (probe.phase) {
            .forward, .wide, .draft, .finish_verify => if (self.own_seeded) {
                if (dsv41_model.ensureState(m) catch null) |st| st.dropVerify();
            },
            .joined, .draft_batch, .finish_verify_joined => for (0..probe.groups.len) |i| dsv41_forward.dropVerifyReq(&self.reqs[i]),
        };

        var dry_abl = try DryProbeAblation.begin(m, gpa, probe, self.reqs);
        defer dry_abl.end();

        try stage.recordOne(driver, .zeros, &ps, struct {
            fn exec(st_in: *PassState) !void {
                const sess = st_in.s;
                const mdl = sess.m;
                const pr = st_in.probe;
                const scope: ?GemmScope = if (pr.phase == .wide or pr.phase == .joined or pr.phase == .draft or pr.phase == .draft_batch or pr.phase == .finish_verify_joined or (pr.phase == .forward and pr.rows > 1)) try GemmScope.begin() else null;
                defer if (scope) |sc| sc.end();

                switch (pr.phase) {
                    .forward, .wide => {
                        var vis_arr = mlx.mlx_array_new();
                        defer if (vis_arr.ctx != null) {
                            _ = mlx.mlx_array_free(vis_arr);
                        };
                        const vr: ?dsv41_model.VisionRows = if (pr.has_img) blk: {
                            try mlx.check(mlx.mlx_zeros(&vis_arr, &[_]c_int{ @intCast(pr.rows), @intCast(mdl.cfg.dim) }, 2, mdl.act, dsv41_model.stateStream(mdl)));
                            break :blk .{ .rows = vis_arr, .offset = 0 };
                        } else null;

                        const fwd_kind: Model.Forward = if (pr.phase == .wide or pr.rows > exl3.kernels.DECODE_ROWS_MAX) .prefill else .step;
                        if (pr.ced_skip) {
                            const armed = mdl.arm(fwd_kind);
                            defer armed.end();
                            errdefer dsv41_moe.pipeDrain(mdl.pipeCtx()) catch {};
                            try dsv41_forward.extendState(mdl, sess.ids_buf[0..pr.rows], dsv41_weights.SPAN, vr, &.{});
                            try dsv41_moe.pipeDrain(mdl.pipeCtx());
                        } else if (pr.verify) {
                            const prev_mask = mdl.verify_mask_exact_rows;
                            defer mdl.verify_mask_exact_rows = prev_mask;
                            mdl.verify_mask_exact_rows = pr.verify_mask_exact_rows;
                            const lg = try dsv41_forward.verify(mdl, sess.ids_buf[0..pr.rows]);
                            _ = mlx.mlx_array_free(lg);
                        } else {
                            const armed = mdl.arm(fwd_kind);
                            defer armed.end();
                            armed.lazyHead(pr.lazy_head);
                            const lg = try dsv41_model.extendVision(mdl, sess.ids_buf[0..pr.rows], pr.want, dsv41_weights.SPAN, vr);
                            _ = mlx.mlx_array_free(lg);
                        }
                    },
                    .draft => {
                        var d = if (pr.draft_sampled)
                            try dsv41_forward.draftMeasuredSampled(mdl, sess.ids_buf[0], @intCast(pr.rows), .{
                                .sampling = .{
                                    .temperature = 0.8,
                                    .top_p = 0.95,
                                    .top_k = 40,
                                    .min_p = 0.05,
                                    .suppress_mask = sess.probe_suppress,
                                },
                                .draw_root = 1,
                                .draw_base = 0,
                            }, null)
                        else
                            try dsv41_forward.draftMeasured(mdl, sess.ids_buf[0], pr.draft_heads, @intCast(pr.rows), null);
                        d.deinit();
                    },
                    .finish_verify => {
                        try dsv41_forward.finishVerify(mdl, pr.keep - 1);
                    },
                    .joined => {
                        const n = pr.groups.len;
                        const push = mdl.pushRowsLmHeadNax(if (pr.lm_head_nax) true else null);
                        defer push.end();
                        const armed = mdl.arm(.rows);
                        defer armed.end();
                        armed.lazyHead(pr.lazy_head);
                        const joined = try dsv41_forward.extendRows(mdl, st_in.segs[0..n]);
                        try freeJoinedViewsAndFree(joined, sess.reqs[0..n], st_in.segs[0..n], mdl);
                    },
                    .draft_batch => {
                        const n = pr.groups.len;
                        var drafts: [store_mod.max_joined_slots]dsv41_forward.Draft = undefined;
                        try dsv41_forward.draftBatch(mdl, st_in.rptrs[0..n], st_in.t1s[0..n], pr.groups[0..n], pr.draft_heads, drafts[0..n]);
                        for (drafts[0..n]) |*d| d.deinit();
                    },
                    .finish_verify_joined => {
                        const n = pr.groups.len;
                        try dsv41_forward.finishVerifyJoined(mdl, st_in.rptrs[0..n], st_in.accepteds_buf[0..n]);
                    },
                }
            }
        }.exec);
    }
};

/// Makes the pipelines a probe's dispatches name, with no forward run and no trace kept (`core.dry_makes`).
pub const Make = struct {
    pub fn run(_: Make, m: *Model, gpa: std.mem.Allocator, reach: usize, probe: Probe) !void {
        var session = try DrySession.init(m, gpa, reach);
        defer session.deinit();
        try session.runProbe(probe, .zeros);
    }
};

/// The grouped DSpark ticks a load takes (`dsv41_sched.groupForward`), as probes of its three executions: the batch
/// draft, the joined forward over each request's verify rows, and the joined finish. One description for the plans'
/// region (`widest`) and for the pipelines (`covering`), so neither is a list someone keeps by hand.
pub const GroupTicks = struct {
    m: *Model,
    gpa: std.mem.Allocator,
    reach: usize,
    /// The rows the load joins: no tick carries more.
    joined: usize,
    ran: usize = 0,

    /// The verify rows a request of a tick takes at most: a block behind its first token, beside another request.
    pub fn blockMax(self: *const GroupTicks) usize {
        return @min(groupVerifyMax(self.m), self.reach, self.joined -| 1);
    }

    /// The draft a tick hands each of `k` drafting requests at most (`dsv41_sched.allocateDraftWidths`, leaving a
    /// verify base row to every request); 0 when that many requests leave no row to draft for.
    pub fn draftMax(self: *const GroupTicks, k: usize) usize {
        return @min(@as(usize, self.m.cfg.dspark.block), self.joined -| k);
    }

    fn frontDraftSplit(max_w: usize, total: usize, out: []u32) void {
        var left = total;
        for (out, 0..) |*d, i| {
            d.* = @intCast(@min(max_w, left - (out.len - i - 1)));
            left -= d.*;
        }
    }

    /// The positions a tick is probed at: where a request's pending rows are the most a group holds, and the
    /// deepest; `short` adds a window not yet full, which takes kernels of its own.
    pub fn depths(self: *const GroupTicks, short: bool) [3]?usize {
        const deep = self.reach -| @min(groupVerifyMax(self.m), self.reach);
        const pend = pendPos(deep, maxRatio(&self.m.cfg));
        const first = @min(1, deep);
        return .{ deep, if (pend != deep) pend else null, if (short and first != deep and first != pend) first else null };
    }

    /// The joined forward of a tick whose requests take `groups` rows each (a verify block of two or more, or one
    /// plain row), every request at position `at`. The head is lazy as the load's, as the tick asks it.
    pub fn forward(self: *GroupTicks, groups: []const u32, at: usize, sink: anytype) !void {
        var total: usize = 0;
        for (groups) |g| total += g;
        if (groups.len < 2 or groups.len > store_mod.max_joined_slots or total > self.joined) return error.Dsv41RowsWidth;
        var ns: [store_mod.max_joined_slots]usize = @splat(at);
        try sink.run(self.m, self.gpa, self.reach, .{ .phase = .joined, .rows = total, .groups = groups, .ns = ns[0..groups.len], .lazy_head = self.m.lazy_head, .route_spec = self.m.route_spec });
        self.ran += 1;
        if (total > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) and self.m.dspark_exact and exl3.kernels.gemmNaxOn()) {
            try sink.run(self.m, self.gpa, self.reach, .{ .phase = .joined, .rows = total, .groups = groups, .ns = ns[0..groups.len], .lazy_head = self.m.lazy_head, .route_spec = self.m.route_spec, .lm_head_nax = true });
            self.ran += 1;
        }
        _ = &ns;
    }

    /// The joined finish of a tick's verify `blocks`, each keeping its first row and `accepteds` more.
    pub fn finish(self: *GroupTicks, blocks: []const u32, accepteds: []const usize, at: usize, sink: anytype) !void {
        var total: usize = 0;
        for (blocks) |w| total += w;
        if (blocks.len == 0 or blocks.len > store_mod.max_joined_slots or total > self.joined) return error.Dsv41RowsWidth;
        var ns: [store_mod.max_joined_slots]usize = @splat(at);
        try sink.run(self.m, self.gpa, self.reach, .{ .phase = .finish_verify_joined, .rows = total, .groups = blocks, .ns = ns[0..blocks.len], .accepteds = accepteds });
        self.ran += 1;
        _ = &ns;
    }

    /// A batch draft of `widths` tokens by request.
    pub fn drafts(self: *GroupTicks, widths: []const u32, at: usize, sink: anytype) !void {
        var total: usize = 0;
        for (widths) |d| total += d;
        if (widths.len == 0 or widths.len > store_mod.max_joined_slots or total > self.joined) return error.Dsv41RowsWidth;
        var ns: [store_mod.max_joined_slots]usize = @splat(at);
        try sink.run(self.m, self.gpa, self.reach, .{ .phase = .draft_batch, .rows = total, .groups = widths, .ns = ns[0..widths.len], .draft_heads = .conf });
        self.ran += 1;
        _ = &ns;
    }

    /// `groups` requests over `total` rows, the rows handed out front first: each request takes the widest block
    /// that leaves a row for every request after it. Returns the count of blocks (requests of two rows or more).
    fn frontSplit(self: *const GroupTicks, total: usize, groups: usize, out: *[store_mod.max_joined_slots]u32) usize {
        const v = self.blockMax();
        var left = total;
        var blocks: usize = 0;
        for (out[0..groups], 0..) |*g, i| {
            const w = @min(v, left - (groups - i - 1));
            g.* = @intCast(w);
            left -= w;
            if (w >= 2) blocks += 1;
        }
        return blocks;
    }

    /// `k` blocks over the joined rows, the rows left over as plain requests: as evenly as the rows go, or `front`
    /// first (each block the widest that leaves two rows to every block after it). Returns the count of requests,
    /// or null when the joined rows do not hold `k` blocks beside another request.
    fn blockSplit(self: *const GroupTicks, k: usize, front: bool, out: *[store_mod.max_joined_slots]u32) ?usize {
        const v = self.blockMax();
        const room = if (k == 1) self.joined -| 1 else self.joined;
        if (v < 2 or k == 0 or k > store_mod.max_joined_slots or k * 2 > room) return null;
        const base = @min(v, room / k);
        var left = room;
        for (out[0..k], 0..) |*g, i| {
            const w = if (front) @min(v, left - 2 * (k - i - 1)) else if (base < v and i < room % k) base + 1 else base;
            g.* = @intCast(w);
            left -= w;
        }
        const plain = @min(self.joined - (room - left), store_mod.max_joined_slots - k);
        for (out[k..][0..plain]) |*g| g.* = 1;
        return if (k + plain < 2) null else k + plain;
    }

    /// The widest ticks, for the region: at every count of verify blocks, the joined rows split among them evenly
    /// and front first, the rows left filled with plain requests, the finish keeping one row of each block and
    /// every row; and at every count of drafting requests the widest draft a tick hands each.
    pub fn widest(self: *GroupTicks, sink: anytype) !void {
        if (self.blockMax() < 2) return;
        try self.widestImpl(sink, true);
    }

    fn widestImpl(self: *GroupTicks, sink: anytype, comptime coalesce: bool) !void {
        const positions = self.depths(false);
        for (positions, 0..) |depth, di| {
            const at = depth orelse continue;
            var k: usize = 1;
            while (k * 2 <= self.joined and k <= store_mod.max_joined_slots) : (k += 1) {
                var splits: [2][store_mod.max_joined_slots]u32 = undefined;
                for ([_]bool{ false, true }, 0..) |front, i| {
                    const n = self.blockSplit(k, front, &splits[i]) orelse continue;
                    const groups = splits[i][0..n];
                    if (i > 0 and std.mem.eql(u32, groups, splits[0][0..n])) continue;
                    try self.forward(groups, at, sink);
                    var accepteds: [store_mod.max_joined_slots]usize = @splat(0);
                    // Both splits trim every block to one row. finishVerifyJoined
                    // slices fixed buffers at offsets determined by at and keep,
                    // never by the discarded suffix. The k commits are identical.
                    if (!coalesce or !front) try self.finish(groups[0..k], accepteds[0..k], at, sink);
                    for (accepteds[0..k], groups[0..k]) |*acc, w| acc.* = w - 1;
                    try self.finish(groups[0..k], accepteds[0..k], at, sink);
                }
            }
            k = 1;
            while (k < self.joined and k <= store_mod.max_joined_slots) : (k += 1) {
                // draftBatch reads min(window, n) keys via Ring.read (take).
                // Once full, only index, position and attnDsparkNax metadata
                // values change. One request takes draftMeasuredWith instead.
                if (coalesce and di != 0 and k > 1 and at >= self.m.cfg.window) continue;
                const max_w = self.draftMax(k);
                if (max_w == 0) continue;
                const cap_total = @min(self.joined, k * max_w);
                var widths: [store_mod.max_joined_slots]u32 = undefined;
                GroupTicks.frontDraftSplit(max_w, cap_total, widths[0..k]);
                try self.drafts(widths[0..k], at, sink);
            }
        }
    }

    /// Next total-row probe point for `covering` and off-plan warm: every integer through `NAX_ROWS_MAX` (64),
    /// then `65` (entry into dynamic-M `Arm.gemm`), 32-row tile steps, and `limit`.
    pub fn nextCoveringTotal(cur: usize, limit: usize) usize {
        const dense_max: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
        if (cur <= dense_max) return cur + 1;
        if (cur >= limit) return limit + 1;
        return @min(((cur / 32) + 1) * 32, limit);
    }

    /// The ticks whose kernels a served tick takes, for the pipelines. Specialized kernels vary along 1D
    /// orthogonal axes (`total` joined rows, `lm_head_nax`, per-segment `w` past `rowsMax`, `plain` count for
    /// `commitMainJoined`, `n > 8` ring-batch chunking, `total_kept` in finish, `total_b` and Markov `M ∈ 2..8`
    /// in drafts, and `{deep, pend, first}` depths), rather than the full 3D Cartesian product.
    pub fn covering(self: *GroupTicks, sink: anytype) !void {
        const v = self.blockMax();
        if (v < 2) return;
        const ds = self.depths(true);
        const deep = ds[0] orelse return;

        // 1. Joined forwards (`.joined`): 1D sweep over every total row count 3..joined at `deep`,
        //    plus structural edge shapes (`plain == 0`, `plain >= 2`, `n ∈ {9, 10}` ring-batch chunking,
        //    per-segment width `1..v` when `total > 16`), and per-segment widths at `pend` / `first`.
        var seen_plain0 = false;
        var seen_plain2 = false;
        {
            var total: usize = 3;
            while (total <= self.joined) : (total = nextCoveringTotal(total, self.joined)) {
                const n = @max(@as(usize, 2), (total + v - 1) / v);
                if (n > store_mod.max_joined_slots or n >= total) continue;
                var groups: [store_mod.max_joined_slots]u32 = undefined;
                const blocks = self.frontSplit(total, n, &groups);
                const plain = n - blocks;
                if (plain == 0) seen_plain0 = true;
                if (plain >= 2) seen_plain2 = true;
                try self.forward(groups[0..n], deep, sink);
            }
            if (self.joined >= 4 and !seen_plain0) {
                try self.forward(&.{ 2, 2 }, deep, sink);
            }
            if (self.joined >= 4 and !seen_plain2) {
                try self.forward(&.{ 2, 1, 1 }, deep, sink);
            }
            // Multi-chunk `kvRowRingBatchInPlace` (`targets.len > 8`): `n == 9` (`8 + 1` single tail) and `n == 10` (`8 + 2`).
            if (self.joined >= 10) {
                const g9 = [_]u32{ 2, 1, 1, 1, 1, 1, 1, 1, 1 };
                try self.forward(&g9, deep, sink);
            }
            if (self.joined >= 11) {
                const g10 = [_]u32{ 2, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
                try self.forward(&g10, deep, sink);
            }
            // Past `DECODE_ROWS_MAX` (16), `comp_proj_all` is skipped and each segment runs per-segment compress on `sg.rows`.
            if (self.joined > exl3.kernels.DECODE_ROWS_MAX) {
                const wide_tot: usize = exl3.kernels.DECODE_ROWS_MAX + 1;
                var w: usize = 2;
                while (w <= v) : (w += 1) {
                    const rem = wide_tot - w;
                    const tail_n = @max(@as(usize, 1), (rem + v - 1) / v);
                    if (1 + tail_n > store_mod.max_joined_slots) continue;
                    var groups: [store_mod.max_joined_slots]u32 = undefined;
                    groups[0] = @intCast(w);
                    var left = rem;
                    for (groups[1 .. 1 + tail_n], 0..) |*g, i| {
                        const gw = @min(v, left - (tail_n - i - 1));
                        g.* = @intCast(gw);
                        left -= gw;
                    }
                    try self.forward(groups[0 .. 1 + tail_n], deep, sink);
                }
                // Ensure a plain `w = 1` segment also runs per-segment compress at `total > 16`.
                const n_plain1 = @min(store_mod.max_joined_slots, @max(@as(usize, 2), (wide_tot - 1 + v - 1) / v) + 1);
                if (n_plain1 < wide_tot) {
                    var groups: [store_mod.max_joined_slots]u32 = undefined;
                    _ = self.frontSplit(wide_tot, n_plain1, &groups);
                    try self.forward(groups[0..n_plain1], deep, sink);
                }
            }
            for (ds[1..]) |depth| {
                const at = depth orelse continue;
                var w: usize = 2;
                while (w <= v and w + 1 <= self.joined) : (w += 1) {
                    try self.forward(&.{ @intCast(w), 1 }, at, sink);
                }
                if (self.joined >= 4) {
                    try self.forward(&.{ 2, 2 }, at, sink);
                    try self.forward(&.{ 2, 1, 1 }, at, sink);
                }
                if (self.joined > exl3.kernels.DECODE_ROWS_MAX) {
                    const n_hi = @max(@as(usize, 2), (self.joined + v - 1) / v);
                    if (n_hi <= store_mod.max_joined_slots and n_hi < self.joined) {
                        var groups: [store_mod.max_joined_slots]u32 = undefined;
                        _ = self.frontSplit(self.joined, n_hi, &groups);
                        try self.forward(groups[0..n_hi], at, sink);
                    }
                }
            }
        }

        // 2. Joined finish (`.finish_verify_joined`): `k == 1` for every `keep ∈ 1..v` (`commitMain`),
        //    `k >= 2` for every `total_kept ∈ 2..joined` (`stage_stq` joined `main_proj`/`wkv`),
        //    plus trimmed/untrimmed/mixed rollback branches at `pend` / `first`.
        {
            var keep: usize = 1;
            while (keep <= v) : (keep += 1) {
                try self.finish(&.{@intCast(v)}, &.{keep - 1}, deep, sink);
            }
            if (self.joined >= 4) {
                var total_kept: usize = 2;
                while (total_kept <= self.joined) : (total_kept = nextCoveringTotal(total_kept, self.joined)) {
                    const k = @max(@as(usize, 2), (total_kept + v - 1) / v);
                    if (k * 2 > self.joined or k > store_mod.max_joined_slots) continue;
                    var blocks: [store_mod.max_joined_slots]u32 = undefined;
                    if (self.blockSplit(k, false, &blocks) == null) continue;
                    var max_rows: usize = 0;
                    for (blocks[0..k]) |b| max_rows += b;
                    if (total_kept > max_rows) continue;
                    var accepteds: [store_mod.max_joined_slots]usize = undefined;
                    var extra = total_kept - k;
                    for (accepteds[0..k], blocks[0..k]) |*acc, b| {
                        acc.* = @min(extra, b - 1);
                        extra -= acc.*;
                    }
                    try self.finish(blocks[0..k], accepteds[0..k], deep, sink);
                }
            }
            for (ds[1..]) |depth| {
                const at = depth orelse continue;
                try self.finish(&.{@intCast(v)}, &.{0}, at, sink);
                try self.finish(&.{@intCast(v)}, &.{v - 1}, at, sink);
                if (self.joined >= 4) {
                    var blocks: [store_mod.max_joined_slots]u32 = undefined;
                    if (self.blockSplit(2, false, &blocks) != null) {
                        try self.finish(blocks[0..2], &.{ 0, 0 }, at, sink);
                        try self.finish(blocks[0..2], &.{ blocks[0] - 1, blocks[1] - 1 }, at, sink);
                        if (blocks[1] > 1) {
                            try self.finish(blocks[0..2], &.{ 0, blocks[1] - 1 }, at, sink);
                        }
                    }
                }
            }
        }

        // 3. Batch drafts (`.draft_batch`): solo `k == 1` across `1..draftMax(1)`, 1D `total_b ∈ 2..joined`
        //    covering Markov `M ∈ 2..8` and `k == 9` (`!can_batch_markov`), plus short-window depth.
        {
            const max1 = self.draftMax(1);
            var w1: usize = 1;
            while (w1 <= max1) : (w1 += 1) {
                try self.drafts(&.{@intCast(w1)}, deep, sink);
            }
            var hit_k: [10]bool = @splat(false);
            var hit_uneven = false;
            var total_b: usize = 2;
            while (total_b <= self.joined) : (total_b = nextCoveringTotal(total_b, self.joined)) {
                var chosen_k: usize = 0;
                const k_lim = @min(self.joined - 1, store_mod.max_joined_slots);
                // Prefer an unhit `k ∈ 2..9` that can realize `total_b` so Markov `M ∈ 2..8` and `k == 9` ride the sweep.
                var cand: usize = 2;
                while (cand <= @min(k_lim, 9)) : (cand += 1) {
                    if (hit_k[cand]) continue;
                    const mw = self.draftMax(cand);
                    if (mw > 0 and cand <= total_b and total_b <= cand * mw) {
                        chosen_k = cand;
                        break;
                    }
                }
                if (chosen_k == 0) {
                    cand = 2;
                    while (cand <= k_lim) : (cand += 1) {
                        const mw = self.draftMax(cand);
                        if (mw > 0 and cand <= total_b and total_b <= cand * mw) {
                            chosen_k = cand;
                            break;
                        }
                    }
                }
                if (chosen_k == 0) continue;
                var widths: [store_mod.max_joined_slots]u32 = undefined;
                GroupTicks.frontDraftSplit(self.draftMax(chosen_k), total_b, widths[0..chosen_k]);
                if (chosen_k <= 8 and widths[0] > widths[chosen_k - 1] and widths[chosen_k - 1] == 1) hit_uneven = true;
                try self.drafts(widths[0..chosen_k], deep, sink);
                if (chosen_k < hit_k.len) hit_k[chosen_k] = true;
            }
            var k_miss: usize = 2;
            while (k_miss <= @min(self.joined - 1, 9)) : (k_miss += 1) {
                if (hit_k[k_miss] or self.draftMax(k_miss) == 0) continue;
                var widths: [store_mod.max_joined_slots]u32 = @splat(1);
                try self.drafts(widths[0..k_miss], deep, sink);
            }
            if (!hit_uneven and self.joined >= 3 and self.draftMax(2) >= 2) {
                try self.drafts(&.{ 2, 1 }, deep, sink);
            }
            const dspark_nax = mla.dsparkNaxFits(&self.m.cfg, self.m.act, self.m.attn_nax, self.m.fused);
            for (ds[1..]) |depth| {
                const at = depth orelse continue;
                if (at >= self.m.cfg.window and dspark_nax) continue;
                if (max1 > 0) {
                    if (!dspark_nax) {
                        var ws: usize = 1;
                        while (ws <= max1) : (ws += 1) {
                            try self.drafts(&.{@intCast(ws)}, at, sink);
                        }
                    } else {
                        try self.drafts(&.{1}, at, sink);
                        if (max1 > 1) try self.drafts(&.{@intCast(max1)}, at, sink);
                    }
                }
                if (self.joined >= 3) {
                    const max2 = self.draftMax(2);
                    if (max2 > 0) {
                        if (!dspark_nax) {
                            var ws: usize = 1;
                            while (ws <= max2) : (ws += 1) {
                                try self.drafts(&.{ @intCast(ws), 1 }, at, sink);
                            }
                        } else {
                            try self.drafts(&.{ @intCast(@min(@as(usize, 2), max2)), 1 }, at, sink);
                        }
                    }
                }
            }
        }
    }
};

/// Makes every pipeline a grouped DSpark tick takes, read off the plans' own probes with no forward run: the load's
/// warm of those ticks, in place of forwards over hand-picked requests. Before the seal. False when the load's plans
/// do not hold its grouped ticks (`groupPlanned`), which then run in the wide region and are warmed there.
pub fn makeGroupPipelines(m: *Model, gpa: std.mem.Allocator) !bool {
    const p = m.plans orelse m.recorded orelse return false;
    if (!groupHeld(m, p)) return false;
    if (!m.serves_rows) return true;
    if (m.plans != null) try p.releaseAliasLease();
    if (m.loop != null) try loop_ops.warmLoopPipelines(dsv41_model.stateStream(m), m.act);
    const dry = plan.DryMakesGuard.begin();
    defer dry.end();
    const made = core.pipelineCount();
    const t0 = core.nowNs();
    var session = try DrySession.init(m, gpa, p.reach);
    defer session.deinit();
    var ticks: GroupTicks = .{ .m = m, .gpa = gpa, .reach = p.reach, .joined = p.joined };
    try ticks.covering(&session);
    log.info("[dsv41-plan] grouped DSpark warm: {d} pipelines from {d} dry executions in {d} ms\n", .{ core.pipelineCount() - made, ticks.ran, (core.nowNs() - t0) / std.time.ns_per_ms });
    return true;
}

/// Dry-discovers Metal pipelines for `cooler_warm` (`narrow`, `wide`, `beside`, `narrow_after`, and vision)
/// using a single reusable `DrySession` with `core.dry_makes = true`, avoiding real GPU forwards and SSD reads.
/// Returns false when no plans exist, under TP, or after `core.sealed`.
pub fn makeWarmPipelines(m: *Model, gpa: std.mem.Allocator, chunk: usize, beside: usize, eng: ?*const expert_stream.Engine) !bool {
    const p = m.plans orelse m.recorded orelse return false;
    if (!plan.dryWarmEligibleNow(true, true, tp.on())) return false;
    if (m.plans) |pl| try pl.releaseAliasLease();
    if (m.loop != null) try loop_ops.warmLoopPipelines(dsv41_model.stateStream(m), m.act);

    const dry = plan.DryMakesGuard.begin();
    defer dry.end();

    const made0 = core.pipelineCount();
    const t0 = core.nowNs();
    var session = try DrySession.init(m, gpa, p.reach);
    defer session.deinit();

    const narrow_max: usize = sampler_draw.max_rows * 2 + 1;
    const wide_chunk: usize = @min(chunk, p.reach);
    const max_r: usize = maxRatio(&m.cfg);
    var probes: usize = 0;

    // 1. Narrow prompt/tail widths 1..narrow_max at cold (`n = 0`), deep (`n = reach - r`), and pending boundaries.
    const n_lim = @min(narrow_max, wide_chunk);
    for (1..n_lim + 1) |r| {
        const ph: Phase = if (r <= exl3.kernels.DECODE_ROWS_MAX) .forward else .wide;
        const lazy = m.lazy_head and r == 1;
        try session.runProbe(.{ .phase = ph, .rows = r, .n = 0, .want = .last, .lazy_head = lazy, .route_spec = m.route_spec }, .spread);
        probes += 1;
        // Mixed rows bypass segFfnIn on masked layers. Discover the fused arm too.
        if (m.cfg.non_bos_mask.has_any and r >= 2 and r <= 6) {
            try session.runProbe(.{ .phase = ph, .rows = r, .uniform_bos = true, .route_spec = m.route_spec }, .zeros);
            probes += 1;
        }
        const n_deep = p.reach -| r;
        if (n_deep > 0) {
            try session.runProbe(.{ .phase = ph, .rows = r, .n = n_deep, .want = .last, .lazy_head = lazy, .route_spec = m.route_spec }, .spread);
            probes += 1;
        }
        if (m.route_spec and (r == 1 or r == 2 or r == exl3.kernels.DECODE_ROWS_MAX)) {
            try session.runProbe(.{ .phase = .forward, .rows = r, .n = n_deep, .want = .last, .lazy_head = lazy, .route_spec = false }, .spread);
            probes += 1;
        }
        if (r == 1 or r == 2 or r == exl3.kernels.DECODE_ROWS_MAX or r == exl3.kernels.DECODE_ROWS_MAX + 1 or r == n_lim) {
            const pend = pendPos(n_deep, max_r);
            if (pend != n_deep and pend != 0) {
                try session.runProbe(.{ .phase = ph, .rows = r, .n = pend, .want = .last, .lazy_head = lazy, .route_spec = m.route_spec }, .spread);
                probes += 1;
            }
        }
        if (m.hasVerifySlack() and r >= 2 and r <= (if (m.dspark != null) cfg_mod.ring_slack else verifyMax(m)) and p.reach >= r) {
            const n_short = @min(@as(usize, 1), n_deep);
            try session.runProbe(.{ .phase = .forward, .rows = r, .n = n_short, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = m.route_spec }, .spread);
            probes += 1;
            if (n_deep != n_short) {
                try session.runProbe(.{ .phase = .forward, .rows = r, .n = n_deep, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = m.route_spec }, .spread);
                probes += 1;
            }
            if (r == 2 and cfg_mod.verifyMaskTau() > 0.0) {
                try session.runProbe(.{ .phase = .forward, .rows = r, .n = n_deep, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = m.route_spec, .verify_mask_exact_rows = 1 }, .spread);
                probes += 1;
            }
        }
    }

    // 2. Wide chunks: unaligned (`99`, `100`, `127`, `128`), Class.d MoE INT8 cutover edges,
    // non-Ultra BM=32 BN=64 edges (`WIN=65600` & `WIN=64`), Class.s pack-order 32*E gate edges,
    // `beside`, and `wide_chunk` (including CED state-only).
    const moe_cut = exl3.policy.moeI8CutoverWarmRowsFor(wide_chunk, m.cfg.experts, @intCast(m.cfg.top_k), exl3.device.current().class);
    const moe_bm32 = if (exl3.kernels.gemmNaxOn())
        moeI8Bm32WarmEdges(wide_chunk, m.cfg.experts, @intCast(m.cfg.top_k), exl3.device.current().class)
    else
        [2]usize{ 0, 0 };
    const gate_cut: [2]usize = if (m.cfg.expert_dec != null and exl3.kernels.gemmNaxOn())
        exl3.policy.routedInt8GateWarmRowsFor(wide_chunk, m.cfg.experts, @intCast(m.cfg.top_k), exl3.device.current().class, m.cfg.expert_tile_order == .pair_major, exl3.kernels.int8MoeOverride())
    else
        .{ 0, 0 };
    const wide_cands = [_]usize{ 64, 99, 100, 127, 128, moe_cut[0], moe_cut[1], moe_bm32[0], moe_bm32[1], gate_cut[0], gate_cut[1], beside, wide_chunk };
    for (wide_cands, 0..) |rw, wi| {
        if (rw <= narrow_max or rw > wide_chunk) continue;
        var dup = false;
        for (wide_cands[0..wi]) |prev| if (prev == rw) {
            dup = true;
            break;
        };
        if (dup) continue;
        try session.runProbe(.{ .phase = .wide, .rows = rw, .n = 0, .want = .last, .route_spec = m.route_spec }, .spread);
        probes += 1;
        const n_deep = p.reach -| rw;
        if (n_deep > 0) {
            try session.runProbe(.{ .phase = .wide, .rows = rw, .n = n_deep, .want = .last, .route_spec = m.route_spec }, .spread);
            probes += 1;
        }
        if (rw == wide_chunk and m.ced_split != null and rw > m.cfg.window) {
            try session.runProbe(.{ .phase = .wide, .rows = rw, .n = 0, .want = .last, .ced_skip = true, .route_spec = m.route_spec }, .spread);
            probes += 1;
        }
    }

    // 2a. Merged encoder MoE widths above `wide_chunk` when macro prefill is eligible on `eng`,
    // covering any higher `moeI8ScheduleFor` tier or `gemmGridYx` (`WIN=65600` -> `WIN=64`) transition.
    if (eng) |e| {
        probes += try @import("dsv41_macro.zig").dryWarmMergedMoe(m, gpa, e, wide_chunk);
    }

    // 2b. Wide BurstEdit verify + finish_verify (`m.verifySlack() > ring_slack`):
    // dry-discover Metal pipelines for wide verify (`want = .all, verify = true`) and rollback/commit `finish_verify`.
    if (m.hasVerifySlack() and m.verifySlack() > cfg_mod.ring_slack) {
        const burst_v: usize = @min(@as(usize, m.verifySlack()), p.reach);
        if (burst_v > cfg_mod.ring_slack) {
            const n_deep = p.reach -| burst_v;
            const n_short = @min(@as(usize, 1), n_deep);
            try session.runProbe(.{ .phase = .wide, .rows = burst_v, .n = n_short, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = false }, .spread);
            probes += 1;
            if (n_deep != n_short) {
                try session.runProbe(.{ .phase = .wide, .rows = burst_v, .n = n_deep, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = false }, .spread);
                probes += 1;
            }
            const pend_v = pendPos(n_deep, max_r);
            if (pend_v != n_deep and pend_v != n_short) {
                try session.runProbe(.{ .phase = .wide, .rows = burst_v, .n = pend_v, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = false }, .spread);
                probes += 1;
            }
            for ([_]usize{ 1, burst_v }) |keep| {
                try session.runProbe(.{ .phase = .finish_verify, .rows = burst_v, .n = n_deep, .keep = keep, .verify = true }, .spread);
                probes += 1;
            }
            if (pend_v != n_deep) {
                try session.runProbe(.{ .phase = .finish_verify, .rows = burst_v, .n = pend_v, .keep = 1, .verify = true }, .spread);
                probes += 1;
            }
            if (burst_v > cfg_mod.ring_slack + 1) {
                const unaligned_v: usize = cfg_mod.ring_slack + 1;
                const n_unaligned = p.reach -| unaligned_v;
                try session.runProbe(.{ .phase = .wide, .rows = unaligned_v, .n = n_unaligned, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = false }, .spread);
                probes += 1;
                try session.runProbe(.{ .phase = .finish_verify, .rows = unaligned_v, .n = n_unaligned, .keep = 2, .verify = true }, .spread);
                probes += 1;
            }
        }
    }

    // 3. Vision image-splice paths when the pack carries image bias weights.
    if (m.cfg.vision != null and m.cfg.image_token_id != 0 and m.cfg.layers > 0) {
        var has_vl_bias = true;
        for (m.layers[0..m.cfg.layers]) |*ly| if (ly.gate_bias_vl.ctx == null) {
            has_vl_bias = false;
            break;
        };
        if (has_vl_bias) {
            const img_narrow = @min(@as(usize, 2), p.reach);
            if (img_narrow >= 1) {
                try session.runProbe(.{ .phase = .forward, .rows = img_narrow, .n = 0, .want = .last, .has_img = true, .route_spec = m.route_spec }, .spread);
                probes += 1;
            }
            const img_wide = @min(wide_chunk, @as(usize, 64));
            if (img_wide > img_narrow) {
                try session.runProbe(.{ .phase = .wide, .rows = img_wide, .n = 0, .want = .last, .has_img = true, .route_spec = m.route_spec }, .spread);
                probes += 1;
            }
        }
    }

    // 4. Ablated projection (`dsv41_abl_proj` / `dsv41_engram_abl`) so the first ablated request compiles 0 late pipelines.
    if (m.loop == null and m.cfg.dim > 0 and p.reach > 0) {
        try session.runProbe(.{ .phase = .forward, .rows = 1, .n = 0, .want = .last, .lazy_head = m.lazy_head, .route_spec = false, .ablated = true }, .spread);
        probes += 1;
    }

    log.info("[dsv41-plan] dry warm: {d} pipelines from {d} probes in {d} ms\n", .{ core.pipelineCount() - made0, probes, (core.nowNs() - t0) / std.time.ns_per_ms });
    return true;
}

pub fn runJoined(m: *Model, segs: []const dsv41_forward.Seg, lazy_head: bool, out_views: []mlx.mlx_array) !void {
    const p = m.plans orelse return error.Dsv41NoModel;
    if (segs.len == 0 or segs.len > store_mod.max_joined_slots or segs.len > store_mod.joinedSlotsCap() or out_views.len < segs.len) return error.Dsv41RowsWidth;
    var total_rows: usize = 0;
    for (segs) |sg| total_rows += sg.ids.len;
    if (p.joined <= 1 or total_rows == 0 or total_rows > p.joined) return error.Dsv41RowsWidth;
    for (0..segs.len) |i| out_views[i] = .{ .ctx = null };
    if (m.logits_fixed[0] != null) for (segs) |sg| if (sg.request.logits_fixed[0] == null) try m.makeRequestLogits(sg.request);
    const armed = m.arm(.rows);
    defer armed.end();
    armed.lazyHead(lazy_head);
    try warmSegsAblation(m, segs);
    var narrow = try p.host.beginNarrow();
    defer narrow.deinit();
    var wrote: usize = 0;
    errdefer {
        for (out_views[0..wrote]) |v| _ = mlx.mlx_array_free(v);
        @memset(out_views[0..segs.len], .{ .ctx = null });
    }
    {
        const scope = try GemmScope.begin();
        defer scope.end();
        const joined = try dsv41_forward.extendRows(m, segs);
        defer _ = mlx.mlx_array_free(joined);
        const s = dsv41_model.stateStream(m);
        var start: usize = 0;
        for (segs, 0..) |sg, i| {
            out_views[i] = try store_mod.writeGroupBlock(&sg.request.logits_fixed, &sg.request.logits_turn, joined, @intCast(start), @intCast(start + sg.ids.len), m.logits_rows, s);
            wrote += 1;
            start += sg.ids.len;
        }
    }
    try narrow.finish();
}

pub const envelope_arch = dsv41_weights.envelope_arch;

pub const VisionEncodeKey = struct {
    quantized: bool = false,
    max_patches: u64 = 0,
    layers: u32 = 0,
    hidden: u32 = 0,
    heads: u32 = 0,
    inter: u32 = 0,
    patch: u32 = 0,
    downsample: u32 = 0,
    max_tokens: u32 = 0,
};

pub const TpPrefillKey = struct {
    microbatch: bool = false,
    sp_indexer: bool = false,
    /// The chunk start auto row-sharded index picks begin at (`mla.sp_index_auto_p0`), 0 when off.
    sp_indexer_auto: u32 = 0,
    engram_shard: bool = false,
    defer_expand: bool = true,
};

pub const TpMeshKey = struct {
    adaptive: bool = false,
    rank: u32 = 0,
    size: u32,
    heads: u32 = 0,
    o_groups: u32 = 0,
    moe_inter: u32 = 0,
    vocab_lo: u32 = 0,
    vocab_hi: u32 = 0,
    prefill: TpPrefillKey = .{},
};

pub const TpKey = union(enum) {
    off,
    adaptive: TpPrefillKey,
    sharded: TpMeshKey,
};

pub const LoopFoldedDsparkKey = struct {
    rate_n: u32 = 0,
    extras: bool = false,
};

pub const LoopKey = struct {
    depth: u32 = 1,
    core_start: u32 = 0,
    core_end: u32 = 0,
    entry_rank: u32 = 0,
    round: u8 = 0,
    control: bool = false,
    cd_armed: bool = false,
    cd_ref: u8 = 0,
    digest: u64 = 0,
    folded_rate_n: ?u32 = null,
    folded_dspark: ?LoopFoldedDsparkKey = null,
    early_exit: bool = false,
    ring_window: u32 = 0,
};

/// Exact inputs steering DeepSeek-V4.1's static-bill plan envelopes.
pub const EnvelopeKeyInput = struct {
    manifest_key: manifest.Key,
    reach: usize,
    joined: usize,
    chunk_max: usize = 0,
    lazy_head: bool = true,
    route_spec: bool = true,
    dspark_block: ?u32 = null,
    stochastic_draft: bool = false,
    has_vision: bool = false,
    guarded_layers: u64 = 0,
    encode: ?VisionEncodeKey = null,
    has_suppress: bool = false,
    alignment: u64 = plan.region.default_alignment,
    guard: u64 = plan.region.test_guard,
    wide_band_limit: u64 = plan.region.wide_band_limit,
    act_dtype: u32 = 0,
    qat_on: bool = false,
    spill_pools: bool = false,
    wide_arms_mask: u8 = 0xff,
    ced_split: ?usize = null,
    pipe_depth: usize = 0,
    window: u32 = 0,
    max_ratio: usize = 1,
    serves_rows: bool = false,
    joined_rows_cap: usize = 0,
    verify_max: usize = 0,
    verify_slack: u32 = cfg_mod.ring_slack,
    logits_rows: c_int = cfg_mod.ring_slack,
    model_flags: u32 = 0,
    index_nax_keys: usize = 0,
    index_stream_tile: usize = 0,
    prefetch_lead_rows: u8 = 0,
    prefetch_lead_multi: u8 = 0,
    streaming: cooler_pipelines.EnvelopeStreaming = .{},
    /// SSD KV-offload state: an offloaded load plans slab-indirect sparse attention and tail packing kernels, so its
    /// envelope key never collides with an all-RAM run (`EnvelopeKvOffload.off` hashes as before).
    kv_offload: cooler_pipelines.EnvelopeKvOffload = .{},
    keeps_scales: bool = false,
    has_engram: bool = false,
    stq_experts: bool = false,
    tp: TpKey = .off,
    attn_qtile: bool = true,
    attn_full_span: bool = true,
    hoist_fp4_max_nc: u32 = dsv41_kernels.default_hoist_fp4_max_nc,
    index_wide: bool = true,
    int8_moe: bool = false,
    int8_moe_override: u8 = 0,
    attn_smat: bool = false,
    index_smat: bool = false,
    loop: ?LoopKey = null,
};

fn modelFlagsMask(m: *const Model, cache_bias_on: bool, tight_residency: bool) u32 {
    var mask: u32 = 0;
    const flags = [_]bool{
        m.fused,
        m.attn_f16,
        m.attn_nax,
        m.index_nax,
        m.hc_mix_nax,
        m.attn_epilogue,
        m.shared_fold,
        m.decode_engram_ahead,
        m.dspark_exact,
        m.pack_kv,
        m.sync_layers,
        m.attn_apart,
        m.fused and dsv41_kernels.hcExpandMode() == .fp32,
        m.fused and dsv41_kernels.hcExpandMode() == .tf32,
        m.fused and dsv41_kernels.hcExpandProbed(),
        m.fused and !dsv41_kernels.kernelsShared().seg_ffn_in_off,
        m.prefetch_lead_rows > 0 and dsv41_moe.prefetchRow1OnFor(cache_bias_on, tight_residency),
        m.prefetch_lead_rows > 0 and dsv41_moe.prefetchRow1Early(),
        !m.attn_nax and dsv41_kernels.attnSmatOn(),
        dsv41_kernels.indexSmatOn(),
        m.lookup_spec and m.dspark == null,
        cfg_mod.verifyMaskTau() > 0.0,
    };
    for (flags, 0..) |f, i| {
        if (f) mask |= (@as(u32, 1) << @intCast(i));
    }
    return mask;
}

/// Revision of the TP wide-prefill layout (microbatch, SP indexer, engram shard, defer expand): bumping it retires every cached TP envelope.
const tp_prefill_rev: u32 = 9;

pub fn envelopeKey(in: EnvelopeKeyInput) [32]u8 {
    const joined_max: usize = @intCast(exl3.policy.NAX_WIDE_JOINED_MAX);
    var norm = in;
    norm.joined = if (in.joined > 1) @min(in.joined, joined_max) else 0;
    norm.logits_rows = @max(in.logits_rows, 0);
    if (norm.tp == .sharded) {
        const sh = norm.tp.sharded;
        if (sh.size <= 1) {
            norm.tp = if (sh.adaptive) .{ .adaptive = sh.prefill } else .off;
        }
    }
    var d = cooler_pipelines.beginEnvelopeDigest(envelope_arch, norm.manifest_key, norm.reach, norm.joined, joined_max);
    if (norm.tp != .off) d.addInt("tp prefill rev", tp_prefill_rev);
    if (norm.has_vision) d.addInt("vision wide sweep", 1);
    if (norm.kv_offload.enabled) d.addInt("split verify windows", 1);
    d.addInt("wide dense spread slack", 1);
    d.addInt("async settle", 1);
    cooler_pipelines.hashStruct(&d, norm);
    return d.final();
}

pub fn envelopeKeyFor(
    manifest_key: manifest.Key,
    m: *const Model,
    engine: ?*const expert_stream.Engine,
    reach: usize,
    chunk_max: usize,
    joined: usize,
    has_encode: bool,
    vision_quantized: bool,
    max_patches: u64,
    has_suppress: bool,
) [32]u8 {
    const v = if (has_encode) m.cfg.vision else null;
    const has_vision = hasVisionRows(m);
    const tp_eff = tp.effSize();
    const tp_active = tp.on() or tp_eff > 1;
    const tp_prefill: TpPrefillKey = .{
        .microbatch = dsv41_model.tpMicrobatchEnabled(),
        .sp_indexer = dsv41_model.tpSpIndexerEnabled(),
        .sp_indexer_auto = if (mla.spIndexAutoMode()) @intCast(mla.sp_index_auto_p0) else 0,
        .engram_shard = true,
        .defer_expand = true,
    };
    const tp_key: TpKey = if (tp_active) .{ .sharded = .{
        .adaptive = m.adaptive_tp,
        .rank = if (tp.on()) tp.shared().rank else 0,
        .size = tp_eff,
        .heads = m.cfg.heads,
        .o_groups = m.cfg.o_groups,
        .moe_inter = m.cfg.moe_inter,
        .vocab_lo = m.vocab_lo,
        .vocab_hi = m.vocab_hi,
        .prefill = tp_prefill,
    } } else if (m.adaptive_tp) .{ .adaptive = tp_prefill } else .off;
    const bias_active = cooler_pipelines.EnvelopeStreaming.engineBiasActive(engine);
    const cache_bias_on = bias_active and @import("../expert_plan_types.zig").shared().pick_tolerance == 0;
    const tight_residency = if (engine) |e| dsv41_moe.isTightResidency(e.plan.slots_per_layer, e.geometry.experts) else false;
    const streaming = cooler_pipelines.EnvelopeStreaming.fromEngine(engine != null and !engine.?.plan.resident, engine);
    return envelopeKey(.{
        .manifest_key = manifest_key,
        .reach = reach,
        .joined = joined,
        .chunk_max = chunk_max,
        .lazy_head = m.lazy_head,
        .route_spec = m.route_spec,
        // A head-less lookup load measures verify shapes up to its width cap, which a no-drafter load does not: its own key.
        .dspark_block = if (m.dspark != null) m.cfg.dspark.block else if (m.lookup_spec) 0x10000 + @as(u32, @intCast(verifyMax(m))) else null,
        .stochastic_draft = m.dspark != null and cfg_mod.stochasticDraftEnabled(),
        .has_vision = has_vision,
        .guarded_layers = blk: {
            var bits: u64 = 0;
            for (m.cfg.non_bos_mask.counts, 0..) |count, li| {
                if (count != 0) bits |= @as(u64, 1) << @intCast(li);
            }
            break :blk bits;
        },
        .encode = if (has_encode) .{
            .quantized = vision_quantized,
            .max_patches = max_patches,
            .layers = if (v) |vis| vis.layers else 0,
            .hidden = if (v) |vis| vis.hidden else 0,
            .heads = if (v) |vis| vis.heads else 0,
            .inter = if (v) |vis| vis.inter else 0,
            .patch = if (v) |vis| vis.patch else 0,
            .downsample = if (v) |vis| vis.downsample else 0,
            .max_tokens = if (v) |vis| vis.max_tokens else 0,
        } else null,
        .has_suppress = has_suppress,
        .wide_band_limit = plan.region.wide_band_limit,
        .act_dtype = @bitCast(@backingInt(m.act)),
        .qat_on = m.qat_on,
        .spill_pools = m.cfg.spill_pools,
        .wide_arms_mask = if (m.cfg.wide_arms) |wa|
            (@as(u8, @intFromBool(wa.expand_fused)) | (@as(u8, @intFromBool(wa.engram_fused)) << 1) | (@as(u8, @intFromBool(wa.grouped_heads)) << 2))
        else
            0xff,
        .ced_split = m.ced_split,
        .pipe_depth = m.pipe_depth,
        .window = m.cfg.window,
        .max_ratio = maxRatio(&m.cfg),
        .serves_rows = m.serves_rows,
        .joined_rows_cap = m.joined_rows_cap,
        .verify_max = verifyMax(m),
        .verify_slack = m.verifySlack(),
        .logits_rows = m.logits_rows,
        .model_flags = modelFlagsMask(m, cache_bias_on, tight_residency),
        .index_nax_keys = m.index_nax_keys,
        .index_stream_tile = m.index_stream_tile,
        .prefetch_lead_rows = dsv41_moe.effectivePrefetchLead(m.prefetch_lead_rows, 1, cache_bias_on, tight_residency),
        .prefetch_lead_multi = dsv41_moe.effectivePrefetchLead(m.prefetch_lead_rows, 2, true, true),
        .streaming = streaming,
        .kv_offload = if (m.kv_offload) |rt| cooler_pipelines.EnvelopeKvOffload.on(rt.geometry.page_bytes, @backingInt(@import("../kv_offload/types.zig").Policy.host_predictive_exact), rt.n_slabs) else .off,
        .keeps_scales = if (engine) |e| e.kept != null else false,
        .has_engram = m.hash != null,
        .stq_experts = m.cfg.expert_dec != null,
        .tp = tp_key,
        .attn_qtile = dsv41_kernels.attnQtileOn(),
        .attn_full_span = mla.attnFullSpanOn(),
        .hoist_fp4_max_nc = @intCast(dsv41_kernels.hoistFp4MaxNc()),
        .index_wide = dsv41_kernels.indexWideOn(),
        .int8_moe = exl3.kernels.int8MoeActive(),
        .int8_moe_override = if (exl3.kernels.int8MoeOverride()) |ov| (if (ov) 2 else 1) else 0,
        .attn_smat = !m.attn_nax and dsv41_kernels.attnSmatOn(),
        .index_smat = dsv41_kernels.indexSmatOn(),
        .loop = if (m.loop) |lp| .{
            .depth = @intCast(lp.depth),
            .core_start = lp.meta.core_start,
            .core_end = lp.meta.core_end,
            .entry_rank = lp.meta.entry_rank,
            .round = @backingInt(lp.meta.round),
            .control = lp.meta.control,
            .cd_armed = lp.cdArmed(),
            .cd_ref = @backingInt(lp.cd_ref),
            .digest = lp.digest,
            .folded_rate_n = if (lp.folded_active) lp.folded_rate_n else null,
            .folded_dspark = if (lp.folded_dspark_active) .{
                .rate_n = lp.folded_dspark_rate_n,
                .extras = lp.folded_dspark_has_extras,
            } else null,
            .early_exit = lp.earlyExitActive(),
            .ring_window = lp.ring_window,
        } else null,
    });
}

/// Restores `Plans` from a verified cached envelope while running all mandatory fixed Metal allocations,
/// `ensureSpecFixed`, and sampler kernel settlement.
pub fn restoreFromEnvelope(
    m: *Model,
    gpa: std.mem.Allocator,
    reach: usize,
    joined: usize,
    masks: plan_host.sample_arena.Masks,
    env: *const manifest.LoadedPlanEnvelope,
) !*Plans {
    const t0 = @import("../load_clock.zig").now();
    try ensureSpecFixed(m);
    const p = try gpa.create(Plans);
    errdefer gpa.destroy(p);
    p.* = .{
        .gpa = gpa,
        .reach = reach,
        .joined = if (joined > 1) @min(joined, store_mod.narrowCap()) else 0,
        .narrow = .{ .scratch = env.narrow.scratch, .host = env.narrow.host },
        .encode = .{ .scratch = env.encode.scratch, .host = env.encode.host },
        .envelope_key = env.key,
        .envelope_dirty = false,
    };
    errdefer p.deinit();
    try cooler_pipelines.restoreWideEntries(gpa, &p.wide_cache, env.wide);
    if (m.logits_fixed[0] == null) try m.makeLogitsBlocks();
    const rows_max = plan_host.sample_arena.sampleRowsMax(
        m.hasVerifySlack(),
        verifyMax(m),
        p.joined,
        m.logits_rows,
        @intCast(exl3.policy.NAX_WIDE_JOINED_MAX),
    );
    try plan_host.sample_arena.initState(
        .{ .probe_grammar_off = false, .flat_logits = false, .settle_bf16 = false, .log_tag = "[dsv41-plan]" },
        &p.sample,
        m.cfg.vocab,
        dsv41_model.stateStream(m),
        masks,
        rows_max,
    );
    p.sample.solo_rows_max = @min(rows_max, @as(u8, @intCast(cfg_mod.ring_slack)));

    cooler_pipelines.logEnvelopeRestored("[dsv41-plan]", p.narrow, p.alignment, env.wide.len, t0, "; skipped dry probes");
    return p;
}

/// Persists `p`'s narrow, encode, and wide_cache envelopes beside the active manifest.
pub fn saveEnvelope(p: *Plans) void {
    cooler_pipelines.saveCachedEnvelope(p.gpa, envelope_arch, p.envelope_key, p.narrow, p.encode, &p.wide_cache, &.{}, &p.envelope_dirty);
}

test "dsv41_plan joined undo skips only writes disjoint from replay history" {
    // Check physical slots after wraparound, including short Loop rings and
    // every per-request width of a grouped verify (including 8 x 8).
    for ([_]usize{ 8, 128 }) |window| {
        for (window..window + cfg_mod.ring_slack + 1) |cap| {
            const pos = 3 * cap - 1;
            for (1..cfg_mod.ring_slack + 1) |rows| {
                var overlap = false;
                for (pos - (window - 1)..pos) |old| {
                    for (pos..pos + rows) |new| {
                        if (old % cap == new % cap) overlap = true;
                    }
                }
                try std.testing.expectEqual(overlap, dsv41_forward.joinedUndoWidth(cap, window, rows) > 1);
            }
        }
    }
}

test "dsv41 plan: envelopeKey normalizes joined, logits_rows, and degenerate TP1 sharded mode" {
    const t = std.testing;
    const joined_max: usize = @intCast(exl3.policy.NAX_WIDE_JOINED_MAX);
    const base: EnvelopeKeyInput = .{
        .manifest_key = .{ .scope = @splat('d'), .build = @splat('1') },
        .reach = 32768,
        .joined = 4,
    };
    const k0 = envelopeKey(base);
    try t.expectEqualSlices(u8, &k0, &envelopeKey(base));

    var j0 = base;
    j0.joined = 0;
    var j1 = base;
    j1.joined = 1;
    try t.expectEqualSlices(u8, &envelopeKey(j0), &envelopeKey(j1));
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(j0)));

    var jmax = base;
    jmax.joined = joined_max;
    var jover = base;
    jover.joined = joined_max + 9;
    try t.expectEqualSlices(u8, &envelopeKey(jmax), &envelopeKey(jover));

    var lr0 = base;
    lr0.logits_rows = 0;
    var lr_neg = base;
    lr_neg.logits_rows = -5;
    try t.expectEqualSlices(u8, &envelopeKey(lr0), &envelopeKey(lr_neg));

    // Degenerate `.sharded` with `size <= 1` collapses to `.off` (or `.adaptive` when adaptive=true).
    var tp1_off = base;
    tp1_off.tp = .{ .sharded = .{ .size = 1, .rank = 7, .heads = 16, .prefill = .{ .microbatch = true } } };
    try t.expectEqualSlices(u8, &k0, &envelopeKey(tp1_off));

    const prefill: TpPrefillKey = .{ .microbatch = true, .sp_indexer = true };
    var tp_ad = base;
    tp_ad.tp = .{ .adaptive = prefill };
    var tp1_ad = base;
    tp1_ad.tp = .{ .sharded = .{ .adaptive = true, .size = 1, .rank = 3, .prefill = prefill } };
    try t.expectEqualSlices(u8, &envelopeKey(tp_ad), &envelopeKey(tp1_ad));
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(tp_ad)));

    var tp2 = base;
    tp2.tp = .{ .sharded = .{ .size = 2, .prefill = prefill } };
    try t.expect(!std.mem.eql(u8, &envelopeKey(tp_ad), &envelopeKey(tp2)));

    var vis = base;
    vis.has_vision = true;
    try t.expect(!std.mem.eql(u8, &k0, &envelopeKey(vis)));
}

test "dsv41 plan: envelopeKeyFor invalidates when engine.cache_bias or expert_plan.pick_tolerance toggles (N392-03)" {
    const t = std.testing;
    const expert_plan = @import("../expert_plan_types.zig");
    const saved_tol = expert_plan.shared().pick_tolerance;
    defer expert_plan.shared().pick_tolerance = saved_tol;
    expert_plan.shared().pick_tolerance = 0;

    var m: Model = undefined;
    m.adaptive_tp = false;
    m.cfg = .{};
    m.layers = &.{};
    m.lazy_head = true;
    m.route_spec = true;
    m.dspark = null;
    m.act = .bfloat16;
    m.qat_on = false;
    m.ced_split = null;
    m.pipe_depth = 0;
    m.serves_rows = false;
    m.joined_rows_cap = 0;
    m.logits_rows = cfg_mod.ring_slack;
    m.fused = false;
    m.attn_f16 = false;
    m.attn_nax = false;
    m.index_nax = false;
    m.hc_mix_nax = false;
    m.attn_epilogue = false;
    m.shared_fold = false;
    m.decode_engram_ahead = false;
    m.dspark_exact = false;
    m.pack_kv = false;
    m.sync_layers = false;
    m.attn_apart = false;
    m.index_nax_keys = 0;
    m.index_stream_tile = 0;
    m.prefetch_lead_rows = 0;
    m.hash = null;
    m.vocab_lo = 0;
    m.vocab_hi = 0;
    m.loop = null;
    m.kv_offload = null;

    var eng: expert_stream.Engine = undefined;
    eng.layers = &.{};
    eng.plan = .{ .slots_per_layer = 32, .expert_bytes = 0, .cache_bytes = 0, .workspace_bytes = 0, .bounce_bytes = 0, .layer_bytes = 0, .prefill_peak_bytes = 0, .resident = false };
    eng.geometry = .{ .layers = 2, .experts = 64, .hidden = 64, .intermediate = 64 };
    eng.kept = null;
    eng.borrow_from = std.math.maxInt(u16);
    eng.cache_bias = 0;
    eng.cache_bias_per_layer = null;
    eng.bias_ctrl = .{
        .allocator = t.allocator,
        .layers = 2,
        .experts = 64,
        .score_kind = .positive_score_with_bias,
    };
    const mk: manifest.Key = .{ .scope = @splat('d'), .build = @splat('3') };

    {
        const kst = dsv41_kernels.kernelsShared();
        const tf32 = kst.hc_expand_tf32;
        const fp32 = kst.hc_expand_fp32;
        defer {
            kst.hc_expand_tf32 = tf32;
            kst.hc_expand_fp32 = fp32;
        }
        m.fused = true;
        defer m.fused = false;
        kst.hc_expand_tf32 = false;
        kst.hc_expand_fp32 = false;
        const chain = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
        kst.hc_expand_tf32 = false;
        kst.hc_expand_fp32 = true;
        const wide_key = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
        try t.expect(!std.mem.eql(u8, &chain, &wide_key));
        kst.hc_expand_tf32 = true;
        kst.hc_expand_fp32 = false;
        try t.expect(!std.mem.eql(u8, &wide_key, &envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false)));
    }

    const k_base = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
    try t.expectEqualSlices(u8, &k_base, &envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false));

    // Tri-state routed INT8 override (`null` auto vs `true` force vs `false` off) invalidates envelopeKeyFor.
    {
        const prev_moe = exl3.kernels.int8MoeForcePtr().*;
        defer exl3.kernels.int8MoeForcePtr().* = prev_moe;
        exl3.kernels.int8MoeForcePtr().* = null;
        const k_auto = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
        exl3.kernels.int8MoeForcePtr().* = true;
        const k_force = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
        exl3.kernels.int8MoeForcePtr().* = false;
        const k_off = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
        try t.expect(!std.mem.eql(u8, &k_auto, &k_force));
        try t.expect(!std.mem.eql(u8, &k_auto, &k_off));
        try t.expect(!std.mem.eql(u8, &k_force, &k_off));
    }

    m.adaptive_tp = true;
    try t.expect(!std.mem.eql(u8, &k_base, &envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false)));
    m.adaptive_tp = false;
    m.prefetch_lead_rows = 3;
    try t.expect(!std.mem.eql(u8, &k_base, &envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false)));
    const nax = @import("sushi_trellis").kernels.gemmNaxOn();
    try t.expect(dsv41_moe.isTightResidency(31, 64));
    try t.expect(!dsv41_moe.isTightResidency(32, 64));
    try t.expect(!dsv41_moe.isTightResidency(234, 384));
    try t.expectEqual(!nax, dsv41_moe.prefetchRow1OnFor(false, false));
    try t.expectEqual(!nax, dsv41_moe.prefetchRow1OnFor(false, true));
    try t.expectEqual(!nax, dsv41_moe.prefetchRow1OnFor(true, false));
    try t.expect(dsv41_moe.prefetchRow1OnFor(true, true));
    try t.expectEqual(@as(u8, if (nax) 6 else 7), dsv41_moe.effectivePrefetchLead(3, 1, true, true));
    try t.expectEqual(@as(u8, if (nax) 3 else 7), dsv41_moe.effectivePrefetchLead(3, 1, true, false));
    try t.expectEqual(@as(u8, if (nax) 3 else 7), dsv41_moe.effectivePrefetchLead(3, 1, false, true));
    m.prefetch_lead_rows = 0;
    eng.cache_bias = 0.5;
    const k_bias = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
    try t.expect(!std.mem.eql(u8, &k_base, &k_bias));
    // Any positive cache_bias (verylow..max..auto) maps to cache_bias_mode=1 (unified_norm_v1, zero reseal).
    eng.cache_bias = 0.20;
    try t.expectEqualSlices(u8, &k_bias, &envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false));
    eng.cache_bias = 2.00;
    try t.expectEqualSlices(u8, &k_bias, &envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false));
    // `SUSHI_BIAS_PROFILE` with `cache_bias == 0` still activates cache bias and matches `k_bias`.
    var env_prof = [_]f32{ 0.5, 0.9 };
    eng.cache_bias = 0;
    eng.bias_ctrl.env_profile_locked = true;
    eng.cache_bias_per_layer = &env_prof;
    try t.expectEqualSlices(u8, &k_bias, &envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false));
    eng.bias_ctrl.env_profile_locked = false;
    eng.cache_bias_per_layer = null;

    eng.cache_bias = 0;
    expert_plan.shared().pick_tolerance = 0.1;
    const k_tol = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
    try t.expect(!std.mem.eql(u8, &k_base, &k_tol));
    try t.expect(!std.mem.eql(u8, &k_bias, &k_tol));

    // Stochastic draft toggle invalidates the envelope key iff DSpark is loaded.
    const saved_stoch = cfg_mod.stochasticDraftForTestPtr().*;
    defer cfg_mod.stochasticDraftForTestPtr().* = saved_stoch;
    cfg_mod.stochasticDraftForTestPtr().* = true;
    const k_no_ds_on = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
    cfg_mod.stochasticDraftForTestPtr().* = false;
    const k_no_ds_off = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
    try t.expectEqualSlices(u8, &k_no_ds_on, &k_no_ds_off);

    m.dspark = @as(dsv41_weights.DsparkW, undefined);
    cfg_mod.stochasticDraftForTestPtr().* = true;
    const k_ds_on = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
    cfg_mod.stochasticDraftForTestPtr().* = false;
    const k_ds_off = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
    try t.expect(!std.mem.eql(u8, &k_ds_on, &k_ds_off));

    // Opt-in SMAT toggles invalidate envelopeKeyFor on non-NAX paths.
    {
        const attn_override = dsv41_kernels.attnSmatOverridePtr();
        const idx_override = dsv41_kernels.indexSmatOverridePtr();
        const prev_attn = attn_override.*;
        const prev_idx = idx_override.*;
        defer {
            attn_override.* = prev_attn;
            idx_override.* = prev_idx;
        }
        attn_override.* = false;
        idx_override.* = false;
        const k_smat_off = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
        attn_override.* = true;
        const k_attn_smat = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
        try t.expect(!std.mem.eql(u8, &k_smat_off, &k_attn_smat));
        attn_override.* = false;
        idx_override.* = true;
        const k_idx_smat = envelopeKeyFor(mk, &m, &eng, 4096, 1024, 4, false, false, 0, false);
        try t.expect(!std.mem.eql(u8, &k_smat_off, &k_idx_smat));
        try t.expect(!std.mem.eql(u8, &k_attn_smat, &k_idx_smat));
    }
}

test "dsv41 plan: per-mode fixed_sizes keeps CED-only large fixed asks from triggering moving_ask warnings" {
    const t = std.testing;
    const gpa = t.allocator;
    const mib: u64 = 1 << 20;
    const ced_only_fixed: u64 = 96 * mib; // > wide_band_limit (64 MiB), fixed across starts in CED mode only

    const makeTrace = struct {
        fn build(alloc: std.mem.Allocator, big: u64, small: u64) !plan_trace.Trace {
            var r = plan_trace.Recorder.begin(alloc);
            defer r.deinit();
            const a = try r.ask(big, false, false);
            const b = try r.ask(small, false, false);
            r.free(b);
            r.free(a);
            return r.end();
        }
    }.build;

    var plain_deep_tr = [_]plan_trace.Trace{try makeTrace(gpa, 128 * mib, 4 * mib)};
    defer plain_deep_tr[0].deinit();
    var ced_lo_tr = [_]plan_trace.Trace{try makeTrace(gpa, ced_only_fixed, 2 * mib)};
    defer ced_lo_tr[0].deinit();
    var ced_mid_tr = [_]plan_trace.Trace{try makeTrace(gpa, ced_only_fixed, 4 * mib)};
    defer ced_mid_tr[0].deinit();
    var ced_hi_tr = [_]plan_trace.Trace{try makeTrace(gpa, ced_only_fixed, 6 * mib)};
    defer ced_hi_tr[0].deinit();

    const plain_deep: Passes = .{ .gpa = gpa, .traces = &plain_deep_tr };
    const ced_lo: Passes = .{ .gpa = gpa, .traces = &ced_lo_tr };
    const ced_mid: Passes = .{ .gpa = gpa, .traces = &ced_mid_tr };
    const ced_hi: Passes = .{ .gpa = gpa, .traces = &ced_hi_tr };

    // Verify a CED-only fixed ask checked against CED's own deepest fixed_sizes stays below wide_band_limit,
    // while the genuinely start-dependent small ask (2..6 MiB) is still tracked accurately.
    var ced_fixed: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer ced_fixed.deinit(gpa);
    for (ced_hi.traces) |*tr| for (tr.asks) |a| {
        if (!a.host and !a.external) try ced_fixed.put(gpa, a.bytes, {});
    };
    var pl: Plans = .{ .gpa = gpa, .reach = 4096 };
    defer pl.deinit();
    var stats: SweepStats = .{};
    _ = try foldSweepPasses(&pl, &ced_lo, 0, &ced_fixed, &stats);
    _ = try foldSweepPasses(&pl, &ced_mid, 1024, &ced_fixed, &stats);
    _ = try foldSweepPasses(&pl, &ced_hi, 2048, &ced_fixed, &stats);
    const ok = try tryEvalAffineInterval(&pl, 512, 0, &ced_lo, 2, &ced_mid, 4, &ced_hi, 1, &ced_fixed, &stats);
    try t.expect(ok);
    try t.expectEqual(@as(usize, 5), stats.starts);
    try t.expectEqual(@as(u64, 6 * mib), stats.moving_ask);
    try t.expect(stats.moving_ask <= plan.region.wide_band_limit);

    // Contrast: checking CED traces against plain's fixed_sizes would have falsely flagged `ced_only_fixed`.
    var plain_fixed: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer plain_fixed.deinit(gpa);
    for (plain_deep.traces) |*tr| for (tr.asks) |a| {
        if (!a.host and !a.external) try plain_fixed.put(gpa, a.bytes, {});
    };
    try t.expect(!plain_fixed.contains(ced_only_fixed));
    try t.expect(ced_fixed.contains(ced_only_fixed));
}

test "dsv41 plan: applyMovingAskSlack is a no-op within wide_band_limit and adds aligned slack past it" {
    const t = std.testing;
    const base: plan.region.Need = .{ .scratch = 6 * (1 << 30), .host = 16 * (1 << 20) };
    const limit = plan.region.wide_band_limit;
    const align_b: u64 = 256;

    // Within or at wide_band_limit: exact no-op.
    try t.expectEqual(base, applyMovingAskSlack(base, 0, limit, align_b));
    try t.expectEqual(base, applyMovingAskSlack(base, limit, limit, align_b));
    // Zero scratch stays zero.
    try t.expectEqual(plan.region.Need{}, applyMovingAskSlack(.{}, limit + 4096, limit, align_b));

    // Past wide_band_limit (e.g. 64K stream-tile 124 MiB dense indexer score ask): adds aligned displacement slack.
    const moving: u64 = 130_023_424 + 1;
    const got = applyMovingAskSlack(base, moving, limit, align_b);
    try t.expectEqual(base.host, got.host);
    try t.expectEqual(base.scratch + std.mem.alignForward(u64, moving, align_b), got.scratch);

    // Zero or non-power-of-two alignment falls back to 1-byte alignment without panic.
    try t.expectEqual(base.scratch + moving, applyMovingAskSlack(base, moving, limit, 0).scratch);
    try t.expectEqual(base.scratch + moving, applyMovingAskSlack(base, moving, limit, 300).scratch);

    // Values near maxInt(u64) saturate cleanly instead of panicking in alignForward.
    const near_max = std.math.maxInt(u64) - 5;
    try t.expectEqual(std.math.maxInt(u64), applyMovingAskSlack(base, near_max, limit, align_b).scratch);
}

test "dsv41 engram: row-sharded TP2 and TP4 match unsharded bit-exact (plain and ablated)" {
    const t = std.testing;
    const sc_mod = @import("dsv41_scope.zig");
    const w_mod = @import("dsv41_types.zig");
    try mlx.requireGpu();

    const s = mlx.gpuStream();
    const gpa = t.allocator;
    const L: usize = 32; // > NARROW_ROWS (16), divisible by 2 and 4
    const hc: usize = 4;
    const cols: usize = 3;
    const head_dim: usize = 16;

    // Test both d=64 (TG=1) and d=1280 (TG=128 > 32, exercises simd_sum + threadgroup barrier reduction)
    // across both fused Metal kernels and the op-chain fallback, for plain and ablated modes.
    for ([_]usize{ 64, 1280 }) |d| {
        var cfg: cfg_mod.Config = .{
            .dim = @intCast(d),
            .hc_mult = hc,
            .eps = 1e-6,
            .experts = 1,
            .top_k = 1,
            .moe_inter = 16,
        };
        const experts: w_mod.Experts = .{ .resident = &.{} };

        var sc = sc_mod.Scope{ .a = gpa, .s = s, .rows = .{} };
        defer sc.deinit();

        var prng = std.Random.DefaultPrng.init(0x7e57_e9a0 ^ d);
        const rand = prng.random();
        const randBf16 = struct {
            fn make(lsc: *sc_mod.Scope, r: std.Random, shape: []const c_int, scale: f32) !mlx.mlx_array {
                var n: usize = 1;
                for (shape) |dim_v| n *= @intCast(dim_v);
                const buf = try lsc.a.alloc(f32, n);
                defer lsc.a.free(buf);
                for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
                return lsc.astype(try lsc.floats(buf, shape), .bfloat16);
            }
        }.make;

        const x = try randBf16(&sc, rand, &.{ @intCast(L), @intCast(hc), @intCast(d) }, 0.25);
        const rows = try randBf16(&sc, rand, &.{ @intCast(L * cols), @intCast(head_dim) }, 0.25);
        const wkv_w = try randBf16(&sc, rand, &.{ @intCast((hc + 1) * d), @intCast(cols * head_dim) }, 0.15);
        const qk_buf = try gpa.alloc(f32, hc * d);
        defer gpa.free(qk_buf);
        for (qk_buf) |*v| v.* = 0.8 + rand.float(f32) * 0.4;
        const qk = try sc.floats(qk_buf, &.{ @intCast(hc), @intCast(d) });
        const eng: w_mod.EngramLayer = .{
            .layer = 1,
            .wkv = .{ .w = wkv_w },
            .qk = qk,
            .table = .{ .fd = -1, .rows = 0, .head_dim = 0, .w_off = 0, .s_off = 0, .sdim = 0, .w_row = 0 },
        };

        const dir_buf = try gpa.alloc(f32, d);
        defer gpa.free(dir_buf);
        var norm_sq: f32 = 0;
        for (dir_buf) |*v| {
            v.* = rand.float(f32) * 2.0 - 1.0;
            norm_sq += v.* * v.*;
        }
        const inv_norm = 1.0 / @sqrt(norm_sq);
        for (dir_buf) |*v| v.* *= inv_norm;
        const active_abl: @import("../ablation.zig").Active = .{ .direction = dir_buf, .strength = 0.75, .profile_idx = 0, .hash = 0 };

        for ([_]bool{ true, false }) |fused| {
            for ([_]?@import("../ablation.zig").Active{ null, active_abl }) |abl| {
                var ctx: dsv41_moe.MoeCtx = .{
                    .ablation = abl,
                    .gpa = gpa,
                    .s = s,
                    .cfg = &cfg,
                    .layers = &.{},
                    .experts = &experts,
                    .dspark = null,
                    .act = .bfloat16,
                    .fused = fused,
                    .shared_fold = false,
                    .sync_layers = false,
                    .route_spec = false,
                    .route_spec_rebuilds = 0,
                    .prefetch_lead_rows = 0,
                    .prefetch_n = 0,
                    .prefetch_m = 0,
                    .pipe_depth = 0,
                    .rows = .{},
                    .prefill_int8 = false,
                    .trace = null,
                    .tap = null,
                    .profile = null,
                    .engram_shard = null,
                };
                const ref_arr = try dsv41_moe.engramApply(&sc, ctx, &eng, x, rows);
                const ref = try gpa.dupe(f32, try sc_mod.hostF32(try sc.astype(ref_arr, .float32)));
                defer gpa.free(ref);

                const want_pcols = dsv41_moe.engramPackedCols(d, hc, .bfloat16, abl != null);
                for ([_]usize{ 2, 4 }) |tp_size| {
                    // Verify Option-B packed shard shape is [L / tp_size, P_COLS] (1xD instead of 4xD).
                    const packed_rank0 = try dsv41_moe.engramPackLocal(&sc, ctx, &eng, x, rows, .{ .rank = 0, .size = tp_size, .sim = false });
                    const psh = mlx.getShape(packed_rank0);
                    try t.expectEqual(@as(usize, 2), psh.len);
                    try t.expectEqual(@as(c_int, @intCast(L / tp_size)), psh[0]);
                    try t.expectEqual(@as(c_int, @intCast(want_pcols)), psh[1]);
                    try t.expect(want_pcols < hc * d);

                    ctx.engram_shard = .{ .rank = 0, .size = tp_size, .sim = true };
                    const got_arr = try dsv41_moe.engramApply(&sc, ctx, &eng, x, rows);
                    const got = try sc_mod.hostF32(try sc.astype(got_arr, .float32));
                    try t.expectEqualSlices(f32, ref, got);
                }
            }
        }
    }
}

test "dsv41 plan widest preserves grouped dispatch and allocation shapes" {
    const t = std.testing;
    var m: Model = undefined;
    m.cfg = try cfg_mod.parseText(cfg_mod.release_config);
    m.cfg.dspark.block = 7;
    m.lazy_head = false;
    m.route_spec = false;
    m.dspark_exact = false;
    // Compare the entire shape set against the unpruned sweep. Keep exact
    // lane order and depths except for runtime-only draft positions and
    // discarded suffixes of uniformly trimmed blocks.
    const Shape = struct {
        phase: Phase,
        at: usize,
        widths: [store_mod.max_joined_slots]u32 = @splat(0),
        trim: bool = false,
        nax: bool,
    };
    const Shapes = std.AutoHashMap(Shape, void);
    const Counts = struct {
        shapes: *Shapes,
        forwards: usize = 0,
        trims: usize = 0,
        full: usize = 0,
        drafts: usize = 0,
        eight: usize = 0,

        pub fn run(self: *@This(), mdl: *Model, _: std.mem.Allocator, _: usize, p: Probe) !void {
            var shape: Shape = .{ .phase = p.phase, .at = p.ns[0], .nax = p.lm_head_nax };
            for (p.ns) |n| try t.expectEqual(shape.at, n);
            @memcpy(shape.widths[0..p.groups.len], p.groups);
            if (p.phase == .draft_batch and p.groups.len > 1) shape.at = @min(shape.at, mdl.cfg.window);
            if (p.phase == .finish_verify_joined and p.accepteds[0] == 0) {
                shape.trim = true;
                for (p.groups) |w| try t.expect(w > 1);
                @memset(shape.widths[0..p.groups.len], 1);
            }
            try self.shapes.put(shape, {});
            switch (p.phase) {
                .joined => self.forwards += 1,
                .draft_batch => self.drafts += 1,
                .finish_verify_joined => {
                    if (p.accepteds[0] == 0) {
                        for (p.accepteds) |a| try t.expectEqual(0, a);
                        self.trims += 1;
                        return;
                    }
                    for (p.groups, p.accepteds) |w, a| try t.expectEqual(w, a + 1);
                    self.full += 1;
                },
                else => unreachable,
            }
            if (p.groups.len == 8 and p.rows == 64) {
                for (p.groups) |w| try t.expectEqual(8, w);
                self.eight += 1;
            }
        }
    };
    for ([_]usize{ 4096, 100 }) |reach| {
        var ticks: GroupTicks = .{ .m = &m, .gpa = t.allocator, .reach = reach, .joined = 64 };
        var original = ticks;
        var expected = Shapes.init(t.allocator);
        defer expected.deinit();
        var actual = Shapes.init(t.allocator);
        defer actual.deinit();
        var baseline: Counts = .{ .shapes = &expected };
        try original.widestImpl(&baseline, false);
        var counts: Counts = .{ .shapes = &actual };
        try ticks.widest(&counts);
        try t.expectEqual(expected.count(), actual.count());
        var keys = expected.keyIterator();
        while (keys.next()) |key| try t.expect(actual.contains(key.*));
        if (reach == 4096) {
            try t.expectEqual(456, original.ran);
            try t.expectEqual(348, ticks.ran);
        }
        const depths: usize = if (ticks.depths(false)[1] != null) 2 else 1;
        try t.expectEqual(55 * depths, counts.forwards);
        try t.expectEqual(counts.forwards, counts.full);
        try t.expectEqual(2 * depths, counts.eight);
        try t.expectEqual(32 * depths, counts.trims);
        try t.expectEqual(if (reach == 4096) 62 + depths else 63 * depths, counts.drafts);
    }
}

test "dsv41_plan moeI8Bm32WarmEdges covers both grid_yx arms of bm32_bn64 (#1104)" {
    const t = std.testing;
    // DSv4.1-Flash (384 experts, top_k=6, chunk=2048) on M5 Max (Class.c):
    // lo=1025 stays below 32,768 padded rows (WIN=65600 / grid_yx=true),
    // hi=1536 crosses 32,768 padded rows (WIN=64 / grid_yx=false).
    const edges = moeI8Bm32WarmEdges(2048, 384, 6, .c);
    try t.expectEqual([2]usize{ 1025, 1536 }, edges);
    for (edges) |rows| {
        try t.expectEqual(exl3.policy.MoeI8Schedule.bm32_bn64, exl3.policy.moeI8ScheduleFor(@intCast(rows), 384, 6, true, .c));
    }
    const per_all_lo: c_int = @intCast((edges[0] * 6 + 63) / 64);
    const per_all_hi: c_int = @intCast((edges[1] * 6 + 63) / 64);
    try t.expect(exl3.kernels.gemmGridYx(5120, 1152, per_all_lo + 384, 64));
    try t.expect(!exl3.kernels.gemmGridYx(5120, 1152, per_all_hi + 384, 64));

    // When max_rows lies inside bm32_bn64 (e.g. 1400), max_rows itself covers the upper end and only lo is added.
    try t.expectEqual([2]usize{ 1025, 0 }, moeI8Bm32WarmEdges(1400, 384, 6, .c));
    // Below bm32_bn64 or on Class.d (M5 Ultra skips bm32_bn64): no extra probes.
    try t.expectEqual([2]usize{ 0, 0 }, moeI8Bm32WarmEdges(1024, 384, 6, .c));
    try t.expectEqual([2]usize{ 0, 0 }, moeI8Bm32WarmEdges(2048, 384, 6, .d));
}

test "dsv41_plan envelopeKeyFor: toggling lookup_spec and changing width_cap invalidate the envelope key" {
    const t = std.testing;
    const lookup_spec = @import("../lookup_spec.zig");
    lookup_spec.resetForTest();
    defer lookup_spec.resetForTest();

    var m: Model = .{
        .gpa = t.allocator,
        .s = .{},
        .cfg = try cfg_mod.parseText(cfg_mod.release_config),
        .act = .bfloat16,
        .qat_on = false,
        .embed = undefined,
        .head = undefined,
        .norm = undefined,
        .layers = &.{},
        .rope_plain = undefined,
        .rope_yarn = undefined,
    };
    m.cfg.expert_dec = .{ .codebook = .pair1, .window = .w16, .table = null };
    m.cfg.trunk_dec = .{ .codebook = .spec1, .window = .w16, .table = null };
    m.dspark = null;
    m.lookup_spec = false;
    const mk: manifest.Key = .{ .scope = "0123456789abcdef".*, .build = "fedcba9876543210".* };

    const k_plain = envelopeKeyFor(mk, &m, null, 4096, 2048, 0, false, false, 0, false);
    m.lookup_spec = true;
    const k_lookup8 = envelopeKeyFor(mk, &m, null, 4096, 2048, 0, false, false, 0, false);
    try t.expect(!std.mem.eql(u8, &k_plain, &k_lookup8));

    lookup_spec.resetForTestWith(.{ .width_cap = 4, .max_draft = 3 });
    const k_lookup4 = envelopeKeyFor(mk, &m, null, 4096, 2048, 0, false, false, 0, false);
    try t.expect(!std.mem.eql(u8, &k_lookup8, &k_lookup4));
}

test "dsv41_plan verifyMask: verifyMaskProbeWidths covers cliffs and envelopeKeyFor keys verifyMaskTau boolean" {
    const t = std.testing;
    var buf: [plan_host.cliffs.verify_buf_len + 2]usize = undefined;
    try t.expectEqualSlices(usize, &.{}, verifyMaskProbeWidths(1, 1, true, &buf));
    try t.expectEqualSlices(usize, &.{6}, verifyMaskProbeWidths(6, 6, true, &buf));
    try t.expectEqualSlices(usize, &.{ 8, 16 }, verifyMaskProbeWidths(16, 8, true, &buf));
    try t.expectEqualSlices(usize, &.{ 8, 16, 2, 6, 9 }, verifyMaskProbeWidths(16, 8, false, &buf));

    const prev_tau = cfg_mod.verifyMaskTauForTestPtr().*;
    defer cfg_mod.verifyMaskTauForTestPtr().* = prev_tau;

    var m: Model = .{
        .gpa = t.allocator,
        .s = .{},
        .cfg = try cfg_mod.parseText(cfg_mod.release_config),
        .act = .bfloat16,
        .qat_on = false,
        .embed = undefined,
        .head = undefined,
        .norm = undefined,
        .layers = &.{},
        .rope_plain = undefined,
        .rope_yarn = undefined,
    };
    const mk: manifest.Key = .{ .scope = "0123456789abcdef".*, .build = "fedcba9876543210".* };
    cfg_mod.verifyMaskTauForTestPtr().* = 0.0;
    const k_off = envelopeKeyFor(mk, &m, null, 4096, 2048, 0, false, false, 0, false);
    cfg_mod.verifyMaskTauForTestPtr().* = 0.12;
    const k_on1 = envelopeKeyFor(mk, &m, null, 4096, 2048, 0, false, false, 0, false);
    cfg_mod.verifyMaskTauForTestPtr().* = 0.25;
    const k_on2 = envelopeKeyFor(mk, &m, null, 4096, 2048, 0, false, false, 0, false);
    try t.expect(!std.mem.eql(u8, &k_off, &k_on1));
    try t.expectEqualSlices(u8, &k_on1, &k_on2);
}

test "dsv41_plan: non-NAX wide DSv4.1 default shared_smat threshold injects 3 and 4 cliff widths" {
    const t = std.testing;
    const prev_sm = exl3.policy.sharedSmatMinRowsOverridePtr().*;
    exl3.policy.sharedSmatMinRowsOverridePtr().* = null;
    defer exl3.policy.sharedSmatMinRowsOverridePtr().* = prev_sm;

    var m: Model = .{
        .gpa = t.allocator,
        .s = .{},
        .cfg = try cfg_mod.parseText(cfg_mod.release_config),
        .act = .bfloat16,
        .qat_on = false,
        .embed = undefined,
        .head = undefined,
        .norm = undefined,
        .layers = &.{},
        .rope_plain = undefined,
        .rope_yarn = undefined,
    };
    const ok_os: exl3.device.Os = .{ .major = 26, .minor = 4 };
    {
        const sc = exl3.device.withProfile(exl3.device.Profile.from("applegpu_g16s", ok_os, false));
        defer sc.end();
        m.dspark_exact = true;
        try t.expectEqual(exl3.policy.PROJECT_ROWS_MAX + 1, dsv41SharedSmatMinRows(&m));
        m.dspark_exact = false;
        const min_r = dsv41SharedSmatMinRows(&m);
        try t.expectEqual(exl3.policy.WIDE_NON_NAX_SHARED_SMAT_MIN_ROWS, min_r);
        var nbuf: [plan_host.cliffs.narrow_buf_len]usize = undefined;
        const widths = appendDsv41SmatCliff(&nbuf, plan_host.cliffs.narrowCliffWidths(16, &nbuf), 16, 1, min_r);
        try t.expectEqualSlices(usize, &.{ 1, 2, 8, 9, 16, 3, 4 }, widths);
        m.dspark_exact = true;
    }
    {
        const sc = exl3.device.withProfile(exl3.device.Profile.from("applegpu_g17s", ok_os, false));
        defer sc.end();
        try t.expectEqual(exl3.policy.PROJECT_ROWS_MAX + 1, dsv41SharedSmatMinRows(&m));
    }
    {
        const sc = exl3.device.withProfile(exl3.device.Profile.from("applegpu_g16g", ok_os, false));
        defer sc.end();
        try t.expectEqual(exl3.policy.PROJECT_ROWS_MAX + 1, dsv41SharedSmatMinRows(&m));
    }
}
