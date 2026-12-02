//! Step-5 as the scheduler sees it: joined plain and grouped speculative decode ticks up to
//! `step5_plan.joinedRows` via `group_sched.Runtime`, per-request seat lifecycle, SSD-first
//! write-through restore points, and D97 hosted narrow execution.
const std = @import("std");
const model = @import("../model.zig");
const mlx = @import("../mlx.zig");
const kv_quant = @import("../kv_quant.zig");
const step5_model = @import("step5_model.zig");
const step5_prefix = @import("step5_prefix.zig");
const step5_plan = @import("step5_plan.zig");
const step5_flags = @import("step5_flags.zig");
const step5_state = @import("step5_state.zig");
const step5_forward = @import("step5_forward.zig");
const step5_mtp = @import("step5_mtp.zig");
const step5_drafter = @import("step5_drafter.zig");
const Slot = @import("../scheduler.zig").Slot;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Trunk = @import("../trunk.zig").Trunk;
const ForwardCtx = @import("../model_handle.zig").ForwardCtx;
const sched = @import("../arch/sched.zig");
const arch_handle = @import("../arch/handle.zig");
const group_policy = @import("../group_spec_policy.zig");
const group_sched = @import("../group_sched.zig");
const Generator = @import("../generate.zig").Generator;

var groups_on_for_test: bool = true;

pub fn initRequest(allocator: std.mem.Allocator, config: *const model.ModelConfig) !?step5_model.Request {
    if (config.step5) |c| return step5_model.Request.initServed(allocator, c, @import("../bills_policy.zig").configuredKvQuantFor(config));
    return try step5_model.Request.init(allocator, 0);
}

fn slotRequest(slot: *Slot) ?*step5_model.Request {
    return if (slot.request) |*r| r.as(.step5) else null;
}

fn lendSlot(slot: *Slot) ?step5_model.Model.Lent {
    const xfm = arch_handle.trunk(slot.model.handle orelse return null);
    const m = xfm.arch_state.step5.model orelse return null;
    if (!m.serves_requests) return null;
    return m.lendFor(slotRequest(slot));
}

pub fn facts(config: *const model.ModelConfig) sched.Facts {
    _ = config;
    return .{ .always_write_through = true };
}

pub fn checkKvQuant(kv: kv_quant.KVQuantConfig) !void {
    if (step5_flags.storesKv(kv)) return;
    @import("../log.zig").err("step5_vl: KV at {s} {d} bits is not served: BF16, kv8, kv6, or kv4 affine\n", .{ @tagName(kv.scheme), kv.bits });
    return error.Step5KvWidthUnsupported;
}

pub fn writeThrough(
    hc: *@import("../prefix_cache.zig").HotPrefixCache,
    slot: *Slot,
    entry_id: *?u64,
    prompt: []const u32,
    media: @import("../prefix_cache.zig").MediaStamp,
    cps: []@import("../trunk.zig").SSMCheckpoint,
    prompt_end: bool,
    s: mlx.mlx_stream,
) bool {
    _ = entry_id;
    const m = arch_handle.trunk(slot.model.handle orelse return false).arch_state.step5.model orelse return false;
    const lent = lendSlot(slot);
    defer if (lent) |l| l.end();
    hc.commit_media_chain = slot.media_chain;
    step5_prefix.writeThrough(hc, m, &slot.cache, prompt, slot.has_tools, media, slot.restored_disk, cps, if (prompt_end) .prompt_end else .chunk, s);
    return true;
}

pub fn flushResident(entry: *@import("../model_registry.zig").LoadedModel, why: []const u8) void {
    const hc = if (entry.prefix_cache) |*p| p else return;
    const xfm = arch_handle.trunk(entry.handle orelse return);
    const m = xfm.arch_state.step5.model orelse return;
    if (m.serves_requests) return step5_prefix.flushSeats(hc, m, why);
    step5_prefix.flushLive(hc, m, why);
}

pub fn batches(config: *const model.ModelConfig) bool {
    return coolerRows(config).rows > 1;
}

pub fn allowsHostedNarrow(slot: *const Slot) bool {
    const h = slot.model.handle orelse return false;
    if (!arch_handle.onEngine(h, slot.model.config)) return true;
    const xfm = arch_handle.trunk(h);
    const m = xfm.arch_state.step5.model orelse return false;
    const p = m.plans orelse return false;
    if (p.host.narrow_arena == null) return false;
    if (!std.meta.eql(slot.cache.config, p.kv)) return false;
    if (slot.legacy_gen) |*g| {
        if (g.drafter_on) {
            if (p.drafter == null) return false;
            const verify_max: usize = @intCast(step5_forward.verify_rows_max);
            if (g.drafter_diag != .off) return false;
            if (g.drafter_copy_rows) |cr| if (cr > verify_max) return false;
        }
    }
    return true;
}

/// A joined tick's draws on the planned narrow sample arena: delegates to `arch/cooler.sampleJoinedRows`.
pub fn sampleJoinedRows(
    xfm: *Trunk,
    gens: []const *Generator,
    rows: []const mlx.mlx_array,
    params: []@import("../sampler.zig").SamplingParams,
    out: []i32,
) !bool {
    const m = xfm.arch_state.step5.model orelse return false;
    const p = m.plans orelse return false;
    const batch_cap: usize = if (p.sample.rows_max >= 2)
        @min(@as(usize, p.sample.rows_max), max_concurrent_slots)
    else if (m.logits_rows >= 2)
        @min(p.joined, max_concurrent_slots)
    else
        0;
    return @import("../arch/cooler.zig").sampleJoinedRows(xfm, &p.sample, batch_cap, gens, rows, params, out);
}

/// Maximum concurrent request slots (decoupled from the 32-row grouped MTP-3 verify ceiling).
pub const max_concurrent_slots: usize = step5_forward.max_joined_slots;

pub fn coolerRows(config: *const model.ModelConfig) sched.CoolerRows {
    const c = config.step5;
    const exclusive_why = "its routed experts stream from SSD with fewer than 2 * top_k cached slots per layer, or its decode runs off Sushi Cooler";
    return sched.joinedCoolerRows(.{
        .expert_resident = config.expert_resident,
        .experts = if (c) |s| s.moe_num_experts else 0,
        .top_k = if (c) |s| s.moe_top_k else 0,
        .cache_slots = config.expert_cache_slots,
        .on_engine = @import("../cooler_side.zig").onEngine(config),
        .resident_note = "each row its own request's exact step; a next turn restores from the SSD tier",
        .streamed_note = "streamed expert cache holds >= 2 * top_k slots/layer; joined rows amortize dense trunk and coalesce SSD fills",
        .streamed_why = exclusive_why,
        .mlx_why = exclusive_why,
    });
}

pub fn rowCap(config: *const model.ModelConfig) ?usize {
    return group_sched.rowCapFrom(@min(coolerRows(config).rows, max_concurrent_slots));
}

pub fn padsBatch(config: *const model.ModelConfig) bool {
    _ = config;
    return false;
}

pub const joined_rows_min: usize = 2;

pub fn tickClass(slot: *const Slot) sched.TickClass {
    return group_sched.drafterTickClass(slot, modelBatches);
}

pub fn modelBatches(xfm: *const Trunk) bool {
    const m = xfm.arch_state.step5.model orelse return false;
    return m.serves_requests;
}

pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    const m = xfm.arch_state.step5.model orelse return true;
    if (!m.serves_requests) return true;
    const r = step5_state.requestOf(ctx) orelse return false;
    return r.pos > 0;
}

pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?sched.BatchArm {
    for (ctxs) |ctx| if (!readyToBatch(xfm, ctx)) return null;
    return .{ .moe_positions = false, .advances_offset = true };
}

const max_rows: usize = group_policy.max_rows;

/// Provisional grouped-decode cost priors (shared starting defaults, not yet calibrated on a full-scale
/// Step-5 STQ pack; adapted online per model via `GroupSchedState`).
const cost_policy: group_policy.CostPolicy = .{
    .resident = .{ .base_ms = 14.0, .row_ms = 2.8, .draft_ms = 4.5 },
    .streamed = .{ .base_ms = 35.0, .row_ms = 14.0, .draft_ms = 5.0 },
    .plain_row_drift = 0.02,
    .require_measured_plain = true,
    .guard_sparse_verify = true,
    .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
};

fn groupBudget(drafts: usize, cap: usize, slots: usize) usize {
    return step5_forward.groupRows(drafts, cap, slots);
}

fn joinedCap(xfm: *const Trunk, m: *const step5_model.Model) usize {
    if (m.plans) |p| return p.joined;
    const cfg_cap = coolerRows(&xfm.config).rows;
    if (cfg_cap > 1) return cfg_cap;
    return @intCast(step5_forward.joinedRowsMax());
}

fn draftBlockLenOf(m: *const step5_model.Model) usize {
    if (m.mtp_layers > 0) return m.mtp_layers;
    return @min(@as(usize, m.config.num_nextn_predict_layers), step5_mtp.max_layers);
}

fn slotMaxDrafts(gen: *const Generator, block_drafts: usize, cap: usize, n: usize) usize {
    const verify_drafts_max: usize = @as(usize, @intCast(step5_forward.verify_rows_max)) - 1;
    const rem = gen.max_tokens -| gen.completion_tokens;
    var max_d: usize = @min(@min(block_drafts, verify_drafts_max), @min(cap -| n, rem -| 1));
    switch (gen.drafter_diag) {
        .rows => |r| max_d = @min(max_d, r -| 1),
        .off, .log => {
            max_d = @min(max_d, gen.drafter_policy.range.max_rows -| 1);
            if (gen.drafter_policy.draftLimit()) |lim| max_d = @min(max_d, lim);
        },
        .sweep => {},
    }
    return max_d;
}

fn groupDraftPlanWidth(block_drafts: usize, cap: usize, nd: usize, max_needed_d: usize) usize {
    const plan_w: usize = if (nd >= 2) step5_plan.groupDraftWidth(block_drafts, cap, nd) else block_drafts;
    return @min(plan_w, max_needed_d);
}

fn expectedTemplateRate(
    n: usize,
    tpl: []const u16,
    perm: []const usize,
    probs: []const []const f32,
    base_ms: f64,
    row_ms: f64,
) f64 {
    if (!std.math.isFinite(base_ms) or !std.math.isFinite(row_ms) or row_ms < 0) return 0.0;
    var total_rows: usize = 0;
    var exp_tok: f64 = 0;
    for (0..n) |k| {
        const w: usize = tpl[k];
        total_rows += w;
        exp_tok += 1.0;
        const orig = perm[k];
        var surv: f64 = 1.0;
        for (0..w -| 1) |j| {
            const pj: f64 = if (j < probs[orig].len) group_policy.unitProb(@floatCast(probs[orig][j])) else 0.0;
            surv *= pj;
            exp_tok += surv;
        }
    }
    const exp_ms = base_ms + row_ms * @as(f64, @floatFromInt(total_rows -| n));
    return exp_tok / @max(exp_ms, 1e-3);
}

fn pickPlannedTemplate(
    n: usize,
    templates: []const [max_rows]u16,
    allowed: []const bool,
    perm: []const usize,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    base_ms: f64,
    row_ms: f64,
    allow_plain: bool,
) ?usize {
    if (n == 0 or n > max_rows or !std.math.isFinite(base_ms) or !std.math.isFinite(row_ms) or row_ms < 0) return null;
    const plain_rate = @as(f64, @floatFromInt(n)) / @max(base_ms, 1e-3);
    const min_rate = if (allow_plain) plain_rate * 1.01 else 0.0;
    var best: ?usize = null;
    var best_rate: f64 = min_rate;
    for ([_]bool{ true, false }) |enforce_min| {
        for (templates, 0..) |tpl, ti| {
            if (!allowed[ti]) continue;
            var fits = true;
            for (0..n) |k| {
                const orig = perm[k];
                const w: usize = tpl[k];
                if (w == 0 or w > max_rows_slot[orig]) {
                    fits = false;
                    break;
                }
                if (enforce_min and w < min_rows[orig]) {
                    fits = false;
                    break;
                }
            }
            if (!fits) continue;
            const rate = expectedTemplateRate(n, tpl[0..n], perm, probs, base_ms, row_ms);
            if (rate > best_rate) {
                best_rate = rate;
                best = ti;
            }
        }
        if (best != null or !enforce_min) break;
    }
    return best;
}

fn dropVerify(xfm: *Trunk, ctx: *ForwardCtx, reset: bool) void {
    const m = xfm.arch_state.step5.model orelse return;
    const r = step5_state.requestOf(ctx) orelse return;
    const lent = m.lend(r);
    defer lent.end();
    step5_state.dropVerifyReq(m, r, reset);
    if (reset) ctx.cache.step = 0;
}

fn rowsIntoRequests(allocator: std.mem.Allocator, joined: mlx.mlx_array, segs: []const step5_model.Model.Seg, block_rows: c_int, s: mlx.mlx_stream) ![]mlx.mlx_array {
    const out = try allocator.alloc(mlx.mlx_array, segs.len);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |o| _ = mlx.mlx_array_free(o);
        allocator.free(out);
    }
    for (segs, 0..) |sg, i| {
        out[i] = try step5_model.writeGroupBlock(sg.request, joined, @intCast(i), @intCast(i + 1), block_rows, s);
        made = i + 1;
    }
    return out;
}

const step5_cost_policy = cost_policy;
const step5_joined_rows_min = joined_rows_min;

const GroupTraits = struct {
    pub const Model = *step5_model.Model;
    pub const Request = *step5_model.Request;
    pub const Rounds = step5_drafter.rounds;
    pub const cost_policy = step5_cost_policy;
    pub const joined_rows_min: usize = step5_joined_rows_min;
    pub const deferred_tick_obs: bool = true;
    pub const uniform_widths_in_test: bool = true;
    pub const NoModelErr = error.Step5ModelMissing;
    pub const NoRequestErr = error.Step5NoRequest;
    pub const NoGeneratorErr = error.Step5NoGenerator;
    pub const RowsWidthErr = error.Step5RowsWidth;

    pub const DraftScope = struct {
        blocks: [max_rows]step5_mtp.Draft = undefined,
        slot_max_d: [max_rows]usize = @splat(0),
        slot_draft_idx: [max_rows]?usize = @splat(null),
        n_drafting: usize = 0,
        draft_ns: u64 = 0,

        pub fn deinit(self: *DraftScope) void {
            for (self.blocks[0..self.n_drafting]) |*b| b.deinit();
            self.n_drafting = 0;
        }

        pub fn idsFor(self: *const DraftScope, d: usize) []const u32 {
            return self.blocks[d].ids;
        }

        pub fn confFor(self: *const DraftScope, d: usize) []const f32 {
            return self.blocks[d].conf;
        }
    };

    pub fn modelOf(xfm: *const Trunk) ?Model {
        return xfm.arch_state.step5.model;
    }

    pub fn groupSched(xfm: *Trunk) *group_policy.GroupSchedState {
        return &xfm.arch_state.step5.group_sched;
    }

    pub fn requestOf(ctx: *const ForwardCtx) ?Request {
        return step5_state.requestOf(ctx);
    }

    pub fn hasDrafter(xfm: *const Trunk) bool {
        return xfm.arch_state.step5.drafter != null;
    }

    pub fn groupsAllowed(xfm: *const Trunk) bool {
        return hasDrafter(xfm) and (!@import("builtin").is_test or groups_on_for_test);
    }

    pub fn joinedCap(xfm: *const Trunk, m: Model) usize {
        return @import("step5_sched.zig").joinedCap(xfm, m);
    }

    pub fn plainRowsCap(_: Model) usize {
        return step5_forward.max_joined_slots;
    }

    pub fn draftBlockLen(m: Model) usize {
        return draftBlockLenOf(m);
    }

    pub fn groupFitsCap(m: Model, cap: usize, n: usize) bool {
        return n <= step5_forward.max_joined_slots and groupBudget(draftBlockLenOf(m), cap, n) >= 2;
    }

    pub fn groupEligible(gen: *const Generator) bool {
        return step5_drafter.groupEligible(gen);
    }

    pub fn slotReadyToDraft(m: Model, gen: *const Generator, _: *const ForwardCtx, req: Request) bool {
        return m.keep_hidden and group_sched.slotWantsGroupDraft(gen, groupEligible(gen)) and m.hasHandover(req);
    }

    pub fn lmHeadNaxEligible(m: Model) bool {
        return m.lm_head.stq != null;
    }

    pub fn hasOpenVerify(req: Request) bool {
        return req.verify != null;
    }

    pub fn requestPos(req: Request) ?usize {
        return req.pos;
    }

    pub fn samplePlanned(m: Model, _: *const DraftScope) bool {
        return if (m.plans) |p| p.sample.planned else false;
    }

    pub fn verdictStream(_: *Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
        return s;
    }

    pub fn resetRequest(m: Model, req: Request) void {
        const lent = m.lend(req);
        defer lent.end();
        m.reset();
    }

    pub fn dropGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, rollback_reset: bool) void {
        dropVerify(xfm, ctx, rollback_reset);
    }

    pub fn onPlainForwardEnter(_: *group_policy.GroupSchedState, _: usize) void {
        if (@import("builtin").is_test) step5_state.joined_ticks_for_test += 1;
    }

    pub fn forwardPlain(
        allocator: std.mem.Allocator,
        xfm: *Trunk,
        m: Model,
        next_tokens: []const u32,
        reqs: []const Request,
        nax_ok: bool,
        _: ?*@import("../io_util.zig").Stopwatch,
        forwarded: *bool,
    ) !group_sched.PlainForwardRaw {
        const n = reqs.len;
        var segs: [max_rows]step5_model.Model.Seg = undefined;
        for (reqs, next_tokens, 0..) |req, t, i| {
            segs[i] = .{ .request = req, .id = t };
        }
        if (m.plans != null) {
            const GemmScope = @import("sushi_exl3").linear.GemmScope;
            var narrow = try step5_plan.beginJoined(m, segs[0..n]);
            defer narrow.deinit();
            const out = blk: {
                const scope = try GemmScope.begin();
                defer scope.end();
                if (xfm.expert_stream) |engine| engine.beginForward();
                forwarded.* = true;
                const joined = blk_j: {
                    const push_nax = if (nax_ok) m.pushRowsLmHeadNax(true) else null;
                    defer if (push_nax) |p| p.end();
                    defer if (xfm.expert_stream) |engine| engine.finishForward(n);
                    break :blk_j try m.extendRows(segs[0..n]);
                };
                defer _ = mlx.mlx_array_free(joined);
                break :blk try rowsIntoRequests(allocator, joined, segs[0..n], m.requestLogitsRows(), xfm.s);
            };
            errdefer {
                for (out) |a| _ = mlx.mlx_array_free(a);
                allocator.free(out);
            }
            try step5_plan.endJoined(&narrow, segs[0..n]);
            return .{ .out = out };
        }
        if (xfm.expert_stream) |engine| engine.beginForward();
        defer if (xfm.expert_stream) |engine| engine.finishForward(n);
        forwarded.* = true;
        const joined = blk_j: {
            const push_nax = if (nax_ok) m.pushRowsLmHeadNax(true) else null;
            defer if (push_nax) |p| p.end();
            break :blk_j try m.extendRows(segs[0..n]);
        };
        defer _ = mlx.mlx_array_free(joined);
        const out = try group_sched.rowsOf(allocator, joined, n, xfm.s);
        return .{ .out = out };
    }

    pub fn draftGroup(
        sch: *Scheduler,
        xfm: *Trunk,
        m: Model,
        _: *group_policy.GroupSchedState,
        batch: []const *Slot,
        ctxs: []const *ForwardCtx,
        _: []const Request,
        wants_draft: []const bool,
        cap: usize,
        scope: *DraftScope,
    ) !?group_policy.PlainReason {
        const block_drafts = draftBlockLenOf(m);
        if (block_drafts == 0) return .ineligible;
        const n = batch.len;
        var draft_ctxs: [max_rows]*ForwardCtx = undefined;
        var draft_t1s: [max_rows]u32 = undefined;
        var max_needed_d: usize = 0;
        var nd: usize = 0;
        for (batch, ctxs, 0..) |slot, ctx, i| {
            if (!wants_draft[i]) continue;
            const gen = &slot.legacy_gen.?;
            const max_d = slotMaxDrafts(gen, block_drafts, cap, n);
            if (max_d == 0) continue;
            scope.slot_draft_idx[i] = nd;
            scope.slot_max_d[i] = max_d;
            draft_ctxs[nd] = ctx;
            draft_t1s[nd] = gen.next_token_id;
            max_needed_d = @max(max_needed_d, max_d);
            nd += 1;
        }
        if (nd == 0 or max_needed_d == 0) return .ineligible;

        const draft_w: usize = groupDraftPlanWidth(block_drafts, cap, nd, max_needed_d);
        if (draft_w == 0) return .cap;

        var draft_timer = @import("../io_util.zig").Stopwatch.init(sch.io);
        try step5_drafter.draftBatch(xfm, draft_ctxs[0..nd], draft_t1s[0..nd], draft_w, scope.blocks[0..nd]);
        scope.n_drafting = nd;
        scope.draft_ns = draft_timer.read();
        return null;
    }

    pub fn fillSlotBounds(
        m: Model,
        gs: *const group_policy.GroupSchedState,
        batch: []const *Slot,
        scope: *const DraftScope,
        cap: usize,
        n: usize,
        min_rows_slot: []usize,
        max_rows_slot: []usize,
        prob_buf: *[max_rows][max_rows]f32,
        prob_slices: [][]const f32,
        desired_rows: []usize,
    ) void {
        const block_drafts = draftBlockLenOf(m);
        const budget = groupBudget(block_drafts, cap, n);
        const use_narrow = m.plans != null;
        var narrow_templates: [step5_plan.max_group_templates][max_rows]u16 = undefined;
        const n_narrow_tpl: usize = if (use_narrow) step5_plan.groupWidthTemplates(block_drafts, cap, n, &narrow_templates) else 0;
        const cap_w: usize = if (use_narrow and n_narrow_tpl > 0) blk: {
            var hi: usize = budget;
            for (narrow_templates[0..n_narrow_tpl]) |tpl| hi = @max(hi, tpl[0]);
            break :blk hi;
        } else budget;
        for (batch, 0..) |slot, i| {
            const di = scope.slot_draft_idx[i] orelse continue;
            const gen = &slot.legacy_gen.?;
            const ids = scope.idsFor(di);
            const conf = scope.confFor(di);
            if (comptime @import("builtin").is_test) {
                const w = @min(ids.len, @min(budget, scope.slot_max_d[i] + 1));
                min_rows_slot[i] = w;
                max_rows_slot[i] = w;
                desired_rows[i] = w;
            } else {
                const cut = Rounds.roundRows(gen, ids, @min(ids.len, (cap -| n) + 1));
                var max_w = switch (gen.drafter_diag) {
                    .rows => |r| @min(cut, @max(@as(usize, 1), r)),
                    .off, .log => @min(cut, @max(@as(usize, 1), gen.drafter_policy.range.max_rows)),
                    .sweep => cut,
                };
                max_w = @min(max_w, scope.slot_max_d[i] + 1);
                if (use_narrow) max_w = @min(max_w, cap_w);
                max_rows_slot[i] = @max(@as(usize, 1), max_w);
                min_rows_slot[i] = group_sched.minRowsForDiag(gen, max_rows_slot[i], budget);
                const n_conf = @min(max_rows_slot[i] -| 1, conf.len);
                for (0..n_conf) |j| {
                    prob_buf[i][j] = gs.calib.probability(group_policy.unitProbF32(conf[j]));
                }
                prob_slices[i] = prob_buf[i][0..n_conf];
            }
        }
    }

    pub fn finalizeWidths(
        m: Model,
        gs: *const group_policy.GroupSchedState,
        n: usize,
        cap: usize,
        any_forced: bool,
        min_rows_slot: []const usize,
        max_rows_slot: []const usize,
        prob_slices: []const []const f32,
        desired_rows: []const usize,
        perm: []usize,
        final_rows: []usize,
    ) group_sched.FinalizeWidthsDecision {
        var i_sort: usize = 1;
        while (i_sort < n) : (i_sort += 1) {
            const key = perm[i_sort];
            const key_w = desired_rows[key];
            const key_p: f32 = if (prob_slices[key].len > 0) prob_slices[key][0] else 0.0;
            var j_sort = i_sort;
            while (j_sort > 0) : (j_sort -= 1) {
                const prev = perm[j_sort - 1];
                const prev_w = desired_rows[prev];
                const prev_p: f32 = if (prob_slices[prev].len > 0) prob_slices[prev][0] else 0.0;
                if (prev_w > key_w or (prev_w == key_w and prev_p >= key_p)) break;
                perm[j_sort] = prev;
            }
            perm[j_sort] = key;
        }

        var sorted_w: [max_rows]u16 = undefined;
        for (0..n) |k| sorted_w[k] = @intCast(desired_rows[perm[k]]);
        if (sorted_w[0] < 2) {
            return .{ .plain_fallback = .{
                .allow_plain = !@import("builtin").is_test and !any_forced,
                .template_cap_blocked = false,
            } };
        }

        if (m.plans != null) {
            var narrow_templates: [step5_plan.max_group_templates][max_rows]u16 = undefined;
            const n_narrow_tpl = step5_plan.groupWidthTemplates(draftBlockLenOf(m), cap, n, &narrow_templates);
            var allowed: [step5_plan.max_group_templates]bool = @splat(true);
            const base_ms = gs.cost.plainAt(n);
            const allow_plain = !@import("builtin").is_test and !any_forced;
            if (pickPlannedTemplate(
                n,
                narrow_templates[0..n_narrow_tpl],
                allowed[0..n_narrow_tpl],
                perm[0..n],
                min_rows_slot,
                max_rows_slot,
                prob_slices,
                base_ms,
                gs.cost.row_ms,
                allow_plain,
            )) |best_ti| {
                for (0..n) |k| final_rows[perm[k]] = narrow_templates[best_ti][k];
            } else {
                const no_template_fit = !allow_plain or pickPlannedTemplate(
                    n,
                    narrow_templates[0..n_narrow_tpl],
                    allowed[0..n_narrow_tpl],
                    perm[0..n],
                    min_rows_slot,
                    max_rows_slot,
                    prob_slices,
                    base_ms,
                    gs.cost.row_ms,
                    false,
                ) == null;
                return .{ .plain_fallback = .{
                    .allow_plain = allow_plain,
                    .template_cap_blocked = no_template_fit,
                } };
            }
        }
        return .proceed;
    }

    pub fn beginGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, ids: []const u32) !void {
        return step5_drafter.beginGroupVerify(xfm, ctx, ids);
    }

    pub fn onVerifyForwardEnter(
        gs: *group_policy.GroupSchedState,
        n: usize,
        _: usize,
        _: usize,
        perm: []const usize,
        final_rows: []const usize,
    ) void {
        if (@import("builtin").is_test) {
            step5_state.joined_ticks_for_test += 1;
            step5_state.group_ticks_for_test += 1;
        }
        if (!@import("builtin").is_test and !gs.group_logged) {
            gs.group_logged = true;
            var widths: [max_rows]u16 = undefined;
            for (0..n) |k| widths[k] = @intCast(final_rows[perm[k]]);
            @import("../log.zig").info("[step5-groups] grouped MTP-3 engaged: {d} slots (widths {any})\n", .{ n, widths[0..n] });
        }
    }

    pub fn forwardVerify(
        xfm: *Trunk,
        m: Model,
        reqs: []const Request,
        perm: []const usize,
        seg_ids: []const []const u32,
        total_rows: usize,
        nax_ok: bool,
        _: *const DraftScope,
        rollback_reset: *bool,
        views_out: []mlx.mlx_array,
    ) !mlx.mlx_array {
        const GemmScope = @import("sushi_exl3").linear.GemmScope;
        const n = reqs.len;
        const use_narrow = m.plans != null;
        var groups: [max_rows]step5_model.Model.Group = undefined;
        for (0..n) |k| {
            const orig = perm[k];
            groups[k] = .{ .request = reqs[orig], .ids = seg_ids[orig] };
        }
        var narrow: step5_plan.ArenaHost.NarrowGuard = if (use_narrow) try step5_plan.beginJoinedGroups(m, groups[0..n]) else .{};
        defer narrow.deinit();
        {
            const scope = try GemmScope.begin();
            defer scope.end();
            if (xfm.expert_stream) |engine| engine.beginForward();
            rollback_reset.* = true;
            const joined = blk: {
                const push_nax = if (nax_ok) m.pushRowsLmHeadNax(true) else null;
                defer if (push_nax) |p| p.end();
                defer if (xfm.expert_stream) |engine| engine.finishForward(total_rows);
                break :blk try m.extendGroups(groups[0..n]);
            };
            defer _ = mlx.mlx_array_free(joined);
            var start: usize = 0;
            for (groups[0..n], 0..) |g, k| {
                const orig = perm[k];
                const w_k = g.ids.len;
                const cap_rows = @max(m.requestLogitsRows(), @as(c_int, @intCast(w_k)));
                views_out[orig] = try step5_model.writeGroupBlock(g.request, joined, @intCast(start), @intCast(start + w_k), cap_rows, xfm.s);
                start += w_k;
            }
        }
        if (use_narrow) try step5_plan.endJoinedGroups(&narrow, groups[0..n]);
        return mlx.mlx_array_new();
    }

    pub fn finishGroupVerify(
        xfm: *Trunk,
        verify_ctxs: []const *ForwardCtx,
        _: []const Request,
        verify_slot_idx: []const usize,
        accepteds: []const usize,
        _: *const DraftScope,
        opened_ctxs: []?*ForwardCtx,
    ) !void {
        for (0..verify_ctxs.len) |vi| {
            try step5_drafter.finishGroupVerify(xfm, verify_ctxs[vi], accepteds[vi]);
            opened_ctxs[verify_slot_idx[vi]] = null;
        }
    }

    pub fn afterPublishVerifySlot(
        gs: *group_policy.GroupSchedState,
        _: *Slot,
        _: *Generator,
        _: []const u32,
        conf_slice: []const f32,
        _: []const u32,
        verdict: Rounds.Verdict,
    ) void {
        if (comptime !@import("builtin").is_test) if (conf_slice.len > 0) {
            gs.calib.observeRound(conf_slice, @intCast(conf_slice.len), @intCast(verdict.accepted));
        };
    }
};

const group_rt = group_sched.Runtime(GroupTraits);

pub fn evalGroupVerdicts(
    xfm: *Trunk,
    batch: []const *Slot,
    verify_slot_idx: []const usize,
    verify_logits: []const mlx.mlx_array,
    verify_ids: []const []const u32,
    planned: bool,
    verdicts_out: []step5_drafter.rounds.Verdict,
) !void {
    return group_rt.evalGroupVerdicts(xfm, batch, verify_slot_idx, verify_logits, verify_ids, planned, verdicts_out, null);
}

pub fn observeBatchedTick(xfm: *Trunk, tick_ns: u64) void {
    group_rt.observeBatchedTick(xfm, tick_ns);
}

pub fn batchedForward(
    sch: *Scheduler,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: *[]*Slot,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    rope_offsets: []const u32,
    arm: sched.BatchArm,
    hidden_rows: ?*?[]mlx.mlx_array,
) ![]mlx.mlx_array {
    return group_rt.batchedForward(sch, allocator, xfm, batch, next_tokens, ctxs, rope_offsets, arm, hidden_rows);
}

pub fn cancelledNeedsCheckpoints() bool {
    return true;
}

pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?sched.RestoreTarget {
    const m = xfm.arch_state.step5.model orelse return null;
    if (m.serves_requests) {
        std.debug.assert(m.bound == null);
        if (slotRequest(slot)) |r| if (slot.model.prefix_cache) |*hc| {
            const rule: @import("../prefix_cache.zig").MediaRule = .{ .vision_key = slot.vision_key, .media_start = slot.media_start, .chain = slot.media_chain };
            step5_prefix.seatRequest(hc, m, r, slot.cache.config, slot.full_prompt, slot.has_tools, rule.limits(), slot.request_id);
        };
        _ = m.lendFor(slotRequest(slot));
    }
    {
        const r = m.req();
        if (r.pos == 0 and !std.meta.eql(r.kv, slot.cache.config)) {
            r.kv = slot.cache.config;
            r.reset();
        }
        const had = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had);
        reserveSlot(m, slot, xfm) catch |e|
            @import("../log.zig").warn("[step5-prefix] the request's state was not reserved before its lookup ({t}): its restore reserves it req={d}\n", .{ e, slot.request_id });
    }
    return .{ .rec = @import("../arch/prefix.zig").recurrent("step5", m), .log_tag = "[step5-prefix]" };
}

fn reserveSlot(m: *step5_model.Model, slot: *Slot, xfm: *Trunk) !void {
    try step5_prefix.reserveRequest(m, slot.full_prompt.len, slot.max_tokens, group_sched.slotPastEnd(slot, xfm));
}

pub fn restorePause(slot: *Slot, xfm: *Trunk) void {
    const m = xfm.arch_state.step5.model orelse return;
    if (!m.serves_requests) return;
    std.debug.assert(m.bound == slotRequest(slot));
    m.unbind(null);
}

pub fn restoreResume(slot: *Slot, xfm: *Trunk) void {
    const m = xfm.arch_state.step5.model orelse return;
    if (!m.serves_requests) return;
    std.debug.assert(m.bound == null);
    _ = m.lendFor(slotRequest(slot));
}

const RestoreHooks = struct {
    pub const log_tag = "[step5-prefix]";
    pub fn modelOf(xfm: *Trunk) ?*step5_model.Model {
        return xfm.arch_state.step5.model;
    }
    pub fn servesMulti(m: *step5_model.Model) bool {
        return m.serves_requests;
    }
    pub fn onEngine(_: *step5_model.Model) bool {
        return true;
    }
    pub fn assertBound(m: *step5_model.Model, slot: *Slot) void {
        std.debug.assert(m.bound == slotRequest(slot));
    }
    pub fn clearLiveAndReset(slot: *Slot, m: *step5_model.Model) void {
        if (slot.model.prefix_cache) |*hc| if (step5_prefix.liveFor(hc, m)) |live| live.clear(m);
        m.reset();
    }
    pub fn reserveSlot(m: *step5_model.Model, slot: *Slot, xfm: *Trunk) !void {
        return step5_prefix.reserveRequest(m, slot.full_prompt.len, slot.max_tokens, group_sched.slotPastEnd(slot, xfm));
    }
    pub fn heldBytes(m: *step5_model.Model) u64 {
        return if (m.liveReqConst() catch null) |r| step5_prefix.requestHeldBytes(r) else 0;
    }
    pub fn storesExceed(m: *step5_model.Model, end: usize) bool {
        return m.storesExceed(end);
    }
    pub fn unbind(m: *step5_model.Model) void {
        m.unbind(null);
    }
};

pub fn restoreEnd(slot: *Slot, xfm: *Trunk) void {
    group_sched.restoreEnd(RestoreHooks, slot, xfm);
}

pub fn parkedBesideLive(entry: *@import("../model_registry.zig").LoadedModel) u64 {
    const xfm = arch_handle.trunk(entry.handle orelse return 0);
    const m = xfm.arch_state.step5.model orelse return 0;
    return if (m.serves_requests) step5_prefix.parkedBytes(m, null) else 0;
}

pub fn parkState(slot: *Slot) void {
    const xfm = arch_handle.trunk(slot.model.handle orelse return);
    const m = xfm.arch_state.step5.model orelse return;
    const r = slotRequest(slot) orelse return;
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    const seat_idx = r.seat orelse {
        if (!m.serves_requests) return;
        const had_bytes = step5_prefix.requestHeldBytes(r) > 0;
        r.reset();
        if (had_bytes or mlx.engine.poolFree() > 0) group_sched.syncAndTrim();
        return;
    };
    const hc = if (slot.model.prefix_cache) |*p| p else {
        const had_bytes = step5_prefix.requestHeldBytes(r) > 0;
        r.reset();
        m.parkSeat(r);
        if (had_bytes or mlx.engine.poolFree() > 0) group_sched.syncAndTrim();
        return;
    };
    const live = &hc.arch.step5.recs[seat_idx];
    const reusable = blk: {
        if (slot.error_code != null or r.verify != null or r.marked) break :blk false;
        if (r.pos == 0 or live.tokens.items.len == 0 or live.epoch != r.epoch) break :blk false;
        if (live.version == r.version and r.pos <= live.tokens.items.len) break :blk true;
        const bound = @min(live.tokens.items.len, r.pos);
        for (live.points.items) |*p| if (p.pos <= bound and r.holdsPoint(p)) break :blk true;
        break :blk false;
    };
    if (!reusable) {
        const had_bytes = step5_prefix.requestHeldBytes(r) > 0;
        {
            const lent = m.lend(r);
            defer lent.end();
            live.clear(m);
            m.reset();
        }
        if (had_bytes or mlx.engine.poolFree() > 0) group_sched.syncAndTrim();
    }
    m.parkSeat(r);
    const had_logits = r.logits_fixed[0] != null or r.logits_fixed[1] != null;
    if (had_logits) r.freeLogits();
    if (had_logits or mlx.engine.poolFree() > 0) group_sched.syncAndTrim();
    if (hc.seats_ram_enabled and hc.seat_ram_cap > 0) {
        const parked = step5_prefix.parkedBytes(m, hc);
        if (parked > hc.seat_ram_cap) {
            const rule = @import("../prefix_cache.zig").MediaRule{
                .vision_key = slot.vision_key,
                .media_start = slot.media_start,
                .chain = slot.media_chain,
            };
            const live_tokens = hc.arch.step5.recs[seat_idx].tokens.items;
            if (step5_prefix.releaseSeats(hc, m, parked - hc.seat_ram_cap, live_tokens, slot.has_tools, rule.limits(), slot.cache.config) > 0) {
                group_sched.syncAndTrim();
                @import("../static_bill.zig").syncParked(slot.model);
            }
        }
    }
}

pub fn publishLive(sch: *Scheduler, slot: *Slot, hc: *@import("../prefix_cache.zig").HotPrefixCache, tokens: []const u32) void {
    const xfm = arch_handle.trunk(slot.model.handle orelse return);
    const m = xfm.arch_state.step5.model orelse return;
    const media = @import("../prefix_cache.zig").MediaStamp.of(slot.vision_key, slot.media_start);
    const lent = lendSlot(slot);
    defer if (lent) |l| l.end();
    hc.commit_media_chain = slot.media_chain;
    const live = step5_prefix.liveFor(hc, m) orelse return step5_prefix.writeEndPoint(hc, m, &slot.cache, tokens, slot.has_tools, media, slot.restored_disk);
    step5_prefix.publishLive(hc, m, tokens, slot.has_tools, media);
    if (hc.disk != null and live.unflushed(if (hc.disk) |*d| d else null)) sch.live_unflushed.store(true, .release);
}

fn entryLedger(entry: *const @import("../model_registry.zig").LoadedModel, xfm: *const Trunk) ?*const @import("../ledger.zig").Ledger {
    if (entry.config) |c| if (c.static_ledger) |l| return l;
    return xfm.config.static_ledger;
}

pub fn modelStateBytes(slot: *const Slot) u64 {
    const xfm = arch_handle.trunk(slot.model.handle orelse return 0);
    const m = xfm.arch_state.step5.model orelse return 0;
    if (m.serves_requests) return 0;
    return step5_prefix.heldBytes(m, if (slot.model.prefix_cache) |*hc| hc else null);
}

pub fn releaseParked(entry: *@import("../model_registry.zig").LoadedModel, ask: sched.ParkedAsk) void {
    const xfm = arch_handle.trunk(entry.handle orelse return);
    const m = xfm.arch_state.step5.model orelse return;
    if (m.serves_requests) {
        const hc = if (entry.prefix_cache) |*p| p else return;
        if (step5_prefix.releaseSeats(hc, m, ask.bytes, ask.prompt, ask.has_tools, ask.media_limits, ask.kv) > 0) group_sched.syncAndTrim();
        return;
    }
    if (entryLedger(entry, xfm)) |l| if (l.of(.state) > 0) return;
    if (entry.prefix_cache) |*hc| step5_prefix.releaseLive(hc, m, "admission");
    m.reset();
    group_sched.syncAndTrim();
}

pub fn parkedStateBytes(entry: *@import("../model_registry.zig").LoadedModel) u64 {
    const xfm = arch_handle.trunk(entry.handle orelse return 0);
    const m = xfm.arch_state.step5.model orelse return 0;
    if (!m.serves_requests) {
        if (entryLedger(entry, xfm)) |l| if (l.of(.state) > 0) return 0;
    }
    return step5_prefix.parkedBytes(m, if (entry.prefix_cache) |*hc| hc else null);
}

test "step5 rows: resident Cooler joins up to joinedRowsMax, streamed joins when slots >= 2 * top_k" {
    const want: usize = @intCast(step5_forward.joinedRowsMax());
    var config = model.ModelConfig{ .model_type = "step5_vl" };
    config.expert_resident = true;
    config.cooler.for_test = true;
    const resident = coolerRows(&config);
    try std.testing.expectEqual(want, resident.rows);
    try std.testing.expect(resident.note != null);
    try std.testing.expect(batches(&config));
    try std.testing.expectEqual(@as(?usize, @min(want, max_concurrent_slots)), rowCap(&config));
    try std.testing.expect(!padsBatch(&config));

    config.expert_resident = false;
    config.step5 = try @import("step5_config.zig").parseText(@import("step5_fixtures.zig").config);
    config.expert_cache_slots = 15;
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&config).rows);
    try std.testing.expect(!batches(&config));
    config.expert_cache_slots = 64;
    try std.testing.expectEqual(@min(want, @as(usize, 8)), coolerRows(&config).rows);
    try std.testing.expect(batches(&config));
    config.expert_cache_slots = 128;
    try std.testing.expectEqual(@min(want, @as(usize, 16)), coolerRows(&config).rows);
    config.expert_cache_slots = 256;
    try std.testing.expectEqual(want, coolerRows(&config).rows);

    // On M5 NAX, Step-5 joins up to 32 total rows (c = 8 x 4 or 16 x 2 MTP-3) while capping concurrent slots at 16.
    {
        const scope = @import("sushi_exl3").device.forceMatrix(true);
        defer scope.end();
        var na_cfg = model.ModelConfig{ .model_type = "step5_vl", .expert_resident = true, .cooler = .{ .for_test = true } };
        try std.testing.expectEqual(@as(usize, 32), sched.hwJoinedRowsMax());
        try std.testing.expectEqual(@as(usize, 32), coolerRows(&na_cfg).rows);
        try std.testing.expectEqual(@as(?usize, max_concurrent_slots), rowCap(&na_cfg));
        try std.testing.expectEqual(@as(usize, 16), max_concurrent_slots);
        try std.testing.expectEqual(@as(c_int, 32), step5_forward.joinedRowsMax());
        try std.testing.expectEqual(@as(usize, 4), step5_forward.groupRows(3, 32, 8));
        try std.testing.expectEqual(@as(usize, 2), step5_forward.groupRows(3, 32, 16));
        try std.testing.expectEqual(@as(usize, 1), step5_forward.groupRows(3, 32, 17));
        na_cfg.expert_resident = false;
        na_cfg.step5 = config.step5;
        na_cfg.expert_cache_slots = 128;
        try std.testing.expectEqual(@as(usize, 16), coolerRows(&na_cfg).rows);
        na_cfg.expert_cache_slots = 256;
        try std.testing.expectEqual(@as(usize, 32), coolerRows(&na_cfg).rows);
        try std.testing.expectEqual(@as(?usize, 16), rowCap(&na_cfg));
    }

    // SIMD machines stay at 8 joined rows and 8 concurrent slots.
    {
        const scope = @import("sushi_exl3").device.forceMatrix(false);
        defer scope.end();
        var simd_cfg = model.ModelConfig{ .model_type = "step5_vl", .expert_resident = true, .cooler = .{ .for_test = true } };
        try std.testing.expectEqual(@as(usize, 8), sched.hwJoinedRowsMax());
        try std.testing.expectEqual(@as(usize, 8), coolerRows(&simd_cfg).rows);
        try std.testing.expectEqual(@as(?usize, 8), rowCap(&simd_cfg));
        try std.testing.expectEqual(@as(c_int, 8), step5_forward.joinedRowsMax());
    }
}
