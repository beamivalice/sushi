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

const SeatedHooks = struct {
    pub const Model = *step5_model.Model;
    pub const log_tag = "[step5-prefix]";
    pub const prefix = step5_prefix;
    pub fn modelOf(xfm: *const Trunk) ?Model {
        return xfm.arch_state.step5.model;
    }
    pub fn slotRequest(slot: *Slot) ?*step5_model.Request {
        return if (slot.request) |*r| r.as(.step5) else null;
    }
    pub fn liveRec(hc: *@import("../prefix_cache.zig").HotPrefixCache, seat_idx: usize) *step5_prefix.Live {
        return &hc.arch.step5.recs[seat_idx];
    }
};
const seated = group_sched.SeatedPrefix(SeatedHooks);
const slotRequest = SeatedHooks.slotRequest;

pub fn facts(config: *const model.ModelConfig) sched.Facts {
    _ = config;
    return .{ .always_write_through = true };
}

pub fn checkKvQuant(kv: kv_quant.KVQuantConfig) !void {
    if (step5_flags.storesKv(kv)) return;
    @import("../log.zig").err("step5_vl: KV at {s} {d} bits is not served: BF16, kv8, kv6, or kv4 affine\n", .{ @tagName(kv.scheme), kv.bits });
    return error.Step5KvWidthUnsupported;
}

pub const writeThrough = seated.writeThrough;
pub const flushResident = seated.flushResident;

pub fn batches(config: *const model.ModelConfig) bool {
    return coolerRows(config).rows > 1;
}

pub fn allowsHostedNarrow(slot: *const Slot) bool {
    const h = slot.model.handle orelse return false;
    if (!arch_handle.onEngine(h, slot.model.config)) return true;
    const xfm = arch_handle.trunk(h);
    const m = xfm.arch_state.step5.model orelse return false;
    const p = m.plans orelse return false;
    return group_sched.allowsHostedNarrow(
        slot,
        p.host.narrow_arena != null,
        std.meta.eql(slot.cache.config, p.kv),
        p.drafter != null,
        @intCast(step5_forward.verify_rows_max),
    );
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
    return group_sched.sampleJoinedRowsWithCap(xfm, &p.sample, p.joined, m.logits_rows, max_concurrent_slots, gens, rows, params, out);
}

/// Maximum concurrent request slots (decoupled from the 32-row grouped MTP-3 verify ceiling).
pub const max_concurrent_slots: usize = step5_forward.max_joined_slots;

pub fn coolerRows(config: *const model.ModelConfig) sched.CoolerRows {
    const c = config.step5;
    const exclusive_why = "its routed experts stream from SSD without multi-row working-set headroom, or its decode runs off Sushi Cooler";
    return sched.joinedCoolerRows(.{
        .expert_resident = config.expert_resident,
        .experts = if (c) |s| s.moe_num_experts else 0,
        .top_k = if (c) |s| s.moe_top_k else 0,
        .cache_slots = config.expert_cache_slots,
        .on_engine = @import("../cooler_side.zig").onEngine(config),
        .resident_note = "each row its own request's exact step; a next turn restores from the SSD tier",
        .streamed_note = "streamed expert cache holds working-set headroom for >= 2 rows; joined rows amortize dense trunk and coalesce SSD fills",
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
/// Step-5 STQ pack; adapted online per model via `GroupSchedState`). Streamed starts at `row_ms = 5.0`
/// (matching partial-resident streaming ~3-5 ms/row) so cold-start `require_measured_plain` does not lock
/// out high-hit streamed loads at `q_min > 1.0`; slower SSD-bound loads converge upward on dense verify.
const cost_policy: group_policy.CostPolicy = .{
    .resident = .{ .base_ms = 14.0, .row_ms = 2.8, .draft_ms = 4.5 },
    .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0 },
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
    return group_sched.slotMaxDrafts(gen, block_drafts, @intCast(step5_forward.verify_rows_max), cap, n);
}

fn groupDraftPlanWidth(block_drafts: usize, cap: usize, nd: usize, max_needed_d: usize) usize {
    const plan_w: usize = if (nd >= 2) step5_plan.groupDraftWidth(block_drafts, cap, nd) else block_drafts;
    return @min(plan_w, max_needed_d);
}

fn dropVerify(xfm: *Trunk, ctx: *ForwardCtx, reset: bool) void {
    const m = xfm.arch_state.step5.model orelse return;
    const r = step5_state.requestOf(ctx) orelse return;
    const lent = m.lend(r);
    defer lent.end();
    step5_state.dropVerifyReq(m, r, reset);
    if (reset) ctx.cache.step = 0;
}

const step5_cost_policy = cost_policy;
const step5_joined_rows_min = joined_rows_min;

const JoinedForwardHooks = struct {
    pub const Model = *step5_model.Model;
    pub const Request = *step5_model.Request;
    pub const Seg = step5_model.Model.Seg;
    pub const Group = step5_model.Model.Group;
    pub const DraftScope = group_sched.BlockDraftScope(step5_mtp.Draft);
    pub const beginJoined = step5_plan.beginJoined;
    pub const endJoined = step5_plan.endJoined;
    pub const beginJoinedGroups = step5_plan.beginJoinedGroups;
    pub const endJoinedGroups = step5_plan.endJoinedGroups;
    pub fn extendRows(m: Model, segs: []const Seg) !mlx.mlx_array {
        return m.extendRows(segs);
    }
    pub fn extendGroups(m: Model, groups: []const Group) !mlx.mlx_array {
        return m.extendGroups(groups);
    }
    pub fn writeGroupBlock(m: Model, req: Request, joined: mlx.mlx_array, start: c_int, end: c_int, w_k: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        const cap_rows = @max(m.requestLogitsRows(), @as(c_int, @intCast(w_k)));
        return step5_model.writeGroupBlock(req, joined, start, end, cap_rows, s);
    }
};
const joined_fwd = group_sched.JoinedForward(JoinedForwardHooks);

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

    pub const DraftScope = group_sched.BlockDraftScope(step5_mtp.Draft);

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

    pub const forwardPlain = joined_fwd.forwardPlain;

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
        var draft_ids: [max_rows][]const u32 = undefined;
        var draft_confs: [max_rows][]const f32 = undefined;
        for (0..scope.n_drafting) |d| {
            draft_ids[d] = scope.idsFor(d);
            draft_confs[d] = scope.confFor(d);
        }
        group_sched.fillTemplateSlotBounds(
            gs,
            batch,
            scope.slot_draft_idx[0..n],
            scope.slot_max_d[0..n],
            draft_ids[0..scope.n_drafting],
            draft_confs[0..scope.n_drafting],
            budget,
            cap,
            use_narrow,
            narrow_templates[0..n_narrow_tpl],
            min_rows_slot,
            max_rows_slot,
            prob_buf,
            prob_slices,
            desired_rows,
        );
    }

    pub fn finalizeWidths(
        m: Model,
        gs: *group_policy.GroupSchedState,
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
        const use_narrow = m.plans != null;
        var narrow_templates: [step5_plan.max_group_templates][max_rows]u16 = undefined;
        const n_narrow_tpl: usize = if (use_narrow) step5_plan.groupWidthTemplates(draftBlockLenOf(m), cap, n, &narrow_templates) else 0;
        return group_sched.finalizeTemplateWidths(
            gs,
            n,
            cap,
            any_forced,
            use_narrow,
            narrow_templates[0..n_narrow_tpl],
            min_rows_slot,
            max_rows_slot,
            prob_slices,
            desired_rows,
            perm,
            final_rows,
            null,
        );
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

    pub const forwardVerify = joined_fwd.forwardVerify;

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

pub const restorePause = seated.restorePause;
pub const restoreResume = seated.restoreResume;
pub const restoreEnd = seated.restoreEnd;
pub const parkedBesideLive = seated.parkedBesideLive;
pub const parkState = seated.parkState;
pub const publishLive = seated.publishLive;
pub const modelStateBytes = seated.modelStateBytes;
pub const releaseParked = seated.releaseParked;
pub const parkedStateBytes = seated.parkedStateBytes;

test "step5 rows: resident Cooler joins up to joinedRowsMax, streamed joins with working-set headroom" {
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
    config.expert_cache_slots = 53;
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&config).rows);
    try std.testing.expect(!batches(&config));
    config.expert_cache_slots = 64;
    try std.testing.expectEqual(@min(want, @as(usize, 2)), coolerRows(&config).rows);
    try std.testing.expect(batches(&config));
    config.expert_cache_slots = 128;
    try std.testing.expectEqual(@min(want, @as(usize, 5)), coolerRows(&config).rows);
    config.expert_cache_slots = 256;
    try std.testing.expectEqual(@min(want, @as(usize, 18)), coolerRows(&config).rows);
    config.expert_cache_slots = 320;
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
        try std.testing.expectEqual(@as(usize, 5), coolerRows(&na_cfg).rows);
        na_cfg.expert_cache_slots = 256;
        try std.testing.expectEqual(@as(usize, 18), coolerRows(&na_cfg).rows);
        try std.testing.expectEqual(@as(?usize, 16), rowCap(&na_cfg));
        na_cfg.expert_cache_slots = 320;
        try std.testing.expectEqual(@as(usize, 32), coolerRows(&na_cfg).rows);
        try std.testing.expectEqual(@as(?usize, 16), rowCap(&na_cfg));
    }

    // SIMD machines join up to 16 rows and 16 concurrent slots via ROWS_SMAT.
    {
        const scope = @import("sushi_exl3").device.forceMatrix(false);
        defer scope.end();
        var simd_cfg = model.ModelConfig{ .model_type = "step5_vl", .expert_resident = true, .cooler = .{ .for_test = true } };
        try std.testing.expectEqual(@as(usize, 16), sched.hwJoinedRowsMax());
        try std.testing.expectEqual(@as(usize, 16), coolerRows(&simd_cfg).rows);
        try std.testing.expectEqual(@as(?usize, 16), rowCap(&simd_cfg));
        try std.testing.expectEqual(@as(c_int, 16), step5_forward.joinedRowsMax());
    }
}

test "step5 cost_policy pins resident/streamed priors and avoids cold-start c=4 streamed plain_gain lockout" {
    const resident = group_policy.GroupCost.forLoad(cost_policy, true);
    try std.testing.expectApproxEqAbs(@as(f64, 14.0), resident.base_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.8), resident.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 4.5), resident.draft_ms, 1e-9);

    var streamed = group_policy.GroupCost.forLoad(cost_policy, false);
    try std.testing.expectApproxEqAbs(@as(f64, 35.0), streamed.base_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), streamed.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), streamed.draft_ms, 1e-9);

    // Partial-resident streamed c=4 (plain_ms[4] = 55ms): row_ms=5.0 avoids cold-start q_min > 1.0
    // plain_gain lockout while pruning <35% slots and converging upward on slow 14 ms/row SSD verify.
    streamed.observePlain(4, 55.0);
    const hi4 = [_]f32{ 0.90, 0.88, 0.86 };
    const lo4 = [_]f32{ 0.30, 0.25, 0.20 };
    const mins4: [4]usize = @splat(1);
    const maxs4: [4]usize = @splat(4);
    var out4: [4]usize = undefined;
    const probs_hi4: [4][]const f32 = @splat(&hi4);
    group_policy.allocateGroupWidths(4, 16, streamed.plainAt(4), streamed.row_ms, &mins4, &maxs4, &probs_hi4, &out4);
    for (out4) |w| try std.testing.expect(w >= 2);
    const probs_lo4: [4][]const f32 = @splat(&lo4);
    group_policy.allocateGroupWidths(4, 16, streamed.plainAt(4), streamed.row_ms, &mins4, &maxs4, &probs_lo4, &out4);
    try std.testing.expectEqual([4]usize{ 1, 1, 1, 1 }, out4);

    // Unmeasured plain_ms[8] skips row_ms fitting; measured dense verify adapts upward cleanly.
    streamed.observeVerify(8, 16, 120.0, 0.5, 5.0);
    try std.testing.expectEqual(@as(u32, 0), streamed.row_samples);
    streamed.observeVerify(4, 16, 55.0 + 12.0 * 14.0, 0.0, 5.0);
    try std.testing.expectEqual(@as(u32, 1), streamed.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75 * 5.0 + 0.25 * 14.0), streamed.row_ms, 1e-9);
}

test "step5 streamed c=4 recovers from transient row_ms spike via finalizeTemplateWidths plain_gain probe" {
    const t = std.testing;
    var narrow_templates: [step5_plan.max_group_templates][max_rows]u16 = undefined;
    const n_tpl = step5_plan.groupWidthTemplates(3, 16, 4, &narrow_templates);
    const mins4: [4]usize = @splat(1);
    const maxs4: [4]usize = @splat(4);
    const p65 = [_]f32{ 0.65, 0.65, 0.60 };
    const probs4: [4][]const f32 = @splat(&p65);
    var desired_rows: [4]usize = @splat(1);
    var perm: [4]usize = .{ 0, 1, 2, 3 };
    var final_rows: [4]usize = @splat(1);

    for ([_]bool{ false, true }) |use_narrow| {
        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(cost_policy, false);
        gs.cost.observePlain(4, 55.0);
        gs.gates[4].serial_ms = 55.0 / 4.0;
        gs.cost.row_ms = 14.0;

        var spec_rounds: usize = 0;
        for (0..40) |_| {
            if (gs.gates[4].next() == .plain) {
                gs.observePlain(4, 55.0, null, false);
                continue;
            }
            desired_rows = @splat(1);
            group_policy.allocateGroupWidthsWithCensus(4, 16, gs.cost.plainAt(4), gs.cost.row_ms, &mins4, &maxs4, &probs4, &desired_rows, null);
            perm = .{ 0, 1, 2, 3 };
            final_rows = desired_rows;
            const dec = group_sched.finalizeTemplateWidths(&gs, 4, 16, false, use_narrow, narrow_templates[0..n_tpl], &mins4, &maxs4, &probs4, &desired_rows, &perm, &final_rows, null);
            switch (dec) {
                .plain_fallback => {
                    gs.observePlain(4, 55.0, 5.0, false);
                    continue;
                },
                .proceed => {},
            }
            spec_rounds += 1;
            var total_rows: usize = 0;
            for (final_rows) |w| total_rows += w;
            gs.observeVerify(4, total_rows, 5.0, 55.0 + @as(f64, @floatFromInt(total_rows - 4)) * 4.0, 1.5, 6, false, false);
        }
        try t.expect(spec_rounds >= 10);
        try t.expect(gs.cost.row_ms < 8.0);
    }
}
