//! Shared grouped-speculation runtime and seated-scheduler helpers for block-drafter architectures
//! (e.g., variable-width and uniform-width block drafters running joined decode rows).
//!
//! Pure arch-agnostic orchestration: never imports any architecture folder. Each architecture supplies
//! its concrete model/request/draft/verify hooks via `Runtime(Traits)` (mirroring `drafter_round.Rounds`)
//! and `restoreEnd(Hooks)`.
const std = @import("std");
const build_options = @import("build_options");
const arch_cooler = @import("arch/handle.zig");
const BiasController = @import("expert_bias/controller.zig").BiasController;
const bills_policy = @import("billing/policy.zig");
const generate = @import("generate.zig");
const group_policy = @import("group_spec_policy.zig");
const io_util = @import("io_util.zig");
const ledger_mod = @import("billing/ledger.zig");
const log = @import("log.zig");
const mlx = @import("tensor.zig");
const mtp_plan = @import("mtp_plan.zig");
const prefix_cache = @import("prefix_cache_client.zig");
const sample_arena = @import("tensor/plan/sample_arena.zig");
const sampler = @import("sampler.zig");
const sched = @import("arch/sched_types.zig");
const trunk_mod = @import("trunk.zig");
const expectError = @import("test_expect.zig").expectError;

const Slot = sched.SlotView;
const BatchCtx = sched.BatchCtx;
const PublishCtx = sched.PublishCtx;
const LoadedView = sched.LoadedView;
const Generator = generate.Generator;
const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;

const root_group_sched = @This();

pub const max_rows: usize = group_policy.max_rows;
pub const ConfLogit = group_policy.ConfLogit;
pub const UnitProb = group_policy.UnitProb;
pub const DraftCount = group_policy.DraftCount;
pub const VerifyRows = group_policy.VerifyRows;

/// Whether every slot in `batch` is unseeded and genuinely stochastic (non-greedy, non-degenerate
/// `top_k`, `top_p`, and `min_p`). NaN-safe for `temperature`, `top_p`, and `min_p`: any NaN or
/// non-finite temperature disqualifies the batch from NAX LM-head projection.
pub fn allSlotsUnseededNonGreedy(batch: []const *Slot) bool {
    if (batch.len == 0) return false;
    for (batch) |slot| {
        const sp = slot.activeSampling();
        if (!std.math.isFinite(sp.temperature) or sampler.isGreedyTemperature(sp.temperature) or sp.seed != null) return false;
        if (sp.top_k == 1 or !(sp.top_p > 0.0) or !(sp.min_p < 1.0)) return false;
    }
    return true;
}

/// Whether a joined forward of `total_rows` rows over `batch` may opt into NAX LM-head projection:
/// requires model eligibility, hardware NAX support, `total_rows > PROJECT_ROWS_MAX`, and every slot
/// in `batch` being unseeded non-greedy.
pub fn batchAllowsLmHeadNax(model_eligible: bool, batch: []const *Slot, total_rows: usize) bool {
    const exl3 = @import("sushi_trellis");
    if (!model_eligible or !exl3.kernels.gemmNaxOn()) return false;
    if (total_rows <= @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX))) return false;
    return allSlotsUnseededNonGreedy(batch);
}

/// True when any slot in `batch` moved work epoch on the current tick (suppressing cost/gate samples).
pub fn anyEpochMoved(batch: []const *Slot) bool {
    for (batch) |slot| {
        if (slot.epochMoved()) return true;
    }
    return false;
}

/// Order-independent signature of the active contexts in a joined batch, used to clear stale `.plain`
/// gate cooldowns when batch membership changes.
pub fn batchSignature(ctxs: []const *ForwardCtx) u64 {
    var h: u64 = 0;
    for (ctxs) |ctx| {
        const id: u64 = if (ctx.ssm_member_gen != 0) ctx.ssm_member_gen else @intFromPtr(ctx);
        h ^= id *% 0x9e3779b97f4a7c15;
    }
    return h;
}

/// Slices row `i` of a 2D `[n, vocab]` logits array into `[1, 1, vocab]` arrays matching one-row decode outputs.
pub fn rowsOf(allocator: std.mem.Allocator, joined: mlx.mlx_array, n: usize, s: mlx.mlx_stream) ![]mlx.mlx_array {
    const out = try allocator.alloc(mlx.mlx_array, n);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |o| _ = mlx.mlx_array_free(o);
        allocator.free(out);
    }
    const vocab: c_int = mlx.getShape(joined)[1];
    for (0..n) |i| {
        const start = [2]c_int{ @intCast(i), 0 };
        const stop = [2]c_int{ @intCast(i + 1), vocab };
        const step = [2]c_int{ 1, 1 };
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_slice(&row, joined, &start, 2, &stop, 2, &step, 2, s));
        out[i] = mlx.mlx_array_new();
        made = i + 1;
        const shape = [3]c_int{ 1, 1, vocab };
        try mlx.check(mlx.mlx_reshape(&out[i], row, &shape, 3, s));
    }
    return out;
}

/// Bridges `Generator` policy/budget/diagnostic state to `group_spec_policy.slotWantsGroupDraft`.
pub fn slotWantsGroupDraft(gen: *const Generator, eligible: bool) bool {
    return group_policy.slotWantsGroupDraft(.{
        .eligible = eligible,
        .rem_tokens = gen.max_tokens -| gen.completion_tokens,
        .diag_rows = switch (gen.drafter_diag) {
            .rows => |r| r,
            else => null,
        },
        .diag_sweep = gen.drafter_diag == .sweep,
        .policy_max_rows = gen.drafter_policy.range.max_rows,
        .policy_draft_limit = gen.drafter_policy.draftLimit(),
    });
}

/// True when the slot's policy or diagnostic mode forces speculative verify width (> 1) over the cost gate.
pub fn slotForcesDraft(gen: *const Generator) bool {
    return gen.drafter_policy.range.min_rows > 1 or gen.drafter_diag == .rows or gen.drafter_diag == .sweep;
}

/// Minimum verify rows for a drafting slot under its diagnostic mode and per-slot `fair_budget`,
/// clamped into `[1, max_r]`.
pub fn minRowsForDiag(gen: *const Generator, max_r: usize, fair_budget: usize) usize {
    return switch (gen.drafter_diag) {
        .rows => |r| @min(max_r, @max(@as(usize, 1), @min(r, fair_budget))),
        .sweep => @min(max_r, fair_budget),
        .off, .log => @min(max_r, @max(@as(usize, 1), @min(gen.drafter_policy.range.min_rows, fair_budget))),
    };
}

/// Records one plain 1-row grouped tick and its reason in `gen.drafter_stats` (leaving `rows_hist` scoped to rounds).
pub fn recordGroupPlainSlot(gen: *Generator, plain_ns: u64, reason: group_policy.PlainReason) void {
    const st = &gen.drafter_stats;
    st.group_plain += 1;
    st.group_plain_ns += plain_ns;
    switch (reason) {
        .cap => st.group_plain_cap += 1,
        .gate => st.group_plain_gate += 1,
        .gain => st.group_plain_gain += 1,
        .ineligible => st.group_plain_inelig += 1,
        .none => {},
    }
}

/// Records plain-batch grouped census across all drafting-enabled slots in `batch`, classifying slots that
/// did not want drafting (per `slotEligibleFn`) as `.ineligible` and all others with `reason`.
pub fn recordGroupPlainBatch(
    batch: []const *Slot,
    plain_ns: u64,
    reason: group_policy.PlainReason,
    comptime slotEligibleFn: fn (*const Generator) bool,
) void {
    for (batch) |slot| {
        const gen = slot.decodeState() orelse continue;
        if (!gen.drafter_on) continue;
        const slot_reason: group_policy.PlainReason = if (!slotWantsGroupDraft(gen, slotEligibleFn(gen))) .ineligible else reason;
        recordGroupPlainSlot(gen, plain_ns, slot_reason);
    }
}

/// Records counterfactual cap-refusal / template-narrowing census for one slot after width selection,
/// and records a plain grouped tick whenever `final_w_slot < 2`.
pub fn recordGroupSlotCensus(
    gen: *Generator,
    draft_idx: ?usize,
    slot_max_rows: usize,
    desired_w: usize,
    final_w_slot: usize,
    probs: []const f32,
    refused_drafts: u32,
    refused_exp_tok: f64,
    cap_blocked_first: bool,
    plain_ns: u64,
) void {
    recordGroupSlotCensusWithGate(
        gen,
        draft_idx,
        slot_max_rows,
        desired_w,
        final_w_slot,
        probs,
        refused_drafts,
        refused_exp_tok,
        cap_blocked_first,
        plain_ns,
        false,
    );
}

/// Like `recordGroupSlotCensus`, with `gate_suppressed` classifying a non-drafted eligible sibling during
/// `.plain` copy-only cooldown as `.gate` instead of `.ineligible`.
pub fn recordGroupSlotCensusWithGate(
    gen: *Generator,
    draft_idx: ?usize,
    slot_max_rows: usize,
    desired_w: usize,
    final_w_slot: usize,
    probs: []const f32,
    refused_drafts: u32,
    refused_exp_tok: f64,
    cap_blocked_first: bool,
    plain_ns: u64,
    gate_suppressed: bool,
) void {
    recordGroupSlotCensusWithSuppression(
        gen,
        draft_idx,
        slot_max_rows,
        desired_w,
        final_w_slot,
        probs,
        refused_drafts,
        refused_exp_tok,
        cap_blocked_first,
        plain_ns,
        if (gate_suppressed) .gate else .none,
    );
}

/// Like `recordGroupSlotCensusWithGate`, classifying a non-drafted eligible slot suppressed by either
/// `.plain` copy-only cooldown (`.gate`) or streamed pre-draft slot gating (`.gain`) instead of `.ineligible`.
pub fn recordGroupSlotCensusWithSuppression(
    gen: *Generator,
    draft_idx: ?usize,
    slot_max_rows: usize,
    desired_w: usize,
    final_w_slot: usize,
    probs: []const f32,
    refused_drafts: u32,
    refused_exp_tok: f64,
    cap_blocked_first: bool,
    plain_ns: u64,
    suppression_reason: group_policy.PlainReason,
) void {
    if (!gen.drafter_on) return;
    var extra_drafts: u64 = refused_drafts;
    var extra_exp_tok: f64 = refused_exp_tok;
    if (final_w_slot < desired_w) {
        const start_j = VerifyRows.fromUsize(final_w_slot).drafts().asUsize();
        const end_j = @min(VerifyRows.fromUsize(desired_w).drafts().asUsize(), probs.len);
        var surv: f64 = 1.0;
        for (0..end_j) |j| {
            surv *= UnitProb.clamp(probs[j]).asF64();
            if (j >= start_j and surv > 0.0) {
                extra_drafts += 1;
                extra_exp_tok += surv;
            }
        }
    }
    gen.drafter_stats.group_refused_drafts += extra_drafts;
    gen.drafter_stats.group_refused_exp_tok += extra_exp_tok;
    if (final_w_slot < 2) {
        const cap_blocked = cap_blocked_first or desired_w >= 2;
        const reason: group_policy.PlainReason = if (suppression_reason != .none and draft_idx == null)
            suppression_reason
        else
            group_policy.classifyGroupPlain(draft_idx, slot_max_rows, cap_blocked);
        recordGroupPlainSlot(gen, plain_ns, reason);
    }
}

/// Like `recordGroupPlainPostDraftWithSuppression`, classifying eligible siblings suppressed by `copy_only_gate`
/// (`gate_wants_draft[i] == true` and `slot_draft_idx[i] == null`) as `.gate` instead of `.ineligible`.
pub fn recordGroupPlainPostDraftWithGate(
    batch: []const *Slot,
    slot_draft_idx: []const ?usize,
    max_rows_slot: []const usize,
    desired_rows: []const usize,
    census: *const group_policy.AllocCensus,
    total_ns: u64,
    template_cap_blocked: bool,
    gate_wants_draft: ?[]const bool,
) void {
    recordGroupPlainPostDraftWithSuppression(batch, slot_draft_idx, max_rows_slot, desired_rows, census, total_ns, template_cap_blocked, gate_wants_draft, null);
}

/// Like `recordGroupPlainPostDraftWithGate`, also classifying streamed pre-draft gated slots
/// (`predraft_gated[i] == true` and `slot_draft_idx[i] == null`) as `.gain` instead of `.ineligible`.
pub fn recordGroupPlainPostDraftWithSuppression(
    batch: []const *Slot,
    slot_draft_idx: []const ?usize,
    max_rows_slot: []const usize,
    desired_rows: []const usize,
    census: *const group_policy.AllocCensus,
    total_ns: u64,
    template_cap_blocked: bool,
    gate_wants_draft: ?[]const bool,
    predraft_gated: ?[]const bool,
) void {
    for (batch, 0..) |slot, i| {
        const gen = slot.decodeState() orelse continue;
        if (!gen.drafter_on) continue;
        gen.drafter_stats.group_refused_drafts += census.refused_drafts[i];
        gen.drafter_stats.group_refused_exp_tok += census.refused_exp_tok[i];
        const cap_blocked = census.cap_blocked_first_draft[i] or (template_cap_blocked and desired_rows[i] >= 2);
        const reason: group_policy.PlainReason = if (gate_wants_draft != null and gate_wants_draft.?[i] and slot_draft_idx[i] == null)
            .gate
        else if (predraft_gated != null and predraft_gated.?[i] and slot_draft_idx[i] == null)
            .gain
        else
            group_policy.classifyGroupPlain(slot_draft_idx[i], max_rows_slot[i], cap_blocked);
        recordGroupPlainSlot(gen, total_ns, reason);
    }
}

/// Shared `tickClass` rule for block-drafter arches whose joined loads run grouped speculation in company.
pub fn drafterTickClass(slot: *const sched.SlotConstView, comptime modelBatchesFn: fn (*const Trunk) bool) sched.TickClass {
    const gen = slot.decodeStateConst() orelse return .none;
    if (!gen.drafter_on or gen.done) return .none;
    if (slot.sampling.constraint != null or sampler.penaltyActive(slot.sampling)) return .none;
    return if (modelBatchesFn(slot.model.trunk orelse return .none)) .rows_company else .none;
}

/// Returns `rows` when a Cooler load joins multiple rows, else `null`.
pub fn rowCapFrom(rows: usize) ?usize {
    return if (rows > 1) rows else null;
}

/// Static ledger attached to a loaded model entry or its trunk config.
pub fn entryLedger(entry: LoadedView, xfm: *const Trunk) ?*const ledger_mod.Ledger {
    if (entry.config) |c| if (c.static_ledger) |l| return l;
    return xfm.config.static_ledger;
}

/// True when a single-row model's sole decode state is currently billed to an active request (`.state > 0`).
pub fn singleRowStateActive(entry: LoadedView, xfm: *const Trunk) bool {
    const l = entryLedger(entry, xfm) orelse return false;
    return l.of(.state) > 0;
}

/// Synchronizes and trims the engine pool after releasing parked or dropped request buffers.
pub fn syncAndTrim() void {
    mlx.engine.sync() catch {};
    mlx.engine.trim();
}

/// Whether `parkState` should run a synchronous GPU drain + pool trim.
/// Defers the drain while other active seats are still decoding unless memory pressure forced
/// seat eviction (`released_seats`); always drains once the final active seat parks if anything
/// was freed or remains in `pool_free`.
pub fn parkStateShouldSync(other_active: bool, released_seats: bool, need_trim: bool, pool_free: u64) bool {
    return (released_seats or !other_active) and (need_trim or pool_free > 0);
}

fn restoreEndShouldSync(other_active: bool, released_state: bool, dropped: bool, pool_free: u64) bool {
    return parkStateShouldSync(other_active, released_state, dropped, pool_free);
}

/// Speculative rows past `prompt + max_tokens` billed for `slot` on `xfm`.
pub fn slotPastEnd(slot: *const Slot, xfm: *const Trunk) u64 {
    return bills_policy.speculativeRowsPastEnd(&xfm.config, .{ .mtp_on = slot.enable_mtp and slot.has_mtp });
}

/// Reserved sequence length end for `slot` on `xfm` (including speculative tail).
pub fn slotEnd(slot: *const Slot, xfm: *const Trunk) usize {
    return @intCast(trunk_mod.KVCache.requestEnd(slot.full_prompt.len, slot.max_tokens, slot.full_prompt.len +| slot.max_tokens, slotPastEnd(slot, xfm)));
}

/// Shared `allowsHostedNarrow` check for block-drafter Cooler architectures: requires a built narrow
/// arena, matching KV quant config, and (when drafting is active) a planned drafter with `.off`
/// diagnostics and copy width within `verify_max`.
pub fn allowsHostedNarrow(
    slot: *const sched.SlotConstView,
    has_narrow_arena: bool,
    kv_matches: bool,
    drafter_planned: bool,
    verify_max: usize,
) bool {
    if (!has_narrow_arena or !kv_matches) return false;
    if (slot.decodeStateConst()) |g| {
        if (g.drafter_on) {
            if (!drafter_planned) return false;
            if (g.drafter_diag != .off) return false;
            if (g.drafter_copy_rows) |cr| if (cr > verify_max) return false;
        }
    }
    return true;
}

/// Shared `sampleJoinedRows` wrapper for Cooler loads that cap batched narrow sampling to
/// `sample_arena.joinedSampleCap`, matching the envelope recorded by `recordJoinedSamples`.
pub fn sampleJoinedRowsWithCap(
    xfm: *Trunk,
    sample: *const sample_arena.State,
    joined: usize,
    logits_rows: c_int,
    sample_cap: usize,
    gens: []const *Generator,
    rows: []const mlx.mlx_array,
    params: []sampler.SamplingParams,
    out: []i32,
) !bool {
    const batch_cap = sample_arena.joinedSampleCap(joined, logits_rows, sample.rows_max, sample_cap);
    return @import("arch/sample_rows.zig").sampleJoinedRows(xfm, sample, batch_cap, gens, rows, params, out);
}

/// Per-slot maximum draft token count for grouped drafting under block length, verify ceiling,
/// remaining joined row budget (`cap - n`), remaining completion tokens, diagnostic mode, and policy limits.
pub fn slotMaxDrafts(
    gen: *const Generator,
    block_drafts: usize,
    verify_rows_max: usize,
    cap: usize,
    n: usize,
) usize {
    return slotMaxDraftsWithLimit(gen, block_drafts, verify_rows_max, cap, n, gen.drafter_policy.draftLimit());
}

/// Like `slotMaxDrafts`, using the grouped wide-block burst ladder (`groupDraftLimit`) priced
/// against `cost.allowShortDraftClamp(n)`. Strictly identical to `slotMaxDrafts` when
/// `block_drafts <= 5` or `gen.drafter_policy.range.max_rows <= 6`.
pub fn slotMaxDraftsForGroup(
    gen: *const Generator,
    block_drafts: usize,
    verify_rows_max: usize,
    cap: usize,
    n: usize,
    cost: *const group_policy.GroupCost,
) usize {
    const policy_limit: ?u32 = if (block_drafts <= group_policy.default_block)
        gen.drafter_policy.draftLimit()
    else
        gen.drafter_policy.groupDraftLimit(cost.allowShortDraftClamp(n));
    return slotMaxDraftsWithLimit(gen, block_drafts, verify_rows_max, cap, n, policy_limit);
}

fn slotMaxDraftsWithLimit(
    gen: *const Generator,
    block_drafts: usize,
    verify_rows_max: usize,
    cap: usize,
    n: usize,
    policy_limit: ?u32,
) usize {
    const verify_drafts_max = VerifyRows.fromUsize(verify_rows_max).drafts().asUsize();
    const rem_drafts = VerifyRows.fromUsize(gen.max_tokens -| gen.completion_tokens).drafts().asUsize();
    var max_d: usize = @min(@min(block_drafts, verify_drafts_max), @min(cap -| n, rem_drafts));
    switch (gen.drafter_diag) {
        .rows => |r| max_d = @min(max_d, VerifyRows.fromUsize(r).drafts().asUsize()),
        .off, .log => {
            max_d = @min(max_d, gen.drafter_policy.range.maxDrafts().asUsize());
            if (policy_limit) |lim| max_d = @min(max_d, lim);
        },
        .sweep => {},
    }
    return max_d;
}

/// Shared draft-block scope for uniform-width batched block drafters.
pub fn BlockDraftScope(comptime Draft: type) type {
    return struct {
        // Copy candidates occupy the prefix. Only the stage suffix owns Draft allocations.
        blocks: [max_rows]Draft = undefined,
        copy_ids: [max_rows][1 + @import("drafter_rows.zig").max_drafts]u32 = undefined,
        copy_len: [max_rows]usize = undefined,
        copy_strong: [max_rows]bool = undefined,
        n_copy: usize = 0,
        predraft_gated: [max_rows]bool = @splat(false),
        slot_max_d: [max_rows]usize = @splat(0),
        slot_draft_idx: [max_rows]?usize = @splat(null),
        n_drafting: usize = 0,
        draft_ns: u64 = 0,

        pub fn reset(self: *@This()) void {
            self.n_copy = 0;
            @memset(&self.predraft_gated, false);
            @memset(&self.slot_max_d, 0);
            @memset(&self.slot_draft_idx, null);
            self.n_drafting = 0;
            self.draft_ns = 0;
        }

        pub fn deinit(self: *@This()) void {
            for (self.blocks[self.n_copy..self.n_drafting]) |*b| b.deinit();
            self.n_drafting = 0;
            self.n_copy = 0;
        }

        pub fn predraftGated(self: *const @This(), i: usize) bool {
            return self.predraft_gated[i];
        }

        pub fn isCopy(self: *const @This(), d: usize) bool {
            return d < self.n_copy;
        }

        pub fn allCopy(self: *const @This()) bool {
            return self.n_copy > 0 and self.n_copy == self.n_drafting;
        }

        pub fn idsFor(self: *const @This(), d: usize) []const u32 {
            if (self.isCopy(d)) return self.copy_ids[d][0..self.copy_len[d]];
            return self.blocks[d].ids;
        }

        pub fn confFor(self: *const @This(), d: usize) []const f32 {
            if (self.isCopy(d)) return &.{};
            return self.blocks[d].conf;
        }
    };
}

/// Shared `fillSlotBounds` implementation for template-planned grouped block drafters whose
/// draft confidences are raw confidence logits `f32`.
pub fn fillTemplateSlotBounds(
    gs: *const group_policy.GroupSchedState,
    batch: []const *Slot,
    slot_draft_idx: []const ?usize,
    slot_max_d: []const usize,
    draft_ids: []const []const u32,
    draft_confs: []const []const f32,
    budget: usize,
    cap: usize,
    use_narrow: bool,
    narrow_templates: []const [max_rows]u16,
    min_rows_slot: []usize,
    max_rows_slot: []usize,
    prob_buf: *[max_rows][max_rows]f32,
    prob_slices: [][]const f32,
    desired_rows: []usize,
) void {
    fillTemplateSlotBoundsMode(
        build_options.test_seams,
        gs,
        batch,
        slot_draft_idx,
        slot_max_d,
        draft_ids,
        draft_confs,
        budget,
        cap,
        use_narrow,
        narrow_templates,
        min_rows_slot,
        max_rows_slot,
        prob_buf,
        prob_slices,
        desired_rows,
    );
}

/// Implementation of `fillTemplateSlotBounds` parameterized by `uniform_test_widths` so unit tests
/// can exercise the production raw-logit calibration path even under `test_seams = true`.
pub fn fillTemplateSlotBoundsMode(
    comptime uniform_test_widths: bool,
    gs: *const group_policy.GroupSchedState,
    batch: []const *Slot,
    slot_draft_idx: []const ?usize,
    slot_max_d: []const usize,
    draft_ids: []const []const u32,
    draft_confs: []const []const f32,
    budget: usize,
    cap: usize,
    use_narrow: bool,
    narrow_templates: []const [max_rows]u16,
    min_rows_slot: []usize,
    max_rows_slot: []usize,
    prob_buf: *[max_rows][max_rows]f32,
    prob_slices: [][]const f32,
    desired_rows: []usize,
) void {
    const n = batch.len;
    const cap_w: usize = if (use_narrow and narrow_templates.len > 0)
        group_policy.maxTemplateWidth(narrow_templates, budget)
    else
        budget;
    for (batch, 0..) |slot, i| {
        const di = slot_draft_idx[i] orelse continue;
        const gen = slot.decodeState().?;
        const ids = draft_ids[di];
        const conf = draft_confs[di];
        if (comptime uniform_test_widths) {
            const w = @min(ids.len, @min(budget, DraftCount.fromUsize(slot_max_d[i]).verifyRows().asUsize()));
            min_rows_slot[i] = w;
            max_rows_slot[i] = w;
            desired_rows[i] = w;
        } else {
            const wanted = @min(ids.len, DraftCount.fromUsize(cap -| n).verifyRows().asUsize());
            const cut = mtp_plan.rowsThroughAny(ids[0..@min(wanted, gen.max_tokens -| gen.completion_tokens)], gen.eos_token_ids);
            var max_w = switch (gen.drafter_diag) {
                .rows => |r| @min(cut, @max(@as(usize, 1), r)),
                .off, .log => @min(cut, @max(@as(usize, 1), gen.drafter_policy.range.max_rows)),
                .sweep => cut,
            };
            max_w = @min(max_w, DraftCount.fromUsize(slot_max_d[i]).verifyRows().asUsize());
            if (use_narrow) max_w = @min(max_w, cap_w);
            max_rows_slot[i] = @max(@as(usize, 1), max_w);
            min_rows_slot[i] = minRowsForDiag(gen, max_rows_slot[i], budget);
            const n_conf = @min(@min(VerifyRows.fromUsize(max_rows_slot[i]).drafts().asUsize(), conf.len), max_rows);
            for (0..n_conf) |j| {
                prob_buf[i][j] = gs.calib.probabilityFromLogit(ConfLogit.fromRaw(conf[j])).raw;
            }
            prob_slices[i] = prob_buf[i][0..n_conf];
        }
    }
}

// A completed draft is paid on both the plain and verify paths. Keep observations pristine.
fn allocationCost(cost: *const group_policy.GroupCost, n: usize) group_policy.GroupCost {
    var priced = cost.*;
    if (n > 0 and n < priced.plain_ms.len and std.math.isFinite(cost.sunk_draft_ms) and cost.sunk_draft_ms > 0)
        priced.plain_ms[n] = cost.plainAt(n) + cost.sunk_draft_ms;
    return priced;
}

/// Resident verify latency anchors in milliseconds, excluding the paid draft.
pub const VerifyCurve = struct {
    plain_ms: f64,
    at16_ms: f64,
    step_ms: f64,
    at24_ms: f64,
    at32_ms: f64,
    spill16_ms: f64 = 0,
    spill32_ms: f64 = 0,

    pub fn narrowSlope(row_ms: f64) f64 {
        return @min(row_ms, 1.25);
    }

    /// Empirical per-row marginal slope derived from this curve's narrow and wide segments,
    /// excluding fixed launch steps (`step_ms` / `spill*_ms`).
    pub fn marginalSlope(self: VerifyCurve, n: usize) f64 {
        var hi: f64 = 0.0;
        if (n < 16) {
            const s = (self.at16_ms - self.plain_ms) / @as(f64, @floatFromInt(16 - n));
            if (std.math.isFinite(s) and s > hi) hi = s;
        }
        const mid = (self.at24_ms - self.at16_ms - self.step_ms) / 8.0;
        if (std.math.isFinite(mid) and mid > hi) hi = mid;
        const wide = (self.at32_ms - self.at24_ms) / 8.0;
        if (std.math.isFinite(wide) and wide > hi) hi = wide;
        return if (hi > 0.0) @max(hi, 0.5) else 1.25;
    }

    fn spillMs(self: VerifyCurve, total: usize) f64 {
        if (total <= 16) return 0;
        return self.spill16_ms + if (total > 32) self.spill32_ms else 0;
    }

    fn extraMs(self: VerifyCurve, n: usize, total: usize) f64 {
        if (total <= n) return 0;
        const narrow = self.at16_ms - self.plain_ms;
        if (total <= 16) return narrow * @as(f64, @floatFromInt(total - n)) / @as(f64, @floatFromInt(16 - n));
        if (total <= 24) return narrow + self.step_ms +
            (self.at24_ms - self.at16_ms - self.step_ms) * @as(f64, @floatFromInt(total - 16)) / 8;
        return self.at24_ms - self.plain_ms +
            (self.at32_ms - self.at24_ms) * @as(f64, @floatFromInt(total - 24)) / 8;
    }
};

/// Decomposes a resident `GroupCost`'s plain-to-verify average slope (`row_ms`) into a fixed
/// verify-entry intercept (`v_entry`, paid whenever `total > n`) plus a marginal per-row slope
/// (`eff_row`, paid per additional row inside an already-verifying batch).
///
/// `GroupCost.observeVerify` fits `row_ms = (verify_ms - plain_ms[n]) / effExtra(n, total)`,
/// folding fixed verify-path entry overhead (grouped verify attention mask, `keep_hidden`,
/// verdict eval, kernel arm transition) into `row_ms`. Moving that offset into `v_entry` preserves
/// whole-batch verify-vs-plain abort fidelity (`<20%` acceptance and slow hardware still abort to
/// plain) while eliminating false `plain_gain` prunes on profitable rows and artificial `T=16->17`
/// cliff discontinuities.
const SplitVerifyModel = struct {
    v_entry: f64 = 0.0,
    eff_row: f64 = 0.0,
    eff_wide: f64 = 0.0,
    eff_wide2: f64 = 0.0,
    wide_intercept: f64 = 0.0,

    /// Cap fixed verify-entry overhead as a share of `plain_ms[n]` so genuinely steep per-row
    /// hardware (`row_ms >> slope_cap`) keeps high marginal slope and aborts unprofitable rows.
    const max_entry_plain_frac: f64 = 0.35;

    fn init(cost: *const group_policy.GroupCost, n: usize, curve: ?VerifyCurve) SplitVerifyModel {
        var out: SplitVerifyModel = .{
            .eff_row = cost.row_ms,
            .eff_wide = cost.wide_row_ms,
            .eff_wide2 = cost.wide2_row_ms,
            .wide_intercept = cost.cliff_ms,
        };
        if (cost.stream_mode) return out;

        const slope_cap_opt: ?f64 = if (curve) |c|
            c.marginalSlope(n)
        else if (n < cost.cliff_rows and cost.row_samples > 0 and cost.wide_slope_samples > 0 and
            std.math.isFinite(cost.wide_row_ms) and cost.wide_row_ms > 0.0 and cost.wide_row_ms < cost.row_ms)
            cost.wide_row_ms
        else
            null;

        const slope_cap = slope_cap_opt orelse return out;
        if (!std.math.isFinite(cost.row_ms) or cost.row_ms <= 0.0) return out;

        if (cost.row_samples > 0 and cost.row_ms > slope_cap) {
            const dense_min = n + group_policy.GroupCost.minDenseExtraRows(n);
            const ref_total: usize = if (n < cost.cliff_rows)
                @max(dense_min, (dense_min +| cost.cliff_rows) / 2)
            else
                dense_min;
            const eff_ref = cost.effExtraRows(n, ref_total);
            const base_plain = cost.plainAt(n);
            if (std.math.isFinite(eff_ref) and eff_ref > 0.0 and std.math.isFinite(base_plain) and base_plain > 0.0) {
                const raw_v = (cost.row_ms - slope_cap) * eff_ref;
                out.v_entry = @min(raw_v, max_entry_plain_frac * base_plain);
                out.eff_row = @max(slope_cap, cost.row_ms - out.v_entry / eff_ref);
            } else {
                out.eff_row = @min(cost.row_ms, slope_cap);
            }
        } else {
            out.eff_row = @min(cost.row_ms, slope_cap);
        }

        if (cost.wide_slope_samples == 0) {
            if (curve != null and n >= 5 and n <= 8) {
                out.eff_wide = @min(cost.wide_row_ms, out.eff_row);
            }
            // Never let an unmeasured wide prior undercut a measured narrow marginal slope (`out.eff_row`),
            // or crossing `cliff_rows` on slow hardware would appear cheaper than staying <= `cliff_rows`.
            if (cost.row_samples > 0) {
                out.eff_wide = @max(out.eff_wide, out.eff_row);
            }
        }
        if (cost.wide2_slope_samples == 0 and cost.row_samples > 0) {
            out.eff_wide2 = if (cost.wide_slope_samples > 0)
                @max(out.eff_wide2, out.eff_row, out.eff_wide)
            else
                @max(out.eff_wide2, out.eff_row);
        }
        // `cliff_ms` learned from wide rounds already includes `v_entry + step`; floor by `v_entry`
        // so crossing `cliff_rows` before wide calibration never undercuts narrow verify latency.
        out.wide_intercept = @max(cost.cliff_ms, out.v_entry);
        return out;
    }

    fn expectedMs(self: SplitVerifyModel, priced: *const group_policy.GroupCost, n: usize, total: usize) f64 {
        const base = priced.plainAt(n);
        if (total <= n) return base;
        const extra = priced.effExtraRows(n, total);
        const c1_crossed = priced.cliff_rows > 0 and n <= priced.cliff_rows and total > priced.cliff_rows;
        const c2_crossed = priced.hasSecondCliff() and n <= priced.cliff_rows_2 and total > priced.cliff_rows_2;
        if (c2_crossed) {
            const step = if (c1_crossed) self.wide_intercept + priced.cliff2_ms else @max(priced.cliff2_ms, self.v_entry);
            return base + step + self.eff_wide2 * extra;
        }
        if (c1_crossed) {
            return base + self.wide_intercept + self.eff_wide * extra;
        }
        return base + self.v_entry + self.eff_row * extra;
    }
};

// Survival is non-increasing per slot, so the largest next marginal gives the
// best allocation at each total. Compare every total across the kernel cliff.
pub fn allocateFreeWidths(
    cost: *const group_policy.GroupCost,
    n: usize,
    cap: usize,
    mins: []const usize,
    maxs: []const usize,
    probs: []const []const f32,
    rows: []usize,
    census: *group_policy.AllocCensus,
    curve: ?VerifyCurve,
) void {
    census.* = .{};
    if (n == 0 or n > max_rows) return;
    var min_sum: usize = 0;
    for (0..n) |i| min_sum +|= @max(@as(usize, 1), @min(mins[i], maxs[i]));
    const eff_cap = @min(cap, @max(min_sum, cost.effectiveRowCap(n, cap)));
    var priced = allocationCost(cost, n);
    if (curve) |c| {
        if (!(cost.plain_ms[n] > 0)) {
            const paid = cost.sunk_draft_ms;
            priced.plain_ms[n] = c.plain_ms + if (std.math.isFinite(paid) and paid > 0) paid else 0;
        }
    }
    const split = SplitVerifyModel.init(cost, n, curve);
    const base = priced.plainAt(n);
    var tokens: f64 = @floatFromInt(n);
    var trial: [max_rows]usize = undefined;
    var survival: [max_rows]f64 = @splat(1);
    var total: usize = 0;
    for (0..n) |i| {
        const room = eff_cap -| total -| (n - i - 1);
        trial[i] = @max(1, @min(mins[i], maxs[i], room));
        total += trial[i];
        for (0..VerifyRows.fromUsize(trial[i]).drafts().asUsize()) |j| {
            survival[i] *= if (j < probs[i].len) UnitProb.clamp(probs[i][j]).asF64() else 0;
            tokens += survival[i];
        }
    }
    @memcpy(rows[0..n], trial[0..n]);
    var best_rate: f64 = -1;
    var best_total: usize = total;
    while (true) {
        // The learned wide slope includes all rows since plain. Floor the
        // whole prediction so the cliff is never charged twice; once wide
        // latency is empirically measured (`wide_samples >= 2`), trust it
        // across the 17..32 wide arm (still honoring `spill32_ms` past 32).
        const est_ms = split.expectedMs(&priced, n, total);
        const rate = if (curve) |c| blk: {
            const curve_ms = base + c.extraMs(n, total) + c.spillMs(total);
            const wide_measured = priced.cliff_rows > 0 and n <= priced.cliff_rows and
                total > priced.cliff_rows and total <= 32 and priced.wide_samples >= 2 and
                std.math.isFinite(est_ms) and est_ms > 0.0;
            const denom = if (wide_measured)
                @max(if (std.math.isFinite(est_ms)) est_ms else 0, @as(f64, 1e-3))
            else
                @max(
                    if (std.math.isFinite(est_ms)) est_ms else 0,
                    if (std.math.isFinite(curve_ms)) curve_ms else 0,
                    @as(f64, 1e-3),
                );
            break :blk tokens / denom;
        } else if (std.math.isFinite(est_ms) and est_ms > 0.0)
            tokens / @max(est_ms, 1e-3)
        else
            0.0;
        if (std.math.isFinite(rate) and rate > best_rate) {
            best_rate = rate;
            best_total = total;
            @memcpy(rows[0..n], trial[0..n]);
        }
        if (total >= eff_cap) break;
        var next: ?usize = null;
        var gain: f64 = 0;
        for (0..n) |i| {
            const j = VerifyRows.fromUsize(trial[i]).drafts().asUsize();
            if (trial[i] >= maxs[i] or j >= probs[i].len) continue;
            const q = survival[i] * UnitProb.clamp(probs[i][j]).asF64();
            if (q > gain) {
                next = i;
                gain = q;
            }
        }
        const i = next orelse break;
        tokens += gain;
        survival[i] = gain;
        trial[i] += 1;
        total += 1;
    }
    // Pin the winning widths when replaying the physical-cap census.
    if (best_total == eff_cap) allocateTemplateWidths(cost, n, eff_cap, rows, maxs, probs, trial[0..n], census);
}

pub fn allocateTemplateWidths(
    cost: *const group_policy.GroupCost,
    n: usize,
    cap: usize,
    mins: []const usize,
    maxs: []const usize,
    probs: []const []const f32,
    rows: []usize,
    census: *group_policy.AllocCensus,
) void {
    census.* = .{};
    const priced = allocationCost(cost, n);
    const crosses = n <= priced.cliff_rows and cap > priced.cliff_rows;
    if (crosses) {
        group_policy.allocateGroupWidthsPiecewise(&priced, n, cap, mins, maxs, probs, rows);
        var sum: usize = 0;
        for (rows) |w| sum += w;
        if (sum < cap) return;
    }
    // Only a full physical cap can refuse drafts. Replay the winning wide curve
    // for its census, or run the single curve once when no cliff is reachable.
    @import("spec/planner.zig").allocateGroupWidthsCurve(
        n,
        cap,
        priced.plainAt(n) + if (crosses) priced.cliff_ms else 0,
        if (crosses) priced.wide_row_ms else priced.row_ms,
        priced.moe_row_decay,
        priced.moe_floor_frac,
        mins,
        maxs,
        probs,
        rows,
        census,
    );
}

const TemplatePick = struct { index: ?usize = null, fits: bool = false };

fn pickTemplate(
    n: usize,
    cap: usize,
    templates: []const [max_rows]u16,
    perm: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    cost: *const group_policy.GroupCost,
    target: []const usize,
    probe: bool,
    allow_plain: bool,
) TemplatePick {
    if (n == 0 or n > max_rows) return .{};
    var probe_extra: usize = 0;
    for (target[0..n]) |w| probe_extra += w -| 1;
    const min_dense_extra = @min(probe_extra, group_policy.GroupCost.minDenseExtraRows(n));

    const min_rate = if (allow_plain) 1.01 * @as(f64, @floatFromInt(n)) / @max(cost.plainAt(n), 1e-3) else 0;
    var pick: TemplatePick = .{};
    var best_tier: u8 = 3;
    var best_extra_match: usize = 0;
    var best_rate: f64 = 0.0;
    for (templates, 0..) |tpl, ti| {
        var sum: usize = 0;
        var fits = true;
        var covers_target = true;
        for (0..n) |k| {
            const orig = perm[k];
            const w: usize = tpl[k];
            if (w == 0 or w > max_rows_slot[orig]) {
                fits = false;
                break;
            }
            if (w < target[orig]) covers_target = false;
            sum += w;
        }
        if (!fits or sum > cap or sum <= n) continue;
        pick.fits = true;
        const tpl_extra = sum - n;
        const tier: u8 = if (covers_target)
            0
        else if (!probe or tpl_extra >= min_dense_extra)
            1
        else
            2;
        const extra_match = @min(tpl_extra, probe_extra);
        const rate = group_policy.expectedTemplateRate(n, tpl[0..n], perm, probs, cost.expectedMs(n, sum), 0);
        if (!(rate > min_rate)) continue;
        const better = if (pick.index == null)
            true
        else if (tier != best_tier)
            tier < best_tier
        else if (tier == 2 and extra_match != best_extra_match)
            extra_match > best_extra_match
        else
            rate > best_rate;
        if (better) {
            pick.index = ti;
            best_tier = tier;
            best_extra_match = extra_match;
            best_rate = rate;
        }
    }
    return pick;
}

fn tryProbeTemplateWidths(
    gs: *group_policy.GroupSchedState,
    n: usize,
    cap: usize,
    use_narrow: bool,
    narrow_templates: []const [max_rows]u16,
    max_rows_slot: []const usize,
    prob_slices: []const []const f32,
    desired_rows: []const usize,
    perm: []usize,
    final_rows: []usize,
) enum { probed, skipped, no_template_fit } {
    @memset(final_rows[0..n], 1);
    if (!gs.maybeProbePlainGain(n, cap, max_rows_slot, prob_slices, final_rows)) {
        @memcpy(final_rows[0..n], desired_rows[0..n]);
        return .skipped;
    }
    group_policy.sortPermByDesired(n, final_rows, prob_slices, perm);
    if (!use_narrow) return .probed;
    const priced = allocationCost(&gs.cost, n);
    if (pickTemplate(
        n,
        cap,
        narrow_templates,
        perm,
        max_rows_slot,
        prob_slices,
        &priced,
        final_rows,
        true,
        false,
    ).index) |probe_ti| {
        for (0..n) |k| final_rows[perm[k]] = narrow_templates[probe_ti][k];
        return .probed;
    }
    gs.resetPlainGain();
    @memcpy(final_rows[0..n], desired_rows[0..n]);
    group_policy.sortPermByDesired(n, desired_rows, prob_slices, perm);
    return .no_template_fit;
}

/// Shared `finalizeWidths` implementation for template-planned grouped block drafters: sorts `perm`
/// descending by `(desired_rows, first_draft_prob)`, triggers anti-starvation `plain_gain` probes,
/// and snaps narrow loads onto the best planned width template (or falls back to plain rows).
pub fn finalizeTemplateWidths(
    gs: *group_policy.GroupSchedState,
    n: usize,
    cap: usize,
    any_forced: bool,
    use_narrow: bool,
    narrow_templates: []const [max_rows]u16,
    min_rows_slot: []const usize,
    max_rows_slot: []const usize,
    prob_slices: []const []const f32,
    desired_rows: []const usize,
    perm: []usize,
    final_rows: []usize,
    on_refused: ?*const fn ([]const u16) void,
) FinalizeWidthsDecision {
    group_policy.sortPermByDesired(n, desired_rows, prob_slices, perm);
    if (desired_rows[perm[0]] < 2) {
        if (!any_forced) {
            switch (tryProbeTemplateWidths(gs, n, cap, use_narrow, narrow_templates, max_rows_slot, prob_slices, desired_rows, perm, final_rows)) {
                .probed => return .proceed,
                .no_template_fit => return .{ .plain_fallback = .{
                    .allow_plain = !build_options.test_seams and !any_forced,
                    .template_cap_blocked = true,
                } },
                .skipped => {},
            }
        }
        return .{ .plain_fallback = .{
            .allow_plain = !build_options.test_seams and !any_forced,
            .template_cap_blocked = false,
        } };
    }
    if (use_narrow) {
        const priced = allocationCost(&gs.cost, n);
        const allow_plain = !build_options.test_seams and !any_forced;
        const pick = pickTemplate(n, cap, narrow_templates, perm, max_rows_slot, prob_slices, &priced, min_rows_slot, false, allow_plain);
        if (pick.index) |best_ti| {
            for (0..n) |k| final_rows[perm[k]] = narrow_templates[best_ti][k];
            gs.resetPlainGain();
        } else {
            if (on_refused) |f| if (any_forced or build_options.test_seams) {
                var sorted_w: [max_rows]u16 = undefined;
                for (0..n) |k| sorted_w[k] = @intCast(desired_rows[perm[k]]);
                f(sorted_w[0..n]);
            };
            const no_template_fit = !pick.fits;
            if (!no_template_fit and !any_forced) {
                if (tryProbeTemplateWidths(gs, n, cap, true, narrow_templates, max_rows_slot, prob_slices, desired_rows, perm, final_rows) == .probed) {
                    return .proceed;
                }
            } else {
                gs.resetPlainGain();
            }
            return .{ .plain_fallback = .{
                .allow_plain = allow_plain,
                .template_cap_blocked = no_template_fit,
            } };
        }
    } else {
        @memcpy(final_rows[0..n], desired_rows[0..n]);
        gs.resetPlainGain();
    }
    return .proceed;
}

/// Shared seated/single-row `restorePause`: releases the multi-row lend while keeping the seat.
pub fn restorePause(comptime H: type, slot: *Slot, xfm: *Trunk) void {
    const m = H.modelOf(xfm) orelse return;
    if (!H.servesMulti(m)) return;
    H.assertBound(m, slot);
    H.unbind(m);
}

/// Shared seated/single-row `restoreResume`: re-lends the slot's request onto the model.
pub fn restoreResume(comptime H: type, slot: *Slot, xfm: *Trunk) void {
    const m = H.modelOf(xfm) orelse return;
    if (!H.servesMulti(m)) return;
    H.assertUnbound(m);
    H.lendRestore(m, slot);
}

/// Shared seated/single-row `restoreEnd` lifecycle: preserves latched MLX errors, clears and resets on cold
/// miss (`slot.cache.step == 0`), shrinks or drops oversized parked reserves on hit, drains and trims
/// the engine pool when releasing held state or when no other seat is active, unbinds multi-row seat lend,
/// and syncs static-ledger `.parked`.
pub fn restoreEnd(comptime H: type, slot: *Slot, xfm: *Trunk) void {
    restoreEndWith(H, slot, xfm, mlx.engine.poolFree, syncAndTrim);
}

fn restoreEndWith(comptime H: type, slot: *Slot, xfm: *Trunk, comptime poolFreeFn: fn () u64, comptime onSync: fn () void) void {
    const m = H.modelOf(xfm) orelse return;
    if (H.servesMulti(m)) H.assertBound(m, slot);
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    var dropped = false;
    var released_state = false;
    if (slot.cache.step == 0) {
        released_state = H.heldBytes(m) > 0;
        H.clearLiveAndReset(slot, m);
        dropped = true;
    } else {
        const held_before = H.heldBytes(m);
        if (H.reserveSlot(m, slot, xfm)) |_| {
            if (H.heldBytes(m) < held_before) released_state = true;
        } else |e| {
            log.warn("{s} the request's state keeps the reserve its seat parked ({t}): its first forward cuts it req={d}\n", .{ H.log_tag, e, slot.request_id });
            const bill = slot.ledger_state_bytes;
            const held = H.heldBytes(m);
            if ((bill > 0 and held > bill) or H.storesExceed(m, slotEnd(slot, xfm))) {
                H.clearLiveAndReset(slot, m);
                slot.cache.step = 0;
                slot.moe_seq_offset.* = 0;
                dropped = true;
                released_state = true;
            }
        }
    }
    const other_active = H.servesMulti(m) and H.otherActive(m, slot);
    if (restoreEndShouldSync(other_active, released_state, dropped, poolFreeFn())) onSync();
    if (H.servesMulti(m)) H.unbind(m);
    slot.model.syncParked();
}

/// Shared seated-prefix and parked-state lifecycle for swap-seated Cooler architectures whose
/// requests swap state onto model seats on park and maintain live prefix records per seat.
pub fn SeatedPrefix(comptime H: type) type {
    return struct {
        const Restore = struct {
            pub const log_tag = H.log_tag;
            pub fn modelOf(xfm: *Trunk) ?H.Model {
                return H.modelOf(xfm);
            }
            pub fn servesMulti(m: H.Model) bool {
                return m.serves_requests;
            }
            pub fn assertBound(m: H.Model, slot: *Slot) void {
                std.debug.assert(m.bound == H.slotRequest(slot));
            }
            pub fn assertUnbound(m: H.Model) void {
                std.debug.assert(m.bound == null);
            }
            pub fn lendRestore(m: H.Model, slot: *Slot) void {
                _ = m.lendFor(H.slotRequest(slot));
            }
            pub fn clearLiveAndReset(slot: *Slot, m: H.Model) void {
                if (slot.model.prefix_cache) |hc| if (H.prefix.liveFor(hc, m)) |live| live.clear(m);
                m.reset();
            }
            pub fn reserveSlot(m: H.Model, slot: *Slot, xfm: *Trunk) !void {
                return H.prefix.reserveRequest(m, slot.full_prompt.len, slot.max_tokens, slotPastEnd(slot, xfm));
            }
            pub fn heldBytes(m: H.Model) u64 {
                return if (m.liveReqConst() catch null) |r| H.prefix.requestHeldBytes(r) else 0;
            }
            pub fn storesExceed(m: H.Model, end: usize) bool {
                return m.storesExceed(end);
            }
            pub fn unbind(m: H.Model) void {
                m.unbind(null);
            }
            pub fn otherActive(m: H.Model, slot: *Slot) bool {
                const ModelT = @typeInfo(H.Model).pointer.child;
                if (comptime !@hasField(ModelT, "seats")) return false;
                if (!m.serves_requests) return false;
                const cur = H.slotRequest(slot);
                for (m.seats) |*seat| if (seat.holder != null and seat.holder != cur) return true;
                return false;
            }
        };

        pub fn lendSlot(slot: *Slot) ?@typeInfo(H.Model).pointer.child.Lent {
            const xfm = slot.model.trunk orelse return null;
            const m = H.modelOf(xfm) orelse return null;
            if (!m.serves_requests) return null;
            return m.lendFor(H.slotRequest(slot));
        }

        pub fn writeThrough(
            hc: *prefix_cache.HotPrefixCache,
            slot: *Slot,
            entry_id: *?u64,
            prompt: []const u32,
            media: prefix_cache.MediaStamp,
            cps: []trunk_mod.SSMCheckpoint,
            prompt_end: bool,
            s: mlx.mlx_stream,
        ) bool {
            _ = entry_id;
            const m = H.modelOf(slot.model.trunk orelse return false) orelse return false;
            const lent = lendSlot(slot);
            defer if (lent) |l| l.end();
            const stage = @import("live_points.zig").Stage.prefill(prompt_end, slot.share_prefill);
            H.prefix.writeThrough(hc, m, slot.cache, prompt, slot.has_tools, media, slot.media_chain, slot.restored_disk, cps, stage, s);
            return true;
        }

        pub fn flushResident(entry: LoadedView, why: []const u8) void {
            const hc = entry.prefix_cache orelse return;
            const xfm = entry.trunk orelse return;
            const m = H.modelOf(xfm) orelse return;
            if (m.serves_requests) return H.prefix.flushSeats(hc, m, why);
            H.prefix.flushLive(hc, m, why);
        }

        pub fn restorePause(slot: *Slot, xfm: *Trunk) void {
            root_group_sched.restorePause(Restore, slot, xfm);
        }

        pub fn restoreResume(slot: *Slot, xfm: *Trunk) void {
            root_group_sched.restoreResume(Restore, slot, xfm);
        }

        pub fn restoreEnd(slot: *Slot, xfm: *Trunk) void {
            root_group_sched.restoreEnd(Restore, slot, xfm);
        }

        pub fn parkedBesideLive(entry: LoadedView) u64 {
            const xfm = entry.trunk orelse return 0;
            const m = H.modelOf(xfm) orelse return 0;
            return if (m.serves_requests) H.prefix.parkedBytes(m, null) else 0;
        }

        fn anyActiveSeat(m: H.Model) bool {
            const ModelT = @typeInfo(H.Model).pointer.child;
            if (comptime !@hasField(ModelT, "seats")) return false;
            for (m.seats) |*seat| {
                if (seat.holder != null) return true;
            }
            return false;
        }

        pub fn parkState(slot: *Slot) void {
            const xfm = slot.model.trunk orelse return;
            const m = H.modelOf(xfm) orelse return;
            const r = H.slotRequest(slot) orelse return;
            const had = mlx.errorPending();
            defer mlx.dropLatchedErrorUnless(had);
            const seat_idx = r.seat orelse {
                if (!m.serves_requests) return;
                const had_bytes = H.prefix.requestHeldBytes(r) > 0;
                r.reset();
                if (parkStateShouldSync(anyActiveSeat(m), false, had_bytes, mlx.engine.poolFree())) syncAndTrim();
                return;
            };
            const hc = slot.model.prefix_cache orelse {
                const had_bytes = H.prefix.requestHeldBytes(r) > 0;
                r.reset();
                m.parkSeat(r);
                if (parkStateShouldSync(anyActiveSeat(m), false, had_bytes, mlx.engine.poolFree())) syncAndTrim();
                return;
            };
            const live = H.liveRec(hc, seat_idx);
            const reusable = blk: {
                if (slot.error_code.* != null or r.verify != null or r.marked) break :blk false;
                if (r.pos == 0 or live.tokens.items.len == 0 or live.epoch != r.epoch) break :blk false;
                if (live.version == r.version and r.pos <= live.tokens.items.len) break :blk true;
                const bound = @min(live.tokens.items.len, r.pos);
                for (live.points.items) |*p| if (p.pos <= bound and r.holdsPoint(p)) break :blk true;
                break :blk false;
            };
            var need_trim = false;
            if (!reusable) {
                if (H.prefix.requestHeldBytes(r) > 0) need_trim = true;
                const lent = m.lend(r);
                defer lent.end();
                live.clear(m);
                m.reset();
            }
            if (comptime @hasDecl(@TypeOf(m.*), "parkSeatTrimmed")) {
                if (m.parkSeatTrimmed(r)) need_trim = true;
            } else m.parkSeat(r);
            const had_logits = r.logits_fixed[0] != null or r.logits_fixed[1] != null;
            if (had_logits) {
                r.freeLogits();
                need_trim = true;
            }
            if (hc.seats_ram_enabled and hc.seat_ram_cap > 0) {
                const rule = prefix_cache.MediaRule{
                    .vision_key = slot.vision_key,
                    .media_start = slot.media_start,
                    .chain = slot.media_chain,
                };
                if (@import("arch/prefix_controller.zig").enforceSeatBudget(@This(), slot.model, hc.seat_ram_cap, .{
                    .prompt = live.tokens.items,
                    .has_tools = slot.has_tools,
                    .media_limits = rule.limits(),
                    .kv = slot.cache.config,
                })) return slot.model.syncParked();
            }
            if (parkStateShouldSync(anyActiveSeat(m), false, need_trim, mlx.engine.poolFree())) syncAndTrim();
        }

        pub fn publishLive(pub_ctx: PublishCtx, slot: *Slot, hc: *prefix_cache.HotPrefixCache, tokens: []const u32) void {
            const xfm = slot.model.trunk orelse return;
            const m = H.modelOf(xfm) orelse return;
            const media = prefix_cache.MediaStamp.of(slot.vision_key, slot.media_start);
            const lent = lendSlot(slot);
            defer if (lent) |l| l.end();
            const live = H.prefix.liveFor(hc, m) orelse return H.prefix.writeEndPoint(hc, m, slot.cache, tokens, slot.has_tools, media, slot.media_chain, slot.restored_disk);
            H.prefix.publishLive(hc, m, tokens, slot.has_tools, media, slot.media_chain);
            if (hc.disk != null and live.unflushed(if (hc.disk) |*d| d else null)) pub_ctx.live_unflushed.store(true, .release);
        }

        pub fn modelStateBytes(slot: *const sched.SlotConstView) u64 {
            const xfm = slot.model.trunk orelse return 0;
            const m = H.modelOf(xfm) orelse return 0;
            if (m.serves_requests) return 0;
            return H.prefix.heldBytes(m, slot.model.prefix_cache);
        }

        pub fn releaseParked(entry: LoadedView, ask: sched.ParkedAsk) void {
            const xfm = entry.trunk orelse return;
            const m = H.modelOf(xfm) orelse return;
            if (m.serves_requests) {
                const hc = entry.prefix_cache orelse return;
                const freed = if (ask.flush_to_disk)
                    H.prefix.releaseSeats(hc, m, ask.bytes, ask.prompt, ask.has_tools, ask.media_limits, ask.kv)
                else
                    H.prefix.releaseSeatsWithFlush(hc, m, ask.bytes, ask.prompt, ask.has_tools, ask.media_limits, ask.kv, false);
                if (freed > 0) syncAndTrim();
                return;
            }
            if (singleRowStateActive(entry, xfm)) return;
            if (entry.prefix_cache) |hc| {
                if (ask.flush_to_disk)
                    H.prefix.releaseLive(hc, m, "admission")
                else
                    H.prefix.discardLive(hc, m);
            }
            m.reset();
            syncAndTrim();
        }

        pub fn parkedStateBytes(entry: LoadedView) u64 {
            const xfm = entry.trunk orelse return 0;
            const m = H.modelOf(xfm) orelse return 0;
            if (!m.serves_requests and singleRowStateActive(entry, xfm)) return 0;
            return H.prefix.parkedBytes(m, entry.prefix_cache);
        }
    };
}

/// Shared plain and grouped-verify joined forward orchestration for block-drafter Cooler
/// architectures whose narrow/wide forward path wraps `GemmScope`, `expert_stream` forward
/// accounting, optional NAX LM-head override, and per-request logits block writes.
pub fn JoinedForward(comptime H: type) type {
    const ArenaHost = @import("tensor/plan/arena_host.zig").ArenaHost;
    const GemmScope = @import("sushi_trellis").linear.GemmScope;
    return struct {
        fn rowsIntoRequests(
            allocator: std.mem.Allocator,
            m: H.Model,
            joined: mlx.mlx_array,
            segs: []const H.Seg,
            s: mlx.mlx_stream,
        ) ![]mlx.mlx_array {
            const out = try allocator.alloc(mlx.mlx_array, segs.len);
            var made: usize = 0;
            errdefer {
                for (out[0..made]) |o| _ = mlx.mlx_array_free(o);
                allocator.free(out);
            }
            for (segs, 0..) |sg, i| {
                out[i] = try H.writeGroupBlock(m, sg.request, joined, @intCast(i), @intCast(i + 1), 1, s);
                made = i + 1;
            }
            return out;
        }

        pub fn forwardPlain(
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            m: H.Model,
            next_tokens: []const u32,
            reqs: []const H.Request,
            nax_ok: bool,
            _: ?*io_util.Stopwatch,
            forwarded: *bool,
        ) !PlainForwardRaw {
            const n = reqs.len;
            var segs: [max_rows]H.Seg = undefined;
            for (reqs, next_tokens, 0..) |req, t, i| {
                segs[i] = .{ .request = req, .id = t };
            }
            if (m.plans != null) {
                var narrow = try H.beginJoined(m, segs[0..n]);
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
                        break :blk_j try H.extendRows(m, segs[0..n]);
                    };
                    defer _ = mlx.mlx_array_free(joined);
                    break :blk try rowsIntoRequests(allocator, m, joined, segs[0..n], xfm.s);
                };
                errdefer {
                    for (out) |a| _ = mlx.mlx_array_free(a);
                    allocator.free(out);
                }
                try H.endJoined(&narrow, segs[0..n]);
                return .{ .out = out };
            }
            if (xfm.expert_stream) |engine| engine.beginForward();
            defer if (xfm.expert_stream) |engine| engine.finishForward(n);
            forwarded.* = true;
            const joined = blk_j: {
                const push_nax = if (nax_ok) m.pushRowsLmHeadNax(true) else null;
                defer if (push_nax) |p| p.end();
                break :blk_j try H.extendRows(m, segs[0..n]);
            };
            defer _ = mlx.mlx_array_free(joined);
            const out = try rowsOf(allocator, joined, n, xfm.s);
            return .{ .out = out };
        }

        pub fn forwardVerify(
            xfm: *Trunk,
            m: H.Model,
            reqs: []const H.Request,
            perm: []const usize,
            seg_ids: []const []const u32,
            total_rows: usize,
            nax_ok: bool,
            _: *const H.DraftScope,
            rollback_reset: *bool,
            views_out: []mlx.mlx_array,
        ) !mlx.mlx_array {
            const n = reqs.len;
            const use_narrow = m.plans != null;
            var groups: [max_rows]H.Group = undefined;
            for (0..n) |k| {
                const orig = perm[k];
                groups[k] = .{ .request = reqs[orig], .ids = seg_ids[orig] };
            }
            var narrow: ArenaHost.NarrowGuard = if (use_narrow) try H.beginJoinedGroups(m, groups[0..n]) else .{};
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
                    break :blk try H.extendGroups(m, groups[0..n]);
                };
                defer _ = mlx.mlx_array_free(joined);
                var start: usize = 0;
                for (groups[0..n], 0..) |g, k| {
                    const orig = perm[k];
                    const w_k = g.ids.len;
                    views_out[orig] = try H.writeGroupBlock(m, g.request, joined, @intCast(start), @intCast(start + w_k), w_k, xfm.s);
                    start += w_k;
                }
            }
            if (use_narrow) try H.endJoinedGroups(&narrow, groups[0..n]);
            return mlx.mlx_array_new();
        }
    };
}

/// Return type of `Traits.forwardPlain`.
pub const PlainForwardRaw = struct {
    out: []mlx.mlx_array,
    eval_ns: u64 = 0,
};

/// Return type of `Runtime(Traits).plainBatchedForwardTimed`.
pub const PlainForwardResult = struct {
    out: []mlx.mlx_array,
    plain_ns: u64,
};

/// Decision returned by optional `Traits.finalizeWidths`: either proceed to verify forward or
/// fall back to a plain joined tick with post-draft census accounting.
pub const FinalizeWidthsDecision = union(enum) {
    proceed,
    plain_fallback: struct {
        allow_plain: bool,
        template_cap_blocked: bool,
    },
};

/// RAII guard for `mlx.engine.setPassPhase` that unifies `verify_rows = total_rows -| active_slots`
/// semantics across DS4.1, Mistral-5, and future grouped-spec architectures for `insight` tracing.
pub const ScopedPassPhase = struct {
    prev: mlx.engine.PassPhase,

    pub fn makePhase(kind: mlx.engine.PassPhase.Kind, active_slots: usize, total_rows: usize) mlx.engine.PassPhase {
        const verify_rows: usize = switch (kind) {
            .mtp_verify, .decode_verify_mixed => total_rows -| active_slots,
            else => 0,
        };
        return .{
            .kind = kind,
            .active_slots = @intCast(active_slots),
            .total_rows = @intCast(total_rows),
            .verify_rows = @intCast(verify_rows),
        };
    }

    pub fn enter(kind: mlx.engine.PassPhase.Kind, active_slots: usize, total_rows: usize) ScopedPassPhase {
        return .{ .prev = mlx.engine.setPassPhase(makePhase(kind, active_slots, total_rows)) };
    }

    pub fn end(self: ScopedPassPhase) void {
        _ = mlx.engine.setPassPhase(self.prev);
    }
};

/// Shared prompt-lookup copy-drafting eligibility check for grouped ticks:
/// requires an exact layout, copy enabled, `.off`/`.log` diagnostics, no fixed-rows override
/// (`fixed_rows == null`), and at least `mtp_lookup.NGRAM - 1` tokens of context.
pub fn slotCopyEligible(gen: *const Generator, layout_exact: bool, fixed_rows: ?usize) bool {
    if (!layout_exact or !gen.drafter_copy or gen.opts.lookup_disabled) return false;
    if (gen.drafter_diag != .off and gen.drafter_diag != .log) return false;
    if (fixed_rows != null) return false;
    return gen.prompt_ids_owned.len + gen.generated_ids.items.len >= @import("mtp_lookup.zig").NGRAM - 1;
}

/// Options customizing `observeVerifySlot` telemetry across block drafters and MTP.
pub const ObserveVerifySlotOpts = struct {
    /// Update `gs.calib` on `.off`/`.log` diagnostics (false suppresses online calibration, e.g. under `test_seams`).
    update_calib: bool = true,
    /// Skip updating `gen.drafter_policy.group_accept_prior` when `slotForcesDraft(gen)` is true.
    skip_prior_if_forced: bool = false,
};

/// Shared post-verify slot telemetry for grouped block drafters and MTP:
/// updates `copy_accept` for pure copy slots (`conf_slice.len == 0`), updates `group_accept_prior`
/// and `gs.calib` for stage-drafted slots, and attributes copy-extended tail tokens past `conf_slice.len`.
pub fn observeVerifySlot(
    gs: *group_policy.GroupSchedState,
    gen: *Generator,
    conf_slice: []const f32,
    ids: []const u32,
    accepted: u32,
    opts: ObserveVerifySlotOpts,
) void {
    const verified_drafts = ids.len -| 1;
    if (verified_drafts == 0) return;
    if (conf_slice.len == 0) {
        gs.copy_accept.observe(verified_drafts, accepted);
        return;
    }
    const drafted_verified = @min(verified_drafts, conf_slice.len);
    const drafted_accepted: u32 = @min(accepted, @as(u32, @intCast(drafted_verified)));
    if (!opts.skip_prior_if_forced or !slotForcesDraft(gen)) {
        const trials = @min(drafted_accepted + 1, drafted_verified);
        gen.drafter_policy.observeGroupPrior(@floatFromInt(drafted_accepted), @floatFromInt(trials));
    }
    if (opts.update_calib and (gen.drafter_diag == .off or gen.drafter_diag == .log)) {
        group_policy.observeVerifyConf(gs, conf_slice[0..drafted_verified], drafted_accepted);
    }
    if (verified_drafts > drafted_verified and accepted >= drafted_verified) {
        gs.copy_accept.observe(verified_drafts - drafted_verified, accepted - @as(u32, @intCast(drafted_verified)));
    }
}

/// Options customizing `finalizePiecewiseWidths`.
pub const FinalizePiecewiseOpts = struct {
    /// Check predicted `draft_ms` overhead on streamed non-copy ticks when no `sunk_draft_ms` was paid.
    check_streamed_draft_overhead: bool = true,
    /// When non-null, sort `perm` by descending `final_rows` / `prob_slices` on `.proceed`.
    sort_perm: ?[]usize = null,
    /// Whether falling back to plain 1-row forward is allowed when no slot verifies.
    can_plain_fallback: bool = true,
};

/// Shared piecewise width finalizer for variable-width grouped speculation (DS4.1, Mistral-5,
/// and future TP2 models): prices sunk draft latency against plain fallback without mutating
/// measured `plain_ms[n]`, runs single- or two-cliff `allocateGroupWidthsPiecewise`, applies
/// streamed draft-overhead checks, triggers periodic `plain_gain` exploration probes, and
/// returns `.proceed` or `.plain_fallback`.
pub fn finalizePiecewiseWidths(
    gs: *group_policy.GroupSchedState,
    n: usize,
    cap: usize,
    any_forced: bool,
    min_rows_slot: []const usize,
    max_rows_slot: []const usize,
    prob_slices: []const []const f32,
    final_rows: []usize,
    opts: FinalizePiecewiseOpts,
) FinalizeWidthsDecision {
    // Both fallback and verify pay the completed draft. Keep the measured plain baseline intact.
    var allocation = gs.cost;
    const paid = std.math.isFinite(allocation.sunk_draft_ms) and allocation.sunk_draft_ms > 0;
    if (paid and n > 0 and n <= max_rows) allocation.plain_ms[n] = gs.cost.plainAt(n) + allocation.sunk_draft_ms;
    // When a resident piecewise model has learned a shallower pair-fitted wide slope than its narrow
    // plain-to-verify average (`wide_row_ms < row_ms`), narrow `row_ms` includes fixed verify-entry
    // overhead; use `allocateFreeWidths`'s intercept split so profitable narrow rounds do not false-abort.
    if (!allocation.stream_mode and n < allocation.cliff_rows and allocation.row_samples > 0 and
        allocation.wide_slope_samples > 0 and std.math.isFinite(allocation.wide_row_ms) and
        allocation.wide_row_ms > 0.0 and allocation.wide_row_ms < allocation.row_ms)
    {
        var split_census: group_policy.AllocCensus = .{};
        allocateFreeWidths(&gs.cost, n, cap, min_rows_slot, max_rows_slot, prob_slices, final_rows, &split_census, null);
    } else {
        group_policy.allocateGroupWidthsPiecewise(
            &allocation,
            n,
            cap,
            min_rows_slot,
            max_rows_slot,
            prob_slices,
            final_rows,
        );
    }
    var any_verify = false;
    for (final_rows[0..n]) |w| {
        if (w >= 2) {
            any_verify = true;
            break;
        }
    }
    // Charge predicted draft overhead only when no completed draft was timed.
    if (opts.check_streamed_draft_overhead and any_verify and !paid and gs.cost.stream_mode and !any_forced and !gs.tick_all_copy and gs.cost.plainReady(n) and gs.cost.verifyReady()) {
        if (!group_policy.allocationBeatsPlainWithDraft(&gs.cost, n, final_rows[0..n], prob_slices, gs.cost.draft_ms)) {
            @memset(final_rows[0..n], 1);
            any_verify = false;
        }
    }
    if (any_verify) {
        if (opts.sort_perm) |perm| group_policy.sortPermByDesired(n, final_rows, prob_slices, perm);
        gs.resetPlainGain();
        return .proceed;
    }
    if (comptime !build_options.test_seams) {
        if (!any_forced and n > 0 and n <= max_rows and gs.gates[n].mode != .plain and
            gs.maybeProbePlainGain(n, cap, max_rows_slot, prob_slices, final_rows))
        {
            if (opts.sort_perm) |perm| group_policy.sortPermByDesired(n, final_rows, prob_slices, perm);
            return .proceed;
        }
    }
    if (opts.can_plain_fallback) {
        return .{ .plain_fallback = .{
            .allow_plain = !build_options.test_seams and !any_forced,
            .template_cap_blocked = false,
        } };
    }
    return .proceed;
}

/// Whether a plain 1-row slot in a grouped verify tick can safely fuse its sampling into
/// `evalGroupVerdictsWithPlain` (inside the same `beginSample` + single `mlx_eval` scope):
/// requires an active generator, no grammar constraint or logprob request, and (on Cooler planned
/// narrow arenas) no active history penalties outside `sample_arena.recordGroupedVerdicts`'s envelope.
pub fn canFusePlainSlot(slot: *const Slot, planned: bool) bool {
    const gen = slot.decodeStateConst() orelse return false;
    if (gen.sampling.constraint != null or slot.top_logprobs != null or gen.top_logprobs != null) return false;
    if (planned and sampler.penaltyActive(gen.sampling) and gen.generated_ids.items.len > 0) return false;
    return true;
}

/// Whether fusing `total_slots` verifying + plain slots into one `beginSample` narrow execution stays
/// within `sample_arena.recordGroupedVerdicts`'s probed simultaneous-slot envelope (`cap >= 4` and
/// `total_slots <= cap / 2` on planned loads; always allowed on unplanned loads up to `max_rows`).
pub fn plainFusionAllowed(planned: bool, cap: usize, total_slots: usize) bool {
    if (total_slots == 0 or total_slots > max_rows) return false;
    if (!planned) return true;
    return cap >= 4 and total_slots <= cap / 2;
}

/// Whether a grouped tick's verify observation can be fed now: only a tick that returns no plain slot can,
/// since any kept plain row is emitted by `decode_tick` after the tick.
pub fn verifyTickObsImmediate(kept: usize) bool {
    return kept == 0;
}

/// Gives a joined verify's rows their cache-bias shifts, slot after slot in the forward's order.
fn armRowBias(xfm: *Trunk, perm: []const usize, final_rows: []const usize, prob_slices: []const []const f32) ?*BiasController {
    const bias = arch_cooler.cacheBiasCtrl(xfm) orelse return null;
    for (perm) |orig| bias.armRows(final_rows[orig], prob_slices[orig]);
    return bias;
}

/// Comptime-parameterized grouped-speculation runtime shared across block-drafter architectures.
///
/// Required `Traits` declarations:
/// - Types & constants: `Model`, `Request`, `Rounds`, `DraftScope`, `cost_policy`, `joined_rows_min`,
///   `deferred_tick_obs`, `uniform_widths_in_test`, `NoModelErr`, `NoRequestErr`, `NoGeneratorErr`, `RowsWidthErr`.
/// - Model / state queries: `modelOf`, `groupSched`, `requestOf`, `hasDrafter`, `groupsAllowed`,
///   `joinedCap`, `plainRowsCap`, `draftBlockLen`, `groupFitsCap`, `groupEligible`, `slotReadyToDraft`,
///   `lmHeadNaxEligible`, `hasOpenVerify`, `requestPos`, `samplePlanned`, `verdictStream`.
/// - Execution & rollback hooks: `resetRequest`, `dropGroupVerify`, `forwardPlain`, `draftGroup`,
///   `fillSlotBounds`, `beginGroupVerify`, `forwardVerify`, `finishGroupVerify`.
///
/// Optional `Traits` declarations:
/// - `forwardPlainSlots(allocator, xfm, m, batch, next_tokens, reqs, nax_ok, timer, forwarded) PlainForwardRaw`
/// - `onPlainForwardEnter(gs, n)`
/// - `finalizeWidths(m, gs, n, cap, any_forced, min_rows, max_rows, probs, desired_rows, perm, final_rows) FinalizeWidthsDecision`
/// - `onVerifyForwardEnter(gs, n, n_verifying, total_rows, perm, final_rows)`
/// - `onPlainSlotAfterDraft(gen, draft_idx, probs)`
/// - `beforePublishVerifySlot(slot, req)`
/// - `afterPublishVerifySlot(gs, slot, gen, tokens, conf_slice, ids, verdict)`
pub fn Runtime(comptime Traits: type) type {
    return struct {
        /// Encodes all verifying slots' verdicts lazily inside at most ONE `arch_cooler.beginSample` scope,
        /// waits ONCE via `mlx_eval`, reads all verdicts, frees every `LazyVerdict` (releasing narrow-arena
        /// allocations) before `run.end()`, and aborts `run` cleanly after `LazyVerdict` teardown on any error.
        pub fn evalGroupVerdicts(
            xfm: *Trunk,
            batch: []const *Slot,
            verify_slot_idx: []const usize,
            verify_logits: []const mlx.mlx_array,
            verify_ids: []const []const u32,
            planned: bool,
            verdicts_out: []Traits.Rounds.Verdict,
            accepteds_out: ?[]usize,
        ) !void {
            return evalGroupVerdictsWithPlain(
                xfm,
                batch,
                verify_slot_idx,
                verify_logits,
                verify_ids,
                &.{},
                &.{},
                planned,
                verdicts_out,
                accepteds_out,
                &.{},
            );
        }

        /// Encodes all verifying slots' verdicts AND any fused 1-row plain slots' draws lazily inside at
        /// most ONE `arch_cooler.beginSample` scope, waits ONCE via `mlx_eval` (eliminating the 3rd GPU
        /// sync behind `finishGroupVerify` on mixed ticks), reads all verdicts and plain token IDs, frees
        /// every lazy GPU handle before `run.end()`, and aborts `run` cleanly on any error.
        pub fn evalGroupVerdictsWithPlain(
            xfm: *Trunk,
            batch: []const *Slot,
            verify_slot_idx: []const usize,
            verify_logits: []const mlx.mlx_array,
            verify_ids: []const []const u32,
            plain_slot_idx: []const usize,
            plain_logits: []const mlx.mlx_array,
            planned: bool,
            verdicts_out: []Traits.Rounds.Verdict,
            accepteds_out: ?[]usize,
            plain_tokens_out: []i32,
        ) !void {
            const n_verifying = verify_slot_idx.len;
            const n_plain = plain_slot_idx.len;
            if (n_verifying == 0 and n_plain == 0) return;
            if (n_verifying + n_plain > max_rows or
                verify_logits.len < n_verifying or verify_ids.len < n_verifying or verdicts_out.len < n_verifying or
                plain_logits.len < n_plain or plain_tokens_out.len < n_plain)
            {
                return Traits.RowsWidthErr;
            }
            if (accepteds_out) |acc| if (acc.len < n_verifying) return Traits.RowsWidthErr;

            const run: arch_cooler.Sample = if (planned) blk: {
                var total_sample_rows: usize = 0;
                var any_sampled = false;
                var any_suppress = false;
                for (verify_slot_idx, 0..) |si, vi| {
                    if (verify_ids[vi].len == 0) return Traits.RowsWidthErr;
                    const gen = batch[si].decodeState() orelse return Traits.NoGeneratorErr;
                    total_sample_rows += verify_ids[vi].len;
                    if (!sampler.isGreedyTemperature(gen.sampling.temperature)) any_sampled = true;
                    if (gen.sampling.suppress_mask != null) any_suppress = true;
                }
                for (plain_slot_idx) |si| {
                    const gen = batch[si].decodeState() orelse return Traits.NoGeneratorErr;
                    total_sample_rows += 1;
                    if (!sampler.isGreedyTemperature(gen.sampling.temperature)) any_sampled = true;
                    if (gen.sampling.suppress_mask != null) any_suppress = true;
                }
                break :blk try arch_cooler.beginSample(xfm, .{
                    .entry = .verdict,
                    .rows = @intCast(total_sample_rows),
                    .grouped = true,
                    .suppress = any_suppress,
                    .greedy = !any_sampled,
                });
            } else .{ .xfm = xfm, .on = false };
            var run_done = !run.on;
            errdefer if (!run_done) run.fail();
            {
                var lvs: [max_rows]Traits.Rounds.LazyVerdict = @splat(.{});
                var lv_made: usize = 0;
                defer for (lvs[0..lv_made]) |*lv| lv.deinit();
                var plain_lazies: [max_rows]mlx.mlx_array = @splat(mlx.mlx_array_new());
                var plain_made: usize = 0;
                defer for (plain_lazies[0..plain_made]) |a| if (a.ctx != null) {
                    _ = mlx.mlx_array_free(a);
                };
                var lazy_arrs: [max_rows]mlx.mlx_array = undefined;
                var n_eval: usize = 0;
                for (verify_slot_idx, 0..) |si, vi| {
                    if (verify_ids[vi].len == 0) return Traits.RowsWidthErr;
                    const gen = batch[si].decodeState() orelse return Traits.NoGeneratorErr;
                    lvs[vi] = try Traits.Rounds.verdictBegin(Traits.Rounds.verdictInFor(gen, verify_logits[vi], verify_ids[vi], null));
                    lv_made = vi + 1;
                    lazy_arrs[n_eval] = lvs[vi].lazy();
                    n_eval += 1;
                }
                const plain_s = if (planned) Traits.verdictStream(xfm, xfm.outStream()) else Traits.verdictStream(xfm, xfm.s);
                for (plain_slot_idx, 0..) |si, pi| {
                    const gen = batch[si].decodeState() orelse return Traits.NoGeneratorErr;
                    const step = gen.stepFor(plain_logits[pi]);
                    plain_lazies[pi] = try sampler.sampleStep(std.heap.page_allocator, step, plain_s);
                    plain_made = pi + 1;
                    lazy_arrs[n_eval] = plain_lazies[pi];
                    n_eval += 1;
                }
                const eval_vec = mlx.mlx_vector_array_new_data(&lazy_arrs, n_eval);
                defer _ = mlx.mlx_vector_array_free(eval_vec);
                try mlx.check(mlx.mlx_eval(eval_vec));
                for (0..n_verifying) |vi| {
                    verdicts_out[vi] = try lvs[vi].read(verify_ids[vi][1..]);
                    if (accepteds_out) |acc| acc[vi] = verdicts_out[vi].accepted;
                }
                for (0..n_plain) |pi| {
                    var tok: i32 = 0;
                    try mlx.check(mlx.mlx_array_item_int32(&tok, plain_lazies[pi]));
                    plain_tokens_out[pi] = tok;
                }
            }
            if (!run_done) {
                run_done = true;
                try run.end();
            }
        }

        /// Resets every request in a batch and zeroes `ctx.cache.step` after a forward error.
        pub fn resetAllSlotsOnError(
            m: Traits.Model,
            ctxs: []const *ForwardCtx,
            reqs: []const Traits.Request,
        ) void {
            for (ctxs, reqs) |ctx, req| {
                Traits.resetRequest(m, req);
                ctx.cache.step = 0;
            }
        }

        /// Drops every open verify snapshot/mark on `groupForward` failure; once forward has touched state
        /// (`rollback_reset`), resets plain slots unconditionally (even when `pos == ctx.cache.step`) and
        /// resets any verifying slot whose snapshot was already closed or whose state is desynced.
        pub fn unwindGroupForwardOnError(
            xfm: *Trunk,
            m: Traits.Model,
            ctxs: []const *ForwardCtx,
            reqs: []const Traits.Request,
            opened_ctxs: []const ?*ForwardCtx,
            rollback_reset: bool,
        ) void {
            for (ctxs, reqs, opened_ctxs) |ctx, req, maybe_ctx| {
                const had_verify = Traits.hasOpenVerify(req);
                if (maybe_ctx) |open_ctx| {
                    Traits.dropGroupVerify(xfm, open_ctx, rollback_reset);
                }
                if (rollback_reset) {
                    const pos = Traits.requestPos(req);
                    if (maybe_ctx == null or !had_verify or pos == null or pos.? != ctx.cache.step) {
                        Traits.resetRequest(m, req);
                        ctx.cache.step = 0;
                    }
                }
            }
        }

        /// Records plain-batch grouped census across `batch`, checking per-slot model readiness
        /// (`Traits.slotReadyToDraft`) when both `m_opt` and `ctxs_opt` are supplied, else delegating
        /// to `recordGroupPlainBatch` with `Traits.groupEligible`.
        pub fn recordPlainBatch(
            m_opt: ?Traits.Model,
            batch: []const *Slot,
            ctxs_opt: ?[]const *ForwardCtx,
            plain_ns: u64,
            reason: group_policy.PlainReason,
        ) void {
            if (m_opt) |m| if (ctxs_opt) |ctxs| {
                for (batch, ctxs) |slot, ctx| {
                    const gen = slot.decodeState() orelse continue;
                    if (!gen.drafter_on) continue;
                    const ready = if (Traits.requestOf(ctx)) |req|
                        Traits.slotReadyToDraft(m, gen, ctx, req)
                    else
                        false;
                    const slot_reason: group_policy.PlainReason = if (!ready) .ineligible else reason;
                    recordGroupPlainSlot(gen, plain_ns, slot_reason);
                }
                return;
            };
            recordGroupPlainBatch(batch, plain_ns, reason, Traits.groupEligible);
        }

        fn anySlotGroupable(m: Traits.Model, batch: []const *Slot, ctxs: []const *ForwardCtx) bool {
            for (batch, ctxs) |slot, ctx| {
                const gen = slot.decodeState() orelse continue;
                const req = Traits.requestOf(ctx) orelse continue;
                if (Traits.slotReadyToDraft(m, gen, ctx, req)) return true;
            }
            return false;
        }

        pub fn plainBatchedForwardTimed(
            sch: BatchCtx,
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            batch: []const *Slot,
            next_tokens: []const u32,
            ctxs: []const *ForwardCtx,
            observe_gate: bool,
            round_draft_ms: ?f64,
            epoch_moved: bool,
        ) !PlainForwardResult {
            return plainBatchedForwardTimedWithKind(sch, allocator, xfm, batch, next_tokens, ctxs, observe_gate, round_draft_ms, false, false, epoch_moved);
        }

        fn plainBatchedForwardTimedWithKind(
            sch: BatchCtx,
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            batch: []const *Slot,
            next_tokens: []const u32,
            ctxs: []const *ForwardCtx,
            observe_gate: bool,
            round_draft_ms: ?f64,
            lookup_plain: bool,
            predraft_plain: bool,
            epoch_moved: bool,
        ) !PlainForwardResult {
            const m = Traits.modelOf(xfm) orelse return Traits.NoModelErr;
            const n = ctxs.len;
            if (n == 0 or n > max_rows or n > Traits.plainRowsCap(m)) return Traits.RowsWidthErr;
            var reqs: [max_rows]Traits.Request = undefined;
            for (ctxs, 0..) |ctx, i| {
                reqs[i] = Traits.requestOf(ctx) orelse return Traits.NoRequestErr;
            }
            const gs = Traits.groupSched(xfm);
            gs.ensure(Traits.cost_policy, xfm.config.expert_resident);
            if (comptime @hasDecl(Traits, "onPlainForwardEnter")) {
                Traits.onPlainForwardEnter(gs, n);
            }
            const observe = observe_gate and !epoch_moved;
            var timer: io_util.Stopwatch = if (!Traits.deferred_tick_obs and observe) io_util.Stopwatch.init(sch.io) else undefined;
            var forwarded = false;
            errdefer if (forwarded) resetAllSlotsOnError(m, ctxs, reqs[0..n]);
            const nax_ok = batchAllowsLmHeadNax(Traits.lmHeadNaxEligible(m), batch, n);
            const prev_stream_fwd: u64 = if (!build_options.test_seams and !xfm.config.expert_resident)
                if (xfm.expert_stream) |engine| engine.breakdown().forward else 0
            else
                0;
            const raw = if (comptime @hasDecl(Traits, "forwardPlainSlots"))
                try Traits.forwardPlainSlots(
                    allocator,
                    xfm,
                    m,
                    batch,
                    next_tokens,
                    reqs[0..n],
                    nax_ok,
                    if (!Traits.deferred_tick_obs and observe) &timer else null,
                    &forwarded,
                )
            else
                try Traits.forwardPlain(
                    allocator,
                    xfm,
                    m,
                    next_tokens,
                    reqs[0..n],
                    nax_ok,
                    if (!Traits.deferred_tick_obs and observe) &timer else null,
                    &forwarded,
                );
            const plain_fill_ms: ?f64 = if (!build_options.test_seams and !xfm.config.expert_resident)
                if (xfm.expert_stream) |engine| blk: {
                    const bd = engine.breakdown();
                    break :blk if (bd.forward != prev_stream_fwd and bd.rows == n) @as(f64, @floatFromInt(bd.fill_ns)) / 1e6 else null;
                } else null
            else
                null;
            var plain_ns: u64 = 0;
            if (comptime Traits.deferred_tick_obs) {
                plain_ns = gs.estimatedPlainNs(n);
                if (observe) {
                    if (comptime !build_options.test_seams) {
                        gs.pending_tick_obs = .{ .plain = .{
                            .n = n,
                            .round_draft_ms = round_draft_ms,
                            .fill_ms = plain_fill_ms,
                            .lookup_plain = lookup_plain,
                            .predraft_plain = predraft_plain,
                            .epoch_moved = epoch_moved or anyEpochMoved(batch),
                        } };
                    }
                }
            } else {
                if (observe) {
                    plain_ns = raw.eval_ns;
                    if (comptime !build_options.test_seams) {
                        const ms: f64 = @as(f64, @floatFromInt(plain_ns)) / 1e6;
                        if (lookup_plain) {
                            gs.observePlainLookupWithFill(n, ms, plain_fill_ms, epoch_moved or anyEpochMoved(batch));
                        } else if (predraft_plain) {
                            gs.observePlainPredraft(n, ms, plain_fill_ms, epoch_moved or anyEpochMoved(batch));
                        } else {
                            gs.observePlainWithFill(n, ms, plain_fill_ms, round_draft_ms, epoch_moved or anyEpochMoved(batch));
                        }
                    }
                } else {
                    plain_ns = gs.estimatedPlainNs(n);
                }
            }
            for (ctxs, reqs[0..n]) |ctx, req| ctx.cache.step = Traits.requestPos(req).?;
            return .{ .out = raw.out, .plain_ns = plain_ns };
        }

        pub fn plainBatchedForward(
            sch: BatchCtx,
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            batch: []const *Slot,
            next_tokens: []const u32,
            ctxs: []const *ForwardCtx,
            observe_gate: bool,
            round_draft_ms: ?f64,
            epoch_moved: bool,
            reason: group_policy.PlainReason,
        ) ![]mlx.mlx_array {
            const res = try plainBatchedForwardTimed(sch, allocator, xfm, batch, next_tokens, ctxs, observe_gate, round_draft_ms, epoch_moved);
            if (Traits.hasDrafter(xfm) and reason != .none) {
                recordPlainBatch(Traits.modelOf(xfm), batch, ctxs, res.plain_ns, reason);
            }
            return res.out;
        }

        /// One grouped speculative decode tick over `batch`: checks capacity and cost gate, runs arch
        /// batched drafting, allocates verify rows via calibrated marginal-gain knapsack (with optional
        /// narrow template snapping), verifies all slots in one joined forward, evaluates all verifying
        /// verdicts in one batched `mlx_eval`, cuts back verifying slots, commits & publishes accepted
        /// blocks, and returns `[1, 1, vocab]` logits for remaining plain slots in compacted `batch.*`.
        fn observeZeroVerifyPlain(
            gs: *group_policy.GroupSchedState,
            n: usize,
            verify_ms: f64,
            draft_ms: f64,
            verify_fill_ms: ?f64,
            any_forced: bool,
            all_copy: bool,
            copy_only_gate: bool,
            moved: bool,
        ) void {
            if (!any_forced or copy_only_gate) {
                const lookup_plain = all_copy and !copy_only_gate;
                const round_draft_opt: ?f64 = if (all_copy or copy_only_gate) null else draft_ms;
                if (comptime Traits.deferred_tick_obs) {
                    // Every slot is plain: defer through `pending_tick_obs` so the observation lands after
                    // `decode_tick` samples and emits the rows.
                    gs.pending_tick_obs = .{ .plain = .{
                        .n = n,
                        .round_draft_ms = round_draft_opt,
                        .fill_ms = verify_fill_ms,
                        .lookup_plain = lookup_plain,
                        .epoch_moved = moved,
                    } };
                } else if (lookup_plain) {
                    gs.observePlainLookupWithFill(n, verify_ms, verify_fill_ms, moved);
                } else {
                    gs.observePlainWithFill(n, verify_ms, verify_fill_ms, round_draft_opt, moved);
                }
            } else {
                // Forced diagnostic tick (`any_forced and !copy_only_gate`): never pollute `plain_ms[n]`
                // (whose deferred total would include unsubtracted `draft_ms`), `EpisodeGate`, or gain streaks.
                gs.plain_gain_probed = false;
                gs.predraft_probed = false;
            }
        }

        /// Persistent inference-thread scratch owned by `GroupSchedState.scratch` (heap-allocated
        /// once on the first grouped tick and freed via `GroupSchedState.deinit`), keeping all
        /// `[max_rows]` arrays and `Traits.DraftScope` off the `groupForward` stack frame.
        const GroupScratch = struct {
            draft_scope: Traits.DraftScope,
            prob_buf: [max_rows][max_rows]f32,
            reqs: [max_rows]Traits.Request,
            wants_draft: [max_rows]bool,
            min_rows_slot: [max_rows]usize,
            max_rows_slot: [max_rows]usize,
            prob_slices: [max_rows][]const f32,
            desired_rows: [max_rows]usize,
            alloc_census: group_policy.AllocCensus,
            perm: [max_rows]usize,
            final_rows: [max_rows]usize,
            plain_ids: [max_rows][1]u32,
            seg_ids: [max_rows][]const u32,
            opened_ctxs: [max_rows]?*ForwardCtx,
            views: [max_rows]mlx.mlx_array,
            verify_slot_idx: [max_rows]usize,
            verify_reqs: [max_rows]Traits.Request,
            verify_ctxs: [max_rows]*ForwardCtx,
            slot_verify_idx: [max_rows]?usize,
            verify_heads: [max_rows]mlx.mlx_array,
            verify_logits: [max_rows]mlx.mlx_array,
            verify_ids: [max_rows][]const u32,
            plain_slot_idx: [max_rows]usize,
            plain_logits: [max_rows]mlx.mlx_array,
            slot_plain_idx: [max_rows]?usize,
            verdicts: [max_rows]Traits.Rounds.Verdict,
            accepteds: [max_rows]usize,
            plain_tokens: [max_rows]i32,
            results: [max_rows]Generator.DrafterStepResult,
            committed_confs: [max_rows][]const f32,
            predraft_flags: [max_rows]bool,

            fn destroyOpaque(raw: *anyopaque, alloc: std.mem.Allocator) void {
                const self: *GroupScratch = @ptrCast(@alignCast(raw));
                alloc.destroy(self);
            }
        };

        fn allocScratch(gs: *group_policy.GroupSchedState, allocator: std.mem.Allocator) !*GroupScratch {
            const p = try allocator.create(GroupScratch);
            gs.scratch = .{
                .ptr = p,
                .deinit_fn = GroupScratch.destroyOpaque,
                .allocator = allocator,
            };
            return p;
        }

        inline fn acquireScratch(gs: *group_policy.GroupSchedState, allocator: std.mem.Allocator) !*GroupScratch {
            if (gs.scratch.ptr) |raw| return @ptrCast(@alignCast(raw));
            return @call(.never_inline, allocScratch, .{ gs, allocator });
        }

        fn finishPlainFallbackAfterDraft(
            sch: BatchCtx,
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            gs: *group_policy.GroupSchedState,
            batch: []*Slot,
            next_tokens: []const u32,
            ctxs: []const *ForwardCtx,
            sc: *GroupScratch,
            n: usize,
            all_copy: bool,
            copy_only_gate: bool,
            draft_ns: u64,
            draft_ms: f64,
            epoch_moved: bool,
            allow_plain: bool,
            template_cap_blocked: bool,
        ) ![]mlx.mlx_array {
            for (batch, 0..) |slot, i| {
                if (slot.decodeState()) |gen| if (gen.drafter_on) {
                    const slot_is_copy = if (sc.draft_scope.slot_draft_idx[i]) |d|
                        (if (comptime @hasDecl(Traits.DraftScope, "isCopy")) sc.draft_scope.isCopy(d) else false)
                    else
                        false;
                    if (!slot_is_copy) {
                        if (sc.draft_scope.slot_draft_idx[i] != null and (gen.drafter_diag == .off or gen.drafter_diag == .log)) {
                            gen.drafter_policy.observeGroupPlainPrune();
                        }
                        if (gs.cost.stream_mode or (comptime @hasDecl(Traits, "resident_predraft") and Traits.resident_predraft)) {
                            if (comptime @hasDecl(Traits, "onPlainSlotAfterDraft")) {
                                Traits.onPlainSlotAfterDraft(gen, sc.draft_scope.slot_draft_idx[i], sc.prob_slices[i]);
                            }
                        }
                    }
                };
            }
            const lookup_plain = all_copy and !copy_only_gate;
            const res = try @call(.never_inline, plainBatchedForwardTimedWithKind, .{
                sch,
                allocator,
                xfm,
                batch,
                next_tokens,
                ctxs,
                allow_plain or copy_only_gate,
                @as(?f64, if (all_copy or copy_only_gate) null else draft_ms),
                lookup_plain,
                false,
                epoch_moved or anyEpochMoved(batch),
            });
            const predraft_slice: ?[]const bool = if (comptime @hasDecl(Traits.DraftScope, "predraftGated")) blk: {
                for (0..n) |i| sc.predraft_flags[i] = sc.draft_scope.predraftGated(i);
                break :blk sc.predraft_flags[0..n];
            } else null;
            recordGroupPlainPostDraftWithSuppression(
                batch,
                sc.draft_scope.slot_draft_idx[0..n],
                sc.max_rows_slot[0..n],
                sc.desired_rows[0..n],
                &sc.alloc_census,
                draft_ns + res.plain_ns,
                template_cap_blocked,
                if (copy_only_gate) sc.wants_draft[0..n] else null,
                predraft_slice,
            );
            return res.out;
        }

        fn finishZeroVerifyPlain(
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            gs: *group_policy.GroupSchedState,
            batch: []*Slot,
            ctxs: []const *ForwardCtx,
            sc: *GroupScratch,
            n: usize,
            cap: usize,
            planned: bool,
            fwd_anchor: mlx.mlx_array,
            verify_timer: *io_util.Stopwatch,
            draft_ns: u64,
            draft_ms: f64,
            verify_fill_ms: ?f64,
            any_forced: bool,
            all_copy: bool,
            copy_only_gate: bool,
            epoch_moved: bool,
        ) ![]mlx.mlx_array {
            var can_fuse_all = plainFusionAllowed(planned, cap, n);
            if (can_fuse_all) {
                for (batch, 0..) |slot, i| {
                    if (!canFusePlainSlot(slot, planned)) {
                        can_fuse_all = false;
                        break;
                    }
                    sc.plain_slot_idx[i] = i;
                    sc.plain_logits[i] = sc.views[i];
                }
            }
            if (can_fuse_all) {
                try @call(.never_inline, evalGroupVerdictsWithPlain, .{
                    xfm,
                    batch,
                    @as([]const usize, &.{}),
                    @as([]const mlx.mlx_array, &.{}),
                    @as([]const []const u32, &.{}),
                    sc.plain_slot_idx[0..n],
                    sc.plain_logits[0..n],
                    planned,
                    @as([]Traits.Rounds.Verdict, &.{}),
                    @as(?[]usize, null),
                    sc.plain_tokens[0..n],
                });
            } else {
                const eval_target = if (fwd_anchor.ctx != null) fwd_anchor else sc.views[0];
                try mlx.check(mlx.mlx_array_eval(eval_target));
            }
            const verify_ns = verify_timer.read();
            const out = try allocator.alloc(mlx.mlx_array, n);
            if (comptime !build_options.test_seams) {
                const verify_ms: f64 = @as(f64, @floatFromInt(verify_ns)) / 1e6;
                const moved = epoch_moved or anyEpochMoved(batch);
                observeZeroVerifyPlain(gs, n, verify_ms, draft_ms, verify_fill_ms, any_forced, all_copy, copy_only_gate, moved);
            }
            for (batch, ctxs, sc.reqs[0..n], 0..) |slot, ctx, req, i| {
                ctx.cache.step = Traits.requestPos(req).?;
                if (can_fuse_all) slot.setFusedSample(sc.plain_tokens[i]);
                out[i] = sc.views[i];
                sc.views[i] = mlx.mlx_array_new();
                if (slot.decodeState()) |gen| if (gen.drafter_on) {
                    const slot_is_copy = if (sc.draft_scope.slot_draft_idx[i]) |d|
                        (if (comptime @hasDecl(Traits.DraftScope, "isCopy")) sc.draft_scope.isCopy(d) else false)
                    else
                        false;
                    if (!slot_is_copy) {
                        if (sc.draft_scope.slot_draft_idx[i] != null and (gen.drafter_diag == .off or gen.drafter_diag == .log)) {
                            gen.drafter_policy.observeGroupPlainPrune();
                        }
                        if (comptime @hasDecl(Traits, "onPlainSlotAfterDraft")) {
                            Traits.onPlainSlotAfterDraft(gen, sc.draft_scope.slot_draft_idx[i], sc.prob_slices[i]);
                        }
                    }
                    gen.drafter_stats.group_refused_drafts += sc.alloc_census.refused_drafts[i];
                    gen.drafter_stats.group_refused_exp_tok += sc.alloc_census.refused_exp_tok[i];
                    const is_predraft_gated = if (comptime @hasDecl(Traits.DraftScope, "predraftGated")) sc.draft_scope.predraftGated(i) else false;
                    const plain_reason: group_policy.PlainReason = if (copy_only_gate and sc.wants_draft[i] and sc.draft_scope.slot_draft_idx[i] == null)
                        .gate
                    else if (is_predraft_gated and sc.draft_scope.slot_draft_idx[i] == null)
                        .gain
                    else
                        group_policy.classifyGroupPlain(sc.draft_scope.slot_draft_idx[i], sc.max_rows_slot[i], sc.alloc_census.cap_blocked_first_draft[i]);
                    recordGroupPlainSlot(gen, draft_ns + verify_ns, plain_reason);
                };
            }
            return out;
        }

        pub fn groupForward(
            sch: BatchCtx,
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            batch: *[]*Slot,
            next_tokens: []const u32,
            ctxs: []const *ForwardCtx,
        ) ![]mlx.mlx_array {
            const m = Traits.modelOf(xfm) orelse return Traits.NoModelErr;
            const gs = Traits.groupSched(xfm);
            gs.ensure(Traits.cost_policy, xfm.config.expert_resident);
            const n = ctxs.len;
            if (n == 0 or n > max_rows) return Traits.RowsWidthErr;
            const cap = Traits.joinedCap(xfm, m);
            const epoch_moved = anyEpochMoved(batch.*);

            if (!Traits.groupFitsCap(m, cap, n)) {
                const reason: group_policy.PlainReason = if (Traits.draftBlockLen(m) == 0) .ineligible else .cap;
                return @call(.never_inline, plainBatchedForward, .{
                    sch,
                    allocator,
                    xfm,
                    batch.*,
                    next_tokens,
                    ctxs,
                    false,
                    @as(?f64, null),
                    epoch_moved,
                    reason,
                });
            }

            const sc = try acquireScratch(gs, allocator);
            @memset(sc.wants_draft[0..n], false);
            var n_elig: usize = 0;
            var any_forced = false;
            for (batch.*, ctxs, 0..) |slot, ctx, i| {
                sc.reqs[i] = Traits.requestOf(ctx) orelse return Traits.NoRequestErr;
                const gen = slot.decodeState() orelse continue;
                if (!Traits.slotReadyToDraft(m, gen, ctx, sc.reqs[i])) continue;
                sc.wants_draft[i] = true;
                n_elig += 1;
                if (slotForcesDraft(gen)) any_forced = true;
            }
            if (n_elig == 0) {
                return @call(.never_inline, plainBatchedForward, .{ sch, allocator, xfm, batch.*, next_tokens, ctxs, false, @as(?f64, null), epoch_moved, group_policy.PlainReason.ineligible });
            }

            // Clear any stale `.plain` cooldown inherited from an earlier low-acceptance batch when batch
            // membership changes, while keeping the calibrated `serial_ms` baseline.
            gs.resetGateOnBatchChange(n, batchSignature(ctxs));
            const gate_plain = !build_options.test_seams and !any_forced and gs.gates[n].next() == .plain;
            // During `.plain` cooldown past its 3-tick `episode_reprice` window (never during `.probe` or ticks 1..3),
            // architectures with grouped copy-drafting still probe free context-copy matches without running the stage drafter.
            const copy_only_gate = gate_plain and gs.copyOnlyAllowedDuringPlain(n) and @hasDecl(Traits, "draftGroupWithCopy");
            if (gate_plain and !copy_only_gate) {
                return @call(.never_inline, plainBatchedForward, .{ sch, allocator, xfm, batch.*, next_tokens, ctxs, true, @as(?f64, null), epoch_moved, group_policy.PlainReason.gate });
            }

            gs.predraft_probed = false;
            gs.tick_all_copy = false;
            gs.tick_predraft_skip = false;
            sc.draft_scope.reset();
            defer sc.draft_scope.deinit();
            const draft_fallback = if (comptime @hasDecl(Traits, "draftGroupWithCopy"))
                try Traits.draftGroupWithCopy(sch, allocator, xfm, m, gs, batch.*, ctxs, sc.reqs[0..n], sc.wants_draft[0..n], cap, copy_only_gate, &sc.draft_scope)
            else
                try Traits.draftGroup(sch, xfm, m, gs, batch.*, ctxs, sc.reqs[0..n], sc.wants_draft[0..n], cap, &sc.draft_scope);
            if (draft_fallback) |fallback_reason| {
                const predraft_skip = gs.tick_predraft_skip and !copy_only_gate;
                gs.tick_predraft_skip = false;
                if (predraft_skip) {
                    const res = try @call(.never_inline, plainBatchedForwardTimedWithKind, .{
                        sch,
                        allocator,
                        xfm,
                        batch.*,
                        next_tokens,
                        ctxs,
                        true,
                        @as(?f64, null),
                        false,
                        true,
                        epoch_moved,
                    });
                    if (Traits.hasDrafter(xfm)) {
                        recordPlainBatch(Traits.modelOf(xfm), batch.*, ctxs, res.plain_ns, fallback_reason);
                    }
                    return res.out;
                }
                const reason: group_policy.PlainReason = if (copy_only_gate) .gate else fallback_reason;
                return @call(.never_inline, plainBatchedForward, .{
                    sch,
                    allocator,
                    xfm,
                    batch.*,
                    next_tokens,
                    ctxs,
                    copy_only_gate,
                    @as(?f64, null),
                    epoch_moved,
                    reason,
                });
            }
            const all_copy = if (comptime @hasDecl(Traits.DraftScope, "allCopy")) sc.draft_scope.allCopy() else false;
            gs.tick_all_copy = all_copy;
            const draft_ns = sc.draft_scope.draft_ns;
            const draft_ms: f64 = @as(f64, @floatFromInt(draft_ns)) / 1e6;

            // Allocate verify widths across all slots by calibrated confidence marginal gain (exact greedy knapsack).
            @memset(sc.min_rows_slot[0..n], 1);
            @memset(sc.max_rows_slot[0..n], 1);
            @memset(sc.prob_slices[0..n], &.{});
            @memset(sc.desired_rows[0..n], 1);
            Traits.fillSlotBounds(
                m,
                gs,
                batch.*,
                &sc.draft_scope,
                cap,
                n,
                sc.min_rows_slot[0..n],
                sc.max_rows_slot[0..n],
                &sc.prob_buf,
                sc.prob_slices[0..n],
                sc.desired_rows[0..n],
            );

            @memset(&sc.alloc_census.refused_drafts, 0);
            @memset(&sc.alloc_census.refused_exp_tok, 0);
            @memset(&sc.alloc_census.cap_blocked_first_draft, false);
            if (comptime !(Traits.uniform_widths_in_test and build_options.test_seams)) {
                if (comptime @hasDecl(Traits, "allocateWidths")) {
                    Traits.allocateWidths(&gs.cost, n, cap, sc.min_rows_slot[0..n], sc.max_rows_slot[0..n], sc.prob_slices[0..n], sc.desired_rows[0..n], &sc.alloc_census);
                } else group_policy.allocateGroupWidthsWithCensus(
                    n,
                    cap,
                    gs.cost.plainAt(n),
                    gs.cost.row_ms,
                    sc.min_rows_slot[0..n],
                    sc.max_rows_slot[0..n],
                    sc.prob_slices[0..n],
                    sc.desired_rows[0..n],
                    &sc.alloc_census,
                );
            }

            for (0..n) |i| {
                sc.perm[i] = i;
                sc.final_rows[i] = sc.desired_rows[i];
            }
            if (comptime @hasDecl(Traits, "finalizeWidths")) {
                switch (Traits.finalizeWidths(
                    m,
                    gs,
                    n,
                    cap,
                    any_forced,
                    sc.min_rows_slot[0..n],
                    sc.max_rows_slot[0..n],
                    sc.prob_slices[0..n],
                    sc.desired_rows[0..n],
                    sc.perm[0..n],
                    sc.final_rows[0..n],
                )) {
                    .proceed => {},
                    .plain_fallback => |fb| {
                        return @call(.never_inline, finishPlainFallbackAfterDraft, .{
                            sch,
                            allocator,
                            xfm,
                            gs,
                            batch.*,
                            next_tokens,
                            ctxs,
                            sc,
                            n,
                            all_copy,
                            copy_only_gate,
                            draft_ns,
                            draft_ms,
                            epoch_moved,
                            fb.allow_plain,
                            fb.template_cap_blocked,
                        });
                    },
                }
            }

            @memset(sc.opened_ctxs[0..n], null);
            var rollback_reset = false;
            errdefer unwindGroupForwardOnError(xfm, m, ctxs, sc.reqs[0..n], sc.opened_ctxs[0..n], rollback_reset);

            var total_rows: usize = 0;
            var n_verifying_pre: usize = 0;
            for (0..n) |k| {
                const orig = sc.perm[k];
                const w_k = sc.final_rows[orig];
                if (w_k >= 2) {
                    const d = sc.draft_scope.slot_draft_idx[orig].?;
                    const ids = sc.draft_scope.idsFor(d)[0..w_k];
                    try Traits.beginGroupVerify(xfm, ctxs[orig], ids);
                    sc.opened_ctxs[orig] = ctxs[orig];
                    sc.seg_ids[orig] = ids;
                    n_verifying_pre += 1;
                } else {
                    sc.plain_ids[orig] = .{next_tokens[orig]};
                    sc.seg_ids[orig] = &sc.plain_ids[orig];
                }
                total_rows += w_k;
            }

            if (comptime @hasDecl(Traits, "onVerifyForwardEnter")) {
                Traits.onVerifyForwardEnter(gs, n, n_verifying_pre, total_rows, sc.perm[0..n], sc.final_rows[0..n]);
            }

            var verify_timer = io_util.Stopwatch.init(sch.io);
            @memset(sc.views[0..n], mlx.mlx_array_new());
            defer for (sc.views[0..n]) |*v| if (v.ctx != null) {
                _ = mlx.mlx_array_free(v.*);
                v.* = mlx.mlx_array_new();
            };
            const nax_ok = batchAllowsLmHeadNax(Traits.lmHeadNaxEligible(m), batch.*, total_rows);
            const prev_stream_fwd: u64 = if (!build_options.test_seams and !xfm.config.expert_resident)
                if (xfm.expert_stream) |engine| engine.breakdown().forward else 0
            else
                0;
            const row_bias = armRowBias(xfm, sc.perm[0..n], sc.final_rows[0..n], sc.prob_slices[0..n]);
            errdefer if (row_bias) |b| b.disarmRows();
            const fwd_anchor = try Traits.forwardVerify(
                xfm,
                m,
                sc.reqs[0..n],
                sc.perm[0..n],
                sc.seg_ids[0..n],
                total_rows,
                nax_ok,
                &sc.draft_scope,
                &rollback_reset,
                sc.views[0..n],
            );
            if (row_bias) |b| b.disarmRows();
            defer _ = mlx.mlx_array_free(fwd_anchor);
            // Capture streamed SSD fill telemetry for this exact verify forward before any post-verify
            // work runs (strictly null on full-resident loads).
            const verify_fill_ms: ?f64 = if (!build_options.test_seams and !xfm.config.expert_resident)
                if (xfm.expert_stream) |engine| blk: {
                    const bd = engine.breakdown();
                    break :blk if (bd.forward != prev_stream_fwd and bd.rows == total_rows) @as(f64, @floatFromInt(bd.fill_ns)) / 1e6 else null;
                } else null
            else
                null;

            // If confidence pruning kept every slot at 1 row, fuse plain sampling into one eval when allowed
            // (eliminating the second GPU wait in `decode_tick`), else evaluate once and return plain views.
            const planned = Traits.samplePlanned(m, &sc.draft_scope);
            if (n_verifying_pre == 0) {
                return @call(.never_inline, finishZeroVerifyPlain, .{
                    allocator,
                    xfm,
                    gs,
                    batch.*,
                    ctxs,
                    sc,
                    n,
                    cap,
                    planned,
                    fwd_anchor,
                    &verify_timer,
                    draft_ns,
                    draft_ms,
                    verify_fill_ms,
                    any_forced,
                    all_copy,
                    copy_only_gate,
                    epoch_moved,
                });
            }

            // Phase 1: evaluate ALL verifying slots' verdicts AND any fusable plain slots' 1-row draws
            // in one GPU wait before any state cutback or async `finishGroupVerify` work queues.
            @memset(sc.slot_verify_idx[0..n], null);
            @memset(sc.verify_heads[0..n], mlx.mlx_array_new());
            defer for (sc.verify_heads[0..n]) |*h| if (h.ctx != null) {
                _ = mlx.mlx_array_free(h.*);
                h.* = mlx.mlx_array_new();
            };
            var n_verifying: usize = 0;

            @memset(sc.slot_plain_idx[0..n], null);
            var n_plain_cand: usize = 0;

            for (batch.*, 0..) |slot, orig| {
                const w = sc.final_rows[orig];
                if (w < 2) {
                    if (canFusePlainSlot(slot, planned)) {
                        sc.slot_plain_idx[orig] = n_plain_cand;
                        sc.plain_slot_idx[n_plain_cand] = orig;
                        sc.plain_logits[n_plain_cand] = sc.views[orig];
                        n_plain_cand += 1;
                    }
                    continue;
                }
                const gen = slot.decodeState() orelse return Traits.NoGeneratorErr;
                const cut = Traits.Rounds.roundRows(gen, sc.seg_ids[orig], w);
                if (cut < w) {
                    const vocab = mlx.getShape(sc.views[orig])[2];
                    const verdict_s = Traits.verdictStream(xfm, xfm.outStream());
                    try mlx.check(mlx.mlx_slice(&sc.verify_heads[n_verifying], sc.views[orig], &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(cut), vocab }, 3, &[_]c_int{ 1, 1, 1 }, 3, verdict_s));
                    sc.verify_logits[n_verifying] = sc.verify_heads[n_verifying];
                } else {
                    sc.verify_logits[n_verifying] = sc.views[orig];
                }
                sc.slot_verify_idx[orig] = n_verifying;
                sc.verify_slot_idx[n_verifying] = orig;
                sc.verify_reqs[n_verifying] = sc.reqs[orig];
                sc.verify_ctxs[n_verifying] = ctxs[orig];
                sc.verify_ids[n_verifying] = sc.seg_ids[orig][0..cut];
                n_verifying += 1;
            }

            const n_plain_fused: usize = if (n_plain_cand > 0 and plainFusionAllowed(planned, cap, n_verifying + n_plain_cand))
                n_plain_cand
            else
                0;
            if (n_plain_fused == 0) @memset(sc.slot_plain_idx[0..n], null);

            try @call(.never_inline, evalGroupVerdictsWithPlain, .{
                xfm,
                batch.*,
                sc.verify_slot_idx[0..n_verifying],
                sc.verify_logits[0..n_verifying],
                sc.verify_ids[0..n_verifying],
                sc.plain_slot_idx[0..n_plain_fused],
                sc.plain_logits[0..n_plain_fused],
                planned,
                sc.verdicts[0..n_verifying],
                @as(?[]usize, sc.accepteds[0..n_verifying]),
                sc.plain_tokens[0..n_plain_fused],
            });
            const verify_eval_ns = verify_timer.read();

            // Pre-allocate exact plain logits output before Phase 2 cuts so OOM rolls back cleanly while marks are open.
            const plain_n = n - n_verifying;
            const out = try allocator.alloc(mlx.mlx_array, plain_n);
            errdefer allocator.free(out);

            // Phase 2: cut back and commit kept rows across verifying requests.
            try Traits.finishGroupVerify(
                xfm,
                sc.verify_ctxs[0..n_verifying],
                sc.verify_reqs[0..n_verifying],
                sc.verify_slot_idx[0..n_verifying],
                sc.accepteds[0..n_verifying],
                &sc.draft_scope,
                sc.opened_ctxs[0..n],
            );
            const finish_ns = verify_timer.read();
            // Snapshot epoch_moved AFTER timed forward/eval/finish and BEFORE compaction overwrites `batch.*`.
            const post_epoch_moved = epoch_moved or anyEpochMoved(batch.*);

            // Phase 3: complete all fallible verdict commits before any irreversible publish or `batch.*` compaction.
            var committed: usize = 0;
            errdefer for (sc.results[0..committed]) |r| allocator.free(r.tokens);
            for (0..n_verifying) |vi| {
                const orig = sc.verify_slot_idx[vi];
                const slot = batch.*[orig];
                const gen = slot.decodeState() orelse return Traits.NoGeneratorErr;
                const d = sc.draft_scope.slot_draft_idx[orig].?;
                const ids = sc.verify_ids[vi];
                const full_conf = sc.draft_scope.confFor(d);
                const conf_slice = full_conf[0..@min(VerifyRows.fromUsize(ids.len).drafts().asUsize(), full_conf.len)];
                sc.committed_confs[vi] = conf_slice;
                const is_copy = if (comptime @hasDecl(Traits.DraftScope, "isCopy")) sc.draft_scope.isCopy(d) else false;
                const slot_draft_ns: u64 = if (is_copy) 0 else draft_ns;
                sc.results[vi] = if (comptime @hasDecl(Traits.Rounds, "commitGroupedVerdict"))
                    try Traits.Rounds.commitGroupedVerdict(gen, allocator, ids, conf_slice, sc.verdicts[vi], slot_draft_ns, finish_ns, .{
                        .is_copy = is_copy,
                        .group_slots = n,
                    })
                else
                    try Traits.Rounds.commitVerdict(gen, allocator, ids, conf_slice, sc.verdicts[vi], slot_draft_ns, finish_ns);
                committed = vi + 1;
            }

            // All fallible work is done; publish accepted blocks and compact plain slots infallibly.
            var total_tokens: u32 = 0;
            var kept: usize = 0;
            for (batch.*, ctxs, sc.reqs[0..n], 0..) |slot, ctx, req, orig| {
                const w = sc.final_rows[orig];
                ctx.cache.step = Traits.requestPos(req).?;
                if (slot.decodeState()) |gen| {
                    const is_predraft_gated = if (comptime @hasDecl(Traits.DraftScope, "predraftGated")) sc.draft_scope.predraftGated(orig) else false;
                    const suppression: group_policy.PlainReason = if (copy_only_gate and sc.wants_draft[orig])
                        .gate
                    else if (is_predraft_gated)
                        .gain
                    else
                        .none;
                    recordGroupSlotCensusWithSuppression(
                        gen,
                        sc.draft_scope.slot_draft_idx[orig],
                        sc.max_rows_slot[orig],
                        sc.desired_rows[orig],
                        w,
                        sc.prob_slices[orig],
                        sc.alloc_census.refused_drafts[orig],
                        sc.alloc_census.refused_exp_tok[orig],
                        sc.alloc_census.cap_blocked_first_draft[orig],
                        draft_ns + finish_ns,
                        suppression,
                    );
                }
                if (sc.slot_verify_idx[orig]) |vi| {
                    const gen = slot.decodeState().?;
                    if (!sampler.isGreedyTemperature(gen.sampling.temperature)) gen.sampling.draw +%= sc.verdicts[vi].accepted + 1;
                    const result = sc.results[vi];
                    defer allocator.free(result.tokens);
                    total_tokens += @intCast(result.tokens.len);
                    if (comptime @hasDecl(Traits, "beforePublishVerifySlot")) {
                        Traits.beforePublishVerifySlot(slot, req);
                    }
                    sch.publishSpeculativeBlock(slot, gen, result.tokens);
                    if (comptime @hasDecl(Traits, "afterPublishVerifySlot")) {
                        Traits.afterPublishVerifySlot(gs, slot, gen, result.tokens, sc.committed_confs[vi], sc.verify_ids[vi], sc.verdicts[vi]);
                    }
                    if (gen.drafter_diag == .off or gen.drafter_diag == .log) {
                        const slot_is_copy = if (sc.draft_scope.slot_draft_idx[orig]) |d|
                            (if (comptime @hasDecl(Traits.DraftScope, "isCopy")) sc.draft_scope.isCopy(d) else false)
                        else
                            false;
                        if (!slot_is_copy and sc.committed_confs[vi].len > 0) {
                            const verified_drafts = VerifyRows.fromUsize(sc.verify_ids[vi].len).drafts().asUsize();
                            const stage_verified = @min(verified_drafts, sc.committed_confs[vi].len);
                            const stage_accepted: u32 = @min(sc.verdicts[vi].accepted, @as(u32, @intCast(stage_verified)));
                            const pld_extended_full = verified_drafts > sc.committed_confs[vi].len and sc.verdicts[vi].accepted >= stage_verified;
                            gen.drafter_policy.observeGroupDraftOutcome(stage_accepted, pld_extended_full, gs.cost.allowShortDraftClamp(n));
                        }
                    }
                    _ = mlx.mlx_array_free(sc.views[orig]);
                    sc.views[orig] = mlx.mlx_array_new();
                } else {
                    if (slot.decodeState()) |gen| if (gen.drafter_on) {
                        const slot_is_copy = if (sc.draft_scope.slot_draft_idx[orig]) |d|
                            (if (comptime @hasDecl(Traits.DraftScope, "isCopy")) sc.draft_scope.isCopy(d) else false)
                        else
                            false;
                        if (!slot_is_copy) {
                            if (sc.draft_scope.slot_draft_idx[orig] != null and (gen.drafter_diag == .off or gen.drafter_diag == .log)) {
                                gen.drafter_policy.observeGroupPlainPrune();
                            }
                            if (comptime @hasDecl(Traits, "onPlainSlotAfterDraft")) {
                                Traits.onPlainSlotAfterDraft(gen, sc.draft_scope.slot_draft_idx[orig], sc.prob_slices[orig]);
                            }
                        }
                    };
                    if (sc.slot_plain_idx[orig]) |pi| slot.setFusedSample(sc.plain_tokens[pi]);
                    out[kept] = sc.views[orig];
                    sc.views[orig] = mlx.mlx_array_new();
                    batch.*[kept] = slot;
                    kept += 1;
                    total_tokens += 1;
                }
            }
            if (comptime !build_options.test_seams) {
                const verify_only_ms: f64 = @as(f64, @floatFromInt(verify_eval_ns)) / 1e6;
                const finish_overhead_ms: f64 = @max(0.0, @as(f64, @floatFromInt(finish_ns -| verify_eval_ns)) / 1e6);
                // All-copy (`draft_ms == 0`) and `.plain`-cooldown copy ticks update `GroupCost.row_ms` and
                // `finish_ms` and advance `EpisodeGate` clocks via `observeLookup` (without distorting DSpark's
                // `EpisodeGate.ms`/`tokens`/`window` or `cost.draft_ms`).
                const lookup_only = all_copy or copy_only_gate;
                var wide_draft = false;
                if (!lookup_only) {
                    for (0..n) |i| {
                        const d = sc.draft_scope.slot_draft_idx[i] orelse continue;
                        const slot_is_copy = if (comptime @hasDecl(Traits.DraftScope, "isCopy")) sc.draft_scope.isCopy(d) else false;
                        if (!slot_is_copy and sc.draft_scope.confFor(d).len > group_policy.default_block) {
                            wide_draft = true;
                            break;
                        }
                    }
                }
                if (comptime Traits.deferred_tick_obs) {
                    // Any kept plain slot emits its row in `decode_tick` after this tick: defer the observation
                    // through `pending_tick_obs` so the whole-tick wall time includes that emit.
                    if (verifyTickObsImmediate(kept)) {
                        gs.observeVerifyWithLookupFillWide(n, total_rows, draft_ms, verify_only_ms, finish_overhead_ms, verify_fill_ms, total_tokens, any_forced, lookup_only, wide_draft, post_epoch_moved);
                    } else {
                        gs.pending_tick_obs = .{ .verify = .{
                            .n = n,
                            .total_rows = total_rows,
                            .draft_ms = draft_ms,
                            .verify_only_ms = verify_only_ms,
                            .finish_overhead_ms = finish_overhead_ms,
                            .fill_ms = verify_fill_ms,
                            .pre_ns = draft_ns + finish_ns,
                            .total_tokens = total_tokens,
                            .any_forced = any_forced,
                            .lookup_only = lookup_only,
                            .wide_draft = wide_draft,
                            .epoch_moved = post_epoch_moved,
                        } };
                    }
                } else {
                    gs.observeVerifyWithLookupFillWide(n, total_rows, draft_ms, verify_only_ms, finish_overhead_ms, verify_fill_ms, total_tokens, any_forced, lookup_only, wide_draft, post_epoch_moved);
                }
            }
            batch.* = batch.*[0..kept];
            return out;
        }

        /// Top-level `arch/sched.batchedForward` dispatch: runs grouped speculation (`groupForward`) when
        /// enabled, eligible, and within row capacity, else plain joined rows (`plainBatchedForward`).
        pub fn batchedForward(
            sch: BatchCtx,
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            batch: *[]*Slot,
            next_tokens: []const u32,
            ctxs: []const *ForwardCtx,
            rope_offsets: []const u32,
            arm: sched.BatchArm,
            hidden_rows: ?*?[]mlx.mlx_array,
        ) ![]mlx.mlx_array {
            _ = .{ rope_offsets, arm, hidden_rows };
            const m = Traits.modelOf(xfm) orelse return Traits.NoModelErr;
            const gs = Traits.groupSched(xfm);
            gs.ensure(Traits.cost_policy, xfm.config.expert_resident);
            gs.pending_tick_obs = null;
            gs.plain_gain_probed = false;
            gs.predraft_probed = false;
            gs.tick_all_copy = false;
            gs.tick_predraft_skip = false;
            const n = ctxs.len;
            if (n < Traits.joined_rows_min or n > max_rows) return Traits.RowsWidthErr;
            const epoch_moved = anyEpochMoved(batch.*);
            if (Traits.groupsAllowed(xfm)) {
                const cap = Traits.joinedCap(xfm, m);
                const any_elig = anySlotGroupable(m, batch.*, ctxs);
                if (any_elig and Traits.groupFitsCap(m, cap, n)) {
                    return groupForward(sch, allocator, xfm, batch, next_tokens, ctxs);
                }
                const fallback_reason: group_policy.PlainReason = if (!any_elig or Traits.draftBlockLen(m) == 0) .ineligible else .cap;
                return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, null, epoch_moved, fallback_reason);
            }
            return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, null, epoch_moved, .none);
        }

        /// Completes deferred post-sample tick observation on architectures with `deferred_tick_obs`.
        pub fn observeBatchedTick(xfm: *Trunk, tick_ns: u64) void {
            const gs = Traits.groupSched(xfm);
            if (comptime build_options.test_seams) {
                gs.pending_tick_obs = null;
                return;
            }
            gs.completePendingTick(tick_ns);
        }
    };
}

const testing = std.testing;

const TestSlotBox = struct {
    cache: trunk_mod.KVCache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
    moe_seq_offset: usize = 0,
    request: ?sched.NativeRequest = null,
    ctx: ForwardCtx = undefined,
    legacy_gen: ?Generator = null,
    error_code: ?[]const u8 = null,
    cancelled: std.atomic.Value(bool) = .init(false),

    fn view(self: *TestSlotBox) Slot {
        return .{
            .raw = @ptrCast(self),
            .cache = &self.cache,
            .moe_seq_offset = &self.moe_seq_offset,
            .request = &self.request,
            .ctx = &self.ctx,
            .legacy_gen = &self.legacy_gen,
            .error_code = &self.error_code,
            .cancelled = &self.cancelled,
        };
    }
};

test "group_sched: allSlotsUnseededNonGreedy rejects NaN top_p, min_p, temperature, greedy, seeded, and degenerate configs" {
    var b0: TestSlotBox = .{};
    var b1: TestSlotBox = .{};
    var s0 = b0.view();
    var s1 = b1.view();
    var g0: Generator = undefined;
    g0.sampling = .{ .temperature = 0.8, .top_p = 0.95, .min_p = 0.05, .top_k = 40, .seed = null };
    const g1 = g0;
    s0.legacy_gen.* = g0;
    s1.legacy_gen.* = g1;

    const batch = [_]*Slot{ &s0, &s1 };
    try testing.expect(!allSlotsUnseededNonGreedy(&.{}));
    try testing.expect(allSlotsUnseededNonGreedy(&batch));

    // NaN top_p, min_p, and temperature must all be rejected (fixes NaN comparison bypass).
    s0.decodeState().?.sampling = .{ .temperature = 0.8, .top_p = std.math.nan(f32), .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.decodeState().?.sampling = .{ .temperature = 0.8, .min_p = std.math.nan(f32), .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.decodeState().?.sampling = .{ .temperature = std.math.nan(f32), .top_p = 0.95, .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.decodeState().?.sampling = .{ .temperature = std.math.inf(f32), .top_p = 0.95, .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));

    // Greedy, seeded, and degenerate top_k/top_p/min_p boundaries.
    s0.decodeState().?.sampling = .{ .temperature = 0.0, .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.decodeState().?.sampling = .{ .temperature = 0.8, .seed = 7 };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.decodeState().?.sampling = .{ .temperature = 0.8, .top_k = 1, .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.decodeState().?.sampling = .{ .temperature = 0.8, .top_p = 0.0, .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.decodeState().?.sampling = .{ .temperature = 0.8, .min_p = 1.0, .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));

    // Falls back to slot.sampling when decodeState() is null.
    s0.legacy_gen.* = null;
    s0.sampling = .{ .temperature = 0.7, .top_p = 0.9, .min_p = 0.0, .seed = null };
    try testing.expect(allSlotsUnseededNonGreedy(&batch));
    s0.sampling.top_p = std.math.nan(f32);
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.sampling = .{ .temperature = 0.7, .min_p = std.math.nan(f32), .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.sampling = .{ .temperature = std.math.nan(f32), .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
}

test "group_sched: a tick that keeps any plain slot defers its verify observation past decode_tick's emit" {
    // A tick returning no plain slot can feed `observeVerify` now; any kept plain slot (fused or not) is
    // emitted by `decode_tick` after the tick, so the observation must defer through `pending_tick_obs`.
    try testing.expect(verifyTickObsImmediate(0));
    try testing.expect(!verifyTickObsImmediate(1));
    try testing.expect(!verifyTickObsImmediate(3));
}

test "group_sched: routed NAX pre-check refuses gated, clamped, and narrow shared calls before any dtype query" {
    const exl3 = @import("sushi_trellis");
    const dp: exl3.policy.DecodePolicy = .{
        .eligible = true,
        .prepared = false,
        .pair_kind = .fused,
        .down_kind = .fused,
        .gated_mode = .fused,
        .group = 0,
        .pair_base_layout = .{ .funnel = true, .tiles = 1 },
        .down_base_layout = .{ .funnel = true, .tiles = 1 },
        .pair_layout = .{ .funnel = true, .tiles = 1 },
        .down_layout = .{ .funnel = true, .tiles = 1 },
        .pair_nsplit = 1,
        .shared_nax = false,
        .shared_pair_nsplit = 1,
        .shared_down_nsplit = 1,
        .shared_rows_span = 2,
        .shared_first = false,
        .routed_nax_prefill = true,
    };
    const pre = exl3.rate_groups.routedNaxPrecheck;
    // 17..32 rows unlock the sorted NAX chain for standalone, shared, and shared + expand.
    try testing.expect(pre(dp, 17, 17 * 6, 6, 7, false, false, false));
    try testing.expect(pre(dp, 17, 17 * 6, 6, 7, true, false, false));
    try testing.expect(pre(dp, 17, 17 * 6, 6, 7, true, false, true));
    // 1..16 rows keep the original standalone-only guard.
    try testing.expect(pre(dp, 16, 16 * 6, 6, 7, false, false, false));
    try testing.expect(!pre(dp, 16, 16 * 6, 6, 7, true, false, false));
    try testing.expect(!pre(dp, 16, 16 * 6, 6, 7, true, false, true));
    // A gate, a negative clamp, a slot-count mismatch, and expand without shared all stay on SIMD decode.
    try testing.expect(!pre(dp, 17, 17 * 6, 6, 7, true, true, true));
    try testing.expect(!pre(dp, 17, 17 * 6, 6, -7, true, false, true));
    try testing.expect(!pre(dp, 17, 17 * 6 - 1, 6, 7, true, false, true));
    try testing.expect(!pre(dp, 17, 17 * 6, 6, 7, false, false, true));
    // The policy's own routed-NAX gate still decides first.
    var off = dp;
    off.routed_nax_prefill = false;
    try testing.expect(!pre(off, 17, 17 * 6, 6, 7, false, false, false));
}

test "group_sched: batchAllowsLmHeadNax gates on model eligibility, NAX profile, > PROJECT_ROWS_MAX, and unseeded non-greedy slots" {
    const exl3 = @import("sushi_trellis");
    const prof = exl3.device.withProfile(exl3.device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
    defer prof.end();

    var b0: TestSlotBox = .{};
    var b1: TestSlotBox = .{};
    var s0 = b0.view();
    var s1 = b1.view();
    s0.sampling = .{ .temperature = 0.8, .top_p = 0.95, .seed = null };
    s1.sampling = .{ .temperature = 0.9, .top_p = 0.9, .seed = null };
    const batch = [_]*Slot{ &s0, &s1 };

    const thresh: usize = @intCast(exl3.project_rows.PROJECT_ROWS_MAX);
    try testing.expect(!batchAllowsLmHeadNax(true, &batch, thresh));
    try testing.expect(batchAllowsLmHeadNax(true, &batch, thresh + 1));
    try testing.expect(!batchAllowsLmHeadNax(false, &batch, thresh + 1));

    s1.sampling.top_p = std.math.nan(f32);
    try testing.expect(!batchAllowsLmHeadNax(true, &batch, thresh + 1));
}

test "group_sched: batchSignature is order-independent and distinguishes member generation changes" {
    var kv0 = try @import("kv_cache.zig").KVCache.init(testing.allocator, 0);
    defer kv0.deinit();
    var kv1 = try @import("kv_cache.zig").KVCache.init(testing.allocator, 0);
    defer kv1.deinit();
    var off0: usize = 0;
    var off1: usize = 0;
    var ctx0 = ForwardCtx{ .cache = &kv0, .moe_seq_offset = &off0, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .ssm_member_gen = 11 };
    var ctx1 = ForwardCtx{ .cache = &kv1, .moe_seq_offset = &off1, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .ssm_member_gen = 22 };

    const sig_ab = batchSignature(&.{ &ctx0, &ctx1 });
    const sig_ba = batchSignature(&.{ &ctx1, &ctx0 });
    try testing.expectEqual(sig_ab, sig_ba);
    try testing.expect(sig_ab != 0);

    // Changing generation ID produces a different signature.
    ctx1.ssm_member_gen = 23;
    try testing.expect(batchSignature(&.{ &ctx0, &ctx1 }) != sig_ab);

    // Zero generation ID falls back to context pointer address.
    ctx0.ssm_member_gen = 0;
    ctx1.ssm_member_gen = 0;
    const ptr_ab = batchSignature(&.{ &ctx0, &ctx1 });
    try testing.expectEqual(ptr_ab, batchSignature(&.{ &ctx1, &ctx0 }));
    try testing.expect(ptr_ab != batchSignature(&.{&ctx0}));
}

test "group_sched: anyEpochMoved detects any slot whose generator moved work epoch" {
    var b0: TestSlotBox = .{};
    var b1: TestSlotBox = .{};
    var s0 = b0.view();
    var s1 = b1.view();
    try testing.expect(!anyEpochMoved(&.{}));
    try testing.expect(!anyEpochMoved(&.{ &s0, &s1 }));

    var g0: Generator = undefined;
    g0.work_epoch = 1;
    g0.epoch_moved = false;
    g0.mtp_regime_clock = .{};
    g0.mtp_serial_clock = .{};
    g0.mtp_serial_warm = 0;
    g0.spec_round_prev_width = null;
    g0.spec_round_prev_width2 = null;
    s0.legacy_gen.* = g0;
    s1.legacy_gen.* = g0;
    try testing.expect(!anyEpochMoved(&.{ &s0, &s1 }));

    s1.decodeState().?.enterEpoch(2);
    try testing.expect(anyEpochMoved(&.{ &s0, &s1 }));
}

test "group_sched: rowsOf slices a 2D [n, vocab] logits array into n [1, 1, vocab] rows" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    const shape = [_]c_int{ 3, 2 };
    const joined = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(joined);

    const rows = try rowsOf(testing.allocator, joined, 3, s);
    defer {
        for (rows) |a| _ = mlx.mlx_array_free(a);
        testing.allocator.free(rows);
    }
    try testing.expectEqual(@as(usize, 3), rows.len);
    for (rows, 0..) |r, i| {
        try mlx.check(mlx.mlx_array_eval(r));
        const sh = mlx.getShape(r);
        try testing.expectEqualSlices(c_int, &.{ 1, 1, 2 }, sh);
        const ptr = mlx.mlx_array_data_float32(r).?;
        try testing.expectEqual(data[i * 2], ptr[0]);
        try testing.expectEqual(data[i * 2 + 1], ptr[1]);
    }
}

test "group_sched: slotWantsGroupDraft, recordGroupPlainBatch, and recordGroupSlotCensus classify plain reasons accurately" {
    var gen_a: Generator = undefined;
    gen_a.drafter_on = true;
    gen_a.max_tokens = 32;
    gen_a.completion_tokens = 0;
    gen_a.drafter_diag = .off;
    gen_a.drafter_policy = .{};
    gen_a.drafter_stats = .{};

    var gen_b = gen_a;
    gen_b.drafter_policy.range.max_rows = 1;

    try testing.expect(slotWantsGroupDraft(&gen_a, true));
    try testing.expect(!slotWantsGroupDraft(&gen_a, false));
    try testing.expect(!slotWantsGroupDraft(&gen_b, true));

    const alwaysEligible = struct {
        fn f(_: *const Generator) bool {
            return true;
        }
    }.f;
    var ba: TestSlotBox = .{};
    var bb: TestSlotBox = .{};
    var s_a = ba.view();
    var s_b = bb.view();
    s_a.legacy_gen.* = gen_a;
    s_b.legacy_gen.* = gen_b;
    recordGroupPlainBatch(&.{ &s_a, &s_b }, 5_000_000, .gate, alwaysEligible);
    try testing.expectEqual(@as(u64, 1), s_a.decodeState().?.drafter_stats.group_plain_gate);
    try testing.expectEqual(@as(u64, 1), s_b.decodeState().?.drafter_stats.group_plain_inelig);
    try testing.expectEqual(@as(u32, 0), s_a.decodeState().?.drafter_stats.rows_hist[1]);

    // Narrowed slot credits refused drafts and classifies narrowed plain slot as .cap.
    const probs = [_]f32{ 0.9, 0.8 };
    recordGroupSlotCensus(s_a.decodeState().?, 0, 3, 3, 1, &probs, 0, 0.0, false, 3_000_000);
    try testing.expectEqual(@as(u64, 2), s_a.decodeState().?.drafter_stats.group_refused_drafts);
    try testing.expectApproxEqAbs(@as(f64, 0.9 + 0.72), s_a.decodeState().?.drafter_stats.group_refused_exp_tok, 1e-6);
    try testing.expectEqual(@as(u64, 1), s_a.decodeState().?.drafter_stats.group_plain_cap);

    // Runtime.recordPlainBatch with non-null m_opt and null ctxs_opt falls back safely to recordGroupPlainBatch.
    const StubTraits = struct {
        pub const Model = u8;
        pub fn requestOf(_: *const ForwardCtx) ?u8 {
            return null;
        }
        pub fn slotReadyToDraft(_: Model, _: *const Generator, _: *const ForwardCtx, _: u8) bool {
            unreachable;
        }
        pub fn groupEligible(_: *const Generator) bool {
            return true;
        }
    };
    Runtime(StubTraits).recordPlainBatch(@as(u8, 1), &.{ &s_a, &s_b }, null, 2_000_000, .gain);
    try testing.expectEqual(@as(u64, 1), s_a.decodeState().?.drafter_stats.group_plain_gain);
    try testing.expectEqual(@as(u64, 2), s_b.decodeState().?.drafter_stats.group_plain_inelig);

    // Gated sibling during copy_only_gate (`draft_idx == null`, `gate_suppressed == true`) is classified as `.gate`, not `.ineligible`.
    const gate_before = s_a.decodeState().?.drafter_stats.group_plain_gate;
    const inelig_before = s_a.decodeState().?.drafter_stats.group_plain_inelig;
    recordGroupSlotCensusWithGate(s_a.decodeState().?, null, 1, 1, 1, &.{}, 0, 0.0, false, 2_000_000, true);
    try testing.expectEqual(gate_before + 1, s_a.decodeState().?.drafter_stats.group_plain_gate);
    try testing.expectEqual(inelig_before, s_a.decodeState().?.drafter_stats.group_plain_inelig);
    const census_empty: group_policy.AllocCensus = .{};
    recordGroupPlainPostDraftWithGate(&.{ &s_a, &s_b }, &.{ null, null }, &.{ 1, 1 }, &.{ 1, 1 }, &census_empty, 2_000_000, false, &.{ true, false });
    try testing.expectEqual(gate_before + 2, s_a.decodeState().?.drafter_stats.group_plain_gate);
    try testing.expectEqual(inelig_before, s_a.decodeState().?.drafter_stats.group_plain_inelig);
    try testing.expectEqual(@as(u64, 3), s_b.decodeState().?.drafter_stats.group_plain_inelig);
}

test "group_sched: allowsHostedNarrow, slotMaxDrafts, and finalizeTemplateWidths enforce arena, diag, and template bounds" {
    var box: TestSlotBox = .{};
    var slot = box.view();
    var gen: Generator = undefined;
    gen.drafter_on = true;
    gen.drafter_diag = .off;
    gen.drafter_copy_rows = null;
    gen.max_tokens = 20;
    gen.completion_tokens = 15;
    gen.drafter_policy = .{};
    gen.drafter_policy.range.max_rows = 6;
    slot.legacy_gen.* = gen;

    try testing.expect(allowsHostedNarrow(&slot.asConst(), true, true, true, 6));
    try testing.expect(!allowsHostedNarrow(&slot.asConst(), false, true, true, 6));
    try testing.expect(!allowsHostedNarrow(&slot.asConst(), true, false, true, 6));
    try testing.expect(!allowsHostedNarrow(&slot.asConst(), true, true, false, 6));
    slot.decodeState().?.drafter_copy_rows = 7;
    try testing.expect(!allowsHostedNarrow(&slot.asConst(), true, true, true, 6));
    slot.decodeState().?.drafter_copy_rows = 6;
    slot.decodeState().?.drafter_diag = .log;
    try testing.expect(!allowsHostedNarrow(&slot.asConst(), true, true, true, 6));
    slot.decodeState().?.drafter_on = false;
    try testing.expect(allowsHostedNarrow(&slot.asConst(), true, true, false, 6));

    // slotMaxDrafts caps by block_drafts, verify_rows_max - 1, cap - n, rem - 1, and diag/policy.
    gen.drafter_diag = .off;
    try testing.expectEqual(@as(usize, 4), slotMaxDrafts(&gen, 5, 6, 16, 2)); // rem=5 -> rem-1=4
    try testing.expectEqual(@as(usize, 3), slotMaxDrafts(&gen, 5, 4, 16, 2)); // verify_rows_max=4 -> 3
    try testing.expectEqual(@as(usize, 2), slotMaxDrafts(&gen, 5, 6, 4, 2)); // cap-n=2
    gen.drafter_diag = .{ .rows = 3 };
    try testing.expectEqual(@as(usize, 2), slotMaxDrafts(&gen, 5, 6, 16, 2)); // diag.rows=3 -> 2

    // slotMaxDraftsForGroup holds B=8 at 5 by default, widens to 8 on sustained bursts, honors diag/min_rows
    // overrides, and keeps B=5 unchanged.
    {
        var g8 = gen;
        g8.max_tokens = 256;
        g8.completion_tokens = 0;
        g8.drafter_diag = .off;
        g8.drafter_policy = @import("drafter_rows.zig").Policy.initWithPriors(.{}, 8, .{ .plain_ms = 14.5, .step_ms = 2.5, .draft_ms = 3.0 });
        const cost_res = group_policy.GroupCost.forLoad(.{
            .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5 },
            .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0 },
        }, true);
        // Default starts capped at 5 even when cap=64, block=8.
        try testing.expectEqual(@as(usize, 5), slotMaxDraftsForGroup(&g8, 8, 9, 64, 8, &cost_res));
        // Repeated misses never clamp resident B=8 down to 2 despite stale solo priors (3.0/14.5 >= 0.20).
        for (0..4) |_| g8.drafter_policy.observeGroupDraftOutcome(0, false, cost_res.allowShortDraftClamp(8));
        try testing.expectEqual(@as(usize, 5), slotMaxDraftsForGroup(&g8, 8, 9, 64, 8, &cost_res));
        // Single 5-accept stays at 5; 2nd consecutive 5-accept widens to 8.
        g8.drafter_policy.observeGroupDraftOutcome(5, false, cost_res.allowShortDraftClamp(8));
        try testing.expectEqual(@as(usize, 5), slotMaxDraftsForGroup(&g8, 8, 9, 64, 8, &cost_res));
        g8.drafter_policy.observeGroupDraftOutcome(5, false, cost_res.allowShortDraftClamp(8));
        try testing.expectEqual(@as(usize, 8), slotMaxDraftsForGroup(&g8, 8, 9, 64, 8, &cost_res));
        // Plain pruning drops back to 5 immediately.
        g8.drafter_policy.observeGroupPlainPrune();
        try testing.expectEqual(@as(usize, 5), slotMaxDraftsForGroup(&g8, 8, 9, 64, 8, &cost_res));
        // Explicit diag .rows=9 and .sweep bypass grouped ladder cap.
        g8.drafter_diag = .{ .rows = 9 };
        try testing.expectEqual(@as(usize, 8), slotMaxDraftsForGroup(&g8, 8, 9, 64, 8, &cost_res));
        g8.drafter_diag = .sweep;
        try testing.expectEqual(@as(usize, 8), slotMaxDraftsForGroup(&g8, 8, 9, 64, 8, &cost_res));
        // Explicit --mtp-max-depth 4 caps at 4; --mtp-min-depth 2 unlocks full 8.
        g8.drafter_diag = .off;
        g8.drafter_policy = @import("drafter_rows.zig").Policy.init(.{ .max = 4 }, 8);
        try testing.expectEqual(@as(usize, 4), slotMaxDraftsForGroup(&g8, 8, 9, 64, 8, &cost_res));
        g8.drafter_policy = @import("drafter_rows.zig").Policy.init(.{ .min = 2, .max = 8 }, 8);
        try testing.expectEqual(@as(usize, 8), slotMaxDraftsForGroup(&g8, 8, 9, 64, 8, &cost_res));
        // B=7 wide-block pack starts at 5, widens to 7 on 2x 5-accept, sustains on 6, drops on 5.
        g8.drafter_policy = @import("drafter_rows.zig").Policy.initWithPriors(.{}, 7, .{ .plain_ms = 14.5, .step_ms = 2.5, .draft_ms = 3.0 });
        try testing.expectEqual(@as(usize, 5), slotMaxDraftsForGroup(&g8, 7, 8, 64, 8, &cost_res));
        g8.drafter_policy.observeGroupDraftOutcome(5, false, cost_res.allowShortDraftClamp(8));
        g8.drafter_policy.observeGroupDraftOutcome(5, false, cost_res.allowShortDraftClamp(8));
        try testing.expectEqual(@as(usize, 7), slotMaxDraftsForGroup(&g8, 7, 8, 64, 8, &cost_res));
        g8.drafter_policy.observeGroupDraftOutcome(6, false, cost_res.allowShortDraftClamp(8));
        try testing.expectEqual(@as(usize, 7), slotMaxDraftsForGroup(&g8, 7, 8, 64, 8, &cost_res));
        g8.drafter_policy.observeGroupDraftOutcome(5, false, cost_res.allowShortDraftClamp(8));
        try testing.expectEqual(@as(usize, 5), slotMaxDraftsForGroup(&g8, 7, 8, 64, 8, &cost_res));
        // block_drafts <= 5 strictly matches slotMaxDrafts even when drafter_policy carries a wider range.
        g8.drafter_policy = @import("drafter_rows.zig").Policy.initWithPriors(.{}, 8, .{ .plain_ms = 14.5, .step_ms = 2.5, .draft_ms = 3.0 });
        g8.drafter_policy.draft_rung = 0;
        try testing.expectEqual(slotMaxDrafts(&g8, 5, 6, 16, 2), slotMaxDraftsForGroup(&g8, 5, 6, 16, 2, &cost_res));
    }

    // finalizeTemplateWidths snaps narrow widths onto the best template and falls back when none fits.
    var gs: group_policy.GroupSchedState = .{};
    gs.cost.row_ms = 2.0;
    var tpls: [2][max_rows]u16 = @splat(@splat(1));
    tpls[0][0] = 4;
    tpls[0][1] = 2;
    tpls[1][0] = 3;
    tpls[1][1] = 3;
    const p_hi = [_]f32{ 0.95, 0.90, 0.85 };
    const p_lo = [_]f32{ 0.20, 0.10 };
    const probs = [_][]const f32{ &p_lo, &p_hi };
    const desired = [_]usize{ 2, 4 };
    var perm = [_]usize{ 0, 1 };
    var final_rows = [_]usize{ 2, 4 };
    const dec = finalizeTemplateWidths(&gs, 2, 16, false, true, &tpls, &.{ 1, 1 }, &.{ 4, 4 }, &probs, &desired, &perm, &final_rows, null);
    try testing.expect(dec == .proceed);
    try testing.expectEqualSlices(usize, &.{ 1, 0 }, &perm);
    try testing.expectEqualSlices(usize, &.{ 2, 4 }, &final_rows);

    var perm2 = [_]usize{ 0, 1 };
    var final2 = [_]usize{ 1, 1 };
    const dec_plain = finalizeTemplateWidths(&gs, 2, 16, false, true, &tpls, &.{ 1, 1 }, &.{ 4, 4 }, &probs, &.{ 1, 1 }, &perm2, &final2, null);
    try testing.expect(dec_plain == .plain_fallback);
    try testing.expect(!dec_plain.plain_fallback.template_cap_blocked);

    // Narrow probe snapping honors narrow_templates and any_forced suppression.
    var gs_probe: group_policy.GroupSchedState = .{};
    gs_probe.cost.row_ms = 14.0;
    var narrow_tpls: [2][max_rows]u16 = @splat(@splat(1));
    narrow_tpls[0][0] = 3;
    narrow_tpls[0][1] = 3;
    narrow_tpls[0][2] = 1;
    narrow_tpls[1][0] = 2;
    narrow_tpls[1][1] = 1;
    narrow_tpls[1][2] = 1;
    const p_hi3 = [_]f32{ 0.75, 0.70, 0.65 };
    const probs3 = [_][]const f32{ &p_hi3, &p_hi3, &p_hi3 };
    const maxs3 = [_]usize{ 4, 4, 1 };
    const desired3 = [_]usize{ 1, 1, 1 };
    for (0..group_policy.GroupSchedState.plain_gain_probe_interval) |step| {
        var perm3 = [_]usize{ 0, 1, 2 };
        var final3 = [_]usize{ 1, 1, 1 };
        const d3 = finalizeTemplateWidths(&gs_probe, 3, 16, false, true, &narrow_tpls, &.{ 1, 1, 1 }, &maxs3, &probs3, &desired3, &perm3, &final3, null);
        if (step + 1 < group_policy.GroupSchedState.plain_gain_probe_interval) {
            try testing.expect(d3 == .plain_fallback);
            try testing.expectEqualSlices(usize, &.{ 1, 1, 1 }, &final3);
        } else {
            try testing.expect(d3 == .proceed);
            // Raw probe gives {3, 2, 1}, which snaps onto legal narrow template {3, 3, 1} rather than sparse {2, 1, 1}.
            try testing.expectEqualSlices(usize, &.{ 3, 3, 1 }, &final3);
            try testing.expect(gs_probe.plain_gain_probed);
        }
    }
    gs_probe.plain_gain_streak = group_policy.GroupSchedState.plain_gain_probe_interval - 1;
    var perm_f = [_]usize{ 0, 1, 2 };
    var final_f = [_]usize{ 1, 1, 1 };
    const dec_forced = finalizeTemplateWidths(&gs_probe, 3, 16, true, true, &narrow_tpls, &.{ 1, 1, 1 }, &maxs3, &probs3, &desired3, &perm_f, &final_f, null);
    try testing.expect(dec_forced == .plain_fallback);
    try testing.expectEqualSlices(usize, &.{ 1, 1, 1 }, &final_f);
}

test "group_sched: canFusePlainSlot and plainFusionAllowed enforce D97 slot-count and constraint/penalty gates" {
    const decode_constraints = @import("text_chat.zig").decode_constraints;
    var box: TestSlotBox = .{};
    var slot = box.view();
    try testing.expect(!canFusePlainSlot(&slot, false));
    try testing.expect(!canFusePlainSlot(&slot, true));

    var gen: Generator = undefined;
    gen.sampling = .{ .temperature = 0.6, .top_p = 1.0, .seed = null };
    gen.generated_ids = .empty;
    gen.top_logprobs = null;
    slot.legacy_gen.* = gen;
    defer slot.decodeState().?.generated_ids.deinit(testing.allocator);

    try testing.expect(canFusePlainSlot(&slot, false));
    try testing.expect(canFusePlainSlot(&slot, true));

    // Seeded and greedy slots are both fusable.
    slot.decodeState().?.sampling = .{ .temperature = 0.7, .top_p = 0.9, .seed = 123 };
    try testing.expect(canFusePlainSlot(&slot, true));
    slot.decodeState().?.sampling = .{ .temperature = 0.0 };
    try testing.expect(canFusePlainSlot(&slot, true));

    // top_logprobs (on slot or generator) and grammar constraints disqualify fusion.
    slot.top_logprobs = 5;
    try testing.expect(!canFusePlainSlot(&slot, false));
    try testing.expect(!canFusePlainSlot(&slot, true));
    slot.top_logprobs = null;
    slot.decodeState().?.top_logprobs = 5;
    try testing.expect(!canFusePlainSlot(&slot, false));
    try testing.expect(!canFusePlainSlot(&slot, true));
    slot.decodeState().?.top_logprobs = null;
    var dummy_constraint: decode_constraints.Constraint = undefined;
    slot.decodeState().?.sampling.constraint = &dummy_constraint;
    try testing.expect(!canFusePlainSlot(&slot, false));
    try testing.expect(!canFusePlainSlot(&slot, true));
    slot.decodeState().?.sampling.constraint = null;

    // Active penalty with generated history stays fusable when unplanned, disqualified on planned narrow arena.
    slot.decodeState().?.sampling = .{ .temperature = 0.7, .repeat_penalty = 1.1 };
    try testing.expect(canFusePlainSlot(&slot, true)); // empty history still OK
    try slot.decodeState().?.generated_ids.append(testing.allocator, 42);
    try testing.expect(canFusePlainSlot(&slot, false));
    try testing.expect(!canFusePlainSlot(&slot, true));

    // plainFusionAllowed enforces cap >= 4 and total_slots <= cap / 2 when planned.
    try testing.expect(!plainFusionAllowed(true, 32, 0));
    try testing.expect(!plainFusionAllowed(false, 32, 0));
    try testing.expect(!plainFusionAllowed(false, 32, max_rows + 1));
    try testing.expect(plainFusionAllowed(true, 32, 8));
    try testing.expect(plainFusionAllowed(true, 16, 8));
    try testing.expect(plainFusionAllowed(true, 4, 2));
    try testing.expect(!plainFusionAllowed(true, 4, 3));
    try testing.expect(!plainFusionAllowed(true, 2, 1));
    try testing.expect(plainFusionAllowed(false, 4, 3));
}

test "group_sched: evalGroupVerdictsWithPlain fuses verifying verdicts and greedy/seeded plain slots with bit-exact parity" {
    const drafter_round = @import("drafter_round.zig");
    const testTrunk = @import("test_support.zig").testTrunk;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const StubHooks = struct {
        pub fn verdictStream(_: *Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
            return st;
        }
        pub fn sampledDraws(sampling: sampler.SamplingParams, logits: mlx.mlx_array, rows: usize, st: mlx.mlx_stream) !mlx.mlx_array {
            const probs = try sampler.probsAllPositions(logits, sampling, st);
            defer _ = mlx.mlx_array_free(probs);
            const rows2d = try @import("spec_types.zig").verifyRows2d(probs, @intCast(rows - 1), st);
            defer _ = mlx.mlx_array_free(rows2d);
            const vocab = mlx.getShape(rows2d)[1];
            var draws: [8]mlx.mlx_array = undefined;
            var made: usize = 0;
            defer for (draws[0..made]) |d| {
                _ = mlx.mlx_array_free(d);
            };
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            for (0..rows) |j| {
                var row = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(row);
                const at: c_int = @intCast(j);
                try mlx.check(mlx.mlx_slice(&row, rows2d, &.{ at, 0 }, 2, &.{ at + 1, vocab }, 2, &.{ 1, 1 }, 2, st));
                var keyed = sampling;
                keyed.draw +%= j;
                draws[made] = try sampler.sampleFromProbsLazy(row, keyed, st);
                made += 1;
                _ = mlx.mlx_vector_array_append_value(vec, draws[j]);
            }
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, st));
            return out;
        }
    };
    const StubTraits = struct {
        pub const Rounds = drafter_round.Rounds(StubHooks);
        pub const RowsWidthErr = error.TestRowsWidth;
        pub const NoGeneratorErr = error.TestNoGen;
        pub fn verdictStream(_: *Trunk, st: mlx.mlx_stream) mlx.mlx_stream {
            return st;
        }
    };
    const Rt = Runtime(StubTraits);

    var xfm = testTrunk("deepseek_v41");
    xfm.s = s;

    const vocab: usize = 16;
    const v0_ids = [_]u32{ 1, 2, 3 };
    const v1_ids = [_]u32{ 4, 5 };

    // Build logits for 2 verifying slots (0: greedy 3 rows, 1: seeded 2 rows) and 2 plain slots (2: greedy 1 row, 3: seeded 1 row).
    var logits: [4]mlx.mlx_array = @splat(mlx.mlx_array_new());
    defer for (&logits) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    {
        var d0: [3 * 16]f32 = @splat(-5.0);
        d0[0 * vocab + 2] = 10.0;
        d0[1 * vocab + 3] = 10.0;
        d0[2 * vocab + 11] = 10.0;
        const sh0 = [_]c_int{ 1, 3, @intCast(vocab) };
        logits[0] = mlx.mlx_array_new_data(&d0, &sh0, 3, .float32);

        var d1: [2 * 16]f32 = @splat(0.1);
        d1[0 * vocab + 5] = 2.5;
        d1[1 * vocab + 9] = 1.8;
        const sh1 = [_]c_int{ 1, 2, @intCast(vocab) };
        logits[1] = mlx.mlx_array_new_data(&d1, &sh1, 3, .float32);

        var d2: [16]f32 = @splat(-4.0);
        d2[13] = 9.0;
        const sh2 = [_]c_int{ 1, 1, @intCast(vocab) };
        logits[2] = mlx.mlx_array_new_data(&d2, &sh2, 3, .float32);

        var d3: [16]f32 = @splat(0.2);
        d3[6] = 1.4;
        d3[7] = 1.5;
        d3[8] = 1.3;
        const sh3 = [_]c_int{ 1, 1, @intCast(vocab) };
        logits[3] = mlx.mlx_array_new_data(&d3, &sh3, 3, .float32);
    }

    var boxes: [4]TestSlotBox = .{ .{}, .{}, .{}, .{} };
    var slots: [4]Slot = undefined;
    for (&slots, &boxes, 0..) |*sl, *bx, si| {
        sl.* = bx.view();
        var g: Generator = undefined;
        g.xfm = &xfm;
        g.generated_ids = .empty;
        g.top_logprobs = null;
        g.sampling = switch (si) {
            0 => .{ .temperature = 0.0, .draw_root = 10 },
            1 => .{ .temperature = 0.8, .top_p = 0.9, .seed = 77, .draw_root = 20, .draw = 3 },
            2 => .{ .temperature = 0.0, .draw_root = 30 },
            else => .{ .temperature = 0.7, .top_p = 0.95, .top_k = 8, .seed = 99, .draw_root = 40, .draw = 5 },
        };
        sl.legacy_gen.* = g;
    }
    const batch = [_]*Slot{ &slots[0], &slots[1], &slots[2], &slots[3] };

    // Reference solo verdicts and solo plain sampleStep draws.
    const want_v0 = try StubTraits.Rounds.verdictOf(StubTraits.Rounds.verdictInFor(slots[0].decodeState().?, logits[0], &v0_ids, null));
    const want_v1 = try StubTraits.Rounds.verdictOf(StubTraits.Rounds.verdictInFor(slots[1].decodeState().?, logits[1], &v1_ids, null));
    var want_plain: [2]i32 = undefined;
    for ([_]usize{ 2, 3 }, 0..) |si, pi| {
        const lazy = try sampler.sampleStep(testing.allocator, slots[si].decodeState().?.stepFor(logits[si]), s);
        defer _ = mlx.mlx_array_free(lazy);
        try mlx.check(mlx.mlx_array_eval(lazy));
        try mlx.check(mlx.mlx_array_item_int32(&want_plain[pi], lazy));
    }

    // Fused single-eval execution for mixed verify + plain slots.
    var got_verdicts: [2]StubTraits.Rounds.Verdict = undefined;
    var got_accepteds: [2]usize = undefined;
    var got_plain: [2]i32 = undefined;
    try Rt.evalGroupVerdictsWithPlain(
        &xfm,
        &batch,
        &.{ 0, 1 },
        &.{ logits[0], logits[1] },
        &.{ &v0_ids, &v1_ids },
        &.{ 2, 3 },
        &.{ logits[2], logits[3] },
        false,
        &got_verdicts,
        &got_accepteds,
        &got_plain,
    );
    try testing.expectEqual(want_v0, got_verdicts[0]);
    try testing.expectEqual(want_v1, got_verdicts[1]);
    try testing.expectEqual(@as(usize, want_v0.accepted), got_accepteds[0]);
    try testing.expectEqual(@as(usize, want_v1.accepted), got_accepteds[1]);
    try testing.expectEqual(want_plain[0], got_plain[0]);
    try testing.expectEqual(want_plain[1], got_plain[1]);
    try testing.expectEqual(@as(i32, 13), got_plain[0]);

    // Plain-only fused execution (n_verifying == 0) matches solo draws identically.
    var plain_only: [2]i32 = undefined;
    try Rt.evalGroupVerdictsWithPlain(&xfm, &batch, &.{}, &.{}, &.{}, &.{ 2, 3 }, &.{ logits[2], logits[3] }, false, &.{}, null, &plain_only);
    try testing.expectEqualSlices(i32, &want_plain, &plain_only);

    // Bounds & missing-generator error paths reject cleanly.
    try expectError(error.TestRowsWidth, Rt.evalGroupVerdictsWithPlain(&xfm, &batch, &.{0}, &.{logits[0]}, &.{&v0_ids}, &.{2}, &.{logits[2]}, false, &got_verdicts, null, &.{}));
    slots[2].legacy_gen.* = null;
    try expectError(error.TestNoGen, Rt.evalGroupVerdictsWithPlain(&xfm, &batch, &.{0}, &.{logits[0]}, &.{&v0_ids}, &.{2}, &.{logits[2]}, false, &got_verdicts, null, &got_plain));
}

test "group_sched: streamed pre-draft gated slots classify as .gain (not .ineligible) in slot and post-draft census" {
    var gen_a: Generator = undefined;
    gen_a.drafter_on = true;
    gen_a.drafter_stats = .{};
    const gen_b = gen_a;

    // Mixed tick: slot A was pre-draft gated (draft_idx == null, suppression = .gain) -> .gain, not .ineligible.
    recordGroupSlotCensusWithSuppression(&gen_a, null, 1, 1, 1, &.{}, 0, 0.0, false, 63_000_000, .gain);
    try testing.expectEqual(@as(u64, 1), gen_a.drafter_stats.group_plain_gain);
    try testing.expectEqual(@as(u64, 0), gen_a.drafter_stats.group_plain_inelig);

    // Post-draft plain fallback with mixed copy_only_gate and predraft_gated slices.
    var ba: TestSlotBox = .{};
    var bb: TestSlotBox = .{};
    var s_a = ba.view();
    var s_b = bb.view();
    s_a.legacy_gen.* = gen_a;
    s_b.legacy_gen.* = gen_b;
    const census_empty: group_policy.AllocCensus = .{};
    recordGroupPlainPostDraftWithSuppression(
        &.{ &s_a, &s_b },
        &.{ null, null },
        &.{ 1, 1 },
        &.{ 1, 1 },
        &census_empty,
        63_000_000,
        false,
        null,
        &.{ true, false },
    );
    try testing.expectEqual(@as(u64, 2), s_a.decodeState().?.drafter_stats.group_plain_gain);
    try testing.expectEqual(@as(u64, 0), s_a.decodeState().?.drafter_stats.group_plain_inelig);
    try testing.expectEqual(@as(u64, 1), s_b.decodeState().?.drafter_stats.group_plain_inelig);
}

test "group_sched: forced zero-verify tick skips plain_ms/gate observation and clears probe flags" {
    const DeferredTraits = struct {
        pub const deferred_tick_obs = true;
    };
    const ImmediateTraits = struct {
        pub const deferred_tick_obs = false;
    };
    const DeferredRt = Runtime(DeferredTraits);
    const ImmediateRt = Runtime(ImmediateTraits);

    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(group_policy.CostPolicy.default, false);
    gs.cost.observePlain(2, 50.0);
    gs.plain_gain_streak = 3;
    gs.predraft_skip_streak = 4;
    gs.plain_gain_probed = true;
    gs.predraft_probed = true;

    // 1. Forced diagnostic tick (`any_forced=true, copy_only_gate=false`) on deferred runtime must NOT
    //    arm `pending_tick_obs` (which would feed unsubtracted `draft_ms` into `plain_ms[2]`), must keep
    //    `plain_gain_streak` / `predraft_skip_streak`, and must clear stale probe flags.
    DeferredRt.observeZeroVerifyPlain(&gs, 2, 60.0, 12.0, 1.0, true, false, false, false);
    try testing.expect(gs.pending_tick_obs == null);
    try testing.expectApproxEqAbs(@as(f64, 50.0), gs.cost.plain_ms[2], 1e-9);
    try testing.expectEqual(@as(u32, 3), gs.plain_gain_streak);
    try testing.expectEqual(@as(u32, 4), gs.predraft_skip_streak);
    try testing.expect(!gs.plain_gain_probed);
    try testing.expect(!gs.predraft_probed);

    // 2. Same guard on immediate runtime: `plain_ms[2]` and gate remain untouched.
    gs.plain_gain_probed = true;
    gs.predraft_probed = true;
    ImmediateRt.observeZeroVerifyPlain(&gs, 2, 120.0, 12.0, 1.0, true, false, false, false);
    try testing.expectApproxEqAbs(@as(f64, 50.0), gs.cost.plain_ms[2], 1e-9);
    try testing.expectEqual(@as(u32, 3), gs.plain_gain_streak);
    try testing.expect(!gs.plain_gain_probed);
    try testing.expect(!gs.predraft_probed);

    // 3. Normal non-forced tick still arms deferred observation with `round_draft_ms = draft_ms` (and null for all_copy).
    DeferredRt.observeZeroVerifyPlain(&gs, 2, 60.0, 7.5, 1.0, false, false, false, false);
    switch (gs.pending_tick_obs orelse return error.TestUnexpectedResult) {
        .plain => |p| {
            try testing.expectEqual(@as(usize, 2), p.n);
            try testing.expectEqual(@as(?f64, 7.5), p.round_draft_ms);
            try testing.expect(!p.lookup_plain);
        },
        else => return error.TestUnexpectedResult,
    }
    DeferredRt.observeZeroVerifyPlain(&gs, 2, 60.0, 7.5, 1.0, false, true, false, false);
    switch (gs.pending_tick_obs orelse return error.TestUnexpectedResult) {
        .plain => |p| {
            try testing.expectEqual(@as(?f64, null), p.round_draft_ms);
            try testing.expect(p.lookup_plain);
        },
        else => return error.TestUnexpectedResult,
    }
}

test "group_sched: template pricing respects the cliff and paid draft time" {
    var gs: group_policy.GroupSchedState = .{};
    gs.cost.plain_ms[2] = 10;
    gs.cost.row_ms = 1;
    gs.cost.wide_row_ms = 2;
    gs.cost.cliff_rows = 4;
    gs.cost.cliff_ms = 5;
    var templates: [2][max_rows]u16 = @splat(@splat(2));
    templates[1][0] = 3;
    const probs: [2][]const f32 = @splat(&.{ 1, 0.95 });
    var perm = [_]usize{ 0, 1 };
    var rows: [2]usize = undefined;
    var census: group_policy.AllocCensus = .{};
    for ([_]f64{ 0, 30 }, [_]usize{ 2, 3 }) |paid, first| {
        gs.cost.sunk_draft_ms = paid;
        var desired: [2]usize = undefined;
        allocateTemplateWidths(&gs.cost, 2, 5, &.{ 1, 1 }, &.{ 3, 3 }, &probs, &desired, &census);
        try std.testing.expectEqual([2]usize{ first, 2 }, desired);
        try std.testing.expectEqual(@as(u32, @intFromBool(paid > 0)), census.refused_drafts[1]);
        const decision = finalizeTemplateWidths(&gs, 2, 5, false, true, &templates, &.{ 1, 1 }, &.{ 3, 3 }, &probs, &desired, &perm, &rows, null);
        try std.testing.expect(decision == .proceed);
        try std.testing.expectEqual([2]usize{ first, 2 }, rows);
        try std.testing.expectEqual(@as(f64, 10), gs.cost.plainAt(2));
    }
}

test "group_sched: mixed copy and stage drafts keep ownership and confidence separate" {
    const Draft = struct {
        ids: []const u32,
        conf: []const f32,
        freed: *bool,
        pub fn deinit(self: *@This()) void {
            self.freed.* = true;
        }
    };
    var freed = false;
    var scope: BlockDraftScope(Draft) = .{};
    scope.copy_ids[0][0..2].* = .{ 8, 9 };
    scope.copy_len[0] = 2;
    scope.n_copy = 1;
    scope.blocks[1] = .{ .ids = &.{ 6, 7 }, .conf = &.{0.8}, .freed = &freed };
    scope.n_drafting = 2;
    try std.testing.expect(scope.isCopy(0) and !scope.allCopy());
    try std.testing.expectEqualSlices(u32, &.{ 8, 9 }, scope.idsFor(0));
    try std.testing.expectEqual(@as(usize, 0), scope.confFor(0).len);
    try std.testing.expectEqualSlices(f32, &.{0.8}, scope.confFor(1));
    scope.deinit();
    try std.testing.expect(freed);
}

test "group_sched: a joined verify's rows take the shifts of their own slot, in the forward's order" {
    var xfm = @import("test_support.zig").testTrunk("");
    _ = arch_cooler.fixtureHandle(&xfm);
    const rows = [_]usize{ 1, 2, 3 };
    const probs = [_][]const f32{ &.{}, &.{0.05}, &.{ 0.99, 0.99 } };
    try std.testing.expectEqual(@as(?*BiasController, null), armRowBias(&xfm, &.{ 2, 0, 1 }, &rows, &probs));
    var engine = @import("test_support.zig").testBiasedEngine(0.4);
    xfm.expert_stream = &engine;
    const bias = armRowBias(&xfm, &.{ 2, 0, 1 }, &rows, &probs).?;
    var d: [6]f32 = undefined;
    bias.rowDeltas(0.4, &d);
    for (d, [_]bool{ true, true, false, false, false, true }) |delta, up| try std.testing.expectEqual(up, delta > 0.5);
    try std.testing.expect(d[4] < 0.4);
}

test "group_sched: free widths preserve the piecewise allocation without template loss" {
    var gs: group_policy.GroupSchedState = .{};
    gs.cost.plain_ms[8] = 100;
    gs.cost.row_ms = 1;
    gs.cost.wide_row_ms = 1;
    gs.cost.cliff_rows = 16;
    gs.cost.cliff_ms = 1;
    const mins: [8]usize = @splat(1);
    const probs: [8][]const f32 = @splat(&.{ 1, 1, 1, 1, 1, 1, 1 });
    const maxs = [_]usize{ 1, 8, 2, 7, 3, 6, 1, 4 };
    for ([_]usize{ 16, 32 }) |cap| {
        var desired: [8]usize = undefined;
        var census: group_policy.AllocCensus = .{};
        allocateFreeWidths(&gs.cost, 8, cap, &mins, &maxs, &probs, &desired, &census, null);
        var perm = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
        var rows: [8]usize = @splat(1);
        const decision = finalizeTemplateWidths(&gs, 8, cap, false, false, &.{}, &mins, &maxs, &probs, &desired, &perm, &rows, null);
        try std.testing.expect(decision == .proceed);
        try std.testing.expectEqual(desired, rows);
        var total: usize = 0;
        for (rows, maxs, 0..) |w, limit, i| {
            try std.testing.expect(w >= 1 and w <= limit);
            total += w;
            if (cap == 32) try std.testing.expectEqual(@as(u32, 0), census.refused_drafts[i]);
        }
        try std.testing.expectEqual(cap, total);
    }
}

test "group_sched: free widths prioritize survival over equal shares" {
    var gs: group_policy.GroupSchedState = .{};
    gs.cost.plain_ms[2] = 100;
    gs.cost.row_ms = 1;
    const probs = [_][]const f32{ &.{ 0.5, 0.5 }, &.{ 1, 1, 1, 1 } };
    var rows: [2]usize = undefined;
    var census: group_policy.AllocCensus = .{};
    allocateFreeWidths(&gs.cost, 2, 6, &.{ 1, 1 }, &.{ 3, 5 }, &probs, &rows, &census, null);
    try std.testing.expectEqual([2]usize{ 1, 5 }, rows);
    try std.testing.expectEqual(@as(u32, 2), census.refused_drafts[0]);
}

test "group_sched: free widths charge the whole batch for crossing the verify cliff" {
    var cost: group_policy.GroupCost = .{ .row_ms = 0.7, .wide_row_ms = 0.7, .cliff_rows = 16, .sunk_draft_ms = 3.2 };
    const curve: VerifyCurve = .{ .plain_ms = 31.2, .at16_ms = 37, .step_ms = 3, .at24_ms = 50, .at32_ms = 60 };
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(4);
    var rows: [8]usize = undefined;
    var census: group_policy.AllocCensus = .{};
    for ([_]f32{ 0.45, 0.75 }, [_]usize{ 2, 3 }) |p, width| {
        const tail = [_]f32{ 1, p, 0.4 };
        const probs: [8][]const f32 = @splat(&tail);
        allocateFreeWidths(&cost, 8, 32, &mins, &maxs, &probs, &rows, &census, curve);
        try std.testing.expectEqual(@as([8]usize, @splat(width)), rows);
        for (census.refused_drafts[0..8]) |count| try std.testing.expectEqual(@as(u32, 0), count);
    }
    cost.cliff_ms = 30;
    const strong: [8][]const f32 = @splat(&.{ 1, 0.75, 0.4 });
    allocateFreeWidths(&cost, 8, 32, &mins, &maxs, &strong, &rows, &census, curve);
    try std.testing.expectEqual(@as([8]usize, @splat(2)), rows);
}

test "group_sched: four slots amortize paid draft time across a profitable wide block" {
    var cost: group_policy.GroupCost = .{ .row_ms = 0.7, .wide_row_ms = 0.7, .cliff_rows = 16 };
    const curve: VerifyCurve = .{ .plain_ms = 21.4, .at16_ms = 33, .step_ms = 2, .at24_ms = 44, .at32_ms = 54 };
    const probs: [4][]const f32 = @splat(&.{ 1, 1, 1, 0.64, 1, 0.5, 1 });
    var rows: [4]usize = undefined;
    var census: group_policy.AllocCensus = .{};
    for ([_]f64{ 0, 3.2 }, [_]usize{ 4, 6 }) |paid, width| {
        cost.sunk_draft_ms = paid;
        allocateFreeWidths(&cost, 4, 32, &.{ 1, 1, 1, 1 }, &.{ 8, 8, 8, 8 }, &probs, &rows, &census, curve);
        try std.testing.expectEqual(@as([4]usize, @splat(width)), rows);
    }
}

test "group_sched: resident narrow price keeps profitable first drafts at four and eight slots" {
    var cost: group_policy.GroupCost = .{ .row_ms = 6, .cliff_rows = 16 };
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(2);
    const probs: [8][]const f32 = @splat(&.{0.75});
    var rows: [8]usize = undefined;
    var census: group_policy.AllocCensus = .{};
    for ([_]usize{ 4, 8 }) |n| {
        cost.plain_ms[n] = 30;
        const curve: VerifyCurve = .{ .plain_ms = 30, .at16_ms = 40, .step_ms = 3, .at24_ms = 50, .at32_ms = 60 };
        allocateFreeWidths(&cost, n, 64, mins[0..n], maxs[0..n], probs[0..n], rows[0..n], &census, curve);
        try std.testing.expectEqualSlices(usize, maxs[0..n], rows[0..n]);
        try std.testing.expectEqual(@as(f64, 6), cost.row_ms);
    }
}

test "group_sched: resident eight-slot verify retains a profitable 65 percent tail across sixteen rows" {
    var cost: group_policy.GroupCost = .{ .row_ms = 3.5, .wide_row_ms = 3.5, .cliff_rows = 16, .sunk_draft_ms = 4.6 };
    cost.plain_ms[8] = 41.2;
    const curve: VerifyCurve = .{ .plain_ms = 31.2, .at16_ms = 37, .step_ms = 3, .at24_ms = 50, .at32_ms = 60 };
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(3);
    var probs: [8][]const f32 = @splat(&.{ 0.95, 0.95 });
    probs[7] = &.{0.65};
    var rows: [8]usize = undefined;
    var census: group_policy.AllocCensus = .{};
    allocateFreeWidths(&cost, 8, 64, &mins, &maxs, &probs, &rows, &census, curve);
    try std.testing.expectEqual(@as(usize, 2), rows[7]);
    try std.testing.expectEqual(@as(f64, 3.5), cost.wide_row_ms);
}

test "group_sched: ScopedPassPhase unifies verify_rows = total - n across verify phases and restores previous phase" {
    const t = std.testing;
    try t.expectEqual(
        mlx.engine.PassPhase{ .kind = .mtp_verify, .active_slots = 4, .total_rows = 16, .verify_rows = 12 },
        ScopedPassPhase.makePhase(.mtp_verify, 4, 16),
    );
    try t.expectEqual(
        mlx.engine.PassPhase{ .kind = .decode_verify_mixed, .active_slots = 8, .total_rows = 24, .verify_rows = 16 },
        ScopedPassPhase.makePhase(.decode_verify_mixed, 8, 24),
    );
    try t.expectEqual(
        mlx.engine.PassPhase{ .kind = .decode, .active_slots = 8, .total_rows = 8, .verify_rows = 0 },
        ScopedPassPhase.makePhase(.decode, 8, 8),
    );
    try t.expectEqual(
        mlx.engine.PassPhase{ .kind = .mtp_draft, .active_slots = 4, .total_rows = 4, .verify_rows = 0 },
        ScopedPassPhase.makePhase(.mtp_draft, 4, 4),
    );
    try t.expectEqual(
        mlx.engine.PassPhase{ .kind = .prefill, .active_slots = 2, .total_rows = 512, .verify_rows = 0 },
        ScopedPassPhase.makePhase(.prefill, 2, 512),
    );
    // RAII enter/end restores prior PassPhase cleanly.
    const outer_before = mlx.engine.setPassPhase(.{ .kind = .other });
    defer _ = mlx.engine.setPassPhase(outer_before);
    {
        const inner = ScopedPassPhase.enter(.mtp_verify, 4, 18);
        defer inner.end();
        const active = mlx.engine.setPassPhase(.{ .kind = .mtp_verify, .active_slots = 4, .total_rows = 18, .verify_rows = 14 });
        try t.expectEqual(mlx.engine.PassPhase{ .kind = .mtp_verify, .active_slots = 4, .total_rows = 18, .verify_rows = 14 }, active);
    }
    const restored = mlx.engine.setPassPhase(.{ .kind = .other });
    try t.expectEqual(mlx.engine.PassPhase{ .kind = .other }, restored);
}

test "group_sched: finalizePiecewiseWidths and observeVerifySlot handle copy, stage, and copy-extended tails" {
    const t = std.testing;
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(.{
        .resident = .{ .base_ms = 11.0, .row_ms = 1.35, .draft_ms = 3.0, .cliff_rows = 16, .cliff_rows_2 = 32, .rdma_zero_credit_max_rows = 48 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .cliff_rows = 16 },
        .require_measured_plain = true,
        .guard_sparse_verify = true,
    }, true);
    gs.cost.observePlain(4, 16.4);
    gs.cost.sunk_draft_ms = 2.8;
    const mins = [_]usize{ 1, 1, 1, 1 };
    const maxs = [_]usize{ 4, 4, 4, 4 };
    const p_hi = [_]f32{ 0.90, 0.88, 0.85 };
    const p_lo = [_]f32{ 0.10, 0.10, 0.10 };
    const probs = [_][]const f32{ &p_lo, &p_hi, &p_lo, &p_hi };
    var perm = [_]usize{ 0, 1, 2, 3 };
    var final_rows = [_]usize{ 1, 1, 1, 1 };
    const dec = finalizePiecewiseWidths(&gs, 4, 32, false, &mins, &maxs, &probs, &final_rows, .{ .sort_perm = &perm });
    try t.expectEqual(FinalizeWidthsDecision.proceed, dec);
    try t.expectEqual(@as(usize, 1), final_rows[0]);
    try t.expectEqual(@as(usize, 4), final_rows[1]);
    try t.expectEqual(@as(usize, 1), final_rows[2]);
    try t.expectEqual(@as(usize, 4), final_rows[3]);
    try t.expect(perm[0] == 1 or perm[0] == 3);
    try t.expect(perm[1] == 1 or perm[1] == 3);

    // observeVerifySlot updates copy_accept on copy-only, calib+prior on stage, and copy_accept on extended tail.
    var gen: Generator = undefined;
    gen.drafter_policy = @import("drafter_rows.zig").Policy.init(.{}, 5);
    gen.drafter_diag = .off;
    const copy_trials_0 = gs.copy_accept.trials;
    observeVerifySlot(&gs, &gen, &.{}, &.{ 1, 2, 3, 4 }, 3, .{});
    try t.expect(gs.copy_accept.trials > copy_trials_0);

    const prior_before = gen.drafter_policy.group_accept_prior;
    const copy_trials_1 = gs.copy_accept.trials;
    // 2 drafted confs + 2 copy-extended tail tokens, accepted = 3 -> reaches 1 tail token!
    observeVerifySlot(&gs, &gen, &.{ 1.5, 1.5 }, &.{ 10, 11, 12, 13, 14 }, 3, .{});
    try t.expect(gen.drafter_policy.group_accept_prior > prior_before);
    try t.expect(gs.copy_accept.trials > copy_trials_1);
}

test "group_sched: parkStateShouldSync defers GPU drain while other seats decode unless memory pressure released seats" {
    try testing.expect(!parkStateShouldSync(true, false, true, 8 << 20));
    try testing.expect(!parkStateShouldSync(true, false, false, 8 << 20));
    try testing.expect(parkStateShouldSync(true, true, true, 0));
    try testing.expect(parkStateShouldSync(false, false, true, 0));
    try testing.expect(parkStateShouldSync(false, false, false, 4096));
    try testing.expect(!parkStateShouldSync(false, false, false, 0));
}

test "group_sched: restoreEnd defers its GPU drain and trim while another seat decodes" {
    try testing.expect(!restoreEndShouldSync(true, false, true, 8 << 20));
    try testing.expect(!restoreEndShouldSync(true, false, false, 8 << 20));
    try testing.expect(restoreEndShouldSync(true, true, true, 0));
    try testing.expect(restoreEndShouldSync(true, true, false, 4096));
    try testing.expect(!restoreEndShouldSync(true, true, false, 0));
    try testing.expect(restoreEndShouldSync(false, false, true, 0));
    try testing.expect(restoreEndShouldSync(false, false, false, 4096));
    try testing.expect(!restoreEndShouldSync(false, false, false, 0));
}

test "group_sched: restoreEndWith queries heldBytes before reset, defers while another seat is active, and drains on held drop or sole seat" {
    const MockModel = struct {
        serves_multi: bool = true,
        other_active: bool = false,
        held_bytes: u64 = 0,
        reserve_fails: bool = false,
        stores_exceed: bool = false,
        bound: bool = true,
        clears: usize = 0,
        unbinds: usize = 0,
        held_read_before_clear: bool = false,
    };
    const S = struct {
        var model_ptr: ?*MockModel = null;
        var test_pool_free: u64 = 0;
        var syncs: usize = 0;
        var parked_syncs: usize = 0;

        fn poolFree() u64 {
            return test_pool_free;
        }
        fn onSync() void {
            syncs += 1;
        }
        fn syncParkedCb(_: *anyopaque) callconv(.c) void {
            parked_syncs += 1;
        }
        const Hooks = struct {
            pub const log_tag = "[test-restore]";
            pub fn modelOf(_: *Trunk) ?*MockModel {
                return model_ptr;
            }
            pub fn servesMulti(m: *MockModel) bool {
                return m.serves_multi;
            }
            pub fn assertBound(m: *MockModel, _: *Slot) void {
                std.debug.assert(m.bound);
            }
            pub fn clearLiveAndReset(_: *Slot, m: *MockModel) void {
                m.clears += 1;
                m.held_bytes = 0;
            }
            pub fn reserveSlot(m: *MockModel, _: *Slot, _: *Trunk) !void {
                if (m.reserve_fails) return error.OutOfMemory;
            }
            pub fn heldBytes(m: *MockModel) u64 {
                if (m.clears == 0) m.held_read_before_clear = true;
                return m.held_bytes;
            }
            pub fn storesExceed(m: *MockModel, _: usize) bool {
                return m.stores_exceed;
            }
            pub fn unbind(m: *MockModel) void {
                m.bound = false;
                m.unbinds += 1;
            }
            pub fn otherActive(m: *MockModel, _: *Slot) bool {
                return m.other_active;
            }
        };
    };

    var xfm = @import("test_support.zig").testTrunk("test");
    xfm.config = .{ .model_type = "test" };

    // 1. Cold miss with held == 0 and another seat active: defers sync, still clears, unbinds, and syncs parked.
    {
        var m: MockModel = .{ .other_active = true, .held_bytes = 0 };
        S.model_ptr = &m;
        S.syncs = 0;
        S.parked_syncs = 0;
        var box: TestSlotBox = .{};
        var slot = box.view();
        slot.model = .{ .raw = @ptrCast(&m), .sync_parked_fn = S.syncParkedCb };
        S.test_pool_free = 4 << 20;
        restoreEndWith(S.Hooks, &slot, &xfm, S.poolFree, S.onSync);
        try testing.expect(m.held_read_before_clear);
        try testing.expectEqual(@as(usize, 1), m.clears);
        try testing.expectEqual(@as(usize, 0), S.syncs);
        try testing.expectEqual(@as(usize, 1), m.unbinds);
        try testing.expectEqual(@as(usize, 1), S.parked_syncs);
    }

    // 2. Cold miss with held > 0 and another seat active: reads heldBytes before reset clears it, so drains.
    {
        var m: MockModel = .{ .other_active = true, .held_bytes = 64 << 20 };
        S.model_ptr = &m;
        S.syncs = 0;
        var box: TestSlotBox = .{};
        var slot = box.view();
        S.test_pool_free = 0;
        restoreEndWith(S.Hooks, &slot, &xfm, S.poolFree, S.onSync);
        try testing.expect(m.held_read_before_clear);
        try testing.expectEqual(@as(usize, 1), m.clears);
        try testing.expectEqual(@as(u64, 0), m.held_bytes);
        try testing.expectEqual(@as(usize, 1), S.syncs);
    }

    // 3. Cold miss as sole active seat (`other_active == false`): drains even when held == 0 and pool_free == 0.
    {
        var m: MockModel = .{ .other_active = false, .held_bytes = 0 };
        S.model_ptr = &m;
        S.syncs = 0;
        var box: TestSlotBox = .{};
        var slot = box.view();
        S.test_pool_free = 0;
        restoreEndWith(S.Hooks, &slot, &xfm, S.poolFree, S.onSync);
        try testing.expectEqual(@as(usize, 1), S.syncs);
    }

    // 4. Single-row load (`serves_multi == false`): never defers even if `otherActive` reports true, and never unbinds.
    {
        var m: MockModel = .{ .serves_multi = false, .other_active = true, .held_bytes = 0 };
        S.model_ptr = &m;
        S.syncs = 0;
        var box: TestSlotBox = .{};
        var slot = box.view();
        S.test_pool_free = 4096;
        restoreEndWith(S.Hooks, &slot, &xfm, S.poolFree, S.onSync);
        try testing.expectEqual(@as(usize, 1), S.syncs);
        try testing.expectEqual(@as(usize, 0), m.unbinds);
    }

    // 5. Cache hit (`step > 0`), `reserveSlot` succeeds, another seat active: defers sync even with pool_free > 0.
    {
        var m: MockModel = .{ .other_active = true, .held_bytes = 16 << 20 };
        S.model_ptr = &m;
        S.syncs = 0;
        var box: TestSlotBox = .{};
        box.cache.step = 128;
        box.moe_seq_offset = 128;
        var slot = box.view();
        S.test_pool_free = 8 << 20;
        restoreEndWith(S.Hooks, &slot, &xfm, S.poolFree, S.onSync);
        try testing.expectEqual(@as(usize, 0), m.clears);
        try testing.expectEqual(@as(usize, 128), box.cache.step);
        try testing.expectEqual(@as(usize, 0), S.syncs);
    }

    // 6. Cache hit (`step > 0`), `reserveSlot` fails and `storesExceed` triggers cold fallback (even with held == 0):
    // clears live state, zeroes step/offset, and drains even while another seat is active.
    {
        var m: MockModel = .{ .other_active = true, .held_bytes = 0, .reserve_fails = true, .stores_exceed = true };
        S.model_ptr = &m;
        S.syncs = 0;
        var box: TestSlotBox = .{};
        box.cache.step = 128;
        box.moe_seq_offset = 128;
        var slot = box.view();
        S.test_pool_free = 0;
        restoreEndWith(S.Hooks, &slot, &xfm, S.poolFree, S.onSync);
        try testing.expectEqual(@as(usize, 1), m.clears);
        try testing.expectEqual(@as(usize, 0), box.cache.step);
        try testing.expectEqual(@as(usize, 0), box.moe_seq_offset);
        try testing.expectEqual(@as(usize, 1), S.syncs);
    }

    // 7. Cache hit (`step > 0`), `reserveSlot` fails but state fits bill/stores: keeps state and defers sync.
    {
        var m: MockModel = .{ .other_active = true, .held_bytes = 1024, .reserve_fails = true, .stores_exceed = false };
        S.model_ptr = &m;
        S.syncs = 0;
        var box: TestSlotBox = .{};
        box.cache.step = 128;
        box.moe_seq_offset = 128;
        var slot = box.view();
        slot.ledger_state_bytes = 4096;
        S.test_pool_free = 8 << 20;
        restoreEndWith(S.Hooks, &slot, &xfm, S.poolFree, S.onSync);
        try testing.expectEqual(@as(usize, 0), m.clears);
        try testing.expectEqual(@as(usize, 128), box.cache.step);
        try testing.expectEqual(@as(usize, 0), S.syncs);
    }
}

test "group_sched: SeatedPrefix.Restore.otherActive distinguishes active seats from parked seats, self, unseated, and single-row" {
    const MockReq = struct {
        pos: usize = 0,
        seat: ?u8 = null,
    };
    const MockSeat = struct {
        holder: ?*MockReq = null,
        req: MockReq = .{},
    };
    const SeatedModel = struct {
        serves_requests: bool = true,
        seats: []MockSeat = &.{},
        pub const Lent = struct {
            pub fn end(_: @This()) void {}
        };
    };
    const SeatlessModel = struct {
        serves_requests: bool = true,
        pub const Lent = struct {
            pub fn end(_: @This()) void {}
        };
    };
    const State = struct {
        var cur_req: ?*MockReq = null;
    };
    const SeatedHooks = struct {
        pub const Model = *SeatedModel;
        pub const log_tag = "[mock-seated]";
        pub const prefix = struct {};
        pub fn modelOf(_: *const Trunk) ?Model {
            return null;
        }
        pub fn slotRequest(_: *Slot) ?*MockReq {
            return State.cur_req;
        }
    };
    const SeatlessHooks = struct {
        pub const Model = *SeatlessModel;
        pub const log_tag = "[mock-seatless]";
        pub const prefix = struct {};
        pub fn modelOf(_: *const Trunk) ?Model {
            return null;
        }
        pub fn slotRequest(_: *Slot) ?*MockReq {
            return State.cur_req;
        }
    };

    var box: TestSlotBox = .{};
    var slot = box.view();
    var req_cur: MockReq = .{ .seat = 1 };
    var req_other: MockReq = .{ .seat = 0 };
    var seats = [_]MockSeat{
        .{ .holder = null, .req = .{ .pos = 512, .seat = 0 } }, // parked seat (holder == null)
        .{ .holder = null, .req = .{ .pos = 0, .seat = 1 } },
    };
    var m: SeatedModel = .{ .serves_requests = true, .seats = &seats };

    // Parked seat (holder == null, pos > 0) + empty seat -> false.
    State.cur_req = &req_cur;
    try testing.expect(!SeatedPrefix(SeatedHooks).Restore.otherActive(&m, &slot));

    // Parked seat 0 + self holding seat 1 -> false.
    seats[1].holder = &req_cur;
    try testing.expect(!SeatedPrefix(SeatedHooks).Restore.otherActive(&m, &slot));

    // Active other seat 0 + self holding seat 1 -> true.
    seats[0].holder = &req_other;
    try testing.expect(SeatedPrefix(SeatedHooks).Restore.otherActive(&m, &slot));

    // Unseated / null slot request while seat 0 is active -> true.
    State.cur_req = null;
    try testing.expect(SeatedPrefix(SeatedHooks).Restore.otherActive(&m, &slot));

    // Single-row load (`serves_requests == false`) -> false even if seat holder is non-null.
    m.serves_requests = false;
    State.cur_req = &req_cur;
    try testing.expect(!SeatedPrefix(SeatedHooks).Restore.otherActive(&m, &slot));

    // Model without `seats` field -> false.
    var seatless: SeatlessModel = .{};
    try testing.expect(!SeatedPrefix(SeatlessHooks).Restore.otherActive(&seatless, &slot));
}

test "group_sched: fillTemplateSlotBounds converts raw confidence logits via sigmoid into (0, 1) probabilities" {
    var box: TestSlotBox = .{};
    var slot = box.view();
    var gen: Generator = undefined;
    gen.max_tokens = 32;
    gen.completion_tokens = 0;
    gen.eos_token_ids = &.{};
    gen.drafter_diag = .off;
    gen.drafter_policy = .{};
    gen.drafter_policy.range.max_rows = 8;
    slot.legacy_gen.* = gen;

    var gs: group_policy.GroupSchedState = .{};
    gs.calib = group_policy.identityCalibration();

    const batch = [_]*Slot{&slot};
    const slot_draft_idx = [_]?usize{0};
    const slot_max_d = [_]usize{7};
    const ids_arr = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    const raw_logits = [_]f32{ 6.9, 0.0, -6.9, 2.0, -2.0, 4.0, -4.0 };
    const draft_ids = [_][]const u32{&ids_arr};
    const draft_confs = [_][]const f32{&raw_logits};
    var min_rows = [_]usize{1};
    var max_rows_slot = [_]usize{1};
    var prob_buf: [max_rows][max_rows]f32 = undefined;
    var prob_slices = [_][]const f32{&.{}};
    var desired = [_]usize{1};

    fillTemplateSlotBoundsMode(
        false,
        &gs,
        &batch,
        &slot_draft_idx,
        &slot_max_d,
        &draft_ids,
        &draft_confs,
        8,
        16,
        false,
        &.{},
        &min_rows,
        &max_rows_slot,
        &prob_buf,
        &prob_slices,
        &desired,
    );

    try testing.expectEqual(@as(usize, 8), max_rows_slot[0]);
    try testing.expectEqual(@as(usize, 7), prob_slices[0].len);
    for (raw_logits, prob_slices[0]) |logit, got_p| {
        const want_p = group_policy.unitProbF32(group_policy.sigmoidF32(logit));
        try testing.expect(got_p > 0.0 and got_p < 1.0);
        try testing.expectApproxEqAbs(want_p, got_p, 1e-6);
    }
    try testing.expect(prob_slices[0][0] > 0.99);
    try testing.expectApproxEqAbs(@as(f32, 0.5), prob_slices[0][1], 1e-6);
    try testing.expect(prob_slices[0][2] < 0.01);

    // Non-finite and extreme logits: NaN must map to exact 0.0 even when bin 0 has positive hits
    // or non-identity prior, while ±Inf and ±1000.0 stay finite in [0, 1].
    var gs_edge: group_policy.GroupSchedState = .{};
    gs_edge.calib = group_policy.identityCalibration();
    gs_edge.calib.observe(UnitProb.zero, true);
    const edge_logits = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), 1000.0, -1000.0, 0.0, 6.9 };
    const edge_confs = [_][]const f32{&edge_logits};
    fillTemplateSlotBoundsMode(
        false,
        &gs_edge,
        &batch,
        &slot_draft_idx,
        &slot_max_d,
        &draft_ids,
        &edge_confs,
        8,
        16,
        false,
        &.{},
        &min_rows,
        &max_rows_slot,
        &prob_buf,
        &prob_slices,
        &desired,
    );
    try testing.expectEqual(@as(f32, 0.0), prob_slices[0][0]);
    for (prob_slices[0]) |p| try testing.expect(std.math.isFinite(p) and p >= 0.0 and p <= 1.0);
    try testing.expect(prob_slices[0][1] > 0.99);
    try testing.expect(prob_slices[0][3] > 0.99);

    var gs_logistic: group_policy.GroupSchedState = .{};
    gs_logistic.calib = .{};
    fillTemplateSlotBoundsMode(
        false,
        &gs_logistic,
        &batch,
        &slot_draft_idx,
        &slot_max_d,
        &draft_ids,
        &edge_confs,
        8,
        16,
        false,
        &.{},
        &min_rows,
        &max_rows_slot,
        &prob_buf,
        &prob_slices,
        &desired,
    );
    try testing.expectEqual(@as(f32, 0.0), prob_slices[0][0]);
    for (prob_slices[0]) |p| try testing.expect(std.math.isFinite(p) and p >= 0.0 and p <= 1.0);
}

test "group_sched: allocateFreeWidths and allocationCost guard n bounds and non-finite curve terms" {
    var cost: group_policy.GroupCost = .{ .row_ms = 1.0, .wide_row_ms = 1.0, .sunk_draft_ms = 3.0 };
    _ = allocationCost(&cost, 0);
    _ = allocationCost(&cost, max_rows + 1);

    var census: group_policy.AllocCensus = .{};
    var empty_rows: [0]usize = .{};
    allocateFreeWidths(&cost, 0, 16, &.{}, &.{}, &.{}, &empty_rows, &census, null);
    var big_rows: [1]usize = .{99};
    allocateFreeWidths(&cost, max_rows + 1, 64, &.{}, &.{}, &.{}, &big_rows, &census, null);
    try testing.expectEqual(@as(usize, 99), big_rows[0]);

    // NaN plain_ms and degenerate/NaN VerifyCurve must never divide by <=0 or leave rows uninitialized.
    cost.plain_ms[2] = std.math.nan(f64);
    const bad_curve: VerifyCurve = .{
        .plain_ms = -5.0,
        .at16_ms = std.math.nan(f64),
        .step_ms = std.math.nan(f64),
        .at24_ms = -10.0,
        .at32_ms = -20.0,
    };
    const probs = [_][]const f32{ &.{ 0.8, 0.7 }, &.{ 0.8, 0.7 } };
    var rows: [2]usize = undefined;
    allocateFreeWidths(&cost, 2, 16, &.{ 1, 1 }, &.{ 3, 3 }, &probs, &rows, &census, bad_curve);
    for (rows) |w| try testing.expect(w >= 1 and w <= 3);

    const empty_tpls: [0][max_rows]u16 = .{};
    try testing.expect(pickTemplate(0, 16, &empty_tpls, &.{}, &.{}, &.{}, &cost, &.{}, false, true).index == null);
    try testing.expect(pickTemplate(max_rows + 1, 16, &empty_tpls, &.{}, &.{}, &.{}, &cost, &.{}, false, true).index == null);
}

test "group_sched: SplitVerifyModel stops false plain_gain aborts on 65% acceptance while still aborting <20% and huge-cliff rounds" {
    const t = std.testing;
    const hy4_policy: group_policy.CostPolicy = .{
        .resident = .{
            .base_ms = 14.5,
            .row_ms = 1.35,
            .draft_ms = 2.7,
            .cliff_rows = 16,
            .outlier_cap_mult = 1.5,
            .plain_row_drift = 0.08,
            .moe_row_decay = 496.0 / 512.0,
        },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };
    const curve4: VerifyCurve = .{ .plain_ms = 21.4, .at16_ms = 33.0, .step_ms = 2.0, .at24_ms = 44.0, .at32_ms = 54.0, .spill16_ms = 6.0, .spill32_ms = 9.57 };
    const curve8: VerifyCurve = .{ .plain_ms = 31.2, .at16_ms = 37.0, .step_ms = 3.0, .at24_ms = 50.0, .at32_ms = 60.0, .spill16_ms = 0.0, .spill32_ms = 9.57 };

    // 1. Realistic 65% acceptance / apr ~1.5 with draft=2.6ms, plain=18..28ms, verify=27..45ms:
    //    even after narrow verify observations inflate row_ms to ~2.0 ms/row (from fixed verify-entry overhead),
    //    neither c=4 nor c=8 false-aborts medium/65% slots to plain_gain, and c=8 crosses T=16 cleanly.
    {
        var cost = group_policy.GroupCost.forLoad(hy4_policy, true);
        cost.observePlain(4, 20.2);
        for (0..8) |_| cost.observeVerify(4, 12, 32.8, 0.2, 2.6);
        try t.expect(cost.row_ms > 1.7);
        cost.sunk_draft_ms = 2.6;

        const mins4: [4]usize = @splat(1);
        const maxs4: [4]usize = @splat(6);
        const p65 = [_]f32{ 0.65, 0.60, 0.55, 0.45, 0.35 };
        const p50 = [_]f32{ 0.50, 0.45, 0.35, 0.25, 0.20 };
        const probs4 = [_][]const f32{ &p65, &p65, &p65, &p50 };
        var rows4: [4]usize = undefined;
        var census4: group_policy.AllocCensus = .{};
        allocateFreeWidths(&cost, 4, 64, &mins4, &maxs4, &probs4, &rows4, &census4, curve4);
        for (rows4) |w| try t.expect(w >= 2); // zero false plain_gain on 50..65% slots at c=4

        // Transition to c=8: plain=26.5ms, narrow verify(16)=38ms, wide verify(24)=45ms.
        cost.observePlain(8, 26.5);
        for (0..4) |_| cost.observeVerify(8, 16, 38.0, 0.2, 2.6);
        for (0..4) |_| cost.observeVerify(8, 24, 45.0, 0.2, 2.6);
        try t.expect(cost.wide_samples >= 2);
        cost.sunk_draft_ms = 2.6;

        const mins8: [8]usize = @splat(1);
        const maxs8: [8]usize = @splat(6);
        const p80 = [_]f32{ 0.85, 0.80, 0.72, 0.60, 0.45 };
        const probs8 = [_][]const f32{ &p80, &p80, &p80, &p65, &p65, &p65, &p65, &p50 };
        var rows8: [8]usize = undefined;
        var census8: group_policy.AllocCensus = .{};
        allocateFreeWidths(&cost, 8, 64, &mins8, &maxs8, &probs8, &rows8, &census8, curve8);
        var tot8: usize = 0;
        for (rows8) |w| {
            try t.expect(w >= 2); // zero false plain_gain across all 8 slots
            tot8 += w;
        }
        try t.expect(tot8 > 16); // crosses T=16 cleanly once live wide latency is measured
    }

    // 2. Genuine low-acceptance (<20%) rounds MUST STILL abort cleanly to plain decode (w == 1 for all slots)
    //    at both c=4 and c=8 (with and without VerifyCurve).
    {
        var cost = group_policy.GroupCost.forLoad(hy4_policy, true);
        cost.observePlain(4, 20.2);
        for (0..6) |_| cost.observeVerify(4, 12, 32.8, 0.2, 2.6);
        cost.observePlain(8, 26.5);
        for (0..4) |_| cost.observeVerify(8, 24, 45.0, 0.2, 2.6);
        cost.sunk_draft_ms = 2.6;

        const p15 = [_]f32{ 0.15, 0.12, 0.10, 0.08, 0.05 };
        const mins8: [8]usize = @splat(1);
        const maxs8: [8]usize = @splat(6);
        const probs8_lo: [8][]const f32 = @splat(&p15);
        var rows4: [4]usize = undefined;
        var rows8: [8]usize = undefined;
        var census: group_policy.AllocCensus = .{};

        allocateFreeWidths(&cost, 4, 64, mins8[0..4], maxs8[0..4], probs8_lo[0..4], &rows4, &census, curve4);
        try t.expectEqual([4]usize{ 1, 1, 1, 1 }, rows4);

        allocateFreeWidths(&cost, 8, 64, &mins8, &maxs8, &probs8_lo, &rows8, &census, curve8);
        try t.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, rows8);

        allocateFreeWidths(&cost, 8, 64, &mins8, &maxs8, &probs8_lo, &rows8, &census, null);
        try t.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, rows8);
    }

    // 3. Genuine huge verify cliff (+30 ms at T=16->17) MUST stay <= 16, and genuinely slow per-row
    //    hardware (4.5 ms/row) MUST retain steep marginal slope (> 3.0 ms/row) via the entry cap.
    {
        var cliff_cost = group_policy.GroupCost.forLoad(hy4_policy, true);
        cliff_cost.observePlain(8, 26.5);
        for (0..4) |_| cliff_cost.observeVerify(8, 16, 38.0, 0.2, 2.6);
        cliff_cost.cliff_ms = 34.5;
        cliff_cost.wide_samples = 4;
        cliff_cost.sunk_draft_ms = 2.6;

        const mins8: [8]usize = @splat(1);
        const maxs8: [8]usize = @splat(6);
        const p65 = [_]f32{ 0.65, 0.60, 0.55, 0.45, 0.35 };
        const probs8: [8][]const f32 = @splat(&p65);
        var rows8: [8]usize = undefined;
        var census: group_policy.AllocCensus = .{};
        allocateFreeWidths(&cliff_cost, 8, 64, &mins8, &maxs8, &probs8, &rows8, &census, curve8);
        var tot: usize = 0;
        for (rows8) |w| tot += w;
        try t.expect(tot <= 16);

        // Slow hardware (4.9 ms/row measured): entry cap bounds v_entry <= 0.35 * plain_ms so eff_row stays steep.
        var slow_cost = group_policy.GroupCost.forLoad(hy4_policy, true);
        slow_cost.observePlain(4, 24.0);
        slow_cost.row_ms = 4.9;
        slow_cost.row_samples = 8;
        const split_slow = SplitVerifyModel.init(&slow_cost, 4, curve4);
        try t.expect(split_slow.v_entry <= 0.35 * 24.0 + 1e-9);
        try t.expect(split_slow.eff_row > 3.0);
        slow_cost.sunk_draft_ms = 2.6;
        var slow_rows: [4]usize = undefined;
        allocateFreeWidths(&slow_cost, 4, 64, mins8[0..4], maxs8[0..4], probs8[0..4], &slow_rows, &census, curve4);
        try t.expectEqual([4]usize{ 1, 1, 1, 1 }, slow_rows);
    }

    // 4. Per-model autonomy: steeper VerifyCurve preserves its own marginalSlope (> 1.25), and
    //    finalizePiecewiseWidths uses SplitVerifyModel when wide_slope_samples > 0 while respecting
    //    rdma_zero_credit_max_rows and aborting <20% rounds cleanly.
    {
        const steep_curve: VerifyCurve = .{ .plain_ms = 20.0, .at16_ms = 44.0, .step_ms = 4.0, .at24_ms = 72.0, .at32_ms = 96.0 };
        try t.expectApproxEqAbs(@as(f64, 3.0), steep_curve.marginalSlope(4), 1e-9);

        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(.{
            .resident = .{
                .base_ms = 11.0,
                .row_ms = 1.35,
                .draft_ms = 2.6,
                .cliff_rows = 16,
                .cliff_rows_2 = 32,
                .rdma_zero_credit_max_rows = 34,
                .moe_row_decay = 378.0 / 384.0,
            },
            .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .cliff_rows = 16 },
            .require_measured_plain = true,
            .guard_sparse_verify = true,
        }, true);
        gs.cost.observePlain(8, 24.0);
        gs.cost.row_ms = 2.3;
        gs.cost.row_samples = 8;
        gs.cost.wide_row_ms = 1.15;
        gs.cost.wide_slope_samples = 4;
        gs.cost.wide_samples = 6;
        gs.cost.cliff_ms = 24.0; // real cliff forces narrow T<=16
        gs.cost.sunk_draft_ms = 2.6;

        const mins8: [8]usize = @splat(1);
        const maxs8: [8]usize = @splat(4);
        const p65 = [_]f32{ 0.65, 0.55, 0.45 };
        const probs_hi: [8][]const f32 = @splat(&p65);
        var final_rows: [8]usize = @splat(1);
        const dec_hi = finalizePiecewiseWidths(&gs, 8, 64, false, &mins8, &maxs8, &probs_hi, &final_rows, .{});
        try t.expectEqual(FinalizeWidthsDecision.proceed, dec_hi);
        var tot_hi: usize = 0;
        for (final_rows) |w| {
            try t.expect(w >= 2); // narrow v_entry split prevents false plain_gain abort at 65%
            tot_hi += w;
        }
        try t.expect(tot_hi <= 16);

        // With low cliff, RDMA zero-credit cap (34) is still enforced cleanly.
        gs.cost.cliff_ms = 4.0;
        gs.cost.cliff2_ms = 0.5;
        gs.cost.wide2_row_ms = 1.1;
        const p95 = [_]f32{ 0.95, 0.95, 0.95, 0.95, 0.95 };
        const maxs8_6: [8]usize = @splat(6);
        const probs_95: [8][]const f32 = @splat(&p95);
        const dec_rdma = finalizePiecewiseWidths(&gs, 8, 64, false, &mins8, &maxs8_6, &probs_95, &final_rows, .{});
        try t.expectEqual(FinalizeWidthsDecision.proceed, dec_rdma);
        var tot_rdma: usize = 0;
        for (final_rows) |w| tot_rdma += w;
        try t.expectEqual(@as(usize, 34), tot_rdma);

        // Low-acceptance (<20%) still aborts to plain_fallback cleanly.
        const p15 = [_]f32{ 0.15, 0.10, 0.08 };
        const probs_lo: [8][]const f32 = @splat(&p15);
        const dec_lo = finalizePiecewiseWidths(&gs, 8, 64, false, &mins8, &maxs8, &probs_lo, &final_rows, .{});
        try t.expect(dec_lo == .plain_fallback);
    }

    // 5. Mistral-5 Flash (cliff_rows = 4, cliff_rows_2 = 32): n >= cliff_rows must not overwrite
    //    measured cliff_ms with stale cross-concurrency row_ms, must not hijack c=8's 9..32 slope
    //    with c<=4's wide_row_ms, and must not double-charge v_entry on c2_crossed && !c1_crossed.
    {
        var gs_m5: group_policy.GroupSchedState = .{};
        gs_m5.ensure(.{
            .resident = .{
                .base_ms = 10.5,
                .row_ms = 1.9,
                .draft_ms = 1.5,
                .cliff_rows = 4,
                .cliff_rows_2 = 32,
                .rdma_zero_credit_max_rows = 48,
            },
            .streamed = .{ .base_ms = 30.0, .row_ms = 5.0, .draft_ms = 3.0, .cliff_rows = 16 },
            .require_measured_plain = true,
            .guard_sparse_verify = true,
        }, true);
        // Stale narrow row_ms from c=2, measured low cliff_ms=1.5 and wide_row_ms=1.4 from c=4.
        gs_m5.cost.observePlain(4, 18.0);
        gs_m5.cost.row_ms = 4.0;
        gs_m5.cost.row_samples = 6;
        gs_m5.cost.wide_row_ms = 1.4;
        gs_m5.cost.wide_slope_samples = 4;
        gs_m5.cost.wide_samples = 6;
        gs_m5.cost.cliff_ms = 1.5;
        gs_m5.cost.sunk_draft_ms = 1.5;

        // At n == cliff_rows (n = 4): SplitVerifyModel must stay pass-through (v_entry = 0,
        // wide_intercept == cliff_ms = 1.5, NOT overwritten to 0.35 * 18 = 6.3 ms!).
        const split_n4 = SplitVerifyModel.init(&gs_m5.cost, 4, null);
        try t.expectEqual(@as(f64, 0.0), split_n4.v_entry);
        try t.expectApproxEqAbs(@as(f64, 1.5), split_n4.wide_intercept, 1e-12);
        try t.expectApproxEqAbs(@as(f64, 1.4), split_n4.eff_wide, 1e-12);

        // At n > cliff_rows (n = 8, total > 32): c1_crossed is false; c=8's own row_ms (2.2) is NOT
        // hijacked by c=4's wide_row_ms (1.4), and c2_crossed does not double-charge v_entry.
        gs_m5.cost.observePlain(8, 25.0);
        gs_m5.cost.row_ms = 2.2;
        gs_m5.cost.cliff2_ms = 6.0;
        gs_m5.cost.wide2_row_ms = 1.8;
        const split_n8 = SplitVerifyModel.init(&gs_m5.cost, 8, null);
        try t.expectEqual(@as(f64, 0.0), split_n8.v_entry);
        try t.expectApproxEqAbs(@as(f64, 2.2), split_n8.eff_row, 1e-12);
        try t.expectApproxEqAbs(@as(f64, 25.0 + 6.0 + 1.8 * 28.0), split_n8.expectedMs(&gs_m5.cost, 8, 36), 1e-9);

        // Even if a caller supplies a VerifyCurve at n=8 with cliff_rows=4, cliff_rows_2=32 (c2_crossed && !c1_crossed),
        // step uses @max(cliff2_ms, v_entry) rather than v_entry + cliff2_ms (no v_entry double-charge).
        const split_c2 = SplitVerifyModel.init(&gs_m5.cost, 8, curve8);
        try t.expect(split_c2.v_entry > 0.0);
        try t.expectApproxEqAbs(
            25.0 + @max(@as(f64, 6.0), split_c2.v_entry) + split_c2.eff_wide2 * 28.0,
            split_c2.expectedMs(&gs_m5.cost, 8, 36),
            1e-9,
        );
        // Unmeasured wide2_slope_samples == 0 with wide_slope_samples > 0 floors eff_wide2 >= max(eff_row, eff_wide).
        gs_m5.cost.wide_row_ms = 2.6;
        gs_m5.cost.wide2_row_ms = 1.0;
        const split_w2 = SplitVerifyModel.init(&gs_m5.cost, 8, curve8);
        try t.expect(split_w2.eff_wide2 >= 2.6 - 1e-12);

        // Non-finite est_ms under wide_samples >= 2 falls back to curve_ms instead of producing a bogus 1000x rate.
        var nan_cost = group_policy.GroupCost.forLoad(hy4_policy, true);
        nan_cost.observePlain(8, 26.5);
        nan_cost.wide_samples = 4;
        nan_cost.wide_slope_samples = 2;
        nan_cost.wide_row_ms = std.math.nan(f64);
        nan_cost.sunk_draft_ms = 2.6;
        const mins8: [8]usize = @splat(1);
        const maxs8: [8]usize = @splat(4);
        const p15 = [_]f32{ 0.15, 0.10, 0.08 };
        const probs_lo: [8][]const f32 = @splat(&p15);
        var rows8: [8]usize = undefined;
        var census8: group_policy.AllocCensus = .{};
        allocateFreeWidths(&nan_cost, 8, 64, &mins8, &maxs8, &probs_lo, &rows8, &census8, curve8);
        try t.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, rows8);
    }
}

test "group_sched: restoreEndWith drains and trims when reserveSlot shrinks oversized parked state" {
    const MockModel = struct {
        serves_multi: bool = true,
        other_active: bool = false,
        held_bytes: u64 = 256 << 20,
        shrink_to: u64 = 32 << 20,
        bound: bool = true,
    };
    const S = struct {
        var model_ptr: ?*MockModel = null;
        var simulated_pool_free: u64 = 0;
        var syncs: usize = 0;

        fn poolFree() u64 {
            return simulated_pool_free;
        }
        fn onSync() void {
            syncs += 1;
            simulated_pool_free = 0;
        }
        const Hooks = struct {
            pub const log_tag = "[test-h3-1]";
            pub fn modelOf(_: *Trunk) ?*MockModel {
                return model_ptr;
            }
            pub fn servesMulti(m: *MockModel) bool {
                return m.serves_multi;
            }
            pub fn assertBound(m: *MockModel, _: *Slot) void {
                std.debug.assert(m.bound);
            }
            pub fn clearLiveAndReset(_: *Slot, m: *MockModel) void {
                simulated_pool_free += m.held_bytes;
                m.held_bytes = 0;
            }
            pub fn reserveSlot(m: *MockModel, _: *Slot, _: *Trunk) !void {
                if (m.held_bytes > m.shrink_to) {
                    simulated_pool_free += m.held_bytes - m.shrink_to;
                    m.held_bytes = m.shrink_to;
                }
            }
            pub fn heldBytes(m: *MockModel) u64 {
                return m.held_bytes;
            }
            pub fn storesExceed(_: *MockModel, _: usize) bool {
                return false;
            }
            pub fn unbind(m: *MockModel) void {
                m.bound = false;
            }
            pub fn otherActive(m: *MockModel, _: *Slot) bool {
                return m.other_active;
            }
        };
    };

    var xfm = @import("test_support.zig").testTrunk("test");
    xfm.config = .{ .model_type = "test" };

    // Case A (sole active seat): poolFreeFn() is read AFTER reserveSlot frees 224 MiB, so sync fires.
    {
        var m: MockModel = .{ .other_active = false, .held_bytes = 256 << 20, .shrink_to = 32 << 20 };
        S.model_ptr = &m;
        S.simulated_pool_free = 0;
        S.syncs = 0;
        var box: TestSlotBox = .{};
        box.cache.step = 128;
        var slot = box.view();
        restoreEndWith(S.Hooks, &slot, &xfm, S.poolFree, S.onSync);
        try testing.expectEqual(@as(u64, 32 << 20), m.held_bytes);
        try testing.expectEqual(@as(usize, 1), S.syncs);
        try testing.expectEqual(@as(u64, 0), S.simulated_pool_free);
    }

    // Case B (another seat active): held_after < held_before sets released_state = true, so sync fires.
    {
        var m: MockModel = .{ .other_active = true, .held_bytes = 256 << 20, .shrink_to = 32 << 20 };
        S.model_ptr = &m;
        S.simulated_pool_free = 0;
        S.syncs = 0;
        var box: TestSlotBox = .{};
        box.cache.step = 128;
        var slot = box.view();
        restoreEndWith(S.Hooks, &slot, &xfm, S.poolFree, S.onSync);
        try testing.expectEqual(@as(u64, 32 << 20), m.held_bytes);
        try testing.expectEqual(@as(usize, 1), S.syncs);
        try testing.expectEqual(@as(u64, 0), S.simulated_pool_free);
    }

    // Case C (no-op hit with another seat active and pre-existing pool_free > 0): does NOT sync.
    {
        var m: MockModel = .{ .other_active = true, .held_bytes = 32 << 20, .shrink_to = 32 << 20 };
        S.model_ptr = &m;
        S.simulated_pool_free = 16 << 20;
        S.syncs = 0;
        var box: TestSlotBox = .{};
        box.cache.step = 128;
        var slot = box.view();
        restoreEndWith(S.Hooks, &slot, &xfm, S.poolFree, S.onSync);
        try testing.expectEqual(@as(u64, 32 << 20), m.held_bytes);
        try testing.expectEqual(@as(usize, 0), S.syncs);
        try testing.expectEqual(@as(u64, 16 << 20), S.simulated_pool_free);
    }
}
